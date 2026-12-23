"""Resposta harmônica (DR-0007, §4.4 e §8): contra solves diretos, contra a soma sobre os modos e
perto de uma ressonância. As matrizes de referência são as de ``tools/vibration_prototype.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse.linalg as spla

from tecton.physics.eigen import EigenConfig
from tecton.physics.materials import SIMP
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.harmonic_response import HarmonicResponse
from tecton.physics.modules.structural_dynamics import StructuralDynamics
from tecton.utils.grid import Grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from vibration_prototype import LAWS, Problem

LAW = LAWS["SIMP, mass cut below 0.1"]


def _clamped(shape: tuple[int, ...]) -> HarmonicResponse:
    """Caixa de comprimento 2 presa em x = 0, com uma força oblíqua num canto da ponta."""
    nd = len(shape)
    grid = Grid(shape, (0.0,) * nd, (2.0,) + (1.0,) * (nd - 1))
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, nd)
    )
    load = nodal_point_load(grid, (2.0,) + (0.0,) * (nd - 1), (0.3, -1.0, 0.5)[:nd])
    elastic = LinearElasticity(grid, dirichlet=clamp, loads=load, youngs=SIMP(1e-4, 1.0, 3.0))
    eigen = EigenConfig(modes=4, max_modes=8)
    return HarmonicResponse(StructuralDynamics(elastic, eigen=eigen))


def _design(shape: tuple[int, ...], low: float = 0.02) -> np.ndarray:
    return np.random.default_rng(11).uniform(low, 1.0, shape)


def _vector(problem: Problem, field: np.ndarray) -> np.ndarray:
    return np.asarray(field).reshape(-1)[problem.free.reshape(-1)]


@pytest.mark.parametrize("shape", [(16, 8), (8, 4, 4)])
def test_response_against_a_direct_solve(shape: tuple[int, ...]) -> None:
    """Parada, abaixo da primeira ressonância, entre a primeira e a segunda, e acima da terceira."""
    response = _clamped(shape)
    rho = _design(shape)
    problem = Problem(rho, response.grid.spacing, LAW)
    lam = problem.lowest(4)[0]
    force = _vector(problem, np.asarray(response.dynamics.elasticity.loads))
    solve = jax.jit(lambda w: response.solve(jnp.asarray(rho), {"angular_frequency": w}))
    for square in (0.0, 0.5 * lam[0], 0.5 * (lam[0] + lam[1]), 0.5 * (lam[2] + lam[3])):
        u, info = solve(jnp.sqrt(square))
        assert bool(info.converged)
        exact = spla.spsolve((problem.k - square * problem.m).tocsc(), force)
        error = np.linalg.norm(_vector(problem, np.asarray(u)) - exact) / np.linalg.norm(exact)
        assert error < 1e-5, f"ω² = {square}: {error:.1e}"


def test_response_is_the_sum_over_the_modes() -> None:
    """u = Σ φ_i (φ_i^T f) / (ω_i² − ω²), com todos os modos de um problema pequeno."""
    response = _clamped((8, 4))
    rho = _design((8, 4), low=0.15)  # massa positiva em toda célula: M é invertível
    problem = Problem(rho, response.grid.spacing, LAW)
    lam, modes = scipy.linalg.eigh(problem.k.toarray(), problem.m.toarray())
    force = _vector(problem, np.asarray(response.dynamics.elasticity.loads))
    square = 0.5 * (lam[1] + lam[2])
    u, info = response.solve(jnp.asarray(rho), {"angular_frequency": jnp.sqrt(square)})
    assert bool(info.converged)
    expected = modes @ ((modes.T @ force) / (lam - square))
    np.testing.assert_allclose(
        _vector(problem, np.asarray(u)), expected, atol=1e-6 * np.abs(expected).max()
    )


def test_zero_frequency_is_the_static_solution() -> None:
    response = _clamped((16, 8))
    rho = jnp.asarray(_design((16, 8)))
    u, _ = response.solve(rho)
    static, _ = response.dynamics.elasticity.solve(rho)
    np.testing.assert_allclose(u, static, atol=1e-6 * float(jnp.abs(static).max()))
    work = response.dynamic_compliance(u)
    np.testing.assert_allclose(
        work, response.dynamics.elasticity.compliance(static, rho), rtol=1e-6
    )


def test_derivatives_in_frequency_and_force() -> None:
    """d(f·u)/dω = 2ω u^T M u e d(f·u)/df = 2u: a frequência e a força são parâmetros."""
    response = _clamped((8, 4))
    rho = jnp.asarray(_design((8, 4)))
    lam = Problem(np.asarray(rho), response.grid.spacing, LAW).lowest(1)[0][0]
    omega = jnp.asarray(np.sqrt(0.6 * lam))
    force = jnp.asarray(response.dynamics.elasticity.loads)

    def work(w: jax.Array, f: jax.Array) -> jax.Array:
        coupled = {"angular_frequency": w, "force": f}
        return response.dynamic_compliance(response.solve(rho, coupled)[0], coupled)

    by_frequency, by_force = jax.grad(work, argnums=(0, 1))(omega, force)
    u, _ = response.solve(rho, {"angular_frequency": omega})
    np.testing.assert_allclose(
        by_frequency, 2 * omega * jnp.sum(u * response.dynamics.mass(u, rho)), rtol=1e-6
    )
    np.testing.assert_allclose(by_force, 2 * u, atol=1e-6 * float(jnp.abs(u).max()))


def test_gradient_over_several_frequencies() -> None:
    """Uma função de várias frequências, avaliada com ``lax.map``: o gradiente é a média dos de cada
    uma, dos dois lados da primeira ressonância."""
    response = _clamped((8, 4))
    rho = jnp.asarray(_design((8, 4)))
    lam = Problem(np.asarray(rho), response.grid.spacing, LAW).lowest(2)[0]
    omegas = jnp.sqrt(jnp.asarray([0.3 * lam[0], 0.7 * lam[0], 0.5 * (lam[0] + lam[1])]))

    def one(r: jax.Array, w: jax.Array) -> jax.Array:
        return response.mean_square(response.solve(r, {"angular_frequency": w})[0])

    together = jax.grad(lambda r: jnp.mean(jax.lax.map(lambda w: one(r, w), omegas)))(rho)
    apart = jnp.mean(jnp.stack([jax.grad(one)(rho, w) for w in omegas]), axis=0)
    np.testing.assert_allclose(together, apart, atol=1e-10 * float(jnp.abs(apart).max()))


def test_distance_to_a_resonance_is_reported() -> None:
    """Longe, perto e além dos modos conhecidos. Perto, o solve converge, com a parte do modo
    ressonante mil vezes a estática: só a distância às frequências naturais acusa o problema."""
    response = _clamped((16, 8))
    rho = jnp.asarray(_design((16, 8)))
    modal = response.dynamics.solve(rho)
    lam = 1.0 / np.asarray(modal.inverse_squares[: int(modal.info.used)])

    far = response.resonance(modal, np.sqrt(0.5 * lam[0]))
    np.testing.assert_allclose(far.margin, 0.5, rtol=1e-6)
    assert bool(far.safe) and int(far.nearest) == 0

    square = lam[1] * (1 - 1e-3)
    near = response.resonance(modal, np.sqrt(square))
    np.testing.assert_allclose(near.margin, 1e-3, rtol=1e-4)
    assert int(near.nearest) == 1 and bool(near.covered) and not bool(near.safe)
    u, info = response.solve(rho, {"angular_frequency": jnp.sqrt(square)})
    assert bool(info.converged)
    mode = modal.modes[1]
    static_part = float(jnp.sum(mode * response.dynamics.elasticity.loads))
    part = float(jnp.sum(mode * response.dynamics.stiffness(u, rho)))
    np.testing.assert_allclose(part, static_part / float(near.margin), rtol=1e-3)

    beyond = response.resonance(modal, np.sqrt(3.0 * lam[-1]))
    assert not bool(beyond.covered) and not bool(beyond.safe)


def test_exactly_at_a_resonance_nothing_passes_as_a_result() -> None:
    """Sistema singular: ou o solve se perde (NaN), ou a distância acusa a ressonância."""
    response = _clamped((8, 4))
    rho = jnp.asarray(_design((8, 4)))
    modal = response.dynamics.solve(rho)
    omega = response.dynamics.frequencies(modal)[0]
    check = response.resonance(modal, omega)
    assert float(check.margin) < 1e-12 and not bool(check.safe)
    u, info = response.solve(rho, {"angular_frequency": omega})
    if not bool(info.converged):
        assert not bool(jnp.any(jnp.isfinite(u)))


def test_invalid_arguments_are_rejected() -> None:
    dyn = _clamped((8, 4)).dynamics
    with pytest.raises(ValueError, match="min_margin"):
        HarmonicResponse(dyn, 1.0, min_margin=0.0)
    elastic = dyn.elasticity
    moved = LinearElasticity(
        elastic.grid, dirichlet=np.asarray(elastic.dirichlet_mask), dirichlet_value=0.1
    )
    with pytest.raises(ValueError, match="prescrito"):
        HarmonicResponse(StructuralDynamics(moved), 1.0)
    with pytest.raises(ValueError, match="não aceita"):
        _clamped((8, 4)).solve(jnp.ones((8, 4)), {"temperature": jnp.ones(())})
