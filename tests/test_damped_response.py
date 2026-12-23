"""Resposta harmônica com amortecimento (DR-0009, §8): contra solves diretos, contra a soma sobre os
modos e nas próprias ressonâncias. As matrizes de referência são as de ``tools/vibration_prototype.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse.linalg as spla

from tecton.physics.adjoint import KrylovConfig
from tecton.physics.eigen import EigenConfig
from tecton.physics.materials import SIMP
from tecton.physics.modules.damped_response import DampedResponse, ProportionalDamping
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.harmonic_response import HarmonicResponse
from tecton.physics.modules.reduced_response import reduce_response
from tecton.physics.modules.structural_dynamics import StructuralDynamics
from tecton.utils.grid import Grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from vibration_prototype import LAWS, Problem, frame_design

LAW = LAWS["SIMP, mass cut below 0.1"]
RATIO = 0.02


def _undamped(shape: tuple[int, ...]) -> HarmonicResponse:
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


def _case(
    shape: tuple[int, ...], low: float = 0.02, ratio: float = RATIO
) -> tuple[DampedResponse, np.ndarray, Problem, np.ndarray]:
    """Resposta com a fração ``ratio`` nas frequências 1 e 4, densidade, matrizes e ω²."""
    undamped = _undamped(shape)
    rho = np.random.default_rng(11).uniform(low, 1.0, shape)
    problem = Problem(rho, undamped.grid.spacing, LAW)
    lam = problem.lowest(4)[0]
    first, last = np.sqrt(lam[[0, 3]])
    damping = ProportionalDamping.from_ratio(ratio, first, last)
    return DampedResponse(undamped, damping), rho, problem, lam


def _vector(problem: Problem, field: np.ndarray) -> np.ndarray:
    return np.asarray(field).reshape(-1)[problem.free.reshape(-1)]


def _complex(problem: Problem, state: np.ndarray) -> np.ndarray:
    return _vector(problem, state[0]) + 1j * _vector(problem, state[1])


def test_ratio_at_the_two_frequencies() -> None:
    damping = ProportionalDamping.from_ratio(0.03, 0.5, 2.0)
    np.testing.assert_allclose([damping.ratio(0.5), damping.ratio(2.0)], 0.03, rtol=1e-12)
    assert damping.ratio(1.0) < 0.03 < damping.ratio(4.0)
    assert ProportionalDamping.from_ratio(0.03, 0.7, 0.7).ratio(0.7) == pytest.approx(0.03)


@pytest.mark.parametrize("shape", [(16, 8), (8, 4, 4)])
def test_response_against_a_direct_solve(shape: tuple[int, ...]) -> None:
    """Parada, abaixo, na primeira e na segunda ressonâncias, entre elas, e acima da terceira."""
    response, rho, problem, lam = _case(shape)
    force = _vector(problem, np.asarray(response.dynamics.elasticity.loads))
    c = float(response.damping.mass) * problem.m + float(response.damping.stiffness) * problem.k
    solve = jax.jit(lambda w: response.solve(jnp.asarray(rho), {"angular_frequency": w}))
    for square in (
        0.0,
        0.5 * lam[0],
        lam[0],
        0.5 * (lam[0] + lam[1]),
        lam[1],
        0.5 * (lam[2] + lam[3]),
    ):
        u, info = solve(jnp.sqrt(square))
        assert bool(info.converged)
        matrix = problem.k - square * problem.m + 1j * np.sqrt(square) * c
        exact = spla.spsolve(matrix.tocsc(), force.astype(complex))
        error = np.linalg.norm(_complex(problem, np.asarray(u)) - exact) / np.linalg.norm(exact)
        assert error < 1e-5, f"ω² = {square}: {error:.1e}"


def test_response_is_the_sum_over_the_modes() -> None:
    """u = Σ φ_i (φ_i^T f) / (ω_i² − ω² + iω(α + βω_i²)), com todos os modos."""
    response, rho, problem, _ = _case((8, 4), low=0.15)  # massa positiva: M é invertível
    lam, modes = scipy.linalg.eigh(problem.k.toarray(), problem.m.toarray())
    force = _vector(problem, np.asarray(response.dynamics.elasticity.loads))
    alpha, beta = (float(c) for c in response.damping)
    for square in (lam[0], 0.5 * (lam[1] + lam[2])):
        omega = np.sqrt(square)
        u, info = response.solve(jnp.asarray(rho), {"angular_frequency": jnp.asarray(omega)})
        assert bool(info.converged)
        below = lam - square + 1j * omega * (alpha + beta * lam)
        expected = modes @ ((modes.T @ force) / below)
        np.testing.assert_allclose(
            _complex(problem, np.asarray(u)), expected, atol=1e-6 * np.abs(expected).max()
        )


def test_one_mode_at_its_resonance() -> None:
    """Sob f = Kφ₁ em ω₁, a resposta é −iφ₁/(2ζ): 1/(2ζ) vezes a estática, um quarto de ciclo
    atrasada."""
    response, rho, _, _ = _case((16, 8))
    dyn = response.dynamics
    modal = dyn.solve(jnp.asarray(rho))
    mode = modal.modes[0]
    coupled = {
        "angular_frequency": dyn.frequencies(modal)[0],
        "force": dyn.stiffness(mode, jnp.asarray(rho)),
    }
    u, info = response.solve(jnp.asarray(rho), coupled)
    assert bool(info.converged)
    size = float(jnp.abs(mode).max()) / (2 * RATIO)
    np.testing.assert_allclose(u[1], -mode / (2 * RATIO), atol=1e-5 * size)
    np.testing.assert_allclose(u[0], 0.0, atol=1e-5 * size)


def test_power_in_equals_power_lost() -> None:
    """Num ciclo, a força fornece −πf·u_i e o amortecimento gasta πω u^H C u."""
    response, rho, _, lam = _case((16, 8))
    dyn, density = response.dynamics, jnp.asarray(rho)
    alpha, beta = response.damping
    for square in (0.5 * lam[0], lam[0], 1.3 * lam[1]):
        omega = jnp.sqrt(square)
        u, _ = response.solve(density, {"angular_frequency": omega})
        lost = sum(
            jnp.sum(v * (alpha * dyn.mass(v, density) + beta * dyn.stiffness(v, density)))
            for v in u
        )
        given = -jnp.sum(dyn.elasticity.loads * u[1])
        np.testing.assert_allclose(given, omega * lost, rtol=1e-5)


def test_zero_damping_is_the_undamped_response() -> None:
    """Dos dois lados da primeira ressonância, na tolerância dos solves: os métodos são diferentes."""
    undamped = _undamped((16, 8))
    response = DampedResponse(undamped, ProportionalDamping(0.0, 0.0))
    rho = np.random.default_rng(11).uniform(0.02, 1.0, (16, 8))
    lam = Problem(rho, undamped.grid.spacing, LAW).lowest(2)[0]
    for square in (0.5 * lam[0], 0.5 * (lam[0] + lam[1])):
        coupled = {"angular_frequency": jnp.sqrt(square)}
        u, info = response.solve(jnp.asarray(rho), coupled)
        plain, _ = undamped.solve(jnp.asarray(rho), coupled)
        assert bool(info.converged)
        np.testing.assert_allclose(u[0], plain, atol=1e-6 * float(jnp.abs(plain).max()))
        assert float(jnp.abs(u[1]).max()) == 0.0
        np.testing.assert_allclose(response.mean_square(u), undamped.mean_square(plain), rtol=1e-5)


def test_derivatives_against_closed_forms() -> None:
    """Com g = f^T u complexo: dg/dα = −iω u^T M u, dg/dβ = −iω u^T K u e
    dg/dω = u^T(2ωM − iC)u, sem conjugar; na primeira ressonância."""
    response, rho, _, lam = _case((8, 4))
    dyn, density = response.dynamics, jnp.asarray(rho)
    omega = jnp.sqrt(lam[0])
    alpha, beta = response.damping

    def objective(w: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
        coupled = {"angular_frequency": w, "mass_damping": a, "stiffness_damping": b}
        u, _ = response.solve(density, coupled)
        return jnp.sum(dyn.elasticity.loads * (u[0] + 0.3 * u[1]))

    found = jax.grad(objective, argnums=(0, 1, 2))(omega, alpha, beta)
    u, _ = response.solve(density, {"angular_frequency": omega})
    z = u[0] + 1j * u[1]
    m = dyn.mass(u[0], density) + 1j * dyn.mass(u[1], density)
    k = dyn.stiffness(u[0], density) + 1j * dyn.stiffness(u[1], density)
    zmz, zkz = jnp.sum(z * m), jnp.sum(z * k)
    slopes = (
        2 * omega * zmz - 1j * (alpha * zmz + beta * zkz),
        -1j * omega * zmz,
        -1j * omega * zkz,
    )
    for got, slope in zip(found, slopes, strict=True):
        np.testing.assert_allclose(got, slope.real + 0.3 * slope.imag, rtol=1e-5)


def test_the_two_solvers_agree() -> None:
    """COCR contra GMRES, na ressonância: a mesma solução, e o COCR não precisa de mais iterações."""
    response, rho, _, lam = _case((16, 8))
    other = DampedResponse(
        response.undamped, response.damping, krylov=KrylovConfig("gmres", maxiter=3000, restart=50)
    )
    coupled = {"angular_frequency": jnp.sqrt(lam[0])}
    u, info = response.solve(jnp.asarray(rho), coupled)
    v, other_info = other.solve(jnp.asarray(rho), coupled)
    assert bool(info.converged) and bool(other_info.converged)
    np.testing.assert_allclose(u, v, atol=1e-6 * float(jnp.abs(v).max()))
    assert int(info.krylov_iterations) <= int(other_info.krylov_iterations)


def test_a_lost_solve_is_reported(capfd: pytest.CaptureFixture[str]) -> None:
    response, rho, _, lam = _case((16, 8))
    short = DampedResponse(
        response.undamped, response.damping, krylov=KrylovConfig("cocr", maxiter=3)
    )
    u, info = short.solve(jnp.asarray(rho), {"angular_frequency": jnp.sqrt(lam[0])})
    jax.effects_barrier()
    assert not bool(info.converged) and not bool(jnp.any(jnp.isfinite(u)))
    assert "[solve direto]" in capfd.readouterr().out


def test_near_a_resonance_the_result_is_accepted_with_its_dependence() -> None:
    """DR-0009, alternativa J: a mesma frequência é recusada sem amortecimento e aceita com ele; além
    dos modos conhecidos, recusada nos dois casos."""
    response, rho, _, _ = _case((16, 8))
    modal = response.dynamics.solve(jnp.asarray(rho))
    used = int(modal.info.used)
    lam = 1.0 / np.asarray(modal.inverse_squares[:used])
    near = np.sqrt(lam[1] * (1 - 1e-3))
    plain, damped = (r.resonance(modal, near) for r in (response.undamped, response))
    assert not bool(plain.safe) and bool(damped.safe)
    np.testing.assert_allclose(damped.margin, plain.margin)
    beyond = response.resonance(modal, np.sqrt(3.0 * lam[-1]))
    assert not bool(beyond.covered) and not bool(beyond.safe)
    lost = modal._replace(info=modal.info._replace(converged=jnp.asarray(False)))
    assert not bool(response.resonance(lost, near).safe)


def test_dependence_on_the_damping_value() -> None:
    """Um só modo na sua ressonância: −1. Num caso qualquer: contra diferenças finitas."""
    response, rho, _, lam = _case((16, 8))
    dyn, density = response.dynamics, jnp.asarray(rho)
    modal = dyn.solve(density)

    def amplitude(u: jax.Array) -> jax.Array:
        return jnp.sqrt(response.mean_square(u))

    alone = {
        "angular_frequency": dyn.frequencies(modal)[0],
        "force": dyn.stiffness(modal.modes[0], density),
    }
    _, dependence = response.damping_dependence(density, amplitude, alone)
    np.testing.assert_allclose(dependence, -1.0, atol=1e-4)

    alpha, beta = response.damping
    found = []
    for square in (0.3 * lam[0], 1.05 * lam[0]):
        coupled = {"angular_frequency": jnp.sqrt(square)}
        value, dependence = response.damping_dependence(density, amplitude, coupled)
        logs = []
        for scale in (1 + 1e-3, 1 - 1e-3):
            moved = {"mass_damping": scale * alpha, "stiffness_damping": scale * beta}
            logs.append(jnp.log(amplitude(response.solve(density, {**coupled, **moved})[0])))
        np.testing.assert_allclose(dependence, (logs[0] - logs[1]) / 2e-3, atol=2e-5)
        np.testing.assert_allclose(value, amplitude(response.solve(density, coupled)[0]), rtol=1e-6)
        found.append(float(dependence))
    assert abs(found[0]) < 0.01 and -1.0 < found[1] < -0.2


@pytest.mark.parametrize(
    "stiff,at_resonance", [(False, -0.999), (True, -0.009)], ids=["treliça", "triângulo"]
)
def test_reduced_curve_through_the_resonances(stiff: bool, at_resonance: float) -> None:
    """Nas ressonâncias e entre elas o erro fica dentro do limite, e a dependência do amortecimento é
    a da resposta completa; além dos modos conhecidos nada é confiável.

    ``at_resonance``: d ln(amplitude)/d ln ζ na primeira, por solves diretos em SciPy. No triângulo a
    força cai no material residual: a sua deformação local domina, e o modo quase não aparece."""
    grid = Grid((32, 16), (0.0, 0.0), (2.0, 1.0))
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 2)
    )
    elastic = LinearElasticity(
        grid, dirichlet=clamp, loads=nodal_point_load(grid, (2.0, 0.5), (0.0, -1.0))
    )
    dyn = StructuralDynamics(elastic, eigen=EigenConfig(modes=4, max_modes=8))
    rho = jnp.asarray(frame_design(16, 1.0, 0.0, stiff))
    modal = dyn.solve(rho)
    lam = 1.0 / np.asarray(modal.inverse_squares[: int(modal.info.used)])
    damping = ProportionalDamping.from_ratio(RATIO, np.sqrt(lam[0]), np.sqrt(lam[-1]))
    response = DampedResponse(HarmonicResponse(dyn), damping)
    reduced = reduce_response(response, rho, modal)

    def amplitude(u: jax.Array) -> jax.Array:
        return jnp.sqrt(response.mean_square(u))

    squares = np.concatenate(([0.0, 0.5 * lam[0]], lam[:3], 0.5 * (lam[:2] + lam[1:3])))
    omega = jnp.sqrt(jnp.asarray([*squares, 40.0 * lam[-1]]))
    sweep = reduced.sweep(omega, amplitude)
    solve = jax.jit(lambda w: response.solve(rho, {"angular_frequency": w}))

    def energy(u: jax.Array) -> float:
        return sum(float(jnp.sum(v * dyn.stiffness(v, rho))) for v in u) ** 0.5

    for i in range(len(squares)):
        exact, info = solve(omega[i])
        assert bool(info.converged)
        approx = reduced.state(omega[i])
        assert approx.shape == exact.shape
        error = energy(approx - exact) / energy(approx)
        assert error <= float(sweep.error_bound[i]) * 1.01 + 1e-5
        np.testing.assert_allclose(sweep.values[i], amplitude(approx), rtol=1e-10)
        full = response.residual(approx, rho, {"angular_frequency": omega[i]})
        load = jnp.linalg.norm(elastic.loads)
        # parada, a aproximação é exata e os dois resíduos são só arredondamento
        np.testing.assert_allclose(
            sweep.residual[i], jnp.linalg.norm(full) / load, rtol=1e-7, atol=1e-11
        )
    if not stiff:
        assert bool(sweep.trusted[2])  # na primeira ressonância
    _, dependence = response.damping_dependence(rho, amplitude, {"angular_frequency": omega[2]})
    np.testing.assert_allclose(sweep.damping_dependence[2], dependence, atol=5e-3)
    np.testing.assert_allclose(dependence, at_resonance, atol=2e-3)
    assert float(sweep.damping_dependence[0]) == 0.0
    assert not bool(sweep.covered[-1]) and not bool(sweep.trusted[-1])


def test_gradient_through_the_damped_reduced_model_is_refused() -> None:
    response, rho, _, _ = _case((8, 4))
    modal = response.dynamics.solve(jnp.asarray(rho))

    def through_design(r: jax.Array) -> jax.Array:
        return jnp.sum(reduce_response(response, r, modal).state(0.01) ** 2)

    def through_damping(alpha: jax.Array) -> jax.Array:
        coupled = {"mass_damping": alpha}
        reduced = reduce_response(response, jnp.asarray(rho), modal, coupled)
        return jnp.sum(reduced.state(0.01) ** 2)

    with pytest.raises(TypeError, match="não tem gradiente"):
        jax.grad(through_design)(jnp.asarray(rho))
    with pytest.raises(TypeError, match="não tem gradiente"):
        jax.grad(through_damping)(jnp.asarray(0.1))


def test_invalid_arguments_are_rejected() -> None:
    undamped = _undamped((8, 4))
    for ratio in (0.0, 1.0):
        with pytest.raises(ValueError, match="ratio"):
            ProportionalDamping.from_ratio(ratio, 1.0, 2.0)
    with pytest.raises(ValueError, match="positivas"):
        ProportionalDamping.from_ratio(0.02, 0.0, 2.0)
    with pytest.raises(ValueError, match="não negativas"):
        DampedResponse(undamped, ProportionalDamping(-1.0, 0.0))
    with pytest.raises(ValueError, match="não aceita"):
        DampedResponse(undamped, ProportionalDamping(0.1, 0.0)).solve(
            jnp.ones((8, 4)), {"temperature": jnp.ones(())}
        )
