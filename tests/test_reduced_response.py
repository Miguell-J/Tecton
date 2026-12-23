"""Resposta reduzida (DR-0007, §4.5): contra a resposta completa, com o limite do erro."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.eigen import EigenConfig
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.harmonic_response import HarmonicResponse
from tecton.physics.modules.reduced_response import ReducedResponse, reduce_response
from tecton.physics.modules.structural_dynamics import StructuralDynamics
from tecton.utils.grid import Grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from vibration_prototype import frame_design


def _model(stiff: bool) -> tuple[HarmonicResponse, jax.Array]:
    """Uma das duas estruturas da DR-0007, §2.1, com uma força vertical no meio da ponta."""
    grid = Grid((32, 16), (0.0, 0.0), (2.0, 1.0))
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 2)
    )
    load = nodal_point_load(grid, (2.0, 0.5), (0.0, -1.0))
    dyn = StructuralDynamics(
        LinearElasticity(grid, dirichlet=clamp, loads=load), eigen=EigenConfig(modes=4, max_modes=8)
    )
    return HarmonicResponse(dyn), jnp.asarray(frame_design(16, 1.0, 0.0, stiff))


def _reduced(stiff: bool) -> tuple[ReducedResponse, np.ndarray]:
    response, rho = _model(stiff)
    modal = response.dynamics.solve(rho)
    lam = 1.0 / np.asarray(modal.inverse_squares[: int(modal.info.used)])
    return reduce_response(response, rho, modal), lam


@pytest.mark.parametrize("stiff", [False, True], ids=["treliça", "triângulo"])
def test_curve_against_full_solves(stiff: bool) -> None:
    """Entre as ressonâncias, o erro medido fica entre os dois limites da teoria."""
    reduced, lam = _reduced(stiff)
    response, rho = reduced.response, reduced.rho
    squares = np.concatenate(
        ([0.3 * lam[0], 0.9 * lam[0]], 0.5 * (lam[:-1] + lam[1:]), [1.1 * lam[-1]])
    )
    sweep = reduced.sweep(jnp.sqrt(squares), response.dynamic_compliance)
    solve = jax.jit(lambda w: response.solve(rho, {"angular_frequency": w}))
    known = float(reduced.modal.inverse_squares[len(lam) - 1] * reduced.modal.info.next_ratio)
    checked = 0
    for i, square in enumerate(squares):
        if square * known >= 1.0:
            continue
        exact, info = solve(jnp.sqrt(square))
        assert bool(info.converged)
        approx = reduced.state(np.sqrt(square))
        gap = approx - exact
        error = float(jnp.sum(gap * response.dynamics.stiffness(gap, rho))) ** 0.5
        size = float(jnp.sum(approx * response.dynamics.stiffness(approx, rho))) ** 0.5
        bound = float(sweep.error_bound[i])
        assert error / size <= bound * 1.01 + 1e-5
        assert error / size >= bound * (1.0 - square * known) * 0.99 - 1e-5
        np.testing.assert_allclose(sweep.values[i], response.dynamic_compliance(approx), rtol=1e-10)
        full = response.residual(approx, rho, {"angular_frequency": np.sqrt(square)})
        np.testing.assert_allclose(sweep.residual[i], jnp.linalg.norm(full), rtol=1e-8)
        checked += 1
    assert checked >= 4


def test_static_state_is_exact_and_matters() -> None:
    """Parada, a aproximação é a solução estática, mesmo quando os modos dizem pouco dela."""
    reduced, _ = _reduced(True)
    exact, _ = reduced.response.dynamics.elasticity.solve(reduced.rho)
    np.testing.assert_allclose(reduced.state(0.0), exact, atol=1e-6 * float(jnp.abs(exact).max()))
    assert float(reduced.static_share) > 0.9  # a força cai fora do triângulo


def test_frequencies_out_of_range_are_not_trusted() -> None:
    """Perto de uma ressonância, além dos modos conhecidos e com erro acima da tolerância."""
    reduced, lam = _reduced(False)
    omega = jnp.sqrt(jnp.asarray([0.5 * lam[0], lam[1] * (1 + 1e-3), 40.0 * lam[-1]]))
    sweep = reduced.sweep(omega, reduced.response.mean_square)
    np.testing.assert_array_equal(sweep.trusted, [True, False, False])
    np.testing.assert_array_equal(sweep.covered, [True, True, False])
    assert np.isinf(float(sweep.error_bound[2]))
    strict = reduced.sweep(omega[:1], reduced.response.mean_square, rtol=1e-9)
    assert not bool(strict.trusted[0])


def test_force_that_excites_only_known_modes() -> None:
    """f = K φ_1: não há parte estática de fora, e a resposta é φ_1 / (1 − ω²μ_1)."""
    response, rho = _model(False)
    modal = response.dynamics.solve(rho)
    force = response.dynamics.stiffness(modal.modes[0], rho)
    reduced = reduce_response(response, rho, modal, {"force": force})
    assert float(reduced.static_share) == 0.0
    square = 0.5 / float(modal.inverse_squares[0])
    expected = 2.0 * modal.modes[0]
    np.testing.assert_allclose(
        reduced.state(np.sqrt(square)), expected, atol=1e-6 * float(jnp.abs(expected).max())
    )


def test_gradient_through_the_reduced_model_is_refused() -> None:
    response, rho = _model(False)
    modal = response.dynamics.solve(rho)

    def through_design(r: jax.Array) -> jax.Array:
        return jnp.sum(reduce_response(response, r, modal).state(0.01) ** 2)

    with pytest.raises(TypeError, match="não tem gradiente"):
        jax.grad(through_design)(rho)
