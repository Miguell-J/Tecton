"""Transferências entre campos (acoplamentos): gradiente por célula, força de Lorentz, empuxo."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.adjoint import KrylovConfig
from tecton.physics.materials import SIMP
from tecton.physics.modules.diffusion import Diffusion
from tecton.physics.modules.transfers import buoyancy_force, cell_gradient, lorentz_force
from tecton.utils.grid import Grid


@pytest.mark.parametrize("shape,upper", [((5, 4), (2.0, 1.0)), ((3, 4, 2), (1.0, 2.0, 0.5))])
def test_cell_gradient_is_exact_for_linear_fields(shape: tuple[int, ...], upper: tuple[float, ...]) -> None:
    grid = Grid(shape, (0.0,) * len(shape), upper)
    slope = np.array([1.3, -0.7, 2.1][: len(shape)])
    field = jnp.asarray(grid.nodes_np() @ slope + 0.4)
    gradient = cell_gradient(field, grid.spacing)
    assert gradient.shape == (*shape, len(shape))
    np.testing.assert_allclose(gradient, np.broadcast_to(slope, gradient.shape), atol=1e-12)


def test_lorentz_force_is_the_cross_product() -> None:
    rng = np.random.default_rng(0)
    current = rng.standard_normal((4, 3, 2))
    force = np.asarray(lorentz_force(jnp.asarray(current), 1.7))
    padded = np.concatenate([current, np.zeros((4, 3, 1))], axis=-1)
    expected = np.cross(padded, np.array([0.0, 0.0, 1.7]))
    np.testing.assert_allclose(force, expected[..., :2], atol=1e-12)
    np.testing.assert_allclose(np.sum(force * current, axis=-1), 0.0, atol=1e-12)  # não realiza trabalho
    current3 = rng.standard_normal((2, 3, 2, 3))
    field3 = np.array([0.3, -1.1, 0.8])
    np.testing.assert_allclose(
        lorentz_force(jnp.asarray(current3), jnp.asarray(field3)), np.cross(current3, field3), atol=1e-12
    )
    with pytest.raises(ValueError, match="componentes"):
        lorentz_force(jnp.zeros((2, 2, 4)), 1.0)


def test_buoyancy_lifts_warm_fluid() -> None:
    temperature = jnp.asarray(np.full((4, 5), 2.0))  # nodal, mais quente que a referência
    force = np.asarray(buoyancy_force(temperature, (0.0, -9.8), 0.1, reference=1.5))
    assert force.shape == (3, 4, 2)
    np.testing.assert_allclose(force[..., 0], 0.0, atol=1e-15)
    np.testing.assert_allclose(force[..., 1], 0.1 * 0.5 * 9.8, rtol=1e-12)  # para cima


def test_cell_flux_of_a_uniform_conductor() -> None:
    grid = Grid((8, 4), (0.0, 0.0), (2.0, 1.0))
    module = Diffusion(
        grid,
        dirichlet=lambda x: (x[..., 0] < 1e-12) | (x[..., 0] > 2.0 - 1e-12),
        dirichlet_value=lambda x: np.where(x[..., 0] < 1e-12, 3.0, 1.0),
        source=0.0,
        conductivity=SIMP(1e-3, 1.0, 1.0),
        krylov=KrylovConfig("cg", rtol=1e-10),  # solução exata; o padrão é 1e-8 (DR-0006)
    )
    rho = jnp.ones(grid.shape)
    potential, info = module.solve(rho)
    assert bool(info.converged)
    flux = module.cell_flux(potential, rho)
    np.testing.assert_allclose(flux[..., 0], 1.0 * (3.0 - 1.0) / 2.0, rtol=1e-8)  # −k ∇T, de quente a frio
    np.testing.assert_allclose(flux[..., 1], 0.0, atol=1e-10)
