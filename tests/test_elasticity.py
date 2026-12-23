"""Plugin de elasticidade linear: testes de patch exatos, modos rígidos, balanços e bordas."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.geom.projection import DesignMask
from tecton.physics.adjoint import KrylovConfig
from tecton.physics.materials import SIMP, Constant
from tecton.physics.modules.diffusion import boundary_flux_load
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.utils.grid import Grid

E, NU = 2.0, 0.3
# Soluções exatas e balanços, mais apertados que o padrão de 1e-8 (DR-0006)
TIGHT = KrylovConfig("cg", maxiter=5000, rtol=1e-10)


def _box(ndim: int, n: int = 4) -> Grid:
    return Grid.uniform(ndim, n, 0.0, 1.0)


def _roller_supports(grid: Grid) -> np.ndarray:
    """u_a = 0 na face x_a = 0 (roletes de simetria): remove os modos rígidos sem restringir
    a contração de Poisson."""
    nodes = grid.nodes_np()
    return np.stack([np.isclose(nodes[..., a], 0.0) for a in range(grid.ndim)], axis=-1)


def _traction_load(grid: Grid, sigma: float) -> np.ndarray:
    load = np.zeros((*grid.node_shape, grid.ndim))
    load[..., 0] = boundary_flux_load(grid, sigma, axis=0, side="upper")
    return load


@pytest.mark.parametrize(
    "ndim,model,strain_factor",
    [(2, "plane_stress", 1.0), (2, "plane_strain", 1.0 - NU**2), (3, "3d", 1.0)],
)
def test_uniaxial_tension_patch_test_exact(ndim: int, model: str, strain_factor: float) -> None:
    grid = _box(ndim)
    sigma = 0.7
    mod = LinearElasticity(
        grid,
        dirichlet=_roller_supports(grid),
        loads=_traction_load(grid, sigma),
        youngs=Constant(E),
        poisson=NU,
        model=model,
        krylov=TIGHT,
    )
    disp, info = mod.solve(jnp.ones(grid.shape))
    assert bool(info.converged)
    x = grid.nodes()
    ex = sigma / E * strain_factor
    lateral = -NU * sigma / E * (1.0 + NU if model == "plane_strain" else 1.0)
    np.testing.assert_allclose(disp[..., 0], ex * x[..., 0], atol=1e-11)
    for a in range(1, ndim):
        np.testing.assert_allclose(disp[..., a], lateral * x[..., a], atol=1e-11)
    vm = mod.von_mises(disp)
    # EPD: σ_zz = νσ ⇒ σ_vm = σ√(1 − ν + ν²); EPT/3D uniaxial: σ_vm = σ
    expected_vm = sigma * np.sqrt(1 - NU + NU**2) if model == "plane_strain" else sigma
    np.testing.assert_allclose(vm, expected_vm, rtol=1e-9)


@pytest.mark.parametrize("ndim", [2, 3])
def test_rigid_body_modes_in_kernel_and_operator_spd(ndim: int) -> None:
    grid = _box(ndim, 3)
    mod = LinearElasticity(
        grid, dirichlet=_roller_supports(grid), youngs=SIMP(1e-3, 1.0), poisson=NU
    )
    rho = jax.random.uniform(jax.random.PRNGKey(0), grid.shape)
    x = grid.nodes()
    modes = [jnp.zeros((*grid.node_shape, ndim)).at[..., a].set(1.0) for a in range(ndim)]
    rot = jnp.zeros((*grid.node_shape, ndim)).at[..., 0].set(-x[..., 1]).at[..., 1].set(x[..., 0])
    modes.append(rot)
    for m in modes:
        np.testing.assert_allclose(mod.operator(m, rho), 0.0, atol=1e-12)
    a = jax.random.normal(jax.random.PRNGKey(1), (*grid.node_shape, ndim))
    b = jax.random.normal(jax.random.PRNGKey(2), (*grid.node_shape, ndim))
    np.testing.assert_allclose(
        jnp.sum(a * mod.operator(b, rho)), jnp.sum(b * mod.operator(a, rho)), rtol=1e-10
    )
    assert float(jnp.sum(a * mod.operator(a, rho))) > 0


@pytest.mark.parametrize(
    "ndim,model,factor", [(2, "plane_stress", 1.0), (2, "plane_strain", 1.0 + NU), (3, "3d", 1.0)]
)
def test_free_thermal_expansion_exact(ndim: int, model: str, factor: float) -> None:
    """ΔT uniforme com apoios mínimos ⇒ u = (1+ν)^{[EPD]} α ΔT x e tensão nula."""
    grid = _box(ndim)
    alpha, d_t = 1e-2, 3.0
    mod = LinearElasticity(
        grid,
        dirichlet=_roller_supports(grid),
        youngs=Constant(E),
        poisson=NU,
        model=model,
        thermal_expansion=alpha,
        reference_temperature=1.0,
        krylov=TIGHT,
    )
    temp = jnp.full(grid.node_shape, 1.0 + d_t)
    disp, _ = mod.solve(jnp.ones(grid.shape), {"temperature": temp})
    np.testing.assert_allclose(disp, factor * alpha * d_t * grid.nodes(), atol=1e-12)
    np.testing.assert_allclose(
        mod.stress(disp, coupled={"temperature": temp})[..., :2], 0.0, atol=1e-10
    )


@pytest.mark.parametrize("ndim", [2, 3])
def test_force_balance_with_body_force(ndim: int) -> None:
    grid = Grid.uniform(ndim, 6 if ndim == 2 else 3, 0.0, 1.0)
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, ndim)
    )
    g = np.zeros(ndim)
    g[-1] = -2.0
    point = nodal_point_load(grid, (1.0,) * ndim, (0.5,) + (0.0,) * (ndim - 1))
    mod = LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=point,
        body_force=tuple(g),
        youngs=SIMP(1e-3, 1.0),
        krylov=TIGHT,
    )
    rho = jnp.full(grid.shape, 0.8)
    extra = jnp.zeros((*grid.shape, ndim)).at[..., 0].set(0.25)
    disp, info = mod.solve(rho, {"body_force": extra})
    assert bool(info.converged)
    reactions = mod.reactions(disp, rho, {"body_force": extra})
    total_applied = point.sum(axis=tuple(range(ndim))) + (g + np.eye(ndim)[0] * 0.25) * grid.volume
    # tolerância compatível com o critério do CG (rtol = 1e-10 sobre ‖f‖)
    np.testing.assert_allclose(
        jnp.sum(reactions, axis=tuple(range(ndim))), -total_applied, rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        mod.compliance(disp, rho, {"body_force": extra}),
        2 * mod.strain_energy(disp, rho),
        rtol=1e-8,
    )


def test_design_mask_fixed_regions_zero_sensitivity() -> None:
    grid = Grid((12, 4), (0.0, 0.0), (3.0, 1.0))
    mask = DesignMask.from_predicates(
        grid,
        solid=lambda x: x[..., 0] > 2.75,
        void=lambda x: (x[..., 1] > 0.75) & (x[..., 0] < 2.5),
    )
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 2)
    )
    mod = LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=nodal_point_load(grid, (3.0, 0.0), (0.0, -1.0)),
        design_mask=mask,
    )

    def compliance(rho: jax.Array) -> jax.Array:
        disp, _ = mod.solve(rho)
        return mod.compliance(disp, rho)

    rho = jnp.full(grid.shape, 0.5)
    grad = jax.grad(compliance)(rho)
    np.testing.assert_array_equal(grad[~mask.free], 0.0)
    assert float(jnp.max(jnp.abs(grad[mask.free]))) > 0
    np.testing.assert_array_equal(mod.effective_density(rho)[mask.solid], 1.0)


def test_edge_cases() -> None:
    grid = _box(2, 3)
    with pytest.raises(ValueError, match="Dirichlet"):
        LinearElasticity(grid, dirichlet=np.zeros((*grid.node_shape, 2), bool))
    with pytest.raises(ValueError, match="Poisson"):
        LinearElasticity(grid, dirichlet=_roller_supports(grid), poisson=0.5)
    with pytest.raises(ValueError):
        LinearElasticity(
            Grid.uniform(3, 2), dirichlet=lambda x: x[..., 0] < 1e-9, model="plane_stress"
        )
    # máscara nodal (sem eixo de componentes) vale para todas as componentes
    mod = LinearElasticity(grid, dirichlet=lambda x: np.isclose(x[..., 0], 0.0))
    assert mod.dirichlet_mask.shape == (*grid.node_shape, 2)
    assert bool(jnp.all(mod.dirichlet_mask[0])) and not bool(jnp.any(mod.dirichlet_mask[1:]))
    # densidade NaN ⇒ não convergência sinalizada (estado envenenado), nunca um resultado "plausível"
    disp, info = mod.solve(jnp.full(grid.shape, jnp.nan))
    assert not bool(info.converged) and bool(jnp.all(jnp.isnan(disp)))
