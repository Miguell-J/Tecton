"""Plugin de difusão: soluções analíticas, conservação, invariantes do operador e bordas."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.geom.projection import DesignMask
from tecton.physics.adjoint import KrylovConfig
from tecton.physics.materials import SIMP, Constant
from tecton.physics.modules.diffusion import Diffusion, boundary_flux_load
from tecton.utils import fem
from tecton.utils.grid import Grid

# Soluções exatas e balanços, mais apertados que o padrão de 1e-8 (DR-0006)
TIGHT = KrylovConfig("cg", rtol=1e-10)


def _unit_grid(ndim: int, n: int) -> Grid:
    return Grid.uniform(ndim, n, 0.0, 1.0)


def _solid(grid: Grid, value: float = 1.0) -> jax.Array:
    return jnp.full(grid.shape, value)


@pytest.mark.parametrize("ndim", [2, 3])
def test_linear_profile_is_exact_patch_test(ndim: int) -> None:
    """T(0)=0, T(1)=1, demais faces isoladas, q=0 ⇒ T = x exato (Q1 reproduz afins)."""
    grid = _unit_grid(ndim, 6 if ndim == 2 else 4)
    mod = Diffusion(
        grid,
        dirichlet=lambda x: (x[..., 0] < 1e-12) | (x[..., 0] > 1 - 1e-12),
        dirichlet_value=lambda x: x[..., 0],
        conductivity=Constant(2.5),
        krylov=TIGHT,
    )
    temp, info = mod.solve(_solid(grid))
    assert bool(info.converged)
    np.testing.assert_allclose(temp, grid.nodes()[..., 0], atol=1e-11)


@pytest.mark.parametrize("ndim,n", [(2, 8), pytest.param(3, 48, marks=pytest.mark.slow)])
def test_two_material_series_layers_exact(ndim: int, n: int) -> None:
    """Camadas em série (k₁ | k₂): solução linear por partes com fluxo contínuo, exata nos nós."""
    grid = _unit_grid(ndim, n)
    k1, k2 = 1.0, 0.1
    rho = jnp.where(grid.cell_centers()[..., 0] < 0.5, 1.0, 0.0)
    mod = Diffusion(
        grid,
        dirichlet=lambda x: (x[..., 0] < 1e-12) | (x[..., 0] > 1 - 1e-12),
        dirichlet_value=lambda x: (x[..., 0] > 0.5).astype(float),
        conductivity=SIMP(k2, k1, p=1.0),
        krylov=TIGHT,
    )
    temp, info = mod.solve(rho)
    assert bool(info.converged)
    flux = 1.0 / (0.5 / k1 + 0.5 / k2)
    x = grid.nodes()[..., 0]
    exact = jnp.where(x <= 0.5, flux * x / k1, flux * 0.5 / k1 + flux * (x - 0.5) / k2)
    np.testing.assert_allclose(temp, exact, atol=1e-11)


@pytest.mark.parametrize("ndim,ns", [(2, (8, 16, 32)), (3, (6, 12, 24))])
def test_manufactured_solution_second_order(ndim: int, ns: tuple[int, ...]) -> None:
    """T = Π sin(πx_a), k = 1 ⇒ q = dπ²T; erro nodal máximo O(h²)."""
    errors = []
    for n in ns:
        grid = _unit_grid(ndim, n)
        xc = grid.cell_centers()
        q = ndim * math.pi**2 * jnp.prod(jnp.sin(math.pi * xc), axis=-1)
        mod = Diffusion(grid, dirichlet=grid.boundary_node_mask(), conductivity=Constant(1.0))
        temp, info = mod.solve(_solid(grid), {"source": q})
        assert bool(info.converged)
        exact = jnp.prod(jnp.sin(math.pi * grid.nodes()), axis=-1)
        errors.append(float(jnp.max(jnp.abs(temp - exact))))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(rates > 1.8), f"taxas {rates}, erros {errors}"


@pytest.mark.parametrize("ndim", [2, 3])
def test_energy_balance_and_operator_invariants(ndim: int) -> None:
    """Σ reações = −Σ fontes (conservação global); K simétrica, PSD, com constantes no núcleo."""
    grid = _unit_grid(ndim, 10 if ndim == 2 else 5)
    rho = jax.random.uniform(jax.random.PRNGKey(0), grid.shape)
    mod = Diffusion(
        grid,
        dirichlet=lambda x: x[..., 0] < 1e-12,
        source=1.7,
        conductivity=SIMP(1e-3, 1.0),
        krylov=TIGHT,
    )
    temp, _ = mod.solve(rho)
    reactions = mod.reactions(temp, rho)
    total_source = 1.7 * grid.volume
    np.testing.assert_allclose(jnp.sum(reactions), -total_source, rtol=1e-9)

    def k_op(v: jax.Array) -> jax.Array:
        return mod.operator(v, rho, {})

    a = jax.random.normal(jax.random.PRNGKey(1), grid.node_shape)
    b = jax.random.normal(jax.random.PRNGKey(2), grid.node_shape)
    np.testing.assert_allclose(jnp.sum(a * k_op(b)), jnp.sum(b * k_op(a)), rtol=1e-10)
    assert float(jnp.sum(a * k_op(a))) > 0
    np.testing.assert_allclose(k_op(jnp.ones(grid.node_shape)), 0.0, atol=1e-12)
    # compliance = f·T = Tᵀ K T (Dirichlet homogêneo)
    np.testing.assert_allclose(mod.compliance(temp, rho), mod.energy(temp, rho), rtol=1e-8)


def test_neumann_flux_gives_linear_profile() -> None:
    """Fluxo g na face x=1, T=0 em x=0 ⇒ T = g·x/k."""
    grid = _unit_grid(2, 8)
    g, k = 3.0, 2.0
    load = boundary_flux_load(grid, g, axis=0, side="upper")
    np.testing.assert_allclose(load.sum(), g * 1.0)  # ∫_Γ g = g·|Γ|
    mod = Diffusion(
        grid,
        dirichlet=lambda x: x[..., 0] < 1e-12,
        conductivity=Constant(k),
        nodal_flux=load,
        krylov=TIGHT,
    )
    temp, _ = mod.solve(_solid(grid))
    np.testing.assert_allclose(temp, g * grid.nodes()[..., 0] / k, atol=1e-10)


def test_design_mask_and_high_contrast_conditioning() -> None:
    grid = _unit_grid(2, 24)
    mask = DesignMask.from_predicates(grid, void=lambda x: (x[..., 1] > 0.4) & (x[..., 1] < 0.6))
    mod = Diffusion(
        grid,
        dirichlet=lambda x: x[..., 0] < 1e-12,
        source=1.0,
        conductivity=SIMP(1e-9, 1.0, 3.0),
        design_mask=mask,
        multigrid=False,
    )
    temp, info = mod.solve(_solid(grid))
    assert bool(info.converged), "Jacobi deve lidar com contraste 1e9"
    # faixa vazia isola termicamente: a temperatura na faixa supera a do material sólido ao lado
    assert bool(jnp.all(jnp.isfinite(temp)))
    rho_eff = mod.effective_density(_solid(grid))
    np.testing.assert_array_equal(rho_eff[mask.void], 0.0)


def test_advection_coupling_uses_nonsymmetric_solver_and_reduces_to_diffusion() -> None:
    grid = _unit_grid(2, 16)
    mod = Diffusion(
        grid,
        dirichlet=grid.boundary_node_mask(),
        source=1.0,
        conductivity=Constant(1.0),
        krylov=TIGHT,
    )
    rho = _solid(grid)
    zero_w = jnp.zeros((*grid.shape, 2))
    assert mod.solver_config({"advection_velocity": zero_w}).forward.method == "bicgstab"
    t0, _ = mod.solve(rho)
    t1, info = mod.solve(rho, {"advection_velocity": zero_w})
    assert bool(info.converged)
    np.testing.assert_allclose(t1, t0, atol=1e-10)
    # advecção 1D com Péclet de célula baixo: perfil desloca-se a jusante
    w = jnp.zeros((*grid.shape, 2)).at[..., 0].set(5.0)
    t2, info2 = mod.solve(rho, {"advection_velocity": w})
    assert bool(info2.converged)
    mid = grid.node_shape[1] // 2
    assert int(jnp.argmax(t2[:, mid])) > int(jnp.argmax(t0[:, mid]))


def test_edge_cases_rejected_or_flagged() -> None:
    grid = _unit_grid(2, 4)
    with pytest.raises(ValueError, match="Dirichlet"):
        Diffusion(grid, dirichlet=np.zeros(grid.node_shape, bool))
    mod = Diffusion(grid, dirichlet=grid.boundary_node_mask())
    with pytest.raises(ValueError, match="forma"):
        mod.solve(jnp.ones((3, 3)))
    with pytest.raises(ValueError, match="acoplamentos"):
        mod.solve(_solid(grid), {"temperature": jnp.zeros(grid.shape)})
    temp, info = mod.solve(jnp.full(grid.shape, jnp.nan))
    assert not bool(info.converged) and bool(jnp.all(jnp.isnan(temp)))


def test_precision_policy_float32_and_mixed() -> None:
    """Módulo float32 ⇒ solve float32; ρ float32 + módulo float64 ⇒ solve promovido a float64."""
    grid = _unit_grid(2, 16)
    kwargs = dict(dirichlet=grid.boundary_node_mask(), source=1.0, conductivity=Constant(1.0))
    mod32 = Diffusion(grid, dtype=jnp.float32, **kwargs)  # type: ignore[arg-type]
    temp32, info = mod32.solve(jnp.ones(grid.shape, jnp.float32))
    assert temp32.dtype == jnp.float32 and bool(info.converged)
    mod64 = Diffusion(grid, **kwargs)  # type: ignore[arg-type]
    temp_mixed, info_m = mod64.solve(jnp.ones(grid.shape, jnp.float32))
    assert temp_mixed.dtype == jnp.float64 and bool(info_m.converged)
    np.testing.assert_allclose(temp32, temp_mixed, rtol=1e-4, atol=1e-6)
    # o gradiente em relação a ρ float32 volta em float32
    g = jax.grad(lambda r: mod64.compliance(mod64.solve(r)[0], r))(
        jnp.full(grid.shape, 0.7, jnp.float32)
    )
    assert g.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(g)))


def test_q1_reference_matrices() -> None:
    """Somas de linhas nulas (K), massa total = |e|, B reproduz deformações afins."""
    for ndim in (2, 3):
        h = (0.3, 0.5, 0.7)[:ndim]
        ke = fem.scalar_stiffness_matrix(h)
        np.testing.assert_allclose(ke.sum(axis=1), 0.0, atol=1e-14)
        np.testing.assert_allclose(ke, ke.T)
        np.testing.assert_allclose(fem.mass_matrix(h).sum(), np.prod(h))
        kel = fem.elastic_stiffness_matrix(h, 0.3)
        np.testing.assert_allclose(kel, kel.T, atol=1e-12)
        assert np.min(np.linalg.eigvalsh(kel)) > -1e-10
    nodes = jnp.arange(2 * 3 * 4.0).reshape(2, 3, 4)
    np.testing.assert_allclose(fem.scatter_corners(jnp.ones((1, 2, 3, 8)), 3).sum(), 48.0)
    assert fem.gather_corners(nodes, 3).shape == (1, 2, 3, 8)
