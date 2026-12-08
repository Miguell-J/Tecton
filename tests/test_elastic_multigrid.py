"""Ciclo V da elasticidade (opcional; DR-0004, alternativa B): simetria, positividade, cota do
suavizador, igualdade com o protótipo de referência e equivalência do solve e do gradiente."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.materials import SIMP
from tecton.physics.modules.elastic_multigrid import (
    MultigridOptions,
    level_shapes,
    smoothing_bound,
)
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.utils import fem
from tecton.utils.grid import Grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import mg_prototype as mg


def _module(multigrid: Any = False, shape: tuple[int, ...] = (16, 8)) -> LinearElasticity:
    nd = len(shape)
    upper = (2.0, 1.0) if nd == 2 else (2.0, 1.0, 1.0)
    grid = Grid(shape, (0.0,) * nd, upper)
    nodes = grid.nodes_np()
    fixed = np.zeros((*grid.node_shape, nd), bool)
    if nd == 2:
        fixed[..., 0] = np.isclose(nodes[..., 0], 0.0)
        fixed[..., 1] = np.isclose(nodes[..., 0], 2.0) & np.isclose(nodes[..., 1], 0.0)
        load = nodal_point_load(grid, (0.0, 1.0), (0.0, -1.0))
    else:
        fixed[np.isclose(nodes[..., 0], 0.0)] = True
        load = nodal_point_load(grid, (2.0, 0.5, 0.5), (0.0, -1.0, 0.0))
    return LinearElasticity(
        grid,
        dirichlet=fixed,
        loads=load,
        youngs=SIMP(1e-4, 1.0, 3.0),
        poisson=0.3,
        model="plane_stress" if nd == 2 else None,
        multigrid=multigrid,
    )


def _frame(shape: tuple[int, ...]) -> jax.Array:
    """Quadro de barras sólidas sobre fundo quase vazio (contraste alto, membros de 2 células)."""
    index = np.indices(shape)
    near = [(i % 8 < 2) for i in index]
    solid = np.sum(near, axis=0) >= len(shape) - 1
    return jnp.asarray(np.where(solid, 1.0, 0.02))


def test_default_keeps_the_diagonal_preconditioner() -> None:
    module = _module()
    assert module.multigrid is None
    rho = _frame(module.grid.shape)
    pre = module.preconditioner(rho, {}, jnp.asarray(3.0), module.initial_state())
    assert not callable(pre) and pre.shape == (*module.grid.node_shape, 2)


@pytest.mark.parametrize("shape", [(16, 8), (8, 4, 4)])
@pytest.mark.parametrize("coarse", ["exact", "jacobi"])
def test_cycle_is_symmetric_and_positive(shape: tuple[int, ...], coarse: str) -> None:
    module = _module(MultigridOptions(coarse_solver=coarse), shape)  # type: ignore[arg-type]
    assert module.multigrid is not None
    rng = np.random.default_rng(0)
    rho = jnp.asarray(np.where(rng.random(shape) > 0.5, 1.0, 0.0))  # contraste 1e4, sem estrutura
    cycle = module.multigrid.build(module.material(rho, 3.0))
    u, v = (jnp.asarray(rng.standard_normal((*module.grid.node_shape, len(shape)))) for _ in range(2))
    mu, mv = cycle(u), cycle(v)
    assert float(jnp.vdot(u, mu)) > 0.0 and float(jnp.vdot(v, mv)) > 0.0
    assert float(jnp.vdot(v, mu)) == pytest.approx(float(jnp.vdot(u, mv)), rel=1e-9)


@pytest.mark.parametrize(
    "spacing,model", [((0.1, 0.1), "plane_stress"), ((0.1, 0.25), "plane_strain"), ((0.1, 0.2, 0.15), None)]
)
def test_reference_element_bounds_the_smoother(spacing: tuple[float, ...], model: str | None) -> None:
    """λmax(D⁻¹A) ≤ μ do elemento de referência, para densidade e apoios quaisquer."""
    nd = len(spacing)
    ke = fem.elastic_stiffness_matrix(spacing, 0.3, model)
    bound = smoothing_bound(ke)
    rng = np.random.default_rng(1)
    shape = (6, 5) if nd == 2 else (3, 3, 2)
    stiffness = 10.0 ** rng.uniform(-4, 0, shape)
    free = rng.random((*(n + 1 for n in shape), nd)) > 0.15
    mask = free.reshape(-1)
    a = mg.assemble(stiffness, ke)[mask][:, mask].toarray()
    scale = 1.0 / np.sqrt(np.diag(a))
    largest = np.linalg.eigvalsh(a * np.outer(scale, scale))[-1]
    assert largest <= bound * (1 + 1e-12)


def test_cycle_equals_the_reference_prototype() -> None:
    module = _module(True)
    assert module.multigrid is not None
    shape = module.grid.shape
    assert level_shapes(shape) == [(16, 8), (8, 4), (4, 2)]
    stiffness = module.material(_frame(shape), 3.0)
    cycle = module.multigrid.build(stiffness)
    free = ~np.asarray(module.dirichlet_mask)
    levels = mg.build_hierarchy(
        np.asarray(stiffness), np.asarray(module.stiffness_ref), free, "B", omega=module.multigrid.omega
    )
    rng = np.random.default_rng(2)
    r = np.where(free, rng.standard_normal(free.shape), 0.0)
    mine = np.asarray(cycle(jnp.asarray(r)))[free]
    reference = mg.v_cycle(levels, r[free], 1)
    np.testing.assert_allclose(mine, reference, rtol=1e-9, atol=1e-12 * np.abs(reference).max())


def test_solve_and_gradient_agree_with_the_diagonal_preconditioner() -> None:
    plain, multi = _module(), _module(True)
    rho = _frame(plain.grid.shape)
    u_plain, info_plain = plain.solve(rho, penalty=3.0)
    u_multi, info_multi = multi.solve(rho, penalty=3.0)
    assert bool(info_plain.converged) and bool(info_multi.converged)
    np.testing.assert_allclose(
        np.asarray(u_multi), np.asarray(u_plain), rtol=1e-6, atol=1e-8 * float(jnp.abs(u_plain).max())
    )
    assert 2 * int(info_multi.krylov_iterations) < int(info_plain.krylov_iterations)

    def compliance(module: LinearElasticity) -> Any:
        return lambda r: module.compliance(module.solve(r, penalty=3.0)[0], r, penalty=3.0)

    g_plain = np.asarray(jax.grad(compliance(plain))(rho))
    g_multi = np.asarray(jax.grad(compliance(multi))(rho))
    np.testing.assert_allclose(g_multi, g_plain, rtol=1e-5, atol=1e-7 * np.abs(g_plain).max())


def test_grids_and_supports_that_cannot_be_coarsened_are_rejected() -> None:
    with pytest.raises(ValueError, match="engrossada"):
        _module(True, (15, 8))
    grid = Grid((16, 8), (0.0, 0.0), (2.0, 1.0))
    fixed = np.zeros((*grid.node_shape, 2), bool)
    fixed[0, :, 0] = True
    fixed[1, 0, 1] = True  # apoio pontual num nó que não existe na grade grossa
    load = nodal_point_load(grid, (0.0, 1.0), (0.0, -1.0))
    with pytest.raises(ValueError, match="corpo rígido"):
        LinearElasticity(grid, dirichlet=fixed, loads=load, model="plane_stress", multigrid=True)
    LinearElasticity(
        grid,
        dirichlet=fixed,
        loads=load,
        model="plane_stress",
        multigrid=MultigridOptions(coarse_solver="jacobi"),
    )
