"""Ciclo V opcional da elasticidade e da difusão (DR-0004, alternativa B): simetria, positividade,
cota do suavizador, escolha dos níveis, igualdade com o protótipo de referência e equivalência do
solve e do gradiente com o pré-condicionador diagonal."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.geom.projection import DesignMask
from tecton.physics.adjoint import KrylovConfig
from tecton.physics.materials import SIMP, Constant
from tecton.physics.modules.diffusion import Diffusion
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.q1_multigrid import (
    MultigridOptions,
    constrains_kernel,
    level_shapes,
    smoothing_bound,
)
from tecton.utils import fem
from tecton.utils.grid import Grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import mg_prototype as mg


def _elastic(
    multigrid: Any = False,
    shape: tuple[int, ...] = (16, 8),
    krylov: KrylovConfig | None = None,
) -> LinearElasticity:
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
        krylov=krylov,
        multigrid=multigrid,
    )


def _diffusion(
    multigrid: Any = False,
    shape: tuple[int, ...] = (16, 16),
    krylov: KrylovConfig | None = None,
) -> Diffusion:
    grid = Grid(shape, (0.0,) * len(shape), (1.0,) * len(shape))
    return Diffusion(
        grid,
        dirichlet=lambda x: np.isclose(x[..., 0], 0.0),
        source=Constant(1.0),
        conductivity=SIMP(1e-3, 1.0, 3.0),
        krylov=krylov,
        multigrid=multigrid,
    )


def _frame(shape: tuple[int, ...]) -> jax.Array:
    """Quadro de barras sólidas sobre fundo quase vazio (contraste alto, membros de 2 células)."""
    near = [(i % 8 < 2) for i in np.indices(shape)]
    solid = np.sum(near, axis=0) >= len(shape) - 1
    return jnp.asarray(np.where(solid, 1.0, 0.02))


def _build(
    case: str, multigrid: Any, shape: tuple[int, ...], krylov: KrylovConfig | None = None
) -> Any:
    build = _elastic if case == "elasticity" else _diffusion
    return build(multigrid, shape, krylov)


CASES = [("elasticity", (16, 8)), ("elasticity", (8, 4, 4)), ("diffusion", (16, 16)), ("diffusion", (8, 8, 8))]


def test_default_is_multigrid_where_the_grid_allows() -> None:
    """Decisão DR-0004: o ciclo V é o padrão; Jacobi onde a grade não pode ser engrossada."""
    for build, coarsenable, odd in ((_elastic, (16, 8), (15, 8)), (_diffusion, (16, 16), (15, 15))):
        assert build("auto", coarsenable).multigrid is not None
        assert build("auto", odd).multigrid is None  # sem erro: a escolha é feita na construção
        plain = build(False, coarsenable)
        assert plain.multigrid is None
        rho = _frame(coarsenable)
        state = plain.initial_state()
        pre = plain.preconditioner(rho, {}, jnp.asarray(3.0), state)
        assert not callable(pre) and pre.shape == state.shape
        with pytest.raises(ValueError, match="desconhecida"):
            build("sempre", coarsenable)
    grid = Grid((16, 16), (0.0, 0.0), (1.0, 1.0))
    module = Diffusion(grid, dirichlet=lambda x: np.isclose(x[..., 0], 0.0), source=Constant(1.0))
    assert module.multigrid is not None  # sem argumento: o padrão é "auto"


def test_default_converges_at_contrast_1e9_with_a_void_band() -> None:
    """O caso de contraste extremo de ``test_diffusion``, agora com o pré-condicionador padrão."""
    grid = Grid((24, 24), (0.0, 0.0), (1.0, 1.0))
    mask = DesignMask.from_predicates(grid, void=lambda x: (x[..., 1] > 0.4) & (x[..., 1] < 0.6))
    module = Diffusion(
        grid,
        dirichlet=lambda x: x[..., 0] < 1e-12,
        source=1.0,
        conductivity=SIMP(1e-9, 1.0, 3.0),
        design_mask=mask,
    )
    assert module.multigrid is not None
    temp, info = module.solve(jnp.ones(grid.shape))
    assert bool(info.converged)
    assert bool(jnp.all(jnp.isfinite(temp)))


@pytest.mark.parametrize("case,shape", CASES)
@pytest.mark.parametrize("coarse", ["exact", "jacobi"])
def test_cycle_is_symmetric_and_positive(case: str, shape: tuple[int, ...], coarse: str) -> None:
    module = _build(case, MultigridOptions(coarse_solver=coarse), shape)  # type: ignore[arg-type]
    rng = np.random.default_rng(0)
    rho = jnp.asarray(np.where(rng.random(shape) > 0.5, 1.0, 0.0))  # contraste alto, sem estrutura
    cycle = module.multigrid.build(module.material(rho, 3.0))
    state = module.initial_state()
    u, v = (jnp.asarray(rng.standard_normal(state.shape)) for _ in range(2))
    mu, mv = cycle(u), cycle(v)
    assert mu.shape == state.shape
    assert float(jnp.vdot(u, mu)) > 0.0 and float(jnp.vdot(v, mv)) > 0.0
    assert float(jnp.vdot(v, mu)) == pytest.approx(float(jnp.vdot(u, mv)), rel=1e-9)


@pytest.mark.parametrize(
    "spacing,model",
    [
        ((0.1, 0.1), "plane_stress"),
        ((0.1, 0.25), "plane_strain"),
        ((0.1, 0.2, 0.15), None),
        ((0.1, 0.25), "scalar"),
        ((0.1, 0.2, 0.15), "scalar"),
    ],
)
def test_reference_element_bounds_the_smoother(spacing: tuple[float, ...], model: str | None) -> None:
    """λmax(D⁻¹A) ≤ μ do elemento de referência, para coeficiente e apoios quaisquer."""
    nd = len(spacing)
    scalar = model == "scalar"
    ke = fem.scalar_stiffness_matrix(spacing) if scalar else fem.elastic_stiffness_matrix(spacing, 0.3, model)
    bound = smoothing_bound(ke)
    rng = np.random.default_rng(1)
    shape = (6, 5) if nd == 2 else (3, 3, 2)
    coefficient = 10.0 ** rng.uniform(-4, 0, shape)
    free = rng.random((*(n + 1 for n in shape), 1 if scalar else nd)) > 0.15
    mask = free.reshape(-1)
    a = mg.assemble(coefficient, ke)[mask][:, mask].toarray()
    scale = 1.0 / np.sqrt(np.diag(a))
    largest = np.linalg.eigvalsh(a * np.outer(scale, scale))[-1]
    assert largest <= bound * (1 + 1e-12)


def test_kernel_rule_decides_whether_supports_hold_the_body() -> None:
    fixed = np.zeros((17, 9, 2), bool)
    assert not constrains_kernel(fixed, (1.0, 1.0))
    fixed[0, :, 0] = True  # impede translação em x e rotação, não translação em y
    assert not constrains_kernel(fixed, (1.0, 1.0))
    fixed[2, 0, 1] = True
    assert constrains_kernel(fixed, (1.0, 1.0))
    pinned = np.zeros((9, 5, 5, 3), bool)
    pinned[0, 0, 0] = True  # um nó preso em 3D: as rotações ficam livres
    assert not constrains_kernel(pinned, (1.0, 1.0, 1.0))
    pinned[0] = True
    assert constrains_kernel(pinned, (1.0, 1.0, 1.0))
    scalar = np.zeros((5, 5, 1), bool)
    assert not constrains_kernel(scalar, (1.0, 1.0))
    scalar[3, 3, 0] = True
    assert constrains_kernel(scalar, (1.0, 1.0))


def test_coarsening_stops_where_supports_would_be_lost() -> None:
    assert level_shapes((16, 8)) == [(16, 8), (8, 4), (4, 2)]
    full = _elastic(True)
    assert full.multigrid is not None and full.multigrid.shapes == ((16, 8), (8, 4), (4, 2))
    grid = Grid((16, 8), (0.0, 0.0), (2.0, 1.0))
    load = nodal_point_load(grid, (0.0, 1.0), (0.0, -1.0))
    fixed = np.zeros((*grid.node_shape, 2), bool)
    fixed[0, :, 0] = True
    fixed[2, 0, 1] = True  # existe na primeira grade grossa (índice 1), some na segunda
    module = LinearElasticity(grid, dirichlet=fixed, loads=load, model="plane_stress", multigrid=True)
    assert module.multigrid is not None and module.multigrid.shapes == ((16, 8), (8, 4))
    fixed[2, 0, 1] = False
    fixed[1, 0, 1] = True  # nó de índice ímpar: some já na primeira grade grossa
    with pytest.raises(ValueError, match="engrossada"):
        LinearElasticity(grid, dirichlet=fixed, loads=load, model="plane_stress", multigrid=True)
    with pytest.raises(ValueError, match="engrossada"):
        _elastic(True, (15, 8))
    with pytest.raises(ValueError, match="max_coarse_unknowns"):
        _elastic(MultigridOptions(levels=2, max_coarse_unknowns=50))


@pytest.mark.parametrize("case,shape", [("elasticity", (16, 8)), ("diffusion", (16, 16))])
def test_cycle_equals_the_reference_prototype(case: str, shape: tuple[int, ...]) -> None:
    module = _build(case, True, shape)
    coefficient = module.material(_frame(shape), 3.0)
    cycle = module.multigrid.build(coefficient)
    free = ~np.asarray(module.dirichlet_mask)
    levels = mg.build_hierarchy(
        np.asarray(coefficient),
        np.asarray(module.stiffness_ref),
        free,
        "B",
        omega=module.multigrid.omega,
        max_levels=len(module.multigrid.shapes),
    )
    assert len(levels) == len(module.multigrid.shapes)
    rng = np.random.default_rng(2)
    r = np.where(free, rng.standard_normal(free.shape), 0.0)
    mine = np.asarray(cycle(jnp.asarray(r)))[free]
    reference = mg.v_cycle(levels, r[free], 1)
    np.testing.assert_allclose(mine, reference, rtol=1e-9, atol=1e-12 * np.abs(reference).max())


@pytest.mark.parametrize("case,shape", [("elasticity", (16, 8)), ("diffusion", (16, 16))])
def test_solve_and_gradient_agree_with_the_diagonal_preconditioner(
    case: str, shape: tuple[int, ...]
) -> None:
    # dois solves comparados a 1e-6 com contraste alto: mais apertado que o padrão (DR-0006)
    tight = KrylovConfig("cg", maxiter=5000, rtol=1e-10)
    plain, multi = _build(case, False, shape, tight), _build(case, True, shape, tight)
    rho = _frame(shape)
    u_plain, info_plain = plain.solve(rho, penalty=3.0)
    u_multi, info_multi = multi.solve(rho, penalty=3.0)
    assert bool(info_plain.converged) and bool(info_multi.converged)
    np.testing.assert_allclose(
        np.asarray(u_multi), np.asarray(u_plain), rtol=1e-6, atol=1e-8 * float(jnp.abs(u_plain).max())
    )
    assert 2 * int(info_multi.krylov_iterations) < int(info_plain.krylov_iterations)

    def compliance(module: Any) -> Any:
        if case == "elasticity":
            return lambda r: module.compliance(module.solve(r, penalty=3.0)[0], r, penalty=3.0)
        return lambda r: module.compliance(module.solve(r, penalty=3.0)[0], r)

    g_plain = np.asarray(jax.grad(compliance(plain))(rho))
    g_multi = np.asarray(jax.grad(compliance(multi))(rho))
    np.testing.assert_allclose(g_multi, g_plain, rtol=1e-5, atol=1e-7 * np.abs(g_plain).max())


def test_diffusion_with_advection_keeps_the_diagonal_preconditioner() -> None:
    module = _diffusion(True)
    rho = _frame(module.grid.shape)
    state = module.initial_state()
    wind = jnp.zeros((*module.grid.shape, 2))
    pre = module.preconditioner(rho, {"advection_velocity": wind}, jnp.asarray(3.0), state)
    assert not callable(pre)
    assert callable(module.preconditioner(rho, {}, jnp.asarray(3.0), state))
