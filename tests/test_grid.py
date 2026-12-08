"""Testes da malha estruturada agnóstica à dimensão (``utils/grid.py``)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.utils.grid import Grid, default_float_dtype, validate_ndim


@pytest.mark.parametrize("ndim", [2, 3])
def test_coordinates_and_metadata(ndim: int) -> None:
    shape = (4, 6, 5)[:ndim]
    lower = (-1.0, 0.0, 2.0)[:ndim]
    upper = (1.0, 3.0, 2.5)[:ndim]
    g = Grid(shape, lower, upper)
    assert g.ndim == ndim
    assert g.node_shape == tuple(n + 1 for n in shape)
    assert g.num_cells == int(np.prod(shape)) and g.num_nodes == int(np.prod(g.node_shape))
    h = np.array(g.spacing)
    np.testing.assert_allclose(h, (np.array(upper) - np.array(lower)) / np.array(shape))
    assert math.isclose(g.cell_volume, float(np.prod(h)))
    assert math.isclose(g.volume, g.cell_volume * g.num_cells)

    c = g.cell_centers()
    assert c.shape == (*shape, ndim) and c.dtype == default_float_dtype()
    assert bool(jnp.all(c > jnp.asarray(lower))) and bool(jnp.all(c < jnp.asarray(upper)))
    nodes = g.nodes()
    assert nodes.shape == (*g.node_shape, ndim)
    # extremos exatos (sem erro de arredondamento acumulado)
    assert float(nodes[(-1,) * ndim][0]) == upper[0]
    assert float(nodes[(0,) * ndim][-1]) == lower[-1]
    for a in range(ndim):
        f = g.face_centers(a)
        assert f.shape == (*g.face_shape(a), ndim)


@pytest.mark.parametrize("ndim", [2, 3])
def test_midpoint_quadrature_is_exact_for_affine_fields(ndim: int) -> None:
    g = Grid.uniform(ndim, 7, -0.5, 1.5)
    x = g.cell_centers()
    coeff = jnp.arange(1.0, ndim + 1.0)
    f = 0.3 + x @ coeff
    # ∫ (0.3 + c·x) dx sobre [-0.5, 1.5]^d = vol·(0.3 + c·centro)
    exact = g.volume * (0.3 + float(jnp.sum(coeff)) * 0.5)
    np.testing.assert_allclose(g.integrate(f), exact, rtol=1e-13)
    pts, w = g.quadrature()
    np.testing.assert_allclose(jnp.sum((0.3 + pts @ coeff) * w), exact, rtol=1e-13)


def test_stratified_quadrature_is_unbiased_and_inside_cells() -> None:
    g = Grid.uniform(2, 16)
    centers, _ = g.quadrature()
    keys = jax.random.split(jax.random.PRNGKey(0), 200)
    est = []
    for k in keys:
        pts, w = g.stratified_quadrature(k)
        assert bool(jnp.all(jnp.abs(pts - centers) <= 0.5 * g.min_spacing + 1e-15))
        est.append(float(jnp.sum(jnp.exp(pts[:, 0]) * pts[:, 1] ** 2 * w)))
    exact = (math.e - 1 / math.e) * (2.0 / 3.0)
    assert abs(np.mean(est) - exact) < 4 * np.std(est) / math.sqrt(len(est)) + 1e-12


def test_boundary_masks_and_predicates() -> None:
    g = Grid.uniform(2, (4, 3))
    full = g.boundary_node_mask()
    assert full.sum() == 2 * 5 + 2 * 4 - 4
    left = g.boundary_node_mask(axis=0, side="lower")
    assert left.sum() == 4 and bool(left[0].all())
    cells = g.cell_mask(lambda x: x[..., 0] > 0)
    assert cells.shape == g.shape and cells.sum() == 6
    with pytest.raises(ValueError, match="forma"):
        g.node_mask(lambda x: np.ones(3, bool))
    with pytest.raises(ValueError, match="side"):
        g.boundary_node_mask(side="left")
    with pytest.raises(ValueError, match="eixo"):
        g.face_shape(2)


def test_grid_is_hashable_and_static_for_jit() -> None:
    g1, g2 = Grid.uniform(2, 8), Grid.uniform(2, 8)
    assert g1 == g2 and hash(g1) == hash(g2)
    calls = []

    def f(x: jax.Array, grid: Grid) -> jax.Array:
        calls.append(1)
        return grid.integrate(x)

    jf = jax.jit(f, static_argnums=1)
    x = jnp.ones(g1.shape)
    jf(x, g1)
    jf(x, g2)  # mesma grade ⇒ sem recompilação
    assert len(calls) == 1


@pytest.mark.parametrize(
    "kwargs,exc",
    [
        ({"shape": (4,), "lower": (0.0,), "upper": (1.0,)}, ValueError),  # 1D degenerada
        ({"shape": (2, 2, 2, 2), "lower": 0.0, "upper": 1.0}, ValueError),  # 4D
        ({"shape": (0, 4), "lower": 0.0, "upper": 1.0}, ValueError),  # eixo vazio
        ({"shape": (4, 4), "lower": (0.0, 1.0), "upper": (1.0, 1.0)}, ValueError),  # extensão nula
        ({"shape": (4, 4), "lower": (0.0, 0.0), "upper": (math.inf, 1.0)}, ValueError),
        ({"shape": (4, 4), "lower": (0.0, math.nan), "upper": (1.0, 1.0)}, ValueError),
        ({"shape": (4.0, 4), "lower": 0.0, "upper": 1.0}, TypeError),
        ({"shape": (4, 4), "lower": (0.0,), "upper": (1.0, 1.0)}, ValueError),
    ],
)
def test_invalid_grids_are_rejected(kwargs: dict, exc: type) -> None:  # type: ignore[type-arg]
    with pytest.raises(exc):
        Grid(**kwargs)


def test_single_cell_axis_and_integrate_shape_check() -> None:
    g = Grid.uniform(3, (1, 1, 1), 0.0, 2.0)
    assert g.cell_centers().shape == (1, 1, 1, 3)
    np.testing.assert_allclose(g.cell_centers()[0, 0, 0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        g.integrate(jnp.ones((2, 1, 1)))
    with pytest.raises(TypeError):
        validate_ndim(True)  # bool não é dimensão


def test_float32_coordinates() -> None:
    g = Grid.uniform(2, 5)
    assert g.cell_centers(jnp.float32).dtype == jnp.float32
    assert g.quadrature(jnp.float32)[1].dtype == jnp.float32
