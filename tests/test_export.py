"""Exportação CAD (Fase 4): Marching Squares/Cubes com tabelas geradas, malhas fechadas,
orientadas e sem faces degeneradas; escrita STL/OBJ/SVG."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.geom.export import (
    contour_diagnostics,
    extract_contour_2d,
    extract_isosurface,
    extract_sdf,
    marching_cubes_table,
    marching_squares_table,
    mesh_diagnostics,
    read_stl_binary,
    write_obj,
    write_stl,
    write_svg,
)
from tecton.geom.sdf import NeuralSDF, fit_sdf, sphere_sdf
from tecton.utils.grid import Grid

SHIFT = np.array([0.45, 0.0, 0.0])


def _grid3(n: int = 32) -> tuple[Grid, np.ndarray]:
    g = Grid.uniform(3, n, -1.0, 1.0)
    return g, g.nodes_np()


def _assert_closed_mesh(d: dict) -> None:  # type: ignore[type-arg]
    assert d["watertight"] and d["manifold"] and d["oriented"], d
    assert d["degenerate_faces"] == 0, d


def test_tables_are_complete_and_consistent() -> None:
    loops, edges = marching_cubes_table()
    assert loops.shape[0] == 256 and len(edges) == 12
    assert np.all(loops[0] < 0) and np.all(loops[255] < 0)
    assert np.all(loops[1:255, 0, 0] >= 0)  # todo caso misto gera ao menos um laço
    sq, _ = marching_squares_table()
    assert np.all(sq[0] < 0) and np.all(sq[15] < 0) and np.all(sq[1:15, 0, 0] >= 0)
    # selas (cantos diagonais com o mesmo sinal; bits na ordem lexicográfica (0,0),(0,1),(1,0),(1,1))
    assert np.all(sq[0b1001, 1] >= 0) and np.all(sq[0b0110, 1] >= 0)


def test_sphere_watertight_outward_and_accurate() -> None:
    g, x = _grid3(32)
    radius = 0.6
    d = mesh_diagnostics(mesh := extract_isosurface(np.linalg.norm(x, axis=-1) - radius, g))
    _assert_closed_mesh(d)
    assert d["euler_characteristic"] == 2 and d["components"] == 1
    assert d["volume"] > 0  # normais exteriores (orientação do sólido para fora)
    assert abs(d["volume"] / (4 / 3 * math.pi * radius**3) - 1) < 1e-2
    assert abs(d["area"] / (4 * math.pi * radius**2) - 1) < 1e-2
    r = np.linalg.norm(mesh.vertices, axis=1)
    assert np.max(np.abs(r - radius)) < 0.05 * g.min_spacing  # interpolação linear: O(h²)


def test_genus_and_components() -> None:
    g, x = _grid3(32)
    torus = np.sqrt((np.sqrt(x[..., 0] ** 2 + x[..., 1] ** 2) - 0.55) ** 2 + x[..., 2] ** 2) - 0.25
    dt = mesh_diagnostics(extract_isosurface(torus, g))
    _assert_closed_mesh(dt)
    assert dt["euler_characteristic"] == 0
    assert abs(dt["volume"] / (2 * math.pi**2 * 0.55 * 0.25**2) - 1) < 2e-2
    two = np.minimum(np.linalg.norm(x - SHIFT, axis=-1), np.linalg.norm(x + SHIFT, axis=-1)) - 0.3
    d2 = mesh_diagnostics(extract_isosurface(two, g))
    _assert_closed_mesh(d2)
    assert d2["components"] == 2 and d2["euler_characteristic"] == 4


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_fields_always_closed_and_oriented(seed: int) -> None:
    """Topologia arbitrária (inclui todos os casos ambíguos): sempre fechada e orientada."""
    g, _ = _grid3(20)
    field = np.random.default_rng(seed).normal(size=g.node_shape)
    _assert_closed_mesh(mesh_diagnostics(extract_isosurface(field, g)))


def test_exact_zero_at_nodes_gives_no_degenerate_faces() -> None:
    g, x = _grid3(16)
    plane = x[..., 0] - x[4, 0, 0, 0]  # φ = 0 exatamente numa camada de nós
    d = mesh_diagnostics(extract_isosurface(plane, g))
    _assert_closed_mesh(d)
    assert d["min_face_area"] > 1e-10


def test_close_boundary_flag() -> None:
    g, x = _grid3(16)
    touching = np.linalg.norm(x - [1.0, 0, 0], axis=-1) - 0.5  # corta a face x = 1
    _assert_closed_mesh(mesh_diagnostics(extract_isosurface(touching, g, close_boundary=True)))
    assert not mesh_diagnostics(extract_isosurface(touching, g, close_boundary=False))["watertight"]


def test_invalid_inputs_rejected() -> None:
    g, _ = _grid3(4)
    with pytest.raises(ValueError, match="NaN"):
        extract_isosurface(np.full(g.node_shape, np.nan), g)
    with pytest.raises(ValueError, match="forma"):
        extract_isosurface(np.zeros((3, 3, 3)), g)
    with pytest.raises(ValueError, match="3D"):
        extract_isosurface(np.zeros((5, 5)), Grid.uniform(2, 4))
    empty = mesh_diagnostics(extract_isosurface(np.ones(g.node_shape), g))
    assert empty["faces"] == 0 and not empty["watertight"]


def test_contour_2d_circle_and_saddles() -> None:
    g = Grid.uniform(2, 64, -1.0, 1.0)
    x = g.nodes_np()
    c = contour_diagnostics(extract_contour_2d(np.linalg.norm(x, axis=-1) - 0.6, g))
    assert c["closed"] and c["oriented"] and c["components"] == 1
    assert c["area"] > 0  # anti-horário em torno do sólido
    assert (
        abs(c["area"] / (math.pi * 0.36) - 1) < 5e-3
        and abs(c["length"] / (2 * math.pi * 0.6) - 1) < 5e-3
    )
    noise = contour_diagnostics(
        extract_contour_2d(np.random.default_rng(3).normal(size=g.node_shape), g)
    )
    assert noise["closed"] and noise["oriented"]


def test_writers_roundtrip(tmp_path: Path) -> None:
    g, x = _grid3(12)
    mesh = extract_isosurface(np.linalg.norm(x, axis=-1) - 0.6, g)
    stl = write_stl(mesh, tmp_path / "s.stl")
    tri = read_stl_binary(stl)
    np.testing.assert_allclose(tri, mesh.vertices[mesh.faces].astype(np.float32))
    assert stl.stat().st_size == 84 + 50 * len(mesh.faces)
    ascii_stl = write_stl(mesh, tmp_path / "a.stl", binary=False).read_text()
    assert ascii_stl.startswith("solid") and ascii_stl.count("facet normal") == len(mesh.faces)
    obj = write_obj(mesh, tmp_path / "m.obj").read_text()
    assert obj.count("\nf ") == len(mesh.faces)
    g2 = Grid.uniform(2, 16)
    contour = extract_contour_2d(np.linalg.norm(g2.nodes_np(), axis=-1) - 0.5, g2)
    assert write_obj(contour, tmp_path / "c.obj").read_text().count("\nl ") == len(contour.segments)
    assert write_svg(contour, tmp_path / "c.svg", g2).read_text().startswith("<svg")


def test_neural_sdf_export_is_watertight() -> None:
    g = Grid.uniform(3, 16, -1.0, 1.0)
    pts = g.cell_centers().reshape(-1, 3)
    model = NeuralSDF(3, key=jax.random.PRNGKey(0), width=32, depth=2, frequency_scale=0.5)
    model, _ = fit_sdf(model, sphere_sdf(jnp.zeros(3), 0.55), pts, steps=300)
    mesh = extract_sdf(model, g)
    d = mesh_diagnostics(mesh)  # type: ignore[arg-type]
    _assert_closed_mesh(d)
    assert d["components"] == 1 and d["euler_characteristic"] == 2


def test_annulus_signed_area_on_rectangular_grid() -> None:
    grid = Grid((96, 64), (-1.5, -1.0), (1.5, 1.0))
    radius = np.linalg.norm(grid.nodes_np() - [0.13, -0.09], axis=-1)
    inner, outer = 0.31, 0.71
    field = np.maximum(inner - radius, radius - outer)
    stats = contour_diagnostics(extract_contour_2d(field, grid))
    assert stats["closed"] and stats["oriented"]
    assert stats["components"] == 2
    assert stats["area"] == pytest.approx(math.pi * (outer**2 - inner**2), rel=0.005)


def test_hollow_sphere_signed_volume_on_rectangular_grid() -> None:
    grid = Grid((48, 40, 36), (-1.2, -1.0, -0.9), (1.2, 1.0, 0.9))
    radius = np.linalg.norm(grid.nodes_np() - [0.07, -0.11, 0.03], axis=-1)
    inner, outer = 0.31, 0.71
    field = np.maximum(inner - radius, radius - outer)
    stats = mesh_diagnostics(extract_isosurface(field, grid))
    _assert_closed_mesh(stats)
    assert stats["components"] == 2 and stats["euler_characteristic"] == 4
    assert stats["volume"] == pytest.approx(4 * math.pi / 3 * (outer**3 - inner**3), rel=0.01)
