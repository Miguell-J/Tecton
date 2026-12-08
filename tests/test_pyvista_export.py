"""Releitura dos campos físicos VTK em uma grade de origem e espaçamentos distintos."""

import numpy as np
import pytest

from tecton.geom.export import extract_isosurface
from tecton.utils.grid import Grid
from tecton.utils.pyvista_export import export_design


def test_roundtrip_and_render(tmp_path):
    pv = pytest.importorskip("pyvista")
    grid = Grid((8, 6, 4), (1.0, 2.0, 3.0), (3.0, 5.0, 7.0))
    nodes = grid.nodes_np()
    cells = grid.cell_centers_np()
    rho = (cells[..., 0] - 1.0) / 2.0
    stress = cells[..., 0] + 2 * cells[..., 1] + 3 * cells[..., 2]
    mesh = extract_isosurface(np.linalg.norm(nodes - [2.0, 3.5, 5.0], axis=-1) - 0.85, grid)
    export_design(tmp_path, grid, rho, nodes, stress, mesh)
    volume = pv.read(tmp_path / "ex05_fields.vti")
    np.testing.assert_allclose(volume.points, volume.point_data["displacement"])
    center = volume.cell_centers().points
    np.testing.assert_allclose(volume.cell_data["density"], (center[:, 0] - 1) / 2)
    np.testing.assert_allclose(volume.cell_data["von_mises"], center @ np.array([1, 2, 3]))
    surface = pv.read(tmp_path / "ex05_design.vtp")
    np.testing.assert_allclose(surface.points, mesh.vertices)
    np.testing.assert_array_equal(surface.faces.reshape(-1, 4)[:, 1:], mesh.faces)
    assert np.isfinite(surface["von_mises"]).all()
    assert (tmp_path / "ex05_pyvista.png").stat().st_size > 1000


@pytest.mark.parametrize("nodal", [True, False])
def test_planar_connected_labels_and_field_association(tmp_path, nodal):
    pv = pytest.importorskip("pyvista")
    from tecton.utils.pyvista_export import export_planar

    grid = Grid((3, 4), (-3.0, 2.0), (3.0, 6.0))
    rho = np.zeros(grid.shape)
    rho[0, 0] = rho[1, 1] = 1.0
    coords = grid.nodes_np() if nodal else grid.cell_centers_np()
    field = coords[..., 0] + 2 * coords[..., 1]
    path = tmp_path / "planar.vti"
    export_planar(path, grid, rho, 0.5 - rho, field, "field")
    image = pv.read(path)
    assert image.dimensions == (*grid.node_shape, 1)
    assert set(image.cell_data["component_id"]) == {0, 1, 2}
    xyz = image.points if nodal else image.cell_centers().points
    values = image.point_data if nodal else image.cell_data
    np.testing.assert_allclose(values["field"], xyz[:, 0] + 2 * xyz[:, 1])
