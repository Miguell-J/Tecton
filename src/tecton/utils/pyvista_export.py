"""Exportação VTK dos desenhos 2D/3D, com campos físicos na grade computacional."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from tecton.geom.export import TriangleMesh
from tecton.utils.grid import Grid


def _pyvista() -> ModuleType:
    try:
        import pyvista
    except ImportError as exc:
        raise ImportError("Instale o extra opcional com pip install -e '.[pyvista]'") from exc
    return pyvista


def _image(grid: Grid, density: np.ndarray) -> Any:
    from scipy.ndimage import label

    padding = 3 - grid.ndim
    image = _pyvista().ImageData(
        dimensions=(*grid.node_shape, *(1,) * padding),
        spacing=(*grid.spacing, *(1.0,) * padding),
        origin=(*grid.lower, *(0.0,) * padding),
    )
    image.cell_data["density"] = density.ravel(order="F")
    labels, _ = label(density > 0.5)  # vizinhança por faces em ambas as dimensões
    image.cell_data["component_id"] = labels.ravel(order="F")
    return image


def export_planar(
    path: Path, grid: Grid, density: np.ndarray, sdf: np.ndarray, field: np.ndarray, name: str
) -> None:
    """Exporta a grade 2D com os campos nativos por célula ou por nó."""
    if grid.ndim != 2 or density.shape != grid.shape or sdf.shape != grid.shape:
        raise ValueError("densidade e SDF devem ter a forma da grade 2D")
    image = _image(grid, density)
    image.cell_data["sdf"] = sdf.ravel(order="F")
    if field.shape == grid.node_shape:
        image.point_data[name] = field.ravel(order="F")
    elif field.shape == grid.shape:
        image.cell_data[name] = field.ravel(order="F")
    else:
        raise ValueError("campo físico incompatível com a grade")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def export_design(
    out: Path,
    grid: Grid,
    density: np.ndarray,
    displacement: np.ndarray,
    von_mises: np.ndarray,
    mesh: TriangleMesh,
) -> None:
    """Salva o volume, a malha exata extraída e uma vista isométrica da tensão."""
    pv = _pyvista()
    if grid.ndim != 3 or density.shape != grid.shape or von_mises.shape != grid.shape:
        raise ValueError("densidade e tensão devem ter a forma da grade 3D")
    if displacement.shape != (*grid.node_shape, 3):
        raise ValueError("deslocamento deve conter um vetor 3D por nó")
    volume = _image(grid, density)
    volume.cell_data["von_mises"] = von_mises.ravel(order="F")
    volume.point_data["displacement"] = displacement.reshape((-1, 3), order="F")
    out.mkdir(parents=True, exist_ok=True)
    volume.save(out / "ex05_fields.vti")

    faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)).ravel()
    surface = pv.PolyData(mesh.vertices, faces)
    if surface.n_points:
        fields = volume.cell_data_to_point_data()
        # A exportação CAD fecha as formas nas paredes; pontos de fechamento podem
        # ficar fora da grade. Atribua-lhes o campo da parede mais próxima.
        coords = np.clip(surface.points, grid.lower, grid.upper)
        sample = pv.PolyData(coords).sample(fields)
        surface.point_data["von_mises"] = sample.point_data["von_mises"]
    surface.save(out / "ex05_design.vtp")
    plotter = pv.Plotter(off_screen=True, window_size=(1200, 800))
    try:
        plotter.set_background("white")
        if surface.n_cells:
            plotter.add_mesh(
                surface,
                scalars="von_mises",
                cmap="viridis",
                smooth_shading=True,
                scalar_bar_args={
                    "title": "von Mises",
                    "color": "black",
                    "vertical": True,
                    "position_x": 0.87,
                    "position_y": 0.20,
                    "width": 0.09,
                    "height": 0.60,
                },
            )
        else:
            plotter.add_mesh(volume.outline(), color="gray")
        plotter.add_axes()
        plotter.view_isometric()
        plotter.show(screenshot=str(out / "ex05_pyvista.png"), auto_close=False)
    finally:
        plotter.close()
