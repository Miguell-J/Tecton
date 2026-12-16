"""Render a surface mesh (STL) to PNG images, off screen.

Usage::

    python tools/render_design.py out/ex05_design.stl out/render

Writes ``<prefix>-1.png``, ``<prefix>-2.png`` and ``<prefix>-3.png``: three views of the mesh as
exported, with smooth shading. Nothing is computed or changed; needs PyVista.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pyvista as pv


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    mesh = pv.read(argv[1])
    prefix = Path(argv[2])
    prefix.parent.mkdir(parents=True, exist_ok=True)
    views = [((1.0, -1.6, 0.9), "front"), ((-1.3, -1.2, 1.1), "back"), ((0.4, -0.6, 2.0), "top")]
    centre = mesh.center
    reach = mesh.length
    for number, (direction, _) in enumerate(views, 1):
        plotter = pv.Plotter(off_screen=True, window_size=(1600, 1100))
        plotter.set_background("#DCE0E5", top="#F3F4F6")
        plotter.add_mesh(
            mesh, color="#8A93A0", smooth_shading=True, split_sharp_edges=True, specular=0.35,
            specular_power=24, ambient=0.25, diffuse=0.8,
        )
        position = tuple(c + 1.35 * reach * d for c, d in zip(centre, direction, strict=True))
        plotter.camera_position = (position, centre, (0.0, 0.0, 1.0))
        plotter.enable_shadows()
        plotter.screenshot(f"{prefix}-{number}.png")
        plotter.close()
    print(f"{mesh.n_cells} faces, bounds {tuple(round(b, 3) for b in mesh.bounds)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
