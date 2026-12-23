"""Iterations of the elastic solve with thin members and high contrast (DR-0004, revision 9; change 0019).

Usage::

    python tools/measure_robustness.py --out measurement
    python tools/measure_robustness.py --large --out measurement      # sizes meant for a GPU

Each case is one static solve with the engine's default tolerance, with the multigrid cycle and with
the diagonal preconditioner. The designs are drawn: a braced tube, a lattice of straight bars and a
lattice of inclined bars, all with members of a given number of cells. "Contrast" is the stiffness of
the void over that of the solid. Nothing is optimised and no study result changes (class M0).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from tecton.physics.adjoint import KrylovConfig  # noqa: E402
from tecton.physics.materials import SIMP  # noqa: E402
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load  # noqa: E402
from tecton.utils.grid import Grid  # noqa: E402

MAXITER = 5000
SIZES = [(128, 64), (48, 24, 24)]
LARGE = [(512, 256), (96, 48, 48)]


def tube(shape: tuple[int, ...], thick: int) -> np.ndarray:
    """Walls on the lateral faces, closed by a rib at every width along the axis."""
    x = np.indices(shape)
    wall = np.zeros(shape, bool)
    for axis in range(1, len(shape)):
        wall |= (x[axis] < thick) | (x[axis] >= shape[axis] - thick)
    rib = (shape[0] - 1 - x[0]) % shape[1] < thick
    return np.where(wall | rib, 1.0, 0.0)


def lattice(shape: tuple[int, ...], thick: int) -> np.ndarray:
    """Straight bars along every axis, one bar in four, closed at the tip, where the load is."""
    x = np.indices(shape)
    bars = np.sum([i % (4 * thick) < thick for i in x], axis=0) >= len(shape) - 1
    return np.where(bars | (x[0] >= shape[0] - thick), 1.0, 0.0)


def inclined(shape: tuple[int, ...], thick: int) -> np.ndarray:
    """Plates at 45 degrees in the plane of the first two axes, both ways, closed at the tip."""
    i, j = np.indices(shape)[:2]
    period = shape[1] // 2
    wide = 2 * thick  # measured along an axis; at least two cells, or the bar hangs by its corners
    solid = ((i + j) % period < wide) | ((i - j) % period < wide) | (i >= shape[0] - wide)
    return np.where(solid, 1.0, 0.0)


DESIGNS = {"tube": tube, "straight lattice": lattice, "inclined lattice": inclined}


def solver(shape: tuple[int, ...], contrast: float, multigrid: bool) -> Any:
    nd = len(shape)
    h = 1.0 / shape[1]
    grid = Grid(shape, (0.0,) * nd, tuple(n * h for n in shape))
    fixed = np.broadcast_to(np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, nd))
    tip = (grid.upper[0], *(0.5 * u for u in grid.upper[1:]))
    module = LinearElasticity(
        grid,
        dirichlet=fixed,
        loads=nodal_point_load(grid, tip, (0.0, -1.0) + (0.0,) * (nd - 2)),
        youngs=SIMP(contrast, 1.0, 3.0),
        krylov=KrylovConfig(method="cg", maxiter=MAXITER),
        multigrid=multigrid,
    )

    @jax.jit
    def run(rho: jax.Array) -> Any:
        disp, info = module.solve(rho, penalty=3.0)
        return info.krylov_iterations, info.converged, module.compliance(disp, rho, penalty=3.0)

    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--large", action="store_true", help="add the sizes meant for a GPU")
    parser.add_argument("--smoke", action="store_true", help="one tiny case, to check the tool")
    parser.add_argument("--out", type=Path, default=Path("measurement"))
    args = parser.parse_args()
    sizes = [(16, 8)] if args.smoke else SIZES + (LARGE if args.large else [])
    contrasts = [1e-4] if args.smoke else [1e-2, 1e-4, 1e-6, 1e-9]
    thicknesses = [1] if args.smoke else [1, 2, 4]

    rows: list[dict[str, Any]] = []
    for shape in sizes:
        for contrast in contrasts:
            runs = {name: solver(shape, contrast, name == "multigrid") for name in ("multigrid", "diagonal")}
            for thick in thicknesses:
                for design, draw in DESIGNS.items():
                    density = draw(shape, thick)
                    row: dict[str, Any] = {
                        "cells": " x ".join(map(str, shape)),
                        "contrast": contrast,
                        "thickness": thick,
                        "design": design,
                        "solid": float(density.mean()),
                    }
                    for name, run in runs.items():
                        started = time.perf_counter()
                        try:
                            its, ok, work = jax.block_until_ready(run(jnp.asarray(density)))
                            row[name] = {"iterations": int(its), "converged": bool(ok), "compliance": float(work)}
                        except Exception as err:  # one failing case must not lose the others
                            row[name] = {"error": f"{type(err).__name__}: {err}"[:300]}
                        row[name]["seconds"] = time.perf_counter() - started
                    rows.append(row)
                    print(json.dumps(row), flush=True)

    def cell(entry: dict[str, Any]) -> str:
        if "error" in entry:
            return "failed"
        return str(entry["iterations"]) if entry["converged"] else f"lost ({entry['iterations']})"

    lines = [
        "# Elastic solve with thin members and high contrast",
        "",
        f"Device `{jax.devices()[0]}`, JAX {jax.__version__}, float64, conjugate gradients, at most {MAXITER}",
        "iterations. Iterations of one static solve. Members have the given number of cells across;",
        '"lost" means that the tolerance was not reached and the engine returned no result.',
        "",
        "| Cells | Design | Members (cells) | Solid | Contrast | Multigrid | Diagonal |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['cells']} | {r['design']} | {r['thickness']} | {r['solid']:.2f} | {r['contrast']:.0e} "
            f"| {cell(r['multigrid'])} | {cell(r['diagonal'])} |"
        )
    apart = [
        abs(r["multigrid"]["compliance"] / r["diagonal"]["compliance"] - 1)
        for r in rows
        if r["multigrid"].get("converged") and r["diagonal"].get("converged")
    ]
    if apart:
        lines += ["", f"Where both converged ({len(apart)} cases), the compliances agree to {max(apart):.1e}."]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "robustness.json").write_text(json.dumps(rows), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
