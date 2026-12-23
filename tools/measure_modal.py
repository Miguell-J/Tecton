"""Modal analysis measured with the engine (change 0015): iterations, accuracy and false modes.

Runs in the workflow "Measurements", option ``modal``. It analyses drawn designs; it optimises nothing.
Times are of a processor, with compilation apart; they say nothing about a GPU.

    python tools/measure_modal.py --out measurement
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vibration_prototype import frame_design

from tecton.physics.eigen import EigenConfig
from tecton.physics.modules.elasticity import LinearElasticity
from tecton.physics.modules.structural_dynamics import StructuralDynamics
from tecton.utils.grid import Grid

HEADER = [
    "Compile (s) | Run (s) | Iterations | Modes | Largest residual | Orthogonality | First frequency |"
    " Aggregate | Largest void share | Weight of false modes | Ratio to the cleared design | Valid |",
    "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
]


def clamped(shape: tuple[int, ...], size: tuple[float, ...], multigrid: str | bool = "auto") -> StructuralDynamics:
    grid = Grid(shape, (0.0,) * len(shape), size)
    clamp = np.broadcast_to(np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, len(shape)))
    return StructuralDynamics(LinearElasticity(grid, dirichlet=clamp, multigrid=multigrid), eigen=EigenConfig())


class Analysis:
    """One grid, compiled once and used for every design on it."""

    def __init__(self, dyn: StructuralDynamics):
        def run(rho: jax.Array, penalty: jax.Array):  # type: ignore[no-untyped-def]
            result = dyn.solve(rho, penalty)
            return (
                result.info,
                dyn.frequencies(result),
                dyn.aggregate_frequency(result),
                dyn.assess(result, rho, penalty),
            )

        start = time.perf_counter()
        example = jnp.zeros(dyn.grid.shape), jnp.asarray(3.0)
        self.run = jax.jit(run).lower(*example).compile()
        self.compile_time = time.perf_counter() - start

    def row(self, rho: np.ndarray, penalty: float = 3.0) -> str:
        start = time.perf_counter()
        info, omega, aggregate, found = jax.block_until_ready(self.run(jnp.asarray(rho), jnp.asarray(penalty)))
        elapsed = time.perf_counter() - start
        return (
            f"{self.compile_time:.1f} | {elapsed:.2f} | {int(info.iterations)} | {int(info.used)} |"
            f" {float(jnp.max(info.residuals)):.1e} | {float(info.orthogonality):.1e} | {float(omega[0]):.5f} |"
            f" {float(aggregate):.5f} | {float(jnp.max(found.void_share)):.2f} | {float(found.false_weight):.2f} |"
            f" {float(found.cleared_ratio):.3f} |"
            f" {'yes' if bool(found.valid) else 'no'} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "modal.md"
    lines = ["# Modal analysis with the engine", "", f"JAX {jax.__version__}, {jax.default_backend()}, float64."]

    def section(title: str, columns: str) -> None:
        count = columns.count("|") + 1
        lines.extend(["", f"## {title}", "", f"| {columns} | {HEADER[0]}", "| " + ":--- | " * count + HEADER[1]])

    def add(label: str, row: str) -> None:
        lines.append(f"| {label} | {row}")
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(lines[-1], flush=True)

    structures = {"braced": False, "triangle": True}
    section("1. Refinement, cleared void, p = 3", "Structure | Cells | Preconditioner")
    grids: dict[int, Analysis] = {}
    for n in (16, 32, 64, 128):
        for name, option in (("multigrid", "auto"), ("diagonal", False)):
            if name == "diagonal" and n > 64:
                continue
            analysis = Analysis(clamped((2 * n, n), (2.0, 1.0), option))
            if name == "multigrid":
                grids[n] = analysis
            for structure, stiff in structures.items():
                add(f"{structure} | {2 * n} x {n} | {name}", analysis.row(frame_design(n, 1.0, 0.0, stiff)))

    section("2. Along the SIMP continuation, cleared void, 64 x 32 cells", "Structure | p")
    for structure, stiff in structures.items():
        for penalty in (1.0, 1.5, 2.0, 2.5, 3.0):
            add(f"{structure} | {penalty}", grids[32].row(frame_design(32, 1.0, 0.0, stiff), penalty))

    section("3. Leftover material in the void, 64 x 32 cells, p = 3", "Structure | Density left")
    for structure, stiff in structures.items():
        for haze in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.4):
            add(f"{structure} | {haze}", grids[32].row(frame_design(32, 1.0, haze, stiff)))

    section("4. Square mast in three dimensions, density 0.7", "Cells")
    for n in (4, 8, 16):
        analysis = Analysis(clamped((3 * n, n, n), (3.0, 1.0, 1.0)))
        add(f"{3 * n} x {n} x {n}", analysis.row(np.full((3 * n, n, n), 0.7)))


if __name__ == "__main__":
    main()
