"""Time one physics evaluation with the diagonal and with the multigrid preconditioner.

Usage::

    python tools/measure_solver_time.py --out measurement
    python tools/measure_solver_time.py --large --out measurement      # sizes meant for a GPU
    python tools/measure_solver_time.py --cases elasticity:96x48x48 diffusion:128x128x128

This runs the engine's own code on whatever device JAX finds (a GPU on Colab, a CPU elsewhere).
For each case it builds the physics module twice, once with each preconditioner, and times the
compliance together with its adjoint gradient: one forward solve and one adjoint solve, which is
what one optimisation step pays for the physics. The design is a fixed frame of solid bars in
near-void material, so the two runs solve exactly the same systems. Nothing is optimised and no
study result is produced or changed.

It answers what the measurement of DR-0004 could not: seconds. Compilation, execution, memory and
iterations are reported apart (DR-0004, section 9).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tecton.physics.adjoint import KrylovConfig  # noqa: E402
from tecton.physics.materials import SIMP, Constant  # noqa: E402
from tecton.physics.modules.diffusion import Diffusion  # noqa: E402
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load  # noqa: E402
from tecton.utils.grid import Grid  # noqa: E402

DEFAULT = ["elasticity:120x40", "elasticity:240x80", "elasticity:48x24x24", "diffusion:128x128", "diffusion:32x32x32"]
LARGE = ["elasticity:480x160", "elasticity:96x48x48", "diffusion:512x512", "diffusion:96x96x96"]
PENALTY = 3.0
MAXITER = 20000


def frame(shape: tuple[int, ...]) -> np.ndarray:
    """Solid bars two cells wide every eight cells; density 0.02 elsewhere."""
    near = [(i % 8 < 2) for i in np.indices(shape)]
    return np.where(np.sum(near, axis=0) >= len(shape) - 1, 1.0, 0.02)


def build(physics: str, shape: tuple[int, ...], multigrid: bool) -> Any:
    nd = len(shape)
    h = 1.0 / min(shape)
    grid = Grid(shape, (0.0,) * nd, tuple(n * h for n in shape))
    krylov = KrylovConfig(method="cg", maxiter=MAXITER)
    if physics == "diffusion":
        return Diffusion(
            grid,
            dirichlet=lambda x: np.isclose(x[..., 0], 0.0),
            source=Constant(1.0),
            conductivity=SIMP(1e-3, 1.0, 3.0),
            krylov=krylov,
            multigrid=multigrid,
        )
    nodes = grid.nodes_np()
    fixed = np.zeros((*grid.node_shape, nd), bool)
    fixed[np.isclose(nodes[..., 0], 0.0)] = True
    tip = (grid.upper[0], *(0.5 * u for u in grid.upper[1:]))
    force = (0.0, -1.0) + (0.0,) * (nd - 2)
    return LinearElasticity(
        grid,
        dirichlet=fixed,
        loads=nodal_point_load(grid, tip, force),
        youngs=SIMP(1e-4, 1.0, 3.0),
        poisson=0.3,
        model="plane_stress" if nd == 2 else None,
        krylov=krylov,
        multigrid=multigrid,
    )


def peak_memory() -> float | None:
    """Peak of the whole process so far on the device, in MB; processors do not report it."""
    stats = jax.devices()[0].memory_stats()
    return stats["peak_bytes_in_use"] / 1e6 if stats and "peak_bytes_in_use" in stats else None


def evaluate(physics: str, module: Any, rho: jax.Array, repeats: int) -> dict[str, Any]:
    def objective(r: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        state, info = module.solve(r, penalty=PENALTY)
        if physics == "diffusion":
            value = module.compliance(state, r)
        else:
            value = module.compliance(state, r, penalty=PENALTY)
        return value, (info.krylov_iterations, info.converged)

    started = time.perf_counter()
    step = jax.jit(jax.value_and_grad(objective, has_aux=True)).lower(rho).compile()
    compiled = time.perf_counter() - started
    analysis = step.memory_analysis()
    times = []
    for _ in range(repeats + 1):  # the first execution warms up and is not counted
        started = time.perf_counter()
        (value, (its, ok)), grad = step(rho)
        jax.block_until_ready(grad)
        times.append(time.perf_counter() - started)
    return {
        "compile_s": compiled,
        "evaluation_s": min(times[1:]),
        "temporaries_mb": analysis.temp_size_in_bytes / 1e6 if analysis is not None else float("nan"),
        "peak_mb": peak_memory(),
        "iterations": int(its),
        "converged": bool(ok),
        "compliance": float(value),
        "gradient_norm": float(jnp.linalg.norm(grad)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", nargs="+", default=None, help="physics:NxM or physics:NxMxK")
    parser.add_argument("--large", action="store_true", help="add the sizes meant for a GPU")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("measurement"))
    args = parser.parse_args()
    cases = args.cases if args.cases is not None else DEFAULT + (LARGE if args.large else [])

    device = str(jax.devices()[0])
    rows = []
    for case in cases:
        physics, _, size = case.partition(":")
        shape = tuple(int(n) for n in size.split("x"))
        if physics not in ("elasticity", "diffusion") or len(shape) not in (2, 3):
            print(f"skipping {case!r}: expected elasticity:NxM, diffusion:NxMxK, ...")
            continue
        rho = jnp.asarray(frame(shape))
        record: dict[str, Any] = {"case": case, "physics": physics, "cells": list(shape)}
        for name, multigrid in (("diagonal", False), ("multigrid", True)):
            try:
                module = build(physics, shape, multigrid)
                if multigrid:
                    record["levels"] = [list(s) for s in module.multigrid.shapes]
                record[name] = evaluate(physics, module, rho, args.repeats)
            except Exception as err:  # one failing case must not lose the others
                record[name] = {"error": f"{type(err).__name__}: {err}"}
            print(f"{case:24s} {name:10s} {record[name]}", flush=True)
        rows.append(record)

    def cell(entry: dict[str, Any], key: str, fmt: str) -> str:
        return "failed" if "error" in entry else format(entry[key], fmt)

    lines = [
        "# Time of one physics evaluation: diagonal against multigrid preconditioner",
        "",
        f"Device `{device}`, JAX {jax.__version__}, {platform.platform()}. One evaluation is the "
        "compliance and its adjoint gradient: one forward and one adjoint solve, conjugate gradients, "
        f"relative tolerance {KrylovConfig().tolerances(np.dtype(np.float64))[0]:.0e}, material exponent {PENALTY:g}. Design: a frame of solid bars in "
        f"near-void material. Times are the best of {args.repeats} calls after the first, compilation "
        "apart. Memory is what the compiler reserves for temporaries; the peak of the process, where "
        "the device reports it, is in the JSON file.",
        "",
        "| Case | Levels | Iterations, diagonal | Iterations, multigrid | Evaluation, diagonal (s) "
        "| Evaluation, multigrid (s) | Speed-up | Compile, diagonal (s) | Compile, multigrid (s) "
        "| Memory, diagonal (MB) | Memory, multigrid (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        d, m = r.get("diagonal", {"error": ""}), r.get("multigrid", {"error": ""})
        both = "error" not in d and "error" not in m
        speed = f"{d['evaluation_s'] / m['evaluation_s']:.1f}x" if both else ""
        lines.append(
            f"| {r['case']} | {len(r.get('levels', []))} | {cell(d, 'iterations', 'd')} "
            f"| {cell(m, 'iterations', 'd')} | {cell(d, 'evaluation_s', '.3f')} "
            f"| {cell(m, 'evaluation_s', '.3f')} | {speed} | {cell(d, 'compile_s', '.1f')} "
            f"| {cell(m, 'compile_s', '.1f')} | {cell(d, 'temporaries_mb', '.1f')} "
            f"| {cell(m, 'temporaries_mb', '.1f')} |"
        )
    notes = []
    for r in rows:
        for name in ("diagonal", "multigrid"):
            entry = r.get(name, {})
            if "error" in entry:
                notes.append(f"- {r['case']}, {name}: {entry['error']}")
            elif not entry["converged"]:
                notes.append(f"- {r['case']}, {name}: did not converge in {MAXITER} iterations.")
        d, m = r.get("diagonal", {}), r.get("multigrid", {})
        if "compliance" in d and "compliance" in m:
            gap = abs(d["compliance"] - m["compliance"]) / abs(d["compliance"])
            if gap > 1e-6:
                notes.append(f"- {r['case']}: the two compliances differ by {gap:.1e} (relative).")
    clean = "- All solves converged and the two preconditioners gave the same compliance."
    lines += ["", "## Notes", "", *(notes or [clean]), ""]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "solver-time.md").write_text("\n".join(lines), encoding="utf-8")
    (args.out / "solver-time.json").write_text(
        json.dumps({"device": device, "jax": jax.__version__, "rows": rows}), encoding="utf-8"
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
