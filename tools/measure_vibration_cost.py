"""Cost of the static, modal and harmonic analyses: compile time, run time, memory, iterations (change 0019).

Usage::

    python tools/measure_vibration_cost.py --out measurement
    python tools/measure_vibration_cost.py --large --out measurement      # sizes meant for a GPU

Runs the engine's own code on whatever device JAX finds. The design is a braced tube with walls of one
eighth of the width, solid in a void of density 0.01. Compilation is timed apart from execution. Memory
is what the XLA compiler reserves for temporaries; on a GPU the peak of the process is given too.

The last table answers one question: from how many frequencies on is a response curve cheaper with
the reduced model, counting the modal analysis and the two static solves it needs? It compares times
measured here and holds for this device and these sizes only.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load  # noqa: E402
from tecton.physics.modules.harmonic_response import HarmonicResponse  # noqa: E402
from tecton.physics.modules.reduced_response import reduce_response  # noqa: E402
from tecton.physics.modules.structural_dynamics import StructuralDynamics  # noqa: E402
from tecton.utils.grid import Grid  # noqa: E402

SIZES = [(64, 32), (128, 64), (256, 128), (24, 8, 8), (48, 16, 16)]
LARGE = [(512, 256), (64, 32, 32), (96, 48, 48)]
SWEEP = 200
P = 3.0


def tube(shape: tuple[int, ...]) -> np.ndarray:
    x, thick = np.indices(shape), max(1, shape[1] // 8)
    solid = (shape[0] - 1 - x[0]) % shape[1] < thick
    for axis in range(1, len(shape)):
        solid |= (x[axis] < thick) | (x[axis] >= shape[axis] - thick)
    return np.where(solid, 1.0, 0.01)


def peak_memory() -> float | None:
    """Peak of the process on the device, in MB; processors do not report it."""
    stats = jax.devices()[0].memory_stats()
    return stats["peak_bytes_in_use"] / 1e6 if stats and "peak_bytes_in_use" in stats else None


def measure(fn: Callable[..., Any], *args: Any, repeats: int) -> tuple[Any, dict[str, Any]]:
    started = time.perf_counter()
    compiled = jax.jit(fn).lower(*args).compile()
    row: dict[str, Any] = {"compile_s": time.perf_counter() - started}
    analysis = compiled.memory_analysis()
    row["temporaries_mb"] = analysis.temp_size_in_bytes / 1e6 if analysis is not None else None
    times, out = [], None
    for _ in range(repeats):
        started = time.perf_counter()
        out = jax.block_until_ready(compiled(*args))
        times.append(time.perf_counter() - started)
    row["run_s"] = min(times)
    row["peak_mb"] = peak_memory()
    return out, row


def study(shape: tuple[int, ...], repeats: int, record: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    nd = len(shape)
    h = 1.0 / shape[1]
    grid = Grid(shape, (0.0,) * nd, tuple(n * h for n in shape))
    clamp = np.broadcast_to(np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, nd))
    tip = (grid.upper[0], *(0.5 * u for u in grid.upper[1:]))
    elastic = LinearElasticity(
        grid, dirichlet=clamp, loads=nodal_point_load(grid, tip, (0.0, -1.0) + (0.0,) * (nd - 2))
    )
    dyn = StructuralDynamics(elastic)
    response = HarmonicResponse(dyn)
    rho = jnp.asarray(tube(shape))
    cells = " x ".join(map(str, shape))

    def static(r: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        u, info = elastic.solve(r, penalty=P)
        return elastic.compliance(u, r, penalty=P), (info.krylov_iterations, info.converged)

    def modal(r: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        found = dyn.solve(r, P)
        return dyn.aggregate_frequency(found), (found.info.iterations, found.info.converged)

    def harmonic(r: jax.Array, w: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        u, info = response.solve(r, {"angular_frequency": w}, penalty=P)
        return response.mean_square(u), (info.krylov_iterations, info.converged)

    result, modes_row = measure(lambda r: dyn.solve(r, P), rho, repeats=repeats)
    used = int(result.info.used)
    natural = np.asarray(dyn.frequencies(result))[:used]
    below, between = 0.7 * natural[0], 0.5 * (natural[0] + natural[min(2, used - 1)])
    analyses: list[tuple[str, Callable[..., Any], tuple[Any, ...]]] = [
        ("static", static, (rho,)),
        ("modal", modal, (rho,)),
        ("harmonic, below the first", harmonic, (rho, jnp.asarray(below))),
        ("harmonic, above the first", harmonic, (rho, jnp.asarray(between))),
    ]
    full_run = math.nan
    for name, fn, args in analyses:
        for what, call in (("value", fn), ("value and gradient", jax.value_and_grad(fn, has_aux=True))):
            out, row = measure(call, *args, repeats=repeats)
            (_, (its, ok)) = out if what == "value" else out[0]
            row |= {"cells": cells, "analysis": name, "what": what, "iterations": int(its), "converged": bool(ok)}
            record(row)
            if name.endswith("above the first") and what == "value":
                full_run = row["run_s"]

    # --- a curve with the reduced model against one full solve per frequency -----------------------
    omega = jnp.linspace(0.0, float(natural[-1]), SWEEP)

    def build(r: jax.Array, found: Any) -> tuple[jax.Array, ...]:
        m = reduce_response(response, r, found, penalty=P)
        return m.basis, m.ritz, m.projected_force, m.static_row, m.beta

    def curve(r: jax.Array, found: Any, w: jax.Array) -> Any:
        return reduce_response(response, r, found, penalty=P).sweep(w, response.mean_square)

    _, build_row = measure(build, rho, result, repeats=repeats)
    sweep, curve_row = measure(curve, rho, result, omega, repeats=repeats)
    each = max(curve_row["run_s"] - build_row["run_s"], 0.0) / SWEEP
    fixed = modes_row["run_s"] + build_row["run_s"]
    return {
        "cells": cells,
        "modes": used,
        "modal_s": modes_row["run_s"],
        "basis_s": build_row["run_s"],
        "reduced_each_s": each,
        "full_each_s": full_run,
        "break_even": math.ceil(fixed / (full_run - each)) if full_run > each else None,
        "trusted_share": float(np.mean(np.asarray(sweep.trusted))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--large", action="store_true", help="add the sizes meant for a GPU")
    parser.add_argument("--smoke", action="store_true", help="one tiny case, to check the tool")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("measurement"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sizes = [(16, 8)] if args.smoke else SIZES + (LARGE if args.large else [])

    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    failures: list[str] = []

    def number(value: float | None, fmt: str) -> str:
        return "" if value is None else format(value, fmt)

    def write() -> None:
        lines = [
            "# Cost of the static, modal and harmonic analyses",
            "",
            f"Device `{jax.devices()[0]}`, JAX {jax.__version__}, {platform.platform()}, float64. Run times are",
            f"the best of {args.repeats} calls, compilation apart. Iterations are those of the forward problem; the",
            "gradient adds one adjoint solve, or one block of them for the modes. Temporaries: what the compiler",
            "reserves. Peak: of the whole process so far, reported by GPUs only. A harmonic value above the",
            "first resonance reuses the program compiled for the one below: only the frequency changed.",
            "",
            "| Cells | Analysis | Computed | Compile (s) | Run (s) | Iterations | Temporaries (MB) | Peak (MB) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in rows:
            its = str(r["iterations"]) if r["converged"] else f"lost ({r['iterations']})"
            lines.append(
                f"| {r['cells']} | {r['analysis']} | {r['what']} | {r['compile_s']:.1f} | {r['run_s']:.3f} "
                f"| {its} | {number(r['temporaries_mb'], '.1f')} | {number(r['peak_mb'], '.0f')} |"
            )
        lines += [
            "",
            f"## A response curve: reduced model against full solves ({SWEEP} frequencies up to the last mode)",
            "",
            '"Break-even": the number of frequencies from which the reduced model takes less time, counting the',
            "modal analysis and the basis, without compilation. A study that already has the modes pays only the",
            "basis. The reduced curve is an approximation; the share of frequencies with an error bound within 1 %,",
            "away from resonances, is in the last column.",
            "",
            "| Cells | Modes | Modal analysis (s) | Basis (s) | Reduced, each (s) | Full, each (s) | Break-even"
            " | Trusted share |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for c in curves:
            lines.append(
                f"| {c['cells']} | {c['modes']} | {c['modal_s']:.3f} | {c['basis_s']:.3f} | {c['reduced_each_s']:.5f} "
                f"| {c['full_each_s']:.3f} | {c['break_even'] or 'never'} | {c['trusted_share']:.2f} |"
            )
        if failures:
            lines += ["", "## Failures", "", *failures]
        (args.out / "vibration-cost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (args.out / "vibration-cost.json").write_text(
            json.dumps({"device": str(jax.devices()[0]), "rows": rows, "curves": curves}), encoding="utf-8"
        )

    def record(row: dict[str, Any]) -> None:
        rows.append(row)
        print(json.dumps(row), flush=True)
        write()

    for shape in sizes:
        try:
            curves.append(study(shape, args.repeats, record))
        except Exception as err:  # memory of the larger sizes, for instance
            failures.append(f"- {' x '.join(map(str, shape))}: {type(err).__name__}: {str(err)[:300]}")
            print(failures[-1], flush=True)
        write()
    print((args.out / "vibration-cost.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
