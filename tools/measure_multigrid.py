"""Measure multigrid preconditioners on the designs of a real study (DR-0004).

Usage::

    python tools/measure_multigrid.py --study mbb --preset quick --out measurement
    python tools/measure_multigrid.py --study sink --preset quick --out measurement

``mbb`` is the elasticity study of ``examples/ex02_mbb_beam_2d.py``; ``sink`` is the diffusion
study of ``examples/ex01_thermal_sink_2d.py``. The study runs exactly as the example runs it with
its default arguments. At the start of every outer iteration, and once at the end, the linear
system of the current design is handed to the prototype of ``tools/mg_prototype.py``, which
solves it with the diagonal preconditioner and with four multigrid cycles and counts iterations.
The same design is also sampled on a grid twice as fine, with the interface width of the study
and with half of it.

Nothing computed here is fed back into the study, so no result of the study changes (class M0).
The prototype assembles sparse matrices; it is an instrument and not part of the engine.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mg_prototype as mg  # noqa: E402
import numpy as np  # noqa: E402

import ex01_thermal_sink_2d as ex01  # noqa: E402
import ex02_mbb_beam_2d as ex02  # noqa: E402
from common import GeometryWeights, density, holes_sdf, init_model, make_problem  # noqa: E402
from tecton.optim.augmented_lagrangian import ALConfig, update_al_state  # noqa: E402
from tecton.optim.continuation import ContinuationSchedule  # noqa: E402
from tecton.optim.trainer import Trainer, TrainerConfig  # noqa: E402
from tecton.physics.adjoint import krylov_solve  # noqa: E402
from tecton.physics.modules.q1_multigrid import constrains_kernel, level_shapes  # noqa: E402
from tecton.utils.grid import Grid  # noqa: E402

KEYS = ("jacobi", "B1", "B2", "C1", "C2")
WHERE = ("study", "refined", "sharp")
NAMES = {
    "jacobi": "Diagonal (today)",
    "B1": "B, rediscretised, 1+1 sweeps",
    "B2": "B, rediscretised, 2+2 sweeps",
    "C1": "C, Galerkin, 1+1 sweeps",
    "C2": "C, Galerkin, 2+2 sweeps",
}
# What differs between the two example studies, with the examples' default arguments.
STUDIES: dict[str, dict[str, Any]] = {
    "mbb": dict(example=ex02, title="MBB (elasticity)", cells=(3, 1), upper=(3.0, 1.0), holes=(6, 2),
                hole_radius=0.35, volume_fraction=0.5, penalised_compliance=True),
    "sink": dict(example=ex01, title="thermal sink (diffusion)", cells=(1, 1), upper=(1.0, 1.0),
                 holes=(4, 4), hole_radius=0.45, volume_fraction=0.3, penalised_compliance=False),
}


def usable_levels(module: Any, grid: Grid) -> int:
    """Levels the engine would use: coarsening stops where the supports would be lost."""
    fixed = np.asarray(module.dirichlet_mask)
    if fixed.ndim == grid.ndim:
        fixed = fixed[..., None]
    count = 1
    for _ in level_shapes(grid.shape)[1:]:
        fixed = fixed[(slice(None, None, 2),) * grid.ndim]
        if not constrains_kernel(fixed, tuple(h * 2**count for h in grid.spacing)):
            break
        count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--study", choices=sorted(STUDIES), default="mbb")
    parser.add_argument("--preset", choices=("quick", "full", "smoke"), default="quick")
    parser.add_argument("--out", type=Path, default=Path("measurement"))
    args = parser.parse_args()
    study = STUDIES[args.study]
    example = study["example"]
    preset = example.PRESETS[args.preset]
    res, outer, inner = preset["resolution"], preset["outer"], preset["inner"]

    # --- the study, set up as the example's run() does with its default arguments --------------
    def make_grid(factor: int) -> Grid:
        return Grid(tuple(factor * c * res for c in study["cells"]), (0.0, 0.0), study["upper"])

    grid = make_grid(1)
    module = example.build_module(grid)
    h = grid.min_spacing
    model = init_model(
        grid,
        holes_sdf(grid, study["holes"], study["hole_radius"]),
        key=jax.random.PRNGKey(0),
        width=preset["width"],
        num_frequencies=preset["num_frequencies"],
        frequency_scale=2.0,
        fit_steps=preset["fit_steps"],
    )

    def compliance(state: jax.Array, rho: jax.Array, penalty: jax.Array) -> jax.Array:
        if study["penalised_compliance"]:
            return module.compliance(state, rho, penalty=penalty)
        return module.compliance(state, rho)

    def physics(rho: jax.Array, penalty: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        state, info = module.solve(rho, penalty=penalty)
        c = compliance(state, rho, penalty)
        return c, {"compliance": c, "krylov_its": info.krylov_iterations.astype(c.dtype)}

    schedule = ContinuationSchedule(
        eps0=3.0 * h, eps_min=1.0 * h, eps_decay=0.85, p0=1.0, p_max=3.0, p_step=0.25
    )
    rho_init = density(model, grid, jnp.asarray(schedule.eps0, jnp.float32))
    c0 = float(physics(rho_init, jnp.asarray(1.0))[0])
    problem = make_problem(
        grid,
        physics,
        volume_fraction=study["volume_fraction"],
        objective_scale=c0,
        geometry=GeometryWeights(0.1, 1e-3, 0.0),
    )
    cfg = TrainerConfig(
        outer_iterations=outer,
        inner_steps=inner,
        learning_rate=2e-3,
        warmup_steps=inner,
        grad_clip_norm=1.0,
        al=ALConfig(tau0=5.0, gamma_tau=1.5, tau_max=1e3, eta_v=0.5),
        continuation=schedule,
        verbose=False,
        seed=0,
    )
    trainer = Trainer(problem, model, cfg)

    # --- the measurement ------------------------------------------------------------------------
    fine_grid = make_grid(2)
    fine_module = example.build_module(fine_grid)
    rtol = float(module.krylov.tolerances(np.dtype("float64"))[0])
    levels = {"study": usable_levels(module, grid), "fine": usable_levels(fine_module, fine_grid)}

    def system(mod: Any, grd: Grid) -> tuple[Any, Any]:
        """Coefficient per cell and, from the engine, right-hand side, operator and CG count."""
        u_init = mod.initial_state(jnp.float64)

        @eqx.filter_jit
        def coefficient(m: Any, eps: Any, pen: Any) -> tuple[jax.Array, jax.Array]:
            rho = mod.effective_density(density(m, grd, eps)).astype(jnp.float64)
            return rho, mod.material(rho, pen)

        @partial(jax.jit, static_argnums=(3,))
        def engine(rho: jax.Array, pen: jax.Array, probe: jax.Array, solve: bool) -> tuple:
            r0, operator = jax.linearize(lambda u: mod.residual(u, rho, {}, pen), u_init)
            diag = mod.jacobi_inverse(rho, {}, pen)  # the diagonal one, whatever the default
            its, ok = jnp.asarray(0), jnp.asarray(True)
            if solve:
                _, info = krylov_solve(operator, -r0, mod.krylov, diag)
                its, ok = info.iterations, info.converged
            return -r0, operator(probe), its, ok

        return coefficient, engine

    coefficient_of, engine_of = system(module, grid)
    fine_coefficient_of, fine_engine_of = system(fine_module, fine_grid)
    rng = np.random.default_rng(0)
    records: list[dict] = []
    worst_gap = 0.0

    def measure(mod: Any, engine: Any, rho: jax.Array, pen: jax.Array, coeff: jax.Array,
                max_levels: int, solve: bool) -> tuple[dict, int, bool]:
        """Hand one system to the prototype, after checking its matrix against the engine."""
        nonlocal worst_gap
        free = ~np.asarray(mod.dirichlet_mask)
        probe = rng.standard_normal(free.shape)
        load, applied, its, ok = engine(rho, pen, jnp.asarray(probe), solve)
        ke = np.asarray(mod.stiffness_ref)
        mine = (mg.assemble(np.asarray(coeff), ke) @ (probe * free).reshape(-1)).reshape(free.shape)
        mine = np.where(free, mine, probe)
        worst_gap = max(worst_gap, float(np.linalg.norm(np.asarray(applied) - mine) / np.linalg.norm(mine)))
        out = mg.measure(np.asarray(coeff), ke, free, np.asarray(load), rtol=rtol, max_levels=max_levels)
        return out, int(its), bool(ok)

    def sample(label: int, cont: Any) -> None:
        pen = jnp.asarray(cont.penalty, jnp.float64)
        entry: dict = {"outer": label, "penalty": float(cont.penalty), "eps_over_h": float(cont.eps) / h}
        rho, coeff = coefficient_of(trainer.model, cont.eps, pen)
        entry["study"], its, ok = measure(module, engine_of, rho, pen, coeff, levels["study"], True)
        entry["engine_jacobi"], entry["engine_converged"] = its, ok
        for name, eps in (("refined", cont.eps), ("sharp", cont.eps / 2)):
            rho2, coeff2 = fine_coefficient_of(trainer.model, eps, pen)
            entry[name], _, _ = measure(fine_module, fine_engine_of, rho2, pen, coeff2, levels["fine"], False)
        records.append(entry)
        row = "  ".join("/".join(str(entry[w][k]["iterations"]) for w in WHERE) for k in KEYS)
        print(f"outer {label:2d}  engine {its}  study/refined/sharp  {row}", flush=True)

    started = time.perf_counter()
    completed = outer
    cont = trainer._continuation(0)
    for k in range(outer):
        cont = trainer._continuation(k)
        sample(k, cont)
        finite = True
        for _ in range(inner):
            trainer.key, sub = jax.random.split(trainer.key)
            new_model, new_opt, loss, gnorm, _ = trainer._step(
                trainer.model, trainer.opt_state, cont, trainer.al_state, sub
            )
            if not (np.isfinite(float(loss)) and np.isfinite(float(gnorm))):
                finite = False
                break
            trainer.model, trainer.opt_state = new_model, new_opt
        if not finite:
            print(f"non-finite value in outer iteration {k}; measurement stops here")
            completed = k
            break
        trainer.key, sub = jax.random.split(trainer.key)
        ev = trainer._evaluate(trainer.model, cont, sub)
        trainer.al_state, _ = update_al_state(trainer.al_state, ev.equality, ev.inequality, cfg.al)
    else:
        sample(outer, cont)  # the final design
    elapsed = time.perf_counter() - started
    if worst_gap > 1e-9:
        print(f"the prototype's matrix differs from the engine's operator by {worst_gap:.2e}")
        return 1

    # --- the report -----------------------------------------------------------------------------
    def table(where: str) -> list[str]:
        base = sum(r[where]["jacobi"]["work"] for r in records)
        rows = [
            "| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key in KEYS:
            its = [r[where][key]["iterations"] for r in records]
            work = sum(r[where][key]["work"] for r in records)
            bad = sum(r[where][key]["breakdown"] for r in records)
            rows.append(
                f"| {NAMES[key]} | {np.mean(its):.0f} | {max(its)} | {work / len(records):.0f} "
                f"| {work / base:.3f} | {bad} |"
            )
        return rows

    def along(where: str) -> list[str]:
        rows = [
            "| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in records:
            its = " | ".join(str(r[where][k]["iterations"]) for k in KEYS)
            rows.append(f"| {r['outer']} | {r['penalty']:.2f} | {r['eps_over_h']:.2f} | {its} |")
        return rows

    def size(where: str) -> str:
        first = records[0][where]
        cells = " x ".join(str(c) for c in first["cells"])
        return f"{cells} cells, {first['unknowns']} unknowns, {first['levels']} levels"

    engine = [r["engine_jacobi"] for r in records]
    mine = [r["study"]["jacobi"]["iterations"] for r in records]
    worst_true = max(r[w][k]["true_residual"] for r in records for w in WHERE for k in KEYS)
    lam = {k: max(max(r[w][k]["lambda_max"]) for r in records for w in WHERE) for k in KEYS[1:]}
    report = [
        f"# Multigrid measurement, {study['title']} study, preset `{args.preset}`",
        "",
        f"{completed} outer iterations of {inner} steps, seed 0, relative tolerance {rtol:.0e}. "
        f"{len(records)} designs sampled, one at the start of each outer iteration and the final one. "
        f"Wall time {elapsed:.0f} s.",
        "",
        "Every row is conjugate gradients from a zero start on the same linear system; only the",
        "preconditioner changes. Work is counted in applications of the fine operator: one per",
        "iteration, plus those inside a multigrid cycle weighted by the size of each level.",
        "Transfers between levels and the exact solve on the coarsest level are not counted.",
        "Coarsening stops at the last level on which the supports still hold the problem.",
        "",
        f"## Study grid, {size('study')}",
        "",
        *table("study"),
        "",
        f"## The same designs on a grid twice as fine, {size('refined')}",
        "",
        "The density is the same field sampled on the finer grid, with the interface width of the",
        "study. A study run at this resolution would have a sharper interface.",
        "",
        *table("refined"),
        "",
        "## The finer grid again, with the interface width halved",
        "",
        "The interface width is halved together with the cell size, so it stays the same number of",
        "cells wide as in the study. This is the closer stand-in for a study run at the finer",
        "resolution; the shapes are still those found at the coarser one.",
        "",
        *table("sharp"),
        "",
        "## Checks",
        "",
        f"- The prototype's matrix and the engine's matrix-free operator agree to {worst_gap:.1e} "
        "(relative, on random vectors, every system).",
        f"- Diagonal preconditioner, engine against prototype, on the study grid: mean {np.mean(engine):.0f} "
        f"against {np.mean(mine):.0f} iterations. All engine solves converged: "
        f"{all(r['engine_converged'] for r in records)}.",
        f"- Largest true relative residual of any solve: {worst_true:.1e}.",
        "- Largest eigenvalue of D^-1 A seen on any level, by cycle: "
        + ", ".join(f"{k} {v:.2f}" for k, v in lam.items())
        + f". The damping is set to {mg.SMOOTHING_TARGET:.3f} / ({mg.EIGEN_MARGIN} x this value) on each level.",
        "",
        "## Iterations along the optimisation, study grid",
        "",
        *along("study"),
        "",
        "## Iterations along the optimisation, refined grid",
        "",
        *along("refined"),
        "",
        "## Iterations along the optimisation, refined grid with the interface width halved",
        "",
        *along("sharp"),
        "",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"multigrid-{args.study}-{args.preset}"
    (args.out / f"{name}.md").write_text("\n".join(report), encoding="utf-8")
    (args.out / f"{name}.json").write_text(
        json.dumps({"study": args.study, "preset": args.preset, "records": records}), encoding="utf-8"
    )
    print("\n".join(report[:40]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
