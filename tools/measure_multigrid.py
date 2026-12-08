"""Measure multigrid preconditioners on the designs of a real study (DR-0004).

Usage::

    python tools/measure_multigrid.py --preset quick --out measurement

The MBB study of ``examples/ex02_mbb_beam_2d.py`` runs exactly as the example runs it. At the
start of every outer iteration, and once at the end, the linear system of the current design is
handed to the prototype of ``tools/mg_prototype.py``, which solves it with the diagonal
preconditioner and with four multigrid cycles and counts iterations. The same design is also
sampled on a grid twice as fine, to see how the counts change with resolution.

Nothing computed here is fed back into the study, so no result of the study changes (class M0).
The prototype assembles sparse matrices; it is an instrument and not part of the engine.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mg_prototype as mg  # noqa: E402
import numpy as np  # noqa: E402

import ex02_mbb_beam_2d as ex02  # noqa: E402
from common import GeometryWeights, density, holes_sdf, init_model, make_problem  # noqa: E402
from tecton.optim.augmented_lagrangian import ALConfig, update_al_state  # noqa: E402
from tecton.optim.continuation import ContinuationSchedule  # noqa: E402
from tecton.optim.trainer import Trainer, TrainerConfig  # noqa: E402
from tecton.physics.adjoint import krylov_solve  # noqa: E402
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preset", choices=sorted(ex02.PRESETS), default="quick")
    parser.add_argument("--out", type=Path, default=Path("measurement"))
    args = parser.parse_args()
    preset = ex02.PRESETS[args.preset]
    res, outer, inner = preset["resolution"], preset["outer"], preset["inner"]

    # --- the study, set up as examples/ex02_mbb_beam_2d.py::run does with its defaults ---------
    grid = Grid((3 * res, res), (0.0, 0.0), (3.0, 1.0))
    module = ex02.build_module(grid)
    h = grid.min_spacing
    model = init_model(
        grid,
        holes_sdf(grid, (6, 2), 0.35),
        key=jax.random.PRNGKey(0),
        width=preset["width"],
        num_frequencies=preset["num_frequencies"],
        frequency_scale=2.0,
        fit_steps=preset["fit_steps"],
    )

    def physics(rho: jax.Array, penalty: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        disp, info = module.solve(rho, penalty=penalty)
        c = module.compliance(disp, rho, penalty=penalty)
        return c, {"compliance": c, "krylov_its": info.krylov_iterations.astype(c.dtype)}

    schedule = ContinuationSchedule(
        eps0=3.0 * h, eps_min=1.0 * h, eps_decay=0.85, p0=1.0, p_max=3.0, p_step=0.25
    )
    rho_init = density(model, grid, jnp.asarray(schedule.eps0, jnp.float32))
    c0 = float(physics(rho_init, jnp.asarray(1.0))[0])
    problem = make_problem(
        grid,
        physics,
        volume_fraction=0.5,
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
    fine_grid = Grid((6 * res, 2 * res), (0.0, 0.0), (3.0, 1.0))
    fine_module = ex02.build_module(fine_grid)
    rtol = float(module.krylov.tolerances(np.dtype("float64"))[0])

    def system(mod, grd):
        """Stiffness per cell and, for the cross-checks, the engine's operator and CG count."""
        u_init = mod.initial_state(jnp.float64)

        @eqx.filter_jit
        def stiffness(m, eps, pen):
            rho = mod.effective_density(density(m, grd, eps)).astype(jnp.float64)
            return rho, mod.material(rho, pen)

        @jax.jit
        def engine(rho, pen, probe):
            r0, operator = jax.linearize(lambda u: mod.residual(u, rho, {}, pen), u_init)
            diag = mod.preconditioner(rho, {}, pen, u_init)
            _, info = krylov_solve(operator, -r0, mod.krylov, diag)
            return operator(probe), info.iterations, info.converged

        return stiffness, engine

    stiffness_of, engine_of = system(module, grid)
    fine_stiffness_of, fine_engine_of = system(fine_module, fine_grid)
    rng = np.random.default_rng(0)

    def operator_gap(mod, engine, rho, pen, e_cells) -> tuple[float, int, bool]:
        """Relative difference between the engine's operator and the prototype's matrix."""
        free = ~np.asarray(mod.dirichlet_mask)
        probe = rng.standard_normal(free.shape)
        applied, its, ok = engine(rho, pen, jnp.asarray(probe))
        a = mg.assemble(np.asarray(e_cells), np.asarray(mod.stiffness_ref))
        mine = (a @ (probe * free).reshape(-1)).reshape(free.shape)
        mine = np.where(free, mine, probe)
        gap = float(np.linalg.norm(np.asarray(applied) - mine) / np.linalg.norm(mine))
        return gap, int(its), bool(ok)

    records: list[dict] = []
    worst_gap = 0.0

    def sample(label: int, cont) -> None:
        nonlocal worst_gap
        pen = jnp.asarray(cont.penalty, jnp.float64)
        entry: dict = {"outer": label, "penalty": float(cont.penalty), "eps_over_h": float(cont.eps) / h}
        rho, e_cells = stiffness_of(trainer.model, cont.eps, pen)
        gap, its, ok = operator_gap(module, engine_of, rho, pen, e_cells)
        worst_gap = max(worst_gap, gap)
        entry["engine_jacobi"] = its
        entry["engine_converged"] = ok
        entry["study"] = mg.measure(
            np.asarray(e_cells), np.asarray(module.stiffness_ref),
            ~np.asarray(module.dirichlet_mask), np.asarray(module.loads), rtol=rtol,
        )
        rho2, e2 = fine_stiffness_of(trainer.model, cont.eps, pen)
        if not records:  # one cross-check of the refined operator is enough: same code path
            gap2, _, _ = operator_gap(fine_module, fine_engine_of, rho2, pen, e2)
            worst_gap = max(worst_gap, gap2)
        entry["refined"] = mg.measure(
            np.asarray(e2), np.asarray(fine_module.stiffness_ref),
            ~np.asarray(fine_module.dirichlet_mask), np.asarray(fine_module.loads), rtol=rtol,
        )
        _, e3 = fine_stiffness_of(trainer.model, cont.eps / 2, pen)
        entry["sharp"] = mg.measure(
            np.asarray(e3),
            np.asarray(fine_module.stiffness_ref),
            ~np.asarray(fine_module.dirichlet_mask),
            np.asarray(fine_module.loads),
            rtol=rtol,
        )
        records.append(entry)
        row = "  ".join(f"{k} {entry['study'][k]['iterations']}/{entry['refined'][k]['iterations']}" for k in KEYS)
        print(f"outer {label:2d}  engine {its}  study/refined  {row}", flush=True)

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

    first, second = records[0]["study"], records[0]["refined"]
    engine = [r["engine_jacobi"] for r in records]
    mine = [r["study"]["jacobi"]["iterations"] for r in records]
    worst_true = max(r[w][k]["true_residual"] for r in records for w in WHERE for k in KEYS)
    lam = {k: max(max(r[w][k]["lambda_max"]) for r in records for w in WHERE) for k in KEYS[1:]}
    report = [
        f"# Multigrid measurement, MBB study, preset `{args.preset}`",
        "",
        f"{completed} outer iterations of {inner} steps, seed 0, relative tolerance {rtol:.0e}. "
        f"{len(records)} designs sampled, one at the start of each outer iteration and the final one. "
        f"Wall time {elapsed:.0f} s.",
        "",
        "Every row is conjugate gradients from a zero start on the same linear system; only the",
        "preconditioner changes. Work is counted in applications of the fine operator: one per",
        "iteration, plus those inside a multigrid cycle weighted by the size of each level.",
        "Transfers between levels and the exact solve on the coarsest level are not counted.",
        "",
        f"## Study grid, {first['cells'][0]} x {first['cells'][1]} cells, {first['unknowns']} unknowns, "
        f"{first['levels']} levels",
        "",
        *table("study"),
        "",
        f"## The same designs on a grid twice as fine, {second['cells'][0]} x {second['cells'][1]} cells, "
        f"{second['unknowns']} unknowns, {second['levels']} levels",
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
        "(relative, on random vectors).",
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
    (args.out / f"multigrid-{args.preset}.md").write_text("\n".join(report), encoding="utf-8")
    (args.out / f"multigrid-{args.preset}.json").write_text(
        json.dumps({"preset": args.preset, "records": records}), encoding="utf-8"
    )
    print("\n".join(report[:30]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
