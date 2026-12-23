"""Measure what the solver tolerance buys and how far it is from the rounding floor.

Usage::

    python tools/measure_tolerance.py --study mbb --preset quick --out measurement
    python tools/measure_tolerance.py --study sink --preset quick --out measurement

Prepares two decisions of block 2: what to do when a solve misses its tolerance (candidate
DR-C03) and whether to loosen the tolerance early in the optimisation (candidate DR-C04).

The study runs exactly as the example runs it. At the start of every outer iteration, and once
at the end, the physics of the current design is evaluated again, outside the optimisation, with
several relative tolerances. For each tolerance the script records the conjugate gradient
iterations of the forward solve and how far the objective and its adjoint gradient are from the
ones obtained with the tightest tolerance that converged. One more solve asks for a tolerance
that cannot be met, to find the residual at which rounding stops the solver: the floor.

Nothing computed here is fed back into the study, so no result of the study changes (class M0).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import ex01_thermal_sink_2d as ex01  # noqa: E402
import ex02_mbb_beam_2d as ex02  # noqa: E402
from common import GeometryWeights, density, holes_sdf, init_model, make_problem  # noqa: E402
from tecton.optim.augmented_lagrangian import ALConfig, update_al_state  # noqa: E402
from tecton.optim.continuation import ContinuationSchedule  # noqa: E402
from tecton.optim.trainer import Trainer, TrainerConfig  # noqa: E402
from tecton.physics.adjoint import KrylovConfig, krylov_solve  # noqa: E402
from tecton.utils.grid import Grid  # noqa: E402

TOLERANCES = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
TODAY = 1e-8  # default since DR-0006
FLOOR_ITERATIONS = 1500
FLOOR_ITERATIONS_DIAGONAL = 8000
STUDIES: dict[str, dict[str, Any]] = {
    "mbb": dict(example=ex02, title="MBB (elasticity)", cells=(3, 1), upper=(3.0, 1.0), holes=(6, 2),
                hole_radius=0.35, volume_fraction=0.5, penalised_compliance=True),
    "sink": dict(example=ex01, title="thermal sink (diffusion)", cells=(1, 1), upper=(1.0, 1.0),
                 holes=(4, 4), hole_radius=0.45, volume_fraction=0.3, penalised_compliance=False),
}


def with_krylov(module: Any, config: KrylovConfig) -> Any:
    """A copy of the module that differs only in its solver configuration (a static field)."""
    clone = copy.copy(module)
    object.__setattr__(clone, "krylov", config)
    return clone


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
    grid = Grid(tuple(c * res for c in study["cells"]), (0.0, 0.0), study["upper"])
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

    def compliance(mod: Any, state: jax.Array, rho: jax.Array, penalty: jax.Array) -> jax.Array:
        if study["penalised_compliance"]:
            return mod.compliance(state, rho, penalty=penalty)
        return mod.compliance(state, rho)

    def physics(rho: jax.Array, penalty: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        state, info = module.solve(rho, penalty=penalty)
        c = compliance(module, state, rho, penalty)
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
    base = module.krylov
    preconditioner = "multigrid" if getattr(module, "multigrid", None) is not None else "diagonal"

    def evaluator(rtol: float) -> Any:
        mod = with_krylov(module, KrylovConfig(method=base.method, rtol=rtol, maxiter=base.maxiter))

        def objective(rho: jax.Array, pen: jax.Array) -> tuple[jax.Array, tuple]:
            state, info = mod.solve(rho, penalty=pen)
            return compliance(mod, state, rho, pen), (info.krylov_iterations, info.converged)

        return jax.jit(jax.value_and_grad(objective, has_aux=True))

    evaluators = {rtol: evaluator(rtol) for rtol in TOLERANCES}
    u_init = module.initial_state(jnp.float64)
    probe = KrylovConfig(method=base.method, rtol=1e-30, maxiter=FLOOR_ITERATIONS)
    probe_diagonal = KrylovConfig(method=base.method, rtol=1e-30, maxiter=FLOOR_ITERATIONS_DIAGONAL)

    @jax.jit
    def floor(rho: jax.Array, pen: jax.Array) -> tuple[jax.Array, jax.Array]:
        """True relative residual reached when the tolerance cannot be met, with the module's
        preconditioner and with the diagonal one."""
        r0, operator = jax.linearize(lambda u: module.residual(u, rho, {}, pen), u_init)
        scale = jnp.linalg.norm(r0.reshape(-1))
        x, _ = krylov_solve(operator, -r0, probe, module.preconditioner(rho, {}, pen, u_init))
        y, _ = krylov_solve(operator, -r0, probe_diagonal, module.jacobi_inverse(rho, {}, pen))
        return (
            jnp.linalg.norm((r0 + operator(x)).reshape(-1)) / scale,
            jnp.linalg.norm((r0 + operator(y)).reshape(-1)) / scale,
        )

    @eqx.filter_jit
    def design(m: Any, eps: Any) -> jax.Array:
        return module.effective_density(density(m, grid, eps)).astype(jnp.float64)

    records: list[dict] = []

    def sample(label: int, cont: Any) -> None:
        pen = jnp.asarray(cont.penalty, jnp.float64)
        rho = design(trainer.model, cont.eps)
        own, diagonal = floor(rho, pen)
        entry: dict = {
            "outer": label,
            "penalty": float(cont.penalty),
            "floor": float(own),
            "floor_diagonal": float(diagonal),
        }
        results = {}
        for rtol, fn in evaluators.items():
            (value, (its, ok)), grad = fn(rho, pen)
            results[rtol] = (float(value), np.asarray(grad), int(its), bool(ok))
        # The reference needs a finite gradient too: the adjoint solve can fail where the
        # forward one was accepted.
        usable = {r: v for r, v in results.items() if v[3] and bool(np.all(np.isfinite(v[1])))}
        reference = next((usable[r] for r in reversed(TOLERANCES) if r in usable), None)
        for rtol, (value, grad, its, ok) in results.items():
            row: dict = {"iterations": its, "converged": ok, "gradient_finite": rtol in usable}
            if rtol in usable and reference is not None:
                row["objective_error"] = abs(value - reference[0]) / abs(reference[0])
                row["gradient_error"] = float(np.linalg.norm(grad - reference[1]) / np.linalg.norm(reference[1]))
            entry[f"{rtol:.0e}"] = row
        records.append(entry)
        row_text = "  ".join(f"{k} {entry[k]['iterations']}" for k in entry if k[0].isdigit())
        print(f"outer {label:2d}  floor {entry['floor']:.1e}  iterations {row_text}", flush=True)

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

    # --- the report -----------------------------------------------------------------------------
    def stat(key: str, field: str) -> list[float]:
        return [r[key][field] for r in records if field in r[key]]

    rows = [
        "| Relative tolerance | Mean iterations | Forward solve failed | Gradient not finite "
        "| Objective error, largest | Gradient error, median | Gradient error, largest |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rtol in TOLERANCES:
        key = f"{rtol:.0e}"
        its = stat(key, "iterations")
        bad = sum(not r[key]["converged"] for r in records)
        lost_gradient = sum(not r[key]["gradient_finite"] for r in records)
        obj, grad = stat(key, "objective_error"), stat(key, "gradient_error")
        mark = " (today)" if rtol == TODAY else ""
        rows.append(
            f"| {key}{mark} | {np.mean(its):.0f} | {bad} | {lost_gradient} | "
            + (f"{max(obj):.1e} | {np.median(grad):.1e} | {max(grad):.1e} |" if grad else "| | |")
        )
    def finite(key: str) -> list[float]:
        return [r[key] for r in records if np.isfinite(r[key]) and r[key] > 0] or [float("nan")]

    floors, floors_diagonal = finite("floor"), finite("floor_diagonal")
    lost = sum(not (np.isfinite(r["floor"]) and r["floor"] > 0) for r in records)
    along = [
        "| Outer | p | Floor | Floor, diagonal | " + " | ".join(f"{t:.0e}" for t in TOLERANCES) + " |",
        "| ---: | ---: | ---: | ---: | " + " | ".join("---:" for _ in TOLERANCES) + " |",
    ]
    for r in records:
        its = " | ".join(str(r[f"{t:.0e}"]["iterations"]) for t in TOLERANCES)
        along.append(
            f"| {r['outer']} | {r['penalty']:.2f} | {r['floor']:.1e} | {r['floor_diagonal']:.1e} | {its} |"
        )
    report = [
        f"# Solver tolerance measurement, {study['title']} study, preset `{args.preset}`",
        "",
        f"Grid {grid.shape}, {completed} outer iterations of {inner} steps, seed 0, preconditioner "
        f"{preconditioner}, at most {base.maxiter} iterations per solve. {len(records)} designs sampled. "
        f"Wall time {elapsed:.0f} s.",
        "",
        "Errors are relative to the evaluation with the tightest tolerance that converged on the same",
        "design. The gradient is the adjoint gradient of the compliance with respect to the density,",
        "so its error includes that of the adjoint solve, made with the same tolerance.",
        "",
        *rows,
        "",
        "## The rounding floor",
        "",
        f"Residual reached, relative to the right-hand side, when the solver is asked for a tolerance it "
        f"cannot meet and stopped after {FLOOR_ITERATIONS} iterations: smallest {min(floors):.1e}, median "
        f"{np.median(floors):.1e}, largest {max(floors):.1e}. Today's tolerance is {TODAY:.0e}: the "
        f"margin between it and the worst floor is a factor {TODAY / max(floors):.0f}."
        + (f" On {lost} designs the probe did not return a finite residual." if lost else ""),
        "",
        f"With the diagonal preconditioner, stopped after {FLOOR_ITERATIONS_DIAGONAL} iterations: smallest "
        f"{min(floors_diagonal):.1e}, median {np.median(floors_diagonal):.1e}, largest "
        f"{max(floors_diagonal):.1e}; margin to today's tolerance, a factor "
        f"{TODAY / max(floors_diagonal):.1f}.",
        "",
        "## Iterations along the optimisation",
        "",
        *along,
        "",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"tolerance-{args.study}-{args.preset}"
    (args.out / f"{name}.md").write_text("\n".join(report), encoding="utf-8")
    (args.out / f"{name}.json").write_text(
        json.dumps({"study": args.study, "preset": args.preset, "records": records}), encoding="utf-8"
    )
    print("\n".join(report[:22]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
