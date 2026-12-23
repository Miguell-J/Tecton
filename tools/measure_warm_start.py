"""Measure cold against warm starts of the linear solve along a real study (DR-0002).

Usage::

    python tools/measure_warm_start.py --preset quick --out measurement
    python tools/measure_warm_start.py --preset quick --preconditioner multigrid --out measurement

The MBB study of ``examples/ex02_mbb_beam_2d.py`` runs exactly as the example runs it. At every
optimisation step the linear system of that step is solved twice more, outside the optimisation:

* cold: from the zero start, as today;
* warm: from the solution of the previous step, with the stopping threshold of the cold solve
  (alternative C of DR-0002: the right-hand side, and therefore the threshold, is unchanged).

With each preconditioner the two solves are also timed, apart from one another, together with the
whole optimisation step: the owner's criterion is a gain in total time, not in iterations. In a step
the engine solves the forward system once and an adjoint one, which no start is known for.

Only iteration counts, norms and times are recorded. Nothing computed here is fed back into the study,
so no result of the study changes (class M0).
"""

from __future__ import annotations

import argparse
import json
import statistics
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

import ex02_mbb_beam_2d as ex02  # noqa: E402
from common import GeometryWeights, density, holes_sdf, init_model, make_problem  # noqa: E402
from tecton.optim.augmented_lagrangian import ALConfig, update_al_state  # noqa: E402
from tecton.optim.continuation import ContinuationSchedule  # noqa: E402
from tecton.optim.trainer import Trainer, TrainerConfig  # noqa: E402
from tecton.physics.adjoint import krylov_solve, tree_norm, tree_sub  # noqa: E402
from tecton.utils.grid import Grid  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preset", choices=sorted(ex02.PRESETS), default="quick")
    parser.add_argument("--preconditioner", choices=("diagonal", "multigrid"), default="diagonal")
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
    u_init = module.initial_state(jnp.float64)
    krylov = module.krylov

    def preconditioner(rho_eff: jax.Array, pen: jax.Array) -> Any:
        if args.preconditioner == "diagonal":
            return module.jacobi_inverse(rho_eff, {}, pen)
        return module.preconditioner(rho_eff, {}, pen, u_init)

    @jax.jit
    def solve(rho: jax.Array, pen: jax.Array, x0: jax.Array) -> tuple:
        """One solve from ``x0``, to be timed; a zero start costs the same as the engine's."""
        rho_eff = module.effective_density(rho).astype(jnp.float64)
        r0, operator = jax.linearize(lambda u: module.residual(u, rho_eff, {}, pen), u_init)
        return krylov_solve(operator, -r0, krylov, preconditioner(rho_eff, pen), x0)

    def timed(rho: jax.Array, pen: jax.Array, x0: jax.Array) -> float:
        begin = time.perf_counter()
        jax.block_until_ready(solve(rho, pen, x0))
        return time.perf_counter() - begin

    @jax.jit
    def measure(rho: jax.Array, pen: jax.Array, x0: jax.Array) -> tuple:
        rho_eff = module.effective_density(rho).astype(jnp.float64)

        def residual(u: jax.Array) -> jax.Array:
            return module.residual(u, rho_eff, {}, pen)

        r0, operator = jax.linearize(residual, u_init)
        b = -r0
        pre = preconditioner(rho_eff, pen)
        x_cold, cold = krylov_solve(operator, b, krylov, pre)
        theta = tree_norm(tree_sub(b, operator(x0))) / tree_norm(b)
        x_warm, warm = krylov_solve(operator, b, krylov, pre, x0)
        apart = tree_norm(tree_sub(x_warm, x_cold)) / tree_norm(x_cold)
        return x_cold, cold.iterations, warm.iterations, theta, apart, cold.converged & warm.converged

    rho_of = eqx.filter_jit(lambda m, eps: density(m, grid, eps))
    records = []
    x_prev = jnp.zeros_like(u_init)
    started = time.perf_counter()
    for k in range(outer):
        cont = trainer._continuation(k)
        pen = jnp.asarray(cont.penalty, jnp.float64)
        for i in range(inner):
            trainer.key, sub = jax.random.split(trainer.key)
            begin = time.perf_counter()
            new_model, new_opt, loss, gnorm, _ = jax.block_until_ready(
                trainer._step(trainer.model, trainer.opt_state, cont, trainer.al_state, sub)
            )
            step_s = time.perf_counter() - begin
            if not (np.isfinite(float(loss)) and np.isfinite(float(gnorm))):
                print(f"non-finite value at outer {k}, inner {i}; measurement stops here")
                outer = k
                break
            # the system this step solved belongs to the model that entered the step
            rho_now = rho_of(trainer.model, cont.eps)
            x_cold, n_cold, n_warm, theta, apart, ok = measure(rho_now, pen, x_prev)
            records.append(
                {
                    "outer": k,
                    "inner": i,
                    "cold": int(n_cold),
                    "warm": int(n_warm),
                    "theta": float(theta),
                    "apart": float(apart),
                    "converged": bool(ok),
                    "step_s": step_s,
                    "cold_s": timed(rho_now, pen, jnp.zeros_like(u_init)),
                    "warm_s": timed(rho_now, pen, x_prev),
                }
            )
            x_prev = x_cold
            trainer.model, trainer.opt_state = new_model, new_opt
        else:
            trainer.key, sub = jax.random.split(trainer.key)
            ev = trainer._evaluate(trainer.model, cont, sub)
            trainer.al_state, _ = update_al_state(
                trainer.al_state, ev.equality, ev.inequality, cfg.al
            )
            continue
        break
    elapsed = time.perf_counter() - started

    # --- the report -----------------------------------------------------------------------------
    usable = records[1:]  # the very first step has no previous solution
    jumps = [r for r in usable if r["inner"] == 0]
    inside = [r for r in usable if r["inner"] > 0]

    def line(name: str, rows: list[dict]) -> str:
        if not rows:
            return f"| {name} | 0 | | | | |"
        cold = sum(r["cold"] for r in rows)
        warm = sum(r["warm"] for r in rows)
        return (
            f"| {name} | {len(rows)} | {cold / len(rows):.0f} | {warm / len(rows):.0f} "
            f"| {100 * (1 - warm / cold):.1f} % | {statistics.median(r['theta'] for r in rows):.2e} |"
        )

    step_ms, cold_ms, warm_ms = (
        1e3 * statistics.median(r[key] for r in usable) for key in ("step_s", "cold_s", "warm_s")
    )
    per_outer = []
    for k in sorted({r["outer"] for r in usable}):
        rows = [r for r in usable if r["outer"] == k]
        cold, warm = sum(r["cold"] for r in rows), sum(r["warm"] for r in rows)
        per_outer.append(
            f"| {k} | {cold / len(rows):.0f} | {warm / len(rows):.0f} | {100 * (1 - warm / cold):.1f} % |"
        )
    report = [
        f"# Warm start measurement, MBB study, preset `{args.preset}`",
        "",
        f"Grid {grid.shape}, {outer} outer iterations of {inner} steps, seed 0, "
        f"Krylov method `{krylov.method}`, {args.preconditioner} preconditioner, relative tolerance "
        f"{krylov.tolerances(np.dtype('float64'))[0]:.0e}. Wall time {elapsed:.0f} s.",
        "",
        "Cold: zero start, as today. Warm: start from the previous step's solution, same stopping",
        "threshold as the cold solve (alternative C of DR-0002). Theta is the residual of the warm",
        "starting point divided by the residual of the cold starting point.",
        "",
        "| Steps | Count | Mean cold iterations | Mean warm iterations | Iterations saved | Median theta |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        line("All", usable),
        line("Within an outer iteration", inside),
        line("First step after a continuation change", jumps),
        "",
        f"All solves converged: {all(r['converged'] for r in records)}. "
        f"Largest relative distance between the cold and warm solutions: "
        f"{max(r['apart'] for r in usable):.2e}.",
        "",
        f"Median times on `{jax.devices()[0]}`: whole step {step_ms:.1f} ms; forward solve from zero "
        f"{cold_ms:.1f} ms, from the previous solution {warm_ms:.1f} ms. A warm start would save "
        f"{100 * (cold_ms - warm_ms) / step_ms:.1f} % of the step.",
        "",
        "| Outer iteration | Mean cold | Mean warm | Saved |",
        "| ---: | ---: | ---: | ---: |",
        *per_outer,
        "",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"warm-start-{args.preset}-{args.preconditioner}"
    (args.out / f"{name}.md").write_text("\n".join(report), encoding="utf-8")
    (args.out / f"{name}.json").write_text(
        json.dumps({"preset": args.preset, "grid": grid.shape, "records": records}), encoding="utf-8"
    )
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
