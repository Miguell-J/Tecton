"""Ex01 — Dissipação térmica 2D ("volume-ponto"): árvore condutora sob restrição de volume.

Fase 1 (docs/PLAN.md): "problema clássico de otimização de dissipação térmica 2D (árvore
condutora sob restrição de volume)"; aceite (CLAUDE.md §5): converge para geometria condutora
suave e conexa.

Domínio :math:`[0,1]^2` com geração de calor uniforme :math:`q = 1`, sumidouro :math:`T = 0`
num trecho do lado esquerdo (:math:`|y - 1/2| \\le 0.05`), demais faces adiabáticas.
Condutividade SIMP :math:`k(\\rho) = k_{\\min} + \\rho^p(1-k_{\\min})`, :math:`k_{\\min} = 10^{-3}`.
Minimiza-se a complacência térmica :math:`\\mathbf f^T\\mathbf T` normalizada +
:math:`\\mathcal R_{geom}`, com :math:`\\bar\\rho \\le V^*` (Lagrangiano Aumentado), continuação
de ε (:math:`3h \\to h`) e de p (:math:`1 \\to 3`).

Uso::

    python examples/ex01_thermal_sink_2d.py            # completa
    python examples/ex01_thermal_sink_2d.py --quick    # reduzida
    python examples/ex01_thermal_sink_2d.py --smoke    # miniatura (valida o pipeline)

Saídas em ``outputs/ex01/``: ``ex01_result.png`` (geometria, temperatura, perda, restrições),
``ex01_summary.json`` e ``ex01_history.json``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from common import (
    GeometryWeights,
    add_common_arguments,
    checkerboard_index,
    connected_components,
    density,
    grayness,
    holes_sdf,
    init_model,
    make_problem,
    multigrid_setting,
    plot_result,
    report_acceptance,
    save_json,
    save_summary,
    sdf_on_cells,
    spectral_acceptance,
)
from tecton.optim.augmented_lagrangian import ALConfig
from tecton.optim.continuation import ContinuationSchedule
from tecton.optim.trainer import Trainer, TrainerConfig
from tecton.physics.materials import SIMP, Constant
from tecton.physics.modules.diffusion import Diffusion
from tecton.utils.grid import Grid

SINK_HALF_WIDTH = 0.05

PRESETS: dict[str, dict[str, Any]] = {
    "full": dict(resolution=80, outer=40, inner=50, width=64, num_frequencies=48, fit_steps=800),
    "quick": dict(resolution=40, outer=24, inner=30, width=64, num_frequencies=48, fit_steps=500),
    "smoke": dict(resolution=12, outer=3, inner=4, width=16, num_frequencies=8, fit_steps=30),
}


def sink_predicate(x: np.ndarray) -> np.ndarray:
    return np.isclose(x[..., 0], 0.0) & (np.abs(x[..., 1] - 0.5) <= SINK_HALF_WIDTH + 1e-12)


def build_module(grid: Grid, multigrid: Any = "auto") -> Diffusion:
    return Diffusion(
        grid,
        multigrid=multigrid,
        dirichlet=sink_predicate,
        dirichlet_value=0.0,
        source=Constant(1.0),
        conductivity=SIMP(1e-3, 1.0, 3.0),
    )


def run(args: argparse.Namespace, preset: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    connected = getattr(args, "connected", False)
    target_gap = getattr(args, "lambda2_min", None)
    res = args.resolution or preset["resolution"]
    outer = args.outer or preset["outer"]
    inner = args.inner or preset["inner"]
    vf = args.volume_fraction
    grid = Grid((res, res), (0.0, 0.0), (1.0, 1.0))
    module = build_module(grid, multigrid_setting(args))
    h = grid.min_spacing
    model = init_model(
        grid,
        holes_sdf(grid, (4, 4), 0.45),
        key=jax.random.PRNGKey(args.seed),
        width=preset["width"],
        num_frequencies=preset["num_frequencies"],
        frequency_scale=2.0,
        fit_steps=preset["fit_steps"],
    )

    def physics(rho: jax.Array, penalty: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        temp, info = module.solve(rho, penalty=penalty)
        c = module.compliance(temp, rho)
        return c, {
            "compliance": c,
            "t_max": jnp.max(temp),
            "krylov_its": info.krylov_iterations.astype(c.dtype),
        }

    schedule = ContinuationSchedule(
        eps0=args.eps0_cells * h,
        eps_min=args.eps_min_cells * h,
        eps_decay=args.eps_decay,
        p0=1.0,
        p_max=3.0,
        p_step=0.25,
    )
    rho_init = density(model, grid, jnp.asarray(schedule.eps0, jnp.float32))
    c0 = float(physics(rho_init, jnp.asarray(1.0))[0])
    problem = make_problem(
        grid,
        physics,
        connected=connected,
        lambda2_min=target_gap,
        volume_fraction=vf,
        objective_scale=c0,
        geometry=GeometryWeights(args.beta_eik, args.beta_area, args.beta_curv),
    )
    cfg = TrainerConfig(
        outer_iterations=outer,
        inner_steps=inner,
        learning_rate=args.lr,
        warmup_steps=inner,
        grad_clip_norm=1.0,
        al=ALConfig(tau0=5.0, gamma_tau=1.5, tau_max=1e3, eta_v=0.5),
        continuation=schedule,
        verbose=verbose,
        seed=args.seed,
    )
    t0 = time.perf_counter()
    result = Trainer(problem, model, cfg).run()
    elapsed = time.perf_counter() - t0

    eps_f, p_f = schedule.values(outer - 1)
    rho = density(result.model, grid, jnp.asarray(eps_f, jnp.float32))
    temp, _ = module.solve(rho, penalty=p_f)
    c_final = float(module.compliance(temp, rho))
    c_init_same_p = float(
        physics(density(model, grid, jnp.asarray(eps_f, jnp.float32)), jnp.asarray(p_f))[0]
    )
    vol = float(jnp.mean(rho))
    rho_np = np.asarray(rho)
    solid = rho_np > 0.5
    # o sumidouro fica na face x = 0, |y − 1/2| ≤ 0.05: células adjacentes devem ser sólidas
    sink_cells = grid.cell_mask(
        lambda x: (x[..., 0] < h) & (np.abs(x[..., 1] - 0.5) <= SINK_HALF_WIDTH + h)
    )
    summary = {
        "grid": grid.shape,
        "outer": outer,
        "inner": inner,
        "elapsed_s": elapsed,
        "compliance_initial_design": c_init_same_p,
        "compliance_final": c_final,
        "t_max_final": float(jnp.max(temp)),
        "volume_fraction": vol,
        "volume_target": vf,
        "volume_violation": max(0.0, vol / vf - 1.0),
        "grayness": grayness(rho),
        "checkerboard_index": checkerboard_index(rho_np),
        "solid_components": connected_components(solid),
        "sink_attached": bool(np.mean(solid[sink_cells]) > 0.5) if sink_cells.any() else False,
        "final_constraint_violation": result.history["violation"][-1],
    }
    summary["connectivity_constraint"] = connected or target_gap is not None
    checks = {
        "violação de volume < 1%": (
            summary["volume_violation"] < 0.01,
            f"{100 * summary['volume_violation']:.3f}%",
        ),
        "condutor conexo (1 componente)": (
            summary["solid_components"] == 1,
            str(summary["solid_components"]),
        ),
        "ligado ao sumidouro": (summary["sink_attached"], str(summary["sink_attached"])),
        "suave, sem tabuleiro (índice < 0.05)": (
            summary["checkerboard_index"] < 0.05,
            f"{summary['checkerboard_index']:.4f}",
        ),
        "complacência térmica reduzida": (
            c_final < c_init_same_p,
            f"{c_init_same_p:.4g} → {c_final:.4g}",
        ),
    }
    spectral_acceptance(summary, checks, rho_np, grid, target_gap, result.history)
    summary["acceptance"] = {k: bool(v[0]) for k, v in checks.items()}
    summary["accepted"] = report_acceptance("ex01 árvore condutora", checks)

    out: Path = args.out
    plot_result(
        out / "ex01_result.png",
        grid,
        rho_np,
        sdf_on_cells(result.model, grid),
        np.asarray(temp),
        "temperatura T (sumidouro em x = 0, y ≈ 0.5)",
        result.history,
        vf,
        f"Árvore condutora — grade {grid.shape}, V* = {vf}",
        pyvista_field="temperature" if getattr(args, "pyvista", False) else None,
    )
    save_summary(out / "ex01_summary.json", summary, args)
    save_json(out / "ex01_history.json", result.history)
    if verbose:
        print(f"[ex01] figuras e resumo em {out.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, {"volume_fraction": 0.3, "out": "outputs/ex01", "lr": 2e-3})
    args = parser.parse_args()
    preset = PRESETS["smoke" if args.smoke else "quick" if args.quick else "full"]
    run(args, preset)


if __name__ == "__main__":
    main()
