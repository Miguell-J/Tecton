"""Ex02 — Viga MBB 2D: rigidez máxima sob restrição de massa (elasticidade linear).

Fase 2 (docs/PLAN.md): "benchmark clássico da viga MBB sob restrição rígida de fração de
volume e regularização por curvatura média"; aceite (CLAUDE.md §5): violação de massa < 1% e
treliça lisa sem artefatos de tabuleiro.

Meia-viga por simetria em :math:`[0,3]\\times[0,1]`: :math:`u_x = 0` em :math:`x = 0`
(simetria), rolete :math:`u_y = 0` no canto inferior direito, carga :math:`F = (0,-1)` no canto
superior esquerdo. Minimiza-se a complacência normalizada + :math:`\\mathcal R_{geom}` com
:math:`\\bar\\rho \\le V^*` pelo Lagrangiano Aumentado, com continuação de ε (largura da
interface, :math:`3h \\to h`) e de p (SIMP, :math:`1 \\to 3`).

Uso::

    python examples/ex02_mbb_beam_2d.py            # completa (máquina com ≥ 8 GB livres / Colab)
    python examples/ex02_mbb_beam_2d.py --quick    # reduzida
    python examples/ex02_mbb_beam_2d.py --smoke    # miniatura (valida o pipeline)

Saídas em ``outputs/ex02/``: ``ex02_result.png`` (geometria, von Mises, perda, restrições),
``ex02_summary.json`` e o histórico completo ``ex02_history.json``.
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
from tecton.physics.materials import SIMP
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.utils.grid import Grid

PRESETS: dict[str, dict[str, Any]] = {
    "full": dict(resolution=40, outer=40, inner=50, width=64, num_frequencies=48, fit_steps=800),
    "quick": dict(resolution=20, outer=24, inner=30, width=64, num_frequencies=48, fit_steps=500),
    "smoke": dict(resolution=8, outer=3, inner=4, width=16, num_frequencies=8, fit_steps=30),
}


def build_module(grid: Grid, multigrid: Any = "auto") -> LinearElasticity:
    nodes = grid.nodes_np()
    supports = np.zeros((*grid.node_shape, 2), bool)
    supports[..., 0] = np.isclose(nodes[..., 0], grid.lower[0])  # simetria
    supports[..., 1] = np.isclose(nodes[..., 0], grid.upper[0]) & np.isclose(
        nodes[..., 1], grid.lower[1]
    )
    load = nodal_point_load(grid, (grid.lower[0], grid.upper[1]), (0.0, -1.0))
    return LinearElasticity(
        grid,
        dirichlet=supports,
        loads=load,
        youngs=SIMP(1e-4, 1.0, 3.0),
        poisson=0.3,
        model="plane_stress",
        multigrid=multigrid,
    )


def run(args: argparse.Namespace, preset: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    connected = getattr(args, "connected", False)
    target_gap = getattr(args, "lambda2_min", None)
    res = args.resolution or preset["resolution"]
    outer = args.outer or preset["outer"]
    inner = args.inner or preset["inner"]
    vf = args.volume_fraction
    grid = Grid((3 * res, res), (0.0, 0.0), (3.0, 1.0))
    module = build_module(grid, multigrid_setting(args))
    h = grid.min_spacing
    model = init_model(
        grid,
        holes_sdf(grid, (6, 2), 0.35),
        key=jax.random.PRNGKey(args.seed),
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
        eps0=args.eps0_cells * h,
        eps_min=args.eps_min_cells * h,
        eps_decay=args.eps_decay,
        p0=1.0,
        p_max=3.0,
        p_step=0.25,
    )
    eps0 = jnp.asarray(schedule.eps0, jnp.float32)
    rho_init = density(model, grid, eps0)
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
    disp, _ = module.solve(rho, penalty=p_f)
    c_final = float(module.compliance(disp, rho, penalty=p_f))
    c_init_same_p = float(
        physics(density(model, grid, jnp.asarray(eps_f, jnp.float32)), jnp.asarray(p_f))[0]
    )
    vol = float(jnp.mean(rho))
    rho_np = np.asarray(rho)
    summary = {
        "grid": grid.shape,
        "outer": outer,
        "inner": inner,
        "elapsed_s": elapsed,
        "compliance_initial_design": c_init_same_p,
        "compliance_final": c_final,
        "volume_fraction": vol,
        "volume_target": vf,
        "mass_violation": max(0.0, vol / vf - 1.0),
        "mass_relative_error": abs(vol / vf - 1.0),
        "grayness": grayness(rho),
        "checkerboard_index": checkerboard_index(rho_np),
        "solid_components": connected_components(rho_np > 0.5),
        "final_constraint_violation": result.history["violation"][-1],
    }
    summary["connectivity_constraint"] = connected or target_gap is not None
    checks = {
        "violação de massa < 1%": (
            summary["mass_violation"] < 0.01,
            f"{100 * summary['mass_violation']:.3f}%",
        ),
        "sem tabuleiro (índice < 0.05)": (
            summary["checkerboard_index"] < 0.05,
            f"{summary['checkerboard_index']:.4f}",
        ),
        "treliça conexa (1 componente)": (
            summary["solid_components"] == 1,
            str(summary["solid_components"]),
        ),
        "complacência reduzida": (c_final < c_init_same_p, f"{c_init_same_p:.4g} → {c_final:.4g}"),
    }
    spectral_acceptance(summary, checks, rho_np, grid, target_gap, result.history)
    summary["acceptance"] = {k: bool(v[0]) for k, v in checks.items()}
    summary["accepted"] = report_acceptance("ex02 MBB", checks)

    out: Path = args.out
    vm = np.asarray(module.von_mises(disp, rho))
    plot_result(
        out / "ex02_result.png",
        grid,
        rho_np,
        sdf_on_cells(result.model, grid),
        vm,
        "tensão de von Mises (relaxada ρ^0.5)",
        result.history,
        vf,
        f"Viga MBB — grade {grid.shape}, V* = {vf}",
        pyvista_field="von_mises" if getattr(args, "pyvista", False) else None,
    )
    save_summary(out / "ex02_summary.json", summary, args)
    save_json(out / "ex02_history.json", result.history)
    if verbose:
        print(f"[ex02] figuras e resumo em {out.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, {"volume_fraction": 0.5, "out": "outputs/ex02", "lr": 2e-3})
    args = parser.parse_args()
    preset = PRESETS["smoke" if args.smoke else "quick" if args.quick else "full"]
    run(args, preset)


if __name__ == "__main__":
    main()
