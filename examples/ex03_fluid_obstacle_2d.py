"""Ex03 — Obstáculo de arrasto mínimo em escoamento de Stokes/Navier–Stokes–Brinkman 2D.

Fase 3 (docs/PLAN.md): "escoamento Brinkman 2D (arrasto mínimo sob área/força alvo)"; aceite:
"perfil hidrodinâmico suave que reduz a potência dissipada mantendo área fixa".

Caixa :math:`[0,3]\\times[0,1.5]` com escoamento uniforme imposto na fronteira
(:math:`\\mathbf v = (1, 0)`), obstáculo sólido (:math:`\\rho = 1`) inicialmente circular. Minimiza-se a
potência dissipada :math:`\\Phi = \\int\\nu|\\nabla\\mathbf v|^2 + \\alpha(\\rho)|\\mathbf v|^2` (normalizada)
+ :math:`\\mathcal R_{geom}`, com **área do obstáculo fixa** (igualdade no Lagrangiano Aumentado)
e uma faixa junto à fronteira mantida fluida (``DesignMask``). Continuação de ε e do
parâmetro de convexidade :math:`q` da lei de Brinkman corrigida (docs/ERRATA.md E1).

O ótimo clássico (Borrvall & Petersson, 2003) é um corpo simétrico alongado com
extremidades afiladas — **não** um círculo: a física, e não a regularização, define a forma.

Uso::

    python examples/ex03_fluid_obstacle_2d.py                  # Stokes, completa
    python examples/ex03_fluid_obstacle_2d.py --navier-stokes   # Re = 1/ν com convecção
    python examples/ex03_fluid_obstacle_2d.py --quick | --smoke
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
    connected_components,
    density,
    grayness,
    init_model,
    make_problem,
    plot_result,
    report_acceptance,
    run_with_checkpoints,
    save_json,
    save_summary,
    sdf_on_cells,
    spectral_acceptance,
)
from tecton.geom.projection import DesignMask
from tecton.geom.sdf import sphere_sdf
from tecton.optim.augmented_lagrangian import ALConfig
from tecton.optim.continuation import ContinuationSchedule
from tecton.optim.trainer import Trainer, TrainerConfig
from tecton.physics.materials import Brinkman
from tecton.physics.modules.fluid_brinkman import BrinkmanFlow
from tecton.utils.grid import Grid

PRESETS: dict[str, dict[str, Any]] = {
    "full": dict(resolution=48, outer=40, inner=40, width=64, num_frequencies=32, fit_steps=800),
    "quick": dict(resolution=24, outer=24, inner=30, width=64, num_frequencies=32, fit_steps=500),
    "smoke": dict(resolution=8, outer=3, inner=4, width=16, num_frequencies=8, fit_steps=30),
}
CENTER = (1.5, 0.75)
RADIUS = 0.25


def build_module(
    grid: Grid, viscosity: float, convection: bool, multigrid: bool = False
) -> BrinkmanFlow:
    def uniform(x: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape)
        out[..., 0] = 1.0
        return out

    margin = 0.25
    keep_fluid = DesignMask.from_predicates(
        grid,
        void=lambda x: (
            (x[..., 0] < margin)
            | (x[..., 0] > grid.upper[0] - margin)
            | (x[..., 1] < margin)
            | (x[..., 1] > grid.upper[1] - margin)
        ),
    )
    alpha_max = 5e3 * viscosity / RADIUS**2  # número de Darcy ~ 2e-4 em relação ao obstáculo
    return BrinkmanFlow(
        grid,
        viscosity=viscosity,
        boundary_velocity=uniform,
        convection=convection,
        multigrid=multigrid,
        brinkman=Brinkman(alpha_max, q=1.0),
        design_mask=keep_fluid,
    )


def aspect_ratio(solid: np.ndarray, grid: Grid) -> float:
    if not solid.any():
        return 0.0
    xc = grid.cell_centers_np()[solid]
    span = xc.max(axis=0) - xc.min(axis=0) + np.asarray(grid.spacing)
    return float(span[0] / span[1])


def run(args: argparse.Namespace, preset: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    connected = getattr(args, "connected", False)
    target_gap = getattr(args, "lambda2_min", None)
    res = args.resolution or preset["resolution"]
    outer = args.outer or preset["outer"]
    inner = args.inner or preset["inner"]
    grid = Grid((2 * res, res), (0.0, 0.0), (3.0, 1.5))
    module = build_module(
        grid, args.viscosity, args.navier_stokes, getattr(args, "multigrid", False)
    )
    h = grid.min_spacing
    model = init_model(
        grid,
        sphere_sdf(jnp.asarray(CENTER), RADIUS),
        key=jax.random.PRNGKey(args.seed),
        width=preset["width"],
        num_frequencies=preset["num_frequencies"],
        frequency_scale=1.0,
        fit_steps=preset["fit_steps"],
    )
    schedule = ContinuationSchedule(
        eps0=args.eps0_cells * h,
        eps_min=args.eps_min_cells * h,
        eps_decay=args.eps_decay,
        p0=1.0,
        p_max=10.0,
        p_step=1.0,
    )
    eps0 = jnp.asarray(schedule.eps0, jnp.float32)
    rho_init = density(model, grid, eps0)
    area_fraction = float(jnp.mean(module.effective_density(rho_init)))

    def physics(rho: jax.Array, penalty: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        state, info = module.solve(rho, penalty=penalty)
        phi = module.dissipated_power(state, rho, penalty)
        force = module.brinkman_force(state, rho, penalty)
        return phi, {
            "dissipation": phi,
            "drag": force[0],
            "lift": force[1],
            "krylov_its": info.krylov_iterations.astype(phi.dtype),
        }

    phi0 = float(physics(rho_init, jnp.asarray(1.0))[0])
    problem = make_problem(
        grid,
        physics,
        connected=connected,
        lambda2_min=target_gap,
        volume_fraction=area_fraction,
        objective_scale=phi0,
        volume_constraint="equality",
        density_map=module.effective_density,
        geometry=GeometryWeights(args.beta_eik, args.beta_area, args.beta_curv),
    )
    cfg = TrainerConfig(
        outer_iterations=outer,
        inner_steps=inner,
        learning_rate=args.lr,
        warmup_steps=inner,
        grad_clip_norm=1.0,
        al=ALConfig(tau0=10.0, gamma_tau=1.5, tau_max=1e4, eta_v=0.5),
        continuation=schedule,
        verbose=verbose,
        seed=args.seed,
    )
    t0 = time.perf_counter()
    result = run_with_checkpoints(
        Trainer(problem, model, cfg), args, preset, "ex03_fluid_obstacle_2d"
    )
    elapsed = time.perf_counter() - t0

    eps_f, q_f = schedule.values(outer - 1)
    rho = density(result.model, grid, jnp.asarray(eps_f, jnp.float32))
    state, _ = module.solve(rho, penalty=q_f)
    phi_final = float(module.dissipated_power(state, rho, q_f))
    phi_init = float(
        physics(density(model, grid, jnp.asarray(eps_f, jnp.float32)), jnp.asarray(q_f))[0]
    )
    force = np.asarray(module.brinkman_force(state, rho, q_f))
    rho_eff = np.asarray(module.effective_density(rho))
    solid = rho_eff > 0.5
    area = float(np.mean(rho_eff))
    summary = {
        "grid": grid.shape,
        "outer": outer,
        "inner": inner,
        "elapsed_s": elapsed,
        "navier_stokes": bool(args.navier_stokes),
        "viscosity": args.viscosity,
        "dissipation_initial_shape": phi_init,
        "dissipation_final": phi_final,
        "drag_final": float(force[0]),
        "lift_final": float(force[1]),
        "area_fraction": area,
        "area_target": area_fraction,
        "area_relative_error": abs(area / area_fraction - 1.0),
        "aspect_ratio": aspect_ratio(solid, grid),
        "solid_components": connected_components(solid),
        "grayness": grayness(rho),
        "final_constraint_violation": result.history["violation"][-1],
    }
    summary["connectivity_constraint"] = connected or target_gap is not None
    checks = {
        "área fixa (erro < 1%)": (
            summary["area_relative_error"] < 0.01,
            f"{100 * summary['area_relative_error']:.3f}%",
        ),
        "potência dissipada reduzida": (phi_final < phi_init, f"{phi_init:.4g} → {phi_final:.4g}"),
        "corpo alongado (razão de aspecto > 1.2)": (
            summary["aspect_ratio"] > 1.2,
            f"{summary['aspect_ratio']:.2f}",
        ),
        "obstáculo único (1 componente)": (
            summary["solid_components"] == 1,
            str(summary["solid_components"]),
        ),
    }
    spectral_acceptance(summary, checks, rho_eff, grid, target_gap, result.history)
    summary["acceptance"] = {k: bool(v[0]) for k, v in checks.items()}
    summary["accepted"] = report_acceptance("ex03 obstáculo", checks)

    out: Path = args.out
    speed = np.asarray(jnp.linalg.norm(module.cell_velocity(state), axis=-1))
    plot_result(
        out / "ex03_result.png",
        grid,
        rho_eff,
        sdf_on_cells(result.model, grid),
        speed,
        "|v| (escoamento da esquerda para a direita)",
        result.history,
        area_fraction,
        f"Obstáculo de arrasto mínimo — grade {grid.shape}, "
        f"{'Navier–Stokes' if args.navier_stokes else 'Stokes'}, ν = {args.viscosity}",
        pyvista_field="speed" if getattr(args, "pyvista", False) else None,
    )
    save_summary(out / "ex03_summary.json", summary, args)
    save_json(out / "ex03_history.json", result.history)
    if verbose:
        print(f"[ex03] figuras e resumo em {out.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(
        parser, {"volume_fraction": 0.0, "out": "outputs/ex03", "lr": 2e-3, "beta_area": 2e-3}
    )
    parser.add_argument("--multigrid", action="store_true", help="ciclo V no bloco de velocidade")
    parser.add_argument("--viscosity", type=float, default=1.0)
    parser.add_argument("--navier-stokes", action="store_true", help="inclui o termo convectivo")
    parser.add_argument("--resume-dir", type=Path, help="persistir e retomar ciclos completos")
    args = parser.parse_args()
    if args.navier_stokes and args.viscosity == 1.0:
        args.viscosity = 0.05  # Re = U·L/ν = 20 por padrão
    preset = PRESETS["smoke" if args.smoke else "quick" if args.quick else "full"]
    run(args, preset)


if __name__ == "__main__":
    main()
