"""Ex04 — Otimização multifísica acoplada 2D (termo-mecânica e fluido-estrutura).

Fase 3 (docs/PLAN.md): "ex04 demonstra convergência simultânea de dois módulos físicos acoplados
(ex.: termo-mecânico e fluido-estrutura) respeitando todas as restrições do Lagrangiano
Aumentado". O acoplamento é feito pelo orquestrador genérico ``tecton.physics.coupler.MultiPhysics``
(cascata com adjunto encadeado); os mapas de acoplamento são definidos aqui, fora do núcleo.

Casos
-----
* ``--case thermo`` (padrão): placa :math:`[0,2]\\times[0,1]` engastada à esquerda, que também é o
  sumidouro térmico (:math:`T = 0`); geração de calor uniforme e carga vertical na borda direita.
  A temperatura induz dilatação térmica :math:`\\alpha_T(T - T_0)\\mathbf I` na elasticidade.
  Minimiza-se :math:`w_m\\,c_{mec}/c_{mec}^0 + w_t\\,c_{ter}/c_{ter}^0` com :math:`\\bar\\rho \\le V^*`.
* ``--case fsi``: canal :math:`[0,3]\\times[0,1]` com escoamento uniforme de Stokes–Brinkman; a
  estrutura, ancorada no fundo, recebe a força de corpo :math:`\\alpha(\\rho)\\mathbf v` do fluido.
  Minimiza-se a complacência estrutural sob a carga do fluido com quantidade de material fixa.

Uso::

    python examples/ex04_multiphysics_2d.py [--case thermo|fsi] [--quick|--smoke]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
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
from tecton.geom.projection import DesignMask
from tecton.geom.sdf import box_sdf
from tecton.optim.augmented_lagrangian import ALConfig
from tecton.optim.continuation import ContinuationSchedule
from tecton.optim.trainer import Trainer, TrainerConfig
from tecton.physics.coupler import Coupling, MultiPhysics
from tecton.physics.materials import SIMP, Brinkman, Constant
from tecton.physics.modules.diffusion import Diffusion
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.fluid_brinkman import BrinkmanFlow
from tecton.utils.grid import Grid

PRESETS: dict[str, dict[str, Any]] = {
    "full": dict(resolution=40, outer=40, inner=40, width=64, num_frequencies=48, fit_steps=800),
    "quick": dict(resolution=20, outer=24, inner=30, width=64, num_frequencies=48, fit_steps=500),
    "smoke": dict(resolution=6, outer=3, inner=4, width=16, num_frequencies=8, fit_steps=30),
}


def build_thermo(
    res: int, multigrid: Any = "auto"
) -> tuple[Grid, MultiPhysics, Callable[..., Any], str, Any]:
    grid = Grid((2 * res, res), (0.0, 0.0), (2.0, 1.0))
    left = lambda x: np.isclose(x[..., 0], 0.0)  # noqa: E731
    thermal = Diffusion(
        grid,
        dirichlet=left,
        source=Constant(1.0),
        conductivity=SIMP(1e-3, 1.0, 3.0),
        multigrid=multigrid,
    )
    clamp = np.broadcast_to(left(grid.nodes_np())[..., None], (*grid.node_shape, 2))
    mech = LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=nodal_point_load(grid, (2.0, 0.5), (0.0, -1.0)),
        youngs=SIMP(1e-4, 1.0, 3.0),
        poisson=0.3,
        multigrid=multigrid,
        thermal_expansion=2e-3,
    )
    system = MultiPhysics(
        {"thermal": thermal, "mech": mech},
        [Coupling("thermal", "mech", "temperature", lambda t, rho: t)],
    )

    def physics_parts(rho: jax.Array, penalty: jax.Array) -> dict[str, jax.Array]:
        states, infos = system.solve(rho, penalty=penalty)
        temp = states["thermal"]
        c_mech = mech.compliance(states["mech"], rho, {"temperature": temp}, penalty)
        c_th = thermal.compliance(temp, rho)
        return {
            "c_mech": c_mech,
            "c_thermal": c_th,
            "t_max": jnp.max(temp),
            "converged": (infos["thermal"].converged & infos["mech"].converged).astype(c_th.dtype),
            "_field": jnp.linalg.norm(states["mech"], axis=-1),
        }

    return grid, system, physics_parts, "|deslocamento| (termo-mecânico)", None


def build_fsi(
    res: int, multigrid: Any = "auto"
) -> tuple[Grid, MultiPhysics, Callable[..., Any], str, DesignMask]:
    grid = Grid((3 * res, res), (0.0, 0.0), (3.0, 1.0))

    def uniform(x: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape)
        out[..., 0] = 1.0
        return out

    keep_fluid = DesignMask.from_predicates(
        grid, void=lambda x: (x[..., 0] < 0.5) | (x[..., 0] > 2.5) | (x[..., 1] > 0.8)
    )
    fluid = BrinkmanFlow(
        grid,
        viscosity=0.1,
        boundary_velocity=uniform,
        brinkman=Brinkman(2e3, q=1.0),
        design_mask=keep_fluid,
    )
    bottom = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 1], 0.0)[..., None], (*grid.node_shape, 2)
    )
    mech = LinearElasticity(
        grid,
        dirichlet=bottom,
        youngs=SIMP(1e-4, 1.0, 3.0),
        poisson=0.3,
        design_mask=keep_fluid,
        multigrid=multigrid,
    )
    system = MultiPhysics(
        {"fluid": fluid, "mech": mech},
        [Coupling("fluid", "mech", "body_force", lambda s, rho: fluid.body_force_on_solid(s, rho))],
    )

    def physics_parts(rho: jax.Array, penalty: jax.Array) -> dict[str, jax.Array]:
        states, infos = system.solve(rho, penalty=penalty)
        force = fluid.body_force_on_solid(states["fluid"], rho)
        c_mech = mech.compliance(states["mech"], rho, {"body_force": force}, penalty)
        drag = fluid.brinkman_force(states["fluid"], rho)[0]
        return {
            "c_mech": c_mech,
            "drag": drag,
            "converged": (infos["fluid"].converged & infos["mech"].converged).astype(c_mech.dtype),
            "_field": jnp.linalg.norm(fluid.cell_velocity(states["fluid"]), axis=-1),
        }

    return grid, system, physics_parts, "|v| do fluido (estrutura ancorada no fundo)", keep_fluid


def run(args: argparse.Namespace, preset: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    connected = getattr(args, "connected", False)
    target_gap = getattr(args, "lambda2_min", None)
    res = args.resolution or preset["resolution"]
    outer = args.outer or preset["outer"]
    inner = args.inner or preset["inner"]
    if args.case == "thermo":
        grid, _system, parts, field_title, mask = build_thermo(res, multigrid_setting(args))
        target = holes_sdf(grid, (4, 2), 0.35)
        vf, constraint = args.volume_fraction, "inequality"
    else:
        grid, _system, parts, field_title, mask = build_fsi(res, multigrid_setting(args))
        target = box_sdf(jnp.asarray([1.5, 0.25]), jnp.asarray([0.3, 0.25]), rounding=0.05)
        vf, constraint = None, "equality"
    h = grid.min_spacing
    model = init_model(
        grid,
        target,
        key=jax.random.PRNGKey(args.seed),
        width=preset["width"],
        num_frequencies=preset["num_frequencies"],
        frequency_scale=1.5,
        fit_steps=preset["fit_steps"],
    )
    schedule = ContinuationSchedule(
        eps0=args.eps0_cells * h,
        eps_min=args.eps_min_cells * h,
        eps_decay=args.eps_decay,
        p0=1.0,
        p_max=3.0,
        p_step=0.25,
    )
    rho_init = density(model, grid, jnp.asarray(schedule.eps0, jnp.float32))
    density_map = (lambda r: mask.solid * 1.0 + mask.free * r) if mask is not None else None
    if vf is None:  # fsi: quantidade de material fixa = a do projeto inicial
        vf = float(jnp.mean(density_map(rho_init) if density_map else rho_init))
    ref = parts(rho_init, jnp.asarray(1.0))
    scales = {k: float(v) for k, v in ref.items() if k.startswith("c_")}

    def physics(rho: jax.Array, penalty: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        p = parts(rho, penalty)
        j = args.w_mech * p["c_mech"] / scales["c_mech"]
        if "c_thermal" in p:
            j = j + args.w_thermal * p["c_thermal"] / scales["c_thermal"]
        return j, {k: v for k, v in p.items() if not k.startswith("_")}

    problem = make_problem(
        grid,
        physics,
        connected=connected,
        lambda2_min=target_gap,
        volume_fraction=vf,
        objective_scale=1.0,
        volume_constraint=constraint,
        density_map=density_map,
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
    result = Trainer(problem, model, cfg).run()
    elapsed = time.perf_counter() - t0

    eps_f, p_f = schedule.values(outer - 1)
    rho = density(result.model, grid, jnp.asarray(eps_f, jnp.float32))
    j_final, final_parts = physics(rho, jnp.asarray(p_f))
    j_init, _ = physics(density(model, grid, jnp.asarray(eps_f, jnp.float32)), jnp.asarray(p_f))
    rho_eff = np.asarray(density_map(rho) if density_map else rho)
    vol = float(np.mean(rho_eff))
    rel = vol / vf - 1.0
    violation = max(0.0, rel) if constraint == "inequality" else abs(rel)
    summary = {
        "case": args.case,
        "grid": grid.shape,
        "outer": outer,
        "inner": inner,
        "elapsed_s": elapsed,
        "objective_initial_design": float(j_init),
        "objective_final": float(j_final),
        "volume_fraction": vol,
        "volume_target": vf,
        "volume_constraint": constraint,
        "volume_violation": violation,
        "both_physics_converged": bool(final_parts["converged"] > 0.5),
        "solid_components": connected_components(rho_eff > 0.5),
        "checkerboard_index": checkerboard_index(rho_eff),
        "final_constraint_violation": result.history["violation"][-1],
        **{k: float(v) for k, v in final_parts.items() if k != "converged"},
    }
    summary["connectivity_constraint"] = connected or target_gap is not None
    checks = {
        "restrição de material (< 1%)": (violation < 0.01, f"{100 * violation:.3f}%"),
        "dois módulos convergidos": (
            summary["both_physics_converged"],
            str(summary["both_physics_converged"]),
        ),
        "objetivo acoplado reduzido": (
            float(j_final) < float(j_init),
            f"{float(j_init):.4g} → {float(j_final):.4g}",
        ),
        "estrutura conexa (1 componente)": (
            summary["solid_components"] == 1,
            str(summary["solid_components"]),
        ),
    }
    spectral_acceptance(summary, checks, rho_eff, grid, target_gap, result.history)
    summary["acceptance"] = {k: bool(v[0]) for k, v in checks.items()}
    summary["accepted"] = report_acceptance(f"ex04 {args.case}", checks)

    out: Path = args.out
    field = np.asarray(parts(rho, jnp.asarray(p_f))["_field"])
    plot_result(
        out / f"ex04_{args.case}_result.png",
        grid,
        rho_eff,
        sdf_on_cells(result.model, grid),
        field,
        field_title,
        result.history,
        vf,
        f"Multifísica ({args.case}) — grade {grid.shape}",
        pyvista_field=("displacement_norm" if args.case == "thermo" else "speed")
        if getattr(args, "pyvista", False)
        else None,
    )
    save_summary(out / f"ex04_{args.case}_summary.json", summary, args)
    save_json(out / f"ex04_{args.case}_history.json", result.history)
    if verbose:
        print(f"[ex04] figuras e resumo em {out.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, {"volume_fraction": 0.4, "out": "outputs/ex04", "lr": 2e-3})
    parser.add_argument("--case", choices=("thermo", "fsi"), default="thermo")
    parser.add_argument("--w-mech", type=float, default=1.0)
    parser.add_argument("--w-thermal", type=float, default=0.5)
    args = parser.parse_args()
    preset = PRESETS["smoke" if args.smoke else "quick" if args.quick else "full"]
    run(args, preset)


if __name__ == "__main__":
    main()
