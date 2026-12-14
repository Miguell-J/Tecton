"""Ex05 — Vitrine 3D: viga em balanço com Neural SDF + exportação STL fechada.

Fase 4 (docs/PLAN.md): "validação 3D com exportação STL"; aceite (CLAUDE.md §5): otimização
3D (elasticidade 3D) executa sem estouro de memória e a malha ``.stl`` gerada é fechada
(*watertight*), sem faces degeneradas.

Domínio :math:`[0,2]\\times[0,1]\\times[0,1]`, engaste em :math:`x = 0`, carga vertical concentrada
no meio da aresta inferior livre. Minimiza-se a complacência normalizada + :math:`\\mathcal R_{geom}`
com :math:`\\bar\\rho \\le V^*` (Lagrangiano Aumentado), continuação de ε e p. Ao final a
isossuperfície :math:`\\phi_\\theta = 0` é extraída por Marching Cubes numa grade 2× mais fina e
gravada em STL (binário) e OBJ, com diagnóstico de malha.

Uso::

    python examples/ex05_3d_showcase.py            # 48×24×24 (GPU/Colab ou máquina com memória)
    python examples/ex05_3d_showcase.py --quick    # 24×12×12
    python examples/ex05_3d_showcase.py --smoke    # miniatura (valida o pipeline)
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
    holes_sdf,
    init_model,
    make_problem,
    multigrid_setting,
    report_acceptance,
    run_with_checkpoints,
    save_json,
    save_summary,
    spectral_acceptance,
)
from tecton.geom.export import (
    extract_isosurface,
    mesh_diagnostics,
    sample_on_nodes,
    write_obj,
    write_stl,
)
from tecton.optim.augmented_lagrangian import ALConfig
from tecton.optim.continuation import ContinuationSchedule
from tecton.optim.trainer import Trainer, TrainerConfig
from tecton.physics.materials import SIMP
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.utils.grid import Grid

PRESETS: dict[str, dict[str, Any]] = {
    "full": dict(resolution=24, outer=30, inner=40, width=64, num_frequencies=48, fit_steps=600),
    "quick": dict(resolution=12, outer=20, inner=30, width=64, num_frequencies=32, fit_steps=400),
    "smoke": dict(resolution=4, outer=3, inner=3, width=16, num_frequencies=8, fit_steps=20),
}


def build_module(grid: Grid, multigrid: Any = "auto") -> LinearElasticity:
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 3)
    )
    load = nodal_point_load(grid, (grid.upper[0], 0.5, 0.0), (0.0, 0.0, -1.0))
    return LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=load,
        youngs=SIMP(1e-4, 1.0, 3.0),
        poisson=0.3,
        multigrid=multigrid,
    )


def plot_3d_result(
    path: Path,
    rho: np.ndarray,
    history: dict[str, Any],
    vf: float,
    title: str,
    mesh_info: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    mids = [n // 2 for n in rho.shape]
    names = ("corte z = meio (plano xy)", "corte y = meio (plano xz)", "corte x = meio (plano yz)")
    slices = (rho[:, :, mids[2]], rho[:, mids[1], :], rho[mids[0], :, :])
    for ax, sl, name in zip(axes[0], slices, names, strict=True):
        im = ax.imshow(sl.T, origin="lower", cmap="Greys", vmin=0, vmax=1)
        ax.set_title(name)
        fig.colorbar(im, ax=ax, fraction=0.046)
    inner = [v for block in history["inner_loss"] for v in block]
    axes[1, 0].plot(inner, lw=0.8)
    axes[1, 0].set_title("curva de perda (L_A por passo)")
    axes[1, 0].grid(alpha=0.3)
    viol = np.maximum(np.asarray(history["violation"], float), 1e-12)
    axes[1, 1].semilogy(viol, "o-", ms=3, color="tab:red", label="violação v_k")
    ax2 = axes[1, 1].twinx()
    ax2.plot(
        [m.get("volume", np.nan) for m in history["metrics"]],
        "s-",
        ms=3,
        color="tab:blue",
        label="volume",
    )
    ax2.axhline(vf, color="tab:blue", ls="--", lw=0.8)
    axes[1, 1].set_title("restrições (Lagrangiano Aumentado)")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 2].axis("off")
    text = "\n".join(f"{k}: {v}" for k, v in mesh_info.items())
    axes[1, 2].text(
        0.0, 1.0, "malha STL (Marching Cubes)\n\n" + text, va="top", family="monospace", fontsize=9
    )
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(args: argparse.Namespace, preset: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    connected = getattr(args, "connected", False)
    target_gap = getattr(args, "lambda2_min", None)
    res = args.resolution or preset["resolution"]
    outer = args.outer or preset["outer"]
    inner = args.inner or preset["inner"]
    vf = args.volume_fraction
    grid = Grid((2 * res, res, res), (0.0, 0.0, 0.0), (2.0, 1.0, 1.0))
    module = build_module(grid, multigrid_setting(args))
    h = grid.min_spacing
    model = init_model(
        grid,
        holes_sdf(grid, (4, 2, 2), 0.4),
        key=jax.random.PRNGKey(args.seed),
        width=preset["width"],
        num_frequencies=preset["num_frequencies"],
        frequency_scale=1.5,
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
    c0 = float(
        physics(density(model, grid, jnp.asarray(schedule.eps0, jnp.float32)), jnp.asarray(1.0))[0]
    )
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
    result = run_with_checkpoints(Trainer(problem, model, cfg), args, preset, "ex05_3d_showcase")
    elapsed = time.perf_counter() - t0

    eps_f, p_f = schedule.values(outer - 1)
    rho = density(result.model, grid, jnp.asarray(eps_f, jnp.float32))
    disp, _ = module.solve(rho, penalty=p_f)
    c_final = float(module.compliance(disp, rho, penalty=p_f))
    c_init = float(
        physics(density(model, grid, jnp.asarray(eps_f, jnp.float32)), jnp.asarray(p_f))[0]
    )
    vol = float(jnp.mean(rho))

    out: Path = args.out
    fine = Grid(tuple(2 * n for n in grid.shape), grid.lower, grid.upper)  # extração 2× mais fina
    mesh = extract_isosurface(sample_on_nodes(result.model, fine, jnp.float32), fine)
    if getattr(args, "pyvista", False):
        from tecton.utils.pyvista_export import export_design

        export_design(
            out,
            grid,
            np.asarray(rho),
            np.asarray(disp),
            np.asarray(module.von_mises(disp, rho)),
            mesh,
        )
    stl_path = write_stl(mesh, out / "ex05_design.stl")
    write_obj(mesh, out / "ex05_design.obj")
    diag = mesh_diagnostics(mesh)
    summary = {
        "grid": grid.shape,
        "outer": outer,
        "inner": inner,
        "elapsed_s": elapsed,
        "compliance_initial_design": c_init,
        "compliance_final": c_final,
        "volume_fraction": vol,
        "volume_target": vf,
        "volume_violation": max(0.0, vol / vf - 1.0),
        "solid_components": connected_components(np.asarray(rho) > 0.5),
        "stl": str(stl_path),
        "mesh": diag,
        "final_constraint_violation": result.history["violation"][-1],
    }
    summary["connectivity_constraint"] = connected or target_gap is not None
    checks = {
        "violação de volume < 1%": (
            summary["volume_violation"] < 0.01,
            f"{100 * summary['volume_violation']:.3f}%",
        ),
        "complacência reduzida": (c_final < c_init, f"{c_init:.4g} → {c_final:.4g}"),
        "STL fechado (watertight, orientado)": (
            bool(diag["watertight"] and diag["oriented"]),
            f"watertight={diag['watertight']} oriented={diag['oriented']}",
        ),
        "STL sem faces degeneradas": (
            diag["degenerate_faces"] == 0 and diag["faces"] > 0,
            f"{diag['degenerate_faces']} de {diag['faces']}",
        ),
    }
    if connected:
        checks["sólido conexo (1 componente)"] = (
            summary["solid_components"] == 1,
            str(summary["solid_components"]),
        )
    spectral_acceptance(summary, checks, np.asarray(rho), grid, target_gap, result.history)
    summary["acceptance"] = {k: bool(v[0]) for k, v in checks.items()}
    summary["accepted"] = report_acceptance("ex05 3D", checks)
    mesh_info = {
        k: diag[k]
        for k in (
            "faces",
            "watertight",
            "oriented",
            "degenerate_faces",
            "components",
            "euler_characteristic",
        )
    }
    plot_3d_result(
        out / "ex05_result.png",
        np.asarray(rho),
        result.history,
        vf,
        f"Viga em balanço 3D — grade {grid.shape}",
        mesh_info,
    )
    save_summary(out / "ex05_summary.json", summary, args)
    save_json(out / "ex05_history.json", result.history)
    if verbose:
        print(f"[ex05] STL, figuras e resumo em {out.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, {"volume_fraction": 0.25, "out": "outputs/ex05", "lr": 2e-3})
    parser.add_argument("--resume-dir", type=Path, help="persistir e retomar ciclos completos")
    args = parser.parse_args()
    preset = PRESETS["smoke" if args.smoke else "quick" if args.quick else "full"]
    run(args, preset)


if __name__ == "__main__":
    main()
