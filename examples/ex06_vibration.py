"""Ex06 — Vibração de um corpo com uma massa fixa na ponta, em 2D ou 3D.

Etapa 7a, mudanças 0016 a 0018 (DR-0007) e 0021 (DR-0009). O corpo ocupa a caixa
:math:`[0,2]\\times[0,1]^{d-1}`, preso em :math:`x=0`, e carrega uma massa no meio da face oposta, como
um suporte carrega um motor. Sem ela o problema tem um ótimo pobre: material que não sustenta nada
também não pesa nada. Uma pequena região em volta da massa é sempre sólida.

Minimiza-se :math:`\\mu_{agg} = \\omega_{agg}^{-2}`, normalizada pelo valor inicial, mais
:math:`\\mathcal R_{geom}`, com :math:`\\bar\\rho\\le V^*`. A agregada nunca passa da menor frequência.

Há dois outros objetivos, sob uma força vertical unitária que oscila nas frequências ``--drive``:

* ``--objective response``: o menor deslocamento quadrático médio da região da massa;
* ``--objective material``: o menor volume com a amplitude da massa até ``--limit`` em cada frequência.

Neles as frequências devem ficar abaixo da primeira ressonância; se o projeto final tiver alguma a
menos de 2 % de uma (em :math:`1-\\omega^2/\\omega_i^2`), o estudo não é aceito.

Com ``--damping`` a estrutura perde energia: a fração do amortecimento crítico informada vale nas duas
pontas da faixa ``--drive``, e a faixa pode conter ressonâncias. Entre as frequências escolhidas pode
sobrar um pico que o estudo não vê; por isso o aceite compara a média da amplitude nelas com a de uma
varredura fina da mesma faixa.

O estudo só é aceito se o resultado modal for válido: nenhum modo do material residual entre os
usados, e a frequência se mantém quando se esvazia tudo o que está abaixo de densidade 0,5.

Uso::

    python examples/ex06_vibration.py                 # 2D
    python examples/ex06_vibration.py --dim 3         # 3D
    python examples/ex06_vibration.py --objective response --drive 0.08
    python examples/ex06_vibration.py --objective material --drive 0.05 0.08 --limit 150
    python examples/ex06_vibration.py --objective response --damping 0.02 --drive 0.03 0.035 0.04
    python examples/ex06_vibration.py --smoke         # miniatura (valida o pipeline)

Saídas em ``outputs/ex06/``: ``ex06_result.png`` (geometria, energia do primeiro modo, perda,
restrições), ``ex06_modes.png`` e ``ex06_mode1.gif`` (formas dos modos, com amplitude de desenho),
``ex06_dynamics.png`` (frequências ao longo do estudo e no fim), ``ex06_response.png`` (resposta
harmônica reduzida, com a faixa confiável, contra a completa), ``ex06_modes.npz``,
``ex06_summary.json``, ``ex06_history.json`` e, em 3D, ``ex06_design.stl``.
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
    run_with_checkpoints,
    save_json,
    save_summary,
    sdf_on_cells,
    spectral_acceptance,
)
from tecton.geom.export import extract_isosurface, mesh_diagnostics, sample_on_nodes, write_stl
from tecton.geom.projection import DesignMask
from tecton.optim.augmented_lagrangian import ALConfig
from tecton.optim.continuation import ContinuationSchedule
from tecton.optim.trainer import Trainer, TrainerConfig
from tecton.physics.materials import SIMP
from tecton.physics.modules.damped_response import DampedResponse, ProportionalDamping
from tecton.physics.modules.elasticity import LinearElasticity
from tecton.physics.modules.harmonic_response import HarmonicResponse
from tecton.physics.modules.reduced_response import reduce_response
from tecton.physics.modules.structural_dynamics import ModalResult, StructuralDynamics, box_mass
from tecton.utils.grid import Grid
from tecton.utils.viz import animate_mode, draw_mode

PRESETS: dict[str, dict[str, Any]] = {
    "full": dict(
        resolution=(48, 16), outer=40, inner=40, width=64, num_frequencies=48, fit_steps=600
    ),
    "quick": dict(
        resolution=(24, 8), outer=20, inner=25, width=64, num_frequencies=32, fit_steps=400
    ),
    "smoke": dict(resolution=(8, 8), outer=3, inner=3, width=16, num_frequencies=8, fit_steps=20),
}
PAD = (0.125, 0.125)  # meia-altura e espessura da região sólida em volta da massa


def build_dynamics(
    grid: Grid, mass: float, multigrid: Any = "auto"
) -> tuple[StructuralDynamics, np.ndarray]:
    """O corpo com a sua massa, e os pesos dos nós onde ela e a força se repartem (soma 1)."""
    nd = grid.ndim
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, nd)
    )
    end = grid.upper[0]
    lower, upper = (0.5 - PAD[0],) * (nd - 1), (0.5 + PAD[0],) * (nd - 1)
    pad = DesignMask.from_predicates(
        grid,
        solid=lambda x: (
            (x[..., 0] > end - PAD[1]) & np.all(np.abs(x[..., 1:] - 0.5) < PAD[0], axis=-1)
        ),
    )
    share = box_mass(grid, (end, *lower), (end, *upper), 1.0)
    force = np.zeros((*grid.node_shape, nd))
    force[..., 1] = -share
    elastic = LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=force,
        youngs=SIMP(1e-4, 1.0, 3.0),
        poisson=0.3,
        design_mask=pad,
        multigrid=multigrid,
    )
    return StructuralDynamics(elastic, fixed_mass=mass * share), share


def pad_sdf(grid: Grid) -> np.ndarray:
    """Distância com sinal (norma do máximo) até a região sólida fixa, nos nós: negativa dentro."""
    nodes = grid.nodes_np()
    side = np.max(np.abs(nodes[..., 1:] - 0.5), axis=-1) - PAD[0]
    # as faces da região caem em nós; o recuo de um milésimo evita triângulos sem área
    return np.maximum(side, grid.upper[0] - PAD[1] - nodes[..., 0]) - 1e-3 * grid.min_spacing


def modal_summary(
    dyn: StructuralDynamics, result: ModalResult, rho: jax.Array, penalty: float
) -> dict[str, Any]:
    found = dyn.assess(result, rho, penalty)
    used = int(result.info.used)
    return {
        "frequencies": np.asarray(dyn.frequencies(result))[:used],
        "aggregate_frequency": float(dyn.aggregate_frequency(result)),
        "modes_used": used,
        "group_complete": bool(result.info.complete),
        "eigen_iterations": int(result.info.iterations),
        "largest_residual": float(jnp.max(result.info.residuals)),
        "orthogonality": float(result.info.orthogonality),
        "void_share": np.asarray(found.void_share)[:used],
        "false_modes": int(jnp.sum(found.false_mode)),
        "false_weight": float(found.false_weight),
        "ratio_to_cleared_design": float(found.cleared_ratio),
        "fixed_mass_share_of_kinetic_energy": np.asarray(
            dyn.energy_shares(result, rho, penalty)[2]
        )[:used],
        "valid": bool(found.valid),
    }


def plot_dynamics(
    path: Path, history: dict[str, Any], final: dict[str, Any], part: np.ndarray
) -> None:
    """Frequências ao longo do estudo e, no fim, as do modelo contra as da peça sem interface."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink, blue, orange = "#3A3A44", "#2F5BD0", "#D2600F"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.4), width_ratios=(3, 2))
    values = np.array([m["inverse_squares"] for m in history["metrics"]])
    used = np.array([m["modes_used"] for m in history["metrics"]], int)
    false = np.array([m["void_shares"] for m in history["metrics"]]) > 0.5
    step = np.arange(1, len(values) + 1)
    omega = np.where(values > 0, 1.0 / np.sqrt(np.where(values > 0, values, 1.0)), np.nan)
    shades = plt.get_cmap("Blues")(np.linspace(0.95, 0.35, max(used.max(), 2)))
    for i in range(used.max()):
        left.plot(step, omega[:, i], color=shades[i], lw=1.6, marker=".", ms=4)
        last = np.flatnonzero(np.isfinite(omega[:, i]))[-1]
        if i in (0, used.max() - 1):
            left.annotate(
                f"modo {i + 1}",
                (step[last], omega[last, i]),
                xytext=(6, 0),
                textcoords="offset points",
                color=ink,
                fontsize=9,
                va="center",
            )
    left.plot(
        step,
        [m["aggregate_frequency"] for m in history["metrics"]],
        color=orange,
        lw=2,
        label="agregada (objetivo)",
    )
    marked = false & np.isfinite(omega)
    if marked.any():
        at = np.nonzero(marked)
        left.plot(
            step[at[0]],
            omega[marked],
            "x",
            color=ink,
            ms=7,
            label="modo do material residual",
        )
    left.set(
        xlabel="iteração externa", ylabel="frequência angular ω (adimensional)", ylim=(0, None)
    )
    left.set_xlim(1, len(step) * 1.1 + 0.5)
    left.xaxis.set_major_locator(MaxNLocator(integer=True))
    # enquanto p sobe e a interface afina, o modelo amolece: as frequências caem sem o projeto piorar
    still = np.asarray(history["penalty"]) == history["penalty"][-1]
    still &= np.asarray(history["eps"]) == history["eps"][-1]
    settled = int(step[still][0])
    if settled > 1:
        left.axvspan(1, settled, color="#F1F1F4", zorder=0)
        left.annotate(
            "continuação de p e ε",
            (1, 0),
            xytext=(5, 6),
            textcoords="offset points",
            color="#5A5A66",
            fontsize=9,
        )
    left.set_title("Frequências ao longo do estudo", loc="left", fontsize=11)
    left.legend(frameon=False, fontsize=9)

    model = np.asarray(final["frequencies"])
    count = min(len(model), len(part))
    index = np.arange(1, count + 1)
    right.plot(index, model[:count], "o", color=blue, ms=9, label="modelo (interface difusa)")
    right.plot(
        index, part[:count], "D", color=orange, ms=7, label="peça (sólido onde ρ > 0,5, vazio fora)"
    )
    right.set(xlabel="modo", xticks=index, ylim=(0, None), xlim=(0.5, count + 0.5))
    right.set_title("Espectro do projeto final", loc="left", fontsize=11)
    right.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in (left, right):
        ax.grid(axis="y", color="#E4E4EA", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def response_curve(
    path: Path,
    response: HarmonicResponse | DampedResponse,
    modal: ModalResult,
    rho: jax.Array,
    penalty: float,
    share: np.ndarray,
    drives: tuple[float, ...],
    limit: float | None,
) -> dict[str, Any]:
    """Amplitude da região da massa em função da frequência: modelo reduzido contra o completo."""
    import matplotlib.pyplot as plt

    natural = np.asarray(response.dynamics.frequencies(modal))[: int(modal.info.used)]
    reduced = reduce_response(response, rho, modal, penalty=penalty)
    omega = np.linspace(0.0, 1.25 * natural[-1], 600)

    def amplitude(u: jax.Array) -> jax.Array:
        return jnp.sqrt(response.mean_square(u, share))

    sweep = reduced.sweep(jnp.asarray(omega), amplitude)
    middles = 0.5 * (natural[:-1] + natural[1:])
    points = np.concatenate(([0.0, 0.5 * natural[0], 0.9 * natural[0]], middles))
    damped = isinstance(response, DampedResponse)
    if damped:
        points = np.sort(np.concatenate((points, natural)))
    at = reduced.sweep(jnp.asarray(points), amplitude)
    solve = jax.jit(lambda w: response.solve(rho, {"angular_frequency": w}, penalty=penalty))
    full, error, iterations = [], [], []
    for w in points:
        exact, info = solve(jnp.asarray(w))
        gap = reduced.state(w) - exact
        parts = [v if damped else v[None] for v in (gap, exact)]
        energy = [
            sum(jnp.sum(v * response.dynamics.stiffness(v, rho, penalty)) for v in both)
            for both in parts
        ]
        full.append(float(amplitude(exact)))
        error.append(float(jnp.sqrt(energy[0] / energy[1])))
        iterations.append(int(info.krylov_iterations))

    ink, blue, orange = "#3A3A44", "#2F5BD0", "#D2600F"
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    values, trusted = np.asarray(sweep.values), np.asarray(sweep.trusted)
    ax.semilogy(omega, values, color="#A9A9B4", lw=1.2, label="reduzida, fora da faixa confiável")
    ax.semilogy(
        omega,
        np.where(trusted, values, np.nan),
        color=blue,
        lw=2.2,
        label="reduzida, erro limitado a 1 %",
    )
    ax.semilogy(points, full, "o", color=orange, ms=8, label="completa")
    for i, w in enumerate(natural):
        ax.axvline(w, color="#C9C9D2", lw=0.8, zorder=0)
        ax.annotate(
            f"ω{i + 1}",
            (w, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 3),
            ha="center",
            textcoords="offset points",
            fontsize=9,
            color="#5A5A66",
        )
    if damped and len(drives) > 1:
        ax.axvspan(min(drives), max(drives), color="#F1F1F4", zorder=0, label="faixa da força")
    for i, w in enumerate(() if damped and len(drives) > 1 else drives):
        ax.axvline(w, color=ink, lw=1.2, ls="--")
        ax.annotate(
            "força" if len(drives) == 1 else f"força {i + 1}",
            (w, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=9,
            color=ink,
        )
    if limit is not None:
        ax.plot([0, max(drives)], [limit, limit], color=ink, lw=2.2, label="limite de amplitude")
    ax.set(xlabel="frequência angular ω (adimensional)", ylabel="amplitude na massa (adimensional)")
    ax.set_xlim(0.0, omega[-1])
    ax.set_title(
        "Resposta harmônica com amortecimento"
        if damped
        else "Resposta harmônica sem amortecimento: nas ressonâncias a amplitude não tem limite",
        loc="left",
        fontsize=11,
        pad=20,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(facecolor="white", edgecolor="none", framealpha=0.9, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return {
        "frequencies": points,
        "amplitude_full": full,
        "amplitude_reduced": np.asarray(at.values),
        "energy_error": error,
        "error_bound": np.asarray(at.error_bound),
        "residual": np.asarray(at.residual),
        "trusted": np.asarray(at.trusted).tolist(),
        "full_solve_iterations": iterations,
        "damping_dependence": at.damping_dependence,
        "static_share_outside_the_modes": float(reduced.static_share),
        "largest_trusted_frequency": float(omega[trusted].max()) if trusted.any() else 0.0,
    }


def band_check(
    response: DampedResponse,
    modal: ModalResult,
    rho: jax.Array,
    penalty: float,
    share: np.ndarray,
    drives: tuple[float, ...],
    count: int = 400,
) -> dict[str, Any]:
    """A faixa da força varrida com o modelo reduzido, em busca do que as frequências escolhidas não
    mostram; e quanto a amplitude depende do amortecimento informado."""
    reduced = reduce_response(response, rho, modal, penalty=penalty)
    omega = np.linspace(min(drives), max(drives), count)
    sweep = reduced.sweep(
        jnp.asarray(omega), lambda u: jnp.sqrt(response.mean_square(u, share)), rtol=1e-2
    )
    values, dependence = np.asarray(sweep.values), np.asarray(sweep.damping_dependence)
    top = int(np.argmax(values))
    return {
        "rms_amplitude": float(np.sqrt(np.mean(values**2))),
        "largest_amplitude": float(values[top]),
        "at_frequency": float(omega[top]),
        "damping_dependence_there": float(dependence[top]),
        "largest_error_bound": float(np.max(sweep.error_bound)),
        "trusted": bool(np.all(sweep.trusted)),
    }


def plot_modes(path: Path, grid: Grid, solid: np.ndarray, modes: np.ndarray, info: Any) -> None:
    import matplotlib.pyplot as plt

    count = len(modes)
    fig = plt.figure(figsize=(3.6 * count, 2.7))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.08, top=0.9, wspace=0.02)
    for i in range(count):
        ax = fig.add_subplot(1, count, i + 1, projection="3d" if grid.ndim == 3 else None)
        draw_mode(ax, grid, solid, modes[i])
        note = "  (material residual)" if info["void_share"][i] > 0.5 else ""
        ax.set_title(f"modo {i + 1}: ω = {info['frequencies'][i]:.4g}{note}", fontsize=10)
    fig.text(
        0.5,
        0.02,
        "Cor e deformação: módulo do deslocamento em amplitude normalizada, sem significado físico.",
        ha="center",
        fontsize=9,
        color="#5A5A66",
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(args: argparse.Namespace, preset: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    connected = getattr(args, "connected", False)
    target_gap = getattr(args, "lambda2_min", None)
    nd = args.dim
    res = args.resolution or preset["resolution"][nd - 2]
    outer = args.outer or preset["outer"]
    inner = args.inner or preset["inner"]
    vf = args.volume_fraction
    grid = Grid((2 * res,) + (res,) * (nd - 1), (0.0,) * nd, (2.0,) + (1.0,) * (nd - 1))
    volume = float(np.prod(grid.extent))
    dyn, share = build_dynamics(grid, args.fixed_mass * vf * volume, multigrid_setting(args))
    elastic = dyn.elasticity
    goal = args.objective
    drives = () if goal == "frequency" else tuple(args.drive)
    limit = args.limit if goal == "material" else None
    response: HarmonicResponse | DampedResponse = HarmonicResponse(dyn)
    ratio = getattr(args, "damping", None)
    if ratio is not None:
        if goal == "frequency":
            raise ValueError("--damping exige --objective response ou material")
        damping = ProportionalDamping.from_ratio(ratio, min(drives), max(drives))
        response = DampedResponse(HarmonicResponse(dyn), damping)
    h = grid.min_spacing
    model = init_model(
        grid,
        holes_sdf(grid, (4,) + (2,) * (nd - 1), 0.35),
        key=jax.random.PRNGKey(args.seed),
        width=preset["width"],
        num_frequencies=preset["num_frequencies"],
        frequency_scale=2.0 if nd == 2 else 1.5,
        fit_steps=preset["fit_steps"],
    )

    def squares(rho: jax.Array, penalty: Any) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Deslocamento quadrático médio da massa em cada frequência da força."""

        def one(w: jax.Array) -> tuple[jax.Array, jax.Array]:
            u, info = response.solve(rho, {"angular_frequency": w}, penalty=penalty)
            return response.mean_square(u, share), info.krylov_iterations

        found, its = jax.lax.map(one, jnp.asarray(drives, response.compute_dtype))
        return found, {
            "amplitudes": jnp.sqrt(found),
            "krylov_its": jnp.max(its).astype(found.dtype),
        }

    def lower_response(
        rho: jax.Array, penalty: jax.Array
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        found, metrics = squares(rho, penalty)
        return jnp.mean(found), metrics

    def least_material(
        rho: jax.Array, penalty: jax.Array
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        return jnp.mean(elastic.effective_density(rho)), squares(rho, penalty)[1]

    def amplitude_limit(
        rho: jax.Array, metrics: dict[str, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        return jnp.zeros(0, rho.dtype), metrics["amplitudes"] / limit - 1.0

    def raise_frequency(
        rho: jax.Array, penalty: jax.Array
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        result = dyn.solve(rho, penalty)
        omega = dyn.aggregate_frequency(result)
        fixed = jax.lax.stop_gradient(result)
        return omega**-2, {
            "aggregate_frequency": omega,
            "inverse_squares": fixed.inverse_squares,
            "void_shares": dyn.void_shares(fixed, jax.lax.stop_gradient(rho), penalty),
            "modes_used": fixed.info.used.astype(omega.dtype),
            "eigen_its": fixed.info.iterations.astype(omega.dtype),
        }

    physics = {
        "frequency": raise_frequency,
        "response": lower_response,
        "material": least_material,
    }[goal]
    schedule = ContinuationSchedule(
        eps0=args.eps0_cells * h,
        eps_min=args.eps_min_cells * h,
        eps_decay=args.eps_decay,
        p0=1.0,
        p_max=3.0,
        p_step=0.25,
    )
    scale = float(
        physics(density(model, grid, jnp.asarray(schedule.eps0, jnp.float32)), jnp.asarray(1.0))[0]
    )
    problem = make_problem(
        grid,
        physics,
        connected=connected,
        lambda2_min=target_gap,
        volume_fraction=vf,
        objective_scale=scale,
        geometry=GeometryWeights(args.beta_eik, args.beta_area, args.beta_curv),
        extra_constraints=amplitude_limit if limit is not None else None,
        density_map=elastic.effective_density,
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
    trained = run_with_checkpoints(Trainer(problem, model, cfg), args, preset, f"ex06_{nd}d_{goal}")
    elapsed = time.perf_counter() - t0

    eps_f, p_f = schedule.values(outer - 1)
    eps = jnp.asarray(eps_f, jnp.float32)
    rho = elastic.effective_density(density(trained.model, grid, eps))
    result = dyn.solve(rho, p_f)
    final = modal_summary(dyn, result, rho, p_f)
    before = float(dyn.aggregate_frequency(dyn.solve(density(model, grid, eps), p_f)))
    solid = np.asarray(rho) > 0.5
    of_part = dyn.solve(jnp.asarray(solid, rho.dtype), p_f)
    part = np.asarray(dyn.frequencies(of_part))[: int(of_part.info.used)]

    vol = float(jnp.mean(rho))
    history = trained.history
    summary: dict[str, Any] = {
        "grid": grid.shape,
        "outer": outer,
        "inner": inner,
        "elapsed_s": elapsed,
        "fixed_mass": args.fixed_mass * vf * volume,
        "aggregate_frequency_initial_design": before,
        "aggregate_frequency_final": final["aggregate_frequency"],
        "modal": final,
        "part_frequencies": part,
        "volume_fraction": vol,
        "volume_target": vf,
        "volume_violation": max(0.0, vol / vf - 1.0),
        "grayness": grayness(rho),
        "leftover_between_0.03_and_0.3": float(np.mean((rho > 0.03) & (rho < 0.3))),
        "checkerboard_index": checkerboard_index(np.asarray(rho)),
        "solid_components": connected_components(solid),
        "objective": goal,
        "final_constraint_violation": history["violation"][-1],
        "connectivity_constraint": connected or target_gap is not None,
    }
    after = final["aggregate_frequency"]
    checks = {
        "violação de volume < 1%": (
            summary["volume_violation"] < 0.01,
            f"{100 * summary['volume_violation']:.3f}%",
        ),
        "sem tabuleiro (índice < 0.05)": (
            summary["checkerboard_index"] < 0.05,
            f"{summary['checkerboard_index']:.4f}",
        ),
        "peça conexa (1 componente)": (
            summary["solid_components"] == 1,
            str(summary["solid_components"]),
        ),
        "resultado modal válido": (
            final["valid"],
            f"{final['false_modes']} modos falsos; razão com o projeto esvaziado "
            f"{final['ratio_to_cleared_design']:.3f}",
        ),
    }
    if goal == "frequency":
        checks["frequência aumentada"] = (after > before, f"{before:.4g} → {after:.4g}")
        summary["outer_iterations_with_a_false_mode"] = sum(
            max(m["void_shares"]) > 0.5 for m in history["metrics"]
        )
        summary["changes_in_the_number_of_modes"] = int(
            np.count_nonzero(np.diff([m["modes_used"] for m in history["metrics"]]))
        )
    else:
        first = np.asarray(squares(density(model, grid, eps), p_f)[1]["amplitudes"])
        last = np.asarray(squares(rho, p_f)[1]["amplitudes"])
        near = [response.resonance(result, w) for w in drives]
        margin = min(float(n.margin) for n in near)
        summary.update(
            drives=drives,
            amplitudes_initial_design=first,
            amplitudes_final=last,
            amplitude_limit=limit,
            resonance_margin=margin,
            damping_ratio=ratio,
        )
        if limit is None:
            checks["amplitude reduzida"] = (
                bool(np.mean(last**2) < np.mean(first**2)),
                f"{first.round(1)} → {last.round(1)}",
            )
        else:
            checks["amplitude até o limite (1 %)"] = (
                bool(last.max() <= 1.01 * limit),
                f"{last.round(1)}, limite {limit:g}",
            )
            checks["menos material que o permitido"] = (vol < vf, f"{vol:.3f} contra {vf:g}")
        if isinstance(response, DampedResponse):
            band = band_check(response, result, rho, p_f, share, drives)
            chosen = float(np.sqrt(np.mean(last**2)))
            inside = [w for w in final["frequencies"] if min(drives) <= w <= max(drives)]
            summary["band"] = {
                **band,
                "rms_amplitude_at_the_chosen_frequencies": chosen,
                "rms_amplitude_initial_design": float(np.sqrt(np.mean(first**2))),
                "resonances_inside": inside,
            }
            checks["nenhuma ressonância desconhecida até a maior frequência da força"] = (
                all(bool(n.safe) for n in near),
                f"{len(inside)} ressonância(s) na faixa; margem {margin:.3f}",
            )
            checks["faixa sem pico escondido (10 %)"] = (
                band["trusted"] and band["rms_amplitude"] <= 1.1 * chosen,
                f"média {band['rms_amplitude']:.1f} na varredura fina, {chosen:.1f} no estudo; "
                f"limite do erro {band['largest_error_bound']:.1e}",
            )
        else:
            checks["força longe de ressonância e abaixo da primeira"] = (
                all(bool(n.safe) for n in near) and max(drives) < final["frequencies"][0],
                f"ω até {max(drives):.4g}, ω₁ = {final['frequencies'][0]:.4g}, margem {margin:.3f}",
            )
    spectral_acceptance(summary, checks, np.asarray(rho), grid, target_gap, history)
    summary["acceptance"] = {k: bool(v[0]) for k, v in checks.items()}
    summary["accepted"] = report_acceptance(f"ex06 vibração {nd}D", checks)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    elastic_share, kinetic_share, _ = dyn.energy_shares(result, rho, p_f)
    modes = np.asarray(result.modes)[: final["modes_used"]]
    at = ", ".join(f"{w:.3g}" for w in drives)
    if len(drives) > 4:
        at = f"{min(drives):.3g} a {max(drives):.3g} ({len(drives)} frequências)"
    heading = {
        "frequency": "Frequência natural máxima",
        "response": f"Resposta mínima em ω = {at}",
        "material": f"Menor volume com amplitude até {args.limit:g} em ω = {at}",
    }[goal]
    title = f"{heading} — grade {grid.shape}, V* = {vf}"
    if nd == 2:
        plot_result(
            out / "ex06_result.png",
            grid,
            np.asarray(rho),
            sdf_on_cells(trained.model, grid),
            np.asarray(elastic_share[0]),
            "energia elástica do modo 1 (fração por célula)",
            history,
            vf,
            title,
            pyvista_field="elastic_share" if getattr(args, "pyvista", False) else None,
        )
    else:
        from ex05_3d_showcase import plot_3d_result

        fine = Grid(tuple(2 * n for n in grid.shape), grid.lower, grid.upper)
        # a peça é a união da superfície φ = 0 com a região sólida fixa, que φ não conhece
        surface = np.minimum(sample_on_nodes(trained.model, fine, jnp.float32), pad_sdf(fine))
        mesh = extract_isosurface(surface, fine)
        write_stl(mesh, out / "ex06_design.stl")
        summary["mesh"] = mesh_diagnostics(mesh)
        plot_3d_result(
            out / "ex06_result.png", np.asarray(rho), history, vf, title, summary["mesh"]
        )
    plot_modes(out / "ex06_modes.png", grid, solid, modes, final)
    if goal == "frequency":
        plot_dynamics(out / "ex06_dynamics.png", history, final, part)
    summary["response_curve"] = response_curve(
        out / "ex06_response.png", response, result, rho, p_f, share, drives, limit
    )
    animate_mode(
        out / "ex06_mode1.gif",
        grid,
        solid,
        modes[0],
        f"modo 1, ω = {final['frequencies'][0]:.4g} (amplitude de desenho)",
    )
    np.savez_compressed(
        out / "ex06_modes.npz",
        density=np.asarray(rho),
        modes=modes,
        frequencies=final["frequencies"],
        elastic_share=np.asarray(elastic_share)[: final["modes_used"]],
        kinetic_share=np.asarray(kinetic_share)[: final["modes_used"]],
    )
    save_summary(out / "ex06_summary.json", summary, args)
    save_json(out / "ex06_history.json", history)
    if verbose:
        print(f"[ex06] figuras, modos e resumo em {out.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_arguments(parser, {"volume_fraction": 0.4, "out": "outputs/ex06", "lr": 2e-3})
    parser.add_argument("--dim", type=int, choices=(2, 3), default=2)
    parser.add_argument(
        "--fixed-mass", type=float, default=0.5, help="massa fixa ÷ massa de material permitida"
    )
    parser.add_argument(
        "--objective", choices=("frequency", "response", "material"), default="frequency"
    )
    parser.add_argument(
        "--drive", type=float, nargs="+", default=[0.08], help="frequências angulares da força"
    )
    parser.add_argument(
        "--limit", type=float, default=150.0, help="amplitude máxima da massa (objetivo material)"
    )
    parser.add_argument(
        "--damping",
        type=float,
        default=None,
        help="fração do amortecimento crítico nas duas pontas de --drive; sem ela não há amortecimento",
    )
    parser.add_argument("--resume-dir", type=Path, help="persistir e retomar ciclos completos")
    args = parser.parse_args()
    run(args, PRESETS["smoke" if args.smoke else "quick" if args.quick else "full"])


if __name__ == "__main__":
    main()
