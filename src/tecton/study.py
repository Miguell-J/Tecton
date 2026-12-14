"""Montagem de um estudo: problema de otimização Neural SDF + física + Lagrangiano Aumentado.

Compõe as peças do núcleo num problema para o :class:`tecton.optim.trainer.Trainer`:
:math:`\\rho_\\theta = H_\\varepsilon(-\\phi_\\theta)` nos centros das células →
``PhysicsModule.solve`` (adjunto) → objetivo normalizado + :math:`\\mathcal R_{geom}`
(Eq. (geom_reg), quadratura estratificada) → restrições para o Lagrangiano Aumentado. Reúne
também as métricas de aceite, a figura de resultado e a persistência de ciclos.

Política de precisão: rede neural e geometria em float32, EDPs em float64. Quem usa este módulo
ativa ``jax_enable_x64`` antes de criar qualquer array (``examples/common.py`` o faz).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tecton.geom.connectivity import connectivity_metrics
from tecton.geom.differential import geometric_regularization
from tecton.geom.projection import heaviside
from tecton.geom.sdf import NeuralSDF, ScalarField, evaluate, fit_sdf
from tecton.geom.spectral import relaxed_gap, solid_gap
from tecton.manifest import collect
from tecton.optim.continuation import ContinuationParams
from tecton.optim.trainer import Evaluation, Trainer, TrainResult
from tecton.utils.grid import Grid

NN_DTYPE: Any = jnp.float32  # dtype da rede neural e da geometria

PhysicsObjective = Callable[[jax.Array, jax.Array], tuple[jax.Array, dict[str, jax.Array]]]


@dataclass(frozen=True)
class GeometryWeights:
    beta_eik: float = 0.1
    beta_area: float = 0.0
    beta_curv: float = 0.0


def run_with_checkpoints(
    trainer: Trainer, args: Any, preset: dict[str, Any], case: str
) -> TrainResult:
    """Persiste ciclos completos em diretórios separados. O Colab pode perder a VM entre ciclos."""
    directory = getattr(args, "resume_dir", None)
    if directory is None:
        return trainer.run()
    settings = {k: v for k, v in vars(args).items() if k not in {"out", "resume_dir", "pyvista"}}
    signature = json.dumps([case, preset, settings], sort_keys=True, default=str)
    root = Path(directory) / hashlib.sha256(signature.encode()).hexdigest()[:16]
    root.mkdir(parents=True, exist_ok=True)
    saved = sorted(root.glob("cycle-[0-9]*"))
    if saved:
        outer = trainer.load_checkpoint(saved[-1])
        print(f"Retomando {case} após {outer} ciclos completos.", flush=True)

    def persist(outer: int) -> None:
        with TemporaryDirectory(dir=root, prefix=".writing-") as tmp:
            stage = Path(tmp) / "state"
            trainer.save_checkpoint(stage, outer)
            stage.rename(root / f"cycle-{outer:08d}")

    return trainer.run(after_outer=persist)


def holes_sdf(
    grid: Grid, holes_per_axis: tuple[int, ...], radius_fraction: float = 0.3
) -> ScalarField:
    """φ₀ de um domínio sólido perfurado por uma grade regular de furos (inicialização usual)."""
    lower = np.asarray(grid.lower)
    ext = np.asarray(grid.extent)
    axes = [lower[a] + (np.arange(n) + 0.5) * ext[a] / n for a, n in enumerate(holes_per_axis)]
    centers = jnp.asarray(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, grid.ndim))
    radius = radius_fraction * float(np.min(ext / np.asarray(holes_per_axis)))

    def fn(x: jax.Array) -> jax.Array:
        d = jnp.min(jnp.linalg.norm(centers.astype(x.dtype) - x, axis=-1))
        return radius - d  # > 0 dentro dos furos (fase complementar)

    return fn


def multigrid_setting(args: Any) -> Any:
    """Opção ``multigrid`` dos módulos a partir de ``--preconditioner`` (padrão: ``"auto"``)."""
    return False if getattr(args, "preconditioner", "auto") == "diagonal" else "auto"


def add_common_arguments(parser: Any, defaults: dict[str, Any]) -> None:
    """Argumentos de linha de comando comuns (ajuste sem editar código)."""
    constraint = parser.add_mutually_exclusive_group()
    constraint.add_argument(
        "--connected", action="store_true", help="impõe uma componente sólida por persistência H₀"
    )
    constraint.add_argument(
        "--lambda2-min", type=float, help="mínimo de λ₂ relativo à grade cheia (ex.: 0.10)"
    )
    parser.add_argument(
        "--pyvista", action="store_true", help="exporta campos em VTK para PyVista ou ParaView"
    )
    parser.add_argument("--quick", action="store_true", help="configuração reduzida (CPU)")
    parser.add_argument("--smoke", action="store_true", help="miniatura p/ validar o pipeline")
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--outer", type=int, default=None, help="iterações externas (AL)")
    parser.add_argument(
        "--inner", type=int, default=None, help="passos de Adam por iteração externa"
    )
    parser.add_argument("--lr", type=float, default=defaults.get("lr", 2e-3))
    parser.add_argument("--volume-fraction", type=float, default=defaults["volume_fraction"])
    parser.add_argument(
        "--eps0-cells", type=float, default=3.0, help="ε₀ em múltiplos de h (continuação)"
    )
    parser.add_argument("--eps-min-cells", type=float, default=1.0, help="ε_min em múltiplos de h")
    parser.add_argument(
        "--eps-decay", type=float, default=0.85, help="fator geométrico de ε por iteração"
    )
    parser.add_argument("--beta-area", type=float, default=defaults.get("beta_area", 1e-3))
    parser.add_argument("--beta-eik", type=float, default=defaults.get("beta_eik", 0.1))
    parser.add_argument("--beta-curv", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--preconditioner",
        choices=("auto", "diagonal"),
        default="auto",
        help="auto: multigrid quando a grade permite (padrão); diagonal: Jacobi",
    )
    parser.add_argument("--out", type=Path, default=Path(defaults["out"]))


def init_model(
    grid: Grid,
    target: ScalarField,
    *,
    key: jax.Array,
    width: int = 64,
    depth: int = 3,
    num_frequencies: int = 32,
    frequency_scale: float = 1.0,
    fit_steps: int = 800,
) -> NeuralSDF:
    model = NeuralSDF(
        grid.ndim,
        key=key,
        width=width,
        depth=depth,
        num_frequencies=num_frequencies,
        frequency_scale=frequency_scale,
        domain=(grid.lower, grid.upper),
        dtype=NN_DTYPE,
    )
    points = grid.cell_centers(NN_DTYPE).reshape(-1, grid.ndim)
    model, _ = fit_sdf(model, target, points, steps=fit_steps, band=3 * grid.min_spacing)
    return model


def density(model: NeuralSDF, grid: Grid, eps: jax.Array) -> jax.Array:
    """:math:`\\rho_\\theta` nos centros das células (forma ``grid.shape``) — Eq. (heaviside)."""
    return heaviside(evaluate(model, grid.cell_centers(NN_DTYPE)), eps)


def make_problem(
    grid: Grid,
    physics: PhysicsObjective,
    *,
    volume_fraction: float,
    geometry: GeometryWeights,
    objective_scale: float,
    volume_constraint: str = "inequality",
    connected: bool = False,
    lambda2_min: float | None = None,
    extra_constraints: Callable[[jax.Array, dict[str, jax.Array]], tuple[jax.Array, jax.Array]]
    | None = None,
    density_map: Callable[[jax.Array], jax.Array] | None = None,
) -> Callable[[NeuralSDF, ContinuationParams, jax.Array], Evaluation]:
    """Monta ``problem(model, cont, key) -> Evaluation`` para o :class:`tecton.optim.trainer.Trainer`.

    Restrição de volume normalizada: :math:`g = \\bar\\rho/V^* - 1 \\le 0` (ou :math:`h = 0`),
    medida sobre a densidade **efetiva** ``density_map(ρ)`` (ex.: ``module.effective_density``,
    que impõe as regiões fixas da ``DesignMask``) — a mesma que a física enxerga.
    """
    if volume_constraint not in ("inequality", "equality"):
        raise ValueError("volume_constraint deve ser 'inequality' ou 'equality'")

    if lambda2_min is not None and (
        not math.isfinite(lambda2_min) or lambda2_min <= 0 or connected
    ):
        raise ValueError("escolha só a restrição espectral e forneça um limite positivo e finito")

    def problem(model: NeuralSDF, cont: ContinuationParams, key: jax.Array) -> Evaluation:
        rho = density(model, grid, cont.eps)
        j_phys, metrics = physics(rho, cont.penalty)
        pts, w = grid.stratified_quadrature(key, NN_DTYPE)
        reg = geometric_regularization(
            model,
            pts,
            w,
            cont.eps,
            beta_eik=geometry.beta_eik,
            beta_area=geometry.beta_area,
            beta_curv=geometry.beta_curv,
        )
        effective = density_map(rho) if density_map is not None else rho
        vol = jnp.mean(effective)
        vcon = jnp.atleast_1d(vol / volume_fraction - 1.0)
        h = vcon if volume_constraint == "equality" else jnp.zeros(0, rho.dtype)
        g = vcon if volume_constraint == "inequality" else jnp.zeros(0, rho.dtype)
        if connected:
            violation, beta0 = connectivity_metrics(effective)
            g = jnp.concatenate((g, jnp.atleast_1d(violation)))
            metrics = {**metrics, "connectivity": violation, "beta0": beta0}
        if lambda2_min is not None:
            gap = relaxed_gap(effective, grid.spacing)
            # Garante duas células materiais mesmo quando a aproximação favorece o vazio.
            peaks, _ = jax.lax.top_k(effective.ravel(), 2)
            g = jnp.concatenate((g, jnp.stack((1 - gap / lambda2_min, 0.52 - peaks[1]))))
            metrics = {**metrics, "lambda2_relative": gap}
        if extra_constraints is not None:
            eh, eg = extra_constraints(rho, metrics)
            h, g = jnp.concatenate([h, eh]), jnp.concatenate([g, eg])
        metrics = {
            **metrics,
            "volume": vol,
            "perimeter": reg.area,
            "eikonal": reg.eikonal,
            "physics": j_phys,
        }
        return Evaluation(j_phys / objective_scale + reg.total, h, g, metrics)

    return problem


def grayness(rho: jax.Array) -> float:
    """Fração "cinza" :math:`4\\langle\\rho(1-\\rho)\\rangle` (0 = projeto binário)."""
    return float(4.0 * jnp.mean(rho * (1.0 - rho)))


def checkerboard_index(rho: jax.Array) -> float:
    """Energia do modo de tabuleiro (±1 alternado) normalizada: ≈0 sem artefatos de tabuleiro."""
    r = np.asarray(rho) - float(np.mean(rho))
    sign = np.indices(r.shape).sum(axis=0) % 2 * 2 - 1
    return float(abs(np.sum(r * sign)) / (np.sum(np.abs(r)) + 1e-30))


def connected_components(mask: np.ndarray) -> int:
    """Número de componentes conexas (vizinhança de faces) de uma máscara booleana."""
    mask = np.asarray(mask, bool)
    labels = np.zeros(mask.shape, int)
    current = 0
    offsets = [np.eye(mask.ndim, dtype=int)[a] * s for a in range(mask.ndim) for s in (1, -1)]
    for start in zip(*np.nonzero(mask), strict=True):
        if labels[start]:
            continue
        current += 1
        stack = [start]
        labels[start] = current
        while stack:
            p = stack.pop()
            for off in offsets:
                q = tuple(int(c) for c in np.asarray(p) + off)
                if (
                    all(0 <= q[i] < mask.shape[i] for i in range(mask.ndim))
                    and mask[q]
                    and not labels[q]
                ):
                    labels[q] = current
                    stack.append(q)
    return current


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=lambda o: np.asarray(o).tolist()))


def save_summary(path: Path, summary: dict[str, Any], args: Any) -> None:
    """Grava o resumo de um estudo com versão do formato e manifesto de reprodução (ICD-002)."""
    record = {
        **summary,
        "format": 1,
        "preconditioner": getattr(args, "preconditioner", "auto"),
        "manifest": collect(getattr(args, "seed", None)),
    }
    save_json(path, record)


def sdf_on_cells(model: NeuralSDF, grid: Grid) -> np.ndarray:
    return np.asarray(evaluate(model, grid.cell_centers(NN_DTYPE)))


def plot_result(
    path: Path,
    grid: Grid,
    rho: np.ndarray,
    sdf: np.ndarray,
    field: np.ndarray,
    field_title: str,
    history: dict[str, Any],
    volume_fraction: float,
    title: str,
    pyvista_field: str | None = None,
) -> Path:
    """Figura de 4 painéis: geometria convergida (ρ + contorno φ=0), campo físico, curva de
    perda (laço interno, por passo) e curvas de restrição (violação v_k e volume vs. alvo)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tecton.utils.viz import plot_field_2d

    if pyvista_field is not None:
        from tecton.utils.pyvista_export import export_planar

        volume_path = path.with_name(path.stem.removesuffix("_result") + "_fields.vti")
        export_planar(volume_path, grid, rho, sdf, field, pyvista_field)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    plot_field_2d(
        rho,
        grid,
        ax=axes[0, 0],
        title="geometria convergida ρ (φ = 0 em vermelho)",
        cmap="Greys",
        sdf=None,
        vmin=0.0,
        vmax=1.0,
    )
    pts = grid.cell_centers_np()
    axes[0, 0].contour(
        pts[..., 0], pts[..., 1], sdf, levels=[0.0], colors="tab:red", linewidths=1.2
    )
    plot_field_2d(field, grid, ax=axes[0, 1], title=field_title, cmap="inferno", sdf=sdf)

    inner = [v for block in history["inner_loss"] for v in block]
    ax = axes[1, 0]
    ax.plot(np.arange(len(inner)), inner, lw=0.8, label="L_A (passo interno)")
    n_in = max(len(history["inner_loss"][0]), 1) if history["inner_loss"] else 1
    ax.plot(
        (np.arange(len(history["objective"])) + 1) * n_in,
        history["objective"],
        "o-",
        ms=3,
        label="objetivo J (fim do laço externo)",
    )
    ax.set_xlabel("passo de otimização")
    ax.set_title("curva de perda")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    k = np.arange(len(history["violation"]))
    viol = np.maximum(np.asarray(history["violation"], float), 1e-12)
    ax.semilogy(k, viol, "o-", ms=3, color="tab:red", label="violação v_k")
    ax.axhline(1e-2, color="tab:red", ls=":", lw=0.8, label="1% (aceite)")
    ax.set_xlabel("iteração externa k")
    ax.set_ylabel("v_k")
    ax2 = ax.twinx()
    vol = [m.get("volume", np.nan) for m in history["metrics"]]
    ax2.plot(k, vol, "s-", ms=3, color="tab:blue", label="fração de volume")
    ax2.axhline(volume_fraction, color="tab:blue", ls="--", lw=0.8, label="alvo V*")
    ax2.set_ylabel("fração de volume")
    ax.set_title("restrições (Lagrangiano Aumentado)")
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def spectral_acceptance(
    summary: dict[str, Any],
    checks: dict[str, tuple[bool, str]],
    density: np.ndarray,
    grid: Grid,
    target: float | None,
    history: dict[str, Any],
) -> None:
    """Confere a solução binarizada e registra a relaxação usada no treino."""
    if target is None:
        return
    exact = solid_gap(density, grid.spacing)
    summary.update(
        lambda2_min=target,
        lambda2_solid_relative=exact,
        lambda2_relaxed_relative=history["metrics"][-1]["lambda2_relative"],
    )
    checks["conectividade algébrica do sólido acima do mínimo"] = (
        exact >= target,
        f"λ₂ relativo = {exact:.5g}, mínimo = {target:.5g}",
    )


def report_acceptance(name: str, checks: dict[str, tuple[bool, str]]) -> bool:
    """Imprime PASS/FAIL por critério de aceite e devolve se todos passaram."""
    print(f"\n[{name}] critérios de aceite:")
    for label, (ok, detail) in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    all_ok = all(ok for ok, _ in checks.values())
    print(
        f"[{name}] resultado: {'TODOS OS CRITÉRIOS ATENDIDOS' if all_ok else 'há critérios não atendidos'}\n"
    )
    return all_ok
