"""Ex00 — Validação geométrica pura: fluxo por curvatura média com medida preservada.

Fase 0 (docs/PLAN.md): "evoluir uma forma 2D irregular sob fluxo por curvatura média com
conservação de área (convergindo suavemente para um círculo) e validar em 3D (esfera)".

Formulação (variacional, SPEC_MATH Eq. (geom_reg)): minimiza-se

.. math::
   \\mathcal L(\\theta) = \\beta_{\\mathrm{area}}\\,|\\Gamma_\\theta|_\\varepsilon
   + \\beta_{\\mathrm{eik}}\\int_\\Omega(\\|\\nabla\\phi_\\theta\\|-1)^2
   + \\boldsymbol\\lambda\\cdot\\mathbf c(\\theta) + \\tfrac{\\kappa}{2}\\|\\mathbf c(\\theta)\\|^2,
   \\qquad \\mathbf c = \\Big(\\frac{|\\Omega_s|_\\varepsilon - A_0}{A_0},\\;
   \\bar{\\mathbf x}_\\varepsilon - \\bar{\\mathbf x}_0\\Big),

cujo fluxo gradiente é o fluxo por curvatura média que preserva a medida (o termo de
perímetro gera exatamente :math:`V_n = -(d-1)(H - \\bar H)`). Os multiplicadores são
atualizados periodicamente (Lagrangiano Aumentado mínimo, autocontido nesta fase).
O minimizador é a bola de mesma medida (desigualdade isoperimétrica).

Por que fixar o centroide :math:`\\bar{\\mathbf x}`: o perímetro da Eq. (geom_reg) é integrado
apenas em Ω, de modo que :math:`\\partial\\Omega` age como parede "molhável" — encostar nela
reduz :math:`|\\Gamma|` (um quarto de disco no canto tem metade do perímetro do disco de mesma
área). Sem a restrição de centroide observou-se em 3D a migração da forma para um canto
(octante de esfera). Fixar o centroide remove o modo de translação; o fluxo, que é invariante
por translação, não é alterado de outra forma.

Verificação de que a restrição de medida está ativa (Young–Laplace): no ótimo,
:math:`\\lambda_{\\mathrm{ef}} = -(d-1)\\bar H A_0`.

Diagnósticos independentes de ε: pontos da interface obtidos por projeção
:math:`\\mathbf x_\\Gamma = \\mathbf x - \\phi\\,\\mathbf n` (exata para SDF) a partir de pontos da
banda; medem-se a dispersão radial ``std(r)/mean(r)`` e a dispersão da curvatura
``std(H)/mean(H)`` (ambas → 0 na esfera), além de :math:`H \\to 1/R_{eq}`.

Uso::

    python examples/ex00_mean_curvature_flow.py --ndim 2
    python examples/ex00_mean_curvature_flow.py --ndim 3 --quick
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):  # console Windows (cp1252) não codifica λ, r̄, ε
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from tecton.geom.differential import (
    eikonal_diagnostics,
    enclosed_measure,
    geometric_fields,
    geometric_regularization,
)
from tecton.geom.projection import heaviside, interface_delta
from tecton.geom.sdf import NeuralSDF, box_sdf, evaluate, fit_sdf
from tecton.utils.grid import Grid


def interface_points(model: NeuralSDF, points: jax.Array, band: float) -> jax.Array:
    """Projeta os pontos da banda :math:`|\\phi| < b` sobre :math:`\\Gamma`: x − φ n (2 iterações)."""
    phi = evaluate(model, points)
    sel = np.asarray(jnp.abs(phi) < band)
    x = points[sel]
    for _ in range(2):
        f = geometric_fields(model, x, curvature=False)
        x = x - f.phi[:, None] * f.normal
    return x


def shape_metrics(
    model: NeuralSDF,
    points: jax.Array,
    weights: jax.Array,
    eps: float,
    band: float,
    ndim: int,
    diag_band: float,
) -> dict[str, float]:
    reg = geometric_regularization(model, points, weights, eps, compute_curvature=False)
    perim = float(reg.area)
    meas = float(enclosed_measure(model, points, weights, eps))
    if ndim == 2:
        q_iso = 4.0 * math.pi * meas / perim**2
    else:
        q_iso = 36.0 * math.pi * meas**2 / perim**3
    xg = interface_points(model, points, band)
    centroid = jnp.mean(xg, axis=0)
    r = jnp.linalg.norm(xg - centroid, axis=-1)
    f = geometric_fields(model, xg, curvature=True)
    assert f.mean_curvature is not None
    h = f.mean_curvature
    eik = eikonal_diagnostics(model, points, band=diag_band)
    return {
        "perimeter": perim,
        "measure": meas,
        "isoperimetric_quotient_eps": q_iso,
        "radial_cv": float(jnp.std(r) / jnp.mean(r)),
        "mean_radius": float(jnp.mean(r)),
        "curvature_mean": float(jnp.mean(h)),
        "curvature_cv": float(jnp.std(h) / jnp.abs(jnp.mean(h))),
        "eikonal_band_max_dev": float(eik.band_max_deviation),
        "eikonal_domain_fraction": float(eik.domain_fraction_within_tol),
        "grad_norm_domain_min": float(
            jnp.min(geometric_fields(model, points, curvature=False).grad_norm)
        ),
    }


def run(
    ndim: int = 2,
    resolution: int | None = None,
    fit_steps: int = 1500,
    flow_steps: int = 2000,
    learning_rate: float | None = None,
    beta_eik: float | None = None,
    penalty: float = 50.0,
    multiplier_every: int = 50,
    stratified: bool = True,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    resolution = resolution or (96 if ndim == 2 else 32)
    # A suavização ε do perímetro incentiva |∇φ| > 1 fora e < 1 dentro de Γ com intensidade
    # ∝ (d−1)ε/R; em 3D o termo Eikonal precisa de peso maior para manter a banda em ±0.05.
    beta_eik = beta_eik if beta_eik is not None else (10.0 if ndim == 2 else 40.0)
    learning_rate = learning_rate if learning_rate is not None else (3e-3 if ndim == 2 else 2e-3)
    grid = Grid.uniform(ndim, resolution, -1.0, 1.0)
    points, weights = grid.quadrature()
    h = grid.min_spacing
    eps = 1.5 * h
    band = 3.0 * h  # banda de ajuste e de amostragem da interface
    diag_band = 2.0 * h  # banda tubular do critério Eikonal (docs/ERRATA.md, E2)

    half = (0.6, 0.3) if ndim == 2 else (0.55, 0.4, 0.3)
    target = box_sdf(jnp.zeros(ndim), jnp.asarray(half), rounding=0.1 if ndim == 2 else 0.15)

    key = jax.random.PRNGKey(seed)
    model = NeuralSDF(
        ndim, key=key, width=64, depth=3, num_frequencies=16, frequency_scale=0.5, activation="silu"
    )
    t0 = time.perf_counter()
    model, fit_loss = fit_sdf(
        model, target, points, steps=fit_steps, learning_rate=3e-3, eikonal_weight=0.1, band=band
    )
    a0 = enclosed_measure(model, points, weights, eps)
    initial = shape_metrics(model, points, weights, eps, band, ndim, diag_band)
    if verbose:
        print(f"[ex00] d={ndim} grade={grid.shape} eps={eps:.4f} ajuste={float(fit_loss):.2e}")
        print(f"[ex00] inicial: {json.dumps({k: round(v, 5) for k, v in initial.items()})}")

    # Warmup linear: os primeiros passos do Adam têm magnitude ~lr em todos os parâmetros
    # (m̂/√v̂ ≈ ±1) e causavam um transitório no perímetro; o aquecimento o elimina.
    warmup = max(flow_steps // (10 if ndim == 2 else 5), 1)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup,
        decay_steps=flow_steps,
        end_value=0.1 * learning_rate,
    )
    opt = optax.adam(schedule)
    opt_state = opt.init(eqx.filter(model, eqx.is_inexact_array))

    rho0 = heaviside(evaluate(model, points), eps)
    centroid0 = jnp.sum(rho0[:, None] * points * weights[:, None], axis=0) / a0

    def loss_fn(
        m: NeuralSDF, lam: jax.Array, key: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        # Quadratura estratificada (anti-aliasing) + um único traçado (φ, ∇φ) por ponto.
        pts, w = grid.stratified_quadrature(key) if stratified else (points, weights)
        f = geometric_fields(m, pts, curvature=False)
        eik = jnp.sum((f.grad_norm - 1.0) ** 2 * w)
        perim = jnp.sum(interface_delta(f.phi, eps) * f.grad_norm * w)
        rho = heaviside(f.phi, eps)
        meas = jnp.sum(rho * w)
        # Restrições de igualdade: medida preservada e centroide fixo. O perímetro é medido
        # apenas dentro de Ω, logo ∂Ω age como parede "molhável" (encostar nela reduz |Γ|);
        # fixar o centroide remove o modo de translação que leva a forma até ∂Ω.
        centroid = jnp.sum(rho[:, None] * pts * w[:, None], axis=0) / meas
        c = jnp.concatenate([((meas - a0) / a0)[None], centroid - centroid0])
        return perim + beta_eik * eik + jnp.dot(lam, c) + 0.5 * penalty * jnp.dot(c, c), (perim, c)

    @eqx.filter_jit
    def step(m: NeuralSDF, state: optax.OptState, lam: jax.Array, key: jax.Array):  # type: ignore[no-untyped-def]
        (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(m, lam, key)
        updates, state = opt.update(grads, state, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, updates), state, loss, aux

    lam = jnp.zeros((1 + ndim,), dtype=a0.dtype)
    history: dict[str, list[float]] = {
        "loss": [],
        "perimeter": [],
        "constraint": [],
        "centroid_shift": [],
    }
    step_keys = jax.random.split(jax.random.fold_in(key, 1), flow_steps)
    c = jnp.zeros_like(lam)
    for it in range(flow_steps):
        model, opt_state, loss, (perim, c) = step(model, opt_state, lam, step_keys[it])
        if not bool(jnp.isfinite(loss)):
            raise FloatingPointError(f"[ex00] perda não-finita na iteração {it}: {float(loss)}")
        history["loss"].append(float(loss))
        history["perimeter"].append(float(perim))
        history["constraint"].append(float(c[0]))
        history["centroid_shift"].append(float(jnp.linalg.norm(c[1:])))
        if (it + 1) % multiplier_every == 0:
            lam = lam + penalty * c  # atualização do multiplicador (método dos multiplicadores)
        if verbose and (it + 1) % max(flow_steps // 5, 1) == 0:
            print(
                f"[ex00] it={it + 1:5d} perímetro={float(perim):.5f} c={float(c[0]):+.2e} "
                f"|Δcentroide|={float(jnp.linalg.norm(c[1:])):.1e}"
            )

    final = shape_metrics(model, points, weights, eps, band, ndim, diag_band)
    r_eq = (float(a0) / math.pi) ** 0.5 if ndim == 2 else (3 * float(a0) / (4 * math.pi)) ** (1 / 3)
    # Estacionariedade (Young–Laplace): δP + (λ_ef/A₀) δA = 0 com δP = ∫(d−1)H V_n,
    # δA = ∫V_n  ⇒  λ_ef = λ + κc = −(d−1)·H̄·A₀. Mede que a restrição está ATIVA e
    # equilibra a "pressão" geométrica (sem ela o fluxo encolheria a forma até um ponto).
    lam_eff = float(lam[0] + penalty * c[0])
    young_laplace = -lam_eff / ((ndim - 1) * final["curvature_mean"] * float(a0))
    # Correção analítica pela suavização ε (logística, Var = π²ε²/3) para a bola de raio R:
    # 2D: P_ε = 2πR, A_ε = πR² + π³ε²/3  ⇒ dP_ε/dA_ε = 1/R (sem viés);
    # 3D: P_ε = 4πR² + 4π·π²ε²/3, A_ε = (4/3)πR³ + 4πR·π²ε²/3 ⇒ dP_ε/dA_ε = (2/R)/(1 + π²ε²/(3R²)).
    radius = final["mean_radius"]
    yl_expected = 1.0 if ndim == 2 else 1.0 / (1.0 + math.pi**2 * eps**2 / (3.0 * radius**2))
    result: dict[str, Any] = {
        "multiplier_effective": lam_eff,
        "young_laplace_ratio_expected": yl_expected,
        "young_laplace_ratio_corrected": young_laplace / yl_expected,
        "centroid_shift": history["centroid_shift"][-1],
        "young_laplace_ratio": young_laplace,
        "ndim": ndim,
        "grid": list(grid.shape),
        "eps": eps,
        "initial": initial,
        "final": final,
        "equivalent_radius": r_eq,
        "measure_rel_error": abs(final["measure"] - float(a0)) / float(a0),
        # A medida suavizada tem viés O(ε²) (círculo: A_ε = πR² + π³ε²/3); a verificação de
        # curvatura usa então a consistência intrínseca H·r̄ = 1 do círculo/esfera.
        "curvature_radius_consistency": abs(final["curvature_mean"] * final["mean_radius"] - 1.0),
        "elapsed_s": time.perf_counter() - t0,
        "history": history,
    }
    if verbose:
        print(f"[ex00] final:   {json.dumps({k: round(v, 5) for k, v in final.items()})}")
        print(
            f"[ex00] erro relativo de medida={result['measure_rel_error']:.2e} "
            f"|H·r̄−1|={result['curvature_radius_consistency']:.3e} "
            f"λ_ef={lam_eff:+.4f} razão Young–Laplace={young_laplace:.4f} "
            f"(prevista {yl_expected:.4f}) "
            f"tempo={result['elapsed_s']:.1f}s"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ndim", type=int, default=2, choices=(2, 3))
    parser.add_argument("--quick", action="store_true", help="configuração reduzida (CI/CPU)")
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/ex00"))
    args = parser.parse_args()
    if args.quick:
        res = run(
            args.ndim,
            resolution=args.resolution or (64 if args.ndim == 2 else 24),
            fit_steps=600,
            flow_steps=1000,
        )
    else:
        res = run(args.ndim, resolution=args.resolution)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"result_{args.ndim}d.json").write_text(
        json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2)
    )


if __name__ == "__main__":
    main()
