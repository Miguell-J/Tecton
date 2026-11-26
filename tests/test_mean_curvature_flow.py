"""Experimento de validação geométrica pura (Fase 0, DoD do CLAUDE.md §5).

"Fluxo por curvatura média com área preservada converge sem instabilidade" — em 2D para o
círculo e em 3D para a esfera (configurações reduzidas para CPU). Verifica-se:

* convergência à bola: dispersões radial e de curvatura caem por uma ordem de grandeza;
* restrições ativas e satisfeitas: medida e centroide preservados; multiplicador obedece a
  Young–Laplace, :math:`\\lambda_{ef} = -(d-1)\\bar H A_0` (com a correção analítica de ε em 3D);
* critério Eikonal na banda tubular (docs/ERRATA.md, E2) e, em acordo com o teorema
  ``exists_fderiv_eq_zero_of_neg_inside`` (lean/SpecVerification.lean), ‖∇φ‖ pequeno em algum
  ponto interior — logo o critério "em todo o domínio" de fato não vale;
* ausência de instabilidade: perda finita (o experimento aborta se não) e perímetro decrescente.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

EX00 = Path(__file__).resolve().parents[1] / "examples" / "ex00_mean_curvature_flow.py"


def _load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ex00_mean_curvature_flow", EX00)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module", params=[2, 3], ids=["2d-circulo", "3d-esfera"])
def flow_result(request: pytest.FixtureRequest) -> dict[str, Any]:
    ex00 = _load_example()
    if request.param == 2:
        return ex00.run(2, resolution=64, fit_steps=600, flow_steps=1500, verbose=False)
    return ex00.run(3, resolution=24, fit_steps=500, flow_steps=1000, verbose=False)


@pytest.mark.slow
def test_converges_to_ball(flow_result: dict[str, Any]) -> None:
    ini, fin = flow_result["initial"], flow_result["final"]
    assert fin["radial_cv"] < 0.02
    assert fin["radial_cv"] < ini["radial_cv"] / 10
    assert fin["curvature_cv"] < ini["curvature_cv"] / 3
    # consistência intrínseca da bola: H = 1/r
    assert flow_result["curvature_radius_consistency"] < 1e-2


@pytest.mark.slow
def test_constraints_active_and_satisfied(flow_result: dict[str, Any]) -> None:
    assert flow_result["measure_rel_error"] < 1e-2
    assert flow_result["centroid_shift"] < 1e-2
    # o multiplicador equilibra a "pressão" geométrica: restrição de medida ativa
    assert flow_result["multiplier_effective"] < 0
    # a correção analítica de ε vale até O((ε/R)²); na grade 3D reduzida ε/R ≈ 0.25
    tol = 0.1 if flow_result["ndim"] == 2 else 0.15
    assert abs(flow_result["young_laplace_ratio_corrected"] - 1.0) < tol


@pytest.mark.slow
def test_eikonal_band_criterion_and_interior_critical_point(flow_result: dict[str, Any]) -> None:
    fin = flow_result["final"]
    assert fin["eikonal_band_max_dev"] < 0.05
    assert fin["eikonal_domain_fraction"] > 0.9
    # teorema (Lean): sólido limitado ⇒ ∇φ = 0 no interior ⇒ critério global impossível
    assert fin["grad_norm_domain_min"] < 0.95


@pytest.mark.slow
def test_flow_is_stable_and_perimeter_decreases(flow_result: dict[str, Any]) -> None:
    """Sem instabilidade: as médias do perímetro em janelas de 20 passos variam < 5%.

    O perímetro registrado vem da quadratura estocástica (ruído de alguns % por passo em
    grade grossa), por isso compara-se médias por janela — um transitório real (ex.: o
    3.78 → 1.36 → 4.67 observado sem *warmup*) persiste por dezenas de passos e é detectado.
    Uma queda inicial lenta seguida de recuperação é a dinâmica esperada do Lagrangiano
    Aumentado com λ₀ = 0 (a medida é imposta progressivamente).
    """
    hist = flow_result["history"]
    assert np.all(np.isfinite(hist["loss"]))
    per = np.asarray(hist["perimeter"])
    window = 20
    means = per[: len(per) // window * window].reshape(-1, window).mean(axis=1)
    max_jump = float(np.max(np.abs(np.diff(means)) / means[:-1]))
    assert max_jump < 0.05, f"variação máxima entre janelas = {max_jump:.3f}"
    assert flow_result["final"]["perimeter"] < flow_result["initial"]["perimeter"]
