"""Regressão dos exemplos ex01–ex06 em miniatura (``--smoke``): o pipeline completo
(Neural SDF → física adjunta → Lagrangiano Aumentado → aceite → figuras/JSON) executa sem
valores não finitos e produz as saídas documentadas no README. Não avalia convergência."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tecton.utils.viz import solid_quads

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

VIBRATION: dict[str, Any] = {
    "fixed_mass": 0.5,
    "objective": "frequency",
    "drive": [0.03, 0.05],
    "limit": 1e3,
}
CASES: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = [
    # (módulo, prefixo das saídas, defaults comuns, argumentos extras)
    ("ex01_thermal_sink_2d", "ex01", {"volume_fraction": 0.3}, {}),
    ("ex02_mbb_beam_2d", "ex02", {"volume_fraction": 0.5}, {}),
    (
        "ex03_fluid_obstacle_2d",
        "ex03",
        {"volume_fraction": 0.0},
        {"viscosity": 1.0, "navier_stokes": False},
    ),
    (
        "ex04_multiphysics_2d",
        "ex04_thermo",
        {"volume_fraction": 0.4},
        {"case": "thermo", "w_mech": 1.0, "w_thermal": 0.5},
    ),
    (
        "ex04_multiphysics_2d",
        "ex04_fsi",
        {"volume_fraction": 0.4},
        {"case": "fsi", "w_mech": 1.0, "w_thermal": 0.5},
    ),
    ("ex05_3d_showcase", "ex05", {"volume_fraction": 0.25}, {}),
    ("ex06_vibration", "ex06", {"volume_fraction": 0.4}, {"dim": 2, **VIBRATION}),
    ("ex06_vibration", "ex06", {"volume_fraction": 0.4}, {"dim": 3, **VIBRATION}),
    *(
        ("ex06_vibration", "ex06", {"volume_fraction": 0.4}, {"dim": 2, **VIBRATION, **goal})
        for goal in (
            {"objective": "response"},
            {"objective": "material"},
            {"objective": "response", "damping": 0.05, "drive": [0.03, 0.05, 0.07]},
        )
    ),
]


IDS = [
    c[1]
    + (f"_{c[3]['dim']}d_{c[3]['objective']}" if "dim" in c[3] else "")
    + ("_damped" if "damping" in c[3] else "")
    for c in CASES
]


@pytest.fixture(scope="module", autouse=True)
def _examples_on_path() -> None:
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))


@pytest.mark.slow
@pytest.mark.parametrize("name,prefix,defaults,extra", CASES, ids=IDS)
def test_example_smoke_pipeline(
    name: str, prefix: str, defaults: dict[str, Any], extra: dict[str, Any], tmp_path: Path
) -> None:
    common = importlib.import_module("common")
    ex = importlib.import_module(name)
    parser = argparse.ArgumentParser()
    common.add_common_arguments(parser, {**defaults, "out": str(tmp_path), "lr": 2e-3})
    args = parser.parse_args(["--out", str(tmp_path)])
    for key, value in extra.items():
        setattr(args, key, value)
    summary = ex.run(args, ex.PRESETS["smoke"], verbose=False)
    for suffix in ("_result.png", "_summary.json", "_history.json"):
        assert (tmp_path / f"{prefix}{suffix}").stat().st_size > 0
    saved = json.loads((tmp_path / f"{prefix}_summary.json").read_text())
    assert set(saved["acceptance"]) and isinstance(saved["accepted"], bool)
    assert (
        saved["format"] == 1
        and saved["manifest"]["tecton"]
        and saved["manifest"]["packages"]["jax"]
    )
    assert saved["manifest"]["seed"] == 0 and saved["preconditioner"] == "auto"
    assert math.isfinite(summary["final_constraint_violation"])
    history = json.loads((tmp_path / f"{prefix}_history.json").read_text())
    assert len(history["violation"]) == ex.PRESETS["smoke"]["outer"]
    assert all(math.isfinite(v) for v in history["objective"])
    if extra.get("objective") in ("response", "material"):
        # sem amortecimento informado, as equações e o aceite são os sem amortecimento (TEC-VIB-016)
        damped = "damping" in extra
        assert ("band" in saved) == damped
        assert ("força longe de ressonância e abaixo da primeira" in saved["acceptance"]) != damped


def test_drawn_faces_of_solid_cells() -> None:
    """Uma célula 3D isolada mostra 6 faces; duas vizinhas, 10; em 2D, cada célula é um quadrado."""
    solid = np.zeros((3, 3, 3), bool)
    solid[1, 1, 1] = True
    assert len(solid_quads(solid)) == 6
    solid[2, 1, 1] = True
    assert len(solid_quads(solid)) == 10
    assert len(solid_quads(np.ones((4, 5, 6), bool))) == 2 * (4 * 5 + 5 * 6 + 4 * 6)
    np.testing.assert_array_equal(solid_quads(np.ones((1, 1), bool)), [[0, 2, 3, 1]])


@pytest.mark.slow
def test_vibration_study_is_refused_without_a_valid_modal_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEC-VIB-009: o histórico tem os modos de cada iteração, e um resultado inválido reprova.

    A avaliação é trocada por uma que nunca aprova; nada mais no estudo muda."""
    common = importlib.import_module("common")
    ex = importlib.import_module("ex06_vibration")
    original = ex.StructuralDynamics.assess

    def refuse(*args: Any) -> Any:
        return original(*args)._replace(valid=np.asarray(False))

    monkeypatch.setattr(ex.StructuralDynamics, "assess", refuse)
    parser = argparse.ArgumentParser()
    common.add_common_arguments(parser, {"volume_fraction": 0.4, "out": str(tmp_path)})
    args = parser.parse_args(["--out", str(tmp_path)])
    vars(args).update(VIBRATION, dim=2)
    summary = ex.run(args, ex.PRESETS["smoke"], verbose=False)
    assert summary["acceptance"]["resultado modal válido"] is False
    assert summary["accepted"] is False
    history = json.loads((tmp_path / "ex06_history.json").read_text())
    assert len(history["metrics"]) == ex.PRESETS["smoke"]["outer"]
    for metrics in history["metrics"]:
        assert metrics["modes_used"] >= 4
        assert sum(v > 0 for v in metrics["inverse_squares"]) == metrics["modes_used"]
        assert len(metrics["void_shares"]) == len(metrics["inverse_squares"])
