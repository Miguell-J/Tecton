"""Regressão dos exemplos ex01–ex04 em miniatura (``--smoke``): o pipeline completo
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

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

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
]


@pytest.fixture(scope="module", autouse=True)
def _examples_on_path() -> None:
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))


@pytest.mark.slow
@pytest.mark.parametrize("name,prefix,defaults,extra", CASES, ids=[c[1] for c in CASES])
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
    assert saved["format"] == 1 and saved["manifest"]["tecton"] and saved["manifest"]["packages"]["jax"]
    assert saved["manifest"]["seed"] == 0 and saved["preconditioner"] == "auto"
    assert math.isfinite(summary["final_constraint_violation"])
    history = json.loads((tmp_path / f"{prefix}_history.json").read_text())
    assert len(history["violation"]) == ex.PRESETS["smoke"]["outer"]
    assert all(math.isfinite(v) for v in history["objective"])
