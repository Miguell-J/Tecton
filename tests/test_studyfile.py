"""Arquivo de estudo (ICD-003): validação, escalas de referência (DR-0003) e equivalência com
o script de exemplo."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from tecton import cli
from tecton.studyfile import (
    StudyFileError,
    build,
    load_study,
    parse_study,
    reference_scales,
    run_study,
)

ROOT = Path(__file__).resolve().parents[1]
MINIATURE = """
tecton: 1
name: mbb-miniature
domain: {size: [3.0, 1.0], cells: [24, 8]}
physics:
  elasticity:
    model: plane_stress
    material: {youngs: 68.9e9, poisson: 0.3}
    supports:
      - {at: {x: 0.0}, fix: [x]}
      - {at: {point: [3.0, 0.0]}, fix: [y]}
    loads:
      - {at: {point: [0.0, 1.0]}, force: [0.0, -1000.0]}
objective: {minimise: compliance}
constraints:
  - volume_fraction: {max: 0.5}
optimisation:
  outer: 3
  inner: 4
  network: {width: 16, frequencies: 8, fit_steps: 30}
seed: 0
"""


def _data() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(MINIATURE)
    return data


def test_shipped_study_file_is_valid() -> None:
    spec = load_study(ROOT / "examples" / "studies" / "mbb-beam.yaml")
    assert spec.cells == (120, 40) and spec.outer == 40 and spec.poisson == 0.33


@pytest.mark.parametrize(
    "mutate,key",
    [
        (lambda d: d.update(colour="blue"), "colour"),
        (lambda d: d["domain"].pop("cells"), "domain.cells"),
        (lambda d: d["physics"]["elasticity"]["material"].update(youngs="stiff"), "material.youngs"),
        (lambda d: d["physics"]["elasticity"]["material"].update(density=2700), "material.density"),
        (lambda d: d["physics"]["elasticity"]["supports"][0].update(fix=["z"]), "supports[0].fix"),
        (lambda d: d["optimisation"].update(outer=0), "optimisation.outer"),
        (lambda d: d.update(tecton=2), "tecton"),
        (lambda d: d.pop("constraints"), "constraints"),
    ],
)
def test_invalid_file_is_rejected_naming_the_key(mutate: Any, key: str) -> None:
    data = _data()
    mutate(data)
    with pytest.raises(StudyFileError, match=key.replace("[", r"\[").replace("]", r"\]")):
        parse_study(data)


def test_a_key_that_yaml_reads_as_a_boolean_is_explained() -> None:
    """``on:`` vira ``True`` no YAML 1.1; o leitor diz isso em vez de falar em chave ausente."""
    data = yaml.safe_load(MINIATURE.replace("{at: {x: 0.0}", "{on: {x: 0.0}"))
    with pytest.raises(StudyFileError, match="not text"):
        parse_study(data)


def test_preconditioner_key_selects_the_preconditioner() -> None:
    data = _data()
    assert parse_study(data).preconditioner == "auto"
    assert build(parse_study(data))[1].multigrid is not None  # a grade 24 x 8 pode ser engrossada
    data["physics"]["elasticity"]["solver"] = {"preconditioner": "diagonal"}
    assert build(parse_study(data))[1].multigrid is None
    data["physics"]["elasticity"]["solver"] = {"preconditioner": "multigrid"}
    assert build(parse_study(data))[1].multigrid is not None
    data["domain"]["cells"] = [21, 7]
    data["physics"]["elasticity"]["solver"] = {"preconditioner": "auto"}
    assert build(parse_study(data))[1].multigrid is None  # grade ímpar: Jacobi, sem erro
    data["domain"]["cells"] = [24, 8]
    data["physics"]["elasticity"]["solver"] = {"preconditioner": "magic"}
    with pytest.raises(StudyFileError, match=r"solver\.preconditioner"):
        parse_study(data)


def test_reference_scales_follow_the_decision_record() -> None:
    scales = reference_scales(parse_study(_data()))
    assert scales.length == 1.0 and scales.stiffness == 68.9e9 and scales.force == 1000.0
    assert scales.displacement == pytest.approx(1000.0 / 68.9e9)  # 2D: U = F / E
    assert scales.compliance == pytest.approx(1000.0**2 / 68.9e9)
    assert scales.stress == pytest.approx(1000.0)


def test_dimensionless_problem_ignores_the_physical_scale() -> None:
    """A mesma viga, mil vezes maior, mais rígida e mais carregada: mesmo problema adimensional."""
    base = _data()
    scaled = copy.deepcopy(base)
    scaled["domain"]["size"] = [3000.0, 1000.0]
    el = scaled["physics"]["elasticity"]
    el["material"]["youngs"] = 210.0e9
    el["supports"][1]["at"]["point"] = [3000.0, 0.0]
    el["loads"][0] = {"at": {"point": [0.0, 1000.0]}, "force": [0.0, -5.0e6]}
    grid_a, module_a, _ = build(parse_study(base))
    grid_b, module_b, scales_b = build(parse_study(scaled))
    assert grid_a == grid_b
    np.testing.assert_array_equal(np.asarray(module_a.loads), np.asarray(module_b.loads))
    np.testing.assert_array_equal(
        np.asarray(module_a.dirichlet_mask), np.asarray(module_b.dirichlet_mask)
    )
    assert scales_b.length == 1000.0


def test_arbitrary_conversion_factor_changes_the_inputs_only_by_rounding() -> None:
    """DR-0003, §9.1: com um fator qualquer (polegadas) a igualdade vale até o arredondamento."""
    base = _data()
    inch = copy.deepcopy(base)
    size = [s * 0.0254 for s in base["domain"]["size"]]
    inch["domain"]["size"] = size
    el = inch["physics"]["elasticity"]
    el["supports"][0]["at"] = {"x": 0.0}
    el["supports"][1]["at"]["point"] = [size[0], 0.0]
    el["loads"][0]["at"]["point"] = [0.0, size[1]]
    grid_a, module_a, _ = build(parse_study(base))
    grid_b, module_b, _ = build(parse_study(inch))
    np.testing.assert_allclose(grid_b.upper, grid_a.upper, rtol=1e-12)
    np.testing.assert_allclose(module_b.stiffness_ref, module_a.stiffness_ref, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(module_b.loads, module_a.loads, rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(module_a.dirichlet_mask), np.asarray(module_b.dirichlet_mask))


def test_memory_estimate_before_a_study(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEC-OPS-001: estimativa antes de executar; o estudo não começa se ela excede o dispositivo."""
    import tecton.estimate as estimate_module
    from tecton.studyfile import estimate_study

    small = estimate_study(parse_study(_data()))
    larger = _data()
    larger["domain"]["cells"] = [48, 16]
    large = estimate_study(parse_study(larger))
    if small.evaluation_bytes is None:
        pytest.skip("memory_analysis indisponível neste backend")
    assert 0 < small.evaluation_bytes < large.evaluation_bytes
    assert large.unknowns > small.unknowns > 0 and not small.exceeds

    path = tmp_path / "study.yaml"
    path.write_text(MINIATURE, encoding="utf-8")
    assert cli.main(["check", str(path), "--estimate"]) == 0
    assert "memory estimate" in capsys.readouterr().out
    monkeypatch.setattr(estimate_module, "device_limit", lambda: 1024)  # um dispositivo de 1 KiB
    assert cli.main(["run", str(path), "--out", str(tmp_path / "out"), "--quiet"]) == 3
    assert "not started" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_command_line_checks_a_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = tmp_path / "study.yaml"
    good.write_text(MINIATURE, encoding="utf-8")
    assert cli.main(["check", str(good)]) == 0
    assert "mbb-miniature" in capsys.readouterr().out
    bad = tmp_path / "bad.yaml"
    bad.write_text(MINIATURE.replace("cells: [24, 8]", "cells: [24]"), encoding="utf-8")
    assert cli.main(["check", str(bad)]) == 2
    assert "domain.cells" in capsys.readouterr().err


@pytest.mark.slow
def test_study_file_reproduces_the_example_script(tmp_path: Path) -> None:
    """O arquivo de estudo entrega ao solver os mesmos números que ``ex02`` em miniatura."""
    examples = str(ROOT / "examples")
    if examples not in sys.path:
        sys.path.insert(0, examples)
    common = importlib.import_module("common")
    ex02 = importlib.import_module("ex02_mbb_beam_2d")
    parser = argparse.ArgumentParser()
    common.add_common_arguments(
        parser, {"volume_fraction": 0.5, "out": str(tmp_path / "script"), "lr": 2e-3}
    )
    args = parser.parse_args(["--out", str(tmp_path / "script")])
    script = ex02.run(args, ex02.PRESETS["smoke"], verbose=False)

    summary = run_study(parse_study(_data()), tmp_path / "file", verbose=False)
    assert summary["grid"] == script["grid"]
    assert summary["dimensionless"]["compliance_final"] == pytest.approx(
        script["compliance_final"], rel=1e-9
    )
    assert summary["results"]["volume_fraction"] == pytest.approx(script["volume_fraction"], rel=1e-9)
    assert summary["solid_components"] == script["solid_components"]
    scale = summary["reference_scales"]["compliance_J"]
    assert summary["results"]["compliance_final_J"] == pytest.approx(
        script["compliance_final"] * scale, rel=1e-9
    )
    saved = json.loads((tmp_path / "file" / "mbb-miniature_summary.json").read_text("utf-8"))
    assert saved["format"] == 1 and saved["manifest"]["tecton"] and saved["manifest"]["seed"] == 0
