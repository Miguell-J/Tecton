"""As tarefas do notebook da GPU em miniatura: um erro nelas só apareceria na sessão do Colab."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SMALL_TIMES = ["--cases", "elasticity:16x8", "diffusion:16x16", "--repeats", "1"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("script", "arguments", "report"),
    [
        ("tools/measure_solver_time.py", SMALL_TIMES, "solver-time.md"),
        ("tools/measure_vibration_cost.py", ["--smoke"], "vibration-cost.md"),
        ("tools/measure_robustness.py", ["--smoke"], "robustness.md"),
        ("examples/ex06_vibration.py", ["--dim", "3", "--smoke", "--pyvista"], "ex06_summary.json"),
    ],
    ids=["tempo_solver", "tempo_vibracao", "robustez", "ex06_32"],
)
def test_gpu_task_runs_in_miniature(
    tmp_path: Path, script: str, arguments: list[str], report: str
) -> None:
    command = [sys.executable, script, *arguments, "--out", str(tmp_path)]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    text = (tmp_path / report).read_text(encoding="utf-8")
    assert "Failures" not in text and "failed" not in text
