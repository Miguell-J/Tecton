"""Guardrail de arquitetura (CLAUDE.md §2.1, TEC-ARC-001): o núcleo não contém nomes de aplicação."""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "tecton"
CORE = [
    SRC / "geom",
    SRC / "optim",
    SRC / "utils",
    SRC / "physics" / "base.py",
    SRC / "physics" / "materials.py",
    SRC / "physics" / "adjoint.py",
    SRC / "physics" / "coupler.py",
    SRC / "physics" / "eigen.py",
]
# Palavras de aplicações específicas. Termos que também são de matemática ou de física geral
# (por exemplo "bridge" em teoria de grafos, "sink" e "source" em EDPs) ficam de fora.
FORBIDDEN = ("wing", "airfoil", "aerofoil", "beam", "heatsink", "heat_sink", "cantilever", "bracket", "mbb", "nozzle")
PATTERN = re.compile(r"(?<![a-z])(" + "|".join(FORBIDDEN) + r")(?![a-z])", re.IGNORECASE)
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


def _hit(line: str) -> bool:
    """A palavra aparece inteira, entre separadores, sublinhados ou limites de CamelCase."""
    return PATTERN.search(CAMEL.sub(" ", line)) is not None


def _core_files() -> list[Path]:
    files: list[Path] = []
    for entry in CORE:
        files += sorted(entry.rglob("*.py")) if entry.is_dir() else [entry]
    return files


def test_core_has_no_application_names() -> None:
    files = _core_files()
    assert len(files) > 10 and all(f.exists() for f in files)
    hits = [
        f"{path.relative_to(SRC)}:{number}: {line.strip()}"
        for path in files
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _hit(line)
    ]
    assert not hits, "nomes de aplicação no núcleo:\n" + "\n".join(hits)


def test_the_pattern_finds_what_it_should() -> None:
    assert _hit("def wing_load(x):") and _hit("class WingBox:") and _hit("mbb_study = 1")
    assert _hit("heat_sink_width = 0.1") and _hit("class CantileverBeam:")
    assert not _hit("following the swing of beamforming")
