"""Empacotamento: um único pacote de importação ``tecton`` (TEC-PKG-001)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

import tecton


@pytest.mark.parametrize("name", ["geom", "optim", "physics", "utils"])
def test_subpackages_import_under_tecton(name: str) -> None:
    module = importlib.import_module(f"tecton.{name}")
    assert module.__name__ == f"tecton.{name}"


def test_no_generic_top_level_package() -> None:
    source_root = Path(tecton.__file__).resolve().parents[1]
    packages = sorted(
        p.name for p in source_root.iterdir() if p.is_dir() and (p / "__init__.py").exists()
    )
    assert packages == ["tecton"]
