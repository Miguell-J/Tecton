"""Manifesto de reprodução: o que é preciso saber para repetir uma rodada (ICD-002, ICD-003)."""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import tecton

_PACKAGES = ("jax", "jaxlib", "equinox", "optax", "numpy", "scipy")


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _commit() -> str | None:
    """Commit do código em uso, quando ele está num repositório git; ``None`` caso contrário."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(tecton.__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = done.stdout.strip()
    return text if done.returncode == 0 and text else None


def collect(seed: int | None = None, command: list[str] | None = None) -> dict[str, Any]:
    """Versão do código, commit, dependências, plataforma, semente e comando da rodada."""
    return {
        "tecton": tecton.__version__,
        "commit": _commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in _PACKAGES},
        "seed": seed,
        "command": list(sys.argv if command is None else command),
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
