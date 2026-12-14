"""Infraestrutura comum dos exemplos.

A montagem dos estudos vive em :mod:`tecton.study`; este módulo prepara o ambiente dos scripts
(precisão, caminho de importação, console) e reexporta aqueles nomes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax

# Política de precisão dos exemplos: rede neural/geometria em float32 (limitadas por
# computação — FP64 é ~32× mais lento na T4) e EDPs em float64 (Krylov limitado por banda de
# memória; float64 é necessário para atingir a tolerância em problemas mal condicionados, cf.
# piso κ·ε_máq do CG em float32). Precisa ser ativado antes de criar qualquer array.
jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):  # console Windows (cp1252)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from tecton.study import (  # noqa: E402
    NN_DTYPE,
    GeometryWeights,
    PhysicsObjective,
    add_common_arguments,
    checkerboard_index,
    connected_components,
    density,
    grayness,
    holes_sdf,
    init_model,
    make_problem,
    multigrid_setting,
    plot_result,
    report_acceptance,
    run_with_checkpoints,
    save_json,
    save_summary,
    sdf_on_cells,
    spectral_acceptance,
)

__all__ = [
    "NN_DTYPE",
    "GeometryWeights",
    "PhysicsObjective",
    "add_common_arguments",
    "checkerboard_index",
    "connected_components",
    "density",
    "grayness",
    "holes_sdf",
    "init_model",
    "make_problem",
    "multigrid_setting",
    "plot_result",
    "report_acceptance",
    "run_with_checkpoints",
    "save_json",
    "save_summary",
    "sdf_on_cells",
    "spectral_acceptance",
]
