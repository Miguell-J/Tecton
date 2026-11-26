# Alvos de desenvolvimento do Motor de Otimização Geométrica Multifísica.
# No Windows sem GNU make, execute os comandos equivalentes diretamente
# (ex.: `python -m pytest`), ou use `make` via Git Bash / WSL / Colab.

PY ?= python

.PHONY: install test test-fast test-isolated lint format typecheck check examples-smoke examples-quick examples clean

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

test-fast:
	$(PY) -m pytest -m "not slow"

# Um processo por arquivo (máquinas com pouca RAM: o XLA não acumula executáveis).
test-isolated:
	for f in tests/test_*.py; do $(PY) -m pytest "$$f" -q || exit 1; done

lint:
	$(PY) -m ruff check src tests examples

format:
	$(PY) -m ruff format src tests examples
	$(PY) -m ruff check --fix src tests examples

typecheck:
	$(PY) -m mypy

check: lint typecheck test

examples-smoke:
	$(PY) examples/ex01_thermal_sink_2d.py --smoke
	$(PY) examples/ex02_mbb_beam_2d.py --smoke
	$(PY) examples/ex03_fluid_obstacle_2d.py --smoke
	$(PY) examples/ex04_multiphysics_2d.py --smoke --case thermo
	$(PY) examples/ex04_multiphysics_2d.py --smoke --case fsi
	$(PY) examples/ex05_3d_showcase.py --smoke

examples-quick:
	$(PY) examples/ex00_mean_curvature_flow.py --quick
	$(PY) examples/ex01_thermal_sink_2d.py --quick
	$(PY) examples/ex02_mbb_beam_2d.py --quick
	$(PY) examples/ex03_fluid_obstacle_2d.py --quick
	$(PY) examples/ex04_multiphysics_2d.py --quick --case thermo
	$(PY) examples/ex04_multiphysics_2d.py --quick --case fsi
	$(PY) examples/ex05_3d_showcase.py --quick

# Configurações completas (≥ 2–3 GB de RAM livres; figuras em outputs/ex0N/)
examples:
	$(PY) examples/ex00_mean_curvature_flow.py --ndim 2
	$(PY) examples/ex00_mean_curvature_flow.py --ndim 3
	$(PY) examples/ex01_thermal_sink_2d.py
	$(PY) examples/ex02_mbb_beam_2d.py
	$(PY) examples/ex03_fluid_obstacle_2d.py
	$(PY) examples/ex04_multiphysics_2d.py --case thermo
	$(PY) examples/ex04_multiphysics_2d.py --case fsi
	$(PY) examples/ex05_3d_showcase.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache outputs build *.egg-info src/*.egg-info
