# 0001: Tasks

- [x] Add TEC-PKG-001 and TEC-PKG-002 to `se/requirements/system.yaml`
- [x] Write `specs/packaging/spec.md`
- [x] Move the four packages under `src/tecton/` with `git mv`
- [x] Rewrite imports in `src/`, `tests/`, `examples/`, `notebooks/`
- [x] Update paths in `CLAUDE.md`, `README.md`, `docs/` (except the baseline and the plan) and `se/`
- [x] Rename the distribution to `tecton-engine`
- [x] Add `tests/test_packaging.py`
- [x] CI green, no regression against the baseline
- [x] Set the status to accepted

## Evidence

CI run 48081646165 on commit c3fe3e6, 2026-12-08: lint and type check, fast and slow tests and the
requirements verification matrix all passed. The baseline comparison reported no regression: all
239 fast and 18 slow tests of `v0.1.0-baseline` pass, plus the new packaging tests. The matrix has
no gap.
