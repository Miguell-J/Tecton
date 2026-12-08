# 0002: Tasks

- [x] `constraints.txt` from the baseline environment
- [x] CI installs with constraints on pushes, without on the weekly run
- [x] `CHANGELOG.md`
- [x] Version 0.2.0 in `pyproject.toml` and `tecton.__version__`
- [x] CI green, no regression against the baseline
- [x] Tag `v0.2.0`, gate G4 recorded, status accepted

## Evidence

CI run 48085163019 on commit 74519b2, 2026-12-08: lint and type check, fast and slow tests and the
requirements verification matrix passed with the pinned dependencies. Tag `v0.2.0` is on that commit.
