# 0006: Tasks

- [x] `q1_multigrid.py`; option `multigrid` in `LinearElasticity`
- [x] `tools/mg_prototype.py`: fixed damping and smoothed coarsest level, for the comparison
- [x] Tests `tests/test_q1_multigrid.py`
- [x] Requirements TEC-PRE-001 to 004; spec `specs/solvers/spec.md`
- [x] CI green, no regression against the baseline, matrix without gaps
- [x] Key in the study file to switch the option on (`tecton run`)
- [x] Script that times the diagonal against the multigrid preconditioner on the target hardware
- [x] The same cycle for diffusion; levels chosen by the kernel rule
- [x] CI green for this second part
- [x] Prototype measurement on the diffusion study; timing script run once on the CI processor
- [ ] Timing on a GPU (owner; see "To be run by the owner" in `se/ROADMAP.md`)

## Evidence

CI run 48121483991 on commit 4e35d1f, 2026-12-08: lint and type check, fast and slow tests and the
requirements verification matrix passed. The 11 tests of `tests/test_elastic_multigrid.py` passed
on their first execution; all 239 fast and 18 slow tests of the baseline pass unchanged. That run
covers the first part only (elasticity, before the generalisation to diffusion and the level rule).

Second part: CI run 48329393788 on commit 8692b1d, 2026-12-09. Lint, type check, fast and slow
tests passed; the 21 tests of `tests/test_q1_multigrid.py` and the 14 of `tests/test_studyfile.py`
passed on their first execution; no regression against the baseline.

Measurements on the same commit, workflow `Measurements`: run 48329416494 (diffusion study, both
presets) and run 48329426920 (timing script on the CI processor). Reports stored in
`se/decisions/math/C-solvers/C2-preconditioning/evidence/`. With the engine's code the cycle was
3 to 9 times faster than the diagonal preconditioner on that processor, in 2D and 3D.

Not done: the option has not been run inside a full study, and not on a GPU.
