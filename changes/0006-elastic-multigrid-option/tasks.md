# 0006: Tasks

- [x] `q1_multigrid.py`; option `multigrid` in `LinearElasticity`
- [x] `tools/mg_prototype.py`: fixed damping and smoothed coarsest level, for the comparison
- [x] Tests `tests/test_q1_multigrid.py`
- [x] Requirements TEC-PRE-001 to 004; spec `specs/solvers/spec.md`
- [x] CI green, no regression against the baseline, matrix without gaps
- [x] Key in the study file to switch the option on (`tecton run`)
- [x] Script that times the diagonal against the multigrid preconditioner on the target hardware
- [x] The same cycle for diffusion; levels chosen by the kernel rule
- [ ] CI green for this second part
- [ ] Prototype measurement on the diffusion study; timing script run once on the CI processor

## Evidence

CI run 48121483991 on commit 4e35d1f, 2026-12-08: lint and type check, fast and slow tests and the
requirements verification matrix passed. The 11 tests of `tests/test_elastic_multigrid.py` passed
on their first execution; all 239 fast and 18 slow tests of the baseline pass unchanged. That run
covers the first part only (elasticity, before the generalisation to diffusion and the level rule).
