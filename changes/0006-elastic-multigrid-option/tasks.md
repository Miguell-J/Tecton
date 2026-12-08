# 0006: Tasks

- [x] `elastic_multigrid.py`; option `multigrid` in `LinearElasticity`
- [x] `tools/mg_prototype.py`: fixed damping and smoothed coarsest level, for the comparison
- [x] Tests `tests/test_elastic_multigrid.py`
- [x] Requirements TEC-PRE-001 to 003; spec `specs/solvers/spec.md`
- [x] CI green, no regression against the baseline, matrix without gaps
- [ ] Key in the study file to switch the option on (`tecton run`)
- [ ] Script that times the diagonal against the multigrid preconditioner on the target hardware
- [ ] The same for diffusion

## Evidence

CI run 48121483991 on commit 4e35d1f, 2026-12-08: lint and type check, fast and slow tests and the
requirements verification matrix passed. The 11 tests of `tests/test_elastic_multigrid.py` passed
on their first execution; all 239 fast and 18 slow tests of the baseline pass unchanged. The code
has only been executed by these tests, on small grids (16 x 8 and 8 x 4 x 4) on a CPU. It has not
been run inside a study, at study resolution, or on a GPU.
