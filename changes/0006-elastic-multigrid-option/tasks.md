# 0006: Tasks

- [x] `elastic_multigrid.py`; option `multigrid` in `LinearElasticity`
- [x] `tools/mg_prototype.py`: fixed damping and smoothed coarsest level, for the comparison
- [x] Tests `tests/test_elastic_multigrid.py`
- [x] Requirements TEC-PRE-001 to 003; spec `specs/solvers/spec.md`
- [ ] CI green, no regression against the baseline, matrix without gaps
- [ ] Key in the study file to switch the option on (`tecton run`)
- [ ] Script that times the diagonal against the multigrid preconditioner on the target hardware
- [ ] The same for diffusion

## Evidence

Not yet run. The code was written on a machine that cannot run JAX; nothing in this change has
been executed except the NumPy prototype. The first CI run is the first execution.
