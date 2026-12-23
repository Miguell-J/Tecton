# 0010: Tasks

- [x] `transfers.py`: `cell_gradient`, `lorentz_force`, `buoyancy_force`; `Diffusion.cell_flux`
- [x] Tests: `tests/test_transfers.py`; two in `tests/test_fluid.py`; four in `tests/test_adjoint_gradients.py`
- [x] Requirements TEC-FLW-001 to 003; spec `specs/flow/spec.md`
- [x] CI green, no regression against the baseline
- [x] Cause of the failure of TEC-FLW-003 found and recorded; remedy taken to DR-0005
- [x] Status set to accepted

## Evidence

CI run 49864273838 on commit 27e6a17, 2026-12-16: lint, type check, the fast tests (293 passed, 1
expected failure), the slow tests (19 passed) and the requirements verification matrix passed. The
comparison with the baseline found no regression (282 fast tests in the baseline, 12 new; 19 slow).
The expected failure is the test of TEC-FLW-003. The weekly run 50801464181 of 2026-12-21, which
installs without the pinned versions, passed too.

Diagnostic runs 49862848045 and 49863920117 (workflow `Measurements`): tables in `evidence/`.

The tests were written on a machine that cannot run JAX. CI runs 49856005596 and 49859085213, their
first executions, each failed two of them; what they showed and what was corrected is in the
proposal.

No `design.md`: three small functions and tests, described in the proposal.
