# 0010: Tasks

- [x] `transfers.py`: `cell_gradient`, `lorentz_force`, `buoyancy_force`; `Diffusion.cell_flux`
- [x] Tests: `tests/test_transfers.py`; two in `tests/test_fluid.py`; four in `tests/test_adjoint_gradients.py`
- [x] Requirements TEC-FLW-001 to 003; spec `specs/flow/spec.md`
- [ ] CI green, no regression against the baseline
- [ ] Status set to accepted

## Evidence

Not complete. CI runs 49856005596 and 49859085213 each failed two of the new tests; what they
showed and what was corrected is in the proposal. The CI run of the latest commit and the second
diagnostic run (49863920117) had not been read when work stopped on 2026-12-16.

Original note: The tests were written on a machine that cannot run JAX; the CI
run is their first execution, and a failure there is a finding about the flow module or about the
test, to be examined and reported, not adjusted away.

No `design.md`: three small functions and tests, described in the proposal.
