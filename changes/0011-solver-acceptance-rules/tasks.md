# 0011: Tasks

- [x] Decision recorded in DR-0005, section 7
- [x] Requirements TEC-ADJ-007 and TEC-ADJ-008; scenarios in `specs/solvers/spec.md`; ICD-001
- [x] Implementation in `adjoint.py` and `base.py`
- [x] Tests listed in `design.md`; the expected-failure mark of TEC-FLW-003 removed
- [x] CI green, no regression against the baseline
- [x] Natural convection mapped again (workflow `Measurements`)
- [x] TEC-FLW-003, risk R-08 and the flow spec updated with the outcome
- [x] Validation studies give the same verdicts (run once for this change and 0012)
- [x] Status set to accepted

## Evidence

CI run 51339586255 on commit 848c61f, 2026-12-23: lint and type check; 300 fast tests passed, with no
expected failure left; 19 slow tests passed; verification matrix without gaps. No regression against
the baseline (282 fast tests in it, 18 new since; 19 slow). The test of TEC-FLW-003 passes at its
threshold, unchanged.

Measurements run 51339586706 on the same commit, table in `evidence/natural-convection.md`: Stokes and
Navier-Stokes converge in all 15 settings each. Before, Navier-Stokes converged in none (change 0010,
`evidence/`). Started from its own solution, Navier-Stokes returns after zero iterations.

Validation run 51353060916 on commit b57fa63: the six studies keep their verdicts with both
preconditioners; table in `../0012-solver-tolerance/comparison.md`.
