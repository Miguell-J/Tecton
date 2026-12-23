# 0012: Tasks

- [x] Decision recorded in DR-0006, section 7
- [x] Requirement TEC-ADJ-009; scenario in `specs/solvers/spec.md`; ICD-001
- [x] Implementation in `adjoint.py`; `newton_rtol` on the flow module
- [x] Tests tighter than the new accuracy listed in `design.md` and made explicit
- [x] Finite-difference reference of the gradient tests solved tightly (see `design.md`)
- [x] CI green, no regression against the baseline, gradient thresholds unchanged
- [x] Validation studies give the same verdicts (run once for changes 0011 and 0012)
- [x] New baseline recorded in `se/baseline/` and tagged
- [x] Status set to accepted

## Evidence

First CI run 51344686079 on commit b3511b3: 299 fast tests passed and 2 failed, 19 slow tests passed.
The two failures were the reference of the comparison, not the gradient: diagnosis in `design.md`,
table in `evidence/gradient-reference.md`.

CI run 51349387631 on commit b57fa63, with the corrected reference: 301 fast and 19 slow tests passed;
no regression against the baseline; gradient thresholds unchanged.

Validation run 51353060916 on the same commit: the six studies keep their verdicts with both
preconditioners; the final objectives move by at most 2.7 %. Table in `comparison.md`.

Baseline: outcomes of CI run 51356379364 in `se/baseline/` (306 fast, 19 slow), tag
`v0.3.0-tolerance-baseline`.
