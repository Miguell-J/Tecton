# 0009: Tasks

- [x] `tecton.study.save_summary`; the five example scripts call it
- [x] The smoke test of the examples asserts the new keys
- [x] Requirement TEC-OPS-002; ICD-002
- [x] CI green, no regression against the baseline
- [x] Status set to accepted

## Evidence

CI run 49402734283 on commit 4c4800e, 2026-12-14: lint, type check, fast and slow tests and the
requirements verification matrix passed. The smoke test of the five examples asserts the new keys.
The CI runs of the two earlier commits were cancelled by later pushes before finishing.

No `design.md`: the change is one function and five call sites, described in the proposal.
