# 0009: Tasks

- [x] `tecton.study.save_summary`; the five example scripts call it
- [x] The smoke test of the examples asserts the new keys
- [x] Requirement TEC-OPS-002; ICD-002
- [ ] CI green, no regression against the baseline
- [ ] Status set to accepted

## Evidence

Not read yet. The CI runs of commits 582058c and 9a1725e were cancelled by later pushes while their
fast tests were still running; lint, type check and slow tests had passed in both. Read the CI run
of the latest commit on `main`.

No `design.md`: the change is one function and five call sites, described in the proposal.
