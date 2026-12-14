# 0008: Tasks

- [x] `tecton.estimate`; `estimate_study` in the study-file module
- [x] `tecton run` prints the estimate and refuses when it exceeds the device; `--no-estimate`, `--force`
- [x] `tecton check --estimate`
- [x] Requirement TEC-OPS-001, spec, ICD-003
- [x] Test
- [x] CI green, no regression against the baseline
- [x] Status set to accepted

## Evidence

CI run 49340981109 on commit 6d5e2a6, 2026-12-14: lint, type check, fast tests (283 passed), slow
tests and the requirements verification matrix passed; no regression against the baseline. The
estimate was exercised by its test on the CI processor, which reports no memory limit; the refusal
was tested with a simulated limit. It has not been run on a GPU.
