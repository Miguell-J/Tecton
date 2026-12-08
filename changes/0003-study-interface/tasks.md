# 0003: Tasks

## Slice A

- [x] Move the study assembly to `src/tecton/study.py`, unedited
- [x] `examples/common.py` sets up the script environment and re-exports the names
- [x] CI green, no regression against the baseline

## Slice B (after G2)

- [ ] `tecton.manifest`; manifest and format version in every summary
- [ ] Update ICD-002

## Slice C (after G2)

- [ ] Requirements and spec for the study file and the command line; ICD-003
- [ ] Schema and loader; reference scales by DR-0003, alternative B
- [ ] `tecton run`, `tecton check`
- [ ] Study files for the accepted validation cases, with equivalence tests

## Evidence

Slice A: CI run 48092109428 on commit f820a59, 2026-12-08. Lint, type check, fast and slow tests and
the requirements verification matrix passed; no regression against `v0.1.0-baseline`. A first
push (5a9544f) failed the type check on the annotation of one constant, corrected in f820a59.
