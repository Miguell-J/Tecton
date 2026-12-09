# 0007: Tasks

- [x] Decision recorded in DR-0004, section 7
- [x] `multigrid="auto"` as default in `LinearElasticity` and `Diffusion`
- [x] `--preconditioner` in the examples; `auto` in the study file
- [x] Requirement TEC-PRE-001 reworded; spec; ICD-003; deviation noted in TEC-ADJ-004
- [ ] CI green; every test that fails with the new default examined
- [ ] Example studies run with both preconditioners and compared
- [ ] New baseline recorded and tagged
- [ ] Status set to accepted

## Evidence

State when work stopped on 2026-12-09, at the owner's request. Nothing below is complete.

- Commit 1fc0d13 (the default change): CI run 48335659002. Slow tests passed (19). Type check
  failed on one line of `studyfile.py`, corrected in the next commit. The fast tests had not
  finished and their result was not read; the next push cancels that run, so read the CI run of
  the latest commit instead.
- Workflow `Validation`, run 48335678495, started on commit 1fc0d13: twelve jobs (six studies, each
  with `auto` and with `diagonal`) were in progress. Not read. To compare:
  `gh run download 48335678495 -D artefacts` then `python tools/compare_validation.py artefacts`.
- No new baseline has been recorded or tagged. `se/baseline/` still describes `v0.1.0-baseline`.
