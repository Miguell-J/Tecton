# 0007: Tasks

- [x] Decision recorded in DR-0004, section 7
- [x] `multigrid="auto"` as default in `LinearElasticity` and `Diffusion`
- [x] `--preconditioner` in the examples; `auto` in the study file
- [x] Requirement TEC-PRE-001 reworded; spec; ICD-003; deviation noted in TEC-ADJ-004
- [x] CI green; every test that fails with the new default examined
- [x] Example studies run with both preconditioners and compared
- [x] New baseline recorded and tagged
- [x] Status set to accepted

## Evidence

- [CI 48338627164](https://github.com/Miguell-J/Tecton/actions/runs/48338627164) passed
  lint and type checks, both test suites, and the requirements verification matrix at
  `58e1e2c`. The CI outcomes and dependency versions are recorded in `se/baseline/`.
- [Validation 48335678495](https://github.com/Miguell-J/Tecton/actions/runs/48335678495)
  produced all 12 summaries at `1fc0d13`. The subsequent code change at `58e1e2c`
  types the study-file preconditioner mapping and preserves the three valid mappings.
  The validation workflow runs the example scripts directly.
- [Study comparison](comparison.md) records the verdicts, acceptance criteria, timing,
  and numerical differences. Every verdict and every acceptance criterion agreed.
- Baseline tag: `v0.3.0-multigrid-baseline`.
