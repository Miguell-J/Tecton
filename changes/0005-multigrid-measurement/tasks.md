# 0005: Tasks

- [x] `tools/mg_prototype.py` with self-test
- [x] `tools/measure_multigrid.py`
- [x] Workflow `Measurements` takes the measurement as an input
- [x] Run at the reduced and the full preset
- [x] Results into DR-0004, section 5.1, with the tables stored as evidence next to the record
- [x] Roadmap updated
- [ ] The PDF of DR-0004 has not been built since the record was written (left to the owner)

## Evidence

Self-test of the prototype on the development machine, 2026-12-08 (synthetic truss-like design,
NumPy and SciPy only): both cycles symmetric to 1e-15 and positive on a random vector; the two
coarse operators equal to 3e-16 for uniform material; no breakdown.

Measurement: workflow `Measurements`, run 48116049579 on commit 4cea9ca, 2026-12-08, both presets
succeeded. The prototype's matrix and the engine's operator agree to 2e-16; with the diagonal
preconditioner the engine and the prototype count the same iterations. Reports stored in
`se/decisions/math/C-solvers/C2-preconditioning/evidence/`. An earlier run (48113991645, commit
ab2acb9) lacked the sharper-interface variant and gave a mean of 1 323 instead of 1 327
iterations for the diagonal preconditioner: the study is not bit-reproducible across runners.
