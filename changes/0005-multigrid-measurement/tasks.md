# 0005: Tasks

- [x] `tools/mg_prototype.py` with self-test
- [x] `tools/measure_multigrid.py`
- [x] Workflow `Measurements` takes the measurement as an input
- [ ] Run at the reduced and the full preset
- [ ] Results into DR-0004, section 5, with the tables stored as evidence next to the record
- [ ] Roadmap updated

## Evidence

Self-test of the prototype on the development machine, 2026-12-08 (synthetic truss-like design,
NumPy and SciPy only): both cycles symmetric to 1e-15 and positive on a random vector; the two
coarse operators equal to 3e-16 for uniform material; no breakdown.
