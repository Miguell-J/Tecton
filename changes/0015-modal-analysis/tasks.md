# 0015: Tasks

- [x] Decision recorded in DR-0007, section 7
- [x] Requirements TEC-VIB-001 to 008; scenarios in `specs/vibration/spec.md`
- [x] Mass law, eigenvalue solver, module
- [x] Tests listed in `design.md`
- [x] Selected tests green on the work branch
- [x] CI green, no regression against the baseline, verification matrix without gaps
- [x] Iterations, residuals and void share along the SIMP continuation measured with the engine
- [x] Assessment corrected after the measurement: leftover material denser than 0.1
- [x] Status set to accepted

## Evidence

Selected tests on the branch: runs 51355570869 (72 passed), 51356641095 (76 passed, with the solver
tests) and 51359933565 (39 passed, with the corrected assessment).

Measurement with the engine, run 51359960702, table in `evidence/modal.md`:

- With the multigrid cycle, 24 iterations at 32 x 16 cells and 30 to 50 at 256 x 128; 21 to 25 in 3D from
  12 x 4 x 4 to 48 x 16 x 16. Growth is slow, not zero.
- With the diagonal preconditioner, 183 to 219 iterations at 32 x 16; from 64 x 32 on, 300 iterations are not
  enough and the analysis is reported as lost. A grid the multigrid cannot coarsen has this limit.
- Largest residual 1e-7 and orthogonality 1e-13 or better in every accepted analysis.
- Cleared void: no false mode for p from 1 to 3. Leftover material from 3 % up in the triangle: the first
  mode is false, as DR-0007 foresaw, and every such result is now marked as not valid.
- The first measurement (`evidence/modal-first-run.md`) marked the triangle with 12 % left as valid. That
  was wrong and led to the second check; see `design.md`.

CI run 51361281340 on commit 8a3d107: lint and type check; 350 fast tests (44 new) and 19 slow passed; no
regression against the baseline (306 and 19). Verification matrix: 60 requirements, 59 hold, 1 recorded
deviation (TEC-ADJ-004).
