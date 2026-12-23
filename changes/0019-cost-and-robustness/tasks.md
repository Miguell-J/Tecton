# 0019: Tasks

- [x] Tools; workflow options `robustness`, `vibration-cost`, `warm-start`
- [x] Group `vibracao` in the Colab notebook
- [x] Measurements on the CI processor in `evidence/`; results added to DR-0002 and DR-0004, section 9
- [ ] Measurements on a GPU: run by the owner
- [x] CI green, no regression
- [x] Status set to accepted

## Evidence

All on the processor of the CI service, in double precision. Nothing here says anything about a GPU.

**Cost** ([`evidence/vibration-cost.md`](evidence/vibration-cost.md), run 51370055736). On the largest grids measured
there, 256 x 128 and 48 x 16 x 16 cells:

| Analysis, value and gradient | Run time over the static one | Temporaries over the static one |
| :--- | :--- | :--- |
| Harmonic, one frequency | 2.6 and 2.8 times | 1.4 and 1.3 times |
| Modal, four or five modes | 6.6 and 11.5 times | 12 and 13 times |

- Iterations do not grow with the grid: 51 to 54 static, 105 to 108 harmonic, 52 to 61 modal in 2D.
- The modal analysis takes about 10 s to compile; it is paid once per grid.
- Its memory, 260 MB at 48 x 16 x 16, grows with the number of cells: about 4.7 GB at 96 x 48 x 48. That is an
  extrapolation, not a measurement; the GPU task measures it.

**Reduced model against full solves** (same file). Each frequency costs 250 to 300 times less, but the modal
analysis and the basis come first. Counting them, the reduced model takes less time from 6 to 11 frequencies
on. In that measurement 42 to 47 % of the range up to the last mode had an error bound within 1 % and lay
away from resonances: for the rest the reduced curve is fast and not good enough.

**Robustness of the multigrid** ([`evidence/robustness.md`](evidence/robustness.md), run 51370036872). No solve lost in 72
cases. Contrast below 1e-4 hardly matters; members one cell wide do: up to 309 iterations.

**Warm start** ([quick](evidence/warm-start-quick-multigrid.md), [full](evidence/warm-start-full-multigrid.md), run 51370071630).
15 to 20 % fewer iterations of the forward solve, 4.6 % of the time of a step. The implementer reads this as no
evidence of a relevant gain in total time, the owner's criterion, and changes nothing.

**Multigrid against diagonal** ([`evidence/solver-time.md`](evidence/solver-time.md), run 51373052900), with compilation and memory now
apart: 2.3 to 8.3 times faster per evaluation; up to 50 % more memory; 1 to 2 s more to compile.

CI run 51377310968 on commit dbc4b0d: lint and type check; 370 fast and 24 slow tests passed; no regression against
the baseline. Verification matrix: 66 requirements, 65 hold, 1 recorded deviation (TEC-ADJ-004).
