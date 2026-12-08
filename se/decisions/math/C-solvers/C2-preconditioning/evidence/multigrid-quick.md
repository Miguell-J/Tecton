# Multigrid measurement, MBB study, preset `quick`

24 outer iterations of 30 steps, seed 0, relative tolerance 1e-10. 25 designs sampled, one at the start of each outer iteration and the final one. Wall time 58 s.

Every row is conjugate gradients from a zero start on the same linear system; only the
preconditioner changes. Work is counted in applications of the fine operator: one per
iteration, plus those inside a multigrid cycle weighted by the size of each level.
Transfers between levels and the exact solve on the coarsest level are not counted.

## Study grid, 60 x 20 cells, 2540 unknowns, 3 levels

| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diagonal (today) | 557 | 616 | 557 | 1.000 | 0 |
| B, rediscretised, 1+1 sweeps | 32 | 39 | 112 | 0.202 | 0 |
| B, rediscretised, 2+2 sweeps | 26 | 33 | 159 | 0.286 | 0 |
| C, Galerkin, 1+1 sweeps | 26 | 32 | 93 | 0.166 | 0 |
| C, Galerkin, 2+2 sweeps | 22 | 27 | 131 | 0.235 | 0 |

## The same designs on a grid twice as fine, 120 x 40 cells, 9880 unknowns, 4 levels

The density is the same field sampled on the finer grid, with the interface width of the
study. A study run at this resolution would have a sharper interface.

| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diagonal (today) | 1115 | 1233 | 1115 | 1.000 | 0 |
| B, rediscretised, 1+1 sweeps | 33 | 40 | 120 | 0.107 | 0 |
| B, rediscretised, 2+2 sweeps | 27 | 34 | 170 | 0.152 | 0 |
| C, Galerkin, 1+1 sweeps | 28 | 33 | 101 | 0.091 | 0 |
| C, Galerkin, 2+2 sweeps | 23 | 27 | 141 | 0.127 | 0 |

## The finer grid again, with the interface width halved

The interface width is halved together with the cell size, so it stays the same number of
cells wide as in the study. This is the closer stand-in for a study run at the finer
resolution; the shapes are still those found at the coarser one.

| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diagonal (today) | 1176 | 1337 | 1176 | 1.000 | 0 |
| B, rediscretised, 1+1 sweeps | 38 | 51 | 136 | 0.116 | 0 |
| B, rediscretised, 2+2 sweeps | 31 | 42 | 196 | 0.167 | 0 |
| C, Galerkin, 1+1 sweeps | 31 | 43 | 114 | 0.097 | 0 |
| C, Galerkin, 2+2 sweeps | 26 | 36 | 163 | 0.138 | 0 |

## Checks

- The prototype's matrix and the engine's matrix-free operator agree to 2.1e-16 (relative, on random vectors).
- Diagonal preconditioner, engine against prototype, on the study grid: mean 557 against 557 iterations. All engine solves converged: True.
- Largest true relative residual of any solve: 1.0e-10.
- Largest eigenvalue of D^-1 A seen on any level, by cycle: B1 2.69, B2 2.69, C1 2.64, C2 2.64. The damping is set to 1.333 / (1.05 x this value) on each level.

## Iterations along the optimisation, study grid

| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.00 | 408 | 21 | 15 | 20 | 15 |
| 1 | 1.25 | 2.55 | 410 | 21 | 15 | 20 | 15 |
| 2 | 1.50 | 2.17 | 432 | 24 | 18 | 23 | 17 |
| 3 | 1.75 | 1.84 | 474 | 26 | 19 | 23 | 18 |
| 4 | 2.00 | 1.57 | 498 | 27 | 20 | 24 | 18 |
| 5 | 2.25 | 1.33 | 518 | 27 | 21 | 24 | 19 |
| 6 | 2.50 | 1.13 | 559 | 31 | 25 | 27 | 21 |
| 7 | 2.75 | 1.00 | 605 | 37 | 31 | 32 | 26 |
| 8 | 3.00 | 1.00 | 616 | 39 | 33 | 32 | 27 |
| 9 | 3.00 | 1.00 | 606 | 37 | 31 | 30 | 25 |
| 10 | 3.00 | 1.00 | 585 | 34 | 29 | 27 | 22 |
| 11 | 3.00 | 1.00 | 585 | 34 | 28 | 27 | 23 |
| 12 | 3.00 | 1.00 | 586 | 34 | 29 | 27 | 23 |
| 13 | 3.00 | 1.00 | 588 | 35 | 29 | 27 | 23 |
| 14 | 3.00 | 1.00 | 585 | 34 | 29 | 27 | 23 |
| 15 | 3.00 | 1.00 | 585 | 34 | 29 | 27 | 23 |
| 16 | 3.00 | 1.00 | 587 | 34 | 29 | 27 | 23 |
| 17 | 3.00 | 1.00 | 588 | 34 | 29 | 27 | 23 |
| 18 | 3.00 | 1.00 | 587 | 34 | 29 | 27 | 23 |
| 19 | 3.00 | 1.00 | 584 | 34 | 29 | 27 | 23 |
| 20 | 3.00 | 1.00 | 584 | 34 | 29 | 27 | 22 |
| 21 | 3.00 | 1.00 | 587 | 34 | 29 | 27 | 23 |
| 22 | 3.00 | 1.00 | 587 | 34 | 29 | 27 | 23 |
| 23 | 3.00 | 1.00 | 587 | 34 | 29 | 27 | 23 |
| 24 | 3.00 | 1.00 | 587 | 34 | 29 | 27 | 23 |

## Iterations along the optimisation, refined grid

| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.00 | 806 | 21 | 15 | 21 | 15 |
| 1 | 1.25 | 2.55 | 819 | 21 | 15 | 21 | 15 |
| 2 | 1.50 | 2.17 | 870 | 25 | 18 | 24 | 17 |
| 3 | 1.75 | 1.84 | 940 | 26 | 20 | 24 | 18 |
| 4 | 2.00 | 1.57 | 1001 | 28 | 21 | 25 | 20 |
| 5 | 2.25 | 1.33 | 1042 | 28 | 22 | 26 | 20 |
| 6 | 2.50 | 1.13 | 1126 | 32 | 26 | 28 | 22 |
| 7 | 2.75 | 1.00 | 1220 | 39 | 32 | 32 | 27 |
| 8 | 3.00 | 1.00 | 1233 | 40 | 34 | 33 | 27 |
| 9 | 3.00 | 1.00 | 1210 | 38 | 32 | 31 | 25 |
| 10 | 3.00 | 1.00 | 1173 | 35 | 29 | 28 | 23 |
| 11 | 3.00 | 1.00 | 1176 | 35 | 30 | 28 | 23 |
| 12 | 3.00 | 1.00 | 1174 | 36 | 30 | 29 | 24 |
| 13 | 3.00 | 1.00 | 1174 | 36 | 30 | 29 | 24 |
| 14 | 3.00 | 1.00 | 1174 | 35 | 30 | 29 | 24 |
| 15 | 3.00 | 1.00 | 1168 | 35 | 30 | 29 | 24 |
| 16 | 3.00 | 1.00 | 1175 | 35 | 30 | 29 | 24 |
| 17 | 3.00 | 1.00 | 1174 | 35 | 29 | 29 | 24 |
| 18 | 3.00 | 1.00 | 1175 | 35 | 29 | 29 | 24 |
| 19 | 3.00 | 1.00 | 1173 | 35 | 29 | 29 | 24 |
| 20 | 3.00 | 1.00 | 1174 | 35 | 29 | 29 | 24 |
| 21 | 3.00 | 1.00 | 1176 | 35 | 30 | 29 | 24 |
| 22 | 3.00 | 1.00 | 1174 | 35 | 29 | 29 | 24 |
| 23 | 3.00 | 1.00 | 1174 | 35 | 30 | 29 | 24 |
| 24 | 3.00 | 1.00 | 1175 | 35 | 30 | 29 | 24 |

## Iterations along the optimisation, refined grid with the interface width halved

| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.00 | 836 | 23 | 16 | 22 | 16 |
| 1 | 1.25 | 2.55 | 853 | 24 | 18 | 23 | 17 |
| 2 | 1.50 | 2.17 | 1036 | 34 | 26 | 31 | 24 |
| 3 | 1.75 | 1.84 | 1077 | 33 | 26 | 29 | 23 |
| 4 | 2.00 | 1.57 | 1115 | 34 | 27 | 29 | 23 |
| 5 | 2.25 | 1.33 | 1213 | 38 | 32 | 33 | 28 |
| 6 | 2.50 | 1.13 | 1300 | 46 | 38 | 39 | 32 |
| 7 | 2.75 | 1.00 | 1337 | 51 | 42 | 43 | 36 |
| 8 | 3.00 | 1.00 | 1287 | 50 | 41 | 42 | 33 |
| 9 | 3.00 | 1.00 | 1242 | 41 | 34 | 33 | 28 |
| 10 | 3.00 | 1.00 | 1202 | 37 | 32 | 30 | 26 |
| 11 | 3.00 | 1.00 | 1206 | 37 | 33 | 30 | 26 |
| 12 | 3.00 | 1.00 | 1208 | 38 | 32 | 31 | 26 |
| 13 | 3.00 | 1.00 | 1209 | 39 | 33 | 31 | 26 |
| 14 | 3.00 | 1.00 | 1208 | 38 | 32 | 31 | 26 |
| 15 | 3.00 | 1.00 | 1207 | 38 | 32 | 31 | 26 |
| 16 | 3.00 | 1.00 | 1203 | 38 | 32 | 31 | 26 |
| 17 | 3.00 | 1.00 | 1206 | 37 | 32 | 31 | 26 |
| 18 | 3.00 | 1.00 | 1206 | 38 | 32 | 31 | 26 |
| 19 | 3.00 | 1.00 | 1206 | 38 | 32 | 31 | 26 |
| 20 | 3.00 | 1.00 | 1208 | 37 | 32 | 31 | 26 |
| 21 | 3.00 | 1.00 | 1206 | 38 | 32 | 31 | 26 |
| 22 | 3.00 | 1.00 | 1208 | 38 | 32 | 31 | 26 |
| 23 | 3.00 | 1.00 | 1206 | 37 | 32 | 31 | 26 |
| 24 | 3.00 | 1.00 | 1207 | 38 | 32 | 31 | 26 |
