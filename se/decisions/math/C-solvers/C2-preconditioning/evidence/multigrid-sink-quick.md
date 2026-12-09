# Multigrid measurement, thermal sink (diffusion) study, preset `quick`

24 outer iterations of 30 steps, seed 0, relative tolerance 1e-10. 25 designs sampled, one at the start of each outer iteration and the final one. Wall time 25 s.

Every row is conjugate gradients from a zero start on the same linear system; only the
preconditioner changes. Work is counted in applications of the fine operator: one per
iteration, plus those inside a multigrid cycle weighted by the size of each level.
Transfers between levels and the exact solve on the coarsest level are not counted.
Coarsening stops at the last level on which the supports still hold the problem.

## Study grid, 40 x 40 cells, 1676 unknowns, 3 levels

| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diagonal (today) | 204 | 216 | 204 | 1.000 | 0 |
| B, rediscretised, 1+1 sweeps | 20 | 22 | 70 | 0.341 | 0 |
| B, rediscretised, 2+2 sweeps | 17 | 19 | 101 | 0.493 | 0 |
| C, Galerkin, 1+1 sweeps | 17 | 19 | 59 | 0.289 | 0 |
| C, Galerkin, 2+2 sweeps | 14 | 16 | 87 | 0.424 | 0 |

## The same designs on a grid twice as fine, 80 x 80 cells, 6552 unknowns, 4 levels

The density is the same field sampled on the finer grid, with the interface width of the
study. A study run at this resolution would have a sharper interface.

| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diagonal (today) | 410 | 434 | 410 | 1.000 | 0 |
| B, rediscretised, 1+1 sweeps | 20 | 23 | 74 | 0.181 | 0 |
| B, rediscretised, 2+2 sweeps | 17 | 19 | 107 | 0.262 | 0 |
| C, Galerkin, 1+1 sweeps | 17 | 19 | 63 | 0.153 | 0 |
| C, Galerkin, 2+2 sweeps | 15 | 17 | 94 | 0.229 | 0 |

## The finer grid again, with the interface width halved

The interface width is halved together with the cell size, so it stays the same number of
cells wide as in the study. This is the closer stand-in for a study run at the finer
resolution; the shapes are still those found at the coarser one.

| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diagonal (today) | 398 | 419 | 398 | 1.000 | 0 |
| B, rediscretised, 1+1 sweeps | 22 | 24 | 80 | 0.201 | 0 |
| B, rediscretised, 2+2 sweeps | 18 | 20 | 115 | 0.290 | 0 |
| C, Galerkin, 1+1 sweeps | 19 | 21 | 70 | 0.175 | 0 |
| C, Galerkin, 2+2 sweeps | 16 | 17 | 100 | 0.252 | 0 |

## Checks

- The prototype's matrix and the engine's matrix-free operator agree to 1.8e-16 (relative, on random vectors, every system).
- Diagonal preconditioner, engine against prototype, on the study grid: mean 204 against 204 iterations. All engine solves converged: True.
- Largest true relative residual of any solve: 1.0e-10.
- Largest eigenvalue of D^-1 A seen on any level, by cycle: B1 1.50, B2 1.50, C1 1.76, C2 1.76. The damping is set to 1.333 / (1.05 x this value) on each level.

## Iterations along the optimisation, study grid

| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.00 | 181 | 11 | 9 | 10 | 8 |
| 1 | 1.25 | 2.55 | 182 | 12 | 10 | 11 | 9 |
| 2 | 1.50 | 2.17 | 172 | 12 | 11 | 11 | 10 |
| 3 | 1.75 | 1.84 | 165 | 13 | 12 | 12 | 10 |
| 4 | 2.00 | 1.57 | 171 | 16 | 14 | 14 | 12 |
| 5 | 2.25 | 1.33 | 184 | 18 | 15 | 16 | 13 |
| 6 | 2.50 | 1.13 | 197 | 19 | 16 | 16 | 14 |
| 7 | 2.75 | 1.00 | 202 | 21 | 17 | 18 | 15 |
| 8 | 3.00 | 1.00 | 210 | 22 | 18 | 18 | 15 |
| 9 | 3.00 | 1.00 | 212 | 22 | 19 | 19 | 16 |
| 10 | 3.00 | 1.00 | 214 | 22 | 18 | 18 | 16 |
| 11 | 3.00 | 1.00 | 216 | 22 | 19 | 19 | 16 |
| 12 | 3.00 | 1.00 | 214 | 22 | 19 | 18 | 16 |
| 13 | 3.00 | 1.00 | 215 | 22 | 19 | 19 | 15 |
| 14 | 3.00 | 1.00 | 214 | 22 | 18 | 18 | 16 |
| 15 | 3.00 | 1.00 | 216 | 22 | 19 | 19 | 16 |
| 16 | 3.00 | 1.00 | 215 | 22 | 18 | 19 | 16 |
| 17 | 3.00 | 1.00 | 215 | 22 | 18 | 19 | 16 |
| 18 | 3.00 | 1.00 | 214 | 22 | 18 | 18 | 16 |
| 19 | 3.00 | 1.00 | 214 | 22 | 18 | 18 | 16 |
| 20 | 3.00 | 1.00 | 215 | 22 | 18 | 18 | 16 |
| 21 | 3.00 | 1.00 | 215 | 22 | 18 | 18 | 15 |
| 22 | 3.00 | 1.00 | 216 | 22 | 19 | 18 | 16 |
| 23 | 3.00 | 1.00 | 215 | 22 | 19 | 18 | 16 |
| 24 | 3.00 | 1.00 | 216 | 22 | 19 | 18 | 16 |

## Iterations along the optimisation, refined grid

| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.00 | 364 | 12 | 9 | 11 | 9 |
| 1 | 1.25 | 2.55 | 371 | 12 | 10 | 11 | 10 |
| 2 | 1.50 | 2.17 | 348 | 13 | 11 | 12 | 10 |
| 3 | 1.75 | 1.84 | 335 | 14 | 12 | 13 | 11 |
| 4 | 2.00 | 1.57 | 346 | 16 | 14 | 14 | 12 |
| 5 | 2.25 | 1.33 | 366 | 18 | 16 | 16 | 14 |
| 6 | 2.50 | 1.13 | 396 | 20 | 17 | 17 | 15 |
| 7 | 2.75 | 1.00 | 407 | 21 | 18 | 18 | 16 |
| 8 | 3.00 | 1.00 | 420 | 22 | 18 | 19 | 16 |
| 9 | 3.00 | 1.00 | 427 | 22 | 19 | 19 | 16 |
| 10 | 3.00 | 1.00 | 429 | 22 | 19 | 18 | 16 |
| 11 | 3.00 | 1.00 | 432 | 23 | 19 | 19 | 17 |
| 12 | 3.00 | 1.00 | 428 | 22 | 19 | 18 | 16 |
| 13 | 3.00 | 1.00 | 430 | 23 | 19 | 19 | 16 |
| 14 | 3.00 | 1.00 | 429 | 22 | 19 | 18 | 17 |
| 15 | 3.00 | 1.00 | 434 | 23 | 19 | 19 | 17 |
| 16 | 3.00 | 1.00 | 428 | 22 | 19 | 18 | 17 |
| 17 | 3.00 | 1.00 | 432 | 23 | 19 | 19 | 17 |
| 18 | 3.00 | 1.00 | 431 | 22 | 19 | 19 | 16 |
| 19 | 3.00 | 1.00 | 431 | 23 | 19 | 19 | 16 |
| 20 | 3.00 | 1.00 | 431 | 23 | 19 | 19 | 16 |
| 21 | 3.00 | 1.00 | 431 | 23 | 19 | 19 | 16 |
| 22 | 3.00 | 1.00 | 434 | 23 | 19 | 19 | 16 |
| 23 | 3.00 | 1.00 | 433 | 23 | 19 | 19 | 16 |
| 24 | 3.00 | 1.00 | 433 | 23 | 19 | 19 | 16 |

## Iterations along the optimisation, refined grid with the interface width halved

| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.00 | 377 | 12 | 10 | 11 | 9 |
| 1 | 1.25 | 2.55 | 419 | 17 | 14 | 15 | 13 |
| 2 | 1.50 | 2.17 | 365 | 17 | 14 | 16 | 13 |
| 3 | 1.75 | 1.84 | 356 | 18 | 16 | 17 | 15 |
| 4 | 2.00 | 1.57 | 354 | 19 | 16 | 16 | 14 |
| 5 | 2.25 | 1.33 | 355 | 21 | 17 | 19 | 15 |
| 6 | 2.50 | 1.13 | 386 | 22 | 18 | 19 | 16 |
| 7 | 2.75 | 1.00 | 386 | 23 | 19 | 20 | 16 |
| 8 | 3.00 | 1.00 | 403 | 23 | 19 | 20 | 17 |
| 9 | 3.00 | 1.00 | 407 | 23 | 19 | 20 | 17 |
| 10 | 3.00 | 1.00 | 408 | 23 | 20 | 20 | 17 |
| 11 | 3.00 | 1.00 | 413 | 23 | 20 | 20 | 17 |
| 12 | 3.00 | 1.00 | 408 | 23 | 19 | 20 | 17 |
| 13 | 3.00 | 1.00 | 411 | 24 | 20 | 20 | 17 |
| 14 | 3.00 | 1.00 | 404 | 23 | 20 | 20 | 17 |
| 15 | 3.00 | 1.00 | 409 | 24 | 20 | 20 | 17 |
| 16 | 3.00 | 1.00 | 409 | 24 | 20 | 20 | 17 |
| 17 | 3.00 | 1.00 | 409 | 24 | 20 | 20 | 17 |
| 18 | 3.00 | 1.00 | 409 | 24 | 20 | 21 | 17 |
| 19 | 3.00 | 1.00 | 410 | 24 | 20 | 20 | 17 |
| 20 | 3.00 | 1.00 | 407 | 24 | 20 | 21 | 17 |
| 21 | 3.00 | 1.00 | 410 | 24 | 20 | 21 | 17 |
| 22 | 3.00 | 1.00 | 412 | 24 | 20 | 21 | 17 |
| 23 | 3.00 | 1.00 | 411 | 24 | 20 | 21 | 17 |
| 24 | 3.00 | 1.00 | 411 | 24 | 20 | 21 | 17 |
