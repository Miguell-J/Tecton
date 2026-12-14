# Solver tolerance measurement, MBB (elasticity) study, preset `full`

Grid (120, 40), 40 outer iterations of 50 steps, seed 0, preconditioner multigrid, at most 5000 iterations per solve. 41 designs sampled. Wall time 200 s.

Errors are relative to the evaluation with the tightest tolerance that converged on the same
design. The gradient is the adjoint gradient of the compliance with respect to the density,
so its error includes that of the adjoint solve, made with the same tolerance.

| Relative tolerance | Mean iterations | Forward solve failed | Gradient not finite | Objective error, largest | Gradient error, median | Gradient error, largest |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-04 | 26 | 0 | 0 | 6.3e-10 | 1.6e-05 | 2.7e-05 |
| 1e-06 | 36 | 0 | 0 | 9.3e-13 | 1.3e-07 | 2.2e-07 |
| 1e-08 | 44 | 0 | 0 | 6.4e-12 | 1.3e-09 | 2.4e-09 |
| 1e-10 (today) | 53 | 0 | 0 | 9.9e-13 | 2.0e-11 | 2.6e-11 |
| 1e-12 | 66 | 0 | 15 | 0.0e+00 | 0.0e+00 | 0.0e+00 |

## The rounding floor

Residual reached, relative to the right-hand side, when the solver is asked for a tolerance it cannot meet and stopped after 1500 iterations: smallest 9.8e-13, median 1.7e-12, largest 1.9e-12. Today's tolerance is 1e-10: the margin between it and the worst floor is a factor 51.

With the diagonal preconditioner, stopped after 8000 iterations: smallest 4.1e-12, median 1.1e-11, largest 1.5e-11; margin to today's tolerance, a factor 6.9.

## Iterations along the optimisation

| Outer | p | Floor | Floor, diagonal | 1e-04 | 1e-06 | 1e-08 | 1e-10 | 1e-12 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 1.3e-12 | 8.0e-12 | 12 | 16 | 20 | 24 | 30 |
| 1 | 1.25 | 1.4e-12 | 1.1e-11 | 13 | 18 | 22 | 27 | 34 |
| 2 | 1.50 | 1.1e-12 | 4.1e-12 | 13 | 19 | 23 | 28 | 35 |
| 3 | 1.75 | 1.4e-12 | 1.1e-11 | 14 | 20 | 25 | 31 | 38 |
| 4 | 2.00 | 1.3e-12 | 8.6e-12 | 16 | 22 | 28 | 35 | 43 |
| 5 | 2.25 | 1.4e-12 | 9.9e-12 | 23 | 30 | 38 | 44 | 53 |
| 6 | 2.50 | 1.7e-12 | 1.2e-11 | 26 | 35 | 43 | 50 | 62 |
| 7 | 2.75 | 1.8e-12 | 1.1e-11 | 28 | 37 | 46 | 55 | 71 |
| 8 | 3.00 | 1.4e-12 | 9.6e-12 | 30 | 39 | 48 | 57 | 70 |
| 9 | 3.00 | 1.7e-12 | 7.6e-12 | 27 | 38 | 47 | 56 | 68 |
| 10 | 3.00 | 1.1e-12 | 8.2e-12 | 32 | 42 | 51 | 61 | 75 |
| 11 | 3.00 | 1.9e-12 | 1.3e-11 | 31 | 42 | 50 | 61 | 73 |
| 12 | 3.00 | 1.8e-12 | 1.3e-11 | 30 | 41 | 50 | 59 | 72 |
| 13 | 3.00 | 1.7e-12 | 1.2e-11 | 27 | 40 | 49 | 58 | 71 |
| 14 | 3.00 | 1.8e-12 | 1.4e-11 | 27 | 39 | 47 | 57 | 70 |
| 15 | 3.00 | 1.6e-12 | 7.7e-12 | 26 | 38 | 46 | 55 | 71 |
| 16 | 3.00 | 1.3e-12 | 1.3e-11 | 29 | 39 | 48 | 57 | 70 |
| 17 | 3.00 | 1.7e-12 | 1.2e-11 | 30 | 39 | 48 | 57 | 70 |
| 18 | 3.00 | 1.8e-12 | 7.9e-12 | 29 | 38 | 48 | 57 | 70 |
| 19 | 3.00 | 1.8e-12 | 1.3e-11 | 29 | 38 | 47 | 57 | 71 |
| 20 | 3.00 | 1.7e-12 | 1.2e-11 | 30 | 38 | 47 | 57 | 73 |
| 21 | 3.00 | 1.7e-12 | 1.0e-11 | 30 | 38 | 47 | 57 | 72 |
| 22 | 3.00 | 1.7e-12 | 1.3e-11 | 28 | 38 | 47 | 57 | 72 |
| 23 | 3.00 | 1.8e-12 | 7.8e-12 | 29 | 38 | 47 | 57 | 69 |
| 24 | 3.00 | 1.6e-12 | 1.2e-11 | 26 | 38 | 48 | 57 | 72 |
| 25 | 3.00 | 1.8e-12 | 9.2e-12 | 27 | 38 | 47 | 57 | 69 |
| 26 | 3.00 | 1.9e-12 | 8.8e-12 | 29 | 38 | 47 | 56 | 70 |
| 27 | 3.00 | 1.6e-12 | 1.1e-11 | 27 | 39 | 48 | 58 | 73 |
| 28 | 3.00 | 1.6e-12 | 1.0e-11 | 27 | 38 | 47 | 56 | 69 |
| 29 | 3.00 | 1.6e-12 | 5.5e-12 | 27 | 38 | 47 | 56 | 71 |
| 30 | 3.00 | 1.6e-12 | 8.7e-12 | 27 | 38 | 47 | 57 | 69 |
| 31 | 3.00 | 1.7e-12 | 1.2e-11 | 27 | 38 | 47 | 57 | 69 |
| 32 | 3.00 | 1.7e-12 | 1.2e-11 | 26 | 38 | 47 | 56 | 70 |
| 33 | 3.00 | 1.8e-12 | 1.4e-11 | 27 | 38 | 48 | 57 | 70 |
| 34 | 3.00 | 1.8e-12 | 1.3e-11 | 26 | 38 | 47 | 57 | 71 |
| 35 | 3.00 | 9.8e-13 | 7.9e-12 | 27 | 38 | 47 | 56 | 70 |
| 36 | 3.00 | 1.7e-12 | 9.1e-12 | 26 | 38 | 47 | 56 | 72 |
| 37 | 3.00 | 1.8e-12 | 1.0e-11 | 27 | 38 | 47 | 57 | 70 |
| 38 | 3.00 | 1.8e-12 | 1.1e-11 | 27 | 38 | 47 | 57 | 71 |
| 39 | 3.00 | 1.8e-12 | 1.5e-11 | 26 | 38 | 47 | 56 | 68 |
| 40 | 3.00 | 1.8e-12 | 7.8e-12 | 26 | 38 | 47 | 56 | 68 |
