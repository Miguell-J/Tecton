# Solver tolerance measurement, MBB (elasticity) study, preset `quick`

Grid (60, 20), 24 outer iterations of 30 steps, seed 0, preconditioner multigrid, at most 5000 iterations per solve. 25 designs sampled. Wall time 34 s.

Errors are relative to the evaluation with the tightest tolerance that converged on the same
design. The gradient is the adjoint gradient of the compliance with respect to the density,
so its error includes that of the adjoint solve, made with the same tolerance.

| Relative tolerance | Mean iterations | Forward solve failed | Gradient not finite | Objective error, largest | Gradient error, median | Gradient error, largest |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-04 | 16 | 0 | 0 | 1.9e-10 | 1.2e-05 | 1.7e-05 |
| 1e-06 | 23 | 0 | 0 | 4.6e-13 | 1.0e-07 | 1.9e-07 |
| 1e-08 | 29 | 0 | 0 | 4.6e-13 | 7.7e-10 | 1.6e-09 |
| 1e-10 (today) | 35 | 0 | 0 | 4.6e-13 | 9.9e-12 | 2.0e-11 |
| 1e-12 | 41 | 0 | 0 | 0.0e+00 | 0.0e+00 | 0.0e+00 |

## The rounding floor

Residual reached, relative to the right-hand side, when the solver is asked for a tolerance it cannot meet and stopped after 1500 iterations: smallest 4.9e-13, median 6.8e-13, largest 7.8e-13. Today's tolerance is 1e-10: the margin between it and the worst floor is a factor 128.

With the diagonal preconditioner, stopped after 8000 iterations: smallest 1.9e-12, median 3.8e-12, largest 5.1e-12; margin to today's tolerance, a factor 19.5.

## Iterations along the optimisation

| Outer | p | Floor | Floor, diagonal | 1e-04 | 1e-06 | 1e-08 | 1e-10 | 1e-12 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 5.4e-13 | 1.9e-12 | 11 | 15 | 19 | 23 | 28 |
| 1 | 1.25 | 5.5e-13 | 2.6e-12 | 11 | 15 | 19 | 23 | 28 |
| 2 | 1.50 | 5.7e-13 | 4.0e-12 | 12 | 17 | 21 | 26 | 32 |
| 3 | 1.75 | 5.3e-13 | 2.3e-12 | 13 | 17 | 23 | 28 | 33 |
| 4 | 2.00 | 4.9e-13 | 3.9e-12 | 13 | 18 | 23 | 29 | 34 |
| 5 | 2.25 | 5.9e-13 | 3.6e-12 | 14 | 19 | 25 | 29 | 35 |
| 6 | 2.50 | 6.8e-13 | 3.7e-12 | 16 | 22 | 28 | 34 | 40 |
| 7 | 2.75 | 6.1e-13 | 3.8e-12 | 19 | 27 | 34 | 40 | 48 |
| 8 | 3.00 | 7.3e-13 | 4.2e-12 | 21 | 28 | 36 | 42 | 49 |
| 9 | 3.00 | 6.0e-13 | 5.1e-12 | 20 | 26 | 33 | 40 | 47 |
| 10 | 3.00 | 7.3e-13 | 4.8e-12 | 17 | 24 | 30 | 36 | 43 |
| 11 | 3.00 | 7.5e-13 | 3.9e-12 | 17 | 24 | 31 | 37 | 44 |
| 12 | 3.00 | 7.6e-13 | 4.0e-12 | 18 | 25 | 31 | 37 | 44 |
| 13 | 3.00 | 6.8e-13 | 4.2e-12 | 18 | 25 | 31 | 37 | 44 |
| 14 | 3.00 | 7.1e-13 | 2.7e-12 | 18 | 25 | 31 | 37 | 44 |
| 15 | 3.00 | 7.0e-13 | 3.7e-12 | 18 | 25 | 31 | 37 | 44 |
| 16 | 3.00 | 7.4e-13 | 3.1e-12 | 17 | 24 | 31 | 37 | 44 |
| 17 | 3.00 | 6.3e-13 | 4.8e-12 | 17 | 24 | 31 | 37 | 44 |
| 18 | 3.00 | 7.0e-13 | 3.0e-12 | 17 | 24 | 31 | 37 | 44 |
| 19 | 3.00 | 7.8e-13 | 3.8e-12 | 17 | 24 | 31 | 37 | 44 |
| 20 | 3.00 | 7.2e-13 | 2.7e-12 | 17 | 24 | 30 | 37 | 44 |
| 21 | 3.00 | 6.7e-13 | 4.0e-12 | 17 | 24 | 31 | 37 | 44 |
| 22 | 3.00 | 7.7e-13 | 3.7e-12 | 17 | 24 | 31 | 37 | 44 |
| 23 | 3.00 | 7.1e-13 | 4.0e-12 | 17 | 24 | 30 | 37 | 44 |
| 24 | 3.00 | 6.8e-13 | 3.5e-12 | 17 | 24 | 31 | 37 | 44 |
