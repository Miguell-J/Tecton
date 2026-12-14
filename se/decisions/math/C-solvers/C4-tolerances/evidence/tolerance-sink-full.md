# Solver tolerance measurement, thermal sink (diffusion) study, preset `full`

Grid (80, 80), 40 outer iterations of 50 steps, seed 0, preconditioner multigrid, at most 2000 iterations per solve. 41 designs sampled. Wall time 169 s.

Errors are relative to the evaluation with the tightest tolerance that converged on the same
design. The gradient is the adjoint gradient of the compliance with respect to the density,
so its error includes that of the adjoint solve, made with the same tolerance.

| Relative tolerance | Mean iterations | Forward solve failed | Gradient not finite | Objective error, largest | Gradient error, median | Gradient error, largest |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-04 | 13 | 0 | 0 | 5.1e-12 | 2.2e-06 | 4.7e-06 |
| 1e-06 | 19 | 0 | 0 | 8.1e-13 | 1.2e-08 | 5.1e-08 |
| 1e-08 | 22 | 0 | 0 | 2.2e-12 | 1.5e-10 | 2.9e-10 |
| 1e-10 (today) | 26 | 0 | 0 | 6.3e-13 | 2.1e-12 | 3.9e-12 |
| 1e-12 | 80 | 0 | 1 | 0.0e+00 | 0.0e+00 | 0.0e+00 |

## The rounding floor

Residual reached, relative to the right-hand side, when the solver is asked for a tolerance it cannot meet and stopped after 1500 iterations: smallest 3.4e-13, median 7.1e-13, largest 1.3e-12. Today's tolerance is 1e-10: the margin between it and the worst floor is a factor 79.

With the diagonal preconditioner, stopped after 8000 iterations: smallest 2.7e-13, median 2.3e-12, largest 5.5e-12; margin to today's tolerance, a factor 18.0.

## Iterations along the optimisation

| Outer | p | Floor | Floor, diagonal | 1e-04 | 1e-06 | 1e-08 | 1e-10 | 1e-12 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 1.3e-12 | 5.5e-12 | 7 | 8 | 10 | 12 | 2000 |
| 1 | 1.25 | 3.4e-13 | 3.5e-13 | 7 | 9 | 12 | 13 | 16 |
| 2 | 1.50 | 3.9e-13 | 2.7e-13 | 8 | 11 | 14 | 16 | 19 |
| 3 | 1.75 | 4.2e-13 | 7.9e-13 | 11 | 13 | 16 | 19 | 22 |
| 4 | 2.00 | 5.1e-13 | 7.7e-13 | 12 | 15 | 19 | 22 | 26 |
| 5 | 2.25 | 6.9e-13 | 1.1e-12 | 13 | 17 | 21 | 24 | 29 |
| 6 | 2.50 | 7.5e-13 | 3.2e-12 | 13 | 18 | 22 | 25 | 30 |
| 7 | 2.75 | 6.3e-13 | 2.5e-12 | 14 | 19 | 22 | 26 | 31 |
| 8 | 3.00 | 8.2e-13 | 2.6e-12 | 16 | 21 | 26 | 31 | 36 |
| 9 | 3.00 | 8.2e-13 | 1.9e-12 | 15 | 20 | 24 | 28 | 34 |
| 10 | 3.00 | 7.6e-13 | 2.1e-12 | 14 | 20 | 23 | 27 | 32 |
| 11 | 3.00 | 7.9e-13 | 2.9e-12 | 14 | 20 | 23 | 28 | 33 |
| 12 | 3.00 | 7.1e-13 | 3.0e-12 | 14 | 19 | 24 | 29 | 33 |
| 13 | 3.00 | 8.2e-13 | 2.2e-12 | 14 | 20 | 24 | 29 | 33 |
| 14 | 3.00 | 8.1e-13 | 2.3e-12 | 14 | 20 | 24 | 28 | 34 |
| 15 | 3.00 | 6.9e-13 | 2.1e-12 | 15 | 20 | 23 | 27 | 32 |
| 16 | 3.00 | 7.6e-13 | 2.6e-12 | 14 | 20 | 23 | 27 | 33 |
| 17 | 3.00 | 7.1e-13 | 1.3e-12 | 14 | 20 | 23 | 28 | 33 |
| 18 | 3.00 | 6.8e-13 | 2.0e-12 | 14 | 20 | 23 | 27 | 33 |
| 19 | 3.00 | 7.9e-13 | 1.4e-12 | 14 | 20 | 23 | 27 | 32 |
| 20 | 3.00 | 8.0e-13 | 2.3e-12 | 14 | 20 | 23 | 27 | 33 |
| 21 | 3.00 | 6.3e-13 | 1.5e-12 | 14 | 20 | 23 | 27 | 32 |
| 22 | 3.00 | 6.8e-13 | 1.3e-12 | 14 | 20 | 23 | 27 | 33 |
| 23 | 3.00 | 7.1e-13 | 1.9e-12 | 14 | 20 | 23 | 27 | 33 |
| 24 | 3.00 | 7.8e-13 | 1.9e-12 | 14 | 20 | 24 | 27 | 33 |
| 25 | 3.00 | 7.1e-13 | 1.3e-12 | 14 | 20 | 24 | 28 | 33 |
| 26 | 3.00 | 7.4e-13 | 2.5e-12 | 14 | 20 | 23 | 28 | 33 |
| 27 | 3.00 | 7.8e-13 | 2.7e-12 | 14 | 19 | 24 | 28 | 33 |
| 28 | 3.00 | 7.8e-13 | 3.3e-12 | 14 | 20 | 23 | 28 | 33 |
| 29 | 3.00 | 7.1e-13 | 2.7e-12 | 14 | 20 | 23 | 28 | 33 |
| 30 | 3.00 | 7.5e-13 | 3.3e-12 | 14 | 20 | 24 | 28 | 33 |
| 31 | 3.00 | 6.6e-13 | 2.2e-12 | 14 | 20 | 23 | 28 | 33 |
| 32 | 3.00 | 8.6e-13 | 2.9e-12 | 14 | 20 | 24 | 28 | 33 |
| 33 | 3.00 | 7.8e-13 | 2.8e-12 | 14 | 20 | 24 | 28 | 33 |
| 34 | 3.00 | 7.6e-13 | 2.5e-12 | 14 | 20 | 23 | 28 | 33 |
| 35 | 3.00 | 7.2e-13 | 2.8e-12 | 14 | 20 | 23 | 28 | 33 |
| 36 | 3.00 | 7.1e-13 | 2.1e-12 | 14 | 20 | 23 | 28 | 33 |
| 37 | 3.00 | 6.9e-13 | 3.1e-12 | 14 | 20 | 23 | 28 | 33 |
| 38 | 3.00 | 6.7e-13 | 1.8e-12 | 14 | 20 | 24 | 28 | 33 |
| 39 | 3.00 | 6.6e-13 | 3.1e-12 | 14 | 20 | 24 | 28 | 33 |
| 40 | 3.00 | 6.0e-13 | 2.6e-12 | 14 | 20 | 24 | 28 | 33 |
