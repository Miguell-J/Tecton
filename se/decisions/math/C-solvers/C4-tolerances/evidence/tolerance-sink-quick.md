# Solver tolerance measurement, thermal sink (diffusion) study, preset `quick`

Grid (40, 40), 24 outer iterations of 30 steps, seed 0, preconditioner multigrid, at most 2000 iterations per solve. 25 designs sampled. Wall time 23 s.

Errors are relative to the evaluation with the tightest tolerance that converged on the same
design. The gradient is the adjoint gradient of the compliance with respect to the density,
so its error includes that of the adjoint solve, made with the same tolerance.

| Relative tolerance | Mean iterations | Forward solve failed | Gradient not finite | Objective error, largest | Gradient error, median | Gradient error, largest |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-04 | 10 | 0 | 0 | 9.0e-12 | 2.3e-06 | 4.1e-06 |
| 1e-06 | 13 | 0 | 0 | 5.3e-15 | 2.6e-08 | 5.0e-08 |
| 1e-08 | 17 | 0 | 0 | 1.1e-14 | 2.3e-10 | 4.9e-10 |
| 1e-10 (today) | 20 | 0 | 0 | 1.3e-14 | 1.4e-12 | 4.0e-12 |
| 1e-12 | 23 | 0 | 0 | 0.0e+00 | 0.0e+00 | 0.0e+00 |

## The rounding floor

Residual reached, relative to the right-hand side, when the solver is asked for a tolerance it cannot meet and stopped after 1500 iterations: smallest 7.4e-14, median 1.4e-13, largest 3.1e-13. Today's tolerance is 1e-10: the margin between it and the worst floor is a factor 319.

With the diagonal preconditioner, stopped after 8000 iterations: smallest 5.4e-14, median 3.7e-13, largest 6.9e-13; margin to today's tolerance, a factor 144.4.

## Iterations along the optimisation

| Outer | p | Floor | Floor, diagonal | 1e-04 | 1e-06 | 1e-08 | 1e-10 | 1e-12 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.1e-13 | 5.8e-13 | 5 | 7 | 9 | 10 | 12 |
| 1 | 1.25 | 1.3e-13 | 2.5e-13 | 6 | 8 | 10 | 12 | 14 |
| 2 | 1.50 | 7.4e-14 | 5.4e-14 | 7 | 9 | 11 | 13 | 14 |
| 3 | 1.75 | 7.9e-14 | 5.8e-14 | 7 | 9 | 11 | 14 | 16 |
| 4 | 2.00 | 9.7e-14 | 1.5e-13 | 8 | 11 | 13 | 16 | 18 |
| 5 | 2.25 | 1.1e-13 | 2.4e-13 | 10 | 12 | 15 | 18 | 20 |
| 6 | 2.50 | 1.2e-13 | 1.0e-13 | 10 | 13 | 16 | 19 | 22 |
| 7 | 2.75 | 1.3e-13 | 1.8e-13 | 11 | 14 | 17 | 20 | 23 |
| 8 | 3.00 | 1.5e-13 | 2.5e-13 | 11 | 15 | 18 | 21 | 24 |
| 9 | 3.00 | 1.4e-13 | 3.7e-13 | 11 | 15 | 18 | 22 | 25 |
| 10 | 3.00 | 1.5e-13 | 4.1e-13 | 11 | 15 | 18 | 22 | 25 |
| 11 | 3.00 | 1.1e-13 | 5.4e-13 | 12 | 16 | 19 | 23 | 26 |
| 12 | 3.00 | 1.4e-13 | 3.9e-13 | 11 | 15 | 19 | 22 | 25 |
| 13 | 3.00 | 1.6e-13 | 4.1e-13 | 11 | 15 | 18 | 22 | 25 |
| 14 | 3.00 | 1.5e-13 | 6.9e-13 | 11 | 15 | 18 | 22 | 25 |
| 15 | 3.00 | 1.7e-13 | 3.0e-13 | 11 | 14 | 18 | 22 | 25 |
| 16 | 3.00 | 1.4e-13 | 2.4e-13 | 11 | 14 | 18 | 22 | 25 |
| 17 | 3.00 | 1.6e-13 | 3.8e-13 | 11 | 14 | 18 | 21 | 25 |
| 18 | 3.00 | 1.5e-13 | 4.0e-13 | 11 | 14 | 18 | 22 | 25 |
| 19 | 3.00 | 1.4e-13 | 3.9e-13 | 11 | 15 | 19 | 22 | 25 |
| 20 | 3.00 | 1.5e-13 | 1.5e-13 | 11 | 15 | 19 | 22 | 25 |
| 21 | 3.00 | 1.2e-13 | 5.9e-13 | 11 | 15 | 19 | 22 | 25 |
| 22 | 3.00 | 1.5e-13 | 5.6e-13 | 11 | 14 | 18 | 22 | 25 |
| 23 | 3.00 | 1.3e-13 | 6.2e-13 | 11 | 15 | 19 | 22 | 25 |
| 24 | 3.00 | 1.4e-13 | 2.9e-13 | 11 | 15 | 19 | 22 | 25 |
