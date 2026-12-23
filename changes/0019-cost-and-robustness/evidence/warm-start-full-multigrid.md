# Warm start measurement, MBB study, preset `full`

Grid (120, 40), 40 outer iterations of 50 steps, seed 0, Krylov method `cg`, multigrid preconditioner, relative tolerance 1e-08. Wall time 405 s.

Cold: zero start, as today. Warm: start from the previous step's solution, same stopping
threshold as the cold solve (alternative C of DR-0002). Theta is the residual of the warm
starting point divided by the residual of the cold starting point.

| Steps | Count | Mean cold iterations | Mean warm iterations | Iterations saved | Median theta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| All | 1999 | 45 | 38 | 15.3 % | 4.06e-02 |
| Within an outer iteration | 1960 | 45 | 38 | 15.3 % | 4.05e-02 |
| First step after a continuation change | 39 | 46 | 38 | 16.4 % | 4.17e-02 |

All solves converged: True. Largest relative distance between the cold and warm solutions: 3.63e-10.

Median times on `cpu:0`: whole step 91.3 ms; forward solve from zero 28.7 ms, from the previous solution 24.6 ms. A warm start would save 4.6 % of the step.

| Outer iteration | Mean cold | Mean warm | Saved |
| ---: | ---: | ---: | ---: |
| 0 | 20 | 17 | 17.5 % |
| 1 | 22 | 19 | 15.3 % |
| 2 | 23 | 20 | 15.4 % |
| 3 | 25 | 23 | 10.3 % |
| 4 | 32 | 27 | 16.1 % |
| 5 | 39 | 33 | 14.5 % |
| 6 | 44 | 38 | 14.4 % |
| 7 | 48 | 41 | 14.5 % |
| 8 | 49 | 42 | 12.9 % |
| 9 | 49 | 43 | 11.4 % |
| 10 | 49 | 42 | 13.5 % |
| 11 | 48 | 42 | 13.2 % |
| 12 | 49 | 44 | 9.3 % |
| 13 | 49 | 45 | 9.7 % |
| 14 | 48 | 42 | 11.0 % |
| 15 | 47 | 41 | 12.7 % |
| 16 | 48 | 42 | 13.1 % |
| 17 | 48 | 42 | 12.1 % |
| 18 | 49 | 43 | 12.5 % |
| 19 | 49 | 42 | 13.5 % |
| 20 | 49 | 42 | 14.0 % |
| 21 | 48 | 41 | 14.0 % |
| 22 | 48 | 41 | 14.3 % |
| 23 | 49 | 42 | 14.1 % |
| 24 | 48 | 41 | 15.3 % |
| 25 | 49 | 42 | 14.3 % |
| 26 | 49 | 42 | 14.9 % |
| 27 | 49 | 41 | 15.5 % |
| 28 | 49 | 41 | 16.0 % |
| 29 | 48 | 40 | 16.7 % |
| 30 | 48 | 40 | 17.7 % |
| 31 | 48 | 40 | 18.4 % |
| 32 | 48 | 39 | 19.2 % |
| 33 | 48 | 39 | 19.4 % |
| 34 | 48 | 39 | 19.7 % |
| 35 | 48 | 39 | 20.2 % |
| 36 | 48 | 38 | 21.0 % |
| 37 | 48 | 38 | 20.8 % |
| 38 | 48 | 38 | 20.8 % |
| 39 | 48 | 38 | 20.9 % |
