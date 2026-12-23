# Warm start measurement, MBB study, preset `quick`

Grid (60, 20), 24 outer iterations of 30 steps, seed 0, Krylov method `cg`, multigrid preconditioner, relative tolerance 1e-08. Wall time 37 s.

Cold: zero start, as today. Warm: start from the previous step's solution, same stopping
threshold as the cold solve (alternative C of DR-0002). Theta is the residual of the warm
starting point divided by the residual of the cold starting point.

| Steps | Count | Mean cold iterations | Mean warm iterations | Iterations saved | Median theta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| All | 719 | 29 | 23 | 19.5 % | 5.80e-02 |
| Within an outer iteration | 696 | 29 | 23 | 19.6 % | 5.80e-02 |
| First step after a continuation change | 23 | 29 | 24 | 16.7 % | 6.77e-02 |

All solves converged: True. Largest relative distance between the cold and warm solutions: 3.88e-10.

Median times on `cpu:0`: whole step 18.3 ms; forward solve from zero 5.0 ms, from the previous solution 4.1 ms. A warm start would save 4.6 % of the step.

| Outer iteration | Mean cold | Mean warm | Saved |
| ---: | ---: | ---: | ---: |
| 0 | 18 | 15 | 19.9 % |
| 1 | 20 | 16 | 17.8 % |
| 2 | 21 | 17 | 17.6 % |
| 3 | 22 | 18 | 15.8 % |
| 4 | 23 | 19 | 17.5 % |
| 5 | 25 | 21 | 15.5 % |
| 6 | 29 | 25 | 14.3 % |
| 7 | 34 | 30 | 13.5 % |
| 8 | 34 | 29 | 14.6 % |
| 9 | 31 | 26 | 16.8 % |
| 10 | 30 | 25 | 18.0 % |
| 11 | 31 | 25 | 17.8 % |
| 12 | 31 | 25 | 17.5 % |
| 13 | 31 | 25 | 18.9 % |
| 14 | 31 | 25 | 19.6 % |
| 15 | 31 | 25 | 20.5 % |
| 16 | 31 | 24 | 21.4 % |
| 17 | 31 | 24 | 21.7 % |
| 18 | 31 | 24 | 23.2 % |
| 19 | 31 | 24 | 23.2 % |
| 20 | 31 | 24 | 23.7 % |
| 21 | 31 | 23 | 25.4 % |
| 22 | 31 | 23 | 25.9 % |
| 23 | 31 | 23 | 26.4 % |
