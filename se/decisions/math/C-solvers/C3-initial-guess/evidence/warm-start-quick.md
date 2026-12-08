# Warm start measurement, MBB study, preset `quick`

Grid (60, 20), 24 outer iterations of 30 steps, seed 0, Krylov method `cg`, relative tolerance 1e-10. Wall time 61 s.

Cold: zero start, as today. Warm: start from the previous step's solution, same stopping
threshold as the cold solve (alternative C of DR-0002). Theta is the residual of the warm
starting point divided by the residual of the cold starting point.

| Steps | Count | Mean cold iterations | Mean warm iterations | Iterations saved | Median theta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| All | 719 | 556 | 544 | 2.0 % | 5.80e-02 |
| Within an outer iteration | 696 | 556 | 544 | 2.1 % | 5.80e-02 |
| First step after a continuation change | 23 | 562 | 554 | 1.5 % | 6.76e-02 |

All solves converged: True. Largest relative distance between the cold and warm solutions: 3.67e-11.

| Outer iteration | Mean cold | Mean warm | Saved |
| ---: | ---: | ---: | ---: |
| 0 | 403 | 366 | 9.2 % |
| 1 | 415 | 396 | 4.5 % |
| 2 | 441 | 421 | 4.6 % |
| 3 | 470 | 459 | 2.2 % |
| 4 | 498 | 489 | 1.9 % |
| 5 | 521 | 514 | 1.4 % |
| 6 | 571 | 562 | 1.5 % |
| 7 | 609 | 602 | 1.1 % |
| 8 | 612 | 606 | 1.0 % |
| 9 | 593 | 586 | 1.1 % |
| 10 | 585 | 578 | 1.2 % |
| 11 | 585 | 578 | 1.2 % |
| 12 | 586 | 578 | 1.3 % |
| 13 | 585 | 577 | 1.4 % |
| 14 | 586 | 578 | 1.3 % |
| 15 | 587 | 577 | 1.6 % |
| 16 | 586 | 577 | 1.6 % |
| 17 | 586 | 577 | 1.5 % |
| 18 | 586 | 575 | 2.0 % |
| 19 | 584 | 574 | 1.7 % |
| 20 | 587 | 574 | 2.2 % |
| 21 | 586 | 573 | 2.2 % |
| 22 | 586 | 573 | 2.2 % |
| 23 | 586 | 573 | 2.3 % |
