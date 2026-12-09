# Multigrid measurement, thermal sink (diffusion) study, preset `full`

40 outer iterations of 50 steps, seed 0, relative tolerance 1e-10. 41 designs sampled, one at the start of each outer iteration and the final one. Wall time 205 s.

Every row is conjugate gradients from a zero start on the same linear system; only the
preconditioner changes. Work is counted in applications of the fine operator: one per
iteration, plus those inside a multigrid cycle weighted by the size of each level.
Transfers between levels and the exact solve on the coarsest level are not counted.
Coarsening stops at the last level on which the supports still hold the problem.

## Study grid, 80 x 80 cells, 6552 unknowns, 4 levels

| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diagonal (today) | 460 | 488 | 460 | 1.000 | 0 |
| B, rediscretised, 1+1 sweeps | 27 | 30 | 99 | 0.216 | 0 |
| B, rediscretised, 2+2 sweeps | 23 | 25 | 142 | 0.309 | 0 |
| C, Galerkin, 1+1 sweeps | 24 | 26 | 86 | 0.186 | 0 |
| C, Galerkin, 2+2 sweeps | 20 | 22 | 127 | 0.277 | 0 |

## The same designs on a grid twice as fine, 160 x 160 cells, 25904 unknowns, 5 levels

The density is the same field sampled on the finer grid, with the interface width of the
study. A study run at this resolution would have a sharper interface.

| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diagonal (today) | 921 | 977 | 921 | 1.000 | 0 |
| B, rediscretised, 1+1 sweeps | 28 | 31 | 103 | 0.112 | 0 |
| B, rediscretised, 2+2 sweeps | 23 | 26 | 147 | 0.159 | 0 |
| C, Galerkin, 1+1 sweeps | 24 | 26 | 89 | 0.097 | 0 |
| C, Galerkin, 2+2 sweeps | 21 | 23 | 132 | 0.143 | 0 |

## The finer grid again, with the interface width halved

The interface width is halved together with the cell size, so it stays the same number of
cells wide as in the study. This is the closer stand-in for a study run at the finer
resolution; the shapes are still those found at the coarser one.

| Preconditioner | Mean iterations | Largest | Mean work | Work, diagonal = 1 | Breakdowns |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Diagonal (today) | 902 | 993 | 902 | 1.000 | 0 |
| B, rediscretised, 1+1 sweeps | 30 | 32 | 109 | 0.121 | 0 |
| B, rediscretised, 2+2 sweeps | 25 | 26 | 155 | 0.172 | 0 |
| C, Galerkin, 1+1 sweeps | 26 | 28 | 94 | 0.104 | 0 |
| C, Galerkin, 2+2 sweeps | 22 | 24 | 137 | 0.152 | 0 |

## Checks

- The prototype's matrix and the engine's matrix-free operator agree to 1.8e-16 (relative, on random vectors, every system).
- Diagonal preconditioner, engine against prototype, on the study grid: mean 460 against 460 iterations. All engine solves converged: True.
- Largest true relative residual of any solve: 1.6e-10.
- Largest eigenvalue of D^-1 A seen on any level, by cycle: B1 1.50, B2 1.50, C1 1.82, C2 1.82. The damping is set to 1.333 / (1.05 x this value) on each level.

## Iterations along the optimisation, study grid

| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.00 | 392 | 12 | 10 | 11 | 9 |
| 1 | 1.25 | 2.55 | 383 | 14 | 12 | 13 | 11 |
| 2 | 1.50 | 2.17 | 340 | 16 | 14 | 15 | 13 |
| 3 | 1.75 | 1.84 | 359 | 19 | 16 | 17 | 14 |
| 4 | 2.00 | 1.57 | 393 | 23 | 19 | 20 | 17 |
| 5 | 2.25 | 1.33 | 419 | 25 | 21 | 21 | 18 |
| 6 | 2.50 | 1.13 | 422 | 26 | 21 | 22 | 18 |
| 7 | 2.75 | 1.00 | 427 | 26 | 21 | 23 | 19 |
| 8 | 3.00 | 1.00 | 465 | 28 | 23 | 24 | 21 |
| 9 | 3.00 | 1.00 | 453 | 27 | 23 | 24 | 20 |
| 10 | 3.00 | 1.00 | 461 | 28 | 23 | 24 | 21 |
| 11 | 3.00 | 1.00 | 482 | 29 | 24 | 25 | 21 |
| 12 | 3.00 | 1.00 | 488 | 30 | 25 | 26 | 22 |
| 13 | 3.00 | 1.00 | 474 | 29 | 24 | 25 | 21 |
| 14 | 3.00 | 1.00 | 476 | 29 | 23 | 25 | 21 |
| 15 | 3.00 | 1.00 | 476 | 28 | 24 | 25 | 21 |
| 16 | 3.00 | 1.00 | 481 | 30 | 24 | 25 | 22 |
| 17 | 3.00 | 1.00 | 486 | 29 | 24 | 26 | 22 |
| 18 | 3.00 | 1.00 | 460 | 29 | 24 | 25 | 21 |
| 19 | 3.00 | 1.00 | 473 | 28 | 24 | 25 | 21 |
| 20 | 3.00 | 1.00 | 480 | 30 | 24 | 25 | 22 |
| 21 | 3.00 | 1.00 | 484 | 30 | 25 | 26 | 22 |
| 22 | 3.00 | 1.00 | 470 | 28 | 24 | 25 | 21 |
| 23 | 3.00 | 1.00 | 479 | 29 | 24 | 25 | 22 |
| 24 | 3.00 | 1.00 | 475 | 29 | 24 | 25 | 22 |
| 25 | 3.00 | 1.00 | 481 | 30 | 24 | 25 | 22 |
| 26 | 3.00 | 1.00 | 484 | 29 | 24 | 26 | 22 |
| 27 | 3.00 | 1.00 | 478 | 30 | 24 | 25 | 22 |
| 28 | 3.00 | 1.00 | 482 | 30 | 25 | 25 | 22 |
| 29 | 3.00 | 1.00 | 474 | 29 | 24 | 25 | 22 |
| 30 | 3.00 | 1.00 | 467 | 29 | 24 | 25 | 22 |
| 31 | 3.00 | 1.00 | 478 | 30 | 25 | 26 | 22 |
| 32 | 3.00 | 1.00 | 478 | 29 | 25 | 25 | 22 |
| 33 | 3.00 | 1.00 | 482 | 30 | 25 | 25 | 22 |
| 34 | 3.00 | 1.00 | 481 | 29 | 25 | 25 | 22 |
| 35 | 3.00 | 1.00 | 479 | 30 | 25 | 25 | 22 |
| 36 | 3.00 | 1.00 | 481 | 29 | 24 | 25 | 22 |
| 37 | 3.00 | 1.00 | 481 | 29 | 25 | 25 | 22 |
| 38 | 3.00 | 1.00 | 481 | 30 | 24 | 25 | 22 |
| 39 | 3.00 | 1.00 | 480 | 30 | 25 | 25 | 22 |
| 40 | 3.00 | 1.00 | 481 | 29 | 24 | 25 | 22 |

## Iterations along the optimisation, refined grid

| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.00 | 788 | 13 | 11 | 12 | 10 |
| 1 | 1.25 | 2.55 | 770 | 14 | 12 | 13 | 11 |
| 2 | 1.50 | 2.17 | 684 | 16 | 14 | 15 | 13 |
| 3 | 1.75 | 1.84 | 728 | 20 | 16 | 17 | 14 |
| 4 | 2.00 | 1.57 | 791 | 23 | 19 | 20 | 17 |
| 5 | 2.25 | 1.33 | 843 | 25 | 21 | 22 | 18 |
| 6 | 2.50 | 1.13 | 849 | 26 | 22 | 23 | 19 |
| 7 | 2.75 | 1.00 | 857 | 27 | 21 | 23 | 20 |
| 8 | 3.00 | 1.00 | 934 | 29 | 23 | 25 | 21 |
| 9 | 3.00 | 1.00 | 912 | 28 | 23 | 24 | 21 |
| 10 | 3.00 | 1.00 | 923 | 29 | 24 | 25 | 22 |
| 11 | 3.00 | 1.00 | 969 | 30 | 25 | 26 | 22 |
| 12 | 3.00 | 1.00 | 977 | 30 | 25 | 26 | 23 |
| 13 | 3.00 | 1.00 | 955 | 29 | 25 | 26 | 22 |
| 14 | 3.00 | 1.00 | 952 | 30 | 24 | 26 | 22 |
| 15 | 3.00 | 1.00 | 957 | 30 | 24 | 26 | 22 |
| 16 | 3.00 | 1.00 | 965 | 30 | 25 | 26 | 22 |
| 17 | 3.00 | 1.00 | 975 | 31 | 25 | 26 | 22 |
| 18 | 3.00 | 1.00 | 938 | 30 | 25 | 26 | 22 |
| 19 | 3.00 | 1.00 | 947 | 29 | 25 | 25 | 22 |
| 20 | 3.00 | 1.00 | 966 | 30 | 25 | 26 | 22 |
| 21 | 3.00 | 1.00 | 975 | 31 | 26 | 26 | 22 |
| 22 | 3.00 | 1.00 | 953 | 29 | 24 | 26 | 22 |
| 23 | 3.00 | 1.00 | 954 | 30 | 25 | 26 | 22 |
| 24 | 3.00 | 1.00 | 966 | 30 | 25 | 26 | 22 |
| 25 | 3.00 | 1.00 | 941 | 30 | 24 | 26 | 22 |
| 26 | 3.00 | 1.00 | 975 | 31 | 25 | 26 | 23 |
| 27 | 3.00 | 1.00 | 938 | 30 | 25 | 26 | 22 |
| 28 | 3.00 | 1.00 | 961 | 31 | 25 | 26 | 22 |
| 29 | 3.00 | 1.00 | 940 | 30 | 25 | 26 | 22 |
| 30 | 3.00 | 1.00 | 955 | 30 | 25 | 26 | 22 |
| 31 | 3.00 | 1.00 | 966 | 31 | 25 | 26 | 23 |
| 32 | 3.00 | 1.00 | 956 | 30 | 25 | 26 | 22 |
| 33 | 3.00 | 1.00 | 946 | 31 | 25 | 26 | 23 |
| 34 | 3.00 | 1.00 | 926 | 31 | 25 | 26 | 22 |
| 35 | 3.00 | 1.00 | 959 | 30 | 25 | 26 | 23 |
| 36 | 3.00 | 1.00 | 956 | 31 | 25 | 26 | 23 |
| 37 | 3.00 | 1.00 | 962 | 30 | 25 | 26 | 23 |
| 38 | 3.00 | 1.00 | 942 | 31 | 25 | 26 | 23 |
| 39 | 3.00 | 1.00 | 963 | 31 | 25 | 26 | 23 |
| 40 | 3.00 | 1.00 | 958 | 31 | 25 | 26 | 23 |

## Iterations along the optimisation, refined grid with the interface width halved

| Outer | p | eps / h | Diagonal | B 1+1 | B 2+2 | C 1+1 | C 2+2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 3.00 | 886 | 15 | 13 | 14 | 12 |
| 1 | 1.25 | 2.55 | 881 | 21 | 18 | 20 | 16 |
| 2 | 1.50 | 2.17 | 698 | 22 | 19 | 20 | 17 |
| 3 | 1.75 | 1.84 | 708 | 22 | 18 | 19 | 16 |
| 4 | 2.00 | 1.57 | 761 | 25 | 21 | 21 | 18 |
| 5 | 2.25 | 1.33 | 809 | 26 | 21 | 23 | 19 |
| 6 | 2.50 | 1.13 | 812 | 27 | 22 | 23 | 20 |
| 7 | 2.75 | 1.00 | 844 | 28 | 23 | 25 | 20 |
| 8 | 3.00 | 1.00 | 910 | 31 | 25 | 27 | 22 |
| 9 | 3.00 | 1.00 | 869 | 29 | 24 | 25 | 21 |
| 10 | 3.00 | 1.00 | 888 | 30 | 24 | 26 | 22 |
| 11 | 3.00 | 1.00 | 931 | 31 | 25 | 27 | 23 |
| 12 | 3.00 | 1.00 | 993 | 32 | 26 | 28 | 24 |
| 13 | 3.00 | 1.00 | 924 | 31 | 26 | 26 | 23 |
| 14 | 3.00 | 1.00 | 926 | 31 | 26 | 27 | 23 |
| 15 | 3.00 | 1.00 | 926 | 32 | 26 | 27 | 23 |
| 16 | 3.00 | 1.00 | 935 | 31 | 26 | 27 | 23 |
| 17 | 3.00 | 1.00 | 939 | 32 | 26 | 27 | 23 |
| 18 | 3.00 | 1.00 | 907 | 31 | 26 | 27 | 23 |
| 19 | 3.00 | 1.00 | 905 | 31 | 26 | 27 | 22 |
| 20 | 3.00 | 1.00 | 943 | 32 | 26 | 27 | 23 |
| 21 | 3.00 | 1.00 | 936 | 32 | 26 | 27 | 23 |
| 22 | 3.00 | 1.00 | 913 | 31 | 26 | 27 | 23 |
| 23 | 3.00 | 1.00 | 933 | 31 | 26 | 27 | 23 |
| 24 | 3.00 | 1.00 | 926 | 31 | 26 | 27 | 22 |
| 25 | 3.00 | 1.00 | 935 | 32 | 26 | 27 | 23 |
| 26 | 3.00 | 1.00 | 945 | 32 | 26 | 28 | 23 |
| 27 | 3.00 | 1.00 | 929 | 32 | 26 | 27 | 23 |
| 28 | 3.00 | 1.00 | 937 | 32 | 26 | 27 | 23 |
| 29 | 3.00 | 1.00 | 913 | 31 | 26 | 27 | 22 |
| 30 | 3.00 | 1.00 | 920 | 31 | 26 | 27 | 23 |
| 31 | 3.00 | 1.00 | 938 | 32 | 26 | 27 | 23 |
| 32 | 3.00 | 1.00 | 924 | 32 | 26 | 27 | 23 |
| 33 | 3.00 | 1.00 | 939 | 32 | 26 | 27 | 23 |
| 34 | 3.00 | 1.00 | 926 | 32 | 26 | 27 | 23 |
| 35 | 3.00 | 1.00 | 925 | 32 | 26 | 27 | 23 |
| 36 | 3.00 | 1.00 | 934 | 32 | 26 | 27 | 23 |
| 37 | 3.00 | 1.00 | 927 | 32 | 26 | 27 | 23 |
| 38 | 3.00 | 1.00 | 935 | 32 | 26 | 27 | 23 |
| 39 | 3.00 | 1.00 | 928 | 32 | 26 | 27 | 23 |
| 40 | 3.00 | 1.00 | 933 | 32 | 26 | 27 | 23 |
