# Elastic solve with thin members and high contrast

Device `cpu:0`, JAX 0.12.1, float64, conjugate gradients, at most 5000
iterations. Iterations of one static solve. Members have the given number of cells across;
"lost" means that the tolerance was not reached and the engine returned no result.

| Cells | Design | Members (cells) | Solid | Contrast | Multigrid | Diagonal |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 128 x 64 | tube | 1 | 0.05 | 1e-02 | 66 | 1237 |
| 128 x 64 | straight lattice | 1 | 0.44 | 1e-02 | 54 | 1487 |
| 128 x 64 | inclined lattice | 1 | 0.13 | 1e-02 | 69 | 1914 |
| 128 x 64 | tube | 2 | 0.09 | 1e-02 | 63 | 1217 |
| 128 x 64 | straight lattice | 2 | 0.45 | 1e-02 | 56 | 1553 |
| 128 x 64 | inclined lattice | 2 | 0.26 | 1e-02 | 68 | 1939 |
| 128 x 64 | tube | 4 | 0.18 | 1e-02 | 62 | 1038 |
| 128 x 64 | straight lattice | 4 | 0.46 | 1e-02 | 55 | 1681 |
| 128 x 64 | inclined lattice | 4 | 0.47 | 1e-02 | 50 | 1605 |
| 128 x 64 | tube | 1 | 0.05 | 1e-04 | 282 | 2241 |
| 128 x 64 | straight lattice | 1 | 0.44 | 1e-04 | 78 | 1614 |
| 128 x 64 | inclined lattice | 1 | 0.13 | 1e-04 | 245 | 4464 |
| 128 x 64 | tube | 2 | 0.09 | 1e-04 | 168 | 1605 |
| 128 x 64 | straight lattice | 2 | 0.45 | 1e-04 | 86 | 1736 |
| 128 x 64 | inclined lattice | 2 | 0.26 | 1e-04 | 120 | 2670 |
| 128 x 64 | tube | 4 | 0.18 | 1e-04 | 97 | 1097 |
| 128 x 64 | straight lattice | 4 | 0.46 | 1e-04 | 91 | 2072 |
| 128 x 64 | inclined lattice | 4 | 0.47 | 1e-04 | 59 | 1745 |
| 128 x 64 | tube | 1 | 0.05 | 1e-06 | 309 | 2905 |
| 128 x 64 | straight lattice | 1 | 0.44 | 1e-06 | 78 | 1616 |
| 128 x 64 | inclined lattice | 1 | 0.13 | 1e-06 | 261 | 4690 |
| 128 x 64 | tube | 2 | 0.09 | 1e-06 | 176 | 1778 |
| 128 x 64 | straight lattice | 2 | 0.45 | 1e-06 | 87 | 1743 |
| 128 x 64 | inclined lattice | 2 | 0.26 | 1e-06 | 120 | 2668 |
| 128 x 64 | tube | 4 | 0.18 | 1e-06 | 98 | 1073 |
| 128 x 64 | straight lattice | 4 | 0.46 | 1e-06 | 93 | 2076 |
| 128 x 64 | inclined lattice | 4 | 0.47 | 1e-06 | 59 | 1745 |
| 128 x 64 | tube | 1 | 0.05 | 1e-09 | 308 | 2933 |
| 128 x 64 | straight lattice | 1 | 0.44 | 1e-09 | 78 | 1616 |
| 128 x 64 | inclined lattice | 1 | 0.13 | 1e-09 | 262 | 4675 |
| 128 x 64 | tube | 2 | 0.09 | 1e-09 | 173 | 1741 |
| 128 x 64 | straight lattice | 2 | 0.45 | 1e-09 | 87 | 1743 |
| 128 x 64 | inclined lattice | 2 | 0.26 | 1e-09 | 120 | 2654 |
| 128 x 64 | tube | 4 | 0.18 | 1e-09 | 97 | 1036 |
| 128 x 64 | straight lattice | 4 | 0.46 | 1e-09 | 93 | 2076 |
| 128 x 64 | inclined lattice | 4 | 0.47 | 1e-09 | 59 | 1744 |
| 48 x 24 x 24 | tube | 1 | 0.19 | 1e-02 | 73 | 603 |
| 48 x 24 x 24 | straight lattice | 1 | 0.18 | 1e-02 | 74 | 1562 |
| 48 x 24 x 24 | inclined lattice | 1 | 0.33 | 1e-02 | 74 | 770 |
| 48 x 24 x 24 | tube | 2 | 0.36 | 1e-02 | 54 | 524 |
| 48 x 24 x 24 | straight lattice | 2 | 0.20 | 1e-02 | 74 | 1551 |
| 48 x 24 x 24 | inclined lattice | 2 | 0.59 | 1e-02 | 47 | 593 |
| 48 x 24 x 24 | tube | 4 | 0.63 | 1e-02 | 33 | 400 |
| 48 x 24 x 24 | straight lattice | 4 | 0.30 | 1e-02 | 57 | 1475 |
| 48 x 24 x 24 | inclined lattice | 4 | 0.91 | 1e-02 | 29 | 406 |
| 48 x 24 x 24 | tube | 1 | 0.19 | 1e-04 | 112 | 803 |
| 48 x 24 x 24 | straight lattice | 1 | 0.18 | 1e-04 | 127 | 2079 |
| 48 x 24 x 24 | inclined lattice | 1 | 0.33 | 1e-04 | 103 | 970 |
| 48 x 24 x 24 | tube | 2 | 0.36 | 1e-04 | 62 | 570 |
| 48 x 24 x 24 | straight lattice | 2 | 0.20 | 1e-04 | 141 | 2247 |
| 48 x 24 x 24 | inclined lattice | 2 | 0.59 | 1e-04 | 53 | 630 |
| 48 x 24 x 24 | tube | 4 | 0.63 | 1e-04 | 33 | 401 |
| 48 x 24 x 24 | straight lattice | 4 | 0.30 | 1e-04 | 69 | 1747 |
| 48 x 24 x 24 | inclined lattice | 4 | 0.91 | 1e-04 | 29 | 409 |
| 48 x 24 x 24 | tube | 1 | 0.19 | 1e-06 | 113 | 813 |
| 48 x 24 x 24 | straight lattice | 1 | 0.18 | 1e-06 | 130 | 2087 |
| 48 x 24 x 24 | inclined lattice | 1 | 0.33 | 1e-06 | 103 | 975 |
| 48 x 24 x 24 | tube | 2 | 0.36 | 1e-06 | 62 | 571 |
| 48 x 24 x 24 | straight lattice | 2 | 0.20 | 1e-06 | 144 | 2263 |
| 48 x 24 x 24 | inclined lattice | 2 | 0.59 | 1e-06 | 53 | 630 |
| 48 x 24 x 24 | tube | 4 | 0.63 | 1e-06 | 33 | 401 |
| 48 x 24 x 24 | straight lattice | 4 | 0.30 | 1e-06 | 69 | 1750 |
| 48 x 24 x 24 | inclined lattice | 4 | 0.91 | 1e-06 | 29 | 409 |
| 48 x 24 x 24 | tube | 1 | 0.19 | 1e-09 | 113 | 813 |
| 48 x 24 x 24 | straight lattice | 1 | 0.18 | 1e-09 | 130 | 2087 |
| 48 x 24 x 24 | inclined lattice | 1 | 0.33 | 1e-09 | 103 | 975 |
| 48 x 24 x 24 | tube | 2 | 0.36 | 1e-09 | 62 | 571 |
| 48 x 24 x 24 | straight lattice | 2 | 0.20 | 1e-09 | 144 | 2263 |
| 48 x 24 x 24 | inclined lattice | 2 | 0.59 | 1e-09 | 53 | 630 |
| 48 x 24 x 24 | tube | 4 | 0.63 | 1e-09 | 33 | 401 |
| 48 x 24 x 24 | straight lattice | 4 | 0.30 | 1e-09 | 69 | 1749 |
| 48 x 24 x 24 | inclined lattice | 4 | 0.91 | 1e-09 | 29 | 409 |

Where both converged (72 cases), the compliances agree to 4.4e-11.
