# Modal analysis with the engine

JAX 0.12.1, cpu, float64.

## 1. Refinement, cleared void, p = 3

| Structure | Cells | Preconditioner | Compile (s) | Run (s) | Iterations | Modes | Largest residual | Orthogonality | First frequency | Aggregate | Largest void share | Weight of false modes | Valid |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| braced | 32 x 16 | multigrid | 9.0 | 0.05 | 25 | 4 | 5.1e-08 | 1.6e-14 | 0.13968 | 0.13968 | 0.02 | 0.00 | yes |
| triangle | 32 x 16 | multigrid | 9.0 | 0.02 | 24 | 4 | 5.4e-08 | 3.1e-15 | 0.58581 | 0.58580 | 0.26 | 0.00 | yes |
| braced | 32 x 16 | diagonal | 4.4 | 0.09 | 183 | 4 | 9.9e-08 | 2.3e-14 | 0.13968 | 0.13968 | 0.02 | 0.00 | yes |
| triangle | 32 x 16 | diagonal | 4.4 | 0.08 | 219 | 4 | 9.8e-08 | 2.7e-15 | 0.58581 | 0.58580 | 0.26 | 0.00 | yes |
| braced | 64 x 32 | multigrid | 10.2 | 0.11 | 37 | 4 | 5.9e-08 | 5.3e-14 | 0.16075 | 0.16074 | 0.02 | 0.00 | yes |
| triangle | 64 x 32 | multigrid | 10.2 | 0.05 | 23 | 4 | 7.2e-08 | 1.4e-14 | 0.72876 | 0.72875 | 0.01 | 0.00 | yes |
| braced | 64 x 32 | diagonal | 5.1 | 0.33 | 300 | 4 | 1.5e-02 | 1.4e-13 | nan | nan | nan | nan | no |
| triangle | 64 x 32 | diagonal | 5.1 | 0.28 | 300 | 4 | 1.5e-03 | 8.2e-15 | nan | nan | nan | nan | no |
| braced | 128 x 64 | multigrid | 12.9 | 0.37 | 45 | 4 | 9.5e-08 | 7.4e-14 | 0.18294 | 0.18293 | 0.01 | 0.00 | yes |
| triangle | 128 x 64 | multigrid | 12.9 | 0.20 | 26 | 4 | 5.8e-08 | 1.9e-14 | 0.80995 | 0.80994 | 0.00 | 0.00 | yes |
| braced | 128 x 64 | diagonal | 4.9 | 0.96 | 300 | 4 | 2.2e+01 | 1.9e-13 | nan | nan | nan | nan | no |
| triangle | 128 x 64 | diagonal | 4.9 | 0.91 | 300 | 4 | 2.9e-02 | 9.5e-15 | nan | nan | nan | nan | no |
| braced | 256 x 128 | multigrid | 13.9 | 1.62 | 50 | 4 | 7.5e-08 | 6.2e-13 | 0.20316 | 0.20315 | 0.01 | 0.00 | yes |
| triangle | 256 x 128 | multigrid | 13.9 | 1.03 | 30 | 4 | 9.1e-08 | 2.7e-14 | 0.85296 | 0.85295 | 0.00 | 0.00 | yes |

## 2. Along the SIMP continuation, cleared void, 64 x 32 cells

| Structure | p | Compile (s) | Run (s) | Iterations | Modes | Largest residual | Orthogonality | First frequency | Aggregate | Largest void share | Weight of false modes | Valid |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| braced | 1.0 | 10.2 | 0.05 | 24 | 4 | 5.8e-08 | 1.0e-13 | 0.26650 | 0.26650 | 0.17 | 0.00 | yes |
| braced | 1.5 | 10.2 | 0.06 | 29 | 4 | 9.4e-08 | 6.3e-14 | 0.22830 | 0.22830 | 0.07 | 0.00 | yes |
| braced | 2.0 | 10.2 | 0.06 | 31 | 4 | 5.7e-08 | 5.8e-14 | 0.20060 | 0.20060 | 0.04 | 0.00 | yes |
| braced | 2.5 | 10.2 | 0.06 | 31 | 4 | 7.9e-08 | 9.1e-14 | 0.17874 | 0.17874 | 0.02 | 0.00 | yes |
| braced | 3.0 | 10.2 | 0.07 | 37 | 4 | 5.9e-08 | 5.3e-14 | 0.16075 | 0.16074 | 0.02 | 0.00 | yes |
| triangle | 1.0 | 10.2 | 0.04 | 21 | 4 | 8.7e-08 | 2.1e-15 | 0.92730 | 0.92730 | 0.09 | 0.00 | yes |
| triangle | 1.5 | 10.2 | 0.04 | 21 | 4 | 4.8e-08 | 6.4e-15 | 0.85613 | 0.85612 | 0.04 | 0.00 | yes |
| triangle | 2.0 | 10.2 | 0.04 | 20 | 4 | 8.4e-08 | 7.1e-15 | 0.80403 | 0.80403 | 0.02 | 0.00 | yes |
| triangle | 2.5 | 10.2 | 0.05 | 21 | 4 | 4.0e-08 | 3.5e-15 | 0.76292 | 0.76291 | 0.01 | 0.00 | yes |
| triangle | 3.0 | 10.2 | 0.05 | 23 | 4 | 7.2e-08 | 1.4e-14 | 0.72876 | 0.72875 | 0.01 | 0.00 | yes |

## 3. Leftover material in the void, 64 x 32 cells, p = 3

| Structure | Density left | Compile (s) | Run (s) | Iterations | Modes | Largest residual | Orthogonality | First frequency | Aggregate | Largest void share | Weight of false modes | Valid |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| braced | 0.01 | 10.2 | 0.07 | 36 | 4 | 9.8e-08 | 7.3e-14 | 0.16124 | 0.16123 | 0.02 | 0.00 | yes |
| braced | 0.02 | 10.2 | 0.07 | 36 | 4 | 6.1e-08 | 5.3e-14 | 0.16168 | 0.16167 | 0.02 | 0.00 | yes |
| braced | 0.03 | 10.2 | 0.07 | 34 | 4 | 8.2e-08 | 3.7e-14 | 0.16203 | 0.16202 | 0.02 | 0.00 | yes |
| braced | 0.05 | 10.2 | 0.07 | 36 | 4 | 8.8e-08 | 1.6e-13 | 0.16187 | 0.16187 | 0.15 | 0.00 | yes |
| braced | 0.08 | 10.2 | 0.08 | 36 | 4 | 9.8e-08 | 1.4e-13 | 0.15658 | 0.15658 | 0.81 | 0.00 | no |
| braced | 0.12 | 10.2 | 0.07 | 34 | 4 | 8.7e-08 | 1.1e-13 | 0.15215 | 0.15215 | 0.00 | 0.00 | yes |
| triangle | 0.01 | 10.2 | 0.05 | 23 | 4 | 6.8e-08 | 5.3e-15 | 0.72757 | 0.72756 | 0.01 | 0.00 | yes |
| triangle | 0.02 | 10.2 | 0.05 | 23 | 4 | 5.9e-08 | 4.6e-15 | 0.72547 | 0.72492 | 0.97 | 0.01 | no |
| triangle | 0.03 | 10.2 | 0.06 | 25 | 4 | 9.3e-08 | 1.8e-14 | 0.32878 | 0.32878 | 0.99 | 1.00 | no |
| triangle | 0.05 | 10.2 | 0.07 | 32 | 4 | 6.3e-08 | 6.1e-15 | 0.10768 | 0.10768 | 0.98 | 1.00 | no |
| triangle | 0.08 | 10.2 | 0.06 | 26 | 4 | 7.9e-08 | 9.9e-15 | 0.05632 | 0.05632 | 0.95 | 1.00 | no |
| triangle | 0.12 | 10.2 | 0.06 | 25 | 4 | 4.4e-08 | 6.1e-15 | 0.06215 | 0.06215 | 0.00 | 0.00 | yes |

## 4. Square mast in three dimensions, density 0.7

| Cells | Compile (s) | Run (s) | Iterations | Modes | Largest residual | Orthogonality | First frequency | Aggregate | Largest void share | Weight of false modes | Valid |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 12 x 4 x 4 | 9.1 | 0.09 | 21 | 5 | 9.3e-08 | 2.0e-14 | 0.07575 | 0.07254 | 0.00 | 0.00 | yes |
| 24 x 8 x 8 | 11.8 | 0.28 | 24 | 5 | 4.6e-08 | 3.2e-14 | 0.07446 | 0.07130 | 0.00 | 0.00 | yes |
| 48 x 16 x 16 | 16.0 | 1.72 | 25 | 5 | 5.5e-08 | 1.3e-13 | 0.07407 | 0.07093 | 0.00 | 0.00 | yes |
