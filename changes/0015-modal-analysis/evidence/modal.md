# Modal analysis with the engine

JAX 0.12.1, cpu, float64.

## 1. Refinement, cleared void, p = 3

| Structure | Cells | Preconditioner | Compile (s) | Run (s) | Iterations | Modes | Largest residual | Orthogonality | First frequency | Aggregate | Largest void share | Weight of false modes | Ratio to the cleared design | Valid |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| braced | 32 x 16 | multigrid | 9.5 | 0.08 | 25 | 4 | 5.1e-08 | 1.2e-14 | 0.13968 | 0.13968 | 0.02 | 0.00 | 0.999 | yes |
| triangle | 32 x 16 | multigrid | 9.5 | 0.03 | 24 | 4 | 5.4e-08 | 4.2e-15 | 0.58581 | 0.58580 | 0.26 | 0.00 | 0.872 | yes |
| braced | 32 x 16 | diagonal | 4.5 | 0.15 | 183 | 4 | 9.9e-08 | 5.7e-14 | 0.13968 | 0.13968 | 0.02 | 0.00 | 0.999 | yes |
| triangle | 32 x 16 | diagonal | 4.5 | 0.15 | 219 | 4 | 9.8e-08 | 6.0e-15 | 0.58581 | 0.58580 | 0.26 | 0.00 | nan | no |
| braced | 64 x 32 | multigrid | 11.2 | 0.19 | 37 | 4 | 5.9e-08 | 1.0e-13 | 0.16075 | 0.16074 | 0.02 | 0.00 | 0.989 | yes |
| triangle | 64 x 32 | multigrid | 11.2 | 0.08 | 23 | 4 | 7.2e-08 | 1.4e-14 | 0.72876 | 0.72875 | 0.01 | 0.00 | 0.947 | yes |
| braced | 64 x 32 | diagonal | 4.6 | 0.49 | 300 | 4 | 1.5e-02 | 9.2e-14 | nan | nan | nan | nan | nan | no |
| triangle | 64 x 32 | diagonal | 4.6 | 0.48 | 300 | 4 | 1.5e-03 | 9.5e-15 | nan | nan | nan | nan | nan | no |
| braced | 128 x 64 | multigrid | 13.1 | 0.58 | 45 | 4 | 9.5e-08 | 1.3e-13 | 0.18294 | 0.18293 | 0.01 | 0.00 | 0.980 | yes |
| triangle | 128 x 64 | multigrid | 13.1 | 0.34 | 26 | 4 | 5.8e-08 | 1.7e-14 | 0.80995 | 0.80994 | 0.00 | 0.00 | 0.976 | yes |
| braced | 128 x 64 | diagonal | 5.3 | 1.64 | 300 | 4 | 2.2e+01 | 5.6e-13 | nan | nan | nan | nan | nan | no |
| triangle | 128 x 64 | diagonal | 5.3 | 1.71 | 300 | 4 | 2.9e-02 | 3.3e-14 | nan | nan | nan | nan | nan | no |
| braced | 256 x 128 | multigrid | 15.7 | 3.15 | 50 | 4 | 7.5e-08 | 2.1e-13 | 0.20316 | 0.20315 | 0.01 | 0.00 | 0.984 | yes |
| triangle | 256 x 128 | multigrid | 15.7 | 1.99 | 30 | 4 | 9.1e-08 | 1.8e-14 | 0.85296 | 0.85295 | 0.00 | 0.00 | 0.987 | yes |

## 2. Along the SIMP continuation, cleared void, 64 x 32 cells

| Structure | p | Compile (s) | Run (s) | Iterations | Modes | Largest residual | Orthogonality | First frequency | Aggregate | Largest void share | Weight of false modes | Ratio to the cleared design | Valid |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| braced | 1.0 | 11.2 | 0.11 | 24 | 4 | 5.8e-08 | 3.8e-14 | 0.26650 | 0.26650 | 0.17 | 0.00 | 1.200 | yes |
| braced | 1.5 | 11.2 | 0.12 | 29 | 4 | 9.4e-08 | 4.6e-14 | 0.22830 | 0.22830 | 0.07 | 0.00 | 1.113 | yes |
| braced | 2.0 | 11.2 | 0.12 | 31 | 4 | 5.7e-08 | 1.4e-13 | 0.20060 | 0.20060 | 0.04 | 0.00 | 1.058 | yes |
| braced | 2.5 | 11.2 | 0.12 | 31 | 4 | 7.9e-08 | 1.1e-13 | 0.17874 | 0.17874 | 0.02 | 0.00 | 1.018 | yes |
| braced | 3.0 | 11.2 | 0.14 | 37 | 4 | 5.9e-08 | 1.0e-13 | 0.16075 | 0.16074 | 0.02 | 0.00 | 0.989 | yes |
| triangle | 1.0 | 11.2 | 0.08 | 21 | 4 | 8.7e-08 | 4.9e-15 | 0.92730 | 0.92730 | 0.09 | 0.00 | 1.037 | yes |
| triangle | 1.5 | 11.2 | 0.08 | 21 | 4 | 4.8e-08 | 2.2e-15 | 0.85613 | 0.85612 | 0.04 | 0.00 | 0.997 | yes |
| triangle | 2.0 | 11.2 | 0.08 | 20 | 4 | 8.4e-08 | 5.4e-15 | 0.80403 | 0.80403 | 0.02 | 0.00 | 0.973 | yes |
| triangle | 2.5 | 11.2 | 0.08 | 21 | 4 | 4.0e-08 | 1.2e-14 | 0.76292 | 0.76291 | 0.01 | 0.00 | 0.958 | yes |
| triangle | 3.0 | 11.2 | 0.08 | 23 | 4 | 7.2e-08 | 1.4e-14 | 0.72876 | 0.72875 | 0.01 | 0.00 | 0.947 | yes |

## 3. Leftover material in the void, 64 x 32 cells, p = 3

| Structure | Density left | Compile (s) | Run (s) | Iterations | Modes | Largest residual | Orthogonality | First frequency | Aggregate | Largest void share | Weight of false modes | Ratio to the cleared design | Valid |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| braced | 0.01 | 11.2 | 0.13 | 36 | 4 | 9.8e-08 | 8.7e-14 | 0.16124 | 0.16123 | 0.02 | 0.00 | 0.985 | yes |
| braced | 0.02 | 11.2 | 0.13 | 36 | 4 | 6.1e-08 | 1.1e-13 | 0.16168 | 0.16167 | 0.02 | 0.00 | 0.986 | yes |
| braced | 0.03 | 11.2 | 0.12 | 34 | 4 | 8.2e-08 | 3.5e-14 | 0.16203 | 0.16202 | 0.02 | 0.00 | 0.985 | yes |
| braced | 0.05 | 11.2 | 0.12 | 36 | 4 | 8.8e-08 | 1.2e-13 | 0.16187 | 0.16187 | 0.15 | 0.00 | 0.979 | yes |
| braced | 0.08 | 11.2 | 0.13 | 36 | 4 | 9.8e-08 | 2.7e-14 | 0.15658 | 0.15658 | 0.81 | 0.00 | 0.932 | no |
| braced | 0.12 | 11.2 | 0.11 | 34 | 4 | 8.7e-08 | 4.6e-14 | 0.15215 | 0.15215 | 0.00 | 0.00 | 0.880 | yes |
| braced | 0.2 | 11.2 | 0.10 | 28 | 4 | 8.8e-08 | 4.1e-14 | 0.15154 | 0.15154 | 0.00 | 0.00 | 0.851 | yes |
| braced | 0.3 | 11.2 | 0.09 | 25 | 4 | 4.9e-08 | 7.1e-14 | 0.15377 | 0.15377 | 0.00 | 0.00 | 0.813 | yes |
| braced | 0.4 | 11.2 | 0.08 | 22 | 4 | 6.4e-08 | 6.7e-14 | 0.15890 | 0.15890 | 0.00 | 0.00 | 0.800 | yes |
| triangle | 0.01 | 11.2 | 0.08 | 23 | 4 | 6.8e-08 | 9.5e-15 | 0.72757 | 0.72756 | 0.01 | 0.00 | 0.948 | yes |
| triangle | 0.02 | 11.2 | 0.08 | 23 | 4 | 5.9e-08 | 1.6e-14 | 0.72547 | 0.72492 | 0.97 | 0.01 | 0.943 | no |
| triangle | 0.03 | 11.2 | 0.08 | 25 | 4 | 9.3e-08 | 1.1e-14 | 0.32878 | 0.32878 | 0.99 | 1.00 | 0.428 | no |
| triangle | 0.05 | 11.2 | 0.09 | 32 | 4 | 6.3e-08 | 1.4e-14 | 0.10768 | 0.10768 | 0.98 | 1.00 | 0.140 | no |
| triangle | 0.08 | 11.2 | 0.08 | 26 | 4 | 7.9e-08 | 6.3e-15 | 0.05632 | 0.05632 | 0.95 | 1.00 | 0.073 | no |
| triangle | 0.12 | 11.2 | 0.08 | 25 | 4 | 4.4e-08 | 3.6e-15 | 0.06215 | 0.06215 | 0.00 | 0.00 | 0.080 | no |
| triangle | 0.2 | 11.2 | 0.08 | 23 | 4 | 9.6e-08 | 2.5e-14 | 0.09356 | 0.09356 | 0.00 | 0.00 | 0.120 | no |
| triangle | 0.3 | 11.2 | 0.07 | 22 | 4 | 4.2e-08 | 2.0e-14 | 0.12462 | 0.12462 | 0.00 | 0.00 | 0.158 | no |
| triangle | 0.4 | 11.2 | 0.07 | 20 | 4 | 7.9e-08 | 4.2e-14 | 0.14733 | 0.14733 | 0.00 | 0.00 | 0.188 | no |

## 4. Square mast in three dimensions, density 0.7

| Cells | Compile (s) | Run (s) | Iterations | Modes | Largest residual | Orthogonality | First frequency | Aggregate | Largest void share | Weight of false modes | Ratio to the cleared design | Valid |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 12 x 4 x 4 | 9.7 | 0.12 | 21 | 5 | 9.1e-08 | 2.4e-14 | 0.07575 | 0.07254 | 0.00 | 0.00 | 1.000 | yes |
| 24 x 8 x 8 | 13.1 | 0.45 | 24 | 5 | 4.6e-08 | 4.1e-14 | 0.07446 | 0.07130 | 0.00 | 0.00 | 1.000 | yes |
| 48 x 16 x 16 | 17.8 | 3.15 | 25 | 5 | 5.5e-08 | 1.3e-13 | 0.07407 | 0.07093 | 0.00 | 0.00 | 1.000 | yes |
