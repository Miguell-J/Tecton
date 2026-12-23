# Cost of the static, modal and harmonic analyses

Device `cpu:0`, JAX 0.12.1, Linux-7.0.0-1024-azure-x86_64-with-glibc2.43, float64. Run times are
the best of 3 calls, compilation apart. Iterations are those of the forward problem; the
gradient adds one adjoint solve, or one block of them for the modes. Temporaries: what the compiler
reserves. Peak: of the whole process so far, reported by GPUs only.

| Cells | Analysis | Computed | Compile (s) | Run (s) | Iterations | Temporaries (MB) | Peak (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 64 x 32 | static | value | 1.2 | 0.008 | 51 | 0.8 |  |
| 64 x 32 | static | value and gradient | 1.7 | 0.015 | 51 | 1.1 |  |
| 64 x 32 | modal | value | 7.2 | 0.076 | 52 | 13.2 |  |
| 64 x 32 | modal | value and gradient | 7.6 | 0.078 | 52 | 13.6 |  |
| 64 x 32 | harmonic, below the first | value | 1.5 | 0.022 | 105 | 0.9 |  |
| 64 x 32 | harmonic, below the first | value and gradient | 2.4 | 0.043 | 105 | 1.4 |  |
| 64 x 32 | harmonic, above the first | value | 0.0 | 0.022 | 106 | 0.9 |  |
| 64 x 32 | harmonic, above the first | value and gradient | 2.4 | 0.043 | 106 | 1.4 |  |
| 128 x 64 | static | value | 1.5 | 0.039 | 53 | 3.2 |  |
| 128 x 64 | static | value and gradient | 2.2 | 0.071 | 53 | 4.5 |  |
| 128 x 64 | modal | value | 8.7 | 0.325 | 61 | 52.1 |  |
| 128 x 64 | modal | value and gradient | 8.9 | 0.328 | 61 | 54.4 |  |
| 128 x 64 | harmonic, below the first | value | 1.9 | 0.098 | 106 | 3.5 |  |
| 128 x 64 | harmonic, below the first | value and gradient | 3.0 | 0.197 | 106 | 6.1 |  |
| 128 x 64 | harmonic, above the first | value | 0.0 | 0.100 | 108 | 3.5 |  |
| 128 x 64 | harmonic, above the first | value and gradient | 3.1 | 0.192 | 108 | 6.1 |  |
| 256 x 128 | static | value | 1.8 | 0.122 | 54 | 12.4 |  |
| 256 x 128 | static | value and gradient | 2.6 | 0.244 | 54 | 17.9 |  |
| 256 x 128 | modal | value | 10.5 | 1.543 | 59 | 207.1 |  |
| 256 x 128 | modal | value and gradient | 10.0 | 1.600 | 59 | 216.1 |  |
| 256 x 128 | harmonic, below the first | value | 2.2 | 0.303 | 108 | 13.7 |  |
| 256 x 128 | harmonic, below the first | value and gradient | 3.6 | 0.644 | 108 | 24.2 |  |
| 256 x 128 | harmonic, above the first | value | 0.0 | 0.309 | 108 | 13.7 |  |
| 256 x 128 | harmonic, above the first | value and gradient | 3.4 | 0.626 | 108 | 24.2 |  |
| 24 x 8 x 8 | static | value | 1.4 | 0.022 | 45 | 2.8 |  |
| 24 x 8 x 8 | static | value and gradient | 2.1 | 0.045 | 45 | 3.5 |  |
| 24 x 8 x 8 | modal | value | 8.6 | 0.329 | 48 | 23.5 |  |
| 24 x 8 x 8 | modal | value and gradient | 8.5 | 0.305 | 48 | 32.4 |  |
| 24 x 8 x 8 | harmonic, below the first | value | 1.8 | 0.056 | 89 | 2.5 |  |
| 24 x 8 x 8 | harmonic, below the first | value and gradient | 3.4 | 0.113 | 89 | 4.0 |  |
| 24 x 8 x 8 | harmonic, above the first | value | 0.0 | 0.060 | 96 | 2.5 |  |
| 24 x 8 x 8 | harmonic, above the first | value and gradient | 3.0 | 0.121 | 96 | 4.0 |  |
| 48 x 16 x 16 | static | value | 1.9 | 0.126 | 47 | 12.2 |  |
| 48 x 16 x 16 | static | value and gradient | 2.8 | 0.248 | 47 | 20.3 |  |
| 48 x 16 x 16 | modal | value | 11.9 | 2.809 | 52 | 175.3 |  |
| 48 x 16 x 16 | modal | value and gradient | 11.8 | 2.856 | 52 | 260.0 |  |
| 48 x 16 x 16 | harmonic, below the first | value | 2.6 | 0.298 | 93 | 11.9 |  |
| 48 x 16 x 16 | harmonic, below the first | value and gradient | 4.1 | 0.661 | 93 | 26.6 |  |
| 48 x 16 x 16 | harmonic, above the first | value | 0.0 | 0.321 | 100 | 11.9 |  |
| 48 x 16 x 16 | harmonic, above the first | value and gradient | 4.4 | 0.698 | 100 | 26.6 |  |

## A response curve: reduced model against full solves (200 frequencies up to the last mode)

"Break-even": the number of frequencies from which the reduced model takes less time, counting the
modal analysis and the basis, without compilation. A study that already has the modes pays only the
basis. The reduced curve is an approximation; the share of frequencies with an error bound within 1 %,
away from resonances, is in the last column.

| Cells | Modes | Modal analysis (s) | Basis (s) | Reduced, each (s) | Full, each (s) | Break-even | Trusted share |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 x 32 | 4 | 0.075 | 0.042 | 0.00008 | 0.022 | 6 | 0.43 |
| 128 x 64 | 4 | 0.311 | 0.197 | 0.00038 | 0.100 | 6 | 0.42 |
| 256 x 128 | 4 | 1.544 | 0.646 | 0.00105 | 0.309 | 8 | 0.42 |
| 24 x 8 x 8 | 5 | 0.325 | 0.107 | 0.00024 | 0.060 | 8 | 0.47 |
| 48 x 16 x 16 | 5 | 2.829 | 0.663 | 0.00108 | 0.321 | 11 | 0.47 |
