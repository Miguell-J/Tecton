# Time of one physics evaluation: diagonal against multigrid preconditioner

Device `cpu:0`, JAX 0.12.1, Linux-7.0.0-1024-azure-x86_64-with-glibc2.43. One evaluation is the compliance and its adjoint gradient: one forward and one adjoint solve, conjugate gradients, relative tolerance 1e-08, material exponent 3. Design: a frame of solid bars in near-void material. Times are the best of 3 calls after the first, compilation apart. Memory is what the compiler reserves for temporaries; the peak of the process, where the device reports it, is in the JSON file.

| Case | Levels | Iterations, diagonal | Iterations, multigrid | Evaluation, diagonal (s) | Evaluation, multigrid (s) | Speed-up | Compile, diagonal (s) | Compile, multigrid (s) | Memory, diagonal (MB) | Memory, multigrid (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| elasticity:120x40 | 4 | 1617 | 90 | 0.213 | 0.057 | 3.7x | 0.5 | 1.4 | 2.5 | 3.7 |
| elasticity:240x80 | 5 | 2999 | 95 | 1.489 | 0.179 | 8.3x | 0.5 | 1.5 | 9.9 | 11.5 |
| elasticity:48x24x24 | 4 | 2054 | 127 | 4.539 | 1.123 | 4.0x | 0.9 | 2.4 | 35.3 | 45.2 |
| diffusion:128x128 | 7 | 580 | 16 | 0.166 | 0.020 | 8.3x | 0.5 | 2.1 | 4.2 | 4.6 |
| diffusion:32x32x32 | 5 | 217 | 18 | 0.170 | 0.074 | 2.3x | 1.0 | 3.2 | 15.0 | 14.8 |

## Notes

- All solves converged and the two preconditioners gave the same compliance.
