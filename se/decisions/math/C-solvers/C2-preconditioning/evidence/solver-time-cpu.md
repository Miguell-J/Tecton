# Time of one physics evaluation: diagonal against multigrid preconditioner

Device `cpu:0`, JAX 0.12.1, Linux-7.0.0-1018-aws-x86_64-with-glibc2.43. One evaluation is the compliance and its adjoint gradient: one forward and one adjoint solve, conjugate gradients, relative tolerance 1e-10, material exponent 3. Design: a frame of solid bars in near-void material. Times are the best of 3 calls after the first; the first call includes compilation.

| Case | Levels | Iterations, diagonal | Iterations, multigrid | Evaluation, diagonal (s) | Evaluation, multigrid (s) | Speed-up | First call, diagonal (s) | First call, multigrid (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| elasticity:120x40 | 4 | 1740 | 110 | 0.373 | 0.104 | 3.6x | 0.9 | 1.8 |
| elasticity:240x80 | 5 | 3190 | 115 | 3.349 | 0.425 | 7.9x | 3.9 | 2.1 |
| elasticity:48x24x24 | 4 | 2280 | 159 | 10.773 | 2.825 | 3.8x | 12.0 | 5.6 |
| diffusion:128x128 | 7 | 663 | 19 | 0.369 | 0.039 | 9.5x | 0.9 | 2.3 |
| diffusion:32x32x32 | 5 | 246 | 22 | 0.472 | 0.164 | 2.9x | 1.5 | 3.5 |

## Notes

- All solves converged and the two preconditioners gave the same compliance.
