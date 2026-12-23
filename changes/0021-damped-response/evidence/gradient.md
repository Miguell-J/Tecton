# The gradient at a resonance, and its reference

The first run of `test_damped_response_gradient` failed in 2D at the resonance: 2.0e-3 against a limit of 1e-4.
This measurement (workflow `Measurements`, run 51393948699, a temporary test) asked which side was wrong.

Largest relative difference over the 12 cells of the test, first natural frequency, ratio 2 %. The solves of the
finite differences ask for a relative residual of 1e-12.

| Step of the finite difference | 8 x 4 cells | 6 x 4 x 4 cells |
| ---: | ---: | ---: |
| 1e-3 | 2.7e-2 | 2.4e-3 |
| 1e-4 | 2.6e-4 | 2.4e-5 |
| 1e-5 | 2.9e-6 | 2.0e-6 |
| 1e-6 | 2.0e-3 | 2.3e-5 |
| 1e-7 | 2.6e-4 | 3.8e-4 |

The table is the same to the digits shown with the gradient computed at tolerances 1e-8, 1e-10 and 1e-12.
In every cell the three gradients agree to eight digits or more.

- **The gradient is right.** It does not depend on the tolerance, and it agrees with the differences where they
  are most accurate.
- **From 1e-3 to 1e-5 the difference falls a hundred times per step**, as the error of a central difference does.
- **Below that, rounding decides.** The mean squared amplitude is 2.3e8. One of the 24 evaluations, in cell
  (3, 2), was off by about 1e-10 of it. Divided by a step of 1e-6 this is 0.2 % of that cell's gradient.
- **Why the reference misses 1e-12.** With an amplitude this large the residual cannot be computed to 1e-12 of
  the force in double precision: an estimate is 1e-16 times 4 times the norm of the displacement, 1e5, or 4e-11.

The test uses a step of 1e-5. The number of cells and the limit did not change.

What this says about use: at a resonance, with little damping, the attainable accuracy is lower than for a
static solve. The default tolerance of 1e-8 is above it here. Single precision was not tried.
