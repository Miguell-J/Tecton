# Vibration: what the decision DR-0007 needs to know

Made with `tools/vibration_prototype.py --full`; NumPy 2.4.4, SciPy 1.18.1, Windows. Bilinear elements, consistent mass, plane stress
unless said otherwise. No optimisation is run: the designs are drawn by hand.

## 1. Known frequencies

Angular frequency of the first mode. Bar: axial, exact pi/2 per unit length. Beam: length 20
heights; the Timoshenko value includes shear and rotary inertia, the Euler-Bernoulli one not.

| Case | Cells | Computed | Reference | Relative error |
| :--- | :--- | ---: | ---: | ---: |
| Bar | 8 x 2 | 1.573321 | 1.570796 | +1.6e-03 |
| Bar | 16 x 2 | 1.571427 | 1.570796 | +4.0e-04 |
| Bar | 32 x 2 | 1.570954 | 1.570796 | +1.0e-04 |
| Beam | 80 x 4 | 2.572861e-03 | 2.532495e-03 | +1.6e-02 |
| Beam | 160 x 8 | 2.543836e-03 | 2.532495e-03 | +4.5e-03 |
| Beam | 320 x 16 | 2.536412e-03 | 2.532495e-03 | +1.5e-03 |

Euler-Bernoulli for the same beam: 2.537465e-03.

## 2. Modes that live in the void

Two structures in a 2 x 1 box, 96 x 48 cells, six lowest modes: a braced cantilever that
fills the box, and a short thick triangle that leaves half of it empty. A mode is false when most
of its strain energy sits in cells with density below 0.1. The ratio compares the first
frequency with that of the same structure after every cell below that density is removed.

The rows follow the schedule of the example studies: interface 3 cells and no penalisation at
the first outer iteration, 1 cell and full penalisation from the eighth on. The last rows add a
uniform background density (haze) at full penalisation: a design that has not cleared its void.

Each entry: false modes among six, then the frequency ratio; **bold** when the first mode is false.

| Structure | Outer | Interface | Haze | SIMP, linear mass | SIMP, mass cut below 0.1 | RAMP, linear mass | RAMP, mass cut below 0.1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| braced | 0 | 3.00 | 0 | 0, 1.01 | 0, 1.03 | 0, 1.01 | 0, 1.03 |
| braced | 2 | 2.17 | 0 | 0, 0.99 | 0, 1.01 | 0, 1.00 | 0, 1.02 |
| braced | 4 | 1.57 | 0 | 0, 0.99 | 0, 1.00 | 0, 1.01 | 0, 1.02 |
| braced | 6 | 1.13 | 0 | 0, 0.99 | 0, 1.00 | 0, 1.01 | 0, 1.02 |
| braced | 8 | 1.00 | 0 | 0, 0.99 | 0, 1.00 | 0, 1.02 | 0, 1.02 |
| braced | 8 | 1.00 | 0.02 | 4, 0.97 | 0, 1.00 | 0, 1.02 | 0, 1.05 |
| braced | 8 | 1.00 | 0.05 | 4, 0.94 | 2, 0.99 | 0, 1.00 | 0, 1.06 |
| braced | 8 | 1.00 | 0.09 | 4, 0.93 | 4, 0.94 | 1, 0.97 | 0, 0.98 |
| triangle | 0 | 3.00 | 0 | 0, 0.96 | 0, 1.00 | 0, 0.96 | 0, 1.00 |
| triangle | 2 | 2.17 | 0 | 2, 0.98 | 0, 1.00 | 0, 0.98 | 0, 1.00 |
| triangle | 4 | 1.57 | 0 | 3, 0.98 | 0, 1.00 | 0, 0.99 | 0, 1.00 |
| triangle | 6 | 1.13 | 0 | 3, 0.99 | 0, 1.00 | 0, 1.00 | 0, 1.00 |
| triangle | 8 | 1.00 | 0 | 3, 0.99 | 0, 1.00 | 0, 1.00 | 0, 1.00 |
| triangle | 8 | 1.00 | 0.02 | **6, 0.05** | 2, 1.00 | **5, 0.23** | 0, 1.00 |
| triangle | 8 | 1.00 | 0.05 | **6, 0.04** | **6, 0.13** | **5, 0.21** | **3, 0.64** |
| triangle | 8 | 1.00 | 0.09 | **6, 0.06** | **6, 0.06** | **5, 0.21** | **5, 0.22** |

## 3. Coincident frequencies

Square cantilever, 12 x 4 x 4 cells, uniform density 0.7. Its six lowest frequencies squared,
relative to the first: 1.0000, 1.0000, 8.1112, 21.1885, 21.1885, 24.0159.
Largest relative difference between the derivative formula and central finite differences over
6 cells; exponent 8, step 0.0001.

| Quantity | Largest difference |
| :--- | ---: |
| lowest frequency alone | 7.0e-01 |
| p-norm of 1 mode | 7.0e-01 |
| p-norm of 2 modes | 2.2e-08 |
| p-norm of 4 modes (cuts the second pair) | 2.2e-08 |
| p-norm of 5 modes | 2.2e-08 |

## 4. Cost of the lowest modes

Braced cantilever, interface one cell, mass cut below 0.1. Block method (LOBPCG) for the largest
mu in M x = mu K x, random start, stopped when every wanted residual is below 1e-6 of mu |K x|.
One iteration applies K, M and the preconditioner to the whole block. For comparison, the
iterations of one static solve to 1e-8. `limit` means it was not reached in 400 iterations.

| Cells | Wanted | Block | Iterations, diagonal | Iterations, multigrid | Error of the first, multigrid | One static solve, multigrid |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 x 16 | 1 | 2 | limit | 24 | 5e-13 | 26 |
| 32 x 16 | 4 | 6 | 175 | 20 | 4e-13 | 26 |
| 64 x 32 | 1 | 2 | limit | 35 | 5e-14 | 34 |
| 64 x 32 | 4 | 6 | limit | 28 | 2e-13 | 34 |
| 128 x 64 | 1 | 2 | limit | 49 | 2e-12 | 39 |
| 128 x 64 | 4 | 6 | limit | 37 | 2e-12 | 39 |
| 256 x 128 | 1 | 2 | limit | 43 | 4e-12 | 41 |
| 256 x 128 | 4 | 6 | limit | 44 | 4e-12 | 41 |

## 5. Harmonic response

(K - w2 M) u = f on the braced cantilever, 128 x 64 cells, undamped, tip load. MINRES with the
multigrid cycle of K as preconditioner, to a true residual of 1e-8. Resonances, as squared
frequency over the first: 1.00, 2.40, 12.14, 12.50, 18.31, 37.38.

| Squared frequency over the first | Negative directions | Iterations | True residual | Tip response against static |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 38 | 1e-08 | +1.00 |
| 0.5 | 0 | 40 | 5e-09 | +1.24 |
| 0.9 | 0 | 42 | 5e-09 | +2.78 |
| 0.99 | 0 | 45 | 5e-09 | +19.19 |
| 1.01 | 1 | 45 | 5e-09 | -17.22 |
| 1.1 | 1 | 42 | 5e-09 | -0.81 |
| 2 | 1 | 43 | 5e-09 | +1.75 |
| 5 | 2 | 42 | 5e-09 | +0.45 |
| 10 | 2 | 47 | 5e-09 | +1.07 |

## 6. Many frequencies from one projected problem

The harmonic problem of section 5 on the same design (16640 unknowns), projected on a basis V of a
few vectors: V'(K - w2 M)V a = V'f. Relative error of the state in the energy norm, against a direct
solve. The static state is the solution at frequency zero.

| Squared frequency over the first | 6 modes | 12 modes | 6 modes and static | 12 modes and static |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 6.8e-01 | 6.6e-01 | 5.7e-13 | 5.7e-13 |
| 0.5 | 5.2e-01 | 5.1e-01 | 7.1e-04 | 2.2e-04 |
| 0.9 | 1.5e-01 | 1.5e-01 | 3.8e-04 | 1.2e-04 |
| 1.1 | 1.5e-01 | 1.5e-01 | 4.6e-04 | 1.5e-04 |
| 2 | 2.3e-01 | 2.3e-01 | 1.3e-03 | 4.0e-04 |
| 5 | 6.7e-01 | 6.5e-01 | 9.5e-03 | 2.9e-03 |
| 10 | 3.5e-01 | 3.4e-01 | 1.0e-02 | 3.1e-03 |
| 20 | 7.5e-01 | 7.1e-01 | 5.1e-02 | 1.4e-02 |

