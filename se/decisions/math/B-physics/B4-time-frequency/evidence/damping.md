# Damping: what the decision DR-0009 needs to know

Made with `tools/damping_prototype.py`; NumPy 2.4.4, SciPy 1.18.1,
Windows.
The designs are drawn by hand; no optimisation is run.

## 1. Where damping changes the response

Braced structure, 64 x 32 cells, force at the tip, amplitude at the force. Viscous damping with the
same ratio at the first and the fourth frequency. Frequency over the first; the undamped amplitude
divided by the static one; and the damped amplitude over the undamped one.

| Frequency over the first | Undamped over static | Ratio 0.5 % | Ratio 2 % | Ratio 5 % |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 1.19 | 1.0000 | 0.9998 | 0.9985 |
| 0.8 | 1.93 | 0.9998 | 0.9968 | 0.9807 |
| 0.9 | 3.10 | 0.9990 | 0.9841 | 0.9129 |
| 0.95 | 5.39 | 0.9954 | 0.9342 | 0.7277 |
| 0.99 | 23.49 | 0.8955 | 0.4508 | 0.2019 |
| 1 | inf | 45.2 times static | 11.3 times static | 4.6 times static |
| 1.01 | 21.67 | 0.8938 | 0.4477 | 0.2012 |
| 1.05 | 3.57 | 0.9953 | 0.9334 | 0.7356 |
| 1.1 | 1.26 | 1.0000 | 0.9998 | 0.9982 |
| 1.3 | 0.64 | 1.0012 | 1.0182 | 1.1021 |

## 2. Viscous damping against a constant loss factor

Same structure. Viscous: C = alpha M + beta K with ratio 0.02 at modes 1 and 4.
Loss factor 0.04: the stiffness multiplied by (1 + i eta), which is ratio eta/2 for every mode.
Last column: amplitude at the force, at each resonance, viscous over loss factor.

| Mode | Frequency over the first | Ratio, viscous | Ratio, loss factor | Amplitudes compared |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.00 | 0.0200 | 0.0200 | 1.00 |
| 2 | 1.58 | 0.0166 | 0.0200 | 1.20 |
| 3 | 3.36 | 0.0188 | 0.0200 | 1.00 |
| 4 | 3.76 | 0.0200 | 0.0200 | 1.00 |
| 5 | 4.91 | 0.0239 | 0.0200 | 1.00 |
| 6 | 6.36 | 0.0292 | 0.0200 | 0.86 |
| 7 | 7.49 | 0.0336 | 0.0200 | 1.06 |
| 8 | 8.60 | 0.0380 | 0.0200 | 0.87 |

Up to 0.85 of the first frequency the two amplitudes differ by 2.1e-03 at most.

## 3. Energy lost in the leftover material

Share of the energy dissipated in cells below density 0.1, at the first resonance and at 0.7 of it,
64 x 32 cells, ratio 0.02. "Haze" is a uniform background density. The force is on solid.
In bold: the first mode itself lives in the leftover, which the modal assessment of the engine reports.

| Structure | Haze | Viscous, 0.7 | Viscous, resonance | Loss factor, 0.7 | Loss factor, resonance |
| :--- | ---: | ---: | ---: | ---: | ---: |
| braced | 0 | 0.009 | 0.009 | 0.002 | 0.006 |
| braced | 0.02 | 0.011 | 0.011 | 0.002 | 0.006 |
| braced | 0.05 | 0.030 | 0.025 | 0.004 | 0.008 |
| triangle | 0 | 0.012 | 0.008 | 0.001 | 0.001 |
| triangle | 0.02 | 0.016 | 0.012 | 0.001 | 0.003 |
| **triangle** | 0.05 | 0.085 | 0.937 | 0.006 | 0.710 |

## 4. Cost of one damped solve

Braced structure in 2D and a closed tube in 3D, viscous damping,
relative residual 1e-08, multigrid cycle of K on the real and on the
imaginary part. Iterations; in parentheses, applications of K and M to a pair of real vectors.
The undamped column is one real vector per application: half the work.

- MINRES: the real pair written as a symmetric matrix, [[A, -B], [-B, -A]];
- GMRES (restart 50) and BiCGSTAB: the real pair as [[A, -B], [B, A]], not symmetric;
- COCR: complex arithmetic, short recurrence; not in the engine.

| Cells | Frequency over the first | Ratio | Undamped, MINRES | MINRES | GMRES | BiCGSTAB | COCR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 x 32 | 0.7 | 0.001 | 34 | 172 (172) | 37 (37) | 25 (50) | 34 (35) |
| 64 x 32 | 0.7 | 0.02 | 34 | 178 (178) | 42 (42) | 27 (54) | 34 (35) |
| 64 x 32 | 0.7 | 0.1 | 34 | 181 (181) | 44 (44) | 31 (62) | 35 (36) |
| 64 x 32 | 1 | 0.001 | singular | 219 (219) | 87 (87) | 53 (106) | 41 (42) |
| 64 x 32 | 1 | 0.02 | singular | 202 (202) | 51 (51) | 37 (74) | 38 (39) |
| 64 x 32 | 1 | 0.1 | singular | 191 (191) | 50 (50) | 35 (70) | 36 (37) |
| 64 x 32 | 1.05 | 0.001 | 37 | 188 (188) | 46 (46) | 52 (104) | 37 (38) |
| 64 x 32 | 1.05 | 0.02 | 37 | 194 (194) | 47 (47) | 47 (94) | 37 (38) |
| 64 x 32 | 1.05 | 0.1 | 37 | 191 (191) | 49 (49) | 39 (78) | 36 (37) |
| 64 x 32 | 2 | 0.001 | 36 | 174 (174) | 43 (43) | 52 (104) | 36 (37) |
| 64 x 32 | 2 | 0.02 | 36 | 183 (183) | 46 (46) | 56 (112) | 36 (37) |
| 64 x 32 | 2 | 0.1 | 36 | 185 (185) | 51 (51) | 57 (114) | 36 (37) |
| 128 x 64 | 0.7 | 0.001 | 39 | 220 (220) | 43 (43) | 29 (58) | 39 (40) |
| 128 x 64 | 0.7 | 0.02 | 39 | 225 (225) | 46 (46) | 28 (56) | 39 (40) |
| 128 x 64 | 0.7 | 0.1 | 39 | 229 (229) | 52 (52) | 35 (70) | 39 (40) |
| 128 x 64 | 1 | 0.001 | singular | 272 (272) | 99 (99) | 97 (194) | 47 (48) |
| 128 x 64 | 1 | 0.02 | singular | 250 (250) | 80 (80) | 58 (116) | 43 (44) |
| 128 x 64 | 1 | 0.1 | singular | 241 (241) | 64 (64) | 40 (80) | 40 (41) |
| 128 x 64 | 1.05 | 0.001 | 41 | 236 (236) | 53 (53) | 54 (108) | 41 (42) |
| 128 x 64 | 1.05 | 0.02 | 41 | 242 (242) | 57 (57) | 63 (126) | 41 (42) |
| 128 x 64 | 1.05 | 0.1 | 41 | 239 (239) | 70 (70) | 48 (96) | 41 (42) |
| 128 x 64 | 2 | 0.001 | 41 | 221 (221) | 49 (49) | 64 (128) | 41 (42) |
| 128 x 64 | 2 | 0.02 | 41 | 228 (228) | 55 (55) | 61 (122) | 41 (42) |
| 128 x 64 | 2 | 0.1 | 41 | 232 (232) | 72 (72) | 65 (130) | 41 (42) |
| 24 x 8 x 8 | 0.7 | 0.001 | 38 | 248 (248) | 38 (38) | 24 (48) | 38 (39) |
| 24 x 8 x 8 | 0.7 | 0.02 | 38 | 267 (267) | 38 (38) | 23 (46) | 38 (39) |
| 24 x 8 x 8 | 0.7 | 0.1 | 38 | 274 (274) | 40 (40) | 25 (50) | 38 (39) |
| 24 x 8 x 8 | 1 | 0.001 | singular | 380 (380) | 84 (84) | 45 (90) | 49 (50) |
| 24 x 8 x 8 | 1 | 0.02 | singular | 332 (332) | 50 (50) | 34 (68) | 43 (44) |
| 24 x 8 x 8 | 1 | 0.1 | singular | 305 (305) | 47 (47) | 32 (64) | 40 (41) |
| 24 x 8 x 8 | 1.05 | 0.001 | 41 | 275 (275) | 45 (45) | 43 (86) | 42 (43) |
| 24 x 8 x 8 | 1.05 | 0.02 | 41 | 301 (301) | 46 (46) | 37 (74) | 41 (42) |
| 24 x 8 x 8 | 1.05 | 0.1 | 41 | 296 (296) | 52 (52) | lost | 42 (43) |
| 24 x 8 x 8 | 2 | 0.001 | 42 | 254 (254) | 42 (42) | 46 (92) | 42 (43) |
| 24 x 8 x 8 | 2 | 0.02 | 42 | 279 (279) | 43 (43) | 52 (104) | 42 (43) |
| 24 x 8 x 8 | 2 | 0.1 | 42 | 288 (288) | 48 (48) | 85 (170) | 42 (43) |

## 5. The reduced response with damping

Four modes and the static state, 64 x 32 cells, ratio 0.02. Error in the energy norm against a direct
solve, relative to the reduced response, and the bound of DR-0009, section 4.5.

| Structure | Law | Frequency over the first | Error | Bound |
| :--- | :--- | ---: | ---: | ---: |
| braced | viscous | 0.00 | 3.3e-13 | 0.0e+00 |
| braced | viscous | 0.70 | 4.5e-04 | 4.6e-04 |
| braced | viscous | 1.00 | 8.7e-05 | 9.0e-05 |
| braced | viscous | 1.30 | 1.2e-03 | 1.2e-03 |
| braced | viscous | 1.58 | 2.1e-04 | 2.3e-04 |
| braced | viscous | 4.81 | 9.6e-02 | 1.0e+00 |
| braced | loss factor | 0.00 | 1.1e-12 | 0.0e+00 |
| braced | loss factor | 0.70 | 4.5e-04 | 4.6e-04 |
| braced | loss factor | 1.00 | 8.7e-05 | 9.0e-05 |
| braced | loss factor | 1.30 | 1.2e-03 | 1.3e-03 |
| braced | loss factor | 1.58 | 2.5e-04 | 2.7e-04 |
| braced | loss factor | 4.81 | 9.6e-02 | 1.1e+00 |
| triangle | viscous | 0.00 | 8.3e-14 | 0.0e+00 |
| triangle | viscous | 0.70 | 4.9e-03 | 5.0e-03 |
| triangle | viscous | 1.00 | 9.7e-04 | 9.9e-04 |
| triangle | viscous | 1.30 | 1.7e-02 | 1.7e-02 |
| triangle | viscous | 1.68 | 3.5e-03 | 3.7e-03 |
| triangle | viscous | 3.47 | 5.0e+00 | 5.9e+00 |
| triangle | loss factor | 0.00 | 7.2e-14 | 0.0e+00 |
| triangle | loss factor | 0.70 | 4.9e-03 | 5.0e-03 |
| triangle | loss factor | 1.00 | 9.7e-04 | 9.9e-04 |
| triangle | loss factor | 1.30 | 1.7e-02 | 1.7e-02 |
| triangle | loss factor | 1.68 | 4.0e-03 | 4.3e-03 |
| triangle | loss factor | 3.47 | 5.1e+00 | 6.1e+00 |

Largest error over bound: 0.989.

## 6. The gradient at a resonance

Squared amplitude at the force, |f.u|^2, braced structure, 32 x 16 cells. One adjoint solve with
the same matrix, against central finite differences (step 1e-5) in 10 cells of density above 0.3.

| Law | Ratio | Frequency over the first | Largest relative difference |
| :--- | ---: | ---: | ---: |
| viscous | 0.001 | 0.7 | 2.6e-06 |
| viscous | 0.001 | 1 | 6.2e-06 |
| viscous | 0.001 | 1.3 | 1.7e-06 |
| viscous | 0.02 | 0.7 | 4.1e-06 |
| viscous | 0.02 | 1 | 4.2e-06 |
| viscous | 0.02 | 1.3 | 5.7e-07 |
| loss factor | 0.001 | 0.7 | 1.1e-05 |
| loss factor | 0.001 | 1 | 2.0e-05 |
| loss factor | 0.001 | 1.3 | 7.2e-07 |
| loss factor | 0.02 | 0.7 | 5.8e-06 |
| loss factor | 0.02 | 1 | 8.6e-06 |
| loss factor | 0.02 | 1.3 | 2.9e-06 |
