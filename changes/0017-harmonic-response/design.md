# 0017: Design

`src/tecton/physics/modules/harmonic_response.py` (new). It is a `PhysicsModule`: its residual is
`K u - w^2 M u - f`, linear in `u`, so the solve, the adjoint, the messages and the acceptance rule of
the engine are used as they are. `K` and `M` come from `StructuralDynamics` (change 0015).

| Choice | Value | Reason |
| :--- | :--- | :--- |
| Krylov method | MINRES | Symmetric, indefinite above the first resonance (DR-0007, section 4.4) |
| Preconditioner | the cycle of `K` | Positive definite, as MINRES requires; 38 to 47 iterations in the prototype |
| Frequency and force | coupled inputs `angular_frequency` and `force` | They can be traced and differentiated; changing them compiles nothing |
| Functionals | `f.u` and the weighted mean of `u^2` | `f.u` changes sign at each resonance and is meant for use below the first |
| "Too close" to a resonance | `min abs(1 - w^2/w_i^2)` below 0.02 (`min_margin`) | About 1 % in frequency. The part of the mode is then more than 50 times its static value |

**Why the solve cannot judge.** At a relative distance of 1e-3 from a resonance MINRES still converges,
and returns a correct and useless amplitude. The numbers `1 - w^2 mu_i` are the eigenvalues of
`K^-1 (K - w^2 M)`, so the modal analysis already knows how close to singular the system is.
`resonance` returns that distance, the mode, and whether a resonance below `w` may lie among the modes
that were not computed. A study must check it; the solve alone does not refuse.

**Where damping enters.** `residual` gains the term `i w C u` and the state becomes complex, or twice as
large in real numbers. The contract, the two operators and the resonance measure stay.

## Studies

| `examples/ex06_vibration.py` | Objective | Constraints |
| :--- | :--- | :--- |
| `--objective response --drive 0.08` | mean square displacement of the region of the mass | material up to 40 % |
| `--objective material --drive 0.05 0.08 --limit 150` | material | amplitude up to 150 at each frequency; material up to 40 % |

The limit of 150 was chosen before the first full run, from the amplitude of 117 that the first study
reaches with all the material. Several frequencies are solved one after another with `lax.map`, which
compiles the solve once. Acceptance: the criteria of change 0016, the amplitude reduced or within the
limit (1 %), and every driving frequency below the first resonance and `safe`.

## Verification (DR-0007, section 8)

| Test in `tests/test_harmonic_response.py` | What it shows |
| :--- | :--- |
| `test_response_against_a_direct_solve` | 2D and 3D, at rest, below, between and above resonances, against matrices assembled elsewhere and a direct solver |
| `test_response_is_the_sum_over_the_modes` | Against all the modes of a small problem |
| `test_zero_frequency_is_the_static_solution` | The limit case |
| `test_derivatives_in_frequency_and_force` | Against closed forms |
| `test_gradient_over_several_frequencies` | The gradient over several frequencies is the mean of those of each one |
| `test_distance_to_a_resonance_is_reported`, `test_exactly_at_a_resonance_nothing_passes_as_a_result` | Condition 6 |
| `test_adjoint_gradients.py::test_harmonic_response_gradient` | Density: 12 cells, 2D and 3D, below the first resonance and between the first two |
