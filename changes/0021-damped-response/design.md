# 0021: Design

`src/tecton/physics/modules/damped_response.py` (new) is a `PhysicsModule`. It holds a `HarmonicResponse` and two
constants. The static, modal and undamped modules are not changed.

| Choice | Value | Reason |
| :--- | :--- | :--- |
| State | one real array, axis 0: part in phase with the force, part a quarter of a cycle away | The contract, the adjoint rule and the messages work on real arrays; the two parts go through the operators and the cycle together |
| Krylov method | COCR (alternative H), in `physics/adjoint.py` | Reads axis 0 of every array of the unknown as real and imaginary parts. The transposed system of the adjoint is the conjugate one, also complex symmetric: the same method serves |
| Preconditioner | the cycle of `K` on each part | As measured |
| Damping constants | coupled inputs `mass_damping`, `stiffness_damping`; `ProportionalDamping.from_ratio` gives them | They can be traced and differentiated |
| Constants during a study | fixed numbers | Tied to the frequencies of the design they would change with it, and so would the meaning of the ratio |
| Dependence on the damping value | derivative of the logarithm of the result in the logarithm of both constants | The number of alternative J: near 0 far from a resonance, -1 for the amplitude at one |

**What "safe" means with damping.** `resonance` returns the same four numbers. `margin` stays as information.
`safe` asks for converged modes and for no unknown resonance below the frequency.

**Reduced response.** `reduce_response` accepts either response. Each coefficient is divided by
`(1 - w^2 mu) + i w (beta + alpha mu)`. The smallest modulus of that number over the modes left out is the
distance from the origin to a segment, in closed form. The undamped arithmetic is not touched.

**"Damping zero: the undamped result, to the last digit" (DR-0009, section 8).** Read as: a study without
damping runs `HarmonicResponse` and MINRES, as before, and the baseline shows it. `DampedResponse` with both
constants at zero uses another method, so it agrees to the tolerance of the solves, and that is tested too.

## Studies

Both under a unit force on the fixed mass, 40 % of material, the objective being the mean of the squared
amplitude over the band. Chosen before the first run:

| Id | Band | Ratio | Why |
| :--- | :--- | ---: | :--- |
| `ex06-band` | 0.03 to 0.10, 15 frequencies | 2 % | Contains the first resonance of the three initial designs of change 0016 (0.031, 0.051, 0.086). The design can leave it |
| `ex06-through` | 0.10 to 0.20, 21 frequencies | 5 % | Contains the highest first resonance that change 0016 reached (0.146). The design can probably not leave it |

The ratio holds at the two ends of the band. The frequencies of the second are 0.005 apart, less than the
width of its peaks.

Acceptance: volume, checkerboard, one piece and valid modal result, as in change 0017; the root mean square
amplitude over the band lower than that of the initial design; every frequency of the force accepted by
the rule of alternative J; and the root mean square over a fine sweep of the band, made with the reduced
response, trusted everywhere and at most 10 % above that at the chosen frequencies. The last criterion is
there because a study can hide a peak between two of its frequencies.

## Verification (DR-0009, section 8)

| Test | What it shows |
| :--- | :--- |
| `test_damped_response.py::test_response_against_a_direct_solve` | 2D and 3D, at rest, below, at and above resonances |
| `::test_response_is_the_sum_over_the_modes` | Against all the modes of a small problem |
| `::test_one_mode_at_its_resonance` | `1/(2 zeta)` times the static value, a quarter of a cycle late |
| `::test_power_in_equals_power_lost` | Energy balance over a cycle |
| `::test_zero_damping_is_the_undamped_response` | The limit case |
| `::test_derivatives_against_closed_forms` | Frequency and both constants |
| `::test_the_two_solvers_agree`, `::test_a_lost_solve_is_reported` | COCR against GMRES; failure |
| `::test_near_a_resonance_the_result_is_accepted_with_its_dependence` | Alternative J |
| `::test_dependence_on_the_damping_value` | Against finite differences and against one mode |
| `::test_reduced_curve_through_the_resonances` | Error within the bound, resonances included |
| `test_adjoint_gradients.py::test_damped_response_gradient` | Density: 12 cells, 2D and 3D, below and at a resonance |
| `test_krylov_implicit.py::test_cocr_*` | The method alone: dense reference, transposed system, breakdown |
