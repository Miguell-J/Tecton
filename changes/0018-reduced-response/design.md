# 0018: Design

`src/tecton/physics/modules/reduced_response.py` (new). The basis `V` holds the known modes and the part
of the static state they do not represent, normalised so that `V^T K V = I`. `V^T M V` is diagonalised
once; each frequency then costs a division per mode.

## A bound on the error

Found while writing this change; it is a consequence of alternative L, not another method. The known
modes satisfy the full equations exactly, so the error lies in the modes left out, for which
`1 - w^2 mu_i` is at least `1 - w^2 mu_(n+1)`. With `r` the residual in the full equations:

    |r| in the norm of K^-1  <=  error in the energy norm  <=  the same / (1 - w^2 mu_(n+1))

and `|r|` in that norm is `w^2 |a_s| beta`: `a_s` is the coefficient of the static state, `beta` one number
per design, obtained with a second static solve. The bound needs `w` below the first mode left out.

It assumes exact modes. They are accurate to 1e-7 in the residual, so a bound below about 1e-6 is not to be
read literally.

| Choice | Value | Reason |
| :--- | :--- | :--- |
| "Trusted" | below the first mode left out, at least 0.02 away from every known resonance, and bound up to 1 % (`rtol`) | The owner may prefer another tolerance; it is an argument |
| The residual reported | Euclidean, relative to the force, with the operators applied to the approximate state | Condition 7: it does not rest on the theory above |

The Euclidean residual is a pessimistic measure: in the prototype it is 0.1 to 0.5 where the error is 1 %
(`evidence/prototype.txt`). Both are given; `trusted` uses the bound.

## Verification

| Test in `tests/test_reduced_response.py` | What it shows |
| :--- | :--- |
| `test_curve_against_full_solves` | Two structures, frequencies between all known resonances: the measured error lies between the two bounds; the residual is that of the full operators |
| `test_static_state_is_exact_and_matters` | At rest the approximation is exact, though the modes alone carry almost nothing |
| `test_frequencies_out_of_range_are_not_trusted` | Near a resonance, beyond the known modes, and above the tolerance |
| `test_force_that_excites_only_known_modes` | The degenerate case, with no static part left |
| `test_gradient_through_the_reduced_model_is_refused` | An error, not a silent zero |
