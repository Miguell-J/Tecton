# 0015: Design

## Where

| File | Content |
| :--- | :--- |
| `src/tecton/physics/eigen.py` (new, core) | `largest_eigenpairs`: block solver for `M x = mu K x` and its derivative; `aggregate_largest`; `EigenConfig`, `EigenInfo` |
| `src/tecton/physics/materials.py` | `CutoffLinear`: the mass law of alternative E |
| `src/tecton/physics/modules/structural_dynamics.py` (new) | `StructuralDynamics`: mass operator, frequencies, aggregate, energy by cell, assessment; `box_mass` |
| `.github/workflows/measure.yml` | Option `tests`: runs chosen tests on a branch while a change is being written |

The static modules are not touched. `StructuralDynamics` holds a `LinearElasticity` and uses its
stiffness, supports, design mask, precision and preconditioner as they are. It is not a
`PhysicsModule`: that contract states one residual with one solution, and an eigenvalue problem has
neither. ICD-001 stays as it is.

## Where damping enters later

`StructuralDynamics.stiffness` and `.mass` apply `K` and `M` to a field. Damping is a third method of
the same form. The equation of change 0017, `(K + i w C - w^2 M) u = f`, is a combination of the
three. Nothing here has to be rebuilt, and nothing unused is written now.

## The solver

LOBPCG: at each step the best vectors are sought in the space of the current modes, the
preconditioned residuals, and the previous step. The problem is solved for `mu = 1/w^2`, so a
semidefinite mass is harmless: its kernel sits at `mu = 0`, the far end of the spectrum.

- **Acceptance.** `|M x - mu K x| / |M x| <= 1e-7` for each mode used, and `|x_i K x_j - d_ij| <= 1e-7`.
  Both are computed again with the operators at the end. During the iteration they come from
  recurrences, which drift; when these say "converged", the products are recomputed and the test is
  repeated. The 1e-7 was chosen from the prototype: at 128 x 64 cells the true residual stops falling
  near 2e-8.
- **Error of the frequency.** Quadratic in the residual: far below the discretisation error.
- **Failure.** Modes and values are NaN and a message gives iterations, worst residual and
  orthogonality. The training loop then stops, as with any lost solve.

## Choices inside the decision

Each can be changed by an argument. The owner may want to look at the first two.

| Choice | Value | Reason |
| :--- | :--- | :--- |
| Two frequencies are "close" when their `mu` differ by less than | 1 % (`cluster_rtol`) | 0.5 % in frequency. Members of a group are linked one to the next |
| Largest number of modes when completing a group | 12 (`max_modes`) | Sizes 4, 8, 12, each tried only when the group is cut |
| Guard vectors | 2 | The first tells whether the group ended; it is converged to 1e-3 |
| A mode is false when | more than half of its strain energy is in cells of density below 0.1 | The measure of change 0013 |
| The result rests on leftover material when | the aggregate differs by more than 25 % from that of the design emptied below density 0.5 | See the next section |
| A result is valid when | converged, last group complete, no false mode among those used, and the check above passes | Strict on purpose: change 0016 may show that a softer rule is needed |

## The energy share is not enough

Found by measuring with the engine (`evidence/modal-first-run.md`, section 3). The triangle with 12 % of
material left in the void vibrates at 0.062, where the structure itself is at 0.729, and the assessment
said "valid". The false mode lives in cells of density 0.12, above the 0.1 below which energy was counted.
Moving that threshold does not help: with 0.5, many sound modes of structures one or two cells thick
are called false, because the interface itself lies between 0.1 and 0.5.

| Rule, 360 modes of drawn designs with p = 3 | False modes missed, of 174 | Sound modes called false, of 186 |
| :--- | ---: | ---: |
| Strain energy below density 0.1 | 130 | 4 |
| Strain energy below density 0.3 | 26 | 21 |
| Strain energy below density 0.5 | 5 | 43 |
| Kinetic energy below density 0.5 | 0 | 55 |

"False" here means that no mode of the structure with the void cut away matches in shape and, to 15 %,
in frequency (`evidence/energy_shares.py`).

So the second check asks the question directly: does the frequency survive when everything that will not
be in the part is emptied? The level 0.5 is that of the surface that is exported. On 60 drawn designs
(16 to 64 cells across, 0 to 40 % left; `evidence/cleared_design.py`) the ratio is 0.80 to 1.00 when the first mode is sound and at
most 0.61 when it is false. The limit 0.75 lies between. It is calibrated on two drawn structures only;
change 0016 will show it on designs of real studies. The check costs a second analysis and is made on
results, not at every step of an optimisation.

## Known limits

- **The aggregate jumps when the number of modes changes.** A design that moves so that a fifth mode
  joins the last group adds the term `mu_5^8` to the sum. The aggregate frequency then drops at once by
  1.4 % if all five are equal, the worst case, and by 1e-6 if the last is at twice the first
  frequency. The gradient is right on each side. Change 0016 records the
  number of modes at every iteration, so that this can be seen if it matters.
- **A single frequency has no derivative where it crosses another.** `frequencies` is for reading;
  `aggregate_frequency` is for optimising.
- **The derivative of a mode is refused**: NaN and a message, never a silent zero.

## Verification (DR-0007, section 8)

| Test | What it shows |
| :--- | :--- |
| `test_materials.py::test_mass_law_joins_value_and_slope_at_the_cut` | The law: value, slope, limits, monotone |
| `test_eigen.py` | Dense pencils of known spectrum with singular mass; groups completed or reported; failure reported; derivative against an independent dense solver, with equal values, the same from two starting blocks; memory |
| `test_structural_dynamics.py` | Bar, beam, mast with a double frequency, mass at the end; random designs against an independent sparse assembly; energies; false modes |
| `test_adjoint_gradients.py::test_modal_gradient_*` | Aggregate frequency against central differences on 12 cells, 2D and 3D, separate and double |

References are not produced by the code under test: exact solutions, the Timoshenko beam, and
`tools/vibration_prototype.py`, which assembles its own matrices and uses the direct solver of SciPy.
