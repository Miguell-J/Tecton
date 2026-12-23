# Vibration

## Purpose

The lowest natural frequencies of an elastic structure, one smooth function of them with its gradient,
the response to a harmonic force, exact and reduced, and what must be known before trusting each.
Written with changes 0015 to 0018, on decision DR-0007, and 0021, on decision DR-0009.

The problem is `K(rho) x = w^2 M(rho) x`, solved as `M x = mu K x` with `mu = 1/w^2`. Quantities are
dimensionless (DR-0003, section 9). The natural frequencies are those without damping. Studies that raise a
frequency: change 0016.

## Requirement: mass law (TEC-VIB-001)

The mass of a cell shall be its density above 0.1 and `6e5 rho^6 - 5e6 rho^7` below, continuous in
value and slope.

### Scenario: around the cut
- Given densities just below and just above 0.1
- When mass and slope are computed
- Then both agree on the two sides, the mass is 0 at density 0 and 1 at density 1, and it never decreases

## Requirement: what a converged mode satisfies (TEC-VIB-002)

Each mode returned as converged shall have a residual `|M x - mu K x| / |M x|` of at most 1e-7 and be
orthogonal to the others to 1e-7, both computed from the operators.

### Scenario: singular mass
- Given a stiffness and a singular mass with known frequencies
- When the four lowest modes are requested
- Then the values agree to 1e-12 and an independent computation of the residual gives the reported one

## Requirement: a lost analysis says so (TEC-VIB-003)

An analysis that does not converge shall return values that are not finite and print its iterations,
its largest residual and its orthogonality.

### Scenario: too few iterations
- Given a limit of two iterations
- When the aggregate and its gradient are computed
- Then both are not finite and one message is printed

## Requirement: known frequencies (TEC-VIB-004)

### Scenario: bar
- Given a clamped bar on 8, 16 and 32 cells
- When its first axial frequency is computed
- Then the error against `pi/2` falls four times per refinement

### Scenario: bar with a mass at the end
- Given a mass at the free end equal to that of the bar
- When the first frequency is computed
- Then it satisfies `w tan w = 1` to 2e-3

### Scenario: beam
- Given a clamped beam of length 20 heights with 8 cells across
- When the first bending frequency is computed
- Then it is within 0.6 % of the Timoshenko value

### Scenario: any design
- Given random densities on both sides of the mass cut, in 2D and in 3D
- When the frequencies are computed
- Then they agree to 1e-9 with an independent assembly and a direct solver

## Requirement: groups of close frequencies (TEC-VIB-005)

When the last requested mode belongs to a group of equal or close frequencies, the whole group shall
be computed up to a stated limit, and reported as incomplete beyond it.

### Scenario: square mast
- Given a mast of square section, whose bending frequencies come in pairs, and four requested modes
- When the fourth and the fifth frequencies are equal
- Then five modes are used

### Scenario: beyond the limit
- Given a limit of one mode and a double lowest frequency
- When the analysis is assessed
- Then the group is reported as incomplete and the result as not valid

## Requirement: aggregate frequency and its gradient (TEC-VIB-006)

The aggregate frequency shall not exceed the lowest one, and its gradient shall agree with central
finite differences to a relative 1e-4.

### Scenario: double lowest frequency
- Given a square mast and a change of density in one cell, which separates the pair
- When the gradient is compared with finite differences on 12 cells
- Then the relative error is below 1e-4

### Scenario: another base of the same group
- Given equal frequencies and two different random starts
- When the gradient is computed from each
- Then the two agree

## Requirement: memory (TEC-VIB-007)

### Scenario: ten times more iterations
- Given two limits on the iterations, one ten times the other
- When the gradient is compiled
- Then the temporary memory is the same

## Requirement: false modes (TEC-VIB-008)

An analysis shall report the share of strain energy of every mode in cells of density below 0.1, and
the ratio of the aggregate frequency to that of the same design with every cell below density 0.5
emptied. It shall mark the result as not valid when a share exceeds one half or the two frequencies
differ by more than 25 %, and shall not remove any mode.

### Scenario: cleared void
- Given two structures with an empty void, one of them along the continuation from p = 1 to 3
- When the six lowest modes are computed
- Then none is false

### Scenario: leftover material
- Given the same triangle with 5 % of material left in the void
- When the four lowest modes are computed
- Then the first is reported as false, it is still in the list, and the result is not valid

### Scenario: leftover material denser than 0.1
- Given the same triangle with 12 % or 30 % of material left in the void
- When the result is assessed
- Then no energy share exceeds one half, the ratio to the emptied design is below 0.2, and the result is not valid

## Requirement: frequency studies (TEC-VIB-009)

A frequency study shall record, at every outer iteration, the frequencies, the number of modes used and
the share of energy of each in leftover material, and shall not be accepted when the modal result of its
final design is not valid.

### Scenario: a miniature study
- Given the example of change 0016 on a coarse grid
- When it runs for three outer iterations
- Then its history has the three quantities at each of them

### Scenario: a result that is not valid
- Given a study whose assessment is made impossible to pass
- When it ends
- Then the criterion "valid modal result" fails and the study is not accepted

## Requirement: harmonic response (TEC-VIB-010)

The amplitude `u` with `(K - w^2 M) u = f` shall agree with a direct solution of independently assembled
matrices to a relative 1e-5.

### Scenario: on both sides of the resonances
- Given a random design in 2D or 3D and a force at the tip
- When the response is computed at rest, below the first resonance, between the first two and above the third
- Then each agrees with the direct solution

### Scenario: sum over the modes
- Given all the modes of a small problem
- When the response is computed between two resonances
- Then it is the sum of `x_i (x_i . f) / (w_i^2 - w^2)`

## Requirement: gradient of the response (TEC-VIB-011)

### Scenario: indefinite operator
- Given a frequency between the first two resonances
- When the gradient in the density is compared with finite differences on 12 cells
- Then the relative error is below 1e-4

## Requirement: distance to a resonance (TEC-VIB-012)

### Scenario: near a resonance
- Given a frequency at a relative distance of 1e-3 from the second resonance
- When the response is computed
- Then the solve converges, the distance and the mode are reported, and the frequency is not marked as safe

### Scenario: beyond the known modes
- Given a frequency above the first mode that was not computed
- When its distance is asked for
- Then it is reported as not covered

### Scenario: the same frequency with damping
- Given a frequency at a relative distance of 1e-3 from a resonance
- When its distance is asked for with and without damping
- Then the distance is the same, and the frequency is marked as safe only with damping

## Requirement: error of the reduced response (TEC-VIB-013)

### Scenario: curve
- Given two structures, their lowest modes and the static state
- When the reduced and the full response are compared between all known resonances
- Then the error in the energy norm is within the reported bound

## Requirement: range of the reduced response (TEC-VIB-014)

### Scenario: out of range
- Given a frequency near a resonance and one beyond the known modes
- When the curve is computed
- Then neither is marked as trusted

### Scenario: gradient
- Given an objective that uses the reduced response
- When its gradient in the density is asked for
- Then an error says to use the full response

## Requirement: damped response (TEC-VIB-015)

With `C = alpha M + beta K`, the complex amplitude `u` with `(K - w^2 M + i w C) u = f` shall agree with a
direct solution of independently assembled matrices to a relative 1e-5.

### Scenario: through the resonances
- Given a random design in 2D or 3D and a ratio of 2 % at the first and the fourth frequency
- When the response is computed at rest, below, at and above resonances
- Then each agrees with the direct solution

### Scenario: one mode at its resonance
- Given the force `K x_1` at the first natural frequency
- When the response is computed
- Then it is `1/(2 zeta)` times the static one, a quarter of a cycle late

### Scenario: energy over a cycle
- Given any frequency
- When the power given by the force and the power lost by damping are computed
- Then they are equal

## Requirement: no default damping (TEC-VIB-016)

### Scenario: no value stated
- Given a harmonic study without a damping value
- When it runs
- Then the undamped equations are solved, with the method and the acceptance of an undamped study

### Scenario: a value that makes no sense
- Given a ratio outside (0, 1) or a negative constant
- When the response is built
- Then it is rejected

## Requirement: gradient of the damped response (TEC-VIB-017)

### Scenario: at a resonance
- Given a force at the first natural frequency of the design
- When the gradient in the density is compared with finite differences on 12 cells
- Then the relative error is below 1e-4

## Requirement: dependence on the damping value (TEC-VIB-018)

### Scenario: one mode
- Given a force that excites a single mode, at its resonance
- When the dependence of the amplitude is computed
- Then it is -1: one percent more damping, one percent less amplitude

### Scenario: far from a resonance
- Given a frequency at 0.55 of the first resonance
- When the dependence is computed
- Then it is below 0.01 in modulus and agrees with finite differences

## Requirement: error of the damped reduced response (TEC-VIB-019)

### Scenario: curve through the resonances
- Given two structures with 2 % of damping
- When the reduced and the full response are compared at the first three resonances and between them
- Then the error in the energy norm is within the reported bound
