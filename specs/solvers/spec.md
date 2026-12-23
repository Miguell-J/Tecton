# Solvers: acceptance and preconditioners

## Purpose

When a solve is accepted, and how the linear systems of the physics modules are preconditioned.
Written with changes 0006, 0007, 0011 and 0012; the rest of the solver behaviour is described by
requirements TEC-ADJ-001 to 006.

## Requirement: one rule for the forward and the adjoint solve (TEC-ADJ-007)

The adjoint solve shall be accepted by the rule of a linear forward solve: the Krylov method
converged, or the true residual is within the acceptance window (`SolverConfig.newton_rtol`)
relative to the right-hand side. Otherwise the gradient shall not be finite and the loss of the
adjoint shall be reported with its iterations and residual. (Decision DR-0005, alternative B.)

### Scenario: the adjoint stalls inside the window
- Given a symmetric positive definite system and an adjoint solver that stops at the rounding floor without meeting its own tolerance
- When the gradient is computed
- Then it is finite and equals the gradient of a tighter solve to a relative 1e-8

### Scenario: the adjoint stalls beyond the window
- Given an adjoint solver limited to three iterations on the same system
- When the gradient is computed
- Then the value is finite, the gradient is not, and a message names the adjoint and its iterations

### Scenario: the state is what was lost
- Given a forward solver limited to three iterations
- When the gradient is computed
- Then neither is finite and no message blames the adjoint

## Requirement: a lost solve names its origin (TEC-ADJ-010)

A solve that is lost shall be reported with its origin: linear forward solve, Newton iteration, fixed
point between modules, adjoint of one module, or adjoint of the coupled system. (Decision DR-0005,
section 9.)

### Scenario: five ways to lose a solve
- Given a solve of each kind limited so that it cannot converge
- When it is made
- Then the result is not finite and exactly one message names the kind, with its iterations and residual

### Scenario: inside a study
- Given a study whose state, or whose gradient alone, is lost
- When the training loop stops
- Then the error says which of the two it was

## Requirement: default accuracy of a solve (TEC-ADJ-009)

In double precision the default relative tolerance of a Krylov solve, forward or adjoint, shall be
1e-8 and the default acceptance window 1e-7. In single precision they shall be 1e-5 and 1e-4.
(Decision DR-0006, alternative B.) A module accepts its own tolerance through `krylov`, and the flow
module its own Newton target through `newton_rtol`.

### Scenario: nothing is configured
- Given a symmetric positive definite system in double precision and a solver with no tolerance given
- When it is solved
- Then it is converged with a true residual at most 1e-8 of the right-hand side, in fewer iterations than at 1e-10

## Requirement: a fixed reference for the Newton target (TEC-ADJ-008)

The target of the Newton iteration of a nonlinear module shall be relative to the residual of the
initial state of the module, whatever state the iteration starts from. (Decision DR-0005,
alternative F.)

### Scenario: started from its own solution
- Given a Navier-Stokes problem that converged
- When it is solved again from its solution
- Then it is converged after zero iterations and returns the same state

### Scenario: started from near the solution
- Given the solution moved by a relative 1e-5
- When the problem is solved from there
- Then it converges to the first solution

### Scenario: no solution
- Given an equation without a real root and a reference state
- When it is solved
- Then it is reported as not converged

## Requirement: multigrid where it applies, chosen at construction (TEC-PRE-001)

The elasticity and diffusion modules shall precondition conjugate gradients with the multigrid
cycle when the grid can be coarsened, the supports survive on a coarser grid and the coarsest level
fits its size limit, and with the diagonal preconditioner otherwise or when the diagonal one is
requested; the choice shall be made when the module is built. (Decision DR-0004.)

### Scenario: a grid that can be coarsened
- Given a module built without the `multigrid` argument on a 16 x 8 grid
- When it is built
- Then it holds a multigrid cycle

### Scenario: a grid that cannot
- Given a module built without the argument on a 15 x 8 grid
- When it is built
- Then it holds no cycle and uses the diagonal preconditioner, without an error

### Scenario: the diagonal preconditioner on request
- Given a module built with `multigrid=False`, or a study file with `preconditioner: diagonal`
- When its preconditioner is requested
- Then it is the array of inverse diagonal entries

### Scenario: extreme contrast
- Given a diffusion problem with conductivity contrast 1e9 and a void band across the domain
- When it is solved with the default preconditioner
- Then the solve converges

## Requirement: the multigrid cycle is symmetric positive definite (TEC-PRE-002)

The multigrid cycle of the elasticity and diffusion modules shall be a symmetric positive definite
operator for every density, and its smoother damping shall keep the damped largest eigenvalue
below 2.

### Scenario: random material of contrast 1e4
- Given a density of zeros and ones with no structure, in 2D and in 3D, for elasticity and for diffusion
- When the cycle is applied to two random vectors u and v
- Then v.M(u) equals u.M(v) to a relative 1e-9, and u.M(u) is positive

### Scenario: the bound of the reference element
- Given random stiffness per cell and random supports
- When the largest eigenvalue of D^-1 A is computed
- Then it does not exceed the largest eigenvalue of D_e^-1 K_e of the reference element

## Requirement: the preconditioner does not change the answer (TEC-PRE-003)

A solve with the multigrid cycle shall return the same state and the same adjoint gradient as a
solve with the diagonal preconditioner, within the solver tolerance, and the cycle shall agree
with the reference prototype `tools/mg_prototype.py`.

### Scenario: frame of bars
- Given a frame of solid bars in near-void material
- When the system is solved with each preconditioner
- Then the displacements agree to a relative 1e-6, the gradients of the compliance to 1e-5,
  and the multigrid solve takes fewer than half the iterations

### Scenario: diffusion with advection
- Given a diffusion module built with the option and an advection velocity coupled to it
- When its preconditioner is requested
- Then it is the diagonal one, because the operator is then not symmetric

## Requirement: coarsening follows the supports (TEC-PRE-004)

The multigrid cycle shall coarsen the grid only while the supports, transferred to the coarser
grid, still make the problem non-singular, and construction shall fail with a stated reason when no
coarser grid qualifies.

### Scenario: a support that survives one coarsening
- Given a point support at a node of even index 2
- When the module is built with the option on a 16 x 8 grid
- Then the cycle has two levels, not three

### Scenario: a grid or supports that cannot be coarsened
- Given a grid with an odd number of cells, or a point support at a node of odd index
- When the module is built with the option
- Then construction fails with a message that says why

## Requirement: complex symmetric systems (TEC-ADJ-011)

The method `cocr` shall solve a complex symmetric system given as pairs of real and imaginary parts, axis 0 of
every array, and the transposed system. (Decision DR-0009, alternative H.)

### Scenario: indefinite real part
- Given a dense complex symmetric matrix whose real part is indefinite
- When it and its transpose are solved
- Then both agree with a dense solution

### Scenario: breakdown
- Given a right-hand side whose product with itself, without conjugation, is zero
- When the identity is solved
- Then the method stops and reports that it did not converge
