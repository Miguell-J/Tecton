# Linear solvers and preconditioners

## Purpose

How the linear systems of the physics modules are preconditioned. Written with changes 0006 and
0007; the rest of the solver behaviour is described by requirements TEC-ADJ-001 to 006.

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
