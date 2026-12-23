# ICD-001: Physics module contract

Outline after NASA/SP-2016-6105, Appendix L, tailored to a software interface. It describes
the interface as implemented at `v0.1.0-baseline`; it does not change it.

## 1.0 Introduction

### 1.1 Purpose and scope

This document defines what a physical phenomenon must provide to be solved, differentiated
and coupled by Tecton. It is the interface between the physics modules
(`src/tecton/physics/modules/`) and the rest of the engine.

### 1.2 Precedence

`docs/SPEC_MATH.tex` section 3 takes precedence over this document. The code in
`src/tecton/physics/base.py` is the realisation of both.

### 1.3 Responsibility and change authority

A change to this interface is at least class M1 when it alters what is computed, and needs an
approved decision record (SEMP section 5.5).

## 2.0 Documents

Applicable: `docs/SPEC_MATH.tex` sections 3 and 4. Reference: `src/tecton/physics/base.py`,
`src/tecton/physics/adjoint.py`, `src/tecton/physics/coupler.py`.

## 3.0 Interfaces

### 3.1 General

#### 3.1.1 Interface description

A physics module is an immutable object deriving from `PhysicsModule`. The engine calls
`solve`, which finds the state that makes the residual vanish and attaches the adjoint rule
for its derivatives.

#### 3.1.2 Interface responsibilities

| Party | Provides |
| :--- | :--- |
| Module | Initial state, material law, residual, solver configuration, optionally a preconditioner. |
| Engine | The solve, the adjoint derivative, the application of the design mask, the precision policy. |

#### 3.1.3 Coordinate systems

- A grid has `shape` cells per axis; nodes have `shape + 1` per axis.
- Coordinates are arrays of shape `(*spatial_shape, ndim)`, coordinate axis last.
- The density is defined at cell centres and has shape `grid.shape`.
- The implicit function is negative in the solid.

#### 3.1.4 Engineering units, tolerances and conversion

Quantities are dimensionless. The reference scales of each quantity, and the conventions of two
dimensions (force, mass and energy per unit of thickness), are in DR-0003, section 9. The study file
(ICD-003) converts from SI.

Default relative tolerance of a Krylov solve: 1e-8 in float64, 1e-5 in float32 (DR-0006).

Acceptance window (`SolverConfig.newton_rtol`): 1e-7 in float64, 1e-4 in float32. It accepts a
linear forward solve or an adjoint solve whose Krylov method stopped short of its own tolerance,
relative to the right-hand side, and it is the target of the Newton iteration, relative to the
residual of `initial_state` (DR-0005).

### 3.2 Interface requirements

#### 3.2.6 Software and data

A module shall implement:

| Member | Signature | Meaning |
| :--- | :--- | :--- |
| `initial_state` | `(dtype) -> state` | A state of the right structure, with boundary values applied. |
| `material` | `(rho, penalty) -> parameters` | Constitutive parameters per cell. |
| `residual` | `(u, rho, coupled, penalty) -> residual` | Discrete residual, same structure as `u`. Zero at the solution. |
| `solver_config` | `(coupled) -> SolverConfig` | Krylov method, tolerances, linear or Newton. |
| `COUPLING_INPUTS` | tuple of names | Named fields the module accepts from other modules. |

A module may override:

| Member | Meaning |
| :--- | :--- |
| `jacobi_inverse` | Inverse of the diagonal of the Jacobian, used as preconditioner. |
| `preconditioner` | A callable applying an approximate inverse. Symmetric positive definite when the method is CG or MINRES. With COCR it is real and symmetric, and acts on the real and on the imaginary part, which are axis 0 of the state. |

The engine provides:

| Member | Behaviour |
| :--- | :--- |
| `solve(rho, coupled, penalty=, u0=) -> (state, info)` | Differentiable with respect to `rho` and the coupled fields. `info` is a diagnostic and carries no derivative. `u0` is a starting point only; it does not change what is accepted. |
| `effective_density(rho)` | Applies fixed solid and void regions. |

Rules:

1. The residual is a pure function of its arguments.
2. Linear operators are applied matrix-free (TEC-ADJ-004).
3. A state that did not converge is not returned as usable (TEC-ADJ-005).
4. A new module comes with a test comparing its adjoint gradient with finite differences
   (TEC-ADJ-002).

#### 3.2.8 Other interface requirements

Coupling between modules is declared by `Coupling(source, target, input_name, transfer)`.
Each coupled input has exactly one source, and all modules share the cell grid.
