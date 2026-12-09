# 0006: Design

## Code

`src/tecton/physics/modules/q1_multigrid.py`, next to the cycle of the flow module. One cycle
serves a vector field (elasticity) and a scalar field (diffusion): the number of components per
node is read from the Dirichlet mask.

- `MultigridOptions`: sweeps (default 1), maximum number of levels, coarsest solver, its sweeps,
  and the size limit of the coarsest matrix.
- `Q1Multigrid`: built once with the module. Chooses the levels, holds the free-unknown mask of
  each and the damping.
- `Q1Cycle`: built for each density inside the solve; calling it applies the V-cycle.
- `LinearElasticity.preconditioner` and `Diffusion.preconditioner` return the cycle when the
  option is on. Diffusion with a coupled advection velocity keeps the diagonal preconditioner:
  the operator is then not symmetric and the cycle was not measured there. The solver and the
  adjoint already accept a callable preconditioner (the flow module uses one).

Same construction as `tools/mg_prototype.py`, which is the reference: a test requires the two to
agree to 1e-9 on the same system.

## The damping is proven, not measured

DR-0004, section 6, point 2, offered a fixed damping resting on a measurement or an estimate per
design. The implementation uses a third way. For `A = sum_e E_e K_e` and `D = diag(A)`,
`x'Ax <= mu x'Dx` holds element by element with `mu` the largest eigenvalue of `D_e^-1 K_e` of the
reference element, because the positive factor `E_e` multiplies both sides. So the largest
eigenvalue of `D^-1 A` is at most `mu` for any density and any supports, on every level, since
every level is a rediscretisation with the same element. The damping is `(4/3) / mu`, computed
once from the reference element: 0.46 for plane stress with Poisson's ratio 0.3 on square cells,
where the measurement had used about 0.52. On the synthetic design of the prototype this costs
about 4% more iterations (41 to 43, 73 to 76). A test checks the bound on random materials and
supports in 2D and 3D.

## The coarsest level

`coarse_solver="exact"` (default, the configuration that was measured) builds a dense matrix of
the coarsest level and factorises it; its size is limited by `max_coarse_unknowns` (3 000).
`coarse_solver="jacobi"` assembles nothing and smooths instead; on the synthetic design it about
doubles the iterations (43 to 94, 76 to 137). Which of the two is acceptable under requirement
TEC-ADJ-004 is point 1 of DR-0004 and is the owner's.

## Levels follow the supports

A coarse unknown is prescribed when the fine one at the same node is, so a support narrower than a
coarse cell disappears on the coarse grid. The thermal example shows it: its sink is a tenth of an
edge and is gone on the 5 x 5 grid, which would leave a pure Neumann problem, singular, for the
exact coarsest solve.

With a positive coefficient in every cell the kernel of the unsupported operator is known:
constants for a scalar field, rigid motions for a displacement field. The supported problem is
non-singular if and only if no non-zero element of that kernel vanishes on all prescribed unknowns,
that is, if the kernel restricted to them has full rank. `constrains_kernel` checks exactly this,
at construction, with one small rank computation per level. Coarsening stops at the last level
that passes (the thermal example stops at 10 x 10). If not even the first coarser grid passes,
construction fails and says so. The measurement tool applies the same rule to the prototype.

## Tools delivered with the option

- `physics.elasticity.solver.preconditioner: multigrid` in the study file (ICD-003).
- `tools/measure_solver_time.py`: times one physics evaluation (forward and adjoint solve) with
  each preconditioner, in 2D and 3D, for elasticity and diffusion, on whatever device JAX finds.
  For the owner to run on a GPU; `--large` adds sizes meant for one.
- `tools/measure_multigrid.py --study sink`: the prototype measurement for diffusion, on the
  thermal example.

## Not in this change

Making the option the default (the M1 step, DR-0004); the study file for diffusion studies.
