# 0006: Design

## Code

`src/tecton/physics/modules/elastic_multigrid.py`, next to the cycle of the flow module.

- `MultigridOptions`: sweeps (default 1), maximum number of levels, coarsest solver, its sweeps,
  and the size limit of the coarsest matrix.
- `ElasticMultigrid`: built once with the module. Holds the free-unknown mask of every level and
  the damping. Checks at construction that the grid can be coarsened and, for the exact coarsest
  solve, that the supports still prevent rigid motion on the coarsest grid.
- `ElasticCycle`: built for each density inside the solve; calling it applies the V-cycle.
- `LinearElasticity.preconditioner` returns the cycle when the option is on. The solver and the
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

## Not in this change

Diffusion; a key in the study file; timing on a GPU; making the option the default.
