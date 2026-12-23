# 0013: Measurement for the vibration decision

| | |
| :--- | :--- |
| Class | M0 (neutral): a tool outside the engine and a decision record |
| Status | accepted 2026-12-23 |
| Opened | 2026-12-23 |
| Requested by | Project owner, 2026-12-23: what is not possible yet has to become possible (ConOps, NGO-6; roadmap, stage 7a) |
| Prepares | [DR-0007](../../se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex) |

## What

- `tools/vibration_prototype.py`, NumPy and SciPy only: known frequencies, false modes in the void
  under four pairs of laws along the schedule of the studies, equal frequencies, cost of the lowest
  modes, cost of a harmonic solve, and Galerkin projection on a few modes.
- Option `vibration` of the workflow `Measurements`.
- Decision record DR-0007, proposed.

## Why

Vibration is the first stage of block 7. Its formulation is class M2 and needs the owner's decision.
The measurement lets that decision rest on numbers, as DR-0004 did for multigrid.

## The question of reduced models

On 2026-12-23 the owner asked whether SVD/POD with Galerkin projection is used, whether it would save
memory on large grids, and whether it fits.

- **Not used today.** The engine does iterate inside small subspaces (Krylov methods, the coarse
  grids of the multigrid cycle), which are related ideas, but keeps no reduced basis.
- **Steady studies: no memory to gain.** Nothing is assembled; the gradient of elasticity at 48 cubed
  was estimated at 155 MiB, about 1 % of a 16 GB GPU, and a stored basis adds to that. A basis built from
  earlier designs also ages, because the design changes at every step. The nearest measurement is
  DR-0002: starting from the previous solution saved 1.5 % of the iterations. It was made with the
  diagonal preconditioner and has not been repeated with multigrid.
- **Ranges of frequency: yes.** Measured here, and put to the owner as the fourth question of DR-0007.
- **Time: likely.** The backward pass needs the past states, and compressing them in a POD basis is an
  alternative to storing or recomputing them. Recorded in candidate DR-C09.
