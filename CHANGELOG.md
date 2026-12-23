# Changelog

Format after [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/). Each entry names the class of its changes
(`se/SEMP.md`, section 5.5): M0 changes no computed number, M1 changes the arithmetic, M2 changes
the problem being solved.

## [Unreleased]

### Changed

- **Class M2, decision DR-0006.** In double precision a Krylov solve stops at a relative residual of
  1e-8 (was 1e-10), and the acceptance window, which is also the target of the Newton iteration, is
  1e-7 (was 1e-9). `krylov=KrylovConfig(..., rtol=1e-10)` on a module, and `newton_rtol=1e-9` on
  `BrinkmanFlow`, give the earlier accuracy. (Change 0012.)
- **Class M2, decision DR-0005.** The adjoint solve is accepted by the rule of the forward solve; an
  adjoint that is lost says so in a message. The target of the Newton iteration is relative to the
  initial state of the module, not to the state it starts from. Flow and heat coupled both ways now
  converge with the convective term on. (Change 0011.)
- **Class M1, decision DR-0004.** The default preconditioner of linear elasticity and of diffusion
  is now the geometric multigrid cycle wherever the grid and the supports allow it
  (`multigrid="auto"`). Each solve changes within its tolerance; a complete study then follows another
  path and can end on a visibly different design of comparable quality (six studies compared: every
  verdict equal, final objectives within 1.4 %, number of pieces different in two of them). `multigrid=False`,
  `--preconditioner diagonal` in the examples or `preconditioner: diagonal` in a study file give
  the earlier arithmetic. (Change 0007.)

### Added

- **Class M2, decision DR-0007.** Modal analysis of an elastic structure: `StructuralDynamics` gives the
  lowest natural frequencies in 2D and 3D, a smooth aggregate of them with its gradient, also when
  frequencies coincide, and an assessment that reports modes living in leftover material. New mass law
  `CutoffLinear`; new core solver `largest_eigenpairs`. (Change 0015.)
- `examples/ex06_vibration.py`: studies that raise the natural frequency of a structure with a fixed mass,
  in 2D and 3D, that lower its amplitude under a harmonic force, or that use the least material for a
  given amplitude; figures and animation of the modes and response curves. (Changes 0016 to 0018.)
- **Class M2, decision DR-0007.** `HarmonicResponse`: amplitude under a harmonic force, without damping,
  with its gradient in the density, in the frequency and in the force, and the distance to the nearest
  resonance. (Change 0017.)
- **Class M2, decision DR-0007.** `reduce_response`: the same amplitude over many frequencies from the
  modes and the static state, with the residual in the full equations and a bound on the error for each
  frequency. It has no gradient. (Change 0018.)
- **Class M2, decision DR-0009.** `DampedResponse`: amplitude and delay under a harmonic force with damping
  proportional to mass and stiffness, at a resonance too, with its gradient and with how much the result
  rests on the damping value. `reduce_response` accepts it. There is no default damping, and an undamped study
  gives the numbers it gave. New Krylov method `cocr` for complex symmetric systems. The rule that marks a
  frequency as safe changes for damped responses only. (Change 0021.)
- Tools that report compile time, run time, memory and iterations apart (`measure_vibration_cost.py`,
  `measure_solver_time.py`) and the iterations with thin members and high contrast
  (`measure_robustness.py`); a group `vibracao` in the GPU notebook. (Change 0019.)
- A lost solve says which one it was: linear, Newton, coupling, adjoint or coupled adjoint. The error of
  the training loop says whether the state or only the gradient was lost. (Change 0014.)
- Coupling transfers `cell_gradient`, `lorentz_force`, `buoyancy_force` and `Diffusion.cell_flux`,
  with verification of the flow module under drag, body forces, Lorentz force and natural
  convection. (Change 0010.)
- The summaries of the example scripts record a reproduction manifest. (Change 0009.)
- `tecton run` prints a memory estimate before it starts and does not start a study that exceeds
  the memory the device reports; `tecton check --estimate`. (Change 0008.)
- Optional geometric multigrid preconditioner for linear elasticity and for diffusion:
  `q1_multigrid`, with the study-file key `physics.elasticity.solver.preconditioner`. (Change 0006.)
- `tools/vibration_prototype.py`: prototype and measurement for the vibration decision, DR-0007.
- `tools/damping_prototype.py`: prototype and measurement for the damping decision, DR-0009. (Change 0020.)
  (Change 0013.)
- `tools/measure_solver_time.py`: times the two preconditioners on the device at hand.
- `tools/mg_prototype.py` and `tools/measure_multigrid.py`: reference prototype and measurement of
  multigrid preconditioners. (Change 0005.)

## [0.3.0] - 2026-12-08

Closes block 1, engineering infrastructure. Every change is class M0.

### Added

- `tecton.study`: the assembly of a study, moved unedited from `examples/common.py`. (Change 0003.)
- Declarative study file in YAML with SI values, and the commands `tecton run` and `tecton check`.
  Format version 1 covers linear elasticity with compliance as the objective. Reference scales
  follow decision DR-0003: the solver receives the dimensionless problem and results are written in
  SI. (Change 0003, ICD-003.)
- Reproduction manifest in the summary of every study-file run.
- PyYAML is now a runtime dependency.

## [0.2.0] - 2026-12-08

Engineering infrastructure. Every change in this release is class M0: all 257 tests of
`v0.1.0-baseline` pass unchanged.

### Changed

- **Breaking:** the packages `geom`, `optim`, `physics` and `utils` are now subpackages of a single
  package `tecton`. Replace `from physics.adjoint import ...` with
  `from tecton.physics.adjoint import ...`. (Change 0001.)
- The distribution is named `tecton-engine` (was `neural-geom-opt`).

### Added

- Continuous integration on GitHub Actions: lint, type check, fast and slow test suites, and a
  comparison of test outcomes against the tagged baseline.
- Systems engineering layer in `se/`: management plan, concept of operations, 34 requirements
  with their evidence, validation matrix, interface control documents, risk register, decision
  records, gate reviews, roadmap.
- Requirements verification matrix, generated and enforced by CI (`tools/rvm.py`).
- Capability specs in `specs/` and the change flow in `changes/`.
- Mathematical decision records in LaTeX, filed by sector, built to PDF by CI.
- `constraints.txt`: the dependency versions against which the baseline was recorded.
- User interface prototype in `ui/prototype/`.

## [0.1.0] - 2026-11-28

Phases 0 to 4 of `docs/PLAN.md`: geometry core, physics contract and adjoint, diffusion, linear
elasticity, Stokes and Navier-Stokes with Brinkman penalisation, multiphysics coupler, Augmented
Lagrangian optimiser, 3D scaling and mesh export. Tagged `v0.1.0-baseline`.
