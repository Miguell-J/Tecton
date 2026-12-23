# Decision records

A decision record states a choice, the alternatives that were considered and what follows from
each (NASA/SP-2016-6105, section 6.8, Decision Analysis). Every change of class M1 or M2
needs one, approved by the project owner, before it is merged (SEMP section 5.5).

The body of a record is never rewritten after approval; a later decision supersedes it with a new
record. The one addition allowed is a dated section 9, "Revision ordered by the project owner",
appended when the owner confirms a decision with conditions or corrections (first used on 2026-12-23).

- **Organisational records (M0)** are Markdown files in this folder. Copy
  [`TEMPLATE.md`](TEMPLATE.md) to `DR-NNNN-short-title.md`.
- **Mathematical records (M1, M2)** are LaTeX documents under [`math/`](math/), filed by sector
  and subsector. They use the package [`math/tectondr.sty`](math/tectondr.sty), which fixes the
  eight sections every record has. The workflow `.github/workflows/decisions.yml` builds each
  one to PDF on every push; the PDFs are the artefact `decision-records` of that run.

## Sectors of mathematical decisions

A subsector folder is created when its first record is written.

| Sector | Subsectors |
| :--- | :--- |
| A. Geometry | A1 representation, A2 phase projection, A3 geometric regularisation |
| B. Physics | B1 discretisation, B2 material laws, B3 coupling, B4 time and frequency, B5 new phenomena |
| C. Linear and nonlinear solvers | C1 Krylov methods, C2 preconditioning, C3 initial guess, C4 tolerances and failure |
| D. Differentiation | D1 adjoint rule, D2 precision |
| E. Optimisation | E1 Augmented Lagrangian, E2 continuation, E3 optimiser |
| F. Topology constraints | F1 persistence, F2 spectral, F3 default constraint |
| G. Validation and acceptance | G1 acceptance statistics, G2 benchmarks |
| H. Units and scaling | H1 reference scales |

## Proposed, awaiting the owner's decision

| Record | Title | Sector | Class | Recommendation of the implementer | Date |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [DR-0009](math/B-physics/B4-time-frequency/DR-0009-damping.tex) | How damping enters the harmonic response | B4 | M2 | A: viscous, proportional to mass and stiffness; H: COCR, a method for complex symmetric matrices; J: accept results near a resonance and report how much they rest on the damping value | 2026-12-23 |

## Decided

| Record | Title | Sector | Class | Decision | Date |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [DR-0001](DR-0001-engineering-organisation.md) | Engineering organisation of the repository | | M0 | approved | 2026-12-08 |
| [DR-0002](math/C-solvers/C3-initial-guess/DR-0002-warm-start.tex) | Starting each solve from the previous solution | C3 | M1 | alternative A: keep the cold start (measured saving 1.5 to 2 %) | 2026-12-08 |
| [DR-0003](math/H-units/H1-reference-scales/DR-0003-units.tex) | Units and reference scales | H1 | M0 | alternative B: physical values in, dimensionless solve; three sub-points left open, see section 7 | 2026-12-08 |
| [DR-0004](math/C-solvers/C2-preconditioning/DR-0004-multigrid.tex) | A multigrid preconditioner for elasticity and diffusion | C2 | M1 | alternative B: rediscretised coarse problems; the three points of section 6 as recommended, see section 7 | 2026-12-09 |
| [DR-0005](math/C-solvers/C4-tolerances/DR-0005-failure-policy.tex) | What happens when a solve misses its tolerance | C4 | M2 | alternative B: judge the adjoint solve by the rule of the forward solve; alternative F: measure the Newton target against the initial state of the module | 2026-12-23 |
| [DR-0006](math/C-solvers/C4-tolerances/DR-0006-tolerance.tex) | How accurately each solve is made | C4 | M2 | alternative B: relative tolerance 1e-8, acceptance window 1e-7 | 2026-12-23 |
| [DR-0007](math/B-physics/B4-time-frequency/DR-0007-vibration.tex) | How vibration is computed and optimised | B4 | M2 | alternatives C, E and H; L for sweeps, J for gradients; conditions in section 7 | 2026-12-23 |
| [DR-0008](math/C-solvers/C4-tolerances/DR-0008-absolute-tolerance.tex) | An absolute tolerance beside the relative one | C4 | M2 | alternative A: absolute tolerances stay zero; alternative C comes back when a study meets the case, or with stage 7c | 2026-12-23 |

Records 0002 to 0006 were confirmed by the owner on 2026-12-23 with the conditions and corrections in
their section 9.

## Candidates

These are not decisions. They are the mathematical choices that the planned work will put in
front of the project owner, listed so that none arrives as a surprise. Each gets a full record,
with the plain-language explanation, when its turn comes.

| Candidate | Question | In one sentence | Class |
| :--- | :--- | :--- | :--- |
| DR-C05 | Replace the CPU eigenvalue computation of the spectral constraint? | An iterative method on the GPU returns an approximation of the same eigenvalue, with its own tolerance. | M1 or M2 |
| DR-C06 | Which connectivity constraint is the default? | The two existing constraints gave 1 and 11 components on the same study; the default decides what "connected" means in practice. | M2 |
| DR-C07 | Which acceptance statistic over several seeds? | Whether a study passes on the median seed, on every seed, or on a stated fraction. | M2 |
| DR-C09 | How is time advanced, and how does the gradient go back through it? | The stepping scheme, and whether the past states are stored, partly computed again, or compressed in a reduced basis (POD, suggested by the owner on 2026-12-23). | M2 |
| DR-C10 | Which law for large deformation? | The strain energy, and how void cells are kept from turning inside out. | M2 |
| DR-C11 | How is magnetic induction written? | The induced field or a potential as the unknown, and what happens at the boundary of the domain. | M2 |
| DR-C12 | How does the deformed structure act on the flow? | Moving the density on the fixed grid, or mapping the flow equations to the deformed shape. | M2 |
| DR-C13 | Which plasticity law, and how is it differentiated at yield? | The derivative jumps when the material yields; the law has to be smoothed or treated piece by piece. | M2 |
| DR-C14 | How is contact imposed? | A stiff penalty, or an inequality handled by the Augmented Lagrangian. | M2 |
| DR-C15 | Which turbulence model? | One or two extra equations, and how walls inside a fixed grid are seen by it. | M2 |
| DR-C16 | Which discretisation for compressible flow? | How shocks are captured without destroying the gradient. | M2 |
| DR-C17 | How is a free surface represented? | A second level set or a volume fraction, beside the one that describes the design. | M2 |
