# Decision records

A decision record states a choice, the alternatives that were considered and what follows from
each (NASA/SP-2016-6105, section 6.8, Decision Analysis). Every change of class M1 or M2
needs one, approved by the project owner, before it is merged (SEMP section 5.5).

A record is never edited after approval; a later decision supersedes it with a new record.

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
| B. Physics | B1 discretisation, B2 material laws, B3 coupling |
| C. Linear and nonlinear solvers | C1 Krylov methods, C2 preconditioning, C3 initial guess, C4 tolerances and failure |
| D. Differentiation | D1 adjoint rule, D2 precision |
| E. Optimisation | E1 Augmented Lagrangian, E2 continuation, E3 optimiser |
| F. Topology constraints | F1 persistence, F2 spectral, F3 default constraint |
| G. Validation and acceptance | G1 acceptance statistics, G2 benchmarks |
| H. Units and scaling | H1 reference scales |

## Proposed, awaiting the owner's decision

| Record | Title | Sector | Class |
| :--- | :--- | :--- | :--- |
| [DR-0004](math/C-solvers/C2-preconditioning/DR-0004-multigrid.tex) | A multigrid preconditioner for elasticity and diffusion. Measured on 2026-12-08: 1 327 iterations fall to 50 (B) or 43 (C), and stay there when the grid is refined. Diffusion measured on 2026-12-09 with the same result (460 to 27). Alternative B exists in the engine as an option, off by default (change 0006); on a processor it was 3 to 9 times faster. Recommends B; three points for the owner in section 6, the second with a proof in section 6.1. | C2 | M1 |

## Decided

| Record | Title | Sector | Class | Decision | Date |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [DR-0001](DR-0001-engineering-organisation.md) | Engineering organisation of the repository | | M0 | approved | 2026-12-08 |
| [DR-0002](math/C-solvers/C3-initial-guess/DR-0002-warm-start.tex) | Starting each solve from the previous solution | C3 | M1 | alternative A: keep the cold start (measured saving 1.5 to 2 %) | 2026-12-08 |
| [DR-0003](math/H-units/H1-reference-scales/DR-0003-units.tex) | Units and reference scales | H1 | M0 | alternative B: physical values in, dimensionless solve; three sub-points left open, see section 7 | 2026-12-08 |

## Candidates

These are not decisions. They are the mathematical choices that the planned work will put in
front of the project owner, listed so that none arrives as a surprise. Each gets a full record,
with the plain-language explanation, when its turn comes.

| Candidate | Question | In one sentence | Class |
| :--- | :--- | :--- | :--- |
| DR-C03 | What happens when a solve misses its tolerance? | Today the study stops. Accepting a slightly less accurate solve keeps it alive but lets a less accurate gradient into the optimisation. | M2 |
| DR-C04 | Loosen the solver tolerance early in the optimisation? | Early designs are thrown away anyway, so exact solves are wasted on them; but the gradient becomes approximate there. | M2 |
| DR-C05 | Replace the CPU eigenvalue computation of the spectral constraint? | An iterative method on the GPU returns an approximation of the same eigenvalue, with its own tolerance. | M1 or M2 |
| DR-C06 | Which connectivity constraint is the default? | The two existing constraints gave 1 and 11 components on the same study; the default decides what "connected" means in practice. | M2 |
| DR-C07 | Which acceptance statistic over several seeds? | Whether a study passes on the median seed, on every seed, or on a stated fraction. | M2 |
