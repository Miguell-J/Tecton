# Decision records

A decision record states a choice, the alternatives that were considered and what follows from
each (NASA/SP-2016-6105, section 6.8, Decision Analysis). Every change of class M1 or M2
needs one, approved by the project owner, before it is merged (SEMP section 5.5).

Copy [`TEMPLATE.md`](TEMPLATE.md) to `DR-NNNN-short-title.md`. A record is never edited after
approval; a later decision supersedes it with a new record.

## Approved

| Record | Title | Class | Date |
| :--- | :--- | :--- | :--- |
| [DR-0001](DR-0001-engineering-organisation.md) | Engineering organisation of the repository | M0 | 2026-12-08 |

## Candidates

These are not decisions. They are the mathematical choices that the planned work will put in
front of the project owner, listed so that none arrives as a surprise. Each gets a full record,
with the plain-language explanation, when its turn comes.

| Candidate | Question | In one sentence | Class |
| :--- | :--- | :--- | :--- |
| DR-C01 | Start each solve from the previous solution? | The answer of the solver is the same up to its tolerance, but the last digits change, so runs are no longer bit-for-bit equal to the baseline. | M1 |
| DR-C02 | Add a multigrid preconditioner for elasticity and diffusion? | A preconditioner changes how fast the solver arrives, not where it arrives; the last digits change. | M1 |
| DR-C03 | What happens when a solve misses its tolerance? | Today the study stops. Accepting a slightly less accurate solve keeps it alive but lets a less accurate gradient into the optimisation. | M2 |
| DR-C04 | Loosen the solver tolerance early in the optimisation? | Early designs are thrown away anyway, so exact solves are wasted on them; but the gradient becomes approximate there. | M2 |
| DR-C05 | Replace the CPU eigenvalue computation of the spectral constraint? | An iterative method on the GPU returns an approximation of the same eigenvalue, with its own tolerance. | M1 or M2 |
| DR-C06 | Which connectivity constraint is the default? | The two existing constraints gave 1 and 11 components on the same study; the default decides what "connected" means in practice. | M2 |
| DR-C07 | Which acceptance statistic over several seeds? | Whether a study passes on the median seed, on every seed, or on a stated fraction. | M2 |
| DR-C08 | Which reference scales for a unit system? | Results do not change, but the conditioning of the equations and the meaning of every tolerance do. | M1 |
