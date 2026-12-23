# 0021: Tasks

- [x] Decision recorded in DR-0009; change 0020 closed
- [x] Requirements and scenarios
- [x] COCR and its tests
- [x] `DampedResponse`, reduced response, tests
- [x] Example and workflow
- [x] CI green, no regression
- [ ] PDF of DR-0009 with the decision (section 7) read
- [ ] Complete studies over three seeds evaluated against the criteria of `design.md`, set before the runs
- [ ] Validation cases TEC-VAL-012 and TEC-VAL-013 updated with the verdicts
- [ ] Status set to accepted

Until the studies are evaluated the engine is not said to design with damping. It computes the damped
response and its gradient, which the tests show.

## To resume

Workflow `Validation`, commit 34801ed of branch `wip-0021`, started on 2026-12-23 and still running when the
session ended:

| Study | Run |
| :--- | :--- |
| `ex06-band` | 51394520705 |
| `ex06-through` | 51394528252 |

1. `gh run download <run>` for each; `ex06_summary.json` has the verdict, the criteria and, under `band`, the fine
   sweep. In a run started with one id, the jobs of the other studies end at once with no work done.
2. Look at `ex06_response.png` and `ex06_result.png` of each seed.
3. Write `evidence/studies.md`, fill the validation cases, then close the change. A rejected study is recorded as
   rejected; the criteria do not change after the fact.
4. The engine code of commit 34801ed differs from `main` only in type annotations of the reduced response. Keep
   the branch until the evidence no longer cites the commit.

## Evidence

[`evidence/gradient.md`](evidence/gradient.md): the gradient at a resonance and the step of its reference.

CI run 51394630490 on commit 6bb59ce of the branch: lint and type check; 393 fast and 29 slow tests passed (23 and
1 new). Verification matrix: 72 requirements, 71 hold, 1 recorded deviation (TEC-ADJ-004).
