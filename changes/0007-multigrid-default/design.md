# 0007: Design

## The default is "the cycle where it applies"

`make_multigrid("auto", ...)` builds the cycle and returns none if the grid has no coarser level
that qualifies or the coarsest level exceeds its size limit. The decision is taken once, when the
module is built, from the grid and the supports. It is not a fallback during a solve (DR-0004,
point 3): a study uses one preconditioner from its first step to its last, and the result
summary of a study-file run records which.

`multigrid=True` still raises when the cycle cannot be built, so that a user who asks for it is
told. `multigrid=False` is the diagonal preconditioner.

## What had to say "diagonal" explicitly

- Two tests whose subject is the diagonal preconditioner
  (`test_3d_elasticity_solve_converges_with_jacobi`, and the contrast test of `test_diffusion.py`,
  whose message names Jacobi) now request it. Their names and assertions are unchanged.
- The measurement tools of DR-0002 and DR-0004 measure the diagonal preconditioner through
  `jacobi_inverse`, so their tables keep meaning what they say.

No other test was changed to make it pass. A test that fails with the new default is a finding.

## Format of the study file

The default of `physics.elasticity.solver.preconditioner` changes from `diagonal` to `auto`
within format version 1. ICD-003 required a new format version for a changed default; the
exception is recorded there with its reason. This is a choice of the implementer, flagged for
the owner.

## Verification (DR-0004, section 8)

1. The test suite passes, with no regression against the baseline other than what this design
   lists. The adjoint-against-finite-difference tests of TEC-ADJ-002 and TEC-ADJ-003 run with the
   new default on every grid that can be coarsened.
2. A new test at conductivity contrast 1e9 with a void band, with the default.
3. The example studies run in CI at their full presets with each preconditioner (workflow
   `Validation`); verdicts, final metrics and times are compared (`tools/compare_validation.py`).
4. A new baseline of test outcomes is recorded and tagged.

On a GPU nothing is verified by this change; see "To be run by the owner" in the roadmap.
