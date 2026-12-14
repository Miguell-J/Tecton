# 0007: Findings after acceptance

Written on 2026-12-14, after the change was accepted, from the validation run recorded in
[`comparison.md`](comparison.md), the run histories and two repeats of one study. Nothing here
changes the acceptance: every verdict and every acceptance criterion was equal.

## 1. Inside a real study the solver does what the measurement predicted

MBB study at its full preset (`ex02`, 120 x 40 cells), conjugate gradient iterations of the
forward solve as recorded in the run history:

| | First outer iteration | Middle | Last |
| :--- | ---: | ---: | ---: |
| Diagonal | 845 | 1 347 | 1 359 |
| Multigrid (default) | 25 | 59 | 57 |

The whole study took 270 s against 714 s.

## 2. A complete study is not reproduced across machines, and that noise is larger than the effect of the preconditioner

The fluid-structure study (`ex04-fsi`) was run three times with the default preconditioner and
twice with the diagonal one, on whatever runner the CI service assigned.

| Run | Preconditioner | Processor | Time (s) | Final objective | Mechanical compliance | Volume violation |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| validation | multigrid | not recorded | 1 469 | 0.0106945 | 66.0476 | 0.00439 |
| repeat 1 | multigrid | AMD EPYC 9V45 | 683 | 0.0104944 | 64.8122 | 0.00374 |
| repeat 2 | multigrid | Intel Xeon Platinum 8573C | 1 040 | 0.0106945 | 66.0476 | 0.00439 |
| validation | diagonal | not recorded | 1 052 | 0.0108010 | 66.7058 | 0.00042 |
| repeat 1 | diagonal | AMD EPYC 9V74 | 1 121 | 0.0109355 | 67.5362 | 0.00261 |

(The diagonal run of repeat 2 had not finished when this was written.)

- **Same code, two machines:** the multigrid runs differ by 1.9 % in the final objective between
  the AMD and the Intel processor, and the two diagonal runs by 1.2 %. The validation run and
  repeat 2 agree in every digit shown; the processor of the validation run was not recorded.
- **Multigrid against diagonal:** 1.0 % in the validation run. That is inside the machine-to-machine
  spread. The comparison cannot tell an effect of the preconditioner on the final design from the
  effect of the machine.
- The same reading applies to the other differences in `comparison.md` (final objectives up to
  1.4 % apart; 24 against 19 pieces in `ex01`, 7 against 10 in `ex04-thermo`). In two of the pairs
  even the compliance of the *initial* design differs between the two runs, which only the
  machine can explain, since the initial design does not depend on the preconditioner.

What is established: with either preconditioner and on either machine the study is accepted or
rejected the same way. What is not: that two runs give the same design.

## 3. Times measured on shared runners do not compare preconditioners

The same study with the same code took 683 s, 1 040 s and 1 469 s. The "0.7x" of `ex04-fsi` in
`comparison.md` (multigrid slower) is within that spread and is not evidence of a slowdown; nor
are the "2x" of the other studies evidence of that exact factor. The iteration counts of section
1 and the single-machine timing of DR-0004, section 5.2, do not have this problem. A comparison
of time needs both runs on the same machine, which is how the Colab runner does it
(`notebooks/rodar_gpu.py`, pairs `ex02`/`ex02_diagonal` and `ex05`/`ex05_diagonal`).

## Consequences

- The description of an M1 change was corrected in `se/SEMP.md`, `CHANGELOG.md` and ICD-003: each
  solve moves within its tolerance; a complete study amplifies any perturbation.
- Risk R-12 is raised: a verdict is reproducible, a design is not.
- The acceptance statistic over several seeds (candidate DR-C07) should also cover several
  machines, or state that it does not.
- The workflow `Validation` now records the processor of each runner and can run a single study.
