# 0005: Design

## Two files

- `tools/mg_prototype.py`: the instrument. Sparse assembly of the Q1 elasticity matrix in the
  engine's ordering of unknowns, linear interpolation, the two ways of building coarse operators,
  a symmetric V-cycle with damped Jacobi smoothing, conjugate gradients with a pluggable
  preconditioner. It has a self-test on a synthetic design that needs neither JAX nor the engine.
- `tools/measure_multigrid.py`: runs the MBB study as the example does and, at the start of each
  outer iteration and at the end, hands the current design to the instrument.

## Why sparse matrices in a project that forbids them

Requirement TEC-ADJ-004 forbids assembled matrices on the solve path of the engine, because of
GPU memory in 3D. The prototype is not on that path. With assembled matrices the Galerkin
product is one line, so both alternatives can be compared in a day; a matrix-free version is
written only for the alternative the owner chooses.

## Choices made in the instrument, to be read with the numbers

- Interpolation is linear; restriction is its transpose; no scaling factor (the coarse problem
  of alternative B equals the Galerkin one when the material is uniform, which the self-test checks).
- A coarse unknown is prescribed when the fine one at the same node is.
- Alternative B averages the stiffness E of the fine cells arithmetically.
- Smoothing is damped Jacobi. The damping on each level is 4/3 divided by an estimate of the
  largest eigenvalue of D^-1 A, with a 5% margin. This answers the caution of DR-0004, section
  4.2: the bound is measured on every level of every design, not assumed.
- One and two smoothing sweeps before and after are both measured.
- The coarsest level (15 x 5 cells for the MBB grids) is solved exactly.
- Work is counted in applications of the fine operator, weighted by level size. Transfers and
  the coarsest solve are not counted. Time is not measured: the prototype runs on a CPU with
  SciPy and says nothing about time on a GPU with JAX.

## Checks built into the measurement

- The prototype's matrix is compared with the engine's matrix-free operator on random vectors;
  the script fails if they differ by more than 1e-9.
- The engine's own conjugate gradient count with the diagonal preconditioner is recorded next to
  the prototype's, to show the two loops count the same thing.
- Every solve reports its true residual, and any loss of positive definiteness is counted.

## Resolution

Each design is also sampled on a grid twice as fine (the neural field can be evaluated on any
grid), so the growth of the counts with resolution is seen on the same shapes. The interface
width is kept, which makes the refined problem smoother than a study run at that resolution.
