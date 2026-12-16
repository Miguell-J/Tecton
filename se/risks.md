# Risk register

Each risk is a scenario, its likelihood and its consequence (NASA/SP-2016-6105, section 6.4).
Likelihood and consequence use three levels: low, medium, high. The register is reviewed at
every gate. The last column says whether the mitigation is a mathematical decision
(SEMP section 5.5).

| Id | Scenario | Likelihood | Consequence | Mitigation | Class of the mitigation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| R-01 | Elasticity and diffusion use only a diagonal preconditioner. Iteration counts grow with resolution (395 to 816 conjugate gradient iterations on grids of a few thousand cells), so fine 3D studies do not finish in practical time. | high | high | Geometric multigrid preconditioner. | M1 |
| R-02 | A solve that misses its tolerance by a small margin aborts the whole study. Three full studies stopped this way before the conjugate gradient fix. | medium | high | Graded failure policy: retry with a fallback, or accept with a recorded warning. | M2 |
| R-03 | Every optimisation step solves each PDE from the initial state, not from the previous solution, so most of the solver work is repeated. | high | medium | Start each solve from the previous state. | M1 |
| R-04 | The connectivity constraints run on the CPU: the persistence pairing is a Python loop over all cells and the spectral constraint factorises a sparse matrix at every evaluation. They dominate run time in 3D. | high | medium | Vectorised or matrix-free reformulation. | M1 or M2 |
| R-05 | Complete studies end in several disconnected pieces (TEC-VAL-001, TEC-VAL-005). | high | high | Make a connectivity constraint part of the default study, after comparing the two existing ones. | M2 |
| R-06 | The development machine has little memory and disk. A local test run or study exhausts it. | high | medium | Tests in CI; studies on a GPU service; a memory estimate before a study starts. | M0 |
| R-12 | A complete study is not reproduced on another machine. The same code gave final objectives 1.9 % apart on two processors, and run times between 683 s and 1 469 s (change 0007, `findings.md`). Verdicts were equal in every run compared. A difference between two designs, or between two times, measured on different machines says nothing about the code. | high | medium | State reproducibility (NGO-3) as equality of the verdict, which is how it is written. Compare designs and times only on one machine. Include machines in the acceptance statistic over seeds (candidate DR-C07). | M0 for the practice; the statistic is the owner's |
| R-07 | Dependencies are not pinned. A new release of JAX changes results or breaks the suite. | medium | medium | Lock file; weekly CI run; environment recorded with every CI run. | M0 |
| R-08 | Navier-Stokes is verified on small grids only and has no recorded full study. Found on 2026-12-16 (change 0010): with flow and heat coupled both ways and the convective term on, the coupled solve does not converge with the coupler's default settings, on a small problem that converges with Stokes flow. Optimisation of natural convection with inertia is therefore not available. One-way coupling into Navier-Stokes works. | high | high | Find the settings under which the coupling converges (`tools/diagnose_natural_convection.py`); if relaxation is not enough, solve the coupled problem by Newton instead of a fixed point. Complete the validation case TEC-VAL-004. | M1 or M2 |
| R-09 | Quantities are dimensionless. A user enters values in inconsistent units and obtains a plausible but wrong design. | medium | high | A unit system in the declarative study file. | M0 for the interface; the choice of reference scales is the owner's |
| R-10 | The packages install as `geom`, `optim`, `physics` and `utils`, names likely to collide with other packages in the same environment. | medium | low | Single package `tecton` (approved, DR-0001). | M0 |
| R-11 | Results depend on the random initialisation of the network; a single seed is reported per study. | medium | medium | Report several seeds per validation case. | M0 for the reporting; the acceptance statistic is the owner's |
