"""Find out when the two-way coupling of flow and heat converges.

Usage::

    python tools/diagnose_natural_convection.py --out measurement

Change 0010 found that natural convection with the convective term on does not converge with the
default settings of the coupler. This script solves the problem of that test on a small grid for
a grid of settings (Stokes or Navier-Stokes, buoyancy strength, relaxation of the fixed point,
iteration limit) and prints, for each, whether the coupled solve converged, how many sweeps it
took, the residual it reached, and whether the adjoint gradient is finite. It changes nothing.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tecton.physics.coupler import Coupling, MultiPhysics  # noqa: E402
from tecton.physics.materials import SIMP, Brinkman  # noqa: E402
from tecton.physics.modules.diffusion import Diffusion  # noqa: E402
from tecton.physics.modules.fluid_brinkman import BrinkmanFlow  # noqa: E402
from tecton.physics.modules.transfers import buoyancy_force  # noqa: E402
from tecton.utils.grid import Grid  # noqa: E402


def build(convection: bool, beta: float, relaxation: float, max_iterations: int):
    grid = Grid((8, 4), (0.0, 0.0), (2.0, 1.0))

    def through_flow(x: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape)
        out[..., 0] = 1.0
        return out

    fluid = BrinkmanFlow(
        grid, viscosity=0.2, boundary_velocity=through_flow, convection=convection,
        brinkman=Brinkman(200.0, q=1.0),
    )
    thermal = Diffusion(
        grid, dirichlet=lambda x: x[..., 1] < 1e-12, source=1.0, conductivity=SIMP(1e-1, 1.0, 1.0)
    )
    system = MultiPhysics(
        {"fluid": fluid, "thermal": thermal},
        [
            Coupling("fluid", "thermal", "advection_velocity", lambda s, rho: fluid.cell_velocity(s)),
            Coupling("thermal", "fluid", "body_force", lambda t, rho: buoyancy_force(t, (0.0, -1.0), beta)),
        ],
        relaxation=relaxation,
        max_iterations=max_iterations,
    )

    def objective(rho: jax.Array) -> jax.Array:
        states, _ = system.solve(rho)
        return thermal.mean_value(states["thermal"]) + 0.1 * fluid.dissipated_power(states["fluid"], rho)

    return grid, fluid, thermal, system, objective


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("measurement"))
    args = parser.parse_args()
    rho = None
    rows = [
        "| Flow | Buoyancy | Relaxation | Sweep limit | Converged | Sweeps | Krylov iterations | Residual "
        "| Gradient finite |",
        "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |",
    ]
    settings = itertools.product((False, True), (0.5, 0.05, 0.0), (1.0, 0.5, 0.25), (100, 400))
    for convection, beta, relaxation, limit in settings:
        if limit == 400 and relaxation == 1.0:
            continue
        grid, fluid, _thermal, system, objective = build(convection, beta, relaxation, limit)
        if rho is None:
            rho = 0.15 + 0.7 * jax.random.uniform(jax.random.PRNGKey(63), grid.shape)
        try:
            _, infos = system.solve(rho)
            info = infos["fluid"]
            grad = jax.grad(objective)(rho)
            finite = bool(jnp.all(jnp.isfinite(grad)))
            row = (
                f"{bool(info.converged)} | {int(info.newton_iterations)} | {int(info.krylov_iterations)} "
                f"| {float(info.residual_norm):.1e} | {finite}"
            )
        except Exception as err:  # one failing setting must not lose the others
            row = f"error: {type(err).__name__}: {str(err)[:80]} | | | |"
        name = "Navier-Stokes" if convection else "Stokes"
        rows.append(f"| {name} | {beta:g} | {relaxation:g} | {limit} | {row} |")
        print(rows[-1], flush=True)
        if convection and beta == 0.0 and relaxation == 1.0:
            # the flow alone, without the coupling: does Navier-Stokes itself converge here?
            first, alone = fluid.solve(rho)
            rows.append(
                f"| Navier-Stokes alone, no coupling | | | | {bool(alone.converged)} | {int(alone.newton_iterations)} "
                f"| {int(alone.krylov_iterations)} | {float(alone.residual_norm):.1e} | |"
            )
            print(rows[-1], flush=True)
            # ... and the same solve started from its own converged solution, which is what the
            # second sweep of the fixed point does
            _, again = fluid.solve(rho, u0=first)
            rows.append(
                f"| Navier-Stokes alone, started from its own solution | | | | {bool(again.converged)} "
                f"| {int(again.newton_iterations)} | {int(again.krylov_iterations)} "
                f"| {float(again.residual_norm):.1e} | |"
            )
            print(rows[-1], flush=True)
    report = [
        "# When does the two-way coupling of flow and heat converge?",
        "",
        "Grid 8 x 4, through-flow of unit velocity, viscosity 0.2, random density (seed 63), heat source 1,",
        "temperature fixed on the lower wall. Buoyancy is the Boussinesq coefficient times unit gravity.",
        "A sweep is one pass of the Gauss-Seidel fixed point over the two modules.",
        "",
        *rows,
        "",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "natural-convection.md").write_text("\n".join(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
