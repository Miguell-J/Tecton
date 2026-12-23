"""Is it the adjoint gradient or the finite difference that loses accuracy at a looser tolerance?

Runs every test of ``tests/test_adjoint_gradients.py`` that compares an adjoint gradient with
central finite differences, and evaluates each side with several default tolerances::

    python tools/diagnose_gradient_reference.py --out measurement

A pair is (Krylov tolerance, Newton target and acceptance window). Only defaults are replaced: a
module built with an explicit tolerance keeps it. Nothing in the engine or in the tests changes.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.adjoint import KrylovConfig, SolverConfig

NOW = (1e-8, 1e-7)
BEFORE = (1e-10, 1e-9)
TIGHTER = (1e-12, 1e-9)
ROWS: list[str] = []


@contextlib.contextmanager
def defaults(krylov: float, newton: float) -> Iterator[None]:
    """Replace the double-precision defaults while a function is traced and run."""
    saved = KrylovConfig.tolerances, SolverConfig.newton_tolerances

    def tolerances(self: KrylovConfig, dtype: Any) -> tuple[float, float]:
        if self.rtol is not None or np.dtype(dtype) != np.float64:
            return saved[0](self, dtype)
        return krylov, self.atol

    def newton_tolerances(self: SolverConfig, dtype: Any) -> tuple[float, float]:
        if self.newton_rtol is not None or np.dtype(dtype) != np.float64:
            return saved[1](self, dtype)
        return newton, self.newton_atol

    KrylovConfig.tolerances, SolverConfig.newton_tolerances = tolerances, newton_tolerances
    jax.clear_caches()
    try:
        yield
    finally:
        KrylovConfig.tolerances, SolverConfig.newton_tolerances = saved
        jax.clear_caches()


def recorder(name: str) -> Callable[..., tuple[float, np.ndarray]]:
    """Stands in for ``check_gradient_fd``: same cells and same error measure, no threshold."""

    def check(objective: Any, rho: jax.Array, *, key: int, rtol: float, n_cells: int = 12,
              step: float = 1e-6) -> tuple[float, np.ndarray]:
        cells = np.random.default_rng(key).choice(rho.size, size=n_cells, replace=False)
        index = [np.unravel_index(i, rho.shape) for i in cells]

        def gradient(pair: tuple[float, float]) -> tuple[np.ndarray, float]:
            with defaults(*pair):
                g = np.asarray(jax.jit(jax.grad(objective))(rho))
            return np.array([g[i] for i in index]), float(np.abs(g).max())

        def difference(pair: tuple[float, float]) -> np.ndarray:
            with defaults(*pair):
                f = jax.jit(objective)
                out = []
                for i in index:
                    e = jnp.zeros_like(rho).at[i].set(step)
                    out.append((float(f(rho + e)) - float(f(rho - e))) / (2 * step))
            return np.array(out)

        (g_now, scale), (g_tight, _) = gradient(NOW), gradient(TIGHTER)
        fds = {pair: difference(pair) for pair in (NOW, BEFORE, TIGHTER)}

        def error(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-3 * scale)))

        ROWS.append(f"| {name} | {rtol:.0e} | {error(g_now, fds[NOW]):.1e} | {error(g_now, fds[BEFORE]):.1e} | "
                    f"{error(g_now, fds[TIGHTER]):.1e} | {error(g_tight, fds[TIGHTER]):.1e} | "
                    f"{error(g_now, g_tight):.1e} |")
        print(ROWS[-1], flush=True)
        return 0.0, np.zeros(n_cells)

    return check


class Plugin:
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item: pytest.Item) -> Iterator[None]:
        module = item.module  # type: ignore[attr-defined]
        original = module.check_gradient_fd
        module.check_gradient_fd = recorder(item.name)
        try:
            yield
        finally:
            module.check_gradient_fd = original


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tests = Path(__file__).resolve().parents[1] / "tests" / "test_adjoint_gradients.py"
    # the suite turns warnings into errors, and this script has already imported JAX
    quiet = ["-W", "ignore::pytest.PytestAssertRewriteWarning"]
    code = pytest.main([str(tests), "-q", "-s", "-k", "gradient", "-p", "no:cacheprovider", *quiet], plugins=[Plugin()])
    text = "\n".join([
        "# Adjoint gradient against finite differences: which side loses accuracy?",
        "",
        "Largest relative difference over the 12 cells of each test, step 1e-6. Defaults used for each",
        f"side: now {NOW}, before change 0012 {BEFORE}, tighter {TIGHTER} (Krylov tolerance, Newton target).",
        "",
        "| Test | Threshold | Gradient now, differences now | Gradient now, differences before "
        "| Gradient now, differences tighter | Both tighter | Gradient now against gradient tighter |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *ROWS,
        "",
    ])
    print(text)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gradient-reference.md").write_text(text, encoding="utf-8")
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
