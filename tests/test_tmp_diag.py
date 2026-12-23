"""TEMPORÁRIO: de que lado está o erro do gradiente amortecido na ressonância."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import test_adjoint_gradients as t
from diagnose_gradient_reference import defaults


@pytest.mark.parametrize("n", [(8, 4), (6, 4, 4)])
def test_diag(n, monkeypatch):
    def check(objective, rho, *, key, rtol, **_):
        cells = np.random.default_rng(key).choice(rho.size, size=12, replace=False)
        idx = [np.unravel_index(i, rho.shape) for i in cells]
        grads = {}
        for tol in (1e-8, 1e-10, 1e-12):
            with defaults(tol, 1e-9 if tol < 1e-8 else 1e-7):
                grads[tol] = np.asarray(jax.jit(jax.grad(objective))(rho))
        scale = np.abs(grads[1e-12]).max()
        fds = {}
        with defaults(1e-12, 1e-9):
            f = jax.jit(objective)
            print("J =", float(f(rho)), "max |g| =", scale)
            for step in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
                fds[step] = np.array([
                    (float(f(rho.at[i].add(step))) - float(f(rho.at[i].add(-step)))) / (2 * step)
                    for i in idx])
        for k, i in enumerate(idx):
            print(f"{i} rho={float(rho[i]):.3f}", "g", *(f"{g[i]:.8e}" for g in grads.values()),
                  "| fd", *(f"{v[k]:.8e}" for v in fds.values()))
        for tol, g in grads.items():
            gi = np.array([g[i] for i in idx])
            for step, v in fds.items():
                e = np.abs(gi - v) / np.maximum(np.abs(v), 1e-3 * scale)
                print(f"tol {tol:g} step {step:g}: max {e.max():.2e} at {idx[int(e.argmax())]}")
        return 0.0, cells

    monkeypatch.setattr(t, "check_gradient_fd", check)
    t.test_damped_response_gradient(n, 1.0)
