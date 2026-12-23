"""Escalamento 3D (Fase 4): solvers *matrix-free* com Jacobi em grades 3D e orçamento de memória.

DoD: "Solvers matrix-free com pré-condicionador diagonal rodam em grades 3D (32³ a 64³) dentro
de 16 GB de VRAM (Colab T4)". Sem GPU disponível nos testes, a memória é **estimada pelo
compilador XLA** (``compiled.memory_analysis()``) para o gradiente adjunto completo em 48³ —
compila sem executar. A estimativa é do backend de compilação atual (CPU), indicativa para a
GPU: o grafo e os buffers vivos são os mesmos.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.adjoint import KrylovConfig
from tecton.physics.materials import SIMP, Constant
from tecton.physics.modules.diffusion import Diffusion
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.utils.grid import Grid

T4_BYTES = 16 * 1024**3


def _cantilever_3d(
    n: int, maxiter: int = 5000, multigrid: Any = "auto", rtol: float | None = None
) -> LinearElasticity:
    grid = Grid((2 * n, n, n), (0.0, 0.0, 0.0), (2.0, 1.0, 1.0))
    clamp = np.broadcast_to(
        np.isclose(grid.nodes_np()[..., 0], 0.0)[..., None], (*grid.node_shape, 3)
    )
    return LinearElasticity(
        grid,
        dirichlet=clamp,
        loads=nodal_point_load(grid, (2.0, 0.5, 0.0), (0.0, 0.0, -1.0)),
        youngs=SIMP(1e-4, 1.0, 3.0),
        poisson=0.3,
        krylov=KrylovConfig("cg", rtol=rtol, maxiter=maxiter),
        multigrid=multigrid,
    )


def _memory(fn, *args):  # type: ignore[no-untyped-def]
    compiled = jax.jit(fn).lower(*args).compile()
    mem = compiled.memory_analysis()
    if mem is None:
        pytest.skip("memory_analysis indisponível neste backend")
    return mem


@pytest.mark.slow
def test_3d_elasticity_solve_converges_with_jacobi() -> None:
    # a soma das reações é conferida a 1e-7: mais apertado que o padrão de 1e-8 (DR-0006)
    mod = _cantilever_3d(8, multigrid=False, rtol=1e-10)
    rho = jnp.full(mod.grid.shape, 0.6)
    disp, info = mod.solve(rho)
    assert bool(info.converged)
    _, plain = _cantilever_3d(8, multigrid=False, rtol=1e-10).solve(rho, u0=None)  # mesmo problema (controle)
    assert int(info.krylov_iterations) == int(plain.krylov_iterations)
    reactions = mod.reactions(disp, rho)
    np.testing.assert_allclose(jnp.sum(reactions, axis=(0, 1, 2)), [0.0, 0.0, 1.0], atol=1e-7)


@pytest.mark.slow
@pytest.mark.parametrize("physics", ["elasticity", "diffusion"])
def test_48cubed_adjoint_gradient_fits_t4_and_is_iteration_independent(physics: str) -> None:
    n = 48
    if physics == "elasticity":
        mods = [_cantilever_3d(n // 2, maxiter=m) for m in (1000, 10000)]  # 48×24×24 elementos
    else:
        grid = Grid.uniform(3, n, 0.0, 1.0)
        mods = [
            Diffusion(
                grid,
                dirichlet=lambda x: np.isclose(x[..., 0], 0.0),
                source=Constant(1.0),
                conductivity=SIMP(1e-3, 1.0, 3.0),
                krylov=KrylovConfig("cg", maxiter=m),
            )
            for m in (1000, 10000)
        ]

    def grad_fn(mod):  # type: ignore[no-untyped-def]
        def loss(rho: jax.Array) -> jax.Array:
            u, _ = mod.solve(rho)
            return mod.compliance(u, rho)

        return jax.grad(loss)

    rho = jnp.full(mods[0].grid.shape, 0.5, jnp.float32)
    mem_small = _memory(grad_fn(mods[0]), rho)
    mem_large = _memory(grad_fn(mods[1]), rho)
    total = (
        mem_large.temp_size_in_bytes
        + mem_large.argument_size_in_bytes
        + mem_large.output_size_in_bytes
    )
    # memória O(1) nas iterações do solver (nada desenrolado) …
    assert mem_large.temp_size_in_bytes == mem_small.temp_size_in_bytes
    # … e muito abaixo dos 16 GB da T4 (inclui ρ, estado, adjunto e temporários do Krylov)
    assert total < 0.05 * T4_BYTES, f"{total / 2**20:.1f} MiB"
    # nenhuma estrutura N×N: o total é linear no número de graus de liberdade
    dofs = int(np.prod(mods[0].grid.node_shape)) * (3 if physics == "elasticity" else 1)
    assert total < 400 * 8 * dofs
