"""Orquestrador multifísico genérico (cascata unidirecional e ponto fixo particionado).

Ref: SPEC_MATH §3.1 e §4; docs/PLAN.md (Fase 3).

Um sistema acoplado :math:`\\mathcal R(\\mathbf U;\\rho) = (\\mathcal R_m(\\mathbf u_m;\\rho,\\mathbf U_{-m}))_m`
é descrito por uma lista de ``PhysicsModule`` nomeados e de mapas de acoplamento
:math:`\\mathcal C_{m\\leftarrow k}(\\mathbf u_k,\\rho)` (:class:`Coupling`), que convertem o estado do
módulo fonte numa entrada nomeada (``COUPLING_INPUTS``) do módulo alvo. O núcleo não conhece
o significado físico dos campos (guardrail §2.1): os mapas são fornecidos pelo usuário.

* **Cascata** (grafo de dependências acíclico): os módulos são resolvidos em ordem
  topológica, cada um com o seu ``solve`` adjunto; o AD reverso encadeia os adjuntos
  automaticamente (encadeamento reverso, memória O(1) por solver).
* **Ponto fixo** (acoplamento bidirecional): Gauss–Seidel particionado com relaxação
  :math:`\\omega \\in (0,1]` no solve direto; a sensibilidade usa o **resíduo monolítico** em
  :func:`tecton.physics.adjoint.implicit_solve`, cujo sistema adjunto acoplado
  :math:`(\\partial\\mathcal R/\\partial\\mathbf U)^T\\boldsymbol\\Psi = -(\\partial\\mathcal L/\\partial\\mathbf U)^T`
  é resolvido iterativamente (GMRES pré-condicionado por blocos de Jacobi), incluindo os
  blocos cruzados :math:`\\partial\\mathcal R_m/\\partial\\mathbf u_k` (Eq. (adjoint_sys)).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from tecton.physics.adjoint import (
    KrylovConfig,
    PyTree,
    SolveInfo,
    SolverConfig,
    implicit_solve,
    tree_mul,
    tree_norm,
    tree_sub,
)
from tecton.physics.base import PhysicsModule


def _apply_blocks(blocks: dict[str, PyTree], residual: dict[str, PyTree]) -> dict[str, PyTree]:
    return {
        n: block(residual[n]) if callable(block) else tree_mul(block, residual[n])
        for n, block in blocks.items()
    }


Transfer = Callable[[PyTree, jax.Array], jax.Array]


@dataclass(frozen=True)
class Coupling:
    """Mapa :math:`\\mathcal C_{target\\leftarrow source}`: ``transfer(estado_fonte, ρ) -> campo``,
    entregue ao módulo ``target`` na entrada ``input_name``."""

    source: str
    target: str
    input_name: str
    transfer: Transfer

    def __post_init__(self) -> None:
        if self.source == self.target:
            raise ValueError("um acoplamento deve ligar módulos distintos")


def _topological_order(
    names: tuple[str, ...], couplings: tuple[Coupling, ...]
) -> tuple[str, ...] | None:
    """Ordem topológica (Kahn) do grafo fonte→alvo, ou ``None`` se houver ciclo."""
    deps = {n: {c.source for c in couplings if c.target == n} for n in names}
    order: list[str] = []
    ready = [n for n in names if not deps[n]]
    while ready:
        n = ready.pop(0)
        order.append(n)
        for m in names:
            if n in deps[m]:
                deps[m].discard(n)
                if not deps[m] and m not in order and m not in ready:
                    ready.append(m)
    return tuple(order) if len(order) == len(names) else None


class MultiPhysics(eqx.Module):
    """Composição de 2 ou mais ``PhysicsModule`` com passagem de campos acoplados."""

    modules: dict[str, PhysicsModule]
    couplings: tuple[Coupling, ...] = eqx.field(static=True)
    order: tuple[str, ...] = eqx.field(static=True)
    mode: str = eqx.field(static=True)
    relaxation: float = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    rtol: float | None = eqx.field(static=True)
    adjoint: KrylovConfig = eqx.field(static=True)

    def __init__(
        self,
        modules: Mapping[str, PhysicsModule],
        couplings: tuple[Coupling, ...] | list[Coupling],
        *,
        mode: Literal["auto", "cascade", "fixed_point"] = "auto",
        order: tuple[str, ...] | None = None,
        relaxation: float = 1.0,
        max_iterations: int = 100,
        rtol: float | None = None,
        adjoint: KrylovConfig | None = None,
    ):
        if len(modules) < 2:
            raise ValueError("MultiPhysics requer ao menos 2 módulos")
        names = tuple(modules)
        couplings = tuple(couplings)
        for c in couplings:
            if c.source not in modules or c.target not in modules:
                raise ValueError(f"acoplamento {c} referencia módulo inexistente")
            if c.input_name not in type(modules[c.target]).COUPLING_INPUTS:
                raise ValueError(
                    f"{type(modules[c.target]).__name__} não aceita a entrada '{c.input_name}'"
                )
        keys = [(c.target, c.input_name) for c in couplings]
        if len(set(keys)) != len(keys):
            raise ValueError("cada entrada de acoplamento deve ter uma única fonte")
        grids = {m.grid for m in modules.values()}
        if len({g.shape for g in grids}) != 1:
            raise ValueError(
                "todos os módulos devem compartilhar a grade de células (densidade comum)"
            )
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("relaxation deve estar em (0, 1]")
        topo = _topological_order(names, couplings)
        if mode == "auto":
            mode = "cascade" if topo is not None else "fixed_point"
        if mode == "cascade" and topo is None:
            raise ValueError("acoplamento cíclico: use mode='fixed_point'")
        if order is not None and set(order) != set(names):
            raise ValueError("order deve conter exatamente os nomes dos módulos")
        self.modules = dict(modules)
        self.couplings = couplings
        self.order = tuple(order) if order is not None else (topo if topo is not None else names)
        self.mode = mode
        self.relaxation = float(relaxation)
        self.max_iterations = int(max_iterations)
        self.rtol = rtol
        self.adjoint = (
            adjoint if adjoint is not None else KrylovConfig("gmres", maxiter=20000, restart=100)
        )

    # ------------------------------------------------------------------ apoio
    def inputs_for(
        self, name: str, states: Mapping[str, PyTree], rho: jax.Array
    ) -> dict[str, jax.Array]:
        """Entradas acopladas do módulo ``name`` a partir dos estados atuais."""
        return {
            c.input_name: c.transfer(states[c.source], rho)
            for c in self.couplings
            if c.target == name and c.source in states
        }

    def _dtype(self, rho: jax.Array) -> Any:
        dt = jnp.asarray(rho).dtype
        for m in self.modules.values():
            dt = jnp.promote_types(dt, m.compute_dtype)
        return dt

    def residual(
        self, states: Mapping[str, PyTree], rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> dict[str, PyTree]:
        """Resíduo monolítico :math:`\\mathcal R(\\mathbf U;\\rho)` (com blocos cruzados)."""
        out = {}
        for name in self.order:
            mod = self.modules[name]
            r_eff = mod.effective_density(rho)
            coupled = {
                k: v.astype(r_eff.dtype) for k, v in self.inputs_for(name, states, rho).items()
            }
            out[name] = mod.residual(states[name], r_eff, coupled, penalty)
        return out

    # ------------------------------------------------------------------ solve
    def solve(
        self, rho: jax.Array, *, penalty: jax.Array | float | None = None
    ) -> tuple[dict[str, PyTree], dict[str, SolveInfo]]:
        """Resolve o sistema acoplado; diferenciável em relação a ``rho`` (método adjunto)."""
        dtype = self._dtype(rho)
        rho = jnp.asarray(rho).astype(dtype)
        pen = None if penalty is None else jnp.asarray(penalty, dtype)
        if self.mode == "cascade":
            return self._solve_cascade(rho, pen)
        return self._solve_fixed_point(rho, pen)

    def _solve_cascade(
        self, rho: jax.Array, pen: jax.Array | None
    ) -> tuple[dict[str, PyTree], dict[str, SolveInfo]]:
        states: dict[str, PyTree] = {}
        infos: dict[str, SolveInfo] = {}
        for name in self.order:
            states[name], infos[name] = self.modules[name].solve(
                rho, self.inputs_for(name, states, rho), penalty=pen
            )
        return states, infos

    def _gauss_seidel(
        self, u0: dict[str, PyTree], params: tuple
    ) -> tuple[dict[str, PyTree], SolveInfo]:
        rho, pen = params
        dtype = rho.dtype
        rtol = self.rtol if self.rtol is not None else (1e-9 if dtype == jnp.float64 else 1e-4)
        omega = self.relaxation

        def sweep(states: dict[str, PyTree]) -> tuple[dict[str, PyTree], jax.Array, jax.Array]:
            new = dict(states)
            change = jnp.zeros((), dtype)
            its = jnp.zeros((), jnp.int32)
            for name in self.order:
                sol, info = self.modules[name].solve(
                    rho, self.inputs_for(name, new, rho), penalty=pen, u0=new[name]
                )
                relaxed = jax.tree_util.tree_map(
                    lambda a, b: omega * a + (1.0 - omega) * b, sol, new[name]
                )
                rel = tree_norm(tree_sub(relaxed, new[name])) / (
                    tree_norm(relaxed) + jnp.finfo(dtype).tiny
                )
                change = jnp.maximum(change, rel)
                its = its + info.krylov_iterations
                new[name] = relaxed
            return new, change, its

        def cond(c: tuple) -> jax.Array:
            _, change, k, _ = c
            return (k < self.max_iterations) & (change > rtol) & jnp.isfinite(change)

        def body(c: tuple) -> tuple:
            states, _, k, its = c
            new, change, sweep_its = sweep(states)
            return new, change, k + 1, its + sweep_its

        # variação inicial: maior valor FINITO (o critério também aborta em NaN/Inf)
        big = jnp.asarray(jnp.finfo(dtype).max, dtype)
        states, change, k, its = jax.lax.while_loop(
            cond, body, (u0, big, jnp.asarray(0), jnp.asarray(0, jnp.int32))
        )
        res = self.residual(states, rho, pen)
        rnorm = tree_norm(res)
        ok = jnp.isfinite(change) & (change <= rtol)
        return states, SolveInfo(its, k.astype(jnp.int32), rnorm, ok)

    def _solve_fixed_point(
        self, rho: jax.Array, pen: jax.Array | None
    ) -> tuple[dict[str, PyTree], dict[str, SolveInfo]]:
        dtype = rho.dtype
        u0 = {n: self.modules[n].initial_state(dtype) for n in self.order}

        def residual_fn(u: dict[str, PyTree], prm: tuple) -> dict[str, PyTree]:
            r, p = prm
            return self.residual(u, r, p)

        def precond_fn(prm: tuple) -> PyTree:
            r, p = prm
            out = {}
            for n in self.order:
                mod = self.modules[n]
                d = mod.preconditioner(
                    jax.lax.stop_gradient(mod.effective_density(r)), {}, p, u0[n]
                )
                out[n] = jax.tree_util.tree_map(jnp.ones_like, u0[n]) if d is None else d
            return jax.tree_util.Partial(_apply_blocks, out)

        def forward_fn(u: dict[str, PyTree], prm: tuple) -> tuple[dict[str, PyTree], SolveInfo]:
            # closure local (hash por identidade): um método ligado faria hash do módulo Equinox,
            # que contém um dict (não hashable), na cache do jax.closure_convert
            return self._gauss_seidel(u, prm)

        cfg = SolverConfig(forward=self.adjoint, adjoint=self.adjoint, linear=False)
        state, info = implicit_solve(
            residual_fn, u0, (rho, pen), cfg, preconditioner=precond_fn, forward=forward_fn
        )
        return state, dict.fromkeys(self.order, info)

    def coupled_residual_norms(
        self, states: Mapping[str, PyTree], rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> dict[str, float]:
        """Normas dos resíduos por módulo (diagnóstico de consistência do acoplamento)."""
        res = self.residual(states, jnp.asarray(rho).astype(self._dtype(rho)), penalty)
        return {n: float(np.asarray(tree_norm(r))) for n, r in res.items()}
