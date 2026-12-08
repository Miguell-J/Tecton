"""Ciclo V geométrico para a elasticidade Q1 — pré-condicionador opcional do gradiente conjugado.

Ref: se/decisions/math/C-solvers/C2-preconditioning/DR-0004-multigrid.tex (alternativa B).
Protótipo de referência, com matrizes esparsas: ``tools/mg_prototype.py``.

* níveis por engrossamento 2:1 enquanto todos os lados forem pares e houver ao menos 4 células;
* problema grosso rediscretizado: :math:`E` de uma célula grossa é a média aritmética das finas;
* interpolação linear :math:`P`, restrição :math:`P^T`; um grau de liberdade grosso é prescrito
  quando o fino no mesmo nó o é;
* suavização por Jacobi amortecido, simétrica (mesmas varreduras antes e depois);
* nível mais grosso: solve exato por Cholesky de uma matriz densa pequena (tamanho limitado por
  ``max_coarse_unknowns``) ou, com ``coarse_solver="jacobi"``, apenas varreduras de Jacobi.

Amortecimento. Para :math:`A = \\sum_e E_e K_e` e :math:`D = \\operatorname{diag}(A)` vale
:math:`\\mathbf x^T A\\mathbf x \\le \\mu\\,\\mathbf x^T D\\mathbf x` com
:math:`\\mu = \\lambda_{\\max}(D_e^{-1}K_e)` do elemento de referência, pois a desigualdade vale
elemento a elemento e :math:`E_e > 0` é comum aos dois lados. Logo
:math:`\\lambda_{\\max}(D^{-1}A) \\le \\mu` para qualquer densidade e qualquer conjunto de apoios,
em todos os níveis, e :math:`\\omega = \\tfrac{4}{3}/\\mu` garante :math:`\\omega\\lambda < 2`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from tecton.utils import fem

SMOOTHING_TARGET = 4.0 / 3.0  # ω·μ; precisa ficar abaixo de 2


@dataclass(frozen=True)
class MultigridOptions:
    """Opções do ciclo V. Os padrões são a configuração medida em DR-0004, §5.1."""

    sweeps: int = 1
    levels: int | None = None
    coarse_solver: Literal["exact", "jacobi"] = "exact"
    coarse_sweeps: int = 8
    max_coarse_unknowns: int = 3000

    def __post_init__(self) -> None:
        if self.sweeps < 1 or self.coarse_sweeps < 1:
            raise ValueError("sweeps e coarse_sweeps devem ser >= 1")
        if self.levels is not None and self.levels < 2:
            raise ValueError("levels deve ser >= 2")
        if self.coarse_solver not in ("exact", "jacobi"):
            raise ValueError(f"coarse_solver desconhecido: {self.coarse_solver!r}")


def smoothing_bound(stiffness_ref: np.ndarray) -> float:
    """:math:`\\mu = \\lambda_{\\max}(D_e^{-1}K_e)`: cota de :math:`\\lambda_{\\max}(D^{-1}A)`."""
    diagonal = np.diag(stiffness_ref)
    scaled = stiffness_ref / np.sqrt(np.outer(diagonal, diagonal))
    return float(np.linalg.eigvalsh(scaled)[-1])


def level_shapes(shape: tuple[int, ...], levels: int | None = None) -> list[tuple[int, ...]]:
    """Células por eixo em cada nível, do mais fino ao mais grosso."""
    shapes = [tuple(shape)]
    while (
        all(n % 2 == 0 for n in shapes[-1])
        and min(shapes[-1]) >= 4
        and (levels is None or len(shapes) < levels)
    ):
        shapes.append(tuple(n // 2 for n in shapes[-1]))
    return shapes


def _prolong(coarse: jax.Array, ndim: int) -> jax.Array:
    """Interpolação linear nodal ``(*n+1, d)`` → ``(*2n+1, d)``."""
    fine = coarse
    for axis in range(ndim):
        v = jnp.moveaxis(fine, axis, 0)
        mid = 0.5 * (v[:-1] + v[1:])
        pairs = jnp.stack((v[:-1], mid), axis=1).reshape((-1, *v.shape[1:]))
        fine = jnp.moveaxis(jnp.concatenate((pairs, v[-1:])), 0, axis)
    return fine


def _coarsen(stiffness: jax.Array) -> jax.Array:
    """Média aritmética de :math:`E` sobre os blocos :math:`2^d` de células."""
    ndim = stiffness.ndim
    blocks = tuple(x for n in stiffness.shape for x in (n // 2, 2))
    return stiffness.reshape(blocks).mean(axis=tuple(range(1, 2 * ndim, 2)))


def _apply(stiffness: jax.Array, ke: jax.Array, free: jax.Array, x: jax.Array) -> jax.Array:
    """:math:`K(E)\\,\\mathbf x` restrito aos graus livres (``x`` nulo nos prescritos)."""
    ndim = stiffness.ndim
    xe = fem.gather_corners(x, ndim).reshape(*stiffness.shape, -1)
    fe = jnp.einsum("...j,ij->...i", xe, ke) * stiffness[..., None]
    out = fem.scatter_corners(fe.reshape(*stiffness.shape, 2**ndim, ndim), ndim)
    return jnp.where(free, out, 0.0)


def _unit_matrix(shape: tuple[int, ...], ke: np.ndarray, free: np.ndarray) -> np.ndarray:
    """Matriz densa do nível com :math:`E = 1`, só graus livres (checagem na construção)."""
    ndim = len(shape)
    node_shape = tuple(n + 1 for n in shape)
    index = np.arange(math.prod(node_shape)).reshape(node_shape)
    corners = [
        index[tuple(slice(int(o), int(o) + n) for o, n in zip(off, shape, strict=True))].ravel()
        for off in fem.corner_offsets(ndim)
    ]
    dofs = (np.stack(corners, axis=1)[:, :, None] * ndim + np.arange(ndim)).reshape(len(corners[0]), -1)
    size = math.prod(node_shape) * ndim
    dense = np.zeros((size, size))
    for cell in dofs:
        dense[np.ix_(cell, cell)] += ke
    mask = free.reshape(-1)
    return dense[mask][:, mask]


class ElasticCycle(eqx.Module):
    """Ciclo V montado para uma densidade: ``cycle(r)`` aplica :math:`M^{-1}\\mathbf r`."""

    stiffness: tuple[jax.Array, ...]
    inverse_diagonal: tuple[jax.Array, ...]
    free: tuple[jax.Array, ...]
    stiffness_ref: jax.Array
    factor: jax.Array | None
    scales: tuple[float, ...] = eqx.field(static=True)
    omega: float = eqx.field(static=True)
    sweeps: int = eqx.field(static=True)
    coarse_sweeps: int = eqx.field(static=True)

    def _matvec(self, level: int, x: jax.Array) -> jax.Array:
        ke = self.stiffness_ref * self.scales[level]
        return _apply(self.stiffness[level], ke, self.free[level], x)

    def _smooth(self, level: int, r: jax.Array, x: jax.Array | None, sweeps: int) -> jax.Array:
        step = self.omega * self.inverse_diagonal[level]
        if x is None:
            x = step * r
            sweeps -= 1
        for _ in range(sweeps):
            x = x + step * (r - self._matvec(level, x))
        return x

    def _cycle(self, level: int, r: jax.Array) -> jax.Array:
        if level + 1 == len(self.stiffness):
            if self.factor is None:
                return self._smooth(level, r, None, self.coarse_sweeps)
            solved = jsl.cho_solve((self.factor, True), r.reshape(-1)).reshape(r.shape)
            return jnp.where(self.free[level], solved, 0.0)
        ndim = self.stiffness[level].ndim
        x = self._smooth(level, r, None, self.sweeps)
        residual = r - self._matvec(level, x)

        def prolong(v: jax.Array) -> jax.Array:
            return _prolong(v, ndim)

        template = jnp.zeros(self.free[level + 1].shape, r.dtype)
        (restricted,) = jax.linear_transpose(prolong, template)(residual)
        coarse = self._cycle(level + 1, jnp.where(self.free[level + 1], restricted, 0.0))
        x = x + jnp.where(self.free[level], prolong(coarse), 0.0)
        return self._smooth(level, r, x, self.sweeps)

    def __call__(self, r: jax.Array) -> jax.Array:
        free = self.free[0]
        return jnp.where(free, self._cycle(0, jnp.where(free, r, 0.0)), r)


class ElasticMultigrid(eqx.Module):
    """Dados estáticos do ciclo (máscaras por nível, elemento de referência, amortecimento)."""

    free: tuple[jax.Array, ...]
    stiffness_ref: jax.Array
    scales: tuple[float, ...] = eqx.field(static=True)
    omega: float = eqx.field(static=True)
    options: MultigridOptions = eqx.field(static=True)

    def __init__(
        self,
        shape: tuple[int, ...],
        dirichlet_mask: np.ndarray,
        stiffness_ref: np.ndarray,
        options: MultigridOptions | None = None,
    ):
        self.options = options if options is not None else MultigridOptions()
        ndim = len(shape)
        shapes = level_shapes(tuple(shape), self.options.levels)
        if len(shapes) < 2:
            raise ValueError(
                f"multigrid: a grade {tuple(shape)} não pode ser engrossada (todos os lados "
                "precisam ser pares e ter ao menos 4 células)"
            )
        free = [~np.asarray(dirichlet_mask, dtype=bool)]
        for _ in shapes[1:]:
            free.append(free[-1][(slice(None, None, 2),) * ndim])
        self.scales = tuple(2.0 ** (level * (ndim - 2)) for level in range(len(shapes)))
        self.omega = SMOOTHING_TARGET / smoothing_bound(np.asarray(stiffness_ref))
        if self.options.coarse_solver == "exact":
            unknowns = int(free[-1].sum())
            if unknowns > self.options.max_coarse_unknowns:
                raise ValueError(
                    f"multigrid: o nível mais grosso {shapes[-1]} tem {unknowns} incógnitas, acima "
                    f"de max_coarse_unknowns={self.options.max_coarse_unknowns}; use uma grade com "
                    "mais fatores de 2 ou coarse_solver='jacobi'"
                )
            eig = np.linalg.eigvalsh(_unit_matrix(shapes[-1], np.asarray(stiffness_ref), free[-1]))
            if not eig[0] > 1e-10 * eig[-1]:
                raise ValueError(
                    "multigrid: os apoios não impedem movimento de corpo rígido no nível mais "
                    f"grosso {shapes[-1]} (um apoio pontual fora dos nós grossos se perde); reduza "
                    "'levels' ou use coarse_solver='jacobi'"
                )
        self.free = tuple(jnp.asarray(f) for f in free)
        self.stiffness_ref = jnp.asarray(stiffness_ref)

    def build(self, stiffness: jax.Array) -> ElasticCycle:
        """Monta o ciclo para o campo :math:`E` por célula do nível fino."""
        ndim = stiffness.ndim
        ke = self.stiffness_ref.astype(stiffness.dtype)
        levels = [stiffness]
        for _ in self.free[1:]:
            levels.append(_coarsen(levels[-1]))
        diag_ref = jnp.diag(ke)
        inverse = []
        for e, free, scale in zip(levels, self.free, self.scales, strict=True):
            de = (e[..., None] * (scale * diag_ref)).reshape(*e.shape, 2**ndim, ndim)
            diagonal = fem.scatter_corners(de, ndim)
            inverse.append(jnp.where(free, 1.0 / jnp.where(free, diagonal, 1.0), 0.0))
        factor = None
        if self.options.coarse_solver == "exact":
            e, free, scale = levels[-1], self.free[-1], self.scales[-1]
            size = math.prod(free.shape)
            basis = jnp.eye(size, dtype=stiffness.dtype).reshape(size, *free.shape)

            def column(v: jax.Array) -> jax.Array:
                # identidade nos graus prescritos, para a matriz densa ser definida positiva
                return _apply(e, ke * scale, free, jnp.where(free, v, 0.0)) + jnp.where(free, 0.0, v)

            factor = jsl.cholesky(jax.vmap(column)(basis).reshape(size, size), lower=True)
        return ElasticCycle(
            stiffness=tuple(levels),
            inverse_diagonal=tuple(inverse),
            free=self.free,
            stiffness_ref=ke,
            factor=factor,
            scales=self.scales,
            omega=self.omega,
            sweeps=self.options.sweeps,
            coarse_sweeps=self.options.coarse_sweeps,
        )
