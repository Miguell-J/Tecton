"""Ciclo V geométrico para problemas Q1 em grade estruturada (elasticidade e difusão) —
pré-condicionador do gradiente conjugado (padrão quando aplicável; decisão DR-0004).

Ref: se/decisions/math/C-solvers/C2-preconditioning/DR-0004-multigrid.tex (alternativa B).
Protótipo de referência, com matrizes esparsas: ``tools/mg_prototype.py``.

O mesmo ciclo serve a um campo vetorial (elasticidade, ``(*nós, d)``) e a um campo escalar
(difusão, ``(*nós,)``): o número de componentes por nó vem da máscara de Dirichlet.

* níveis por engrossamento 2:1 enquanto todos os lados forem pares e houver ao menos 4 células;
* problema grosso rediscretizado: o coeficiente :math:`E` (ou :math:`k`) de uma célula grossa é
  a média aritmética das finas;
* interpolação linear :math:`P`, restrição :math:`P^T`; um grau de liberdade grosso é prescrito
  quando o fino no mesmo nó o é; o engrossamento para no último nível em que os apoios assim
  transferidos ainda tornam o problema não singular (``constrains_kernel``);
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
    ncomp = x.shape[-1]
    xe = fem.gather_corners(x, ndim).reshape(*stiffness.shape, -1)
    fe = jnp.einsum("...j,ij->...i", xe, ke) * stiffness[..., None]
    out = fem.scatter_corners(fe.reshape(*stiffness.shape, 2**ndim, ncomp), ndim)
    return jnp.where(free, out, 0.0)


def constrains_kernel(fixed: np.ndarray, spacing: tuple[float, ...]) -> bool:
    """Os graus prescritos ``fixed`` ``(*nós, n_comp)`` tornam o operador não singular?

    Com coeficiente positivo em todas as células, o núcleo do operador sem apoios é conhecido: as
    constantes (campo escalar) ou os movimentos de corpo rígido (campo vetorial). O problema com
    apoios é não singular se, e só se, nenhum elemento não nulo desse núcleo se anula em todos os
    graus prescritos — isto é, se a restrição do núcleo a esses graus tem posto completo.
    """
    ndim = len(spacing)
    ncomp = fixed.shape[-1]
    if not fixed.any():
        return False
    if ncomp == 1:
        return True
    axes = [np.arange(n) * h for n, h in zip(fixed.shape[:ndim], spacing, strict=True)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    modes = []
    for a in range(ndim):
        mode = np.zeros(fixed.shape)
        mode[..., a] = 1.0
        modes.append(mode)
    for a in range(ndim):
        for b in range(a + 1, ndim):
            mode = np.zeros(fixed.shape)
            mode[..., a] = -coords[..., b]
            mode[..., b] = coords[..., a]
            modes.append(mode)
    restricted = np.stack(modes, axis=-1)[fixed]  # (graus prescritos, modos)
    return bool(np.linalg.matrix_rank(restricted) == len(modes))


class Q1Cycle(eqx.Module):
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
    scalar: bool = eqx.field(static=True)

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
        if self.scalar:
            r = r[..., None]
        out = jnp.where(free, self._cycle(0, jnp.where(free, r, 0.0)), r)
        return out[..., 0] if self.scalar else out


class Q1Multigrid(eqx.Module):
    """Dados estáticos do ciclo (máscaras por nível, elemento de referência, amortecimento)."""

    free: tuple[jax.Array, ...]
    stiffness_ref: jax.Array
    scales: tuple[float, ...] = eqx.field(static=True)
    omega: float = eqx.field(static=True)
    options: MultigridOptions = eqx.field(static=True)
    scalar: bool = eqx.field(static=True)
    shapes: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    def __init__(
        self,
        shape: tuple[int, ...],
        spacing: tuple[float, ...],
        dirichlet_mask: np.ndarray,
        stiffness_ref: np.ndarray,
        options: MultigridOptions | None = None,
    ):
        self.options = options if options is not None else MultigridOptions()
        ndim = len(shape)
        fixed = np.asarray(dirichlet_mask, dtype=bool)
        self.scalar = fixed.ndim == ndim
        if self.scalar:
            fixed = fixed[..., None]
        ncomp = fixed.shape[-1]
        if np.asarray(stiffness_ref).shape != (2**ndim * ncomp,) * 2:
            raise ValueError("multigrid: elemento de referência incompatível com a máscara")
        # Engrossa enquanto a grade permitir e os apoios, transferidos ao nível grosso,
        # continuarem a tornar o problema não singular.
        shapes = [tuple(shape)]
        masks = [fixed]
        for coarse in level_shapes(tuple(shape), self.options.levels)[1:]:
            mask = masks[-1][(slice(None, None, 2),) * ndim]
            step = tuple(h * 2 ** len(shapes) for h in spacing)
            if not constrains_kernel(mask, step):
                break
            shapes.append(coarse)
            masks.append(mask)
        if len(shapes) < 2:
            raise ValueError(
                f"multigrid: a grade {tuple(shape)} não pode ser engrossada: todos os lados "
                "precisam ser pares e ter ao menos 4 células, e os apoios precisam continuar a "
                "prender o corpo na grade com metade das células (um apoio pontual num nó de "
                "índice ímpar se perde)"
            )
        free = [~m for m in masks]
        self.shapes = tuple(shapes)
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
        self.free = tuple(jnp.asarray(f) for f in free)
        self.stiffness_ref = jnp.asarray(stiffness_ref)

    def build(self, stiffness: jax.Array) -> Q1Cycle:
        """Monta o ciclo para o campo :math:`E` por célula do nível fino."""
        ndim = stiffness.ndim
        ncomp = self.free[0].shape[-1]
        ke = self.stiffness_ref.astype(stiffness.dtype)
        levels = [stiffness]
        for _ in self.free[1:]:
            levels.append(_coarsen(levels[-1]))
        diag_ref = jnp.diag(ke)
        inverse = []
        for e, free, scale in zip(levels, self.free, self.scales, strict=True):
            de = (e[..., None] * (scale * diag_ref)).reshape(*e.shape, 2**ndim, ncomp)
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
        return Q1Cycle(
            stiffness=tuple(levels),
            inverse_diagonal=tuple(inverse),
            free=self.free,
            stiffness_ref=ke,
            factor=factor,
            scales=self.scales,
            omega=self.omega,
            sweeps=self.options.sweeps,
            coarse_sweeps=self.options.coarse_sweeps,
            scalar=self.scalar,
        )


MultigridSetting = bool | MultigridOptions | Literal["auto"]


def make_multigrid(
    setting: MultigridSetting,
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    dirichlet_mask: np.ndarray,
    stiffness_ref: np.ndarray,
) -> Q1Multigrid | None:
    """Resolve a opção ``multigrid`` de um módulo físico (decisão DR-0004).

    * ``"auto"`` (padrão dos módulos): o ciclo V quando a grade e os apoios permitem engrossar e
      o nível mais grosso cabe no limite; caso contrário ``None``, isto é, Jacobi. A escolha é
      feita uma vez, na construção, pela forma do problema — nunca durante um solve;
    * ``True`` ou ``MultigridOptions``: o ciclo V, com erro se não for possível;
    * ``False``: Jacobi.
    """
    if setting is False:
        return None
    if isinstance(setting, str):
        if setting != "auto":
            raise ValueError(f"multigrid: opção desconhecida {setting!r}")
        try:
            return Q1Multigrid(shape, spacing, dirichlet_mask, stiffness_ref)
        except ValueError:
            return None
    options = setting if isinstance(setting, MultigridOptions) else None
    return Q1Multigrid(shape, spacing, dirichlet_mask, stiffness_ref, options)
