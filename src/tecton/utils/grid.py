"""Malha estruturada cartesiana agnóstica à dimensão (:math:`d \\in \\{2, 3\\}`).

Ref: SPEC_MATH §3, item 2 — "discretização da EDP em grade estruturada d-dimensional".

Convenções
----------
* ``shape`` é o número de **células** por eixo; os **nós** têm ``shape + 1``.
* Todas as coordenadas retornadas têm forma ``(*shape_espacial, ndim)`` (eixo das
  coordenadas por último), compatível com as funções geométricas ``(..., ndim)``.
* Integrais sobre :math:`\\Omega` usam a regra do ponto médio nos centros das células
  (decisão de discretização documentada: a especificação não fixa a quadratura).

A classe é um ``dataclass`` congelado e *hashable*, podendo ser usada como argumento
estático de ``jax.jit`` / campo estático de ``equinox.Module`` sem recompilações espúrias.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

SUPPORTED_NDIMS: tuple[int, ...] = (2, 3)


def default_float_dtype() -> np.dtype:
    """Dtype de ponto flutuante padrão do JAX (float64 se ``jax_enable_x64`` ativo)."""
    return np.dtype(jax.dtypes.canonicalize_dtype(jnp.float64))


def validate_ndim(ndim: int) -> int:
    """Valida a dimensão espacial; dimensões degeneradas (0D/1D) ou >3D são rejeitadas."""
    if isinstance(ndim, bool) or not isinstance(ndim, (int, np.integer)):
        raise TypeError(f"ndim deve ser inteiro, recebido {type(ndim).__name__}")
    if int(ndim) not in SUPPORTED_NDIMS:
        raise ValueError(f"ndim={ndim} não suportado; esperado um de {SUPPORTED_NDIMS}")
    return int(ndim)


def _as_tuple(value: float | Sequence[float], ndim: int, name: str) -> tuple[float, ...]:
    if isinstance(value, (int, float, np.floating, np.integer)):
        return (float(value),) * ndim
    out = tuple(float(v) for v in value)
    if len(out) != ndim:
        raise ValueError(f"{name} deve ter {ndim} componentes, recebido {len(out)}")
    return out


@dataclass(frozen=True)
class Grid:
    """Grade cartesiana uniforme por eixo (espaçamento possivelmente anisotrópico)."""

    shape: tuple[int, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]

    def __post_init__(self) -> None:
        shape = tuple(self.shape)
        ndim = validate_ndim(len(shape))
        for n in shape:
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
                raise TypeError(f"shape deve conter inteiros, recebido {shape!r}")
            if int(n) < 1:
                raise ValueError(f"cada eixo precisa de ao menos 1 célula, recebido {shape!r}")
        lower = _as_tuple(self.lower, ndim, "lower")
        upper = _as_tuple(self.upper, ndim, "upper")
        for lo, hi in zip(lower, upper, strict=True):
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError("limites do domínio devem ser finitos")
            if not hi > lo:
                raise ValueError(f"upper deve ser estritamente maior que lower ({lo} >= {hi})")
        object.__setattr__(self, "shape", tuple(int(n) for n in shape))
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    # ------------------------------------------------------------------ fábrica
    @classmethod
    def uniform(
        cls,
        ndim: int,
        cells_per_axis: int | Sequence[int],
        lower: float | Sequence[float] = -1.0,
        upper: float | Sequence[float] = 1.0,
    ) -> Grid:
        ndim = validate_ndim(ndim)
        if isinstance(cells_per_axis, (int, np.integer)):
            shape = (int(cells_per_axis),) * ndim
        else:
            shape = tuple(int(n) for n in cells_per_axis)
        return cls(shape, _as_tuple(lower, ndim, "lower"), _as_tuple(upper, ndim, "upper"))

    # --------------------------------------------------------------- metadados
    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def spacing(self) -> tuple[float, ...]:
        return tuple(
            (hi - lo) / n for lo, hi, n in zip(self.lower, self.upper, self.shape, strict=True)
        )

    @property
    def min_spacing(self) -> float:
        return min(self.spacing)

    @property
    def cell_volume(self) -> float:
        return float(np.prod(self.spacing))

    @property
    def num_cells(self) -> int:
        return int(np.prod(self.shape))

    @property
    def node_shape(self) -> tuple[int, ...]:
        return tuple(n + 1 for n in self.shape)

    @property
    def num_nodes(self) -> int:
        return int(np.prod(self.node_shape))

    @property
    def extent(self) -> tuple[float, ...]:
        return tuple(hi - lo for lo, hi in zip(self.lower, self.upper, strict=True))

    @property
    def volume(self) -> float:
        """Medida de Lebesgue de :math:`\\Omega` (área em 2D, volume em 3D)."""
        return float(np.prod(self.extent))

    def face_shape(self, axis: int) -> tuple[int, ...]:
        """Forma do arranjo de faces normais ao eixo ``axis`` (grade *staggered*)."""
        self._check_axis(axis)
        return tuple(n + (1 if a == axis else 0) for a, n in enumerate(self.shape))

    # ------------------------------------------------------- coordenadas (numpy)
    def _axis_cell_centers(self, axis: int) -> np.ndarray:
        lo, h, n = self.lower[axis], self.spacing[axis], self.shape[axis]
        return lo + (np.arange(n, dtype=np.float64) + 0.5) * h

    def _axis_nodes(self, axis: int) -> np.ndarray:
        lo, h, n = self.lower[axis], self.spacing[axis], self.shape[axis]
        coords = lo + np.arange(n + 1, dtype=np.float64) * h
        coords[-1] = self.upper[axis]  # elimina erro de arredondamento no extremo
        return coords

    @staticmethod
    def _stack(axes: Sequence[np.ndarray]) -> np.ndarray:
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack(mesh, axis=-1)

    def cell_centers_np(self) -> np.ndarray:
        return self._stack([self._axis_cell_centers(a) for a in range(self.ndim)])

    def nodes_np(self) -> np.ndarray:
        return self._stack([self._axis_nodes(a) for a in range(self.ndim)])

    def face_centers_np(self, axis: int) -> np.ndarray:
        self._check_axis(axis)
        axes = [
            self._axis_nodes(a) if a == axis else self._axis_cell_centers(a)
            for a in range(self.ndim)
        ]
        return self._stack(axes)

    # ---------------------------------------------------------- coordenadas (jax)
    def cell_centers(self, dtype: np.dtype | type | None = None) -> jax.Array:
        return jnp.asarray(self.cell_centers_np(), dtype=dtype or default_float_dtype())

    def nodes(self, dtype: np.dtype | type | None = None) -> jax.Array:
        return jnp.asarray(self.nodes_np(), dtype=dtype or default_float_dtype())

    def face_centers(self, axis: int, dtype: np.dtype | type | None = None) -> jax.Array:
        return jnp.asarray(self.face_centers_np(axis), dtype=dtype or default_float_dtype())

    # ----------------------------------------------------------------- máscaras
    def cell_mask(self, predicate: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Avalia ``predicate(x)`` (``x`` com forma ``(..., ndim)``) nos centros das células."""
        return self._mask(predicate, self.cell_centers_np(), self.shape)

    def node_mask(self, predicate: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Avalia ``predicate(x)`` nos nós da grade."""
        return self._mask(predicate, self.nodes_np(), self.node_shape)

    @staticmethod
    def _mask(
        predicate: Callable[[np.ndarray], np.ndarray], x: np.ndarray, shape: tuple[int, ...]
    ) -> np.ndarray:
        mask = np.asarray(predicate(x), dtype=bool)
        if mask.shape != shape:
            raise ValueError(f"predicado retornou forma {mask.shape}, esperado {shape}")
        return mask

    def boundary_node_mask(self, axis: int | None = None, side: str | None = None) -> np.ndarray:
        """Máscara booleana dos nós de fronteira.

        ``axis=None`` → toda a fronteira; ``side in {"lower", "upper", None}``.
        """
        if side not in (None, "lower", "upper"):
            raise ValueError("side deve ser 'lower', 'upper' ou None")
        mask = np.zeros(self.node_shape, dtype=bool)
        axes = range(self.ndim) if axis is None else [self._check_axis(axis)]
        for a in axes:
            index: list[slice | int] = [slice(None)] * self.ndim
            if side in (None, "lower"):
                index[a] = 0
                mask[tuple(index)] = True
            if side in (None, "upper"):
                index[a] = -1
                mask[tuple(index)] = True
        return mask

    # --------------------------------------------------------------- quadratura
    def integrate(self, cell_values: jax.Array) -> jax.Array:
        """:math:`\\int_\\Omega f\\,d\\mathbf{x}` pela regra do ponto médio (valores nas células)."""
        cell_values = jnp.asarray(cell_values)
        if cell_values.shape[: self.ndim] != self.shape:
            raise ValueError(
                f"valores com forma {cell_values.shape} incompatíveis com a grade {self.shape}"
            )
        return jnp.sum(cell_values, axis=tuple(range(self.ndim))) * self.cell_volume

    def quadrature(self, dtype: np.dtype | type | None = None) -> tuple[jax.Array, jax.Array]:
        """Pontos ``(N, ndim)`` e pesos ``(N,)`` da regra do ponto médio."""
        dtype = dtype or default_float_dtype()
        points = self.cell_centers(dtype).reshape(-1, self.ndim)
        weights = jnp.full((self.num_cells,), self.cell_volume, dtype=dtype)
        return points, weights

    def stratified_quadrature(
        self, key: jax.Array, dtype: np.dtype | type | None = None
    ) -> tuple[jax.Array, jax.Array]:
        """Quadratura de Monte Carlo estratificada: um ponto uniforme por célula.

        Estimador **não viesado** de :math:`\\int_\\Omega f` (variância
        :math:`O(h^{2}N^{-1})` para f Lipschitz). Usada nos termos geométricos da Neural
        SDF para impedir *aliasing*: com amostras fixas a rede pode oscilar entre os
        centros das células sem penalização. Pode ser chamada sob ``jit`` (``key`` rastreada).
        """
        dtype = dtype or default_float_dtype()
        centers, weights = self.quadrature(dtype)
        h = jnp.asarray(self.spacing, dtype=dtype)
        offsets = jax.random.uniform(key, centers.shape, dtype=dtype, minval=-0.5, maxval=0.5)
        return centers + offsets * h, weights

    # ---------------------------------------------------------------- auxiliares
    def _check_axis(self, axis: int) -> int:
        if not 0 <= axis < self.ndim:
            raise ValueError(f"eixo {axis} fora do intervalo [0, {self.ndim})")
        return axis

    def __repr__(self) -> str:
        return f"Grid(shape={self.shape}, lower={self.lower}, upper={self.upper})"
