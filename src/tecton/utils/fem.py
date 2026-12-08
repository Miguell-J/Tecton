"""Elementos finitos Q1 (bilineares/trilineares) em grade estruturada, agnósticos à dimensão.

Ref: SPEC_MATH §3, item 2 — "discretização da EDP em grade estruturada d-dimensional
(diferenças finitas, volumes finitos ou elementos finitos bilineares/trilineares)".

Convenções
----------
* Os **nós** da grade têm forma ``grid.node_shape``; os **elementos** coincidem com as
  células (``grid.shape``) e carregam a densidade :math:`\\rho_e` (constante por elemento).
* Os :math:`2^d` cantos de um elemento seguem a ordem lexicográfica de
  ``itertools.product((0, 1), repeat=d)``; graus de liberdade vetoriais são ordenados
  ``canto * d + componente``.
* As matrizes de referência são calculadas **uma vez** em ``float64`` (numpy) por quadratura
  de Gauss–Legendre de 2 pontos por eixo, que é **exata** para todos os integrandos usados
  (produtos de funções multilineares de grau ≤ 2 por eixo).
* ``gather_corners`` / ``scatter_corners`` operam por fatiamento estático e ``jnp.pad``:
  nenhum laço Python sobre elementos (guardrail §3.1); o único laço é sobre os :math:`2^d`
  cantos (4 ou 8). Nenhuma matriz global :math:`N\\times N` é montada (guardrail §3.2).
"""

from __future__ import annotations

import itertools
from functools import cache
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from tecton.utils.grid import validate_ndim

ElasticModel = Literal["plane_stress", "plane_strain", "3d"]


@cache
def corner_offsets(ndim: int) -> np.ndarray:
    """Offsets binários ``(2^d, d)`` dos cantos de um elemento (ordem lexicográfica)."""
    validate_ndim(ndim)
    return np.array(list(itertools.product((0, 1), repeat=ndim)), dtype=np.int64)


def num_corners(ndim: int) -> int:
    return 2**ndim


def gauss_points(ndim: int) -> tuple[np.ndarray, np.ndarray]:
    """Pontos ``(Q, d)`` em :math:`[0,1]^d` e pesos ``(Q,)`` (Gauss–Legendre 2×…×2)."""
    g = 0.5 - 0.5 / np.sqrt(3.0)
    one_d = np.array([g, 1.0 - g])
    pts = np.array(list(itertools.product(one_d, repeat=ndim)))
    wts = np.full(len(pts), 0.5**ndim)
    return pts, wts


def q1_shape(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Funções de forma Q1 e derivadas em coordenadas de referência :math:`\\xi\\in[0,1]^d`.

    Retorna ``N`` com forma ``(2^d,)`` e ``dN/dξ`` com forma ``(2^d, d)``.
    """
    xi = np.asarray(xi, dtype=np.float64)
    ndim = xi.shape[0]
    offs = corner_offsets(ndim)
    factors = np.where(offs == 1, xi[None, :], 1.0 - xi[None, :])  # (2^d, d)
    signs = np.where(offs == 1, 1.0, -1.0)
    n = np.prod(factors, axis=1)
    dn = np.empty((len(offs), ndim))
    for a in range(ndim):
        others = np.prod(np.delete(factors, a, axis=1), axis=1)
        dn[:, a] = signs[:, a] * others
    return n, dn


def _grad_x(dn_dxi: np.ndarray, spacing: tuple[float, ...]) -> np.ndarray:
    return dn_dxi / np.asarray(spacing, dtype=np.float64)[None, :]


# --------------------------------------------------------------------------- #
# Matrizes de referência — escalares
# --------------------------------------------------------------------------- #
def scalar_stiffness_matrix(spacing: tuple[float, ...]) -> np.ndarray:
    """:math:`K^e_{ij} = \\int_e \\nabla N_i\\cdot\\nabla N_j\\,d\\mathbf x` (condutividade unitária)."""
    ndim = len(spacing)
    vol = float(np.prod(spacing))
    ke = np.zeros((num_corners(ndim),) * 2)
    for xi, w in zip(*gauss_points(ndim), strict=True):
        g = _grad_x(q1_shape(xi)[1], spacing)
        ke += w * vol * g @ g.T
    return ke


def mass_matrix(spacing: tuple[float, ...]) -> np.ndarray:
    """:math:`M^e_{ij} = \\int_e N_i N_j\\,d\\mathbf x`."""
    ndim = len(spacing)
    vol = float(np.prod(spacing))
    me = np.zeros((num_corners(ndim),) * 2)
    for xi, w in zip(*gauss_points(ndim), strict=True):
        n = q1_shape(xi)[0]
        me += w * vol * np.outer(n, n)
    return me


def advection_matrices(spacing: tuple[float, ...]) -> np.ndarray:
    """:math:`G^e_{a,ij} = \\int_e N_i\\,\\partial_a N_j\\,d\\mathbf x` (forma ``(d, 2^d, 2^d)``)."""
    ndim = len(spacing)
    vol = float(np.prod(spacing))
    ge = np.zeros((ndim, num_corners(ndim), num_corners(ndim)))
    for xi, w in zip(*gauss_points(ndim), strict=True):
        n, dn = q1_shape(xi)
        g = _grad_x(dn, spacing)
        for a in range(ndim):
            ge[a] += w * vol * np.outer(n, g[:, a])
    return ge


def corner_weight(spacing: tuple[float, ...]) -> float:
    """:math:`\\int_e N_i\\,d\\mathbf x = |e|/2^d` (carga consistente de fonte constante)."""
    return float(np.prod(spacing)) / num_corners(len(spacing))


# --------------------------------------------------------------------------- #
# Matrizes de referência — elasticidade linear isotrópica (E = 1)
# --------------------------------------------------------------------------- #
def num_voigt(ndim: int) -> int:
    return 3 if ndim == 2 else 6


def resolve_elastic_model(ndim: int, model: str | None) -> ElasticModel:
    validate_ndim(ndim)
    if ndim == 3:
        if model not in (None, "3d"):
            raise ValueError("em 3D o único modelo constitutivo é '3d'")
        return "3d"
    if model is None:
        return "plane_stress"
    if model not in ("plane_stress", "plane_strain"):
        raise ValueError(f"modelo 2D desconhecido: {model!r}")
    return model  # type: ignore[return-value]


def elasticity_matrix(ndim: int, nu: float, model: str | None = None) -> np.ndarray:
    """Matriz constitutiva de Voigt :math:`\\mathbb C` para :math:`E = 1` (cisalhamento de engenharia)."""
    if not -1.0 < nu < 0.5:
        raise ValueError(f"coeficiente de Poisson fora de (-1, 0.5): {nu}")
    m = resolve_elastic_model(ndim, model)
    if m == "plane_stress":
        c = 1.0 / (1.0 - nu**2)
        return c * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]])
    if m == "plane_strain":
        c = 1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return c * np.array(
            [[1.0 - nu, nu, 0.0], [nu, 1.0 - nu, 0.0], [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0]]
        )
    c = 1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu))
    lam_block = np.full((3, 3), nu) + np.eye(3) * (1.0 - 2.0 * nu)
    out = np.zeros((6, 6))
    out[:3, :3] = c * lam_block
    out[3:, 3:] = c * np.eye(3) * (1.0 - 2.0 * nu) / 2.0
    return out


def thermal_stress_vector(ndim: int, nu: float, model: str | None = None) -> np.ndarray:
    """Tensão térmica de Voigt para :math:`E = 1`, :math:`\\alpha\\Delta T = 1`
    (deformação térmica isotrópica 3D :math:`\\alpha\\Delta T\\,\\mathbf I`)."""
    m = resolve_elastic_model(ndim, model)
    if m == "plane_stress":
        return np.array([1.0, 1.0, 0.0]) / (1.0 - nu)
    if m == "plane_strain":
        return np.array([1.0, 1.0, 0.0]) / (1.0 - 2.0 * nu)
    return np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) / (1.0 - 2.0 * nu)


def strain_displacement(grad_n: np.ndarray) -> np.ndarray:
    """Matriz B ``(n_voigt, 2^d·d)`` a partir de :math:`\\nabla N` ``(2^d, d)``.

    Ordem de Voigt: 2D ``(xx, yy, xy)``; 3D ``(xx, yy, zz, yz, xz, xy)``.
    """
    nc, ndim = grad_n.shape
    b = np.zeros((num_voigt(ndim), nc * ndim))
    for i in range(nc):
        gx = grad_n[i]
        cols = slice(i * ndim, (i + 1) * ndim)
        blk = np.zeros((num_voigt(ndim), ndim))
        if ndim == 2:
            blk[0, 0], blk[1, 1] = gx[0], gx[1]
            blk[2, 0], blk[2, 1] = gx[1], gx[0]
        else:
            blk[0, 0], blk[1, 1], blk[2, 2] = gx[0], gx[1], gx[2]
            blk[3, 1], blk[3, 2] = gx[2], gx[1]
            blk[4, 0], blk[4, 2] = gx[2], gx[0]
            blk[5, 0], blk[5, 1] = gx[1], gx[0]
        b[:, cols] = blk
    return b


def elastic_stiffness_matrix(
    spacing: tuple[float, ...], nu: float, model: str | None = None
) -> np.ndarray:
    """:math:`K^e = \\int_e B^T\\mathbb C B\\,d\\mathbf x` para :math:`E = 1`."""
    ndim = len(spacing)
    vol = float(np.prod(spacing))
    c = elasticity_matrix(ndim, nu, model)
    n = num_corners(ndim) * ndim
    ke = np.zeros((n, n))
    for xi, w in zip(*gauss_points(ndim), strict=True):
        b = strain_displacement(_grad_x(q1_shape(xi)[1], spacing))
        ke += w * vol * b.T @ c @ b
    return ke


def thermal_load_vector(
    spacing: tuple[float, ...], nu: float, model: str | None = None
) -> np.ndarray:
    """:math:`f^e_{th} = \\int_e B^T\\boldsymbol\\sigma_{th}\\,d\\mathbf x` (E = 1, αΔT = 1)."""
    ndim = len(spacing)
    vol = float(np.prod(spacing))
    s = thermal_stress_vector(ndim, nu, model)
    f = np.zeros(num_corners(ndim) * ndim)
    for xi, w in zip(*gauss_points(ndim), strict=True):
        b = strain_displacement(_grad_x(q1_shape(xi)[1], spacing))
        f += w * vol * b.T @ s
    return f


def center_strain_displacement(spacing: tuple[float, ...]) -> np.ndarray:
    """B no centro do elemento (pós-processamento de tensões)."""
    ndim = len(spacing)
    return strain_displacement(_grad_x(q1_shape(np.full(ndim, 0.5))[1], spacing))


# --------------------------------------------------------------------------- #
# Gather / scatter matrix-free
# --------------------------------------------------------------------------- #
def gather_corners(node_field: jax.Array, ndim: int) -> jax.Array:
    """``(*node_shape, *comp)`` → ``(*cell_shape, 2^d, *comp)`` (valores nos cantos)."""
    node_field = jnp.asarray(node_field)
    cell_shape = tuple(n - 1 for n in node_field.shape[:ndim])
    parts = []
    for off in corner_offsets(ndim):
        idx = tuple(slice(int(o), int(o) + n) for o, n in zip(off, cell_shape, strict=True))
        parts.append(node_field[idx])
    return jnp.stack(parts, axis=ndim)


def scatter_corners(elem_field: jax.Array, ndim: int) -> jax.Array:
    """``(*cell_shape, 2^d, *comp)`` → ``(*node_shape, *comp)`` (montagem por soma nos nós)."""
    elem_field = jnp.asarray(elem_field)
    ncomp = elem_field.ndim - ndim - 1
    out = None
    for c, off in enumerate(corner_offsets(ndim)):
        part = jnp.take(elem_field, c, axis=ndim)
        pads = [(int(o), 1 - int(o)) for o in off] + [(0, 0)] * ncomp
        padded = jnp.pad(part, pads)
        out = padded if out is None else out + padded
    assert out is not None
    return out


def cell_average(node_field: jax.Array, ndim: int) -> jax.Array:
    """Média nos cantos = média integral exata do interpolante Q1 no elemento."""
    return jnp.mean(gather_corners(node_field, ndim), axis=ndim)
