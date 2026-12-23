"""Diferenciação implícita *matrix-free* pelo método adjunto (memória O(1) nas iterações).

Ref: SPEC_MATH §4.

Dado :math:`\\mathcal R(\\mathbf U^*;\\boldsymbol\\pi) = \\mathbf 0` (``π`` = parâmetros: densidade,
campos acoplados, …), o vetor adjunto resolve o sistema **transposto** — Eq. (adjoint_sys):

.. math:: \\Big(\\frac{\\partial\\mathcal R}{\\partial\\mathbf U}\\Big|_{\\mathbf U^*}\\Big)^{T}\\boldsymbol\\Psi
          = -\\Big(\\frac{\\partial\\mathcal L}{\\partial\\mathbf U}\\Big)^{T},

e a sensibilidade é — Eq. (adjoint_grad):
:math:`\\frac{d\\mathcal L}{d\\boldsymbol\\pi} = \\frac{\\partial\\mathcal L}{\\partial\\boldsymbol\\pi}
+ \\boldsymbol\\Psi^T\\frac{\\partial\\mathcal R}{\\partial\\boldsymbol\\pi}`.
(Consistência destas fórmulas: teoremas ``transpose_mulVec_psi`` e ``direct_eq_adjoint`` em
``lean/SpecVerification.lean``.)

Implementação
-------------
* :func:`implicit_solve` é envolvido por ``jax.custom_vjp`` — a especificação/guardrails citam
  ``jax.lax.custom_vjp``, que não existe; a API correta é ``jax.custom_vjp`` (docs/ERRATA.md).
  O laço do solver direto **nunca** é diferenciado (guardrail §3.2): o VJP é a regra adjunta.
* Valores capturados por *closure* no resíduo são içados com ``jax.closure_convert`` e
  recebem cotangente correta (caso contrário seriam silenciosamente tratados como constantes).
* :math:`(\\partial\\mathcal R/\\partial\\mathbf U)^T\\mathbf v` é avaliado por AD reversa
  (``jax.vjp``) e :math:`(\\partial\\mathcal R/\\partial\\mathbf U)\\mathbf v` por AD direta
  (``jax.linearize``): nenhum operador é montado como matriz (guardrail §3.2).
* Solvers de Krylov próprios (CG, MINRES, COCR, BiCGSTAB, GMRES com reinício), *pytree-aware*,
  pré-condicionados por Jacobi (diagonal) ou por um operador chamável, com diagnóstico (iterações, resíduo
  verdadeiro, convergência). Por padrão uma falha de convergência **envenena** o resultado
  com NaN (``on_failure="nan"``), para que o laço de treino aborte de forma informativa em
  vez de usar silenciosamente um estado não convergido.
* O solve direto e o adjunto são aceitos pela mesma regra (DR-0005, alternativa B): o Krylov
  convergiu, ou o resíduo verdadeiro está dentro da janela ``newton_rtol``. O alvo do Newton é
  medido contra um estado de referência fixo, não contra o ponto de partida (alternativa F).
* Uma falha é relatada com a sua origem: solve direto linear, Newton, ponto fixo do acoplamento,
  adjunto de um módulo ou adjunto do sistema acoplado.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

PyTree = Any
Operator = Callable[[PyTree], PyTree]

# --------------------------------------------------------------------------- #
# Álgebra linear em pytrees
# --------------------------------------------------------------------------- #
_tm = jax.tree_util.tree_map


def tree_dot(a: PyTree, b: PyTree) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(_tm(lambda x, y: jnp.sum(x * y), a, b))
    out: jax.Array = leaves[0]
    for leaf in leaves[1:]:
        out = out + leaf
    return out


def tree_norm(a: PyTree) -> jax.Array:
    return jnp.sqrt(tree_dot(a, a))


def tree_add(a: PyTree, b: PyTree) -> PyTree:
    return _tm(jnp.add, a, b)


def tree_sub(a: PyTree, b: PyTree) -> PyTree:
    return _tm(jnp.subtract, a, b)


def tree_scale(s: jax.Array | float, a: PyTree) -> PyTree:
    return _tm(lambda x: s * x, a)


def tree_axpy(s: jax.Array, x: PyTree, y: PyTree) -> PyTree:
    """``y + s x``."""
    return _tm(lambda xi, yi: yi + s * xi, x, y)


def tree_zeros_like(a: PyTree) -> PyTree:
    return _tm(jnp.zeros_like, a)


def tree_mul(a: PyTree, b: PyTree) -> PyTree:
    return _tm(jnp.multiply, a, b)


def tree_where(cond: jax.Array, a: PyTree, b: PyTree) -> PyTree:
    return _tm(lambda x, y: jnp.where(cond, x, y), a, b)


def tree_dtype(a: PyTree) -> np.dtype:
    return np.dtype(jax.tree_util.tree_leaves(a)[0].dtype)


def _safe_div(a: jax.Array | float, b: jax.Array) -> jax.Array:
    nz = b != 0
    return jnp.where(nz, a / jnp.where(nz, b, 1.0), 0.0)


# --------------------------------------------------------------------------- #
# Configuração
# --------------------------------------------------------------------------- #
KrylovMethod = Literal["cg", "minres", "cocr", "bicgstab", "gmres"]


@dataclass(frozen=True)
class KrylovConfig:
    """Configuração de um solver de Krylov (``frozen`` ⇒ hashable/estática para o XLA).

    Critério: :math:`\\|\\mathbf b - A\\mathbf x\\| \\le \\max(\\mathrm{rtol}\\,\\|\\mathbf b\\|,\\ \\mathrm{atol})`.
    ``rtol=None`` usa o padrão do dtype (``1e-8`` em float64, ``1e-5`` em float32; DR-0006).
    """

    method: KrylovMethod = "cg"
    rtol: float | None = None
    atol: float = 0.0
    maxiter: int = 2000
    restart: int = 50

    def __post_init__(self) -> None:
        if self.method not in ("cg", "minres", "cocr", "bicgstab", "gmres"):
            raise ValueError(f"método de Krylov desconhecido: {self.method!r}")
        if self.maxiter < 1 or self.restart < 1:
            raise ValueError("maxiter e restart devem ser >= 1")
        if self.rtol is not None and not (0.0 <= self.rtol < 1.0):
            raise ValueError("rtol deve estar em [0, 1)")
        if self.atol < 0.0:
            raise ValueError("atol deve ser >= 0")

    def tolerances(self, dtype: np.dtype) -> tuple[float, float]:
        if self.rtol is not None:
            return self.rtol, self.atol
        return (1e-8 if np.dtype(dtype) == np.float64 else 1e-5), self.atol


@dataclass(frozen=True)
class SolverConfig:
    """Configuração do solve implícito :math:`\\mathcal R(\\mathbf u) = 0`.

    * ``linear=True``: :math:`\\mathcal R` é afim em :math:`\\mathbf u` ⇒ um único solve de Krylov;
    * caso contrário Newton–Krylov (Jacobiano *matrix-free* via ``jax.linearize``);
    * ``adjoint=None`` reutiliza ``forward`` no sistema transposto;
    * ``newton_rtol``: alvo do Newton e janela de aceitação de um solve linear, direto ou
      adjunto, cujo Krylov não atingiu a própria tolerância (DR-0005); ``None`` usa ``1e-7`` em
      float64 e ``1e-4`` em float32 (DR-0006);
    * ``on_failure="nan"`` envenena estado/adjunto não convergidos com NaN.
    """

    forward: KrylovConfig = field(default_factory=KrylovConfig)
    adjoint: KrylovConfig | None = None
    linear: bool = True
    newton_rtol: float | None = None
    newton_atol: float = 0.0
    newton_maxiter: int = 25
    on_failure: Literal["nan", "ignore"] = "nan"

    def __post_init__(self) -> None:
        if self.on_failure not in ("nan", "ignore"):
            raise ValueError("on_failure deve ser 'nan' ou 'ignore'")
        if self.newton_maxiter < 1:
            raise ValueError("newton_maxiter deve ser >= 1")

    @property
    def adjoint_config(self) -> KrylovConfig:
        return self.forward if self.adjoint is None else self.adjoint

    def newton_tolerances(self, dtype: np.dtype) -> tuple[float, float]:
        if self.newton_rtol is not None:
            return self.newton_rtol, self.newton_atol
        return (1e-7 if np.dtype(dtype) == np.float64 else 1e-4), self.newton_atol

    def with_method(self, method: KrylovMethod) -> SolverConfig:
        adj = None if self.adjoint is None else replace(self.adjoint, method=method)
        return replace(self, forward=replace(self.forward, method=method), adjoint=adj)


class KrylovInfo(NamedTuple):
    iterations: jax.Array  # int32
    residual_norm: jax.Array  # resíduo verdadeiro ‖b − A x‖
    converged: jax.Array  # bool


class SolveInfo(NamedTuple):
    """Diagnóstico (não diferenciável) do solve direto."""

    krylov_iterations: jax.Array
    newton_iterations: jax.Array
    residual_norm: jax.Array  # ‖R(u*)‖ verdadeiro
    converged: jax.Array


# --------------------------------------------------------------------------- #
# Solvers de Krylov (laços lax.while_loop; nunca diferenciados)
# --------------------------------------------------------------------------- #
def _precond(diag_inv: PyTree | None) -> Operator:
    if callable(diag_inv):
        return diag_inv
    if diag_inv is None:
        return lambda v: v
    return lambda v: tree_mul(diag_inv, v)


def _tol(cfg: KrylovConfig, b: PyTree) -> jax.Array:
    rtol, atol = cfg.tolerances(tree_dtype(b))
    return jnp.maximum(rtol * tree_norm(b), atol)


def _finish(
    op: Operator, b: PyTree, x: PyTree, it: jax.Array, tol: jax.Array
) -> tuple[PyTree, KrylovInfo]:
    res = tree_norm(tree_sub(b, op(x)))
    ok = jnp.isfinite(res) & (res <= tol * (1.0 + 1e-6) + jnp.finfo(res.dtype).tiny)
    return x, KrylovInfo(it.astype(jnp.int32), res, ok)


def cg(
    op: Operator, b: PyTree, x0: PyTree, diag_inv: PyTree | None, cfg: KrylovConfig
) -> tuple[PyTree, KrylovInfo]:
    """Gradientes Conjugados pré-condicionados (operadores simétricos positivos definidos)."""
    m = _precond(diag_inv)
    tol = _tol(cfg, b)
    r0 = tree_sub(b, op(x0))
    z0 = m(r0)
    state0 = (x0, r0, z0, tree_dot(r0, z0), jnp.asarray(0), jnp.asarray(False))

    def cond(s: tuple) -> jax.Array:
        _, r, _, _, k, broke = s
        return (k < cfg.maxiter) & (tree_norm(r) > tol) & ~broke

    def body(s: tuple) -> tuple:
        x, r, p, rz, k, _ = s
        ap = op(p)
        pap = tree_dot(p, ap)
        broke = ~(pap > 0)  # curvatura não positiva: operador não-SPD ⇒ interrompe
        alpha = _safe_div(rz, pap)
        x = tree_axpy(alpha, p, x)
        r = tree_axpy(-alpha, ap, r)
        # Verifique a primeira indicação de convergência com o resíduo verdadeiro.
        # Se houver erro de arredondamento na recorrência, reinicie a direção com M r.
        candidate = tree_norm(r) <= tol
        r = jax.lax.cond(candidate, lambda: tree_sub(b, op(x)), lambda: r)
        z = m(r)
        rz_new = tree_dot(r, z)
        p = tree_axpy(jnp.where(candidate, 0.0, _safe_div(rz_new, rz)), p, z)
        return x, r, p, rz_new, k + 1, broke

    x, _, _, _, k, _ = jax.lax.while_loop(cond, body, state0)
    return _finish(op, b, x, k, tol)


def bicgstab(
    op: Operator, b: PyTree, x0: PyTree, diag_inv: PyTree | None, cfg: KrylovConfig
) -> tuple[PyTree, KrylovInfo]:
    """BiCGSTAB (van der Vorst) pré-condicionado à direita (operadores não simétricos)."""
    m = _precond(diag_inv)
    tol = _tol(cfg, b)
    r0 = tree_sub(b, op(x0))
    one = jnp.ones((), tree_dtype(b))
    zeros = tree_zeros_like(b)
    state0 = (x0, r0, r0, zeros, zeros, one, one, one, jnp.asarray(0), jnp.asarray(False))

    def cond(s: tuple) -> jax.Array:
        r, k, broke = s[1], s[8], s[9]
        return (k < cfg.maxiter) & (tree_norm(r) > tol) & ~broke

    def body(s: tuple) -> tuple:
        x, r, r_hat, p, v, rho, alpha, omega, k, _ = s
        rho_new = tree_dot(r_hat, r)
        beta = _safe_div(rho_new, rho) * _safe_div(alpha, omega)
        p = tree_add(r, tree_scale(beta, tree_axpy(-omega, v, p)))
        p_hat = m(p)
        v = op(p_hat)
        rv = tree_dot(r_hat, v)
        alpha = _safe_div(rho_new, rv)
        s_vec = tree_axpy(-alpha, v, r)
        done_s = tree_norm(s_vec) <= tol
        s_hat = m(s_vec)
        t = op(s_hat)
        tt = tree_dot(t, t)
        omega = jnp.where(done_s, 0.0, _safe_div(tree_dot(t, s_vec), tt))
        x = tree_add(x, tree_add(tree_scale(alpha, p_hat), tree_scale(omega, s_hat)))
        r = tree_axpy(-omega, t, s_vec)
        broke = (rho_new == 0) | (rv == 0) | (~done_s & ((tt == 0) | (omega == 0)))
        return x, r, r_hat, p, v, rho_new, alpha, jnp.where(done_s, one, omega), k + 1, broke

    out = jax.lax.while_loop(cond, body, state0)
    return _finish(op, b, out[0], out[8], tol)


def minres(
    op: Operator, b: PyTree, x0: PyTree, diag_inv: PyTree | None, cfg: KrylovConfig
) -> tuple[PyTree, KrylovInfo]:
    """MINRES pré-condicionado (Paige–Saunders) para operadores **simétricos indefinidos**.

    Recorrência curta (memória O(1) em vetores, sem reinício — o GMRES(m) reiniciado pode
    estagnar em pontos de sela simétricos) e resíduo monótono. Exige pré-condicionador SPD
    (o Jacobi por blocos com diagonais positivas o é). O critério interno usa a norma
    :math:`M`-ponderada do resíduo; ciclos externos reiniciam a partir do iterado atual até o
    resíduo verdadeiro (norma 2) atingir a tolerância.
    """
    m = _precond(diag_inv)
    tol = _tol(cfg, b)
    rtol, _ = cfg.tolerances(tree_dtype(b))
    dtype = tree_dtype(b)
    eps = jnp.finfo(dtype).eps
    zero = tree_zeros_like(b)

    def cycle(x: PyTree, budget: jax.Array) -> tuple[PyTree, jax.Array]:
        r1 = tree_sub(b, op(x))
        y = m(r1)
        beta1 = jnp.sqrt(jnp.maximum(tree_dot(r1, y), 0.0))
        target = rtol * beta1
        one = jnp.ones((), dtype)
        st0 = (
            jnp.asarray(0),
            x,
            r1,
            r1,
            y,
            0.0 * one,
            beta1,
            0.0 * one,
            0.0 * one,
            beta1,
            -one,
            0.0 * one,
            zero,
            zero,
            beta1 == 0,
        )

        def cond(st: tuple) -> jax.Array:
            k, phibar, done = st[0], st[9], st[14]
            return (k < budget) & (phibar > target) & ~done

        def body(st: tuple) -> tuple:
            k, x, r1, r2, y, oldb, beta, dbar, epsln, phibar, cs, sn, w, w2, _ = st
            v = tree_scale(1.0 / beta, y)
            y = op(v)
            y = tree_axpy(-jnp.where(k >= 1, _safe_div(beta, oldb), 0.0), r1, y)
            alfa = tree_dot(v, y)
            y = tree_axpy(-alfa / beta, r2, y)
            r1, r2 = r2, y
            y = m(r2)
            oldb = beta
            beta = jnp.sqrt(jnp.maximum(tree_dot(r2, y), 0.0))
            oldeps = epsln
            delta = cs * dbar + sn * alfa
            gbar = sn * dbar - cs * alfa
            epsln = sn * beta
            dbar = -cs * beta
            gamma = jnp.maximum(jnp.sqrt(gbar * gbar + beta * beta), eps)
            cs = gbar / gamma
            sn = beta / gamma
            phi = cs * phibar
            phibar = sn * phibar
            w1, w2 = w2, w
            w = tree_scale(
                1.0 / gamma, tree_sub(tree_sub(v, tree_scale(oldeps, w1)), tree_scale(delta, w2))
            )
            x = tree_axpy(phi, w, x)
            done = (beta == 0) | ~jnp.isfinite(phibar)  # término exato (lucky breakdown) ou falha
            return k + 1, x, r1, r2, y, oldb, beta, dbar, epsln, phibar, cs, sn, w, w2, done

        out = jax.lax.while_loop(cond, body, st0)
        return out[1], out[0]

    def outer_cond(s: tuple) -> jax.Array:
        _, total, res, stalled = s
        return (total < cfg.maxiter) & (res > tol) & ~stalled

    def outer_body(s: tuple) -> tuple:
        x, total, _, _ = s
        x, its = cycle(x, cfg.maxiter - total)
        res = tree_norm(tree_sub(b, op(x)))
        return x, total + its, res, its == 0

    res0 = tree_norm(tree_sub(b, op(x0)))
    x, total, _, _ = jax.lax.while_loop(
        outer_cond, outer_body, (x0, jnp.asarray(0), res0, jnp.asarray(False))
    )
    return _finish(op, b, x, total, tol)


def cocr(
    op: Operator, b: PyTree, x0: PyTree, diag_inv: PyTree | None, cfg: KrylovConfig
) -> tuple[PyTree, KrylovInfo]:
    """Resíduos conjugados para uma matriz **complexa simétrica** (:math:`A = A^T`, não hermitiana).

    Ref: DR-0009, alternativa H; Sogabe e Zhang, J. Comput. Appl. Math. 199 (2007) 297–303.

    O sistema chega em forma real: o eixo 0 de cada array de ``b`` tem tamanho 2, a parte real e a
    imaginária, e ``op`` é o par real de :math:`A`. O sistema transposto desse par é o de
    :math:`\\bar A`, também simétrica: o mesmo método serve ao adjunto.

    Recorrência curta, uma aplicação do operador e uma do pré-condicionador (real e simétrico) por
    iteração. Os produtos internos não são conjugados: nada é minimizado, o resíduo pode subir, e um
    produto nulo interrompe a iteração, que então é relatada como não convergida.
    """
    for leaf in jax.tree_util.tree_leaves(b):
        if leaf.ndim == 0 or leaf.shape[0] != 2:
            raise ValueError(
                f"cocr: o eixo 0 deve ter as partes real e imaginária; forma recebida {leaf.shape}"
            )
    m = _precond(diag_inv)
    tol = _tol(cfg, b)

    def join(pair: PyTree) -> PyTree:
        return _tm(lambda a: jax.lax.complex(a[0], a[1]), pair)

    def split(z: PyTree) -> PyTree:
        return _tm(lambda a: jnp.stack((a.real, a.imag)), z)

    def apply(f: Operator, z: PyTree) -> PyTree:
        return join(f(split(z)))

    rhs = join(b)

    def start(x: PyTree) -> tuple[PyTree, PyTree]:
        r = tree_sub(rhs, apply(op, x))
        return r, apply(m, r)

    x = join(x0)
    r, z = start(x)
    zero = tree_zeros_like(r)
    one = jnp.ones((), tree_dtype(r))
    state0 = (x, r, z, zero, zero, one, jnp.asarray(0), jnp.asarray(False))

    def cond(s: tuple) -> jax.Array:
        r, k, broke = s[1], s[6], s[7]
        return (k < cfg.maxiter) & (tree_norm(split(r)) > tol) & ~broke

    def body(s: tuple) -> tuple:
        x, r, z, p, ap, rho, k, _ = s
        az = apply(op, z)
        rho_new = tree_dot(z, az)
        beta = _safe_div(rho_new, rho)
        p, ap = tree_axpy(beta, p, z), tree_axpy(beta, ap, az)
        q = apply(m, ap)
        curvature = tree_dot(ap, q)
        alpha = _safe_div(rho_new, curvature)
        x = tree_axpy(alpha, p, x)
        r, z = tree_axpy(-alpha, ap, r), tree_axpy(-alpha, q, z)
        # como no CG: a primeira indicação de convergência é conferida com o resíduo verdadeiro, e a
        # iteração recomeça dele se a recorrência se tiver afastado
        candidate = tree_norm(split(r)) <= tol
        r, z = jax.lax.cond(candidate, lambda: start(x), lambda: (r, z))
        p, ap = (tree_where(candidate, zero, v) for v in (p, ap))
        broke = (rho_new == 0) | (curvature == 0)
        return x, r, z, p, ap, rho_new, k + 1, broke

    out = jax.lax.while_loop(cond, body, state0)
    return _finish(op, b, split(out[0]), out[6], tol)


def gmres(
    op: Operator, b: PyTree, x0: PyTree, diag_inv: PyTree | None, cfg: KrylovConfig
) -> tuple[PyTree, KrylovInfo]:
    """GMRES(m) com reinício, pré-condicionado à direita (resíduo minimizado é o verdadeiro).

    Arnoldi com Gram–Schmidt clássico reortogonalizado (CGS2, vetorizado) e rotações de
    Givens; ``maxiter`` conta o total de iterações de Arnoldi.
    """
    m_op = _precond(diag_inv)
    flat_b, unravel = ravel_pytree(b)
    n = int(flat_b.shape[0])
    mm = max(1, min(cfg.restart, n))
    dtype = flat_b.dtype
    tol = _tol(cfg, b)

    def a_flat(v: jax.Array) -> jax.Array:
        return ravel_pytree(op(unravel(v)))[0]

    def m_flat(v: jax.Array) -> jax.Array:
        return ravel_pytree(m_op(unravel(v)))[0]

    def cycle(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        r = flat_b - a_flat(x)
        beta = jnp.linalg.norm(r)
        basis = jnp.zeros((mm + 1, n), dtype).at[0].set(_safe_div(1.0, beta) * r)
        hess = jnp.zeros((mm + 1, mm), dtype)
        cs = jnp.zeros((mm,), dtype)
        sn = jnp.zeros((mm,), dtype)
        g = jnp.zeros((mm + 1,), dtype).at[0].set(beta)
        rows = jnp.arange(mm + 1)

        def arnoldi_cond(s: tuple) -> jax.Array:
            j, res = s[0], s[-1]
            return (j < mm) & (res > tol)

        def arnoldi_body(s: tuple) -> tuple:
            j, basis, hess, cs, sn, g, _ = s
            w = a_flat(m_flat(basis[j]))
            mask = rows <= j
            h1 = jnp.where(mask, basis @ w, 0.0)
            w = w - basis.T @ h1
            h2 = jnp.where(mask, basis @ w, 0.0)
            w = w - basis.T @ h2
            hcol = h1 + h2
            hnext = jnp.linalg.norm(w)
            basis = basis.at[j + 1].set(_safe_div(1.0, hnext) * w)
            hcol = hcol.at[j + 1].set(hnext)

            def rotate(i: jax.Array, hc: jax.Array) -> jax.Array:
                a, bb = hc[i], hc[jnp.minimum(i + 1, mm)]
                c, sgn = cs[i], sn[i]
                use = i < j
                hc = hc.at[i].set(jnp.where(use, c * a + sgn * bb, a))
                return hc.at[jnp.minimum(i + 1, mm)].set(jnp.where(use, -sgn * a + c * bb, bb))

            hcol = jax.lax.fori_loop(0, mm, rotate, hcol)
            a, bb = hcol[j], hcol[j + 1]
            den = jnp.sqrt(a * a + bb * bb)
            c = jnp.where(den > 0, a / jnp.where(den > 0, den, 1.0), 1.0)
            sgn = jnp.where(den > 0, bb / jnp.where(den > 0, den, 1.0), 0.0)
            hcol = hcol.at[j].set(den).at[j + 1].set(0.0)
            cs = cs.at[j].set(c)
            sn = sn.at[j].set(sgn)
            gj = g[j]
            g = g.at[j].set(c * gj).at[j + 1].set(-sgn * gj)
            hess = hess.at[:, j].set(hcol)
            return j + 1, basis, hess, cs, sn, g, jnp.abs(g[j + 1])

        j, basis, hess, cs, sn, g, _ = jax.lax.while_loop(
            arnoldi_cond, arnoldi_body, (jnp.asarray(0), basis, hess, cs, sn, g, beta)
        )
        valid = jnp.arange(mm) < j
        upper = jnp.where(valid[:, None] & valid[None, :], hess[:mm, :mm], jnp.eye(mm, dtype=dtype))
        rhs = jnp.where(valid, g[:mm], 0.0)
        y = jax.scipy.linalg.solve_triangular(upper, rhs, lower=False)
        return x + m_flat(basis[:mm].T @ y), j

    def outer_cond(s: tuple) -> jax.Array:
        _, total, res, stalled = s
        return (total < cfg.maxiter) & (res > tol) & ~stalled

    def outer_body(s: tuple) -> tuple:
        x, total, _, _ = s
        x, j = cycle(x)
        res = jnp.linalg.norm(flat_b - a_flat(x))
        return x, total + j, res, j == 0

    x_flat0 = ravel_pytree(x0)[0]
    res0 = jnp.linalg.norm(flat_b - a_flat(x_flat0))
    x_flat, total, _, _ = jax.lax.while_loop(
        outer_cond, outer_body, (x_flat0, jnp.asarray(0), res0, jnp.asarray(False))
    )
    return _finish(op, b, unravel(x_flat), total, tol)


_KRYLOV = {"cg": cg, "minres": minres, "cocr": cocr, "bicgstab": bicgstab, "gmres": gmres}


def krylov_solve(
    op: Operator,
    b: PyTree,
    cfg: KrylovConfig,
    diag_inv: PyTree | None = None,
    x0: PyTree | None = None,
) -> tuple[PyTree, KrylovInfo]:
    """Resolve :math:`A\\mathbf x = \\mathbf b` *matrix-free* com o método de ``cfg``."""
    x0 = tree_zeros_like(b) if x0 is None else x0
    return _KRYLOV[cfg.method](op, b, x0, diag_inv, cfg)


# --------------------------------------------------------------------------- #
# Newton–Krylov (solve direto, não diferenciado)
# --------------------------------------------------------------------------- #
def newton_krylov(
    residual: Operator,
    u0: PyTree,
    cfg: SolverConfig,
    diag_inv: PyTree | None = None,
    u_ref: PyTree | None = None,
) -> tuple[PyTree, SolveInfo]:
    """Resolve :math:`\\mathcal R(\\mathbf u) = 0` (Jacobiano *matrix-free* via ``jax.linearize``).

    No caso não linear o estado é aceito quando
    :math:`\\|\\mathcal R(\\mathbf u)\\| \\le \\mathrm{rtol}\\,\\|\\mathcal R(\\mathbf u_{ref})\\|`.
    ``u_ref=None`` usa o ponto de partida ``u0``. Quem parte de um estado já próximo da solução
    deve informar ``u_ref``: relativo a um resíduo inicial minúsculo, o alvo cairia abaixo do
    arredondamento e uma solução correta seria recusada (DR-0005, §4.4).
    """
    if cfg.linear:
        r0, jvp = jax.linearize(residual, u0)
        du, kinfo = krylov_solve(jvp, tree_scale(-1.0, r0), cfg.forward, diag_inv)
        u = tree_add(u0, du)
        rnorm = tree_norm(residual(u))
        rtol, atol = cfg.newton_tolerances(tree_dtype(u0))
        ok = kinfo.converged | (rnorm <= jnp.maximum(rtol * tree_norm(r0), atol))
        return u, SolveInfo(
            kinfo.iterations, jnp.asarray(1, jnp.int32), rnorm, ok & jnp.isfinite(rnorm)
        )

    rtol, atol = cfg.newton_tolerances(tree_dtype(u0))
    r_init = residual(u0)
    r_ref = r_init if u_ref is None else residual(u_ref)
    target = jnp.maximum(rtol * tree_norm(r_ref), atol)

    def cond(s: tuple) -> jax.Array:
        _, rnorm, k, _, ok = s
        return (k < cfg.newton_maxiter) & (rnorm > target) & ok

    def body(s: tuple) -> tuple:
        u, _, k, its, _ = s
        r, jvp = jax.linearize(residual, u)
        du, kinfo = krylov_solve(jvp, tree_scale(-1.0, r), cfg.forward, diag_inv)
        u = tree_add(u, du)
        rnorm = tree_norm(residual(u))
        return u, rnorm, k + 1, its + kinfo.iterations, jnp.isfinite(rnorm)

    u, rnorm, k, its, finite = jax.lax.while_loop(
        cond,
        body,
        (u0, tree_norm(r_init), jnp.asarray(0), jnp.asarray(0, jnp.int32), jnp.asarray(True)),
    )
    ok = finite & (rnorm <= target * (1.0 + 1e-6) + jnp.finfo(rnorm.dtype).tiny)
    return u, SolveInfo(its, k.astype(jnp.int32), rnorm, ok)


# --------------------------------------------------------------------------- #
# Solve implícito com regra adjunta (custom_vjp)
# --------------------------------------------------------------------------- #
def _poison(flag: jax.Array, tree: PyTree, cfg: SolverConfig) -> PyTree:
    if cfg.on_failure == "ignore":
        return tree
    return _tm(lambda a: jnp.where(flag, a, jnp.nan), tree)


def _report_lost_forward(info: SolveInfo, coupled: bool, cfg: SolverConfig) -> None:
    """Avisa que o estado se perdeu e em que solve: linear, Newton ou ponto fixo entre módulos."""
    if cfg.on_failure == "ignore":
        return
    if coupled:
        text = "[acoplamento] o ponto fixo entre módulos não convergiu: {n} varreduras, "
    elif cfg.linear:
        text = "[solve direto] o solve linear do estado não convergiu: "
    else:
        text = "[Newton] a iteração não atingiu o alvo: {n} passos, "
    text += "{k} iterações de Krylov, ‖R‖ = {r:.2e}; o estado é NaN"

    def warn(krylov: jax.Array, outer: jax.Array, residual: jax.Array) -> None:
        values: dict[str, Any] = {"k": krylov, "r": residual}
        if coupled or not cfg.linear:
            values["n"] = outer
        jax.debug.print(text, **values)

    jax.lax.cond(
        jnp.logical_not(info.converged),
        warn,
        lambda krylov, outer, residual: None,
        info.krylov_iterations,
        info.newton_iterations,
        info.residual_norm,
    )


def _report_lost_adjoint(
    ok: jax.Array,
    u: PyTree,
    info: KrylovInfo,
    rhs_norm: jax.Array,
    coupled: bool,
    cfg: SolverConfig,
) -> None:
    """Avisa quando só o adjunto se perdeu (estado finito), com iterações e resíduo.

    A regra adjunta não tem como devolver um diagnóstico; sem o aviso, um gradiente perdido
    chega ao chamador apenas como NaN."""
    if cfg.on_failure == "ignore":
        return
    tag = "[adjunto acoplado]" if coupled else "[adjunto]"

    def warn(iterations: jax.Array, relative: jax.Array) -> None:
        jax.debug.print(
            tag + " o estado convergiu, mas o solve adjunto não: {k} iterações, "
            "resíduo relativo {r:.2e}; o gradiente é NaN",
            k=iterations,
            r=relative,
        )

    jax.lax.cond(
        ~ok & jnp.isfinite(tree_norm(u)),
        warn,
        lambda iterations, relative: None,
        info.iterations,
        _safe_div(info.residual_norm, rhs_norm),
    )


def _diag(precond: Callable[..., PyTree] | None, params: PyTree, pc: tuple) -> PyTree | None:
    return None if precond is None else precond(params, *pc)


def _forward_solve(
    residual: Callable[..., PyTree],
    precond: Callable[..., PyTree] | None,
    forward: Callable[..., tuple[PyTree, SolveInfo]] | None,
    cfg: SolverConfig,
    u0: PyTree,
    u_ref: PyTree | None,
    params: PyTree,
    rc: tuple,
    pc: tuple,
    fc: tuple,
) -> tuple[PyTree, SolveInfo]:
    def res_fn(u: PyTree) -> PyTree:
        return residual(u, params, *rc)

    if forward is None:
        u, info = newton_krylov(res_fn, u0, cfg, _diag(precond, params, pc), u_ref)
    else:
        u, info = forward(u0, params, *fc)
    _report_lost_forward(info, forward is not None, cfg)
    return _poison(info.converged, u, cfg), info


@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3))
def _implicit(residual, precond, forward, cfg, u0, u_ref, params, rc, pc, fc):  # type: ignore[no-untyped-def]
    return _forward_solve(residual, precond, forward, cfg, u0, u_ref, params, rc, pc, fc)


def _implicit_fwd(residual, precond, forward, cfg, u0, u_ref, params, rc, pc, fc):  # type: ignore[no-untyped-def]
    u, info = _forward_solve(residual, precond, forward, cfg, u0, u_ref, params, rc, pc, fc)
    return (u, info), (u, params, rc, pc, fc)


def _implicit_bwd(residual, precond, forward, cfg, saved, cotangents):  # type: ignore[no-untyped-def]
    u, params, rc, pc, fc = saved
    u_bar = cotangents[0]
    # (∂R/∂U)^T v por AD reversa no estado convergido — Ref: Eq. (adjoint_sys)
    _, vjp_u = jax.vjp(lambda v: residual(v, params, *rc), u)

    def op_t(w: PyTree) -> PyTree:
        return vjp_u(w)[0]

    rhs = tree_scale(-1.0, u_bar)
    psi, ainfo = krylov_solve(op_t, rhs, cfg.adjoint_config, _diag(precond, params, pc))
    # A mesma regra do solve direto linear (DR-0005, alternativa B): convergiu, ou o resíduo
    # verdadeiro está dentro da janela, relativa ao lado direito do sistema adjunto.
    window, _ = cfg.newton_tolerances(tree_dtype(u))
    rhs_norm = tree_norm(rhs)
    ok = ainfo.converged | (ainfo.residual_norm <= window * rhs_norm)
    ok = ok & jnp.isfinite(ainfo.residual_norm)
    _report_lost_adjoint(ok, u, ainfo, rhs_norm, forward is not None, cfg)
    psi = _poison(ok, psi, cfg)
    # Ψ^T ∂R/∂π — Ref: Eq. (adjoint_grad) (o termo explícito ∂L/∂π é somado pelo AD externo)
    _, vjp_p = jax.vjp(lambda p, c: residual(u, p, *c), params, rc)
    params_bar, rc_bar = vjp_p(psi)
    # u0 e u_ref não recebem cotangente (None = zero): não afetam a solução
    return (tree_zeros_like(u), None, params_bar, rc_bar, tree_zeros_like(pc), tree_zeros_like(fc))


_implicit.defvjp(_implicit_fwd, _implicit_bwd)


def implicit_solve(
    residual: Callable[[PyTree, PyTree], PyTree],
    u0: PyTree,
    params: PyTree,
    config: SolverConfig,
    preconditioner: Callable[[PyTree], PyTree] | None = None,
    forward: Callable[[PyTree, PyTree], tuple[PyTree, SolveInfo]] | None = None,
    u_ref: PyTree | None = None,
) -> tuple[PyTree, SolveInfo]:
    """Resolve :math:`\\mathcal R(\\mathbf u, \\boldsymbol\\pi) = 0` com derivadas pelo método adjunto.

    Parâmetros
    ----------
    residual:
        ``residual(u, params) -> pytree`` com a estrutura de ``u``.
    u0:
        estimativa inicial (sem cotangente).
    params:
        pytree diferenciável :math:`\\boldsymbol\\pi` (densidade, campos acoplados, …).
    preconditioner:
        ``preconditioner(params) -> diag_inv`` (Jacobi, mesma estrutura de ``u``). A diagonal
        de :math:`A^T` é a de :math:`A`. Também aceita um pytree chamável que aplica uma
        inversa aproximada simétrica (SPD para CG/MINRES/COCR) no direto e no adjunto. Não afeta a
        solução, portanto não recebe cotangente.
    forward:
        solver direto alternativo ``forward(u0, params) -> (u, SolveInfo)`` (ex.: ponto fixo
        particionado do acoplador); a regra adjunta continua a usar ``residual``.
    u_ref:
        estado cujo resíduo é a referência do alvo do Newton (ver :func:`newton_krylov`);
        ``None`` usa ``u0``. Sem efeito em problemas lineares e quando ``forward`` é dado.

    Retorna ``(u*, info)``; ``info`` é diagnóstico **não diferenciável**.
    """
    res_c, r_consts = jax.closure_convert(residual, u0, params)
    if preconditioner is None:
        pre_c, p_consts = None, list[Any]()
    else:
        pre_c, p_consts = jax.closure_convert(preconditioner, params)
    if forward is None:
        fwd_c, f_consts = None, list[Any]()
    else:
        fwd_c, f_consts = jax.closure_convert(forward, u0, params)
    return _implicit(
        res_c,
        pre_c,
        fwd_c,
        config,
        u0,
        u_ref,
        params,
        tuple(r_consts),
        tuple(p_consts),
        tuple(f_consts),
    )
