"""Autovalores generalizados *matrix-free*, com derivada: os maiores :math:`\\mu` de
:math:`M\\varphi = \\mu K\\varphi`.

Ref: se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex (§4.1 a §4.3 e §7).

:math:`K` é simétrico definido positivo e :math:`M` simétrico semidefinido, os dois dados como
funções que aplicam o operador a um vetor. Com :math:`\\mu = 1/\\omega^2` as menores frequências são os
maiores :math:`\\mu`, e as células sem massa (núcleo de :math:`M`) ficam no outro extremo do espectro.

* **Método.** LOBPCG em bloco com base :math:`[X, W, P]` ortonormalizada no produto interno de
  :math:`K`; :math:`W` é o resíduo pré-condicionado por uma inversa aproximada de :math:`K`. As formas
  são fixas e a memória não depende do número de iterações.
* **Aceitação.** O resíduo :math:`\\|M\\varphi-\\mu K\\varphi\\|/\\|M\\varphi\\|` de cada modo pedido e a
  ortogonalidade :math:`|\\varphi_i^TK\\varphi_j-\\delta_{ij}|`, os dois recalculados com os operadores e
  não com as recorrências. Sem convergência o resultado é NaN e a perda é relatada.
* **Grupos de valores próximos.** Se o último modo pedido tem vizinho a menos de ``cluster_rtol``,
  o grupo inteiro entra. Se o grupo chega ao fim do bloco, o cálculo recomeça com um bloco maior,
  até ``max_modes``; se nem assim termina, ``info.complete`` é falso.
* **Derivada.** :math:`d\\mu_i = \\varphi_i^T(dM - \\mu_i\\,dK)\\varphi_i` com
  :math:`\\varphi_i^TK\\varphi_i=1`, sem solve adjunto. Dentro de um grupo de valores iguais ela só tem
  sentido para funções simétricas do grupo completo, como :func:`aggregate_largest`; por isso os
  modos não têm derivada, e pedir uma devolve NaN com aviso.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tecton.physics.adjoint import PyTree, _precond, _safe_div

BlockOperator = Callable[[jax.Array], jax.Array]


@dataclass(frozen=True)
class EigenConfig:
    """Configuração do solver (``frozen`` ⇒ estática para o XLA).

    * ``modes``: modos pedidos; ``max_modes``: limite ao completar um grupo de valores próximos;
    * ``guard``: vetores além dos pedidos. O primeiro deles diz se o grupo terminou;
    * ``rtol``: resíduo dos modos usados; ``guard_rtol``: do primeiro vetor de guarda. ``None`` usa
      ``1e-7`` e ``1e-3`` em float64, ``1e-3`` e ``1e-2`` em float32;
    * ``cluster_rtol``: diferença relativa em :math:`\\mu` abaixo da qual dois valores são próximos;
    * ``maxiter``: total de iterações, somando os blocos.
    """

    modes: int = 4
    max_modes: int = 12
    guard: int = 2
    rtol: float | None = None
    guard_rtol: float | None = None
    cluster_rtol: float = 1e-2
    maxiter: int = 300
    seed: int = 0
    on_failure: Literal["nan", "ignore"] = "nan"

    def __post_init__(self) -> None:
        if self.modes < 1 or self.guard < 1 or self.maxiter < 1:
            raise ValueError("modes, guard e maxiter devem ser >= 1")
        if self.max_modes < self.modes:
            raise ValueError("max_modes deve ser >= modes")
        if not 0.0 < self.cluster_rtol < 1.0:
            raise ValueError("cluster_rtol deve estar em (0, 1)")
        for name in ("rtol", "guard_rtol"):
            value = getattr(self, name)
            if value is not None and not 0.0 < value < 1.0:
                raise ValueError(f"{name} deve estar em (0, 1)")
        if self.on_failure not in ("nan", "ignore"):
            raise ValueError("on_failure deve ser 'nan' ou 'ignore'")

    @property
    def block_modes(self) -> tuple[int, ...]:
        """Modos que cada bloco pode devolver: ``modes``, o dobro, …, ``max_modes``."""
        sizes = [self.modes]
        while sizes[-1] < self.max_modes:
            sizes.append(min(2 * sizes[-1], self.max_modes))
        return tuple(sizes)

    def tolerances(self, dtype: Any) -> tuple[float, float]:
        double = np.dtype(dtype) == np.float64
        rtol = self.rtol if self.rtol is not None else (1e-7 if double else 1e-3)
        guard = self.guard_rtol if self.guard_rtol is not None else (1e-3 if double else 1e-2)
        return rtol, max(rtol, guard)


class EigenInfo(NamedTuple):
    """Diagnóstico (não diferenciável)."""

    iterations: jax.Array  # total, somando os blocos
    used: jax.Array  # modos usados: os pedidos e os que completam o último grupo
    residuals: jax.Array  # (max_modes,) resíduo normalizado verdadeiro; 0 além de used
    orthogonality: jax.Array  # max |φ_i K φ_j − δ_ij| entre os modos usados
    next_ratio: jax.Array  # μ do primeiro valor deixado de fora sobre o último usado
    complete: jax.Array  # o último grupo não foi cortado
    converged: jax.Array


class _State(NamedTuple):
    mu: jax.Array
    x: jax.Array
    kx: jax.Array
    mx: jax.Array
    p: jax.Array
    kp: jax.Array
    mp: jax.Array
    iteration: jax.Array
    done: jax.Array


class _Result(NamedTuple):
    mu: jax.Array
    modes: jax.Array
    info: EigenInfo


# --------------------------------------------------------------------------- #
# Álgebra de blocos: (modos, *forma do campo)
# --------------------------------------------------------------------------- #
def _inner(a: jax.Array, b: jax.Array) -> jax.Array:
    return a.reshape(a.shape[0], -1) @ b.reshape(b.shape[0], -1).T


def _mix(coefficients: jax.Array, a: jax.Array) -> jax.Array:
    return (coefficients @ a.reshape(a.shape[0], -1)).reshape(-1, *a.shape[1:])


def _norms(a: jax.Array) -> jax.Array:
    return jnp.linalg.norm(a.reshape(a.shape[0], -1), axis=1)


def _rayleigh_ritz(gram_k: jax.Array, gram_m: jax.Array, keep: int) -> tuple[jax.Array, jax.Array]:
    """Os ``keep`` maiores valores de Ritz e os coeficientes K-ortonormais (por linhas).

    A base é ortonormalizada pela matriz de Gram escalada. Direções dependentes dentro do
    arredondamento são descartadas: ficam com coeficiente zero e valor −1, abaixo de qualquer
    valor de :math:`M` semidefinido.
    """
    diagonal = jnp.diagonal(gram_k)
    scale = jnp.where(diagonal > 0, 1.0 / jnp.sqrt(jnp.where(diagonal > 0, diagonal, 1.0)), 0.0)
    scaled = scale[:, None] * gram_k * scale[None, :]
    w, u = jnp.linalg.eigh(0.5 * (scaled + scaled.T))
    used = w > jnp.finfo(w.dtype).eps ** 0.6 * w[-1]
    t = scale[:, None] * u * jnp.where(used, 1.0 / jnp.sqrt(jnp.where(used, w, 1.0)), 0.0)
    a = t.T @ gram_m @ t
    a = 0.5 * (a + a.T) - jnp.diag(jnp.where(used, 0.0, 1.0).astype(a.dtype))
    theta, q = jnp.linalg.eigh(a)
    return theta[::-1][:keep], (t @ q[:, ::-1][:, :keep]).T


def _select(mu: jax.Array, cfg: EigenConfig, limit: int) -> tuple[jax.Array, jax.Array]:
    """Quantos modos usar e se o último grupo terminou dentro de ``limit``."""
    close = mu[1:] >= (1.0 - cfg.cluster_rtol) * mu[:-1]
    chain = jnp.cumprod(close[cfg.modes - 1 : limit].astype(jnp.int32))
    count = cfg.modes + jnp.sum(chain[: limit - cfg.modes])
    return count.astype(jnp.int32), chain[-1] == 0


# --------------------------------------------------------------------------- #
# Um bloco
# --------------------------------------------------------------------------- #
def _solve_block(
    mass: BlockOperator,
    stiffness: BlockOperator,
    precondition: BlockOperator,
    start: jax.Array,
    cfg: EigenConfig,
    spent: jax.Array,
) -> tuple[jax.Array, jax.Array, EigenInfo]:
    m = start.shape[0]
    limit = m - cfg.guard
    rtol, guard_rtol = cfg.tolerances(start.dtype)
    index = jnp.arange(m)
    expand = (slice(None),) + (None,) * (start.ndim - 1)

    def residual(mu: jax.Array, kx: jax.Array, mx: jax.Array) -> tuple[jax.Array, jax.Array]:
        r = mx - mu[expand] * kx
        return r, _safe_div(_norms(r), _norms(mx))

    def accepted(mu: jax.Array, relative: jax.Array) -> jax.Array:
        count, _ = _select(mu, cfg, limit)
        target = jnp.where(index < count, rtol, jnp.where(index == count, guard_rtol, jnp.inf))
        return jnp.all((relative <= target) & ((mu > 0) | (index >= count)))

    def refresh(x: jax.Array, iteration: jax.Array) -> _State:
        """Operadores aplicados de novo: sem o erro acumulado pelas recorrências."""
        kx, mx = stiffness(x), mass(x)
        mu, c = _rayleigh_ritz(_inner(x, kx), _inner(x, mx), m)
        x, kx, mx = _mix(c, x), _mix(c, kx), _mix(c, mx)
        zero = jnp.zeros_like(x)
        done = accepted(mu, residual(mu, kx, mx)[1])
        return _State(mu, x, kx, mx, zero, zero, zero, iteration, done)

    def cond(s: _State) -> jax.Array:
        return (s.iteration < cfg.maxiter) & ~s.done & jnp.all(jnp.isfinite(s.mu))

    def body(s: _State) -> _State:
        w = precondition(residual(s.mu, s.kx, s.mx)[0])
        w = w - _mix(_inner(w, s.kx), s.x)
        along = _inner(s.p, s.kx)
        basis = jnp.concatenate((s.x, w, s.p - _mix(along, s.x)))
        k_basis = jnp.concatenate((s.kx, stiffness(w), s.kp - _mix(along, s.kx)))
        m_basis = jnp.concatenate((s.mx, mass(w), s.mp - _mix(along, s.mx)))
        mu, c = _rayleigh_ritz(_inner(basis, k_basis), _inner(basis, m_basis), m)
        step = c.at[:, :m].set(0.0)  # a parte da combinação fora de X é a próxima direção P
        new = _State(
            mu,
            _mix(c, basis),
            _mix(c, k_basis),
            _mix(c, m_basis),
            _mix(step, basis),
            _mix(step, k_basis),
            _mix(step, m_basis),
            s.iteration + 1,
            jnp.asarray(False),
        )
        candidate = accepted(mu, residual(mu, new.kx, new.mx)[1])
        return jax.lax.cond(candidate, lambda: refresh(new.x, new.iteration), lambda: new)

    final = jax.lax.while_loop(cond, body, refresh(start, spent))
    kx, mx = stiffness(final.x), mass(final.x)
    relative = residual(final.mu, kx, mx)[1]
    count, complete = _select(final.mu, cfg, limit)
    inside = index < count
    defect = jnp.abs(_inner(final.x, kx) - jnp.eye(m, dtype=kx.dtype))
    orthogonality = jnp.max(jnp.where(inside[:, None] & inside[None, :], defect, 0.0))
    info = EigenInfo(
        iterations=final.iteration,
        used=count,
        residuals=jnp.where(inside, relative, 0.0),
        orthogonality=orthogonality,
        next_ratio=_safe_div(final.mu[count], final.mu[count - 1]),
        complete=complete,
        converged=final.done & (orthogonality <= rtol),  # done: aceito em refresh
    )
    return final.mu, final.x, info


def _pad(values: jax.Array, size: int) -> jax.Array:
    missing = size - values.shape[0]
    return jnp.pad(values, [(0, missing)] + [(0, 0)] * (values.ndim - 1))


def _solve(
    mass: Callable[..., jax.Array],
    stiffness: Callable[..., jax.Array],
    precond: Callable[..., PyTree] | None,
    cfg: EigenConfig,
    free: jax.Array,
    template: jax.Array,
    params: PyTree,
    mc: tuple,
    kc: tuple,
    pc: tuple,
) -> _Result:
    approximate = _precond(None if precond is None else precond(params, *pc))
    mass_block = jax.vmap(lambda v: mass(v, params, *mc))
    stiffness_block = jax.vmap(lambda v: stiffness(v, params, *kc))
    precondition = jax.vmap(approximate)
    sizes = cfg.block_modes
    noise = jax.random.normal(
        jax.random.PRNGKey(cfg.seed), (sizes[-1] + cfg.guard, *template.shape), template.dtype
    )
    noise = jnp.where(free, noise, 0.0)
    size = sizes[-1]

    def attempt(level: int, start: jax.Array, spent: jax.Array) -> _Result:
        limit = sizes[level]
        mu, x, info = _solve_block(mass_block, stiffness_block, precondition, start, cfg, spent)
        inside = jnp.arange(limit) < info.used
        shaped = inside[(slice(None),) + (None,) * template.ndim]
        found = _Result(
            _pad(jnp.where(inside, mu[:limit], 0.0), size),
            _pad(jnp.where(shaped, x[:limit], 0.0), size),
            info._replace(residuals=_pad(info.residuals[:limit], size)),
        )
        if level + 1 == len(sizes):
            return found
        # grupo cortado pelo fim do bloco: um bloco maior, a partir do que já se tem
        fresh = noise[x.shape[0] : sizes[level + 1] + cfg.guard]

        def larger() -> _Result:
            smooth = precondition(mass_block(fresh))
            return attempt(level + 1, jnp.concatenate((x, smooth)), info.iterations)

        return jax.lax.cond(info.converged & ~info.complete, larger, lambda: found)

    first = precondition(mass_block(noise[: sizes[0] + cfg.guard]))
    result = attempt(0, first, jnp.asarray(0, jnp.int32))
    if cfg.on_failure == "ignore":
        return result
    _report_lost(result.info)
    ok = result.info.converged
    return result._replace(
        mu=jnp.where(ok, result.mu, jnp.nan), modes=jnp.where(ok, result.modes, jnp.nan)
    )


def _report_lost(info: EigenInfo) -> None:
    def warn(iterations: jax.Array, worst: jax.Array, orthogonality: jax.Array) -> None:
        jax.debug.print(
            "[autovalores] o cálculo dos modos não convergiu: {k} iterações, maior resíduo "
            "{r:.2e}, ortogonalidade {o:.2e}; os valores são NaN",
            k=iterations,
            r=worst,
            o=orthogonality,
        )

    jax.lax.cond(
        jnp.logical_not(info.converged),
        warn,
        lambda iterations, worst, orthogonality: None,
        info.iterations,
        jnp.max(info.residuals),
        info.orthogonality,
    )


# --------------------------------------------------------------------------- #
# Regra da derivada
# --------------------------------------------------------------------------- #
@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3))
def _pairs(mass, stiffness, precond, cfg, free, template, params, mc, kc, pc):  # type: ignore[no-untyped-def]
    return _solve(mass, stiffness, precond, cfg, free, template, params, mc, kc, pc)


def _pairs_fwd(mass, stiffness, precond, cfg, free, template, params, mc, kc, pc):  # type: ignore[no-untyped-def]
    out = _solve(mass, stiffness, precond, cfg, free, template, params, mc, kc, pc)
    return out, (out.mu, out.modes, template, params, mc, kc, pc)


def _pairs_bwd(mass, stiffness, precond, cfg, saved, cotangents):  # type: ignore[no-untyped-def]
    mu, modes, template, params, mc, kc, pc = saved
    mu_bar, modes_bar = cotangents[0], cotangents[1]

    def rayleigh(p: PyTree, m_consts: tuple, k_consts: tuple) -> jax.Array:
        # Σ μ̄_i φ_i^T (M(p) − μ_i K(p)) φ_i, com φ_i e μ_i fixos — DR-0007, §4.3
        def one(phi: jax.Array, value: jax.Array, weight: jax.Array) -> jax.Array:
            kinetic = jnp.sum(phi * mass(phi, p, *m_consts))
            strain = jnp.sum(phi * stiffness(phi, p, *k_consts))
            return weight * (kinetic - value * strain)

        return jnp.sum(jax.vmap(one)(modes, mu, mu_bar))

    _, vjp = jax.vjp(rayleigh, params, mc, kc)
    asked = jnp.any(modes_bar != 0)
    jax.lax.cond(
        asked,
        lambda: jax.debug.print(
            "[autovalores] pediu-se a derivada dos modos, que não está definida para valores "
            "iguais; o gradiente é NaN"
        ),
        lambda: None,
    )
    params_bar, mc_bar, kc_bar = vjp(jnp.where(asked, jnp.nan, jnp.ones((), mu.dtype)))
    # free e template só fixam a forma; o pré-condicionador não muda a solução
    zeros = jax.tree_util.tree_map(jnp.zeros_like, pc)
    return None, jnp.zeros_like(template), params_bar, mc_bar, kc_bar, zeros


_pairs.defvjp(_pairs_fwd, _pairs_bwd)


def largest_eigenpairs(
    mass: Callable[[jax.Array, PyTree], jax.Array],
    stiffness: Callable[[jax.Array, PyTree], jax.Array],
    free: jax.Array,
    params: PyTree,
    config: EigenConfig | None = None,
    preconditioner: Callable[[PyTree], PyTree] | None = None,
    dtype: Any = None,
) -> tuple[jax.Array, jax.Array, EigenInfo]:
    """Os maiores :math:`\\mu` de :math:`M(\\pi)\\varphi = \\mu K(\\pi)\\varphi`, com derivada em :math:`\\pi`.

    Parâmetros
    ----------
    mass, stiffness:
        ``f(x, params)`` aplica o operador a um campo com a forma de ``free``. Um campo nulo onde
        ``free`` é falso deve ter imagem nula nesses pontos.
    free:
        máscara booleana das incógnitas livres; dá a forma do campo.
    params:
        pytree diferenciável (densidade, …).
    preconditioner:
        ``preconditioner(params)`` devolve uma diagonal ou um pytree chamável que aproxima
        :math:`K^{-1}`, como em :func:`tecton.physics.adjoint.implicit_solve`.
    dtype:
        precisão dos modos; ``None`` usa a do primeiro array real de ``params``.

    Retorna ``(mu, modes, info)``. ``mu`` tem ``max_modes`` posições em ordem decrescente, com zero
    além de ``info.used``; ``modes`` são K-ortonormais, com a mesma convenção.
    """
    config = EigenConfig() if config is None else config
    if dtype is None:
        reals = [
            a
            for a in map(jnp.asarray, jax.tree_util.tree_leaves(params))
            if jnp.issubdtype(a.dtype, jnp.floating)
        ]
        dtype = reals[0].dtype if reals else jnp.result_type(float)
    needed = config.block_modes[-1] + config.guard
    if needed > math.prod(free.shape):
        raise ValueError(
            f"max_modes + guard = {needed} vetores não cabem em {math.prod(free.shape)} incógnitas"
        )
    template = jnp.zeros(free.shape, dtype)
    mass_c, m_consts = jax.closure_convert(mass, template, params)
    stiffness_c, k_consts = jax.closure_convert(stiffness, template, params)
    if preconditioner is None:
        pre_c, p_consts = None, list[Any]()
    else:
        pre_c, p_consts = jax.closure_convert(preconditioner, params)
    out = _pairs(
        mass_c,
        stiffness_c,
        pre_c,
        config,
        free,
        template,
        params,
        tuple(m_consts),
        tuple(k_consts),
        tuple(p_consts),
    )
    return out.mu, out.modes, out.info


def aggregate_largest(values: jax.Array, exponent: float) -> jax.Array:
    """:math:`(\\sum_i\\mu_i^P)^{1/P}`: função suave e simétrica, nunca abaixo do maior valor.

    Majora o máximo por um fator de no máximo :math:`n^{1/P}`. Posições com zero não contam.
    """
    if exponent < 1:
        raise ValueError("exponent deve ser >= 1")
    top = jax.lax.stop_gradient(jnp.max(values))
    safe = jnp.where(top > 0, top, 1.0)
    return safe * jnp.sum((values / safe) ** exponent) ** (1.0 / exponent)
