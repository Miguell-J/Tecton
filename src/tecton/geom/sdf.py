"""Neural SDF :math:`\\phi_\\theta: \\Omega \\subset \\mathbb{R}^d \\to \\mathbb{R}` e SDFs analíticas.

Ref: SPEC_MATH §2.1 — "φθ é parametrizada por uma rede neural diferenciável (MLP com
codificação posicional por *Fourier Features* ou ativações periódicas SIREN)".

Todas as redes recebem um único ponto ``x`` de forma ``(ndim,)`` e retornam um escalar;
a avaliação em lote ``(..., ndim)`` é feita por :func:`evaluate` via ``jax.vmap``
(guardrail §3.1: nunca laços Python sobre pontos/voxels).

Requisito de regularidade: a curvatura média (Eq. mean_curvature) exige derivadas de
segunda ordem, portanto as ativações disponíveis são todas :math:`C^\\infty`
(``silu``, ``softplus``, ``tanh``, ``gelu``, ``sine``). ReLU é deliberadamente excluída
(Hessiana nula quase em toda parte ⇒ curvatura espúria).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from tecton.utils.grid import default_float_dtype, validate_ndim

ScalarField = Callable[[jax.Array], jax.Array]
Activation = Literal["silu", "softplus", "tanh", "gelu", "sine"]
Architecture = Literal["fourier", "siren"]

_ACTIVATIONS: tuple[str, ...] = ("silu", "softplus", "tanh", "gelu", "sine")


# --------------------------------------------------------------------------- #
# Avaliação vetorizada
# --------------------------------------------------------------------------- #
def evaluate(fn: ScalarField, x: jax.Array) -> jax.Array:
    """Avalia um campo escalar ``fn: (ndim,) -> ()`` em pontos ``(..., ndim)`` via ``vmap``."""
    x = jnp.asarray(x)
    if x.ndim < 1:
        raise ValueError("pontos devem ter forma (..., ndim)")
    validate_ndim(x.shape[-1])
    lead = x.shape[:-1]
    flat = x.reshape((-1, x.shape[-1]))
    out = jax.vmap(fn)(flat)
    return out.reshape(lead + out.shape[1:])


# --------------------------------------------------------------------------- #
# Codificação posicional por Fourier Features (Tancik et al., 2020)
# --------------------------------------------------------------------------- #
class FourierFeatures(eqx.Module):
    """:math:`\\gamma(\\mathbf{x}) = [\\sin(2\\pi B\\mathbf{x}), \\cos(2\\pi B\\mathbf{x})]`,
    :math:`B_{ij} \\sim \\mathcal{N}(0, \\sigma^2)`.

    A matriz ``B`` é **fixa** (não treinável): aplica-se ``stop_gradient`` na avaliação.
    """

    frequencies: jax.Array  # (num_frequencies, ndim)

    def __init__(
        self,
        ndim: int,
        num_frequencies: int,
        scale: float,
        *,
        key: jax.Array,
        dtype: np.dtype | type | None = None,
    ):
        validate_ndim(ndim)
        if num_frequencies < 1:
            raise ValueError("num_frequencies deve ser >= 1")
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError("scale (desvio-padrão das frequências) deve ser finito e > 0")
        dtype = dtype or default_float_dtype()
        self.frequencies = scale * jax.random.normal(key, (num_frequencies, ndim), dtype=dtype)

    @property
    def out_size(self) -> int:
        return 2 * int(self.frequencies.shape[0])

    def __call__(self, x: jax.Array) -> jax.Array:
        b = jax.lax.stop_gradient(self.frequencies)
        proj = 2.0 * jnp.pi * (b @ x)
        return jnp.concatenate([jnp.sin(proj), jnp.cos(proj)])


def _activation(name: str, z: jax.Array, omega0: float, softplus_beta: float) -> jax.Array:
    if name == "silu":
        return jax.nn.silu(z)
    if name == "softplus":
        return jax.nn.softplus(softplus_beta * z) / softplus_beta
    if name == "tanh":
        return jnp.tanh(z)
    if name == "gelu":
        return jax.nn.gelu(z, approximate=False)
    if name == "sine":
        return jnp.sin(omega0 * z)
    raise ValueError(f"ativação desconhecida: {name!r}")


class NeuralSDF(eqx.Module):
    """MLP implícita :math:`\\phi_\\theta(\\mathbf{x})`, agnóstica à dimensão (``ndim ∈ {2,3}``).

    Arquiteturas
    ------------
    * ``"fourier"``: :math:`\\phi = s\\,\\mathrm{MLP}([\\hat{\\mathbf x}, \\gamma(\\hat{\\mathbf x})])`
      com ativação suave (padrão ``silu``).
    * ``"siren"``: :math:`\\phi = s\\,\\mathrm{MLP}_{\\sin(\\omega_0 \\cdot)}(\\hat{\\mathbf x})`
      com a inicialização de Sitzmann et al. (2020).

    As coordenadas são normalizadas por :math:`\\hat{\\mathbf x} = (\\mathbf x - \\mathbf c)/\\ell`
    (``domain``), e a saída é reescalada por :math:`s = \\min_i \\ell_i` para que
    :math:`\\|\\nabla\\phi_\\theta\\| \\approx 1` em unidades físicas seja atingível.
    """

    ndim: int = eqx.field(static=True)
    architecture: str = eqx.field(static=True)
    activation: str = eqx.field(static=True)
    omega0: float = eqx.field(static=True)
    softplus_beta: float = eqx.field(static=True)
    include_input: bool = eqx.field(static=True)
    output_scale: float = eqx.field(static=True)
    encoding: FourierFeatures | None
    layers: tuple[eqx.nn.Linear, ...]
    center: jax.Array
    half_extent: jax.Array

    def __init__(
        self,
        ndim: int,
        *,
        key: jax.Array,
        width: int = 64,
        depth: int = 3,
        architecture: Architecture = "fourier",
        num_frequencies: int = 16,
        frequency_scale: float = 1.0,
        activation: Activation = "silu",
        omega0: float = 30.0,
        softplus_beta: float = 10.0,
        include_input: bool = True,
        domain: tuple[Sequence[float], Sequence[float]] | None = None,
        dtype: np.dtype | type | None = None,
    ):
        ndim = validate_ndim(ndim)
        if width < 1 or depth < 1:
            raise ValueError("width e depth devem ser >= 1")
        if architecture not in ("fourier", "siren"):
            raise ValueError(f"arquitetura desconhecida: {architecture!r}")
        if architecture == "fourier" and activation not in _ACTIVATIONS:
            raise ValueError(f"ativação desconhecida: {activation!r}")
        dtype = dtype or default_float_dtype()

        if domain is None:
            lower, upper = np.full(ndim, -1.0), np.full(ndim, 1.0)
        else:
            lower = np.asarray(domain[0], dtype=np.float64).reshape(-1)
            upper = np.asarray(domain[1], dtype=np.float64).reshape(-1)
            if lower.shape != (ndim,) or upper.shape != (ndim,):
                raise ValueError("domain deve ser (lower, upper) com ndim componentes cada")
            if not np.all(upper > lower):
                raise ValueError("domain inválido: upper deve ser > lower")
        half = 0.5 * (upper - lower)

        self.ndim = ndim
        self.architecture = architecture
        self.activation = "sine" if architecture == "siren" else activation
        self.omega0 = float(omega0)
        self.softplus_beta = float(softplus_beta)
        self.include_input = bool(include_input) if architecture == "fourier" else True
        self.output_scale = float(np.min(half))
        self.center = jnp.asarray(0.5 * (upper + lower), dtype=dtype)
        self.half_extent = jnp.asarray(half, dtype=dtype)

        k_enc, k_net = jax.random.split(key)
        if architecture == "fourier":
            self.encoding = FourierFeatures(
                ndim, num_frequencies, frequency_scale, key=k_enc, dtype=dtype
            )
            in_size = self.encoding.out_size + (ndim if self.include_input else 0)
        else:
            self.encoding = None
            in_size = ndim

        sizes = [in_size] + [width] * depth + [1]
        keys = jax.random.split(k_net, len(sizes) - 1)
        layers = [
            eqx.nn.Linear(sizes[i], sizes[i + 1], key=keys[i], dtype=dtype)
            for i in range(len(sizes) - 1)
        ]
        if architecture == "siren":
            layers = [
                _siren_init(layer, first=(i == 0), omega0=self.omega0, key=keys[i])
                for i, layer in enumerate(layers)
            ]
        self.layers = tuple(layers)

    def features(self, x: jax.Array) -> jax.Array:
        center = jax.lax.stop_gradient(self.center)
        half = jax.lax.stop_gradient(self.half_extent)
        xh = (x - center) / half
        if self.encoding is None:
            return xh
        enc = self.encoding(xh)
        return jnp.concatenate([xh, enc]) if self.include_input else enc

    def __call__(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x)
        if x.shape != (self.ndim,):
            raise ValueError(
                f"NeuralSDF espera um ponto com forma ({self.ndim},), recebido {x.shape}"
            )
        h = self.features(x)
        for layer in self.layers[:-1]:
            h = _activation(self.activation, layer(h), self.omega0, self.softplus_beta)
        out = self.layers[-1](h)
        return self.output_scale * out[0]


def _siren_init(
    layer: eqx.nn.Linear, *, first: bool, omega0: float, key: jax.Array
) -> eqx.nn.Linear:
    """Inicialização SIREN: :math:`U(-1/n, 1/n)` na 1ª camada,
    :math:`U(-\\sqrt{6/n}/\\omega_0, \\sqrt{6/n}/\\omega_0)` nas demais."""
    fan_in = layer.in_features if isinstance(layer.in_features, int) else 1
    bound = (1.0 / fan_in) if first else math.sqrt(6.0 / fan_in) / omega0
    kw, kb = jax.random.split(key)
    w = jax.random.uniform(kw, layer.weight.shape, layer.weight.dtype, -bound, bound)
    new = eqx.tree_at(lambda m: m.weight, layer, w)
    if layer.bias is not None:
        b = jax.random.uniform(kb, layer.bias.shape, layer.bias.dtype, -bound, bound)
        new = eqx.tree_at(lambda m: m.bias, new, b)
    return new


# --------------------------------------------------------------------------- #
# SDFs analíticas (alvos de inicialização, testes e geometrias de referência)
# --------------------------------------------------------------------------- #
def sphere_sdf(center: Sequence[float] | jax.Array, radius: float) -> ScalarField:
    """:math:`\\phi(\\mathbf x) = \\|\\mathbf x - \\mathbf c\\|_2 - R` (círculo em 2D, esfera em 3D).

    Observação: o gradiente é indefinido em :math:`\\mathbf x = \\mathbf c` (eixo medial).
    """
    if not (math.isfinite(radius) and radius > 0):
        raise ValueError("radius deve ser finito e > 0")
    c = jnp.asarray(center)
    validate_ndim(int(c.shape[-1]))

    def fn(x: jax.Array) -> jax.Array:
        return jnp.linalg.norm(x - c.astype(x.dtype)) - radius

    return fn


def _norm_positive_part(q: jax.Array) -> jax.Array:
    """:math:`\\|\\max(\\mathbf q, 0)\\|_2` com gradiente finito quando :math:`\\mathbf q \\le 0`
    (truque do ``where`` duplo: valor exato, sem NaN no ramo inativo)."""
    qp = jnp.maximum(q, 0.0)
    n2 = jnp.sum(qp * qp)
    safe = jnp.where(n2 > 0, n2, 1.0)
    return jnp.where(n2 > 0, jnp.sqrt(safe), 0.0)


def box_sdf(
    center: Sequence[float] | jax.Array,
    half_extents: Sequence[float] | jax.Array,
    rounding: float = 0.0,
) -> ScalarField:
    """SDF exata de uma caixa (opcionalmente arredondada com raio ``rounding``), em qualquer d."""
    c = jnp.asarray(center)
    b = jnp.asarray(half_extents)
    if c.shape != b.shape:
        raise ValueError("center e half_extents devem ter a mesma forma")
    validate_ndim(int(c.shape[-1]))
    if rounding < 0 or not bool(np.all(np.asarray(b) > rounding)):
        raise ValueError("exige 0 <= rounding < min(half_extents)")

    def fn(x: jax.Array) -> jax.Array:
        q = jnp.abs(x - c.astype(x.dtype)) - (b.astype(x.dtype) - rounding)
        outside = _norm_positive_part(q)
        inside = jnp.minimum(jnp.max(q), 0.0)
        return outside + inside - rounding

    return fn


def union(*fields: ScalarField) -> ScalarField:
    """União booleana :math:`\\min_i \\phi_i` (exata fora da forma)."""
    if not fields:
        raise ValueError("union requer ao menos um campo")

    def fn(x: jax.Array) -> jax.Array:
        return jnp.min(jnp.stack([f(x) for f in fields]))

    return fn


def intersection(*fields: ScalarField) -> ScalarField:
    """Interseção booleana :math:`\\max_i \\phi_i`."""
    if not fields:
        raise ValueError("intersection requer ao menos um campo")

    def fn(x: jax.Array) -> jax.Array:
        return jnp.max(jnp.stack([f(x) for f in fields]))

    return fn


def complement(field: ScalarField) -> ScalarField:
    """Complemento :math:`-\\phi` (troca as fases sólida e complementar)."""
    return lambda x: -field(x)


# --------------------------------------------------------------------------- #
# Ajuste supervisionado (inicialização da forma)
# --------------------------------------------------------------------------- #
def fit_sdf(
    model: NeuralSDF,
    target: ScalarField,
    points: jax.Array,
    *,
    steps: int = 2000,
    learning_rate: float = 3e-3,
    eikonal_weight: float = 0.1,
    band: float | None = None,
) -> tuple[NeuralSDF, jax.Array]:
    """Ajusta :math:`\\phi_\\theta \\approx \\phi^*` por mínimos quadrados + Eikonal.

    :math:`\\mathcal{L} = \\langle w(\\phi_\\theta - \\phi^*)^2\\rangle
    + \\beta \\langle(\\|\\nabla\\phi_\\theta\\|_\\delta - 1)^2\\rangle`, com pesos
    ``w = 1`` (ou concentrados na banda ``|φ*| < band``). Retorna ``(modelo, perda_final)``.
    """
    from tecton.geom.differential import safe_norm  # import local evita ciclo de import

    points = jnp.asarray(points).reshape(-1, model.ndim)
    tgt = evaluate(target, points)
    if band is None:
        weights = jnp.ones_like(tgt)
    else:
        weights = 1.0 + 10.0 * (jnp.abs(tgt) < band).astype(tgt.dtype)
    weights = weights / jnp.mean(weights)

    schedule = optax.cosine_decay_schedule(learning_rate, max(steps, 1), alpha=0.05)
    opt = optax.adam(schedule)
    opt_state = opt.init(eqx.filter(model, eqx.is_inexact_array))

    def loss_fn(m: NeuralSDF) -> jax.Array:
        vals, grads = jax.vmap(jax.value_and_grad(m))(points)
        fit = jnp.mean(weights * (vals - tgt) ** 2)
        eik = jnp.mean((safe_norm(grads) - 1.0) ** 2)
        return fit + eikonal_weight * eik

    @eqx.filter_jit
    def step(m: NeuralSDF, state: optax.OptState) -> tuple[NeuralSDF, optax.OptState, jax.Array]:
        loss, grads = eqx.filter_value_and_grad(loss_fn)(m)
        updates, state = opt.update(grads, state, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, updates), state, loss

    loss = jnp.asarray(jnp.inf)
    for _ in range(steps):
        model, opt_state, loss = step(model, opt_state)
    if not bool(jnp.isfinite(loss)):
        raise FloatingPointError(f"fit_sdf divergiu (perda = {float(loss)})")
    return model, loss
