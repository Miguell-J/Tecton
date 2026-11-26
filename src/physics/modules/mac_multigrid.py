"""Ciclo V simétrico para correções de velocidade nas faces interiores da grade MAC."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp


def _prolong(coarse: jax.Array, normal: int) -> jax.Array:
    """Interpolação linear tensorial, com correção de Dirichlet nula na parede."""
    fine = coarse
    for axis in range(coarse.ndim):
        v = jnp.moveaxis(fine, axis, 0)
        if axis == normal:
            # Nós interiores ao longo da normal. Insere as meias faces entre nós.
            zero = jnp.zeros_like(v[:1])
            padded = jnp.concatenate((zero, v, zero))
            mid = 0.5 * (padded[:-1] + padded[1:])
            pair = jnp.stack((mid[:-1], v), axis=1)
            values = jnp.concatenate((pair.reshape((-1, *v.shape[1:])), mid[-1:]))
        else:
            # Centros de células tangenciais, com extensão ímpar nas duas paredes.
            padded = jnp.concatenate((-v[:1], v, -v[-1:]))
            left = 0.75 * v + 0.25 * padded[:-2]
            right = 0.75 * v + 0.25 * padded[2:]
            values = jnp.stack((left, right), axis=1).reshape((-1, *v.shape[1:]))
        fine = jnp.moveaxis(values, 0, axis)
    return fine


def _coarse_reaction(reaction: jax.Array, normal: int) -> jax.Array:
    coarse = reaction
    for axis in range(reaction.ndim):
        v = jnp.moveaxis(coarse, axis, 0)
        coarse = jnp.moveaxis(v[1::2] if axis == normal else 0.5 * (v[::2] + v[1::2]), 0, axis)
    return coarse


class VelocityCycle(eqx.Module):
    """Operador de Helmholtz discreto por nível, com Jacobi amortecido antes e após a correção."""

    diagonals: tuple[jax.Array, ...]
    diffusion: tuple[float, ...] = eqx.field(static=True)
    normal: int = eqx.field(static=True)

    def __init__(
        self, reaction: jax.Array, spacing: tuple[float, ...], viscosity: float, normal: int
    ):
        self.normal = normal
        self.diffusion = tuple(viscosity / h**2 for h in spacing)
        diagonals: list[jax.Array] = []
        while True:
            factor = 0.25 ** len(diagonals)
            diagonal = reaction + 2 * factor * sum(self.diffusion)
            for axis, weight in enumerate(self.diffusion):
                if axis != normal:
                    v = jnp.moveaxis(diagonal, axis, 0)
                    v = v.at[0].add(weight * factor).at[-1].add(weight * factor)
                    diagonal = jnp.moveaxis(v, 0, axis)
            diagonals.append(diagonal)
            cells = tuple(n + int(i == normal) for i, n in enumerate(reaction.shape))
            if min(cells) < 4 or any(n % 2 for n in cells):
                break
            reaction = _coarse_reaction(reaction, normal)
        self.diagonals = tuple(diagonals)

    def _apply(self, level: int, x: jax.Array) -> jax.Array:
        out = self.diagonals[level] * x
        for axis, weight in enumerate(self.diffusion):
            v = jnp.moveaxis(x, axis, 0)
            zero = jnp.zeros_like(v[:1])
            padded = jnp.concatenate((zero, v, zero))
            neighbors = jnp.moveaxis(padded[:-2] + padded[2:], 0, axis)
            out = out - (weight * 0.25**level) * neighbors
        return out

    def cycle(self, rhs: jax.Array, level: int = 0) -> jax.Array:
        diagonal = self.diagonals[level]
        if level + 1 == len(self.diagonals):
            return rhs / diagonal
        smoother = (2.0 / 3.0) / diagonal
        x = smoother * rhs
        residual = rhs - self._apply(level, x)
        template = jnp.zeros_like(self.diagonals[level + 1])

        def prolong(v: jax.Array) -> jax.Array:
            return _prolong(v, self.normal)

        (restricted,) = jax.linear_transpose(prolong, template)(residual)
        coarse = self.cycle(restricted / (2**rhs.ndim), level + 1)
        x = x + prolong(coarse)
        return x + smoother * (rhs - self._apply(level, x))
