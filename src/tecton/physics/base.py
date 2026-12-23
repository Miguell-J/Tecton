"""Contrato universal de módulos físicos (``PhysicsModule``) — agnóstico ao domínio.

Ref: SPEC_MATH §3. Cada fenômeno :math:`m` é um operador modular com quatro componentes:

1. **Leis de interpolação** :math:`\\mathcal M_m(\\rho)` → :meth:`PhysicsModule.material`;
2. **Resíduo discreto** :math:`\\mathcal R_m(\\mathbf u_m;\\rho,\\mathbf U_{-m}) = \\mathbf 0`
   → :meth:`PhysicsModule.residual`;
3. **Termos de acoplamento** :math:`\\mathcal C_{m\\leftarrow k}` → entradas nomeadas
   ``coupled`` (declaradas em ``COUPLING_INPUTS``), produzidas por mapas do acoplador;
4. **Funcionais** :math:`J_a(\\mathbf u_m,\\rho)`, :math:`g_i(\\mathbf u_m,\\rho)` → métodos do
   módulo concreto avaliados sobre o estado convergido.

O solve é sempre feito por :func:`tecton.physics.adjoint.implicit_solve` (método adjunto, memória
O(1) nas iterações; guardrail §3.2). Um novo fenômeno exige **apenas** um novo arquivo em
``src/tecton/physics/modules/`` que implemente este protocolo (guardrail §2.1).
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from tecton.geom.projection import DesignMask, apply_design_mask
from tecton.physics.adjoint import PyTree, SolveInfo, SolverConfig, implicit_solve
from tecton.utils.grid import Grid

Coupled = Mapping[str, jax.Array]


class PhysicsModule(eqx.Module):
    """Protocolo abstrato de um módulo físico diferenciável em grade estruturada."""

    COUPLING_INPUTS: ClassVar[tuple[str, ...]] = ()

    grid: Grid = eqx.field(static=True)
    design_mask: DesignMask | None

    # ---------------------------------------------------------------- contrato
    @abc.abstractmethod
    def initial_state(self, dtype: Any = None) -> PyTree:
        """Estado inicial (forma/estrutura do campo :math:`\\mathbf u_m`)."""

    @abc.abstractmethod
    def material(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> PyTree:
        """Parâmetros constitutivos :math:`\\mathcal M_m(\\rho)` por elemento."""

    @abc.abstractmethod
    def residual(
        self, u: PyTree, rho: jax.Array, coupled: Coupled, penalty: jax.Array | float | None = None
    ) -> PyTree:
        """Resíduo discreto :math:`\\mathcal R_m(\\mathbf u;\\rho,\\mathbf U_{-m})`."""

    @abc.abstractmethod
    def solver_config(self, coupled: Coupled) -> SolverConfig:
        """Configuração do solve (o método de Krylov pode depender dos acoplamentos ativos)."""

    def jacobi_inverse(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | float | None = None
    ) -> PyTree | None:
        """Inversa da diagonal de :math:`\\partial\\mathcal R/\\partial\\mathbf u` (pré-condicionador)."""
        return None

    def preconditioner(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | None, state: PyTree
    ) -> PyTree | None:
        """Constrói o pré-condicionador no tipo do estado."""
        diagonal = self.jacobi_inverse(rho, coupled, penalty)
        return None if diagonal is None else _cast_like(diagonal, state)

    # ------------------------------------------------------------ comportamento
    @property
    def compute_dtype(self) -> np.dtype:
        """Precisão das constantes do módulo (primeiro array de ponto flutuante)."""
        for leaf in jax.tree_util.tree_leaves(self):
            if eqx.is_inexact_array(leaf):
                return np.dtype(leaf.dtype)
        return np.dtype(jnp.result_type(float))

    def effective_density(self, rho: jax.Array) -> jax.Array:
        """Aplica as regiões fixas (*design mask*) e valida a forma do campo de densidade."""
        rho = jnp.asarray(rho)
        if rho.shape != self.grid.shape:
            raise ValueError(f"densidade com forma {rho.shape}; esperado {self.grid.shape}")
        return apply_design_mask(rho, self.design_mask)

    def check_coupled(self, coupled: Coupled | None) -> dict[str, jax.Array]:
        coupled = dict(coupled or {})
        unknown = set(coupled) - set(self.COUPLING_INPUTS)
        if unknown:
            raise ValueError(
                f"{type(self).__name__} não aceita os acoplamentos {sorted(unknown)}; "
                f"aceitos: {self.COUPLING_INPUTS}"
            )
        return coupled

    def solve(
        self,
        rho: jax.Array,
        coupled: Coupled | None = None,
        *,
        penalty: jax.Array | float | None = None,
        u0: PyTree | None = None,
    ) -> tuple[PyTree, SolveInfo]:
        """Resolve :math:`\\mathcal R_m(\\mathbf u;\\rho) = 0` com derivadas adjuntas.

        Diferenciável em relação a ``rho`` e aos campos ``coupled`` (via ``custom_vjp``).

        ``u0`` é só o ponto de partida: num módulo não linear a exigência continua a ser medida
        contra o estado inicial do módulo, onde quer que a iteração comece (DR-0005).
        """
        coupled = self.check_coupled(coupled)
        # Política de precisão: o solve ocorre no tipo promovido entre ρ e as constantes do
        # módulo (ex.: rede neural em float32 + EDP em float64 — os solvers de Krylov são
        # limitados por banda de memória e precisam de float64 para atingir a tolerância em
        # problemas mal condicionados; a conversão é diferenciável).
        dtype = jnp.promote_types(jnp.asarray(rho).dtype, self.compute_dtype)
        rho_eff = self.effective_density(rho).astype(dtype)
        coupled = {k: jnp.asarray(v).astype(dtype) for k, v in coupled.items()}
        initial = self.initial_state(dtype)
        u_ref = None if u0 is None else initial
        if u0 is None:
            u0 = initial
        pen = None if penalty is None else jnp.asarray(penalty, dtype)
        params = (rho_eff, coupled, pen)

        def residual_fn(u: PyTree, prm: tuple) -> PyTree:
            r, c, p = prm
            # constantes do módulo podem ter outra precisão: o resíduo segue o dtype do estado
            return _cast_like(self.residual(u, r, c, p), u)

        def precond_fn(prm: tuple) -> PyTree | None:
            r, c, p = prm
            return self.preconditioner(jax.lax.stop_gradient(r), c, p, u0)

        return implicit_solve(
            residual_fn,
            u0,
            params,
            self.solver_config(coupled),
            preconditioner=precond_fn,
            u_ref=u_ref,
        )


def _cast_like(tree: PyTree, ref: PyTree) -> PyTree:
    return jax.tree_util.tree_map(
        lambda a, r: jnp.asarray(a).astype(jnp.asarray(r).dtype), tree, ref
    )


# --------------------------------------------------------------------------- #
# Agregadores diferenciáveis (restrições de máximo: temperatura, tensão, …)
# --------------------------------------------------------------------------- #
def p_norm(
    values: jax.Array, exponent: float, weights: jax.Array | float | None = None
) -> jax.Array:
    """:math:`\\big(\\sum_i w_i |x_i|^P / \\sum_i w_i\\big)^{1/P}` — aproxima :math:`\\max|x|` por baixo.

    Avaliado na forma escalada por :math:`\\max|x|` para evitar *overflow* com P grande.
    """
    if exponent < 1:
        raise ValueError("exponent deve ser >= 1")
    x = jnp.abs(jnp.asarray(values))
    w = (
        jnp.ones_like(x)
        if weights is None
        else jnp.broadcast_to(jnp.asarray(weights, x.dtype), x.shape)
    )
    scale = jax.lax.stop_gradient(jnp.max(x))
    safe = jnp.where(scale > 0, scale, 1.0)
    inner = jnp.sum(w * (x / safe) ** exponent) / jnp.sum(w)
    return safe * inner ** (1.0 / exponent)


def ks_max(values: jax.Array, rho_ks: float) -> jax.Array:
    """Kreisselmeier–Steinhauser :math:`\\max + \\frac{1}{k}\\log\\sum e^{k(x-\\max)}` — majora o máximo."""
    if not rho_ks > 0:
        raise ValueError("rho_ks deve ser > 0")
    x = jnp.asarray(values).ravel()
    m = jax.lax.stop_gradient(jnp.max(x))
    return m + jnp.log(jnp.sum(jnp.exp(rho_ks * (x - m)))) / rho_ks


def require_dirichlet(mask: np.ndarray, name: str) -> None:
    """Problemas elípticos sem condição de Dirichlet são singulares (núcleo não trivial)."""
    if not np.any(mask):
        raise ValueError(
            f"{name}: nenhuma condição de Dirichlet — operador singular (adicione ao menos um nó fixo)"
        )
