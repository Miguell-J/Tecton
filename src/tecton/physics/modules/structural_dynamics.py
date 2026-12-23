"""Dinâmica estrutural linear: massa, frequências naturais e modos.

Ref: se/decisions/math/B-physics/B4-time-frequency/DR-0007-vibration.tex (alternativas C, E e H).

A forma geral é :math:`M(\\rho)\\ddot{\\mathbf u} + C(\\rho)\\dot{\\mathbf u} + K(\\rho)\\mathbf u =
\\mathbf f(t)`. Este módulo tem os operadores :math:`K` e :math:`M` e o problema livre sem
amortecimento, :math:`K\\varphi = \\omega^2M\\varphi`; :math:`C` entra depois como mais um operador.

* :math:`K` é o de um :class:`LinearElasticity`, com os seus apoios, a sua lei e o seu
  pré-condicionador; esse módulo não é alterado. Deslocamentos prescritos valem zero no movimento;
* :math:`M` é consistente (as funções de forma da rigidez), com a lei ``CutoffLinear``, mais uma
  massa fixa por nó que não depende do projeto;
* a frequência agregada :math:`(\\sum_i\\omega_i^{-2P})^{-1/(2P)}` é suave mesmo com frequências
  iguais e nunca passa da menor;
* nenhum modo é descartado. :meth:`StructuralDynamics.assess` diz quais vibram no material residual,
  com que peso entram na agregada, quanto a frequência muda sem esse material, e se o resultado
  pode sustentar uma conclusão.

Unidades do núcleo adimensional (DR-0003): :math:`E = 1` e massa específica 1 no sólido dão
:math:`\\omega` em :math:`\\sqrt{E^*/\\varrho^*}/L`. Em 2D, massas e rigidezes são por espessura unitária.
A amplitude de um modo não tem significado físico: aqui :math:`\\varphi^TK\\varphi = 1`.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from tecton.physics.eigen import EigenConfig, EigenInfo, aggregate_largest, largest_eigenpairs
from tecton.physics.materials import CutoffLinear, MaterialLaw
from tecton.physics.modules.elasticity import LinearElasticity
from tecton.utils import fem
from tecton.utils.grid import Grid


class ModalResult(NamedTuple):
    """Modos em ordem crescente de frequência; posições além de ``info.used`` valem zero."""

    inverse_squares: jax.Array  # (max_modes,) μ = 1/ω²
    modes: jax.Array  # (max_modes, *nós, d), K-ortonormais; sem derivada
    info: EigenInfo


class ModalAssessment(NamedTuple):
    """O que é preciso saber antes de confiar num resultado modal (não diferenciável)."""

    void_share: jax.Array  # (max_modes,) fração da energia elástica do modo no material residual
    false_mode: jax.Array  # (max_modes,) bool: mais da metade da energia elástica está lá
    false_weight: jax.Array  # peso dos modos falsos na frequência agregada, de 0 a 1
    cleared_ratio: jax.Array  # agregada ÷ agregada do mesmo projeto sem material abaixo de 0,5
    truncation_weight: (
        jax.Array
    )  # peso relativo do primeiro valor cortado de um grupo; 0 se completo
    valid: jax.Array  # convergiu, grupo completo, nenhum modo falso, cleared_ratio perto de 1


def box_mass(
    grid: Grid, lower: tuple[float, ...], upper: tuple[float, ...], total: float
) -> np.ndarray:
    """Massa ``total`` repartida por igual entre os nós da caixa ``[lower, upper]``."""
    nodes = grid.nodes_np()
    slack = 1e-9 * max(grid.spacing)
    inside = np.all(
        (nodes >= np.asarray(lower) - slack) & (nodes <= np.asarray(upper) + slack), axis=-1
    )
    if not inside.any():
        raise ValueError(f"box_mass: nenhum nó da grade entre {lower} e {upper}")
    return np.where(inside, float(total) / inside.sum(), 0.0)


class StructuralDynamics(eqx.Module):
    """Operadores de massa e rigidez e análise modal de uma estrutura elástica."""

    elasticity: LinearElasticity
    mass_law: MaterialLaw
    fixed_mass: jax.Array  # (*nós,)
    mass_ref: jax.Array  # (2^d, 2^d), massa específica 1
    eigen: EigenConfig = eqx.field(static=True)
    exponent: float = eqx.field(static=True)
    void_density: float = eqx.field(static=True)
    solid_density: float = eqx.field(static=True)
    cleared_rtol: float = eqx.field(static=True)

    def __init__(
        self,
        elasticity: LinearElasticity,
        *,
        mass_law: MaterialLaw | None = None,
        fixed_mass: Any = None,
        eigen: EigenConfig | None = None,
        exponent: float = 8.0,
        void_density: float = 0.1,
        solid_density: float = 0.5,
        cleared_rtol: float = 0.25,
    ):
        self.elasticity = elasticity
        self.mass_law = CutoffLinear() if mass_law is None else mass_law
        dtype = elasticity.compute_dtype
        grid = elasticity.grid
        nodal = np.zeros(grid.node_shape) if fixed_mass is None else np.asarray(fixed_mass, float)
        if nodal.shape != grid.node_shape:
            raise ValueError(f"fixed_mass com forma {nodal.shape}; esperado {grid.node_shape}")
        if not np.all(np.isfinite(nodal)) or np.any(nodal < 0.0):
            raise ValueError("fixed_mass deve ser finita e não negativa")
        self.fixed_mass = jnp.asarray(nodal, dtype)
        self.mass_ref = jnp.asarray(fem.mass_matrix(grid.spacing), dtype)
        self.eigen = EigenConfig() if eigen is None else eigen
        self.exponent = float(exponent)
        self.void_density = float(void_density)
        self.solid_density = float(solid_density)
        self.cleared_rtol = float(cleared_rtol)
        if self.exponent < 1.0:
            raise ValueError("exponent deve ser >= 1")
        for name in ("void_density", "solid_density", "cleared_rtol"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} deve estar em (0, 1)")

    @property
    def grid(self) -> Grid:
        return self.elasticity.grid

    # ---------------------------------------------------------------- operadores
    def stiffness(
        self, u: jax.Array, rho_eff: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """:math:`K(\\rho)\\mathbf u` nas incógnitas livres (``u`` nulo nas prescritas)."""
        full = self.elasticity.operator(u, rho_eff, penalty).astype(u.dtype)
        return jnp.where(self.elasticity.dirichlet_mask, 0.0, full)

    def mass(self, u: jax.Array, rho_eff: jax.Array) -> jax.Array:
        """:math:`M(\\rho)\\mathbf u` nas incógnitas livres (``u`` nulo nas prescritas)."""
        nd = self.grid.ndim
        corners = fem.gather_corners(u, nd)  # (*células, 2^d, d)
        density = self.mass_law(rho_eff)[..., None, None]
        local = jnp.einsum("ij,...ja->...ia", self.mass_ref, corners) * density
        full = fem.scatter_corners(local, nd) + self.fixed_mass[..., None] * u
        return jnp.where(self.elasticity.dirichlet_mask, 0.0, full.astype(u.dtype))

    # ------------------------------------------------------------- problema livre
    def solve(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> ModalResult:
        """Os modos de menor frequência. Diferenciável em ``rho`` por funções simétricas de
        ``inverse_squares``, como :meth:`aggregate_frequency`; os modos não têm derivada."""
        module = self.elasticity
        dtype = jnp.promote_types(jnp.asarray(rho).dtype, module.compute_dtype)
        rho_eff = module.effective_density(rho).astype(dtype)
        pen = None if penalty is None else jnp.asarray(penalty, dtype)

        def precondition(params: tuple) -> Any:
            r, p = params
            template = jnp.zeros(module.dirichlet_mask.shape, dtype)
            return module.preconditioner(jax.lax.stop_gradient(r), {}, p, template)

        mu, modes, info = largest_eigenpairs(
            lambda u, params: self.mass(u, params[0]),
            lambda u, params: self.stiffness(u, params[0], params[1]),
            ~module.dirichlet_mask,
            (rho_eff, pen),
            self.eigen,
            precondition,
            dtype,
        )
        return ModalResult(mu, modes, info)

    # ---------------------------------------------------------------- funcionais
    def frequencies(self, result: ModalResult) -> jax.Array:
        """Frequências angulares :math:`\\omega_i`; infinito nas posições sem modo.

        Para diferenciar, use :meth:`aggregate_frequency`: a derivada de uma frequência isolada só
        existe quando ela não coincide com outra.
        """
        mu = result.inverse_squares
        empty = mu == 0  # NaN (cálculo perdido) não é vazio
        return jnp.where(empty, jnp.inf, 1.0 / jnp.sqrt(jnp.where(empty, 1.0, mu)))

    def aggregate_frequency(self, result: ModalResult) -> jax.Array:
        """:math:`(\\sum_i\\omega_i^{-2P})^{-1/(2P)}\\le\\omega_1`, sobre os modos usados."""
        return aggregate_largest(result.inverse_squares, self.exponent) ** -0.5

    def energy_shares(
        self, result: ModalResult, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Onde está a energia de cada modo: ``(elástica, cinética, massa fixa)``.

        As duas primeiras têm forma ``(max_modes, *células)``. A elástica soma 1 por modo; a
        cinética, somada à parte da massa fixa, também. São frações: não dependem da amplitude.
        """
        module = self.elasticity
        nd = self.grid.ndim
        rho_eff = module.effective_density(rho)
        stiff, heavy = module.material(rho_eff, penalty), self.mass_law(rho_eff)

        def one(mode: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            corners = fem.gather_corners(mode, nd)
            flat = corners.reshape(*self.grid.shape, -1)
            elastic = stiff * jnp.einsum("...i,ij,...j->...", flat, module.stiffness_ref, flat)
            kinetic = heavy * jnp.einsum("...ia,ij,...ja->...", corners, self.mass_ref, corners)
            fixed = jnp.sum(self.fixed_mass[..., None] * mode**2)
            strain, motion = jnp.sum(elastic), jnp.sum(kinetic) + fixed
            strain = jnp.where(strain > 0, strain, 1.0)
            motion = jnp.where(motion > 0, motion, 1.0)
            return elastic / strain, kinetic / motion, fixed / motion

        return jax.vmap(one)(jax.lax.stop_gradient(result.modes))

    def void_shares(
        self, result: ModalResult, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """Fração da energia elástica de cada modo nas células de densidade abaixo de
        ``void_density``; barata, serve para acompanhar uma otimização passo a passo."""
        elastic = self.energy_shares(result, rho, penalty)[0]
        residue = self.elasticity.effective_density(rho) < self.void_density
        return jnp.sum(jnp.where(residue, elastic, 0.0).reshape(elastic.shape[0], -1), axis=1)

    def assess(
        self, result: ModalResult, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> ModalAssessment:
        """Procura modos falsos e grupos cortados. Não altera nem descarta nenhum modo.

        Duas verificações independentes, porque a primeira não basta:

        * a fração da energia elástica de cada modo nas células de densidade abaixo de
          ``void_density``. Não vê o resto de material mais denso do que isso;
        * a frequência agregada do mesmo projeto sem nenhuma célula abaixo de ``solid_density``, o
          valor da superfície :math:`\\phi_\\theta = 0`. Se ela difere da original em mais de
          ``cleared_rtol``, o resultado depende de material que a peça não terá.

        Custa uma segunda análise modal. Um projeto sem nenhuma célula sólida não tem modos: a
        segunda análise avisa que não convergiu e o resultado não é válido.
        """
        result = jax.lax.stop_gradient(result)
        rho = jax.lax.stop_gradient(jnp.asarray(rho))
        mu, info = result.inverse_squares, result.info
        rho_eff = self.elasticity.effective_density(rho)
        share = self.void_shares(result, rho, penalty)
        false = share > 0.5
        weights = (mu / jnp.where(mu[0] > 0, mu[0], 1.0)) ** self.exponent
        last = weights[info.used - 1] ** ((self.exponent - 1.0) / self.exponent)
        cleared = self.solve(jnp.where(rho_eff < self.solid_density, 0.0, rho_eff), penalty)
        ratio = self.aggregate_frequency(result) / self.aggregate_frequency(cleared)
        close = (ratio >= 1.0 - self.cleared_rtol) & (ratio <= 1.0 / (1.0 - self.cleared_rtol))
        return ModalAssessment(
            void_share=share,
            false_mode=false,
            false_weight=jnp.sum(jnp.where(false, weights, 0.0)) / jnp.sum(weights),
            cleared_ratio=ratio,
            truncation_weight=jnp.where(info.complete, 0.0, last),
            valid=info.converged & info.complete & ~jnp.any(false) & close,
        )
