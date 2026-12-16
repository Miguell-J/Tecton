"""Plugin 1 — Difusão elíptica genérica :math:`-\\nabla\\cdot(k(\\rho)\\nabla T) = q(\\rho)` em 2D/3D.

Ref: SPEC_MATH §3, Tabela (Difusão / Térmico) e docs/PLAN.md (Fase 1). Aplica-se a condução
térmica, difusão química ou eletrostática — o núcleo não conhece o domínio de aplicação.

Discretização: elementos finitos Q1 em grade estruturada (estado nodal :math:`T`, densidade
:math:`\\rho_e` constante por elemento), forma fraca

.. math:: \\int_\\Omega k(\\rho)\\nabla T\\cdot\\nabla v
          + \\int_\\Omega c\\,(\\mathbf w\\cdot\\nabla T)\\,v
          = \\int_\\Omega q\\,v + \\int_{\\Gamma_N} g\\,v ,

com o termo advectivo opcional (acoplamento ``advection_velocity`` vindo, p.ex., de um
módulo de escoamento; Galerkin padrão — adequado para Péclet de célula moderado).

* Dirichlet: :math:`T = T_D` em nós marcados (linhas identidade + *lifting* simétrico,
  preservando a simetria do operador ⇒ CG);
* Neumann: fluxo nodal integrado (``nodal_flux``; ver :func:`boundary_flux_load`); fluxo nulo
  é a condição natural;
* Fonte: :math:`q(\\rho)` por elemento (lei de material) + acoplamento ``source`` por elemento.

Operador totalmente *matrix-free* (gather/scatter Q1); pré-condicionador de Jacobi exato.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from tecton.geom.projection import DesignMask
from tecton.physics.adjoint import KrylovConfig, PyTree, SolverConfig
from tecton.physics.base import Coupled, PhysicsModule, p_norm, require_dirichlet
from tecton.physics.materials import SIMP, Constant, MaterialLaw
from tecton.physics.modules.q1_multigrid import MultigridSetting, Q1Multigrid, make_multigrid
from tecton.physics.modules.transfers import cell_gradient
from tecton.utils import fem
from tecton.utils.grid import Grid, default_float_dtype

NodePredicate = Callable[[np.ndarray], np.ndarray]


def _node_array(
    grid: Grid, value: float | np.ndarray | Callable[[np.ndarray], np.ndarray] | None, name: str
) -> np.ndarray:
    if value is None:
        return np.zeros(grid.node_shape)
    if callable(value):
        arr = np.asarray(value(grid.nodes_np()), dtype=np.float64)
    else:
        arr = np.broadcast_to(np.asarray(value, dtype=np.float64), grid.node_shape).copy()
    if arr.shape != grid.node_shape:
        raise ValueError(f"{name}: forma {arr.shape}, esperado {grid.node_shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: valores não finitos")
    return arr


def boundary_flux_load(
    grid: Grid,
    flux_density: float | Callable[[np.ndarray], np.ndarray],
    axis: int,
    side: str,
    where: NodePredicate | None = None,
) -> np.ndarray:
    """Carga nodal :math:`\\int_{\\Gamma_N} g\\,N_i\\,d\\Gamma` de um fluxo na face ``x_axis = lower/upper``.

    Regra trapezoidal por face de fronteira (exata para :math:`g` constante). A face é dada
    explicitamente (eixo e lado) — um predicado sobre nós seria ambíguo nos cantos, que
    pertencem a duas faces. ``where`` (opcional) restringe os nós da face.
    """
    if side not in ("lower", "upper"):
        raise ValueError("side deve ser 'lower' ou 'upper'")
    nodes = grid.nodes_np()
    g = (
        np.asarray(flux_density(nodes), dtype=np.float64)
        if callable(flux_density)
        else np.full(grid.node_shape, float(flux_density))
    )
    face = grid.boundary_node_mask(axis=axis, side=side)
    if where is not None:
        face &= np.asarray(where(nodes), dtype=bool)
    w = np.ones(grid.node_shape)
    for b in range(grid.ndim):
        if b == axis:
            continue
        wb = np.full(grid.node_shape[b], grid.spacing[b])
        wb[0] *= 0.5
        wb[-1] *= 0.5
        shape = [1] * grid.ndim
        shape[b] = grid.node_shape[b]
        w = w * wb.reshape(shape)
    return np.where(face, g * w, 0.0)


class Diffusion(PhysicsModule):
    """Difusão escalar :math:`-\\nabla\\cdot(k(\\rho)\\nabla T) + c\\,\\mathbf w\\cdot\\nabla T = q(\\rho)`."""

    COUPLING_INPUTS: ClassVar[tuple[str, ...]] = ("source", "advection_velocity")

    conductivity: MaterialLaw
    source: MaterialLaw
    dirichlet_mask: jax.Array
    dirichlet_values: jax.Array
    nodal_flux: jax.Array
    stiffness_ref: jax.Array  # (2^d, 2^d), k = 1
    advection_ref: jax.Array  # (d, 2^d, 2^d)
    corner_weight: float = eqx.field(static=True)
    advection_capacity: float = eqx.field(static=True)
    krylov: KrylovConfig = eqx.field(static=True)
    multigrid: Q1Multigrid | None  # ciclo V (padrão quando aplicável, DR-0004); None ⇒ Jacobi

    def __init__(
        self,
        grid: Grid,
        *,
        dirichlet: np.ndarray | NodePredicate,
        dirichlet_value: float | np.ndarray | Callable[[np.ndarray], np.ndarray] = 0.0,
        conductivity: MaterialLaw | None = None,
        source: MaterialLaw | float = 0.0,
        nodal_flux: np.ndarray | None = None,
        advection_capacity: float = 1.0,
        design_mask: DesignMask | None = None,
        krylov: KrylovConfig | None = None,
        multigrid: MultigridSetting = "auto",
        dtype: Any = None,
    ):
        self.grid = grid
        self.design_mask = design_mask
        self.conductivity = conductivity if conductivity is not None else SIMP(1e-3, 1.0, 3.0)
        self.source = source if isinstance(source, MaterialLaw) else Constant(float(source))
        mask = (
            np.asarray(dirichlet(grid.nodes_np()), dtype=bool)
            if callable(dirichlet)
            else np.asarray(dirichlet, dtype=bool)
        )
        if mask.shape != grid.node_shape:
            raise ValueError(f"máscara de Dirichlet {mask.shape}, esperado {grid.node_shape}")
        require_dirichlet(mask, "Diffusion")
        dtype = np.dtype(dtype) if dtype is not None else default_float_dtype()
        self.dirichlet_mask = jnp.asarray(mask)
        self.dirichlet_values = jnp.asarray(
            _node_array(grid, dirichlet_value, "dirichlet_value"), dtype
        )
        self.nodal_flux = jnp.asarray(_node_array(grid, nodal_flux, "nodal_flux"), dtype)
        self.stiffness_ref = jnp.asarray(fem.scalar_stiffness_matrix(grid.spacing), dtype)
        self.advection_ref = jnp.asarray(fem.advection_matrices(grid.spacing), dtype)
        self.corner_weight = fem.corner_weight(grid.spacing)
        self.advection_capacity = float(advection_capacity)
        self.krylov = krylov if krylov is not None else KrylovConfig(method="cg")
        self.multigrid = make_multigrid(
            multigrid, grid.shape, grid.spacing, mask, fem.scalar_stiffness_matrix(grid.spacing)
        )
        if design_mask is not None and design_mask.solid.shape != grid.shape:
            raise ValueError("design_mask deve ter a forma das células da grade")

    # ---------------------------------------------------------------- contrato
    def initial_state(self, dtype: Any = None) -> jax.Array:
        dtype = dtype or default_float_dtype()
        return jnp.where(self.dirichlet_mask, self.dirichlet_values, 0.0).astype(dtype)

    def material(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        """Condutividade por elemento :math:`k(\\rho_e)`."""
        return self.conductivity(rho, penalty)

    def solver_config(self, coupled: Coupled) -> SolverConfig:
        cfg = SolverConfig(forward=self.krylov, linear=True)
        if "advection_velocity" in coupled and self.krylov.method == "cg":
            return cfg.with_method("bicgstab")  # operador não simétrico
        return cfg

    def load(self, rho: jax.Array, coupled: Coupled) -> jax.Array:
        """Vetor de carga nodal :math:`\\mathbf f = \\int q N_i + \\text{fluxo}`."""
        q = self.source(rho)
        if "source" in coupled:
            q = q + coupled["source"]
        qe = jnp.broadcast_to(
            (q * self.corner_weight)[..., None], (*self.grid.shape, 2**self.grid.ndim)
        )
        return fem.scatter_corners(qe, self.grid.ndim) + self.nodal_flux

    def operator(
        self,
        temp: jax.Array,
        rho: jax.Array,
        coupled: Coupled,
        penalty: jax.Array | float | None = None,
    ) -> jax.Array:
        """Aplicação *matrix-free* :math:`K(\\rho)\\,T` (+ advecção), sem condições de contorno."""
        nd = self.grid.ndim
        k = self.material(rho, penalty)
        te = fem.gather_corners(temp, nd)  # (*cells, 2^d)
        fe = jnp.einsum("...j,ij->...i", te, self.stiffness_ref) * k[..., None]
        if "advection_velocity" in coupled:
            w = coupled["advection_velocity"]  # (*cells, d)
            fe = fe + self.advection_capacity * jnp.einsum(
                "...a,aij,...j->...i", w, self.advection_ref, te
            )
        return fem.scatter_corners(fe, nd)

    def residual(
        self,
        u: jax.Array,
        rho: jax.Array,
        coupled: Coupled,
        penalty: jax.Array | float | None = None,
    ) -> jax.Array:
        temp = jnp.where(self.dirichlet_mask, self.dirichlet_values, u)
        free = self.operator(temp, rho, coupled, penalty) - self.load(rho, coupled)
        return jnp.where(self.dirichlet_mask, u - self.dirichlet_values, free)

    def jacobi_inverse(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        nd = self.grid.ndim
        k = self.material(rho, penalty)
        de = k[..., None] * jnp.diag(self.stiffness_ref)
        if "advection_velocity" in coupled:
            diag_g = jnp.diagonal(self.advection_ref, axis1=1, axis2=2)  # (d, 2^d)
            de = de + self.advection_capacity * jnp.einsum(
                "...a,ai->...i", coupled["advection_velocity"], diag_g
            )
        diag = fem.scatter_corners(de, nd)
        diag = jnp.where(self.dirichlet_mask, 1.0, diag)
        mag = jnp.abs(diag)
        return jnp.where(mag > 0, 1.0 / jnp.where(mag > 0, diag, 1.0), 1.0)

    def preconditioner(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | None, state: Any
    ) -> Any:
        """O ciclo V montado para ``rho``; Jacobi quando o módulo não tem ciclo.

        Com advecção acoplada o operador não é simétrico e o ciclo, construído só com a parte
        difusiva, não foi medido: nesse caso o pré-condicionador continua sendo o diagonal.
        """
        if self.multigrid is None or "advection_velocity" in coupled:
            return super().preconditioner(rho, coupled, penalty, state)
        return self.multigrid.build(self.material(rho, penalty).astype(state.dtype))

    # ---------------------------------------------------------------- funcionais
    def compliance(
        self, temp: jax.Array, rho: jax.Array, coupled: Coupled | None = None
    ) -> jax.Array:
        """:math:`J = \\mathbf f^T\\mathbf T` (com Dirichlet homogêneo, :math:`=\\int k|\\nabla T|^2`)."""
        coupled = self.check_coupled(coupled)
        return jnp.sum(self.load(self.effective_density(rho), coupled) * temp)

    def energy(
        self, temp: jax.Array, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """:math:`\\int k(\\rho)|\\nabla T|^2 = \\mathbf T^T K\\mathbf T` (dissipação)."""
        return jnp.sum(temp * self.operator(temp, self.effective_density(rho), {}, penalty))

    def cell_flux(
        self, temp: jax.Array, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """Fluxo :math:`-k(\\rho)\\nabla T` nos centros das células, ``(*cells, d)``.

        Para a condução elétrica (:math:`T` = potencial, :math:`k` = condutividade) é a
        densidade de corrente :math:`\\mathbf J`, usada no acoplamento de Lorentz.
        """
        field = jnp.where(self.dirichlet_mask, self.dirichlet_values, temp)
        return -self.material(rho, penalty)[..., None] * cell_gradient(field, self.grid.spacing)

    def mean_value(self, temp: jax.Array) -> jax.Array:
        """:math:`|\\Omega|^{-1}\\int_\\Omega T` (exato para o interpolante Q1)."""
        return jnp.mean(fem.cell_average(temp, self.grid.ndim))

    def max_value(self, temp: jax.Array, exponent: float = 16.0) -> jax.Array:
        """Máximo suave (p-norma) de :math:`|T|` nos nós."""
        return p_norm(temp, exponent)

    def reactions(
        self,
        temp: jax.Array,
        rho: jax.Array,
        coupled: Coupled | None = None,
        penalty: jax.Array | float | None = None,
    ) -> jax.Array:
        """Fluxos de reação nos nós de Dirichlet (:math:`K T - f`; zero nos nós livres)."""
        coupled = self.check_coupled(coupled)
        r_eff = self.effective_density(rho)
        full = self.operator(temp, r_eff, coupled, penalty) - self.load(r_eff, coupled)
        return jnp.where(self.dirichlet_mask, full, 0.0)


def solve_diffusion(
    module: Diffusion,
    rho: jax.Array,
    coupled: Coupled | None = None,
    penalty: jax.Array | float | None = None,
) -> PyTree:
    """Atalho: retorna apenas o campo convergido."""
    return module.solve(rho, coupled, penalty=penalty)[0]
