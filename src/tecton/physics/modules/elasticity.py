"""Plugin 2 — Elasticidade linear.

Equação: :math:`-\\nabla\\cdot(\\mathbb C(\\rho):\\boldsymbol\\varepsilon(\\mathbf d)) = \\mathbf f`.

Ref: SPEC_MATH §3, Tabela (Mecânica Sólida) e docs/PLAN.md (Fase 2).

* Q1 vetorial *matrix-free* em grade estruturada; tensão plana / deformação plana (2D) e 3D;
* rigidez :math:`E(\\rho)` por lei de material (SIMP com :math:`E_{\\min} > 0` por padrão
  :math:`10^{-4}E_{\\max}`, guardrail §3.3); :math:`\\nu` constante;
* Dirichlet por componente nodal (apoios, roletes), cargas nodais, força de corpo;
* acoplamentos (SPEC_MATH §3.1): ``temperature`` (campo nodal, dilatação térmica
  :math:`\\alpha_T(T-T_0)\\mathbf I`) e ``body_force`` (por elemento, ex.: força de Brinkman
  :math:`\\alpha(\\rho)\\mathbf v` vinda do escoamento);
* regiões fixas sólidas/vazias via ``design_mask`` (``PhysicsModule.effective_density``);
* funcionais: complacência :math:`\\mathbf f^T\\mathbf d`, tensão de von Mises e sua p-norma.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from tecton.geom.projection import DesignMask
from tecton.physics.adjoint import KrylovConfig, SolverConfig
from tecton.physics.base import Coupled, PhysicsModule, p_norm, require_dirichlet
from tecton.physics.materials import SIMP, MaterialLaw
from tecton.physics.modules.q1_multigrid import MultigridOptions, Q1Multigrid
from tecton.utils import fem
from tecton.utils.grid import Grid, default_float_dtype

VectorField = np.ndarray | Callable[[np.ndarray], np.ndarray]


def _vector_nodes(grid: Grid, value: Any, name: str, dtype: Any = np.float64) -> np.ndarray:
    shape = (*grid.node_shape, grid.ndim)
    if value is None:
        return np.zeros(shape, dtype)
    arr = np.asarray(value(grid.nodes_np()) if callable(value) else value, dtype=dtype)
    if arr.shape == grid.node_shape:  # campo nodal sem eixo de componentes ⇒ todas as componentes
        arr = arr[..., None]
    if arr.ndim not in (0, 1, grid.ndim + 1):
        raise ValueError(f"{name}: forma {arr.shape} incompatível com {shape}")
    arr = np.broadcast_to(arr, shape).copy()
    if np.dtype(dtype) != np.dtype(bool) and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: valores não finitos")
    return arr


def nodal_point_load(grid: Grid, point: tuple[float, ...], force: tuple[float, ...]) -> np.ndarray:
    """Carga concentrada aplicada ao nó mais próximo de ``point``."""
    nodes = grid.nodes_np()
    dist = np.linalg.norm(nodes - np.asarray(point, dtype=np.float64), axis=-1)
    idx = np.unravel_index(np.argmin(dist), grid.node_shape)
    load = np.zeros((*grid.node_shape, grid.ndim))
    load[idx] = np.asarray(force, dtype=np.float64)
    return load


class LinearElasticity(PhysicsModule):
    """Elasticidade linear isotrópica com módulo de Young :math:`E(\\rho)`."""

    COUPLING_INPUTS: ClassVar[tuple[str, ...]] = ("temperature", "body_force")

    youngs: MaterialLaw
    dirichlet_mask: jax.Array  # (*nodes, d) bool
    dirichlet_values: jax.Array  # (*nodes, d)
    loads: jax.Array  # (*nodes, d)
    body_force: jax.Array  # (d,) força de corpo uniforme por unidade de volume
    stiffness_ref: jax.Array  # (2^d·d, 2^d·d), E = 1
    thermal_ref: jax.Array  # (2^d·d,), E = 1, αΔT = 1
    center_b: jax.Array  # (n_voigt, 2^d·d)
    constitutive: jax.Array  # (n_voigt, n_voigt), E = 1
    poisson: float = eqx.field(static=True)
    model: str = eqx.field(static=True)
    thermal_expansion: float = eqx.field(static=True)
    reference_temperature: float = eqx.field(static=True)
    corner_weight: float = eqx.field(static=True)
    krylov: KrylovConfig = eqx.field(static=True)
    multigrid: Q1Multigrid | None  # ciclo V opcional (DR-0004); None ⇒ Jacobi

    def __init__(
        self,
        grid: Grid,
        *,
        dirichlet: VectorField,
        dirichlet_value: Any = 0.0,
        loads: Any = None,
        body_force: tuple[float, ...] | None = None,
        youngs: MaterialLaw | None = None,
        poisson: float = 0.3,
        model: str | None = None,
        thermal_expansion: float = 0.0,
        reference_temperature: float = 0.0,
        design_mask: DesignMask | None = None,
        krylov: KrylovConfig | None = None,
        multigrid: bool | MultigridOptions = False,
        dtype: Any = None,
    ):
        self.grid = grid
        self.design_mask = design_mask
        nd = grid.ndim
        self.model = fem.resolve_elastic_model(nd, model)
        self.poisson = float(poisson)
        self.youngs = youngs if youngs is not None else SIMP(1e-4, 1.0, 3.0)
        mask = _vector_nodes(grid, dirichlet, "dirichlet", dtype=bool)
        require_dirichlet(mask, "LinearElasticity")
        dtype = np.dtype(dtype) if dtype is not None else default_float_dtype()
        self.dirichlet_mask = jnp.asarray(mask)
        self.dirichlet_values = jnp.asarray(
            _vector_nodes(grid, dirichlet_value, "dirichlet_value"), dtype
        )
        self.loads = jnp.asarray(_vector_nodes(grid, loads, "loads"), dtype)
        bf = np.zeros(nd) if body_force is None else np.asarray(body_force, dtype=np.float64)
        if bf.shape != (nd,):
            raise ValueError(f"body_force deve ter {nd} componentes")
        self.body_force = jnp.asarray(bf, dtype)
        self.stiffness_ref = jnp.asarray(
            fem.elastic_stiffness_matrix(grid.spacing, poisson, self.model), dtype
        )
        self.thermal_ref = jnp.asarray(
            fem.thermal_load_vector(grid.spacing, poisson, self.model), dtype
        )
        self.center_b = jnp.asarray(fem.center_strain_displacement(grid.spacing), dtype)
        self.constitutive = jnp.asarray(fem.elasticity_matrix(nd, poisson, self.model), dtype)
        self.thermal_expansion = float(thermal_expansion)
        self.reference_temperature = float(reference_temperature)
        self.corner_weight = fem.corner_weight(grid.spacing)
        self.krylov = krylov if krylov is not None else KrylovConfig(method="cg", maxiter=5000)
        self.multigrid = (
            Q1Multigrid(
                grid.shape,
                grid.spacing,
                mask,
                fem.elastic_stiffness_matrix(grid.spacing, poisson, self.model),
                multigrid if isinstance(multigrid, MultigridOptions) else None,
            )
            if multigrid
            else None
        )
        if design_mask is not None and design_mask.solid.shape != grid.shape:
            raise ValueError("design_mask deve ter a forma das células da grade")

    # ---------------------------------------------------------------- contrato
    def initial_state(self, dtype: Any = None) -> jax.Array:
        dtype = dtype or default_float_dtype()
        return jnp.where(self.dirichlet_mask, self.dirichlet_values, 0.0).astype(dtype)

    def material(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        return self.youngs(rho, penalty)

    def solver_config(self, coupled: Coupled) -> SolverConfig:
        return SolverConfig(forward=self.krylov, linear=True)

    def _elements(self, disp: jax.Array) -> jax.Array:
        nd = self.grid.ndim
        ue = fem.gather_corners(disp, nd)  # (*cells, 2^d, d)
        return ue.reshape(*self.grid.shape, -1)

    def _assemble(self, fe: jax.Array) -> jax.Array:
        nd = self.grid.ndim
        return fem.scatter_corners(fe.reshape(*self.grid.shape, 2**nd, nd), nd)

    def operator(
        self, disp: jax.Array, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """:math:`K(\\rho)\\,\\mathbf d` *matrix-free* (sem condições de contorno)."""
        e = self.material(rho, penalty)
        fe = jnp.einsum("...j,ij->...i", self._elements(disp), self.stiffness_ref) * e[..., None]
        return self._assemble(fe)

    def load(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """Carga nodal :math:`\\mathbf f = \\mathbf f_{ext} + \\int\\mathbf b N
        + \\int B^T E(\\rho)\\alpha_T\\Delta T\\,\\hat{\\boldsymbol\\sigma}_{th}`."""
        nd = self.grid.ndim
        body = jnp.broadcast_to(self.body_force, (*self.grid.shape, nd))
        if "body_force" in coupled:
            body = body + coupled["body_force"]
        body_e = jnp.broadcast_to(
            (body * self.corner_weight)[..., None, :], (*self.grid.shape, 2**nd, nd)
        )
        f = self.loads + fem.scatter_corners(body_e, nd)
        if "temperature" in coupled:
            d_temp = fem.cell_average(coupled["temperature"], nd) - self.reference_temperature
            scale = self.material(rho, penalty) * self.thermal_expansion * d_temp
            f = f + self._assemble(scale[..., None] * self.thermal_ref)
        return f

    def residual(
        self,
        u: jax.Array,
        rho: jax.Array,
        coupled: Coupled,
        penalty: jax.Array | float | None = None,
    ) -> jax.Array:
        disp = jnp.where(self.dirichlet_mask, self.dirichlet_values, u)
        free = self.operator(disp, rho, penalty) - self.load(rho, coupled, penalty)
        return jnp.where(self.dirichlet_mask, u - self.dirichlet_values, free)

    def jacobi_inverse(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        e = self.material(rho, penalty)
        de = e[..., None] * jnp.diag(self.stiffness_ref)
        diag = self._assemble(de)
        diag = jnp.where(self.dirichlet_mask, 1.0, diag)
        return jnp.where(diag > 0, 1.0 / jnp.where(diag > 0, diag, 1.0), 1.0)

    def preconditioner(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | None, state: Any
    ) -> Any:
        """Jacobi por padrão; com ``multigrid`` ativo, o ciclo V montado para ``rho``."""
        if self.multigrid is None:
            return super().preconditioner(rho, coupled, penalty, state)
        return self.multigrid.build(self.material(rho, penalty).astype(state.dtype))

    # ---------------------------------------------------------------- funcionais
    def compliance(
        self,
        disp: jax.Array,
        rho: jax.Array,
        coupled: Coupled | None = None,
        penalty: jax.Array | float | None = None,
    ) -> jax.Array:
        """Complacência :math:`c = \\mathbf f^T\\mathbf d` (trabalho das cargas)."""
        coupled = self.check_coupled(coupled)
        return jnp.sum(self.load(self.effective_density(rho), coupled, penalty) * disp)

    def strain_energy_density(
        self, disp: jax.Array, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """Densidade de energia de deformação por elemento.

        :math:`w_e = \\tfrac12 E(\\rho)\\,\\mathbf u_e^T K_e\\mathbf u_e/|e|`.
        """
        ue = self._elements(disp)
        e = self.material(self.effective_density(rho), penalty)
        quad = jnp.einsum("...i,ij,...j->...", ue, self.stiffness_ref, ue)
        return 0.5 * e * quad / self.grid.cell_volume

    def strain_energy(
        self, disp: jax.Array, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """:math:`\\tfrac12\\mathbf d^T K\\mathbf d`."""
        return 0.5 * jnp.sum(disp * self.operator(disp, self.effective_density(rho), penalty))

    def stress(
        self,
        disp: jax.Array,
        rho: jax.Array | None = None,
        relaxation: float = 0.5,
        coupled: Coupled | None = None,
    ) -> jax.Array:
        """Tensão de Voigt no centro do elemento.

        :math:`\\boldsymbol\\sigma = \\rho^{s}E_{\\max}\\mathbb C_1(B\\mathbf d - \\boldsymbol\\varepsilon_{th})`.

        ``rho=None`` devolve a tensão do material sólido; caso contrário aplica a relaxação
        :math:`\\rho^s` (``relaxation``), usual em restrições de tensão.
        """
        coupled = self.check_coupled(coupled)
        eps = jnp.einsum("vj,...j->...v", self.center_b, self._elements(disp))
        sig = jnp.einsum("vw,...w->...v", self.constitutive, eps)
        if "temperature" in coupled:
            d_temp = (
                fem.cell_average(coupled["temperature"], self.grid.ndim)
                - self.reference_temperature
            )
            th = jnp.asarray(
                fem.thermal_stress_vector(self.grid.ndim, self.poisson, self.model), sig.dtype
            )
            sig = sig - (self.thermal_expansion * d_temp)[..., None] * th
        e_solid = self.youngs(jnp.ones((), sig.dtype))  # módulo do material sólido (ρ = 1)
        sig = e_solid * sig
        if rho is not None:
            sig = sig * (jnp.clip(self.effective_density(rho), 0.0, 1.0) ** relaxation)[..., None]
        return sig

    def von_mises(
        self,
        disp: jax.Array,
        rho: jax.Array | None = None,
        relaxation: float = 0.5,
        coupled: Coupled | None = None,
    ) -> jax.Array:
        s = self.stress(disp, rho, relaxation, coupled)
        if self.grid.ndim == 2:
            sx, sy, txy = s[..., 0], s[..., 1], s[..., 2]
            sz = self.poisson * (sx + sy) if self.model == "plane_strain" else jnp.zeros_like(sx)
            tyz = txz = jnp.zeros_like(sx)
        else:
            sx, sy, sz, tyz, txz, txy = (s[..., i] for i in range(6))
        j2 = 0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3.0 * (
            txy**2 + tyz**2 + txz**2
        )
        return jnp.sqrt(j2 + 1e-30)

    def stress_pnorm(
        self,
        disp: jax.Array,
        rho: jax.Array,
        exponent: float = 8.0,
        relaxation: float = 0.5,
        coupled: Coupled | None = None,
    ) -> jax.Array:
        """Tensão agregada (p-norma de von Mises) — restrição de tensão (docs/PLAN.md)."""
        return p_norm(self.von_mises(disp, rho, relaxation, coupled), exponent)

    def reactions(
        self,
        disp: jax.Array,
        rho: jax.Array,
        coupled: Coupled | None = None,
        penalty: jax.Array | float | None = None,
    ) -> jax.Array:
        coupled = self.check_coupled(coupled)
        r_eff = self.effective_density(rho)
        full = self.operator(disp, r_eff, penalty) - self.load(r_eff, coupled, penalty)
        return jnp.where(self.dirichlet_mask, full, 0.0)
