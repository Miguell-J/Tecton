"""Plugin 3 — Escoamento laminar estacionário com penalização de Brinkman.

Equações (SPEC_MATH §3, Tabela — Fluidos), com :math:`\\rho = 1` sólido (bloqueia o escoamento):

.. math::
   (\\mathbf v\\cdot\\nabla)\\mathbf v - \\nu\\nabla^2\\mathbf v + \\nabla p + \\alpha(\\rho)\\mathbf v = \\mathbf f,
   \\qquad \\nabla\\cdot\\mathbf v = 0,

(Stokes–Brinkman se ``convection=False``). :math:`\\alpha(\\rho)` usa a lei de Brinkman
**corrigida** (docs/ERRATA.md E1; :math:`\\alpha(1) = \\alpha_{\\max}`).

Discretização: malha deslocada MAC (velocidade normal nas faces, pressão nos centros),
estável (inf-sup) e agnóstica à dimensão. Condição de Dirichlet de velocidade em toda a
fronteira (entrada/saída/paredes), com fantasmas :math:`v_g = 2g - v` para as componentes
tangenciais; a pressão é definida a menos de constante e é fixada numa célula
(:math:`p_0 = 0`), cuja equação de continuidade é implicada pelas demais (compatibilidade
:math:`\\oint\\mathbf g\\cdot\\mathbf n = 0`, verificada na construção).

Com a fixação simétrica (a pressão fixada também é removida do gradiente) o Jacobiano de
Stokes–Brinkman é **simétrico indefinido** (ponto de sela) e usa MINRES com Jacobi ou
ciclo V geométrico na velocidade e a diagonal do complemento de
Schur :math:`B\\,\\mathrm{diag}(A)^{-1}B^T` na pressão. O termo convectivo (forma de
divergência, MAC clássico) torna o operador não simétrico e não linear (Newton–Krylov).

Funcionais: potência dissipada :math:`\\int\\nu|\\nabla\\mathbf v|^2 + \\alpha|\\mathbf v|^2`,
força de Brinkman :math:`\\int\\alpha(\\rho)\\mathbf v` (arrasto/força transversal sobre o sólido) e
velocidade nos centros (acoplamentos).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from tecton.geom.projection import DesignMask
from tecton.physics.adjoint import KrylovConfig, SolverConfig
from tecton.physics.base import Coupled, PhysicsModule
from tecton.physics.materials import Brinkman, MaterialLaw
from tecton.physics.modules.mac_multigrid import VelocityCycle
from tecton.utils.grid import Grid, default_float_dtype

VelocityBC = Callable[[np.ndarray], np.ndarray]


class FlowState(NamedTuple):
    """Estado MAC: ``velocity[a]`` com forma ``grid.face_shape(a)``; ``pressure`` nas células."""

    velocity: tuple[jax.Array, ...]
    pressure: jax.Array


# --------------------------------------------------------------------------- #
# Operadores de malha deslocada (fatiamento estático; sem laços sobre células)
# --------------------------------------------------------------------------- #
def _sl(ndim: int, axis: int, s: slice) -> tuple[slice, ...]:
    idx = [slice(None)] * ndim
    idx[axis] = s
    return tuple(idx)


def _diff(x: jax.Array, axis: int) -> jax.Array:
    nd = x.ndim
    return x[_sl(nd, axis, slice(1, None))] - x[_sl(nd, axis, slice(None, -1))]


def _avg(x: jax.Array, axis: int) -> jax.Array:
    nd = x.ndim
    return 0.5 * (x[_sl(nd, axis, slice(1, None))] + x[_sl(nd, axis, slice(None, -1))])


def _interior(x: jax.Array, axis: int) -> jax.Array:
    return x[_sl(x.ndim, axis, slice(1, -1))]


def _pad_interior(x: jax.Array, axis: int) -> jax.Array:
    pads = [(0, 0)] * x.ndim
    pads[axis] = (1, 1)
    return jnp.pad(x, pads)


def _with_ghosts(v: jax.Array, axis: int, wall_lo: jax.Array, wall_hi: jax.Array) -> jax.Array:
    """Acrescenta camadas fantasma ao longo de ``axis``: :math:`v_g = 2g - v` (Dirichlet na parede)."""
    nd = v.ndim
    first = v[_sl(nd, axis, slice(0, 1))]
    last = v[_sl(nd, axis, slice(-1, None))]
    return jnp.concatenate([2.0 * wall_lo - first, v, 2.0 * wall_hi - last], axis=axis)


class MACPreconditioner(eqx.Module):
    cycles: tuple[VelocityCycle, ...]
    pressure_inverse: jax.Array

    def __call__(self, rhs: FlowState) -> FlowState:
        velocity = []
        for axis, (cycle, v) in enumerate(zip(self.cycles, rhs.velocity, strict=True)):
            interior = _sl(v.ndim, axis, slice(1, -1))
            velocity.append(v.at[interior].set(cycle.cycle(v[interior])))
        return FlowState(tuple(velocity), self.pressure_inverse * rhs.pressure)


class BrinkmanFlow(PhysicsModule):
    """Stokes / Navier–Stokes–Brinkman estacionário em malha MAC (2D/3D)."""

    COUPLING_INPUTS: ClassVar[tuple[str, ...]] = ("body_force",)

    brinkman: MaterialLaw
    viscosity: float = eqx.field(static=True)
    convection: bool = eqx.field(static=True)
    multigrid: bool = eqx.field(static=True)
    pin_index: tuple[int, ...] = eqx.field(static=True)
    face_values: tuple[jax.Array, ...]  # valores de Dirichlet nas faces normais de fronteira
    face_mask: tuple[jax.Array, ...]  # faces normais de fronteira
    wall_lo: tuple[tuple[jax.Array | None, ...], ...]  # [a][b]: parede x_b = lower_b para v_a
    wall_hi: tuple[tuple[jax.Array | None, ...], ...]
    body_force: jax.Array  # (d,) força de corpo uniforme
    krylov: KrylovConfig = eqx.field(static=True)
    newton_rtol: float | None = eqx.field(static=True)  # None: padrão de SolverConfig

    def __init__(
        self,
        grid: Grid,
        *,
        viscosity: float,
        boundary_velocity: VelocityBC,
        brinkman: MaterialLaw | None = None,
        convection: bool = False,
        body_force: tuple[float, ...] | None = None,
        design_mask: DesignMask | None = None,
        krylov: KrylovConfig | None = None,
        newton_rtol: float | None = None,
        multigrid: bool = False,
        flux_rtol: float = 1e-9,
        balance_flux: bool = False,
        dtype: Any = None,
    ):
        if not viscosity > 0:
            raise ValueError("viscosity deve ser > 0")
        nd = grid.ndim
        dt = np.dtype(dtype) if dtype is not None else default_float_dtype()
        self.grid = grid
        self.design_mask = design_mask
        self.viscosity = float(viscosity)
        self.convection = bool(convection)
        self.multigrid = multigrid
        self.brinkman = brinkman if brinkman is not None else Brinkman(1e4 * viscosity, q=1.0)
        self.pin_index = (0,) * nd
        # O pré-condicionador de blocos diagonais é fraco para o bloco de velocidade (iterações
        # crescem com a malha). GMRES(m) reiniciado estagna no ponto de sela simétrico (medido:
        # cavidade 3D 6³ sem convergência em 20 mil its. com m=150) e, com convecção, exige
        # m grande (Kovasznay 12×16: não converge com m=120; 407 its. com m=600). Navier–Stokes
        # em malhas finas é experimental. multigrid=True aplica um ciclo V na velocidade.
        # Stokes–Brinkman (simétrico indefinido): MINRES, sem reinício. Navier–Stokes (não
        # simétrico): GMRES com reinício grande.
        default = (
            KrylovConfig("gmres", maxiter=20000, restart=500)
            if convection
            else KrylovConfig("minres", maxiter=20000)
        )
        self.krylov = krylov if krylov is not None else default
        self.newton_rtol = newton_rtol
        bf = np.zeros(nd) if body_force is None else np.asarray(body_force, np.float64)
        self.body_force = jnp.asarray(bf, dt)

        face_vals, face_masks, lo_all, hi_all = [], [], [], []
        net_flux, scale = 0.0, 0.0
        for a in range(nd):
            xf = grid.face_centers_np(a)
            g = np.asarray(boundary_velocity(xf), np.float64)
            if g.shape != (*xf.shape[:-1], nd):
                raise ValueError(f"boundary_velocity deve retornar forma (..., {nd})")
            mask = np.zeros(grid.face_shape(a), bool)
            mask[_sl(nd, a, slice(0, 1))] = True
            mask[_sl(nd, a, slice(-1, None))] = True
            face_vals.append(jnp.asarray(np.where(mask, g[..., a], 0.0), dt))
            face_masks.append(jnp.asarray(mask))
            # fluxo líquido pela fronteira normal ao eixo a: ∮ g·n dΓ
            area = grid.cell_volume / grid.spacing[a]
            out = (
                g[_sl(nd, a, slice(-1, None))][..., a].sum()
                - g[_sl(nd, a, slice(0, 1))][..., a].sum()
            )
            net_flux += area * out
            scale += area * (
                np.abs(g[_sl(nd, a, slice(-1, None))][..., a]).sum()
                + np.abs(g[_sl(nd, a, slice(0, 1))][..., a]).sum()
            )
            lo_row: list[jax.Array | None] = []
            hi_row: list[jax.Array | None] = []
            for b in range(nd):
                if b == a:
                    lo_row.append(None)
                    hi_row.append(None)
                    continue
                pts_lo = xf[_sl(nd, b, slice(0, 1))].copy()
                pts_lo[..., b] = grid.lower[b]
                pts_hi = xf[_sl(nd, b, slice(-1, None))].copy()
                pts_hi[..., b] = grid.upper[b]
                lo_row.append(
                    jnp.asarray(np.asarray(boundary_velocity(pts_lo), np.float64)[..., a], dt)
                )
                hi_row.append(
                    jnp.asarray(np.asarray(boundary_velocity(pts_hi), np.float64)[..., a], dt)
                )
            lo_all.append(tuple(lo_row))
            hi_all.append(tuple(hi_row))
        if abs(net_flux) > flux_rtol * max(scale, 1e-300) + 1e-14:
            if not balance_flux:
                raise ValueError(
                    f"condição de contorno incompatível: fluxo líquido ∮g·n = {net_flux:.3e} ≠ 0 "
                    "(escoamento incompressível com Dirichlet em toda a fronteira); "
                    "use balance_flux=True para corrigir um desbalanço de discretização"
                )
            # Correção explícita e uniforme da componente normal (O(h²) para dados suaves):
            # g·n ← g·n − Φ/|∂Ω| em todas as faces de fronteira ⇒ fluxo líquido nulo.
            total_area = 2.0 * sum(grid.volume / grid.extent[a] for a in range(nd))
            corr = net_flux / total_area
            for a in range(nd):
                upper = np.zeros(grid.face_shape(a), bool)
                upper[_sl(nd, a, slice(-1, None))] = True
                lower = np.zeros(grid.face_shape(a), bool)
                lower[_sl(nd, a, slice(0, 1))] = True
                shift = np.where(upper, -corr, np.where(lower, corr, 0.0))
                face_vals[a] = face_vals[a] + jnp.asarray(shift, dt)
        self.face_values = tuple(face_vals)
        self.face_mask = tuple(face_masks)
        self.wall_lo = tuple(lo_all)
        self.wall_hi = tuple(hi_all)

    # ---------------------------------------------------------------- contrato
    def initial_state(self, dtype: Any = None) -> FlowState:
        dtype = dtype or default_float_dtype()
        vel = tuple(
            jnp.where(m, g, 0.0).astype(dtype)
            for m, g in zip(self.face_mask, self.face_values, strict=True)
        )
        return FlowState(vel, jnp.zeros(self.grid.shape, dtype))

    def material(self, rho: jax.Array, penalty: jax.Array | float | None = None) -> jax.Array:
        """:math:`\\alpha(\\rho)` por célula."""
        return self.brinkman(rho, penalty)

    def solver_config(self, coupled: Coupled) -> SolverConfig:
        return SolverConfig(
            forward=self.krylov,
            linear=not self.convection,
            newton_rtol=self.newton_rtol,
            newton_maxiter=30,
        )

    # -------------------------------------------------------------- operadores
    def _bc_velocity(self, vel: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        return tuple(
            jnp.where(m, g, v)
            for v, m, g in zip(vel, self.face_mask, self.face_values, strict=True)
        )

    def _alpha_faces(
        self, rho: jax.Array, penalty: jax.Array | float | None
    ) -> tuple[jax.Array, ...]:
        alpha = self.material(rho, penalty)
        return tuple(_avg(alpha, a) for a in range(self.grid.ndim))  # faces interiores

    def _pinned(self, p: jax.Array) -> jax.Array:
        return p.at[self.pin_index].set(0.0)

    def _laplacian(self, v: jax.Array, a: int) -> jax.Array:
        """:math:`\\nabla^2 v_a` nas faces interiores (normais ao eixo a)."""
        h = self.grid.spacing
        out = _diff(_diff(v, a), a) / h[a] ** 2
        for b in range(self.grid.ndim):
            if b == a:
                continue
            lo, hi = self.wall_lo[a][b], self.wall_hi[a][b]
            assert lo is not None and hi is not None
            vg = _with_ghosts(v, b, lo, hi)
            out = out + _interior(_diff(_diff(vg, b), b), a) / h[b] ** 2
        return out

    def _convection(self, vel: tuple[jax.Array, ...], a: int) -> jax.Array:
        """:math:`\\sum_b \\partial_b(v_b v_a)` (forma de divergência) nas faces interiores."""
        h = self.grid.spacing
        va = vel[a]
        ua = _avg(va, a)  # v_a nos centros das células
        out = _diff(ua * ua, a) / h[a]
        for b in range(self.grid.ndim):
            if b == a:
                continue
            lo, hi = self.wall_lo[a][b], self.wall_hi[a][b]
            assert lo is not None and hi is not None
            va_edge = _interior(_avg(_with_ghosts(va, b, lo, hi), b), a)  # arestas (a-face, b-face)
            vb_edge = _avg(vel[b], a)
            out = out + _diff(va_edge * vb_edge, b) / h[b]
        return out

    def divergence(self, state: FlowState) -> jax.Array:
        vel = self._bc_velocity(state.velocity)
        h = self.grid.spacing
        return sum(_diff(vel[a], a) / h[a] for a in range(self.grid.ndim))  # type: ignore[return-value]

    def _face_body_force(self, coupled: Coupled, dtype: Any) -> tuple[jax.Array, ...]:
        nd = self.grid.ndim
        cells = jnp.broadcast_to(self.body_force.astype(dtype), (*self.grid.shape, nd))
        if "body_force" in coupled:
            cells = cells + coupled["body_force"]
        return tuple(_avg(cells[..., a], a) for a in range(nd))

    def residual(
        self,
        u: FlowState,
        rho: jax.Array,
        coupled: Coupled,
        penalty: jax.Array | float | None = None,
    ) -> FlowState:
        nd = self.grid.ndim
        h = self.grid.spacing
        vel = self._bc_velocity(u.velocity)
        p = self._pinned(u.pressure)
        alpha_f = self._alpha_faces(rho, penalty)
        force_f = self._face_body_force(coupled, p.dtype)
        res_v = []
        for a in range(nd):
            mom = (
                -self.viscosity * self._laplacian(vel[a], a)
                + _diff(p, a) / h[a]
                + alpha_f[a] * _interior(vel[a], a)
                - force_f[a]
            )
            if self.convection:
                mom = mom + self._convection(vel, a)
            full = _pad_interior(mom, a)
            res_v.append(jnp.where(self.face_mask[a], u.velocity[a] - self.face_values[a], full))
        cont = -sum(_diff(vel[a], a) / h[a] for a in range(nd))
        cont = cont.at[self.pin_index].set(u.pressure[self.pin_index])  # type: ignore[union-attr]
        return FlowState(tuple(res_v), cont)

    def _velocity_diagonal(
        self, rho: jax.Array, penalty: jax.Array | float | None
    ) -> tuple[jax.Array, ...]:
        nd = self.grid.ndim
        h = self.grid.spacing
        alpha_f = self._alpha_faces(rho, penalty)
        diags = []
        for a in range(nd):
            shape_int = list(self.grid.face_shape(a))
            shape_int[a] -= 2
            d = jnp.full(shape_int, 2.0 / h[a] ** 2, alpha_f[a].dtype)
            for b in range(nd):
                if b == a:
                    continue
                n_b = self.grid.shape[b]
                coef = np.full(n_b, 2.0)
                coef[0] += 1.0
                coef[-1] += 1.0
                shp = [1] * nd
                shp[b] = n_b
                d = d + jnp.asarray(coef.reshape(shp) / h[b] ** 2, d.dtype)
            diags.append(self.viscosity * d + alpha_f[a])
        return tuple(diags)

    def jacobi_inverse(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | float | None = None
    ) -> FlowState:
        """Pré-condicionador por blocos: diag(A)⁻¹ na velocidade, diag(B diag(A)⁻¹ Bᵀ)⁻¹ na pressão."""
        nd = self.grid.ndim
        h = self.grid.spacing
        dv = self._velocity_diagonal(rho, penalty)
        inv_v = []
        schur = jnp.zeros(self.grid.shape, dv[0].dtype)
        for a in range(nd):
            inv_int = 1.0 / dv[a]
            inv_full = jnp.where(self.face_mask[a], 1.0, _pad_interior(inv_int, a))
            inv_v.append(inv_full)
            contrib = jnp.where(self.face_mask[a], 0.0, _pad_interior(inv_int, a)) / h[a] ** 2
            schur = (
                schur + contrib[_sl(nd, a, slice(1, None))] + contrib[_sl(nd, a, slice(None, -1))]
            )
        schur = schur.at[self.pin_index].set(1.0)
        inv_p = jnp.where(schur > 0, 1.0 / jnp.where(schur > 0, schur, 1.0), 1.0)
        return FlowState(tuple(inv_v), inv_p)

    def preconditioner(
        self, rho: jax.Array, coupled: Coupled, penalty: jax.Array | None, state: FlowState
    ) -> FlowState | MACPreconditioner:
        diagonal = super().preconditioner(rho, coupled, penalty, state)
        assert isinstance(diagonal, FlowState)
        if not self.multigrid:
            return diagonal
        cycles = tuple(
            VelocityCycle(alpha.astype(state.pressure.dtype), self.grid.spacing, self.viscosity, a)
            for a, alpha in enumerate(self._alpha_faces(rho, penalty))
        )
        return MACPreconditioner(cycles, diagonal.pressure)

    # ---------------------------------------------------------------- funcionais
    def dissipated_power(
        self, state: FlowState, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """:math:`\\Phi = \\int_\\Omega \\nu|\\nabla\\mathbf v|^2 + \\alpha(\\rho)|\\mathbf v|^2\\,d\\mathbf x`.

        Discretização consistente em energia com o operador MAC (arestas de parede com peso ½).
        """
        nd = self.grid.ndim
        h = self.grid.spacing
        vol = self.grid.cell_volume
        vel = self._bc_velocity(state.velocity)
        alpha_f = self._alpha_faces(self.effective_density(rho), penalty)
        total = jnp.zeros((), vel[0].dtype)
        for a in range(nd):
            total = total + self.viscosity * vol * jnp.sum((_diff(vel[a], a) / h[a]) ** 2)
            for b in range(nd):
                if b == a:
                    continue
                lo, hi = self.wall_lo[a][b], self.wall_hi[a][b]
                assert lo is not None and hi is not None
                g = (_diff(_with_ghosts(vel[a], b, lo, hi), b) / h[b]) ** 2
                w = np.ones(self.grid.shape[b] + 1)
                w[0] = w[-1] = 0.5
                shp = [1] * nd
                shp[b] = len(w)
                wa = np.ones(self.grid.face_shape(a)[a])
                wa[0] = wa[-1] = 0.5
                shp_a = [1] * nd
                shp_a[a] = len(wa)
                weight = jnp.asarray(w.reshape(shp) * wa.reshape(shp_a), g.dtype)
                total = total + self.viscosity * vol * jnp.sum(weight * g)
            total = total + vol * jnp.sum(alpha_f[a] * _interior(vel[a], a) ** 2)
        return total

    def brinkman_force(
        self, state: FlowState, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """Força total do fluido sobre o sólido :math:`\\int\\alpha(\\rho)\\mathbf v`.

        Componentes: arrasto (direção do escoamento) e força transversal (sustentação).
        """
        vel = self._bc_velocity(state.velocity)
        alpha_f = self._alpha_faces(self.effective_density(rho), penalty)
        vol = self.grid.cell_volume
        return jnp.stack(
            [vol * jnp.sum(alpha_f[a] * _interior(vel[a], a)) for a in range(self.grid.ndim)]
        )

    def cell_velocity(self, state: FlowState) -> jax.Array:
        """Velocidade nos centros das células ``(*cells, d)`` (média das faces)."""
        vel = self._bc_velocity(state.velocity)
        return jnp.stack([_avg(vel[a], a) for a in range(self.grid.ndim)], axis=-1)

    def body_force_on_solid(
        self, state: FlowState, rho: jax.Array, penalty: jax.Array | float | None = None
    ) -> jax.Array:
        """Força de corpo por célula :math:`\\alpha(\\rho)\\mathbf v` (acoplamento fluido → estrutura)."""
        alpha = self.material(self.effective_density(rho), penalty)
        return alpha[..., None] * self.cell_velocity(state)
