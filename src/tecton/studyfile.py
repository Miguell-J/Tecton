"""Arquivo de estudo declarativo (ICD-003) e sua execução.

Um estudo é escrito em YAML com valores em unidades SI. Seguindo a decisão DR-0003
(alternativa B), as escalas de referência são tiradas do próprio estudo, o problema é resolvido
na forma adimensional — os mesmos números que os scripts de exemplo entregam ao solver — e os
resultados voltam em SI, com as escalas gravadas no arquivo de resultado.

Esta versão cobre a elasticidade linear com objetivo de complacência. Um estudo que o formato
ainda não expressa continua sendo um script Python sobre :mod:`tecton.study`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from tecton import study
from tecton.estimate import Estimate, estimate_physics
from tecton.manifest import collect
from tecton.optim.augmented_lagrangian import ALConfig
from tecton.optim.continuation import ContinuationSchedule
from tecton.optim.trainer import Trainer, TrainerConfig
from tecton.physics.materials import SIMP
from tecton.physics.modules.elasticity import LinearElasticity, nodal_point_load
from tecton.physics.modules.q1_multigrid import MultigridSetting
from tecton.utils.grid import Grid

FORMAT = 1
_AXES = {"x": 0, "y": 1, "z": 2}
_MISSING: Any = object()


class StudyFileError(ValueError):
    """Arquivo de estudo inválido; a mensagem nomeia a chave."""


# --------------------------------------------------------------------------- #
# Leitura e validação
# --------------------------------------------------------------------------- #
class _Node:
    """Mapeamento do arquivo com o caminho até ele, para mensagens que nomeiam a chave."""

    def __init__(self, data: Any, where: str) -> None:
        if not isinstance(data, dict):
            raise StudyFileError(f"{where}: expected a mapping, got {type(data).__name__}")
        for key in data:
            if not isinstance(key, str):
                raise StudyFileError(
                    f"{where or 'top level'}: the key {key!r} is not text; YAML reads on, off, yes "
                    "and no as true or false, so they cannot be used as keys"
                )
        self.data: dict[str, Any] = dict(data)
        self.where = where
        self.used: set[str] = set()

    def path(self, key: str) -> str:
        return f"{self.where}.{key}" if self.where else key

    def raw(self, key: str, default: Any = _MISSING) -> Any:
        self.used.add(key)
        if key not in self.data:
            if default is _MISSING:
                raise StudyFileError(f"{self.path(key)}: required key is missing")
            return default
        return self.data[key]

    def number(self, key: str, default: Any = _MISSING, *, positive: bool = False) -> float:
        return _number(self.raw(key, default), self.path(key), positive=positive)

    def integer(self, key: str, default: Any = _MISSING) -> int:
        value = self.raw(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise StudyFileError(f"{self.path(key)}: expected a positive integer, got {value!r}")
        return value

    def text(self, key: str, default: Any = _MISSING, *, choices: tuple[str, ...] = ()) -> str:
        value = self.raw(key, default)
        if not isinstance(value, str):
            raise StudyFileError(f"{self.path(key)}: expected text, got {value!r}")
        if choices and value not in choices:
            raise StudyFileError(f"{self.path(key)}: expected one of {list(choices)}, got {value!r}")
        return value

    def vector(self, key: str, length: int | None = None, default: Any = _MISSING) -> tuple[float, ...]:
        return _vector(self.raw(key, default), self.path(key), length)

    def child(self, key: str, *, optional: bool = False) -> _Node:
        return _Node(self.raw(key, {} if optional else _MISSING), self.path(key))

    def items(self, key: str, *, optional: bool = False) -> list[_Node]:
        value = self.raw(key, [] if optional else _MISSING)
        if not isinstance(value, list):
            raise StudyFileError(f"{self.path(key)}: expected a list, got {type(value).__name__}")
        return [_Node(item, f"{self.path(key)}[{i}]") for i, item in enumerate(value)]

    def done(self) -> None:
        unknown = sorted(set(self.data) - self.used)
        if unknown:
            raise StudyFileError(f"{self.path(unknown[0])}: unknown key")


def _number(value: Any, where: str, *, positive: bool = False) -> float:
    if isinstance(value, str):  # YAML lê "1e-4" (sem ponto) como texto
        try:
            value = float(value)
        except ValueError:
            raise StudyFileError(f"{where}: expected a number, got {value!r}") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise StudyFileError(f"{where}: expected a finite number, got {value!r}")
    if positive and not value > 0:
        raise StudyFileError(f"{where}: expected a number greater than zero, got {value!r}")
    return float(value)


def _vector(value: Any, where: str, length: int | None) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise StudyFileError(f"{where}: expected a list of numbers, got {value!r}")
    if length is not None and len(value) != length:
        raise StudyFileError(f"{where}: expected {length} numbers, got {len(value)}")
    return tuple(_number(v, f"{where}[{i}]") for i, v in enumerate(value))


@dataclass(frozen=True)
class Support:
    """Deslocamento nulo nas componentes ``fix``, numa face (``axis``, ``value``) ou num ponto."""

    fix: tuple[int, ...]
    axis: int | None = None
    value: float = 0.0
    point: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Load:
    point: tuple[float, ...]
    force: tuple[float, ...]


@dataclass(frozen=True)
class StudySpec:
    """Um estudo de elasticidade linear, em unidades SI, como lido do arquivo."""

    name: str
    size: tuple[float, ...]
    cells: tuple[int, ...]
    model: str | None
    preconditioner: str
    youngs: float
    poisson: float
    exponent: tuple[float, float]
    exponent_step: float
    floor: float
    supports: tuple[Support, ...]
    loads: tuple[Load, ...]
    volume_fraction: float
    connectivity: str | None
    lambda2_min: float | None
    outer: int
    inner: int
    learning_rate: float
    interface: tuple[float, float, float]
    regularisation: tuple[float, float, float]
    network: tuple[int, int, float, int]
    holes: tuple[int, ...]
    hole_radius: float
    seed: int

    @property
    def ndim(self) -> int:
        return len(self.size)


def parse_study(data: Any) -> StudySpec:
    """Valida o conteúdo de um arquivo de estudo e devolve a especificação."""
    root = _Node(data, "")
    version = root.raw("tecton")
    if version != FORMAT:
        raise StudyFileError(f"tecton: this version reads format {FORMAT}, the file says {version!r}")
    name = root.text("name")

    domain = root.child("domain")
    size = domain.vector("size")
    if len(size) not in (2, 3) or min(size) <= 0:
        raise StudyFileError("domain.size: expected 2 or 3 positive lengths in metres")
    nd = len(size)
    raw_cells = domain.raw("cells")
    if (
        not isinstance(raw_cells, list)
        or len(raw_cells) != nd
        or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in raw_cells)
    ):
        raise StudyFileError(f"domain.cells: expected {nd} positive integers, got {raw_cells!r}")
    domain.done()

    physics = root.child("physics")
    el = physics.child("elasticity")
    physics.done()
    model = (
        el.text("model", "plane_stress", choices=("plane_stress", "plane_strain")) if nd == 2 else None
    )
    material = el.child("material")
    youngs = material.number("youngs", positive=True)
    poisson = material.number("poisson")
    if not -1.0 < poisson < 0.5:
        raise StudyFileError(f"physics.elasticity.material.poisson: expected a value in (-1, 0.5), got {poisson}")
    material.text("law", "simp", choices=("simp",))
    exponent = material.vector("exponent", 2, [1.0, 3.0])
    if not 1.0 <= exponent[0] <= exponent[1]:
        raise StudyFileError("physics.elasticity.material.exponent: expected [start, end] with 1 <= start <= end")
    exponent_step = material.number("exponent_step", 0.25, positive=True)
    floor = material.number("floor", 1.0e-4, positive=True)
    material.done()
    solver = el.child("solver", optional=True)
    preconditioner = solver.text(
        "preconditioner", "auto", choices=("auto", "diagonal", "multigrid")
    )
    solver.done()

    supports = []
    for node in el.items("supports"):
        fix = node.raw("fix")
        if not isinstance(fix, list) or not fix or any(c not in list(_AXES)[:nd] for c in fix):
            raise StudyFileError(f"{node.path('fix')}: expected a list from {list(_AXES)[:nd]}, got {fix!r}")
        on = node.child("at")
        if "point" in on.data:
            supports.append(Support(tuple(_AXES[c] for c in fix), point=on.vector("point", nd)))
        else:
            axes = [a for a in list(_AXES)[:nd] if a in on.data]
            if len(axes) != 1:
                raise StudyFileError(f"{on.where}: expected 'point' or exactly one of {list(_AXES)[:nd]}")
            supports.append(Support(tuple(_AXES[c] for c in fix), _AXES[axes[0]], on.number(axes[0])))
        on.done()
        node.done()
    if not supports:
        raise StudyFileError("physics.elasticity.supports: at least one support is required")

    loads = []
    for node in el.items("loads"):
        on = node.child("at")
        loads.append(Load(on.vector("point", nd), node.vector("force", nd)))
        on.done()
        node.done()
    if not loads or max(math.hypot(*ld.force) for ld in loads) == 0.0:
        raise StudyFileError("physics.elasticity.loads: at least one non-zero load is required")
    el.done()

    objective = root.child("objective")
    objective.text("minimise", choices=("compliance",))
    objective.done()

    volume_fraction = _MISSING
    connectivity: str | None = None
    lambda2_min: float | None = None
    for node in root.items("constraints"):
        if "volume_fraction" in node.data:
            vf = node.child("volume_fraction")
            volume_fraction = vf.number("max", positive=True)
            vf.done()
        elif "connected" in node.data:
            connectivity = node.text("connected", choices=("persistence", "spectral"))
            if connectivity == "spectral":
                lambda2_min = node.number("lambda2_min", positive=True)
        node.done()
    if volume_fraction is _MISSING or not volume_fraction < 1.0:
        raise StudyFileError("constraints: a volume_fraction constraint with 0 < max < 1 is required")

    opt = root.child("optimisation")
    outer, inner = opt.integer("outer"), opt.integer("inner")
    learning_rate = opt.number("learning_rate", 2.0e-3, positive=True)
    width = opt.child("interface_width", optional=True)
    interface = (
        width.number("start", 3.0, positive=True),
        width.number("end", 1.0, positive=True),
        width.number("decay", 0.85, positive=True),
    )
    width.done()
    reg = opt.child("regularisation", optional=True)
    regularisation = (reg.number("eikonal", 0.1), reg.number("perimeter", 1.0e-3), reg.number("curvature", 0.0))
    reg.done()
    net = opt.child("network", optional=True)
    network = (
        net.integer("width", 64),
        net.integer("frequencies", 48),
        net.number("frequency_scale", 2.0, positive=True),
        net.integer("fit_steps", 800),
    )
    net.done()
    initial = opt.child("initial", optional=True)
    shortest = min(size)
    default_holes = [max(1, round(2 * s / shortest)) for s in size]
    raw_holes = initial.raw("holes", default_holes)
    if (
        not isinstance(raw_holes, list)
        or len(raw_holes) != nd
        or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in raw_holes)
    ):
        raise StudyFileError(f"optimisation.initial.holes: expected {nd} positive integers, got {raw_holes!r}")
    hole_radius = initial.number("radius", 0.35, positive=True)
    initial.done()
    opt.done()

    seed = root.raw("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise StudyFileError(f"seed: expected a non-negative integer, got {seed!r}")
    root.done()
    return StudySpec(
        name=name,
        size=size,
        cells=tuple(int(c) for c in raw_cells),
        model=model,
        preconditioner=preconditioner,
        youngs=youngs,
        poisson=poisson,
        exponent=(exponent[0], exponent[1]),
        exponent_step=exponent_step,
        floor=floor,
        supports=tuple(supports),
        loads=tuple(loads),
        volume_fraction=float(volume_fraction),
        connectivity=connectivity,
        lambda2_min=lambda2_min,
        outer=outer,
        inner=inner,
        learning_rate=learning_rate,
        interface=interface,
        regularisation=regularisation,
        network=network,
        holes=tuple(int(c) for c in raw_holes),
        hole_radius=hole_radius,
        seed=seed,
    )


def load_study(path: str | Path) -> StudySpec:
    """Lê e valida um arquivo de estudo YAML."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise StudyFileError(f"{path}: not valid YAML ({err})") from None
    return parse_study(data)


# --------------------------------------------------------------------------- #
# Escalas de referência (DR-0003, alternativa B)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Scales:
    """Escalas tiradas do estudo. Em 2D a força é por unidade de espessura (N/m)."""

    length: float
    stiffness: float
    force: float
    ndim: int

    @property
    def displacement(self) -> float:
        return self.force / (self.stiffness * self.length ** (self.ndim - 2))

    @property
    def compliance(self) -> float:
        return self.force * self.displacement

    @property
    def stress(self) -> float:
        return self.force / self.length ** (self.ndim - 1)

    def as_dict(self) -> dict[str, float | str]:
        per = "" if self.ndim == 3 else " per metre of thickness"
        return {
            "length_m": self.length,
            "stiffness_Pa": self.stiffness,
            "force_N": self.force,
            "force_note": f"newtons{per}",
            "displacement_m": self.displacement,
            "compliance_J": self.compliance,
            "stress_Pa": self.stress,
        }


def reference_scales(spec: StudySpec) -> Scales:
    """Menor lado do domínio, rigidez do sólido e maior carga."""
    force = max(math.hypot(*ld.force) for ld in spec.loads)
    return Scales(min(spec.size), spec.youngs, force, spec.ndim)


def _multigrid_setting(preconditioner: str) -> MultigridSetting:
    if preconditioner == "diagonal":
        return False
    return True if preconditioner == "multigrid" else "auto"


def build(spec: StudySpec) -> tuple[Grid, LinearElasticity, Scales]:
    """Monta a grade e o módulo físico do problema adimensional."""
    scales = reference_scales(spec)
    nd, length = spec.ndim, scales.length
    grid = Grid(spec.cells, (0.0,) * nd, tuple(s / length for s in spec.size))
    nodes = grid.nodes_np()
    fixed = np.zeros((*grid.node_shape, nd), dtype=bool)
    for support in spec.supports:
        if support.point is None:
            assert support.axis is not None
            where = np.isclose(nodes[..., support.axis], support.value / length)
        else:
            target = np.asarray([p / length for p in support.point], dtype=np.float64)
            nearest = np.unravel_index(
                np.argmin(np.linalg.norm(nodes - target, axis=-1)), grid.node_shape
            )
            where = np.zeros(grid.node_shape, dtype=bool)
            where[nearest] = True
        if not where.any():
            raise StudyFileError("physics.elasticity.supports: a support selects no node of the grid")
        for component in support.fix:
            fixed[..., component] |= where
    load = np.zeros((*grid.node_shape, nd))
    for item in spec.loads:
        load = load + nodal_point_load(
            grid,
            tuple(p / length for p in item.point),
            tuple(f / scales.force for f in item.force),
        )
    module = LinearElasticity(
        grid,
        dirichlet=fixed,
        loads=load,
        youngs=SIMP(spec.floor, 1.0, spec.exponent[1]),
        poisson=spec.poisson,
        model=spec.model,
        multigrid=_multigrid_setting(spec.preconditioner),
    )
    return grid, module, scales


def estimate_study(spec: StudySpec) -> Estimate:
    """Memória de uma avaliação da física deste estudo, antes de executá-lo (TEC-OPS-001)."""
    _, module, _ = build(spec)
    penalty = spec.exponent[1]

    def objective(rho: jax.Array) -> jax.Array:
        disp, _ = module.solve(rho, penalty=penalty)
        return module.compliance(disp, rho, penalty=penalty)

    return estimate_physics(module, objective, spec.volume_fraction)


def describe(spec: StudySpec) -> str:
    """Resumo legível do estudo e das escalas de referência."""
    scales = reference_scales(spec)
    dof = math.prod(c + 1 for c in spec.cells) * spec.ndim
    return "\n".join(
        [
            f"study            {spec.name}",
            f"domain           {' x '.join(f'{s:g}' for s in spec.size)} m, "
            f"{' x '.join(str(c) for c in spec.cells)} cells, {dof} degrees of freedom",
            f"material         E = {spec.youngs:g} Pa, nu = {spec.poisson:g}",
            f"preconditioner   {spec.preconditioner}",
            f"supports, loads  {len(spec.supports)}, {len(spec.loads)}",
            f"volume fraction  at most {spec.volume_fraction:g}",
            f"optimisation     {spec.outer} outer iterations of {spec.inner} steps, seed {spec.seed}",
            f"reference scales length {scales.length:g} m, stiffness {scales.stiffness:g} Pa, "
            f"force {scales.force:g} N, displacement {scales.displacement:g} m",
        ]
    )


# --------------------------------------------------------------------------- #
# Execução
# --------------------------------------------------------------------------- #
def run_study(
    spec: StudySpec, out: str | Path, *, verbose: bool = True, command: list[str] | None = None
) -> dict[str, Any]:
    """Executa o estudo e grava ``<name>_summary.json``, ``<name>_history.json`` e a figura."""
    out = Path(out)
    grid, module, scales = build(spec)
    h = grid.min_spacing
    width, frequencies, frequency_scale, fit_steps = spec.network
    model = study.init_model(
        grid,
        study.holes_sdf(grid, spec.holes, spec.hole_radius),
        key=jax.random.PRNGKey(spec.seed),
        width=width,
        num_frequencies=frequencies,
        frequency_scale=frequency_scale,
        fit_steps=fit_steps,
    )

    def physics(rho: jax.Array, penalty: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        disp, info = module.solve(rho, penalty=penalty)
        c = module.compliance(disp, rho, penalty=penalty)
        return c, {"compliance": c, "krylov_its": info.krylov_iterations.astype(c.dtype)}

    start, end, decay = spec.interface
    schedule = ContinuationSchedule(
        eps0=start * h,
        eps_min=end * h,
        eps_decay=decay,
        p0=spec.exponent[0],
        p_max=spec.exponent[1],
        p_step=spec.exponent_step,
    )
    rho_init = study.density(model, grid, jnp.asarray(schedule.eps0, jnp.float32))
    c0 = float(physics(rho_init, jnp.asarray(spec.exponent[0]))[0])
    problem = study.make_problem(
        grid,
        physics,
        connected=spec.connectivity == "persistence",
        lambda2_min=spec.lambda2_min,
        volume_fraction=spec.volume_fraction,
        objective_scale=c0,
        geometry=study.GeometryWeights(*spec.regularisation),
    )
    config = TrainerConfig(
        outer_iterations=spec.outer,
        inner_steps=spec.inner,
        learning_rate=spec.learning_rate,
        warmup_steps=spec.inner,
        grad_clip_norm=1.0,
        al=ALConfig(tau0=5.0, gamma_tau=1.5, tau_max=1e3, eta_v=0.5),
        continuation=schedule,
        verbose=verbose,
        seed=spec.seed,
    )
    started = time.perf_counter()
    result = Trainer(problem, model, config).run()
    elapsed = time.perf_counter() - started

    eps_f, p_f = schedule.values(spec.outer - 1)
    rho = study.density(result.model, grid, jnp.asarray(eps_f, jnp.float32))
    disp, _ = module.solve(rho, penalty=p_f)
    c_final = float(module.compliance(disp, rho, penalty=p_f))
    c_init = float(
        physics(study.density(model, grid, jnp.asarray(eps_f, jnp.float32)), jnp.asarray(p_f))[0]
    )
    volume = float(jnp.mean(rho))
    rho_np = np.asarray(rho)
    von_mises = np.asarray(module.von_mises(disp, rho))
    violation = max(0.0, volume / spec.volume_fraction - 1.0)
    checkerboard = study.checkerboard_index(rho)
    components = study.connected_components(rho_np > 0.5)
    checks = {
        "volume violation below 1%": (violation < 0.01, f"{100 * violation:.3f}%"),
        "no checkerboard (index below 0.05)": (checkerboard < 0.05, f"{checkerboard:.4f}"),
        "one solid component": (components == 1, str(components)),
        "compliance reduced": (c_final < c_init, f"{c_init:.4g} -> {c_final:.4g}"),
    }
    accepted = (
        study.report_acceptance(spec.name, checks)
        if verbose
        else all(ok for ok, _ in checks.values())
    )
    summary: dict[str, Any] = {
        "format": FORMAT,
        "name": spec.name,
        "grid": grid.shape,
        "accepted": accepted,
        "acceptance": {label: bool(ok) for label, (ok, _) in checks.items()},
        "reference_scales": scales.as_dict(),
        "results": {
            "compliance_initial_design_J": c_init * scales.compliance,
            "compliance_final_J": c_final * scales.compliance,
            "max_displacement_m": float(jnp.max(jnp.abs(disp))) * scales.displacement,
            "max_von_mises_Pa": float(von_mises.max()) * scales.stress,
            "volume_fraction": volume,
        },
        "dimensionless": {
            "compliance_initial_design": c_init,
            "compliance_final": c_final,
        },
        "preconditioner": "multigrid" if module.multigrid is not None else "diagonal",
        "volume_target": spec.volume_fraction,
        "volume_violation": violation,
        "grayness": study.grayness(rho),
        "checkerboard_index": checkerboard,
        "solid_components": components,
        "final_constraint_violation": result.history["violation"][-1],
        "elapsed_s": elapsed,
        "manifest": collect(spec.seed, command),
    }
    if spec.ndim == 2:
        try:
            study.plot_result(
                out / f"{spec.name}_result.png",
                grid,
                rho_np,
                study.sdf_on_cells(result.model, grid),
                von_mises * scales.stress,
                "von Mises stress (Pa)",
                result.history,
                spec.volume_fraction,
                f"{spec.name}: grid {grid.shape}",
            )
        except ImportError:
            if verbose:
                print("matplotlib is not installed: the result figure was not written")
    study.save_json(out / f"{spec.name}_summary.json", summary)
    study.save_json(out / f"{spec.name}_history.json", result.history)
    return summary
