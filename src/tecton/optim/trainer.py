"""Laço de otimização interno/externo com Lagrangiano Aumentado, continuação e checkpoints.

Ref: SPEC_MATH §5 (algoritmo de dois laços) e docs/PLAN.md (``trainer.py``).

* **Laço interno**: :math:`N_{in}` passos de Adam/AdamW (com decaimento da taxa de
  aprendizado) sobre :math:`\\mathcal L_A^{(k)}(\\theta)`, com gradientes adjuntos.
* **Laço externo**: atualização de :math:`(\\boldsymbol\\lambda,\\boldsymbol\\mu,\\tau)` e da
  continuação :math:`(\\varepsilon_k, p_k)`.
* **Guardrail §3.3**: checagem explícita de NaN/Inf a cada passo com *early abort*
  informativo (:class:`NonFiniteError`), preservando o último modelo finito (e gravando-o
  se houver diretório de checkpoint).

O problema é uma função **pura** e agnóstica ao domínio
``problem(model, cont: ContinuationParams, key) -> Evaluation`` que devolve o objetivo
:math:`\\mathcal J` (já incluindo :math:`\\mathcal R_{geom}`), as igualdades :math:`\\mathbf h`, as
desigualdades :math:`\\mathbf g` e métricas escalares para registro.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from tecton.optim.augmented_lagrangian import (
    ALConfig,
    ALState,
    augmented_lagrangian,
    init_al_state,
    update_al_state,
)
from tecton.optim.continuation import ContinuationParams, ContinuationSchedule


class Evaluation(NamedTuple):
    objective: jax.Array  # escalar
    equality: jax.Array  # (N_eq,)
    inequality: jax.Array  # (N_ineq,)
    metrics: Mapping[str, jax.Array]  # escalares


ProblemFn = Callable[[Any, ContinuationParams, jax.Array], Evaluation]


class NonFiniteError(FloatingPointError):
    """Valor não finito detectado no laço de otimização (guardrail §3.3)."""

    def __init__(
        self, message: str, last_finite_model: Any = None, details: dict[str, Any] | None = None
    ):
        super().__init__(message)
        self.last_finite_model = last_finite_model
        self.details = details or {}


@dataclass(frozen=True)
class TrainerConfig:
    outer_iterations: int = 20
    inner_steps: int = 50
    learning_rate: float = 1e-3
    final_lr_fraction: float = 0.1
    warmup_steps: int = 0
    optimizer: Literal["adam", "adamw"] = "adam"
    weight_decay: float = 0.0
    grad_clip_norm: float | None = None
    al: ALConfig = field(default_factory=ALConfig)
    continuation: ContinuationSchedule | None = None
    violation_tol: float = 1e-3
    objective_rtol: float = 1e-4
    patience: int = 0  # >0 ativa parada antecipada após convergência
    checkpoint_dir: str | None = None
    checkpoint_every: int = 0
    verbose: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if self.outer_iterations < 1 or self.inner_steps < 1:
            raise ValueError("outer_iterations e inner_steps devem ser >= 1")
        if not (math.isfinite(self.learning_rate) and self.learning_rate > 0):
            raise ValueError("learning_rate deve ser finito e > 0")
        if not 0 < self.final_lr_fraction <= 1:
            raise ValueError("final_lr_fraction deve estar em (0, 1]")
        if self.optimizer not in ("adam", "adamw"):
            raise ValueError("optimizer deve ser 'adam' ou 'adamw'")


class TrainResult(NamedTuple):
    model: Any
    al_state: ALState
    history: dict[str, list[Any]]
    converged: bool


def _to_float(x: Any) -> Any:
    arr = np.asarray(x)
    return float(arr) if arr.ndim == 0 else arr.astype(float).tolist()


def _nonfinite_report(ev: Evaluation) -> dict[str, Any]:
    report = {}
    for name, val in (
        ("objective", ev.objective),
        ("equality", ev.equality),
        ("inequality", ev.inequality),
        *ev.metrics.items(),
    ):
        arr = np.asarray(val)
        if not np.all(np.isfinite(arr)):
            report[name] = _to_float(arr)
    return report


class Trainer:
    """Executa o algoritmo de dois laços da SPEC_MATH §5 sobre um modelo Equinox."""

    def __init__(self, problem: ProblemFn, model: Any, config: TrainerConfig):
        self.problem = problem
        self.config = config
        self.model = model
        self.key = jax.random.PRNGKey(config.seed)
        self.schedule = config.continuation
        params = eqx.filter(model, eqx.is_inexact_array)
        leaves = jax.tree_util.tree_leaves(params)
        if not leaves:
            raise ValueError("o modelo não possui parâmetros treináveis")
        self.dtype = leaves[0].dtype
        cont0 = self._continuation(0)
        probe = eqx.filter_eval_shape(problem, model, cont0, self.key)  # só formas, sem solve
        if probe.objective.shape != ():
            raise ValueError(f"o objetivo deve ser escalar; forma {probe.objective.shape}")
        n_eq = int(np.prod(probe.equality.shape)) if probe.equality.shape else 1
        n_ineq = int(np.prod(probe.inequality.shape)) if probe.inequality.shape else 1
        self.al_state = init_al_state(n_eq, n_ineq, config.al, self.dtype)
        total = config.outer_iterations * config.inner_steps
        sched = optax.warmup_cosine_decay_schedule(
            init_value=0.0 if config.warmup_steps > 0 else config.learning_rate,
            peak_value=config.learning_rate,
            warmup_steps=max(config.warmup_steps, 0),
            decay_steps=max(total, config.warmup_steps + 1),
            end_value=config.final_lr_fraction * config.learning_rate,
        )
        base = (
            optax.adamw(sched, weight_decay=config.weight_decay)
            if config.optimizer == "adamw"
            else optax.adam(sched)
        )
        self.optimizer = (
            optax.chain(optax.clip_by_global_norm(config.grad_clip_norm), base)
            if config.grad_clip_norm
            else base
        )
        self.opt_state = self.optimizer.init(params)
        self.history: dict[str, list[Any]] = {
            "outer": [],
            "objective": [],
            "lagrangian": [],
            "violation": [],
            "tau": [],
            "lam": [],
            "mu": [],
            "eps": [],
            "penalty": [],
            "equality": [],
            "inequality": [],
            "inner_loss": [],
            "metrics": [],
            "elapsed_s": [],
        }
        self.start_outer = 0
        self._last_finite: Any = None
        self._step = self._build_step()
        self._evaluate = eqx.filter_jit(self._eval_fn)

    # ------------------------------------------------------------------ núcleo
    def _continuation(self, k: int) -> ContinuationParams:
        if self.schedule is None:
            return ContinuationParams(
                jnp.asarray(jnp.nan, self.dtype), jnp.asarray(jnp.nan, self.dtype)
            )
        return self.schedule(k, self.dtype)

    def _eval_fn(self, model: Any, cont: ContinuationParams, key: jax.Array) -> Evaluation:
        return self.problem(model, cont, key)

    def _build_step(self) -> Callable[..., Any]:
        problem, optimizer = self.problem, self.optimizer

        def loss_fn(
            model: Any, cont: ContinuationParams, al_state: ALState, key: jax.Array
        ) -> tuple[jax.Array, Evaluation]:
            ev = problem(model, cont, key)
            return augmented_lagrangian(ev.objective, ev.equality, ev.inequality, al_state), ev

        @eqx.filter_jit
        def step(
            model: Any, opt_state: Any, cont: ContinuationParams, al_state: ALState, key: jax.Array
        ) -> tuple[Any, Any, jax.Array, jax.Array, Evaluation]:
            (loss, ev), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
                model, cont, al_state, key
            )
            gnorm = optax.tree.norm(grads)
            updates, opt_state = optimizer.update(
                grads, opt_state, eqx.filter(model, eqx.is_inexact_array)
            )
            return eqx.apply_updates(model, updates), opt_state, loss, gnorm, ev

        return step

    # ------------------------------------------------------------------ execução
    def run(self, *, after_outer: Callable[[int], None] | None = None) -> TrainResult:
        cfg = self.config
        converged = False
        calm = 0
        prev_obj = math.inf
        elapsed_before = self.history["elapsed_s"][-1] if self.history["elapsed_s"] else 0.0
        t0 = time.perf_counter()
        for k in range(self.start_outer, cfg.outer_iterations):
            cont = self._continuation(k)
            inner_losses = []
            for i in range(cfg.inner_steps):
                self.key, sub = jax.random.split(self.key)
                new_model, new_opt, loss, gnorm, ev = self._step(
                    self.model, self.opt_state, cont, self.al_state, sub
                )
                lval, gval = float(loss), float(gnorm)
                if not (math.isfinite(lval) and math.isfinite(gval)):
                    self._abort(k, i, lval, gval, ev)
                # a perda é avaliada no modelo de ENTRADA do passo: ele é o último finito conhecido
                self._last_finite = self.model
                self.model, self.opt_state = new_model, new_opt
                inner_losses.append(lval)

            self.key, sub = jax.random.split(self.key)
            ev = self._evaluate(self.model, cont, sub)
            if _nonfinite_report(ev):
                self._abort(k, cfg.inner_steps, math.nan, math.nan, ev)
            self._last_finite = self.model
            lag = float(
                augmented_lagrangian(ev.objective, ev.equality, ev.inequality, self.al_state)
            )
            self.al_state, v = update_al_state(self.al_state, ev.equality, ev.inequality, cfg.al)
            self._record(
                k, ev, lag, float(v), cont, inner_losses, elapsed_before + time.perf_counter() - t0
            )
            if cfg.verbose:
                self._log(k)

            obj = float(ev.objective)
            small_change = abs(obj - prev_obj) <= cfg.objective_rtol * max(abs(obj), 1e-12)
            final_cont = self.schedule is None or self.schedule.is_final(k)
            calm = (
                calm + 1 if (float(v) <= cfg.violation_tol and small_change and final_cont) else 0
            )
            prev_obj = obj
            if cfg.checkpoint_dir and cfg.checkpoint_every and (k + 1) % cfg.checkpoint_every == 0:
                self.save_checkpoint(cfg.checkpoint_dir, k + 1)
            if after_outer is not None:
                after_outer(k + 1)
            if cfg.patience and calm >= cfg.patience:
                converged = True
                break
        else:
            last_v = self.history["violation"][-1] if self.history["violation"] else math.inf
            converged = last_v <= cfg.violation_tol
        if cfg.checkpoint_dir:
            self.save_checkpoint(
                cfg.checkpoint_dir,
                self.history["outer"][-1] + 1 if self.history["outer"] else self.start_outer,
            )
        return TrainResult(self.model, self.al_state, self.history, converged)

    def _abort(self, k: int, i: int, loss: float, gnorm: float, ev: Evaluation) -> None:
        details: dict[str, Any] = {
            "outer": k,
            "inner": i,
            "loss": loss,
            "grad_norm": gnorm,
            "non_finite": _nonfinite_report(ev),
            "tau": float(self.al_state.tau),
            # perda finita ⇒ o estado foi aceito e só o gradiente (solve adjunto) se perdeu
            "lost": "gradient" if math.isfinite(loss) else "state",
        }
        msg = (
            f"[trainer] valor não finito no laço externo k={k}, passo interno i={i}: "
            f"L_A={loss}, ‖∇L_A‖={gnorm}; campos não finitos: {list(details['non_finite']) or 'gradiente'}. "
            "Possíveis causas: divergência da otimização (reduza learning_rate / ative grad_clip_norm), "
            "falha de convergência de um solver (estado/adjunto envenenado com NaN; o aviso impresso "
            "acima diz se foi o solve direto, o Newton, o acoplamento ou o adjunto), "
            "ou ε/penalidade fora de faixa."
        )
        if self.schedule is None:
            msg += (
                " Atenção: TrainerConfig.continuation=None ⇒ ε e p são NaN; configure a "
                "continuação se o problema os utiliza."
            )
        last = self._last_finite
        if last is not None:
            self.model = last  # o estado do treinador volta ao último modelo com perda finita
            if self.config.checkpoint_dir:
                self.save_checkpoint(self.config.checkpoint_dir, k, tag="last_finite")
        raise NonFiniteError(msg, last_finite_model=last, details=details)

    def _record(
        self,
        k: int,
        ev: Evaluation,
        lag: float,
        v: float,
        cont: ContinuationParams,
        inner: list[float],
        elapsed: float,
    ) -> None:
        h = self.history
        h["outer"].append(k)
        h["objective"].append(float(ev.objective))
        h["lagrangian"].append(lag)
        h["violation"].append(v)
        h["tau"].append(float(self.al_state.tau))
        h["lam"].append(_to_float(self.al_state.lam))
        h["mu"].append(_to_float(self.al_state.mu))
        h["eps"].append(float(cont.eps))
        h["penalty"].append(float(cont.penalty))
        h["equality"].append(_to_float(jnp.atleast_1d(ev.equality)))
        h["inequality"].append(_to_float(jnp.atleast_1d(ev.inequality)))
        h["inner_loss"].append(inner)
        h["metrics"].append({name: _to_float(val) for name, val in ev.metrics.items()})
        h["elapsed_s"].append(elapsed)

    def _log(self, k: int) -> None:
        h = self.history
        metrics = " ".join(
            f"{n}={v:.4g}" for n, v in h["metrics"][-1].items() if isinstance(v, float)
        )
        print(
            f"[trainer] k={k:3d} J={h['objective'][-1]:.6g} v={h['violation'][-1]:.3e} "
            f"τ={h['tau'][-1]:.3g} ε={h['eps'][-1]:.4g} p={h['penalty'][-1]:.3g} {metrics}",
            flush=True,
        )

    # --------------------------------------------------------------- checkpoints
    def save_checkpoint(self, directory: str | Path, outer: int, tag: str = "latest") -> Path:
        """Grava modelo + estado do otimizador + estado do AL (Equinox) e histórico (JSON)."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        eqx.tree_serialise_leaves(
            path / f"{tag}.eqx", (self.model, self.opt_state, self.al_state, self.key)
        )
        meta = {"outer": outer, "config": _config_dict(self.config), "history": self.history}
        (path / f"{tag}.json").write_text(json.dumps(meta, indent=1, default=str))
        return path

    def load_checkpoint(self, directory: str | Path, tag: str = "latest") -> int:
        """Restaura o estado gravado (o modelo atual serve de molde da estrutura)."""
        path = Path(directory)
        like = (self.model, self.opt_state, self.al_state, self.key)
        self.model, self.opt_state, self.al_state, self.key = eqx.tree_deserialise_leaves(
            path / f"{tag}.eqx", like
        )
        meta = json.loads((path / f"{tag}.json").read_text())
        self.history = meta["history"]
        self.start_outer = int(meta["outer"])
        return self.start_outer


def _config_dict(cfg: TrainerConfig) -> dict[str, Any]:
    out = asdict(cfg)
    return json.loads(json.dumps(out, default=str))
