"""Laço de treinamento: aborto informativo em NaN/Inf, checkpoints, continuação e recompilação."""

from __future__ import annotations

import itertools
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.optim.continuation import ContinuationSchedule
from tecton.optim.trainer import Evaluation, NonFiniteError, Trainer, TrainerConfig
from tecton.physics.adjoint import KrylovConfig, SolverConfig, implicit_solve


class _Vec(eqx.Module):
    x: jax.Array


def _quadratic(model: _Vec, cont, key) -> Evaluation:  # type: ignore[no-untyped-def]
    x = model.x
    return Evaluation(jnp.sum((x - 1.0) ** 2), jnp.array([x[0] - 0.5]), jnp.zeros(0), {"x0": x[0]})


def test_nonfinite_abort_is_informative_and_keeps_last_model(tmp_path: Path) -> None:
    def exploding(model: _Vec, cont, key) -> Evaluation:  # type: ignore[no-untyped-def]
        x = model.x
        obj = jnp.where(x[0] > 0.3, jnp.nan, jnp.sum((x - 1.0) ** 2))  # diverge ao cruzar 0.3
        return Evaluation(obj, jnp.zeros(0), jnp.zeros(0), {"x0": x[0]})

    cfg = TrainerConfig(
        outer_iterations=5,
        inner_steps=50,
        learning_rate=0.05,
        verbose=False,
        checkpoint_dir=str(tmp_path),
    )
    with pytest.raises(NonFiniteError) as info:
        Trainer(exploding, _Vec(jnp.zeros(2)), cfg).run()
    err = info.value
    assert "não finito" in str(err) and "k=" in str(err)
    assert err.details["outer"] == 0 and err.details["inner"] >= 1
    assert bool(jnp.all(jnp.isfinite(err.last_finite_model.x)))
    assert float(err.last_finite_model.x[0]) <= 0.3 + 1e-12
    assert (tmp_path / "last_finite.eqx").exists()


def test_lost_adjoint_stops_the_run_and_names_the_gradient() -> None:
    """Estado aceito e adjunto fora da janela (DR-0005): a perda é finita, o gradiente não."""
    diag = jnp.linspace(1.0, 100.0, 8)  # o CG precisa de várias iterações; o adjunto só tem uma
    solver = SolverConfig(KrylovConfig("cg"), adjoint=KrylovConfig("cg", maxiter=1))

    def problem(model: _Vec, cont, key) -> Evaluation:  # type: ignore[no-untyped-def]
        u, _ = implicit_solve(lambda v, th: diag * v - th, jnp.zeros(8), model.x, solver)
        return Evaluation(jnp.sum((u - 1.0) ** 2), jnp.zeros(0), jnp.zeros(0), {"u0": u[0]})

    cfg = TrainerConfig(outer_iterations=1, inner_steps=2, learning_rate=0.05, verbose=False)
    with pytest.raises(NonFiniteError, match="gradiente") as info:
        Trainer(problem, _Vec(jnp.ones(8)), cfg).run()
    assert np.isfinite(info.value.details["loss"])
    assert not np.isfinite(info.value.details["grad_norm"])
    assert info.value.details["lost"] == "gradient"


def test_lost_state_is_told_from_a_lost_gradient() -> None:
    diag = jnp.linspace(1.0, 100.0, 8)
    solver = SolverConfig(KrylovConfig("cg", maxiter=1))

    def problem(model: _Vec, cont, key) -> Evaluation:  # type: ignore[no-untyped-def]
        u, _ = implicit_solve(lambda v, th: diag * v - th, jnp.zeros(8), model.x, solver)
        return Evaluation(jnp.sum((u - 1.0) ** 2), jnp.zeros(0), jnp.zeros(0), {"u0": u[0]})

    cfg = TrainerConfig(outer_iterations=1, inner_steps=2, learning_rate=0.05, verbose=False)
    with pytest.raises(NonFiniteError) as info:
        Trainer(problem, _Vec(jnp.ones(8)), cfg).run()
    assert info.value.details["lost"] == "state" and "u0" in info.value.details["non_finite"]


def test_checkpoint_roundtrip_and_resume(tmp_path: Path) -> None:
    cfg = TrainerConfig(outer_iterations=4, inner_steps=20, learning_rate=0.05, verbose=False)
    tr = Trainer(_quadratic, _Vec(jnp.zeros(2)), cfg)
    res = tr.run()
    tr.save_checkpoint(tmp_path, outer=4)
    fresh = Trainer(_quadratic, _Vec(jnp.zeros(2)), cfg)
    k = fresh.load_checkpoint(tmp_path)
    assert k == 4
    np.testing.assert_array_equal(fresh.model.x, res.model.x)
    np.testing.assert_array_equal(fresh.al_state.lam, res.al_state.lam)
    assert fresh.history["objective"] == res.history["objective"]
    # retomar após o fim não executa novos passos externos
    res2 = fresh.run()
    assert len(res2.history["outer"]) == len(res.history["outer"])


def test_no_recompilation_across_outer_iterations() -> None:
    """Guardrail §3.1: ε, p, λ, μ, τ mudam a cada laço externo sem recompilar o passo."""
    traces = []

    def counted(model: _Vec, cont, key) -> Evaluation:  # type: ignore[no-untyped-def]
        traces.append(1)  # efeito Python: executa só durante o *tracing*
        return _quadratic(model, cont, key)

    cfg = TrainerConfig(
        outer_iterations=6,
        inner_steps=5,
        learning_rate=0.01,
        verbose=False,
        continuation=ContinuationSchedule(0.4, 0.05, 0.5, 1.0, 4.0, 1.0),
    )
    tr = Trainer(counted, _Vec(jnp.zeros(2)), cfg)
    n0 = len(traces)  # traçado de eval_shape no construtor
    tr.run()
    # 1 traçado para o passo jitado + 1 para a avaliação jitada do laço externo
    assert len(traces) - n0 == 2
    assert len(set(tr.history["eps"])) > 1 and len(set(tr.history["penalty"])) > 1


def test_continuation_schedule() -> None:
    s = ContinuationSchedule(
        eps0=0.2, eps_min=0.02, eps_decay=0.5, p0=1.0, p_max=3.0, p_step=0.75, start=1
    )
    vals = [s.values(k) for k in range(8)]
    assert vals[0] == vals[1] == (0.2, 1.0)  # retenção até `start`
    eps = [v[0] for v in vals]
    pens = [v[1] for v in vals]
    assert all(a >= b for a, b in itertools.pairwise(eps)) and eps[-1] == 0.02
    assert all(a <= b for a, b in itertools.pairwise(pens)) and pens[-1] == 3.0
    assert s.is_final(7) and not s.is_final(2)
    assert ContinuationSchedule.constant(0.1, 3.0).values(10) == (0.1, 3.0)
    for bad in (
        dict(eps0=0.1, eps_min=0.2),
        dict(eps0=0.1, eps_min=0.05, eps_decay=0.0),
        dict(eps0=0.1, eps_min=0.05, p0=3.0, p_max=1.0),
    ):
        with pytest.raises(ValueError):
            ContinuationSchedule(**bad)  # type: ignore[arg-type]


def test_config_validation_and_scalar_objective() -> None:
    with pytest.raises(ValueError):
        TrainerConfig(outer_iterations=0)
    with pytest.raises(ValueError):
        TrainerConfig(learning_rate=float("nan"))

    def vector_obj(model: _Vec, cont, key) -> Evaluation:  # type: ignore[no-untyped-def]
        return Evaluation(model.x, jnp.zeros(0), jnp.zeros(0), {})

    with pytest.raises(ValueError, match="escalar"):
        Trainer(vector_obj, _Vec(jnp.zeros(2)), TrainerConfig(verbose=False))


def test_resume_completed_outer_after_interrupted_save(tmp_path: Path, monkeypatch) -> None:
    import argparse

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from common import run_with_checkpoints

    cfg = TrainerConfig(outer_iterations=4, inner_steps=5, verbose=False)
    model = _Vec(jnp.zeros(2))
    args = argparse.Namespace(resume_dir=tmp_path, seed=0)
    ref = Trainer(_quadratic, model, cfg).run()
    interrupted = Trainer(_quadratic, model, cfg)
    original_save = interrupted.save_checkpoint

    def interrupt(directory, outer):
        original_save(directory, outer)
        if outer == 2:
            raise OSError("interrupção simulada")

    monkeypatch.setattr(interrupted, "save_checkpoint", interrupt)
    with pytest.raises(OSError, match="interrupção simulada"):
        run_with_checkpoints(interrupted, args, {}, "quadratic")
    assert len(list(tmp_path.glob("*/cycle-*"))) == 1
    fresh = Trainer(_quadratic, model, cfg)
    result = run_with_checkpoints(fresh, args, {}, "quadratic")
    assert fresh.start_outer == 1
    np.testing.assert_array_equal(result.model.x, ref.model.x)
    assert result.history["objective"] == ref.history["objective"]
    assert result.history["outer"] == [0, 1, 2, 3]
