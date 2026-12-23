"""Solvers de Krylov *matrix-free* e diferenciação implícita (``physics/adjoint.py``)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tecton.physics.adjoint import (
    KrylovConfig,
    SolveInfo,
    SolverConfig,
    implicit_solve,
    krylov_solve,
    newton_krylov,
)

# Comparações com uma solução densa ou exata, mais apertadas que o padrão de 1e-8 (DR-0006)
TIGHT = 1e-10


def _spd(n: int, key: int, cond: float = 1e3) -> jax.Array:
    q, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(key), (n, n)))
    eig = jnp.logspace(0, jnp.log10(cond), n)
    return (q * eig) @ q.T


def _nonsym(n: int, key: int) -> jax.Array:
    a = jax.random.normal(jax.random.PRNGKey(key), (n, n)) / jnp.sqrt(n)
    return a + 4.0 * jnp.eye(n)


@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres"])
def test_krylov_solves_against_dense_reference(method: str) -> None:
    n = 60
    a = _spd(n, 0) if method == "cg" else _nonsym(n, 1)
    b = jax.random.normal(jax.random.PRNGKey(2), (n,))
    x, info = krylov_solve(lambda v: a @ v, b, KrylovConfig(method=method, restart=20, rtol=TIGHT))  # type: ignore[arg-type]
    np.testing.assert_allclose(x, jnp.linalg.solve(a, b), rtol=1e-8, atol=1e-9)
    assert bool(info.converged) and int(info.iterations) > 0
    assert float(info.residual_norm) <= TIGHT * float(jnp.linalg.norm(b)) * (1 + 1e-6)


@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres"])
def test_jacobi_preconditioning_reduces_iterations(method: str) -> None:
    n = 80
    d = jnp.logspace(0, 6, n)  # escala mal condicionada
    base = _spd(n, 3, cond=10.0) if method == "cg" else _nonsym(n, 4)
    a = jnp.sqrt(d)[:, None] * base * jnp.sqrt(d)[None, :]
    b = jnp.ones(n)
    cfg = KrylovConfig(method=method, maxiter=5000, restart=80)  # type: ignore[arg-type]
    _, plain = krylov_solve(lambda v: a @ v, b, cfg)
    x, pre = krylov_solve(lambda v: a @ v, b, cfg, diag_inv=1.0 / jnp.diag(a))
    assert bool(pre.converged)
    assert int(pre.iterations) < int(plain.iterations) or not bool(plain.converged)
    np.testing.assert_allclose(a @ x, b, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("method", ["cg", "bicgstab", "gmres"])
def test_zero_rhs_and_pytree_state(method: str) -> None:
    a = _spd(10, 5)
    tree_b = {"u": jnp.zeros(6), "v": jnp.zeros(4)}

    def op(t: dict) -> dict:  # type: ignore[type-arg]
        flat = jnp.concatenate([t["u"], t["v"]])
        y = a @ flat
        return {"u": y[:6], "v": y[6:]}

    x, info = krylov_solve(op, tree_b, KrylovConfig(method=method))  # type: ignore[arg-type]
    assert bool(info.converged) and int(info.iterations) == 0
    assert float(jnp.max(jnp.abs(x["u"]))) == 0.0
    b = {"u": jnp.arange(1.0, 7.0), "v": -jnp.ones(4)}
    x, info = krylov_solve(op, b, KrylovConfig(method=method, rtol=TIGHT))  # type: ignore[arg-type]
    np.testing.assert_allclose(
        jnp.concatenate([x["u"], x["v"]]),
        jnp.linalg.solve(a, jnp.concatenate([b["u"], b["v"]])),
        rtol=1e-8,
    )


def test_minres_symmetric_indefinite_saddle_point() -> None:
    """Ponto de sela [[A, Bᵀ], [B, 0]] (simétrico indefinido): MINRES com pré-condicionador SPD
    por blocos converge; CG detecta a indefinição."""
    n, m = 40, 12
    a = _spd(n, 20, cond=1e2)
    bmat = jax.random.normal(jax.random.PRNGKey(21), (m, n))
    k = jnp.block([[a, bmat.T], [bmat, jnp.zeros((m, m))]])
    rhs = jax.random.normal(jax.random.PRNGKey(22), (n + m,))
    schur = jnp.diag(bmat @ jnp.diag(1.0 / jnp.diag(a)) @ bmat.T)
    prec = jnp.concatenate([1.0 / jnp.diag(a), 1.0 / schur])
    x, info = krylov_solve(
        lambda v: k @ v, rhs, KrylovConfig("minres", rtol=TIGHT, maxiter=2000), diag_inv=prec
    )
    assert bool(info.converged)
    np.testing.assert_allclose(x, jnp.linalg.solve(k, rhs), rtol=1e-7, atol=1e-8)
    _, cg_info = krylov_solve(lambda v: k @ v, rhs, KrylovConfig("cg", maxiter=2000), diag_inv=prec)
    assert not bool(cg_info.converged)


def _complex_symmetric(n: int, key: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Partes real (simétrica indefinida) e imaginária (SPD) de A, e o par real de A."""
    real = _spd(n, key, cond=1e2) - 20.0 * jnp.eye(n)
    imaginary = 0.1 * _spd(n, key + 1, cond=10.0)
    return real, imaginary, jnp.block([[real, -imaginary], [imaginary, real]])


def test_cocr_complex_symmetric_indefinite() -> None:
    """Contra a solução densa, no sistema e no transposto (o do adjunto, com a matriz conjugada)."""
    n = 60
    real, _, pair = _complex_symmetric(n, 30)
    assert float(jnp.linalg.eigvalsh(real)[0]) < 0 < float(jnp.linalg.eigvalsh(real)[-1])
    b = jax.random.normal(jax.random.PRNGKey(32), (2, n))
    for matrix in (pair, pair.T):
        x, info = krylov_solve(
            lambda v, a=matrix: (a @ v.reshape(-1)).reshape(2, n),
            b,
            KrylovConfig("cocr", rtol=TIGHT),
        )
        assert bool(info.converged)
        np.testing.assert_allclose(
            x.reshape(-1), jnp.linalg.solve(matrix, b.reshape(-1)), rtol=1e-7, atol=1e-8
        )
        assert float(info.residual_norm) <= TIGHT * float(jnp.linalg.norm(b)) * (1 + 1e-6)


def test_cocr_preconditioned_pytree_and_zero_rhs() -> None:
    """Um pré-condicionador real nas duas partes, um estado com dois campos e lado direito nulo."""
    n = 40
    scale = jnp.logspace(0, 2, n)
    real, imaginary, _ = _complex_symmetric(n, 40)
    real = real + 21.0 * jnp.eye(n)  # definida positiva: a diagonal serve de pré-condicionador
    real, imaginary = (scale[:, None] * a * scale[None, :] for a in (real, imaginary))

    def op(t: dict) -> dict:  # type: ignore[type-arg]
        flat = jnp.concatenate((t["u"], t["v"]), axis=1)
        out = jnp.stack(
            (real @ flat[0] - imaginary @ flat[1], imaginary @ flat[0] + real @ flat[1])
        )
        return {"u": out[:, :25], "v": out[:, 25:]}

    def diagonal(t: dict) -> dict:  # type: ignore[type-arg]
        inverse = 1.0 / jnp.diag(real)
        return {"u": inverse[:25] * t["u"], "v": inverse[25:] * t["v"]}

    b = {"u": jnp.ones((2, 25)), "v": -jnp.ones((2, 15))}
    cfg = KrylovConfig("cocr", maxiter=5000)
    _, plain = krylov_solve(op, b, cfg)
    x, info = krylov_solve(op, b, cfg, diag_inv=diagonal)
    assert bool(info.converged)
    assert int(info.iterations) < int(plain.iterations) or not bool(plain.converged)
    for name, value in op(x).items():
        np.testing.assert_allclose(value, b[name], atol=1e-6)
    zero = {"u": jnp.zeros((2, 25)), "v": jnp.zeros((2, 15))}
    x, info = krylov_solve(op, zero, cfg)
    assert bool(info.converged) and int(info.iterations) == 0
    assert float(jnp.abs(x["u"]).max()) == 0.0


def test_cocr_breakdown_and_wrong_shape_are_reported() -> None:
    """Com A = I e b = (1, i), b^T A b = 0 sem conjugar: o método não anda e diz que não convergiu."""
    b = jnp.asarray([[1.0, 0.0], [0.0, 1.0]])
    _, info = krylov_solve(lambda v: v, b, KrylovConfig("cocr"))
    assert not bool(info.converged) and int(info.iterations) == 1
    with pytest.raises(ValueError, match="eixo 0"):
        krylov_solve(lambda v: v, jnp.ones(3), KrylovConfig("cocr"))


def test_maxiter_exhaustion_reports_failure() -> None:
    a = _spd(50, 6, cond=1e6)
    _, info = krylov_solve(lambda v: a @ v, jnp.ones(50), KrylovConfig(method="cg", maxiter=3))
    assert not bool(info.converged) and int(info.iterations) == 3


def test_cg_detects_indefinite_operator() -> None:
    a = jnp.diag(jnp.array([1.0, -1.0, 2.0]))
    _, info = krylov_solve(lambda v: a @ v, jnp.array([1.0, 1.0, 1.0]), KrylovConfig(method="cg"))
    assert not bool(info.converged)


def test_gmres_lucky_breakdown_exact_in_n_steps() -> None:
    a = _nonsym(7, 7)
    b = jnp.arange(1.0, 8.0)
    x, info = krylov_solve(lambda v: a @ v, b, KrylovConfig(method="gmres", restart=50, rtol=TIGHT))
    assert bool(info.converged) and int(info.iterations) <= 7
    np.testing.assert_allclose(a @ x, b, rtol=1e-9, atol=1e-10)


def test_float32_tolerance_default() -> None:
    a = _spd(30, 8, cond=1e2).astype(jnp.float32)
    b = jnp.ones(30, jnp.float32)
    x, info = krylov_solve(lambda v: a @ v, b, KrylovConfig(method="cg"))
    assert x.dtype == jnp.float32 and bool(info.converged)
    assert float(info.residual_norm) <= 1e-5 * float(jnp.linalg.norm(b)) * 1.01


def test_default_tolerances() -> None:
    """DR-0006: 1e-8 no Krylov e 1e-7 na janela em precisão dupla; a simples não mudou."""
    double, single = np.dtype(np.float64), np.dtype(np.float32)
    assert KrylovConfig().tolerances(double) == (1e-8, 0.0)
    assert SolverConfig().newton_tolerances(double) == (1e-7, 0.0)
    assert KrylovConfig().tolerances(single) == (1e-5, 0.0)
    assert SolverConfig().newton_tolerances(single) == (1e-4, 0.0)
    a = _spd(30, 8, cond=1e2)
    b = jnp.ones(30)
    _, info = krylov_solve(lambda v: a @ v, b, KrylovConfig(method="cg"))
    assert bool(info.converged)
    assert float(info.residual_norm) <= 1e-8 * float(jnp.linalg.norm(b)) * (1 + 1e-6)
    _, tight = krylov_solve(lambda v: a @ v, b, KrylovConfig(method="cg", rtol=TIGHT))
    assert int(info.iterations) < int(tight.iterations)  # o padrão para antes


# --------------------------------------------------------------------------- #
# Diferenciação implícita
# --------------------------------------------------------------------------- #
def test_implicit_linear_gradient_matches_dense_formula() -> None:
    """R(u, θ) = A(θ)u − b(θ): dJ/dθ pelo adjunto = derivada analítica densa."""
    n = 12
    base = _spd(n, 9, cond=50.0)
    c = jax.random.normal(jax.random.PRNGKey(10), (n,))

    def a_of(theta: jax.Array) -> jax.Array:
        return base + jnp.diag(jnp.exp(theta))

    def objective_dense(theta: jax.Array) -> jax.Array:
        return jnp.dot(c, jnp.linalg.solve(a_of(theta), jnp.sin(theta)))

    def objective_implicit(theta: jax.Array) -> jax.Array:
        def res(u: jax.Array, th: jax.Array) -> jax.Array:
            return a_of(th) @ u - jnp.sin(th)

        u, _ = implicit_solve(
            res, jnp.zeros(n), theta, SolverConfig(KrylovConfig("cg", rtol=TIGHT))
        )
        return jnp.dot(c, u)

    theta = jnp.linspace(-1.0, 1.0, n)
    np.testing.assert_allclose(objective_implicit(theta), objective_dense(theta), rtol=1e-9)
    np.testing.assert_allclose(
        jax.grad(objective_implicit)(theta), jax.grad(objective_dense)(theta), rtol=1e-7
    )
    np.testing.assert_allclose(
        jax.jit(jax.grad(objective_implicit))(theta), jax.grad(objective_dense)(theta), rtol=1e-7
    )


def test_implicit_nonlinear_newton_and_closure_capture() -> None:
    """u³ + u = θ·s (s capturado por closure e diferenciado): du/dθ = s/(3u²+1)."""

    def solve(theta: jax.Array, s: jax.Array) -> jax.Array:
        def res(u: jax.Array, th: jax.Array) -> jax.Array:
            return u**3 + u - th * s  # `s` vem da closure (tracer externo)

        cfg = SolverConfig(KrylovConfig("gmres", rtol=TIGHT), linear=False, newton_rtol=1e-9)
        u, _info = implicit_solve(res, jnp.zeros_like(theta), theta, cfg)
        return u

    theta = jnp.array([0.3, -2.0, 5.0])
    s = jnp.array([1.0, 0.5, 2.0])
    u = solve(theta, s)
    np.testing.assert_allclose(u**3 + u, theta * s, rtol=1e-9)
    jac = jax.jacrev(solve)(theta, s)
    np.testing.assert_allclose(jnp.diag(jac), s / (3 * u**2 + 1), rtol=1e-8)
    ds = jax.grad(lambda s_: jnp.sum(solve(theta, s_)))(s)  # cotangente da closure
    np.testing.assert_allclose(ds, theta / (3 * u**2 + 1), rtol=1e-8)


def test_nonconvergence_poisons_with_nan_and_info() -> None:
    a = _spd(40, 11, cond=1e6)

    def res(u: jax.Array, th: jax.Array) -> jax.Array:
        return a @ u - th

    cfg = SolverConfig(KrylovConfig("cg", maxiter=2))
    u, info = implicit_solve(res, jnp.zeros(40), jnp.ones(40), cfg)
    assert not bool(info.converged) and bool(jnp.all(jnp.isnan(u)))
    u2, info2 = implicit_solve(
        res,
        jnp.zeros(40),
        jnp.ones(40),
        SolverConfig(KrylovConfig("cg", maxiter=2), on_failure="ignore"),
    )
    assert not bool(info2.converged) and bool(jnp.all(jnp.isfinite(u2)))


def test_newton_krylov_reports_iterations() -> None:
    def res(u: jax.Array) -> jax.Array:
        return jnp.tanh(u) + 0.1 * u - 0.5

    cfg = SolverConfig(KrylovConfig("gmres", rtol=TIGHT), linear=False, newton_rtol=1e-9)
    u, info = newton_krylov(res, jnp.zeros(5), cfg)
    assert bool(info.converged) and int(info.newton_iterations) >= 2
    np.testing.assert_allclose(res(u), 0.0, atol=1e-12)


# --------------------------------------------------------------------------- #
# Regras de aceitação (DR-0005)
# --------------------------------------------------------------------------- #
def _linear_objective(a: jax.Array, c: jax.Array, solver: SolverConfig):  # type: ignore[no-untyped-def]
    """J(θ) = c·u com A u = θ; o gradiente exato é A⁻¹c (A simétrica)."""

    def objective(theta: jax.Array) -> jax.Array:
        u, _ = implicit_solve(lambda v, th: a @ v - th, jnp.zeros_like(theta), theta, solver)
        return jnp.dot(c, u)

    return objective


def test_adjoint_within_the_window_is_accepted() -> None:
    """O adjunto para entre o alvo e a janela: o gradiente é aceito, como o estado já era.

    Com ``rtol=0`` o Krylov nunca se declara convergido e para no piso de arredondamento."""
    n = 40
    a = _spd(n, 12)
    c = jax.random.normal(jax.random.PRNGKey(13), (n,))
    stalled = KrylovConfig("cg", rtol=0.0, maxiter=400)
    _, info = krylov_solve(lambda v: a @ v, -c, stalled)
    relative = float(info.residual_norm) / float(jnp.linalg.norm(c))
    assert not bool(info.converged) and 0.0 < relative < 1e-9  # é o caso que se quer testar
    solver = SolverConfig(KrylovConfig("cg"), adjoint=stalled)
    grad = jax.grad(_linear_objective(a, c, solver))(jnp.ones(n))
    tight = jax.grad(_linear_objective(a, c, SolverConfig(KrylovConfig("cg", rtol=1e-12))))(
        jnp.ones(n)
    )
    np.testing.assert_allclose(grad, jnp.linalg.solve(a, c), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(grad, tight, rtol=1e-8, atol=1e-9)


def test_adjoint_beyond_the_window_is_lost_and_reported(capsys: pytest.CaptureFixture[str]) -> None:
    """Fora da janela o gradiente é NaN, e o aviso separa adjunto perdido de estado perdido."""
    n = 40
    a = _spd(n, 12)
    c = jax.random.normal(jax.random.PRNGKey(13), (n,))
    short = KrylovConfig("cg", maxiter=3)
    value, grad = jax.value_and_grad(
        _linear_objective(a, c, SolverConfig(KrylovConfig("cg"), adjoint=short))
    )(jnp.ones(n))
    jax.effects_barrier()
    assert bool(jnp.isfinite(value)) and bool(jnp.all(jnp.isnan(grad)))
    out = capsys.readouterr().out
    assert "[adjunto]" in out and "3 iterações" in out

    value, grad = jax.value_and_grad(_linear_objective(a, c, SolverConfig(short)))(jnp.ones(n))
    jax.effects_barrier()
    assert bool(jnp.isnan(value)) and bool(jnp.all(jnp.isnan(grad)))
    out = capsys.readouterr().out
    assert "[adjunto]" not in out and "[solve direto]" in out  # o estado é que se perdeu


def test_each_lost_solve_is_reported_with_its_origin(capsys: pytest.CaptureFixture[str]) -> None:
    """Newton, ponto fixo entre módulos e adjunto acoplado têm avisos próprios (DR-0005, §9.3)."""
    cfg = SolverConfig(KrylovConfig("gmres"), linear=False, newton_maxiter=5)
    u, info = implicit_solve(lambda v, p: v**2 + p, jnp.array([0.7]), jnp.ones(1), cfg)
    jax.effects_barrier()
    assert not bool(info.converged) and bool(jnp.isnan(u[0]))
    out = capsys.readouterr().out
    assert "[Newton]" in out and "5 passos" in out and "[solve direto]" not in out

    a, b = _spd(40, 14), jnp.ones(40)

    def objective(p: jax.Array, converged: bool) -> jax.Array:
        def forward(u0: jax.Array, prm: jax.Array) -> tuple[jax.Array, SolveInfo]:
            x = jnp.linalg.solve(a, prm)
            count = jnp.asarray(7, jnp.int32)
            return x, SolveInfo(count, count, jnp.linalg.norm(a @ x - prm), jnp.asarray(converged))

        short = SolverConfig(KrylovConfig("cg", maxiter=2), linear=False)
        x, _ = implicit_solve(lambda v, prm: a @ v - prm, jnp.zeros(40), p, short, forward=forward)
        return jnp.sum(x**2)

    assert bool(jnp.isnan(objective(b, False)))
    jax.effects_barrier()
    out = capsys.readouterr().out
    assert "[acoplamento]" in out and "7 varreduras" in out

    value, grad = jax.value_and_grad(objective)(b, True)
    jax.effects_barrier()
    assert bool(jnp.isfinite(value)) and bool(jnp.all(jnp.isnan(grad)))
    out = capsys.readouterr().out
    assert "[adjunto acoplado]" in out and "[acoplamento]" not in out


def test_zero_and_tiny_right_hand_sides() -> None:
    """Regra relativa com referência nula ou minúscula (DR-0005, §9.2): os solves lineares, direto
    e adjunto, não têm problema, porque a solução acompanha o lado direito."""
    a = _spd(20, 15)
    c = jnp.arange(1.0, 21.0)

    def solve(p: jax.Array) -> tuple[jax.Array, SolveInfo]:
        return implicit_solve(lambda v, prm: a @ v - prm, jnp.zeros(20), p, SolverConfig())

    u, info = solve(jnp.zeros(20))
    assert bool(info.converged) and int(info.krylov_iterations) == 0
    np.testing.assert_array_equal(u, jnp.zeros(20))
    grad = jax.grad(lambda p: jnp.sum(solve(p)[0] ** 2))(
        jnp.zeros(20)
    )  # adjunto com lado direito 0
    np.testing.assert_array_equal(grad, jnp.zeros(20))

    tiny, info = solve(1e-40 * c)
    assert bool(info.converged)
    np.testing.assert_allclose(tiny * 1e40, solve(c)[0], rtol=1e-6)


def test_newton_reference_that_already_solves_the_problem() -> None:
    """O caso que uma tolerância absoluta resolveria: a referência só tem arredondamento, o alvo
    fica abaixo dele e um estado correto é recusado, com aviso; nunca é aceito um estado errado."""
    s = jax.random.normal(jax.random.PRNGKey(16), (50,))

    def res(u: jax.Array) -> jax.Array:
        return u**3 + u - s

    exact = jnp.zeros(50)
    for _ in range(60):
        exact = exact - res(exact) / (3.0 * exact**2 + 1.0)
    floor = float(jnp.linalg.norm(res(exact)))
    assert 0.0 < floor < 1e-14  # a referência é só arredondamento

    relative = SolverConfig(KrylovConfig("gmres", rtol=TIGHT), linear=False)
    _, info = newton_krylov(res, exact, relative)
    assert not bool(info.converged)
    absolute = SolverConfig(KrylovConfig("gmres", rtol=TIGHT), linear=False, newton_atol=1e-12)
    again, info = newton_krylov(res, exact, absolute)
    assert bool(info.converged) and int(info.newton_iterations) == 0
    np.testing.assert_array_equal(again, exact)


def test_newton_target_is_measured_against_the_reference_state() -> None:
    """Partir da solução, ou de perto dela, não torna a exigência inalcançável (DR-0005, F)."""
    s = jnp.array([0.3, -2.0, 5.0])

    def res(u: jax.Array) -> jax.Array:
        return u**3 + u - s

    cfg = SolverConfig(KrylovConfig("gmres", rtol=TIGHT), linear=False, newton_rtol=1e-9)
    rest = jnp.zeros(3)
    u, cold = newton_krylov(res, rest, cfg)
    same, info = newton_krylov(res, rest, cfg, u_ref=rest)
    np.testing.assert_array_equal(same, u)  # um solve isolado não muda
    assert bool(cold.converged) and int(info.newton_iterations) == int(cold.newton_iterations)

    again, info = newton_krylov(res, u, cfg, u_ref=rest)
    assert bool(info.converged) and int(info.newton_iterations) == 0
    np.testing.assert_array_equal(again, u)

    near, info = newton_krylov(res, u * (1.0 + 1e-5), cfg, u_ref=rest)
    assert bool(info.converged) and int(info.newton_iterations) >= 1
    np.testing.assert_allclose(near, u, rtol=1e-7)


def test_newton_without_a_solution_is_reported_with_a_reference_state() -> None:
    """u² + 1 = 0 não tem raiz real: a referência fixa não transforma falha em sucesso."""
    cfg = SolverConfig(KrylovConfig("gmres"), linear=False)
    _, info = newton_krylov(lambda u: u**2 + 1.0, jnp.array([0.7]), cfg, u_ref=jnp.zeros(1))
    assert not bool(info.converged)


def test_adjoint_memory_is_independent_of_solver_iterations() -> None:
    """Guardrail §3.2: memória O(1) em relação às iterações (nada é desenrolado).

    Compara o tamanho temporário do executável XLA do gradiente para ``maxiter`` 10× maior;
    um solver diferenciado por desenrolamento guardaria um estado por iteração.
    """
    n = 4096
    diag = jnp.linspace(1.0, 2.0, n)

    def grad_fn(maxiter: int):  # type: ignore[no-untyped-def]
        def loss(theta: jax.Array) -> jax.Array:
            def res(u: jax.Array, th: jax.Array) -> jax.Array:
                lap = 2 * u - jnp.roll(u, 1) - jnp.roll(u, -1)
                return diag * u + 0.1 * lap - th

            u, _ = implicit_solve(
                res, jnp.zeros(n), theta, SolverConfig(KrylovConfig("cg", maxiter=maxiter))
            )
            return jnp.sum(u**2)

        return jax.jit(jax.grad(loss)).lower(jnp.ones(n)).compile()

    small, large = grad_fn(100), grad_fn(1000)
    mem_small = small.memory_analysis()
    mem_large = large.memory_analysis()
    if mem_small is None or mem_large is None:
        pytest.skip("memory_analysis indisponível neste backend")
    assert mem_large.temp_size_in_bytes == mem_small.temp_size_in_bytes
    assert mem_large.temp_size_in_bytes < 64 * n * 8  # nenhuma estrutura O(n·maxiter) ou O(n²)


def test_cg_reaches_true_residual_after_recursive_residual_drifts() -> None:
    """Sistema diagonal SPD em precisão simples, com tolerância próxima ao piso numérico."""
    diag = jnp.geomspace(jnp.float32(1), jnp.float32(1000), 32)
    b = jnp.ones_like(diag)
    cfg = KrylovConfig("cg", rtol=2e-7, maxiter=300)
    x, info = krylov_solve(lambda v: diag * v, b, cfg)
    assert bool(info.converged) and int(info.iterations) <= cfg.maxiter
    assert float(jnp.linalg.norm(b - diag * x)) <= 2e-7 * float(jnp.linalg.norm(b))
