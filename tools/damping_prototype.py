"""Damping prototype for the measurement of DR-0009. NumPy and SciPy only.

A measuring instrument, not part of the engine: it assembles matrices, which the engine does not do. It
answers, before anything is decided or implemented:

1. Where does damping change the response, and by how much?
2. How far apart are the two usual laws, viscous and constant loss factor?
3. How much of the energy is lost in the leftover material instead of in the part?
4. What does one damped solve cost, with each way of solving it?
5. Is the reduced response, with its error bound, still good?
6. Is the gradient right at a resonance?

The system is (K - w^2 M + i w C) u = f, with u complex: its modulus is the amplitude and its angle the
delay behind the force. Units as in ``vibration_prototype.py``.

Usage::

    python tools/damping_prototype.py --out measurement
"""

from __future__ import annotations

import argparse
import math
import platform
from collections.abc import Callable
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse.linalg as spla
from mg_prototype import build_hierarchy, v_cycle
from vibration_prototype import CUT, E_MIN, LAWS, Problem, frame_design, void_fraction

Operator = Callable[[np.ndarray], np.ndarray]
LAW = LAWS["SIMP, mass cut below 0.1"]
DESIGNS = {"braced": False, "triangle": True}
RTOL = 1e-8


def tip_load(p: Problem) -> np.ndarray:
    """Unit force on the last node of the middle line that touches solid: never on leftover material."""
    middle = tuple(n // 2 for n in p.rho.shape[1:])
    last = int(np.flatnonzero(p.rho[(slice(None), *middle)] > 0.5)[-1])
    load = np.zeros(p.free.shape)
    load[(last + 1, *middle, 1)] = -1.0
    return load.reshape(-1)[p.free.reshape(-1)]


def rayleigh(first: float, second: float, ratio: float) -> tuple[float, float]:
    """(alpha, beta) of C = alpha M + beta K with the damping ratio ``ratio`` at two frequencies."""
    return 2 * ratio * first * second / (first + second), 2 * ratio / (first + second)


def closed_tube(n: int) -> Problem:
    """A square tube with walls one cell thick, closed at every width, 3 x 1 x 1."""
    x = np.indices((3 * n, n, n))
    solid = (3 * n - 1 - x[0]) % n < 1
    for axis in (1, 2):
        solid |= (x[axis] < 1) | (x[axis] >= n - 1)
    solid |= (x[0] >= 3 * n - 2) & (abs(x[1] - n / 2 + 0.5) < 1.5) & (abs(x[2] - n / 2 + 0.5) < 1.5)
    return Problem(np.where(solid, 1.0, 0.01), (1.0 / n,) * 3, LAW)


def problem(n: int, stiff: bool, haze: float = 0.0) -> Problem:
    return Problem(frame_design(n, 1.0, haze, stiff), (1.0 / n,) * 2, LAW)


# --------------------------------------------------------------------------- #
# Iterative solvers. Each returns the iterations and the applications of (K, M) to a pair of real vectors.
# --------------------------------------------------------------------------- #
def cocr(op: Operator, b: np.ndarray, pre: Operator, maxiter: int = 3000) -> tuple[int | None, int]:
    """Conjugate residuals with products that are not conjugated: for a complex symmetric matrix."""
    r, z = b.astype(complex), pre(b.astype(complex))
    d, az = z.copy(), op(z)
    ad, rho = az.copy(), z @ az
    for k in range(1, maxiter + 1):
        mad = pre(ad)
        a = rho / (ad @ mad)
        r, z = r - a * ad, z - a * mad
        if np.linalg.norm(r) <= RTOL * np.linalg.norm(b):
            return k, k + 1
        az = op(z)
        new = z @ az
        d, ad, rho = z + new / rho * d, az + new / rho * ad, new
    return None, maxiter


def gmres(op: Operator, b: np.ndarray, pre: Operator, restart: int = 50, maxiter: int = 3000
          ) -> tuple[int | None, int]:
    """Preconditioned on the right, restarted, as in the engine."""
    x, total = np.zeros_like(b), 0
    target = RTOL * np.linalg.norm(b)
    while total < maxiter:
        r = b - op(x)
        beta = np.linalg.norm(r)
        if beta <= target * (1 + 1e-6):
            return total, total
        q, h = [r / beta], np.zeros((restart + 1, restart))
        for j in range(restart):
            w = op(pre(q[j]))
            for _ in range(2):
                for i, v in enumerate(q):
                    s = v @ w
                    h[i, j] += s
                    w = w - s * v
            h[j + 1, j] = np.linalg.norm(w)
            q.append(w / h[j + 1, j])
            total += 1
            rhs = np.eye(j + 2)[0] * beta
            y, *_ = np.linalg.lstsq(h[: j + 2, : j + 1], rhs, rcond=None)
            if np.linalg.norm(rhs - h[: j + 2, : j + 1] @ y) <= target:
                break
        x = x + pre(np.column_stack(q[: len(y)]) @ y)
    return None, maxiter


def bicgstab(op: Operator, b: np.ndarray, pre: Operator, maxiter: int = 1500) -> tuple[int | None, int]:
    r = b.copy()
    r0, d, rho = r.copy(), r.copy(), r @ r
    for k in range(1, maxiter + 1):
        dh = pre(d)
        v = op(dh)
        if r0 @ v == 0 or not np.isfinite(rho):  # breakdown: the method cannot go on
            return None, 2 * k
        a = rho / (r0 @ v)
        s = r - a * v
        sh = pre(s)
        t = op(sh)
        w = (t @ s) / (t @ t)
        r = s - w * t
        if np.linalg.norm(r) <= RTOL * np.linalg.norm(b):
            return k, 2 * k
        new = r0 @ r
        d, rho = r + new / rho * a / w * (d - w * v), new
    return None, 2 * maxiter


def minres(op: Operator, b: np.ndarray, pre: Operator, maxiter: int = 3000) -> tuple[int | None, int]:
    """Preconditioned MINRES (Lanczos and Givens rotations), stopped on the true residual."""
    n, target = len(b), RTOL * np.linalg.norm(b)
    v0, v1, z1 = np.zeros(n), b.copy(), pre(b)
    g1, g0 = math.sqrt(z1 @ v1), 1.0
    eta, s0, s1, c0, c1 = g1, 0.0, 0.0, 1.0, 1.0
    w0, w1, x, ax = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    aw0, aw1 = np.zeros(n), np.zeros(n)
    for k in range(1, maxiter + 1):
        z1 = z1 / g1
        az = op(z1)
        delta = az @ z1
        v2 = az - (delta / g1) * v1 - (g1 / g0) * v0
        z2 = pre(v2)
        g2 = math.sqrt(max(z2 @ v2, 0.0))
        a0 = c1 * delta - c0 * s1 * g1
        a1 = math.hypot(a0, g2)
        a2, a3 = s1 * delta + c0 * c1 * g1, s0 * g1
        c2, s2 = a0 / a1, g2 / a1
        w2, aw2 = (z1 - a3 * w0 - a2 * w1) / a1, (az - a3 * aw0 - a2 * aw1) / a1
        x, ax = x + c2 * eta * w2, ax + c2 * eta * aw2
        if np.linalg.norm(b - ax) <= target:
            return k, k
        eta = -s2 * eta
        v0, v1, z1, g0, g1 = v1, v2, z2, g1, g2
        w0, w1, aw0, aw1 = w1, w2, aw1, aw2
        s0, s1, c0, c1 = s1, s2, c1, c2
    return None, maxiter


# --------------------------------------------------------------------------- #
# The measurements
# --------------------------------------------------------------------------- #
def solve(p: Problem, square: float, b: np.ndarray, imaginary: np.ndarray) -> np.ndarray:
    return spla.spsolve((p.k - square * p.m + 1j * imaginary).tocsc(), b.astype(complex))


def where_it_matters(n: int) -> list[str]:
    p = problem(n, False)
    b, lam = tip_load(p), p.lowest(5)[0]
    w = np.sqrt(lam)
    lines = [
        "## 1. Where damping changes the response",
        "",
        f"Braced structure, {2 * n} x {n} cells, force at the tip, amplitude at the force. Viscous damping with the",
        "same ratio at the first and the fourth frequency. Frequency over the first; the undamped amplitude",
        "divided by the static one; and the damped amplitude over the undamped one.",
        "",
        "| Frequency over the first | Undamped over static | Ratio 0.5 % | Ratio 2 % | Ratio 5 % |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    static = abs(b @ spla.spsolve(p.k, b))
    for r in (0.5, 0.8, 0.9, 0.95, 0.99, 1.0, 1.01, 1.05, 1.1, 1.3):
        square = (r * w[0]) ** 2
        plain = abs(b @ spla.spsolve((p.k - square * p.m).tocsc(), b)) if r != 1.0 else math.inf
        cells = []
        for ratio in (0.005, 0.02, 0.05):
            alpha, beta = rayleigh(w[0], w[3], ratio)
            u = solve(p, square, b, r * w[0] * (alpha * p.m + beta * p.k))
            size = abs(b @ u)
            cells.append(f"{size / plain:.4f}" if r != 1.0 else f"{size / static:.1f} times static")
        lines.append(f"| {r:g} | {plain / static:.2f} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def two_laws(n: int) -> list[str]:
    p = problem(n, False)
    lam = p.lowest(8)[0]
    w, b = np.sqrt(lam), tip_load(p)
    ratio = 0.02
    alpha, beta = rayleigh(w[0], w[3], ratio)
    lines = [
        "## 2. Viscous damping against a constant loss factor",
        "",
        f"Same structure. Viscous: C = alpha M + beta K with ratio {ratio:g} at modes 1 and 4.",
        f"Loss factor {2 * ratio:g}: the stiffness multiplied by (1 + i eta), which is ratio eta/2 for every mode.",
        "Last column: amplitude at the force, at each resonance, viscous over loss factor.",
        "",
        "| Mode | Frequency over the first | Ratio, viscous | Ratio, loss factor | Amplitudes compared |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for i in range(8):
        viscous = alpha / (2 * w[i]) + beta * w[i] / 2
        a = abs(b @ solve(p, lam[i], b, w[i] * (alpha * p.m + beta * p.k)))
        s = abs(b @ solve(p, lam[i], b, 2 * ratio * p.k))
        lines.append(f"| {i + 1} | {w[i] / w[0]:.2f} | {viscous:.4f} | {ratio:.4f} | {a / s:.2f} |")
    gap = max(
        abs(abs(b @ solve(p, s, b, math.sqrt(s) * (alpha * p.m + beta * p.k)))
            / abs(b @ solve(p, s, b, 2 * ratio * p.k)) - 1)
        for s in (np.linspace(0.05, 0.85, 17) * w[0]) ** 2
    )
    return [*lines, "", f"Up to 0.85 of the first frequency the two amplitudes differ by {gap:.1e} at most.", ""]


def loss_in_the_void(n: int) -> list[str]:
    lines = [
        "## 3. Energy lost in the leftover material",
        "",
        f"Share of the energy dissipated in cells below density {CUT:g}, at the first resonance and at 0.7 of it,",
        f"{2 * n} x {n} cells, ratio 0.02. \"Haze\" is a uniform background density. The force is on solid.",
        "In bold: the first mode itself lives in the leftover, which the modal assessment of the engine reports.",
        "",
        "| Structure | Haze | Viscous, 0.7 | Viscous, resonance | Loss factor, 0.7 | Loss factor, resonance |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stiff in DESIGNS.items():
        for haze in (0.0, 0.02, 0.05):
            p = problem(n, stiff, haze)
            lam, x = p.lowest(4)
            w, b = np.sqrt(lam), tip_load(p)
            false = void_fraction(p, x[:, 0]) > 0.5
            alpha, beta = rayleigh(w[0], w[3], 0.02)
            cells = []
            for viscous in (True, False):
                for r in (0.7, 1.0):
                    at = r * w[0]
                    ck, cm = (at * beta, at * alpha) if viscous else (0.04, 0.0)
                    u = solve(p, at**2, b, ck * p.k + cm * p.m)
                    lost = np.zeros(p.rho.shape)
                    for part in (u.real, u.imag):
                        strain, kinetic = p.energies(part)
                        lost += ck * p.k_cells * strain + cm * p.m_cells * kinetic
                    cells.append(f"{lost[p.rho < CUT].sum() / lost.sum():.3f}")
            label = f"**{name}**" if false else name
            lines.append(f"| {label} | {haze:g} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def cost(problems: list[Problem]) -> list[str]:
    lines = [
        "## 4. Cost of one damped solve",
        "",
        "Braced structure in 2D and a closed tube in 3D, viscous damping,",
        f"relative residual {RTOL:g}, multigrid cycle of K on the real and on the",
        "imaginary part. Iterations; in parentheses, applications of K and M to a pair of real vectors.",
        "The undamped column is one real vector per application: half the work.",
        "",
        "- MINRES: the real pair written as a symmetric matrix, [[A, -B], [-B, -A]];",
        "- GMRES (restart 50) and BiCGSTAB: the real pair as [[A, -B], [B, A]], not symmetric;",
        "- COCR: complex arithmetic, short recurrence; not in the engine.",
        "",
        "| Cells | Frequency over the first | Ratio | Undamped, MINRES | MINRES | GMRES | BiCGSTAB | COCR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in problems:
        size = " x ".join(map(str, p.rho.shape))
        b, w = tip_load(p), np.sqrt(p.lowest(4)[0])
        levels, m = build_hierarchy(p.k_cells, p.ke, p.free, "B"), len(b)

        def cycle(r: np.ndarray, levels: list = levels) -> np.ndarray:
            return v_cycle(levels, r, 1)

        def pair(r: np.ndarray, cycle: Operator = cycle, m: int = m) -> np.ndarray:
            return np.concatenate([cycle(r[:m]), cycle(r[m:])])

        def both(r: np.ndarray, cycle: Operator = cycle) -> np.ndarray:
            return cycle(r.real) + 1j * cycle(r.imag)

        for r in (0.7, 1.0, 1.05, 2.0):
            at = r * w[0]
            a = (p.k - at**2 * p.m).tocsr()
            plain = minres(lambda v, a=a: a @ v, b, cycle)[0] if r != 1.0 else None
            for ratio in (0.001, 0.02, 0.1):
                alpha, beta = rayleigh(w[0], w[3], ratio)
                c = (at * (alpha * p.m + beta * p.k)).tocsr()

                def symmetric(v: np.ndarray, a=a, c=c, m: int = m) -> np.ndarray:  # type: ignore[no-untyped-def]
                    return np.concatenate([a @ v[:m] - c @ v[m:], -(c @ v[:m]) - a @ v[m:]])

                def plainly(v: np.ndarray, a=a, c=c, m: int = m) -> np.ndarray:  # type: ignore[no-untyped-def]
                    return np.concatenate([a @ v[:m] - c @ v[m:], c @ v[:m] + a @ v[m:]])

                force = np.concatenate([b, np.zeros(m)])
                results = [
                    minres(symmetric, force, pair),
                    gmres(plainly, force, pair),
                    bicgstab(plainly, force, pair),
                    cocr(lambda v, a=a, c=c: a @ v + 1j * (c @ v), b, both),
                ]
                cells = [f"{k} ({t})" if k is not None else "lost" for k, t in results]
                lines.append(
                    f"| {size} | {r:g} | {ratio:g} | {plain if plain is not None else 'singular'} | "
                    + " | ".join(cells) + " |"
                )
                print(lines[-1], flush=True)
    return [*lines, ""]


def reduced(n: int) -> list[str]:
    lines = [
        "## 5. The reduced response with damping",
        "",
        f"Four modes and the static state, {2 * n} x {n} cells, ratio 0.02. Error in the energy norm against a direct",
        "solve, relative to the reduced response, and the bound of DR-0009, section 4.5.",
        "",
        "| Structure | Law | Frequency over the first | Error | Bound |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    worst = 0.0
    for name, stiff in DESIGNS.items():
        p = problem(n, stiff)
        lam, x = p.lowest(5)
        w, b = np.sqrt(lam), tip_load(p)
        x = x[:, :4] / np.sqrt(np.einsum("ij,ij->j", x[:, :4], p.k @ x[:, :4]))
        lu = spla.splu(p.k)
        s = lu.solve(b)
        s = s - x @ (x.T @ b)
        s = s / math.sqrt(s @ (p.k @ s))
        v = np.column_stack([x, s])
        theta, q = np.linalg.eigh(v.T @ (p.m @ v))
        rest = lu.solve(p.m @ s)
        rest = rest - v @ (v.T @ (p.k @ rest))
        gamma = math.sqrt(rest @ (p.k @ rest))
        alpha, beta = rayleigh(w[0], w[3], 0.02)
        for law, viscous in (("viscous", True), ("loss factor", False)):
            for r in (0.0, 0.7, 1.0, 1.3, float(w[1] / w[0]), 0.98 * float(w[4] / w[0])):
                at = r * w[0]
                ck, cm = (at * beta, at * alpha) if viscous else (0.04, 0.0)
                # in the basis: (1 + i ck) - (w^2 - i cm) theta, one division per vector
                weight = at**2 - 1j * cm
                a = q @ ((q.T @ (v.T @ b)) / ((1 + 1j * ck) - weight * theta))
                u = v @ a
                exact = solve(p, at**2, b, ck * p.k + cm * p.m)
                gap = u - exact
                size = math.sqrt(np.vdot(u, p.k @ u).real)
                error = math.sqrt(np.vdot(gap, p.k @ gap).real) / size
                # smallest |1 + i ck - weight mu| for mu between 0 and the first mode left out
                mu = np.linspace(0.0, 1 / lam[4], 2001)
                bound = abs(weight * a[-1]) * gamma / np.abs(1 + 1j * ck - weight * mu).min() / size
                worst = max(worst, error / bound if bound > 1e-9 else 0.0)
                lines.append(f"| {name} | {law} | {r:.2f} | {error:.1e} | {bound:.1e} |")
    return [*lines, "", f"Largest error over bound: {worst:.3f}.", ""]


def gradient(n: int) -> list[str]:
    lines = [
        "## 6. The gradient at a resonance",
        "",
        f"Squared amplitude at the force, |f.u|^2, braced structure, {2 * n} x {n} cells. One adjoint solve with",
        "the same matrix, against central finite differences (step 1e-5) in 10 cells of density above 0.3.",
        "",
        "| Law | Ratio | Frequency over the first | Largest relative difference |",
        "| :--- | ---: | ---: | ---: |",
    ]
    base = problem(n, False)
    w, b = np.sqrt(base.lowest(4)[0]), tip_load(base)
    cells = np.argwhere(base.rho > 0.3)
    cells = cells[np.random.default_rng(3).choice(len(cells), 10, replace=False)]
    for law, viscous in (("viscous", True), ("loss factor", False)):
        for ratio in (0.001, 0.02):
            alpha, beta = rayleigh(w[0], w[3], ratio)
            for r in (0.7, 1.0, 1.3):
                at = r * w[0]
                ck, cm = (at * beta, at * alpha) if viscous else (2 * ratio, 0.0)

                def value(p: Problem, at=at, ck=ck, cm=cm) -> tuple[float, np.ndarray]:  # type: ignore[no-untyped-def]
                    u = solve(p, at**2, b, ck * p.k + cm * p.m)
                    return abs(b @ u) ** 2, u

                u = value(base)[1]
                # d|g|^2 = 2 Re(conj(g) dg), dg = -u^T dA u because A is symmetric and the load is b
                ue = base.element_dofs(u.real) + 1j * base.element_dofs(u.imag)
                strain = np.einsum("...i,ij,...j->...", ue, base.ke, ue)
                kinetic = np.einsum("...i,ij,...j->...", ue, base.me, ue)
                rho = base.rho
                dk = 3 * (1 - E_MIN) * rho**2
                dm = np.where(rho > CUT, 1.0, 36e5 * rho**5 - 35e6 * rho**6)
                dg = -((1 + 1j * ck) * dk * strain - (at**2 - 1j * cm) * dm * kinetic)
                grad = 2 * (np.conj(b @ u) * dg).real
                worst = 0.0
                for cell in cells:
                    values = []
                    for step in (1e-5, -1e-5):
                        moved = rho.copy()
                        moved[tuple(cell)] += step
                        values.append(value(Problem(moved, base.spacing, LAW))[0])
                    fd = (values[0] - values[1]) / 2e-5
                    worst = max(worst, abs(grad[tuple(cell)] - fd) / abs(fd))
                lines.append(f"| {law} | {ratio:g} | {r:g} | {worst:.1e} |")
    return [*lines, ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="folder for the report")
    args = parser.parse_args()
    lines = [
        "# Damping: what the decision DR-0009 needs to know",
        "",
        f"Made with `tools/damping_prototype.py`; NumPy {np.__version__}, SciPy {scipy.__version__},",
        f"{platform.system()}.",
        "The designs are drawn by hand; no optimisation is run.",
        "",
    ]
    lines += where_it_matters(32) + two_laws(32) + loss_in_the_void(32)
    lines += cost([problem(32, False), problem(64, False), closed_tube(8)]) + reduced(32) + gradient(16)
    text = "\n".join(lines)
    print(text)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "damping.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
