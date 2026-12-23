"""Vibration prototype for the measurement of DR-0007. NumPy and SciPy only.

This file is a measuring instrument, not part of the engine. It assembles sparse matrices,
which the engine does not do (TEC-ADJ-004), to answer six questions before anything is
implemented matrix-free:

1. Do bilinear elements with a consistent mass give the frequencies of a bar and of a beam?
2. Which mass law keeps the lowest modes in the structure instead of in the void?
3. What happens to the derivative when two frequencies coincide?
4. What does it cost to compute the lowest modes, with and without the multigrid cycle?
5. What does one harmonic solve cost, below and above the first resonance?
6. Can many frequencies be had from one small projected problem instead?

Units: Young modulus 1 and density 1 in the solid; lengths in domain heights.

Usage::

    python tools/vibration_prototype.py                 # small grids, prints the report
    python tools/vibration_prototype.py --full --out measurement
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import math
import platform
from collections.abc import Callable
from pathlib import Path

import numpy as np
import scipy
import scipy.linalg
import scipy.optimize
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from mg_prototype import assemble, build_hierarchy, v_cycle

E_MIN = 1e-4
CUT = 0.1  # density below which a mode is counted as living in the void

Law = tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]


# --------------------------------------------------------------------------- #
# Elements
# --------------------------------------------------------------------------- #
def element_matrices(spacing: tuple[float, ...], nu: float) -> tuple[np.ndarray, np.ndarray]:
    """Stiffness (plane stress or 3D, E = 1) and consistent mass (density 1), 2-point Gauss."""
    nd = len(spacing)
    if nd == 2:
        c = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
        pairs = [(0, 1)]
    else:
        lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
        c = np.zeros((6, 6))
        c[:3, :3] = lam
        c[np.arange(3), np.arange(3)] += 2 * mu
        c[np.arange(3, 6), np.arange(3, 6)] = mu
        pairs = [(1, 2), (0, 2), (0, 1)]
    offsets = np.array(list(itertools.product((0, 1), repeat=nd)))
    corners = len(offsets)
    ke = np.zeros((corners * nd,) * 2)
    me = np.zeros_like(ke)
    volume = math.prod(spacing)
    g = 0.5 - 0.5 / math.sqrt(3.0)
    for xi in itertools.product((g, 1 - g), repeat=nd):
        x = np.asarray(xi)
        factors = np.where(offsets == 1, x, 1 - x)
        n = factors.prod(axis=1)
        dn = np.stack(
            [
                np.where(offsets[:, a] == 1, 1.0, -1.0)
                * np.delete(factors, a, axis=1).prod(axis=1)
                / spacing[a]
                for a in range(nd)
            ],
            axis=1,
        )
        b = np.zeros((len(c), corners * nd))
        for a in range(nd):
            b[a, a::nd] = dn[:, a]
        for row, (i, j) in enumerate(pairs, start=nd):
            b[row, i::nd] = dn[:, j]
            b[row, j::nd] = dn[:, i]
        weight = volume / 2**nd
        ke += weight * b.T @ c @ b
        me += weight * np.kron(np.outer(n, n), np.eye(nd))
    return ke, me


# --------------------------------------------------------------------------- #
# Material laws: (stiffness, mass) as functions of the density
# --------------------------------------------------------------------------- #
def simp(rho: np.ndarray, p: float = 3.0) -> np.ndarray:
    return E_MIN + (1 - E_MIN) * rho**p


def ramp(rho: np.ndarray, q: float = 8.0) -> np.ndarray:
    return E_MIN + (1 - E_MIN) * rho / (1 + q * (1 - rho))


def cut_mass(rho: np.ndarray) -> np.ndarray:
    """Linear above 0.1; 6e5 rho^6 - 5e6 rho^7 below, which joins value and slope at 0.1."""
    return np.where(rho > CUT, rho, 6e5 * rho**6 - 5e6 * rho**7)


def laws(progress: float = 1.0) -> dict[str, Law]:
    """The candidate laws with the penalisation at ``progress`` of its way: p from 1 to 3, q from 0 to 8."""

    def soft(rho: np.ndarray) -> np.ndarray:
        return simp(rho, 1.0 + 2.0 * progress)

    def rational(rho: np.ndarray) -> np.ndarray:
        return ramp(rho, 8.0 * progress)

    def linear(rho: np.ndarray) -> np.ndarray:
        return rho

    return {
        "SIMP, linear mass": (soft, linear),
        "SIMP, mass cut below 0.1": (soft, cut_mass),
        "RAMP, linear mass": (rational, linear),
        "RAMP, mass cut below 0.1": (rational, cut_mass),
    }


LAWS = laws()


# --------------------------------------------------------------------------- #
# Eigenvalue problems
# --------------------------------------------------------------------------- #
class Problem:
    """K x = lambda M x on the free unknowns of a grid clamped at its first face."""

    def __init__(self, rho: np.ndarray, spacing: tuple[float, ...], law: Law, nu: float = 0.3,
                 free: np.ndarray | None = None):
        nd = rho.ndim
        self.rho, self.spacing, self.law = rho, spacing, law
        self.ke, self.me = element_matrices(spacing, nu)
        if free is None:
            free = np.ones((*(n + 1 for n in rho.shape), nd), dtype=bool)
            free[0] = False
        self.free = free
        mask = free.reshape(-1)
        self.k_cells, self.m_cells = law[0](rho), law[1](rho)
        self.k = assemble(self.k_cells, self.ke)[mask][:, mask].tocsc()
        self.m = assemble(self.m_cells, self.me)[mask][:, mask].tocsc()

    def lowest(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Direct shift-invert solve: the reference for everything else."""
        values, vectors = spla.eigsh(self.k, count, self.m, sigma=0.0, which="LM", tol=1e-12)
        order = np.argsort(values)
        return values[order], vectors[:, order]

    def full(self, vector: np.ndarray) -> np.ndarray:
        out = np.zeros(self.free.size)
        out[self.free.reshape(-1)] = vector
        return out.reshape(self.free.shape)

    def element_dofs(self, vector: np.ndarray) -> np.ndarray:
        field = self.full(vector)
        nd = self.rho.ndim
        corners = [
            field[tuple(slice(o, o + n) for o, n in zip(off, self.rho.shape, strict=True))]
            for off in itertools.product((0, 1), repeat=nd)
        ]
        return np.stack(corners, axis=-2).reshape(*self.rho.shape, -1)

    def energies(self, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Strain and kinetic energy densities per cell for unit coefficients: u'Ke u, u'Me u."""
        ue = self.element_dofs(vector)
        return (
            np.einsum("...i,ij,...j->...", ue, self.ke, ue),
            np.einsum("...i,ij,...j->...", ue, self.me, ue),
        )


def void_fraction(problem: Problem, vector: np.ndarray) -> float:
    """Share of the strain energy of a mode stored in cells below the density cut."""
    strain = problem.energies(vector)[0] * problem.k_cells
    return float(strain[problem.rho < CUT].sum() / strain.sum())


def frame_design(cells_y: int, eps_cells: float, haze: float = 0.0, stiff: bool = False) -> np.ndarray:
    """A structure in a 2 x 1 box with the interface profile the engine uses.

    A braced cantilever or, with ``stiff``, a short thick triangle that leaves half of the box empty.
    """
    nx, ny = 2 * cells_y, cells_y
    h = 1.0 / cells_y
    x = (np.arange(nx) + 0.5)[:, None] * h
    y = (np.arange(ny) + 0.5)[None, :] * h
    bars = [(0, .1, 1.9, .5, .07), (0, .9, 1.9, .5, .07), (.55, .22, .95, .7, .045),
            (.55, .78, .95, .3, .045)]
    if stiff:
        bars = [(0, .15, .8, .5, .14), (0, .85, .8, .5, .14)]
    phi = np.full((nx, ny), 9.0)
    for ax, ay, bx, by, radius in bars:
        dx, dy = bx - ax, by - ay
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        phi = np.minimum(phi, np.hypot(x - ax - t * dx, y - ay - t * dy) - radius)
    rho = 1.0 / (1.0 + np.exp(np.clip(phi / (eps_cells * h), -50, 50)))
    return haze + (1.0 - haze) * rho


# --------------------------------------------------------------------------- #
# The six measurements
# --------------------------------------------------------------------------- #
def exact_solutions(full: bool) -> list[str]:
    lines = [
        "## 1. Known frequencies",
        "",
        "Angular frequency of the first mode. Bar: axial, exact pi/2 per unit length. Beam: length 20",
        "heights; the Timoshenko value includes shear and rotary inertia, the Euler-Bernoulli one not.",
        "",
        "| Case | Cells | Computed | Reference | Relative error |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for n in (8, 16, 32):
        rho = np.ones((n, 2))
        free = np.ones((n + 1, 3, 2), dtype=bool)
        free[0] = False
        free[..., 1] = False
        p = Problem(rho, (1.0 / n, 1.0 / n), LAWS["SIMP, linear mass"], nu=0.0, free=free)
        omega, ref = math.sqrt(p.lowest(1)[0][0]), math.pi / 2
        lines.append(f"| Bar | {n} x 2 | {omega:.6f} | {ref:.6f} | {omega / ref - 1:+.1e} |")
    length, nu = 20.0, 0.3
    euler = 1.8751040687**2 / (length**2 * math.sqrt(12.0))
    reference = timoshenko_cantilever(length, nu)
    for n in (4, 8, 16) if full else (4, 8):
        p = Problem(np.ones((int(length) * n, n)), (1.0 / n, 1.0 / n), LAWS["SIMP, linear mass"], nu=nu)
        omega = math.sqrt(p.lowest(1)[0][0])
        lines.append(f"| Beam | {int(length) * n} x {n} | {omega:.6e} | {reference:.6e} | "
                     f"{omega / reference - 1:+.1e} |")
    return [*lines, "", f"Euler-Bernoulli for the same beam: {euler:.6e}.", ""]


def timoshenko_cantilever(length: float, nu: float) -> float:
    """First angular frequency of a clamped-free Timoshenko beam of unit height and width."""
    inertia, shear = 1.0 / 12.0, 10 * (1 + nu) / (12 + 11 * nu) / (2 * (1 + nu))

    def determinant(omega: float) -> float:
        # state (w, theta, M, V): w' = theta + V/(kGA), theta' = M/EI, M' = -V - rho I w2 theta,
        # V' = -rho A w2 w; clamped at 0, free at L
        w2 = omega * omega
        a = np.array([[0, 1, 0, 1 / shear], [0, 0, 1 / inertia, 0], [0, -inertia * w2, 0, -1],
                      [-w2, 0, 0, 0]])
        t = scipy.linalg.expm(a * length)
        return float(np.linalg.det(t[2:, 2:]))

    guess = 1.8751040687**2 / (length**2 * math.sqrt(12.0))
    return float(scipy.optimize.brentq(determinant, 0.8 * guess, 1.05 * guess, xtol=1e-14))


def void_modes(full: bool) -> list[str]:
    n = 48 if full else 24
    lines = [
        "## 2. Modes that live in the void",
        "",
        f"Two structures in a 2 x 1 box, {2 * n} x {n} cells, six lowest modes: a braced cantilever that",
        "fills the box, and a short thick triangle that leaves half of it empty. A mode is false when most",
        f"of its strain energy sits in cells with density below {CUT:g}. The ratio compares the first",
        "frequency with that of the same structure after every cell below that density is removed.",
        "",
        "The rows follow the schedule of the example studies: interface 3 cells and no penalisation at",
        "the first outer iteration, 1 cell and full penalisation from the eighth on. The last rows add a",
        "uniform background density (haze) at full penalisation: a design that has not cleared its void.",
        "",
        "Each entry: false modes among six, then the frequency ratio; **bold** when the first mode is false.",
        "",
        "| Structure | Outer | Interface | Haze | " + " | ".join(LAWS) + " |",
        "| :--- | ---: | ---: | ---: |" + " ---: |" * len(LAWS),
    ]
    settings = [(k, max(1.0, 3.0 * 0.85**k), min(1.0, 0.125 * k), 0.0) for k in (0, 2, 4, 6, 8)]
    settings += [(8, 1.0, 1.0, haze) for haze in (0.02, 0.05, 0.09)]
    for stiff, (outer, eps, progress, haze) in itertools.product((False, True), settings):
        rho = frame_design(n, eps, haze, stiff)
        entries = []
        for law in laws(progress).values():
            p = Problem(rho, (1.0 / n,) * 2, law)
            values, vectors = p.lowest(6)
            false = [void_fraction(p, vectors[:, i]) > 0.5 for i in range(6)]
            ratio = math.sqrt(values[0] / structure_only(rho, 1.0 / n, law))
            text = f"{sum(false)}, {ratio:.2f}"
            entries.append(f"**{text}**" if false[0] else text)
        lines.append(f"| {'triangle' if stiff else 'braced'} | {outer} | {eps:.2f} | {haze:g} | "
                     + " | ".join(entries) + " |")
    return [*lines, ""]


def structure_only(rho: np.ndarray, h: float, law: Law) -> float:
    """Lowest eigenvalue with the cells below the cut removed, nodes and all."""
    solid = rho >= CUT
    free = np.zeros((rho.shape[0] + 1, rho.shape[1] + 1, 2), dtype=bool)
    for ox, oy in itertools.product((0, 1), repeat=2):
        free[ox : ox + rho.shape[0], oy : oy + rho.shape[1]] |= solid[..., None]
    free[0] = False
    masked: Law = (
        lambda r: np.where(solid, law[0](r), 0.0),
        lambda r: np.where(solid, law[1](r), 0.0),
    )
    return float(Problem(rho, (h, h), masked, free=free).lowest(1)[0][0])


def aggregate(mu: np.ndarray, power: float) -> float:
    """p-norm of mu = 1/lambda over the computed modes: smooth, at least the largest mu."""
    top = mu.max()
    return float(top * np.sum((mu / top) ** power) ** (1.0 / power))


def coincident(full: bool) -> list[str]:
    """Bending of a square 3D cantilever: the first frequency is double by symmetry."""
    shape = (12, 4, 4)
    spacing = (0.25, 0.25, 0.25)
    law = LAWS["SIMP, linear mass"]
    base = np.full(shape, 0.7)
    power, step = 8.0, 1e-4
    rng = np.random.default_rng(0)
    # cells away from the diagonal planes: there the two bending modes react differently
    cells = [(int(i), 0, int(k)) for i, k in zip(rng.integers(0, 6, 6), [1, 2, 1, 2, 1, 2], strict=True)]

    def values(rho: np.ndarray, count: int) -> np.ndarray:
        return Problem(rho, spacing, law).lowest(count)[0]

    p = Problem(base, spacing, law)
    lam, vec = p.lowest(6)
    dk = 3 * (1 - E_MIN) * base**2
    per_mode = []
    for i in range(6):
        v = vec[:, i] / math.sqrt(vec[:, i] @ (p.m @ vec[:, i]))
        strain, kinetic = p.energies(v)
        per_mode.append(dk * strain - lam[i] * kinetic)  # d lambda_i / d rho_e
    grad_lam = np.stack(per_mode)
    mu = 1 / lam

    def grad_aggregate(count: int) -> np.ndarray:
        m = mu[:count]
        weights = (m / aggregate(m, power)) ** (power - 1)
        return np.einsum("i,i...->...", -weights * m**2, grad_lam[:count])

    rows = {"lowest frequency alone": [], "p-norm of 1 mode": [], "p-norm of 2 modes": [],
            "p-norm of 4 modes (cuts the second pair)": [], "p-norm of 5 modes": []}
    for cell in cells:
        plus, minus = base.copy(), base.copy()
        plus[cell] += step
        minus[cell] -= step
        a, b = values(plus, 6), values(minus, 6)
        fd = (a[0] - b[0]) / (2 * step)
        rows["lowest frequency alone"].append(abs(grad_lam[0][cell] - fd) / abs(fd))
        for count in (1, 2, 4, 5):
            fd = (aggregate(1 / a[:count], power) - aggregate(1 / b[:count], power)) / (2 * step)
            key = next(k for k in rows if k.startswith(f"p-norm of {count} "))
            rows[key].append(abs(grad_aggregate(count)[cell] - fd) / abs(fd))
    lines = [
        "## 3. Coincident frequencies",
        "",
        "Square cantilever, 12 x 4 x 4 cells, uniform density 0.7. Its six lowest frequencies squared,",
        "relative to the first: " + ", ".join(f"{v:.4f}" for v in lam / lam[0]) + ".",
        "Largest relative difference between the derivative formula and central finite differences over",
        f"{len(cells)} cells; exponent {power:g}, step {step:g}.",
        "",
        "| Quantity | Largest difference |",
        "| :--- | ---: |",
    ]
    lines += [f"| {k} | {max(v):.1e} |" for k, v in rows.items()]
    return [*lines, ""]


def eigen_cost(full: bool) -> list[str]:
    lines = [
        "## 4. Cost of the lowest modes",
        "",
        "Braced cantilever, interface one cell, mass cut below 0.1. Block method (LOBPCG) for the largest",
        "mu in M x = mu K x, random start, stopped when every wanted residual is below 1e-6 of mu |K x|.",
        "One iteration applies K, M and the preconditioner to the whole block. For comparison, the",
        "iterations of one static solve to 1e-8. `limit` means it was not reached in 400 iterations.",
        "",
        "| Cells | Wanted | Block | Iterations, diagonal | Iterations, multigrid "
        "| Error of the first, multigrid | One static solve, multigrid |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n in (16, 32, 64, 128) if full else (16, 32):
        p = Problem(frame_design(n, 1.0), (1.0 / n,) * 2, LAWS["SIMP, mass cut below 0.1"])
        levels = build_hierarchy(p.k_cells, p.ke, p.free, "B")
        dinv = 1.0 / p.k.diagonal()
        reference = p.lowest(1)[0][0]
        diagonal = lambda r, d=dinv: d[:, None] * r  # noqa: E731
        cycle = lambda r, lv=levels: np.stack([v_cycle(lv, c, 1) for c in r.T], axis=1)  # noqa: E731
        static = static_iterations(p, levels)
        for wanted, block in ((1, 2), (4, 6)):
            plain, _ = lobpcg(p, block, wanted, diagonal)
            multi, mu = lobpcg(p, block, wanted, cycle)
            lines.append(f"| {2 * n} x {n} | {wanted} | {block} | {plain or 'limit'} | {multi or 'limit'} | "
                         f"{abs(1 / mu[0] / reference - 1):.0e} | {static} |")
    return [*lines, ""]


def static_iterations(p: Problem, levels: list) -> int:
    from mg_prototype import pcg

    load = np.zeros(p.free.shape)
    load[-1, p.rho.shape[1] // 2, 1] = -1.0
    b = load.reshape(-1)[p.free.reshape(-1)]
    return pcg(p.k, b, lambda r: v_cycle(levels, r, 1), 1e-8, 5000).iterations


def lobpcg(p: Problem, block: int, wanted: int, precondition: Callable[[np.ndarray], np.ndarray],
           tol: float = 1e-6, maxiter: int = 400) -> tuple[int | None, np.ndarray]:
    """Largest mu of M x = mu K x. Basis [X, W, P], orthonormalised in the K inner product."""
    k, m = p.k, p.m

    def orthonormal(s: np.ndarray) -> np.ndarray:
        s = s / np.sqrt(np.einsum("ij,ij->j", s, k @ s))
        w, q = np.linalg.eigh(s.T @ (k @ s))
        keep = w > 1e-12 * w.max()
        return s @ (q[:, keep] / np.sqrt(w[keep]))

    x = orthonormal(np.random.default_rng(0).standard_normal((k.shape[0], block)))
    direction = np.zeros((k.shape[0], 0))
    mu = np.zeros(block)
    for iteration in range(1, maxiter + 1):
        kx, mx = k @ x, m @ x
        w, q = np.linalg.eigh(x.T @ mx)
        order = np.argsort(w)[::-1]
        mu, q = w[order], q[:, order]
        x, kx, mx = x @ q, kx @ q, mx @ q
        r = mx - kx * mu
        if np.all(np.linalg.norm(r, axis=0)[:wanted] <= tol * mu[:wanted] * np.linalg.norm(kx, axis=0)[:wanted]):
            return iteration - 1, mu
        z = precondition(r)
        z = z - x @ (kx.T @ z)
        s = orthonormal(np.hstack([z, direction])) if direction.size else orthonormal(z)
        s = orthonormal(s - x @ (kx.T @ s))
        basis = np.hstack([x, s])
        w, q = np.linalg.eigh(basis.T @ (m @ basis))
        q = q[:, np.argsort(w)[::-1][:block]]
        direction = s @ q[x.shape[1] :]
        x = orthonormal(basis @ q)
    return None, mu


def minres_true(operator: sp.csr_matrix, b: np.ndarray, precondition: spla.LinearOperator, tol: float,
                maxiter: int) -> tuple[int, np.ndarray, float]:
    """MINRES stopped on the true residual; SciPy's own test is relative to another norm."""
    count, best = 0, (np.zeros_like(b), 1.0)

    def check(x: np.ndarray) -> None:
        nonlocal count, best
        count += 1
        best = (x.copy(), float(np.linalg.norm(b - operator @ x) / np.linalg.norm(b)))
        if best[1] <= tol:
            raise StopIteration

    with contextlib.suppress(StopIteration):
        spla.minres(operator, b, M=precondition, rtol=1e-16, maxiter=maxiter, callback=check)
    return count, *best


def harmonic_cost(full: bool) -> list[str]:
    n = 64 if full else 32
    p = Problem(frame_design(n, 1.0), (1.0 / n,) * 2, LAWS["SIMP, mass cut below 0.1"])
    lam = p.lowest(6)[0]
    levels = build_hierarchy(p.k_cells, p.ke, p.free, "B")
    precondition = spla.LinearOperator(p.k.shape, matvec=lambda r: v_cycle(levels, r, 1))
    load = np.zeros(p.free.shape)
    load[-1, n // 2, 1] = -1.0
    b = load.reshape(-1)[p.free.reshape(-1)]
    lines = [
        "## 5. Harmonic response",
        "",
        f"(K - w2 M) u = f on the braced cantilever, {2 * n} x {n} cells, undamped, tip load. MINRES with the",
        "multigrid cycle of K as preconditioner, to a true residual of 1e-8. Resonances, as squared",
        "frequency over the first: "
        + ", ".join(f"{v:.2f}" for v in lam / lam[0]) + ".",
        "",
        "| Squared frequency over the first | Negative directions | Iterations | True residual "
        "| Tip response against static |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    static = None
    for ratio in (0.0, 0.5, 0.9, 0.99, 1.01, 1.1, 2.0, 5.0, 10.0):
        operator = (p.k - ratio * lam[0] * p.m).tocsr()
        count, u, residual = minres_true(operator, b, precondition, 1e-8, 2000)
        static = static if static is not None else float(b @ u)
        lines.append(f"| {ratio:g} | {int(np.sum(lam < ratio * lam[0]))} | {count if residual <= 1e-8 else 'limit'} | "
                     f"{residual:.0e} | {float(b @ u) / static:+.2f} |")
    return [*lines, ""]


def projected(full: bool) -> list[str]:
    """Galerkin projection of the harmonic problem on the lowest modes, with and without the static state."""
    n = 64 if full else 32
    p = Problem(frame_design(n, 1.0), (1.0 / n,) * 2, LAWS["SIMP, mass cut below 0.1"])
    lam, modes = p.lowest(12)
    load = np.zeros(p.free.shape)
    load[-1, n // 2, 1] = -1.0
    b = load.reshape(-1)[p.free.reshape(-1)]
    static = spla.spsolve(p.k, b)
    bases = {
        "6 modes": modes[:, :6],
        "12 modes": modes,
        "6 modes and static": np.column_stack([modes[:, :6], static]),
        "12 modes and static": np.column_stack([modes, static]),
    }
    lines = [
        "## 6. Many frequencies from one projected problem",
        "",
        f"The harmonic problem of section 5 on the same design ({p.k.shape[0]} unknowns), projected on a basis V of a",
        "few vectors: V'(K - w2 M)V a = V'f. Relative error of the state in the energy norm, against a direct",
        "solve. The static state is the solution at frequency zero.",
        "",
        "| Squared frequency over the first | " + " | ".join(bases) + " |",
        "| ---: |" + " ---: |" * len(bases),
    ]
    for ratio in (0.0, 0.5, 0.9, 1.1, 2.0, 5.0, 10.0, 20.0):
        operator = (p.k - ratio * lam[0] * p.m).tocsc()
        exact = spla.spsolve(operator, b)
        size = math.sqrt(exact @ (p.k @ exact))
        entries = []
        for v in bases.values():
            v = v / np.linalg.norm(v, axis=0)
            error = v @ np.linalg.solve(v.T @ (operator @ v), v.T @ b) - exact
            entries.append(f"{math.sqrt(error @ (p.k @ error)) / size:.1e}")
        lines.append(f"| {ratio:g} | " + " | ".join(entries) + " |")
    return [*lines, ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="the grids quoted in DR-0007")
    parser.add_argument("--out", type=Path, default=None, help="folder for the report")
    args = parser.parse_args()
    lines = [
        "# Vibration: what the decision DR-0007 needs to know",
        "",
        f"Made with `tools/vibration_prototype.py{' --full' if args.full else ''}`; NumPy {np.__version__}, "
        f"SciPy {scipy.__version__}, {platform.system()}. Bilinear elements, consistent mass, plane stress",
        "unless said otherwise. No optimisation is run: the designs are drawn by hand.",
        "",
    ]
    for part in (exact_solutions, void_modes, coincident, eigen_cost, harmonic_cost, projected):
        lines += part(args.full)
        print(f"done: {part.__name__}", flush=True)
    text = "\n".join(lines)
    print(text)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "vibration.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
