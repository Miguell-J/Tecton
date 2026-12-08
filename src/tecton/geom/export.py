"""Extração de contornos/isossuperfícies :math:`\\phi_\\theta = 0` e exportação CAD (STL/OBJ).

Ref: docs/PLAN.md (Fase 4) — "extração de isossuperfície φθ(x) = 0 via Marching Cubes exportando
arquivos .stl / .obj fechados (watertight)".

* 2D: **Marching Squares** → polilinhas fechadas (OBJ com elementos de linha, SVG).
* 3D: **Marching Cubes** → malha triangular fechada e orientada (STL binário/ASCII, OBJ).

Tabelas de casos **geradas algoritmicamente** (não transcritas): em cada face quadrada, os
cantos sólidos (:math:`\\phi < 0`) cíclicamente contíguos são separados dos demais por um
segmento orientado com o sólido à esquerda (vista de fora). Nas faces ambíguas (diagonais com
o mesmo sinal) os cantos sólidos ficam **separados** — a decisão depende só dos sinais da
face, logo é idêntica para os dois cubos que a compartilham ⇒ a superfície é **fechada**
(cada aresta da malha pertence a exatamente dois triângulos) e **consistentemente orientada**.
Os segmentos das 6 faces se encadeiam em laços, triangulados em leque.

Para fechar superfícies que tocam :math:`\\partial\\Omega`, o campo é estendido por uma camada
"vazia" (:math:`\\phi > 0`) — opção ``close_boundary``. O parâmetro de interpolação nas arestas
é limitado a :math:`[t_\\epsilon, 1 - t_\\epsilon]` para evitar triângulos degenerados quando
:math:`\\phi` se anula exatamente num nó (deslocamento máximo :math:`t_\\epsilon h`).

O pós-processamento usa numpy (fora de ``jit``); a amostragem de :math:`\\phi_\\theta` nos nós é
vetorizada com ``vmap``.
"""

from __future__ import annotations

import itertools
import struct
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import jax
import numpy as np

from tecton.geom.sdf import evaluate
from tecton.utils.grid import Grid

T_EPS = 1e-4


# --------------------------------------------------------------------------- #
# Geração das tabelas
# --------------------------------------------------------------------------- #
def _face_segments(inside: list[bool]) -> list[tuple[int, int]]:
    """Segmentos de uma face com cantos em ordem cíclica anti-horária (vista de fora).

    A aresta ``k`` liga os cantos ``k`` e ``k+1``. Para cada sequência cíclica maximal de
    cantos sólidos ``[s..e]``, o segmento vai da aresta de saída ``e`` à de entrada ``s−1``
    (sólido à esquerda). Retorna pares ``(aresta_inicial, aresta_final)``.
    """
    n = len(inside)
    if all(inside) or not any(inside):
        return []
    segs = []
    for s in range(n):
        if inside[s] and not inside[(s - 1) % n]:
            e = s
            while inside[(e + 1) % n]:
                e = (e + 1) % n
            segs.append((e, (s - 1) % n))
    return segs


@cache
def marching_squares_table() -> tuple[np.ndarray, np.ndarray]:
    """Tabela 2D: ``segments[case, j] = (aresta_a, aresta_b)`` (−1 = vazio) e cantos em ordem
    cíclica. Cantos na ordem lexicográfica ``(i, j) ∈ {0,1}²``; arestas locais 0..3."""
    # ordem cíclica anti-horária no plano (x, y): (0,0) → (1,0) → (1,1) → (0,1)
    cyc = [(0, 0), (1, 0), (1, 1), (0, 1)]
    lex = [(0, 0), (0, 1), (1, 0), (1, 1)]
    cyc_to_lex = [lex.index(c) for c in cyc]
    table = -np.ones((16, 2, 2), np.int64)
    for case in range(16):
        inside = [bool(case >> cyc_to_lex[k] & 1) for k in range(4)]
        for j, (a, b) in enumerate(_face_segments(inside)):
            table[case, j] = (a, b)
    return table, np.asarray(cyc)


def _cube_edges() -> list[tuple[int, int]]:
    """12 arestas do cubo como pares de cantos lexicográficos (i, j, k) ∈ {0,1}³."""
    lex = list(itertools.product((0, 1), repeat=3))
    edges = []
    for a in range(3):
        for o in itertools.product((0, 1), repeat=2):
            lo = list(o)
            lo.insert(a, 0)
            hi = list(lo)
            hi[a] = 1
            edges.append((lex.index(tuple(lo)), lex.index(tuple(hi))))
    return edges


@cache
def marching_cubes_table() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Tabela 3D de **laços**: ``loops[case, l, k]`` = arestas locais do laço ``l`` (−1 = vazio),
    orientados com o sólido à esquerda vista de fora do cubo.

    A triangulação é feita na extração: laços de 3 vértices viram um triângulo; laços maiores
    são triangulados em leque a partir de um vértice central, de modo que **toda** aresta entre
    vértices de cruzamento é um segmento de face (compartilhado exatamente com o cubo vizinho).
    Um leque a partir de um vértice do laço criaria diagonais sobre faces ambíguas que o cubo
    vizinho pode repetir (arestas com 4 triângulos — observado com campos aleatórios).
    """
    lex = list(itertools.product((0, 1), repeat=3))
    edges = _cube_edges()
    edge_index = {frozenset(e): i for i, e in enumerate(edges)}
    faces = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for side in (0, 1):
            ring = []
            for u, v in [(0, 0), (1, 0), (1, 1), (0, 1)]:  # anti-horário visto de +e_a
                p = [0, 0, 0]
                p[a], p[b], p[c] = side, u, v
                ring.append(lex.index(tuple(p)))
            if side == 0:
                ring = ring[::-1]  # normal −e_a: inverte para continuar anti-horário visto de fora
            faces.append(ring)
    tri_lists = []
    for case in range(256):
        inside = [bool(case >> i & 1) for i in range(8)]
        succ: dict[int, int] = {}
        for ring in faces:
            for ea, eb in _face_segments([inside[c] for c in ring]):
                e_start = edge_index[frozenset((ring[ea], ring[(ea + 1) % 4]))]
                e_end = edge_index[frozenset((ring[eb], ring[(eb + 1) % 4]))]
                if e_start in succ:
                    raise AssertionError(f"caso {case}: aresta {e_start} com dois sucessores")
                succ[e_start] = e_end
        loops: list[list[int]] = []
        visited: set[int] = set()
        for start in sorted(succ):
            if start in visited:
                continue
            loop = [start]
            visited.add(start)
            nxt = succ[start]
            while nxt != start:
                loop.append(nxt)
                visited.add(nxt)
                nxt = succ[nxt]
            loops.append(loop)
        tri_lists.append(loops)
    max_l = max(len(ls) for ls in tri_lists)
    max_len = max((len(lp) for ls in tri_lists for lp in ls), default=3)
    table = -np.ones((256, max_l, max_len), np.int64)
    for case, ls in enumerate(tri_lists):
        for i, lp in enumerate(ls):
            table[case, i, : len(lp)] = lp
    return table, edges


# --------------------------------------------------------------------------- #
# Extração
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Contour2D:
    vertices: np.ndarray  # (V, 2)
    segments: np.ndarray  # (S, 2) índices; orientados com o sólido à esquerda


@dataclass(frozen=True)
class TriangleMesh:
    vertices: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 3) índices; normais exteriores (do sólido para fora)


def sample_on_nodes(
    fn: Callable[[jax.Array], jax.Array], grid: Grid, dtype: np.dtype | type | None = None
) -> np.ndarray:
    """:math:`\\phi_\\theta` avaliada (``vmap``) nos nós da grade (forma ``grid.node_shape``)."""
    return np.asarray(evaluate(fn, grid.nodes(dtype)), dtype=np.float64)


def _prepare(values: np.ndarray, grid: Grid, close_boundary: bool) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, np.float64)
    if values.shape != grid.node_shape:
        raise ValueError(
            f"valores com forma {values.shape}; esperado grid.node_shape {grid.node_shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("o campo contém NaN/Inf; extração abortada")
    axes = []
    for a in range(grid.ndim):
        coords = grid.lower[a] + np.arange(grid.node_shape[a], dtype=np.float64) * grid.spacing[a]
        coords[-1] = grid.upper[a]
        if close_boundary:  # camada "vazia" (φ > 0) que fecha superfícies em contato com ∂Ω
            coords = np.concatenate(
                [[coords[0] - grid.spacing[a]], coords, [coords[-1] + grid.spacing[a]]]
            )
        axes.append(coords)
    if close_boundary:
        values = np.pad(values, 1, constant_values=float(np.max(np.abs(values))) + 1.0)
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return values, nodes


def _edge_vertices(
    values: np.ndarray, nodes: np.ndarray, axis: int, lower_idx: np.ndarray
) -> np.ndarray:
    """Interpolação linear do zero ao longo das arestas (índice do nó inferior)."""
    hi_idx = lower_idx.copy()
    hi_idx[:, axis] += 1
    va = values[tuple(lower_idx.T)]
    vb = values[tuple(hi_idx.T)]
    t = np.clip(va / (va - vb), T_EPS, 1.0 - T_EPS)
    xa = nodes[tuple(lower_idx.T)]
    xb = nodes[tuple(hi_idx.T)]
    return xa + t[:, None] * (xb - xa)


def _edge_spec(ndim: int) -> list[tuple[int, np.ndarray]]:
    """(eixo, offset do nó inferior) de cada aresta local da célula (ordem das tabelas)."""
    if ndim == 2:
        _, cyc = marching_squares_table()
        pairs = [(cyc[k], cyc[(k + 1) % 4]) for k in range(4)]
    else:
        _, edges = marching_cubes_table()
        lex = np.array(list(itertools.product((0, 1), repeat=3)))
        pairs = [(lex[a], lex[b]) for a, b in edges]
    return [(int(np.argmax(np.asarray(p) != np.asarray(q))), np.minimum(p, q)) for p, q in pairs]


def _extract(values: np.ndarray, nodes: np.ndarray, ndim: int) -> tuple[np.ndarray, np.ndarray]:
    """Retorna vértices e primitivas: segmentos ``(S, 2)`` em 2D, triângulos ``(F, 3)`` em 3D."""
    inside = values < 0.0
    cells = tuple(n - 1 for n in values.shape)
    offs = np.array(list(itertools.product((0, 1), repeat=ndim)))
    case = np.zeros(cells, np.int64)
    for bit, o in enumerate(offs):
        sl = tuple(slice(int(oi), int(oi) + n) for oi, n in zip(o, cells, strict=True))
        case |= inside[sl].astype(np.int64) << bit
    table = marching_squares_table()[0] if ndim == 2 else marching_cubes_table()[0]
    spec = _edge_spec(ndim)
    width = 2 if ndim == 2 else 3
    active = np.argwhere((case != 0) & (case != 2 ** (2**ndim) - 1))
    if len(active) == 0:
        return np.zeros((0, ndim)), np.zeros((0, width), np.int64)
    loc = table[case[tuple(active.T)]]  # (n_active, n_prim, K)
    valid = loc[..., 0] >= 0
    cube_idx = np.repeat(active[:, None, :], loc.shape[1], axis=1)[valid]  # (P, d)
    loc = loc[valid]  # (P, K), −1 = posição vazia
    edge_shapes = [
        tuple(n - (1 if b == a else 0) for b, n in enumerate(values.shape)) for a in range(ndim)
    ]
    offsets = np.cumsum([0] + [int(np.prod(s)) for s in edge_shapes])
    gid = -np.ones(loc.shape, np.int64)
    for e, (axis, o) in enumerate(spec):
        sel = loc == e
        if not np.any(sel):
            continue
        rows = np.nonzero(sel)[0]
        node_idx = cube_idx[rows] + o
        gid[sel] = offsets[axis] + np.ravel_multi_index(tuple(node_idx.T), edge_shapes[axis])
    uniq, inverse = np.unique(gid[gid >= 0], return_inverse=True)
    vidx = -np.ones(gid.shape, np.int64)
    vidx[gid >= 0] = inverse
    verts = np.empty((len(uniq), ndim))
    for axis in range(ndim):
        sel = (uniq >= offsets[axis]) & (uniq < offsets[axis + 1])
        if np.any(sel):
            lower = np.stack(
                np.unravel_index(uniq[sel] - offsets[axis], edge_shapes[axis]), axis=-1
            )
            verts[sel] = _edge_vertices(values, nodes, axis, lower)
    if ndim == 2:
        return verts, vidx
    # 3D: os laços (sólido à esquerda vista de fora) dariam normais para dentro ⇒ orientação
    # invertida para normais exteriores (do sólido para φ > 0)
    lengths = np.sum(vidx >= 0, axis=1)
    tris = [vidx[lengths == 3][:, [0, 2, 1]]]
    extra = []
    n_verts = len(verts)
    for length in np.unique(lengths[lengths > 3]):
        lp = vidx[lengths == length][:, :length]  # (n, L)
        centers = verts[lp].mean(axis=1)
        c_idx = n_verts + np.arange(len(lp))
        n_verts += len(lp)
        extra.append(centers)
        for k in range(length):
            tris.append(np.stack([c_idx, lp[:, (k + 1) % length], lp[:, k]], axis=1))
    if extra:
        verts = np.concatenate([verts, *extra])
    return verts, np.concatenate(tris).astype(np.int64)


def extract_contour_2d(values: np.ndarray, grid: Grid, close_boundary: bool = True) -> Contour2D:
    """Marching Squares do conjunto de nível zero (sólido = φ < 0) — curvas fechadas."""
    if grid.ndim != 2:
        raise ValueError("extract_contour_2d requer grade 2D")
    vals, nodes = _prepare(values, grid, close_boundary)
    verts, segs = _extract(vals, nodes, 2)
    return Contour2D(verts, segs)


def extract_isosurface(values: np.ndarray, grid: Grid, close_boundary: bool = True) -> TriangleMesh:
    """Marching Cubes do conjunto de nível zero (sólido = φ < 0) — malha fechada e orientada."""
    if grid.ndim != 3:
        raise ValueError("extract_isosurface requer grade 3D")
    vals, nodes = _prepare(values, grid, close_boundary)
    verts, faces = _extract(vals, nodes, 3)
    return TriangleMesh(verts, faces)


def extract_sdf(
    fn: Callable[[jax.Array], jax.Array], grid: Grid, close_boundary: bool = True
) -> Contour2D | TriangleMesh:
    """Amostra :math:`\\phi_\\theta` nos nós e extrai o contorno (2D) ou a superfície (3D)."""
    values = sample_on_nodes(fn, grid)
    if grid.ndim == 2:
        return extract_contour_2d(values, grid, close_boundary)
    return extract_isosurface(values, grid, close_boundary)


# --------------------------------------------------------------------------- #
# Diagnóstico de malha
# --------------------------------------------------------------------------- #
def _components(n: int, pairs: np.ndarray) -> int:
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return len({find(i) for i in range(n)})


def mesh_diagnostics(mesh: TriangleMesh, area_tol: float = 1e-12) -> dict[str, float | int | bool]:
    """Fechamento (*watertight*), variedade, orientação, faces degeneradas, χ, área e volume."""
    v, f = mesh.vertices, mesh.faces
    if len(f) == 0:
        return {
            "faces": 0,
            "vertices": 0,
            "watertight": False,
            "oriented": False,
            "manifold": False,
            "degenerate_faces": 0,
            "euler_characteristic": 0,
            "components": 0,
            "area": 0.0,
            "volume": 0.0,
        }
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    und = np.sort(directed, axis=1)
    _, counts = np.unique(und, axis=0, return_counts=True)
    manifold = bool(np.all(counts == 2))
    _, d_counts = np.unique(directed, axis=0, return_counts=True)
    oriented = bool(np.all(d_counts == 1)) and manifold
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    volume = float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0)
    n_edges = len(counts)
    used = np.unique(f)
    return {
        "faces": len(f),
        "vertices": len(used),
        "edges": int(n_edges),
        "watertight": manifold,
        "manifold": manifold,
        "oriented": oriented,
        "degenerate_faces": int(np.sum(areas <= area_tol)),
        "min_face_area": float(np.min(areas)),
        "euler_characteristic": int(len(used) - n_edges + len(f)),
        "components": _components(len(v), und),
        "area": float(np.sum(areas)),
        "volume": volume,
    }


def contour_diagnostics(contour: Contour2D) -> dict[str, float | int | bool]:
    """Fechamento (grau 2 em todo vértice), orientação, comprimento, área com sinal, componentes."""
    v, s = contour.vertices, contour.segments
    if len(s) == 0:
        return {
            "segments": 0,
            "closed": False,
            "oriented": False,
            "length": 0.0,
            "area": 0.0,
            "components": 0,
        }
    starts = np.bincount(s[:, 0], minlength=len(v))
    ends = np.bincount(s[:, 1], minlength=len(v))
    used = (starts + ends) > 0
    closed = bool(np.all((starts + ends)[used] == 2))
    oriented = bool(np.all(starts[used] == 1) and np.all(ends[used] == 1))
    a, b = v[s[:, 0]], v[s[:, 1]]
    return {
        "segments": len(s),
        "closed": closed,
        "oriented": oriented,
        "length": float(np.sum(np.linalg.norm(b - a, axis=1))),
        "area": float(0.5 * np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1])),
        "components": _components(len(v), s),
    }


# --------------------------------------------------------------------------- #
# Escrita / leitura
# --------------------------------------------------------------------------- #
def write_stl(
    mesh: TriangleMesh, path: str | Path, binary: bool = True, name: str = "tecton"
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v, f = mesh.vertices, mesh.faces
    tri = v[f]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(nrm > 0, nrm, 1.0)
    if binary:
        with path.open("wb") as fh:
            fh.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
            fh.write(struct.pack("<I", len(f)))
            rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            rec["n"] = normals
            rec["v"] = tri
            fh.write(rec.tobytes())
    else:
        lines = [f"solid {name}"]
        for n, t in zip(normals, tri, strict=True):
            lines.append(f"  facet normal {n[0]:.9e} {n[1]:.9e} {n[2]:.9e}\n    outer loop")
            lines.extend(f"      vertex {p[0]:.9e} {p[1]:.9e} {p[2]:.9e}" for p in t)
            lines.append("    endloop\n  endfacet")
        lines.append(f"endsolid {name}")
        path.write_text("\n".join(lines) + "\n")
    return path


def read_stl_binary(path: str | Path) -> np.ndarray:
    """Lê um STL binário e retorna os triângulos ``(F, 3, 3)`` (float32)."""
    data = Path(path).read_bytes()
    (n,) = struct.unpack("<I", data[80:84])
    rec = np.frombuffer(
        data[84 : 84 + 50 * n], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]
    )
    return np.array(rec["v"])


def write_obj(geometry: TriangleMesh | Contour2D, path: str | Path) -> Path:
    """OBJ: faces (3D) ou elementos de linha ``l`` (contornos 2D, z = 0)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = geometry.vertices
    lines = ["# Tecton / neural-geom-opt"]
    if v.shape[1] == 2:
        lines.extend(f"v {p[0]:.9g} {p[1]:.9g} 0" for p in v)
        assert isinstance(geometry, Contour2D)
        lines.extend(f"l {a + 1} {b + 1}" for a, b in geometry.segments)
    else:
        lines.extend(f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}" for p in v)
        assert isinstance(geometry, TriangleMesh)
        lines.extend(f"f {a + 1} {b + 1} {c + 1}" for a, b, c in geometry.faces)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_svg(contour: Contour2D, path: str | Path, grid: Grid, scale: float = 400.0) -> Path:
    """SVG dos segmentos do contorno (eixo y para cima)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = grid.extent[0] * scale
    h = grid.extent[1] * scale

    def tx(p: np.ndarray) -> tuple[float, float]:
        return ((p[0] - grid.lower[0]) * scale, h - (p[1] - grid.lower[1]) * scale)

    segs = []
    for a, b in contour.segments:
        (x0, y0), (x1, y1) = tx(contour.vertices[a]), tx(contour.vertices[b])
        segs.append(f'<line x1="{x0:.3f}" y1="{y0:.3f}" x2="{x1:.3f}" y2="{y1:.3f}"/>')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" '
        f'viewBox="0 0 {w:.3f} {h:.3f}"><g stroke="black" stroke-width="1.5">'
        + "".join(segs)
        + "</g></svg>"
    )
    path.write_text(svg)
    return path
