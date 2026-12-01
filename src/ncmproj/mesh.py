"""Generic interface meshes of topological dimension 0, 1, 2 (and 3 for masters).

An :class:`InterfaceMesh` is a set of nodes (with external IDs, e.g. Nastran
GRID IDs) and elements of one or several :class:`ElementType` s.  Element
types know their shape functions, reference domain, quadrature and how to
clamp natural coordinates; everything else (projection, mass matrices,
strategies) is written once against this interface.

Supported types: ``point`` (0D), ``line2`` (1D), ``tri3``/``quad4`` (2D),
``tet4``/``hex8`` (3D, master side of 0D/1D -> 3D connections).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


# --------------------------------------------------------------------------
# element types
# --------------------------------------------------------------------------
class ElementType:
    """Abstract element type (Flyweight: one instance per type)."""
    name: str = ""
    dim: int = 0
    nnodes: int = 0

    def shape(self, xi):
        """N (..., nn), dN/dxi (..., nn, dim) at natural coordinates (..., dim)."""
        raise NotImplementedError

    def clamp(self, xi):
        """Project natural coordinates onto the reference domain."""
        raise NotImplementedError

    def centre(self):
        raise NotImplementedError

    def quadrature(self, order=2):
        """(points (ng, dim), weights (ng,)) on the reference domain."""
        raise NotImplementedError


class Point(ElementType):
    name, dim, nnodes = "point", 0, 1

    def shape(self, xi):
        xi = np.asarray(xi, float)
        return np.ones(xi.shape[:-1] + (1,)), np.zeros(xi.shape[:-1] + (1, 0))

    def clamp(self, xi):
        return xi

    def centre(self):
        return np.zeros(0)

    def quadrature(self, order=2):
        return np.zeros((1, 0)), np.ones(1)


class Line2(ElementType):
    name, dim, nnodes = "line2", 1, 2

    def shape(self, xi):
        x = np.asarray(xi, float)[..., 0]
        N = np.stack([(1 - x) / 2, (1 + x) / 2], -1)
        dN = np.broadcast_to(np.array([[-0.5], [0.5]]), x.shape + (2, 1)).copy()
        return N, dN

    def clamp(self, xi):
        return np.clip(xi, -1, 1)

    def centre(self):
        return np.zeros(1)

    def quadrature(self, order=2):
        g, w = np.polynomial.legendre.leggauss(order)
        return g[:, None], w


class Quad4(ElementType):
    name, dim, nnodes = "quad4", 2, 4
    _n = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)

    def shape(self, xi):
        xi = np.asarray(xi, float)
        t = 1.0 + self._n * xi[..., None, :]
        N = t.prod(-1) / 4
        dN = np.stack([self._n[:, 0] * t[..., 1], self._n[:, 1] * t[..., 0]], -1) / 4
        return N, dN

    def clamp(self, xi):
        return np.clip(xi, -1, 1)

    def centre(self):
        return np.zeros(2)

    def quadrature(self, order=2):
        g, w = np.polynomial.legendre.leggauss(order)
        P = np.array([[a, b] for b in g for a in g]); W = np.array([wa * wb for wb in w for wa in w])
        return P, W


class Tri3(ElementType):
    name, dim, nnodes = "tri3", 2, 3

    def shape(self, xi):
        xi = np.asarray(xi, float)
        r, s = xi[..., 0], xi[..., 1]
        N = np.stack([1 - r - s, r, s], -1)
        dN = np.broadcast_to(np.array([[-1, -1], [1, 0], [0, 1]], float), xi.shape[:-1] + (3, 2)).copy()
        return N, dN

    def clamp(self, xi):
        xi = np.maximum(np.asarray(xi, float), 0.0)
        s = xi.sum(-1, keepdims=True)
        return np.where(s > 1, xi / np.maximum(s, 1e-300), xi)

    def centre(self):
        return np.array([1 / 3, 1 / 3])

    def quadrature(self, order=2):
        if order <= 1:
            return np.array([[1 / 3, 1 / 3]]), np.array([0.5])
        a, b = 1 / 6, 2 / 3
        return np.array([[a, a], [b, a], [a, b]]), np.full(3, 1 / 6)


class Tet4(ElementType):
    name, dim, nnodes = "tet4", 3, 4

    def shape(self, xi):
        xi = np.asarray(xi, float)
        N = np.concatenate([1 - xi.sum(-1, keepdims=True), xi], -1)
        dN = np.broadcast_to(np.vstack([-np.ones(3), np.eye(3)]), xi.shape[:-1] + (4, 3)).copy()
        return N, dN

    def clamp(self, xi):
        xi = np.maximum(np.asarray(xi, float), 0.0)
        s = xi.sum(-1, keepdims=True)
        return np.where(s > 1, xi / np.maximum(s, 1e-300), xi)

    def centre(self):
        return np.full(3, 0.25)

    def quadrature(self, order=2):
        return np.full((1, 3), 0.25), np.array([1 / 6])


class Hex8(ElementType):
    name, dim, nnodes = "hex8", 3, 8
    _n = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)

    def shape(self, xi):
        xi = np.asarray(xi, float)
        t = 1.0 + self._n * xi[..., None, :]
        N = t.prod(-1) / 8
        dN = np.stack([self._n[:, 0] * t[..., 1] * t[..., 2], self._n[:, 1] * t[..., 0] * t[..., 2],
                       self._n[:, 2] * t[..., 0] * t[..., 1]], -1) / 8
        return N, dN

    def clamp(self, xi):
        return np.clip(xi, -1, 1)

    def centre(self):
        return np.zeros(3)

    def quadrature(self, order=2):
        g, w = np.polynomial.legendre.leggauss(order)
        P = np.array([[a, b, c] for c in g for b in g for a in g])
        W = np.array([wa * wb * wc for wc in w for wb in w for wa in w])
        return P, W


ELEMENT_TYPES = {t.name: t for t in (Point(), Line2(), Tri3(), Quad4(), Tet4(), Hex8())}


def element_type(name) -> ElementType:
    try:
        return ELEMENT_TYPES[name]
    except KeyError:
        raise ValueError(f"unknown element type {name!r}; known: {sorted(ELEMENT_TYPES)}") from None


# --------------------------------------------------------------------------
# blocks and meshes
# --------------------------------------------------------------------------
@dataclass
class ElementBlock:
    """Elements of one type; ``conn`` holds *local* node indices."""
    etype: ElementType
    conn: np.ndarray
    ids: np.ndarray = None

    def __post_init__(self):
        self.conn = np.atleast_2d(np.asarray(self.conn, int))
        if self.ids is None:
            self.ids = np.arange(len(self.conn))


@dataclass
class Projection:
    """Closest-point projection of query points on a mesh."""
    block: np.ndarray       # block index of the closest element
    elem: np.ndarray        # element index inside the block
    xi: list                # natural coordinates (per point, variable length)
    nodes: list             # local node indices of the element (per point)
    N: list                 # shape function values (per point)
    dist: np.ndarray        # distance
    foot: np.ndarray        # closest point coordinates


class InterfaceMesh:
    """Nodes + element blocks forming one side of an interface.

    Parameters
    ----------
    coords : (n, 3) node coordinates.
    blocks : list of :class:`ElementBlock` or ``{type_name: conn}`` dict.
    node_ids : external node IDs (default 0..n-1).
    name : label used in reports.
    parts : optional source id of every block (meshes merged by :meth:`merge`).
    """

    def __init__(self, coords, blocks=None, node_ids=None, name="", parts=None):
        self.x: np.ndarray = np.asarray(coords, float).reshape(-1, 3)
        self.node_ids: np.ndarray = np.arange(len(self.x)) if node_ids is None else np.asarray(node_ids)
        if blocks is None:
            blocks = [ElementBlock(element_type("point"), np.arange(len(self.x))[:, None])]
        elif isinstance(blocks, dict):
            blocks = [ElementBlock(element_type(k), v) for k, v in blocks.items()]
        self.blocks: list[ElementBlock] = list(blocks)
        self.name: str = name
        self.parts: list[int] | None = None if parts is None else list(parts)
        self._tree = None

    # -- constructors ---------------------------------------------------------
    @classmethod
    def merge(cls, meshes, name=""):
        """Union of meshes sharing a node numbering (``node_ids``): nodes with
        the same ID are merged (their coordinates must agree), an element
        present in several meshes (same type, same nodes) is kept once. The
        block of each source keeps its part id (:attr:`parts`), so that the
        smooth patches of the union stop at the boundaries of the sources."""
        meshes = [m for m in meshes if m is not None and m.n]
        if not meshes:
            raise ValueError("merge needs at least one non-empty mesh")
        if len(meshes) == 1:
            return meshes[0]
        dims = {m.dim for m in meshes}
        if len(dims) > 1:
            raise ValueError(f"cannot merge meshes of different dimensions {sorted(dims)}")
        ids = np.unique(np.concatenate([m.node_ids for m in meshes]))
        x = np.full((len(ids), 3), np.nan)
        scale = max(float(np.ptp(np.vstack([m.x for m in meshes]), axis=0).max()), 1e-300)
        for m in meshes:
            k = np.searchsorted(ids, m.node_ids)
            prev = x[k]; known = ~np.isnan(prev[:, 0])
            if known.any() and np.abs(prev[known] - m.x[known]).max() > 1e-9 * scale:
                raise ValueError("merge: the same node ID has different coordinates in two meshes")
            x[k] = m.x
        if dims == {0}:
            return cls.points(x, ids, name)
        blocks, parts, seen = [], [], set()
        for p, m in enumerate(meshes):
            k = np.searchsorted(ids, m.node_ids)
            for b in m.blocks:
                conn = k[b.conn]
                keys = [(b.etype.name, tuple(sorted(c))) for c in conn.tolist()]
                new = np.array([key not in seen for key in keys], bool)
                seen.update(keys)
                if new.any():
                    blocks.append(ElementBlock(b.etype, conn[new], None if b.ids is None else np.asarray(b.ids)[new]))
                    parts.append(p if m.parts is None else 1000 * p + m.parts[m.blocks.index(b)])
        return cls(x, blocks, ids, name, parts)

    @classmethod
    def points(cls, coords, node_ids=None, name=""):
        """0D interface (node-to-surface, node-to-line connections)."""
        return cls(coords, None, node_ids, name)

    @classmethod
    def from_global(cls, coords_by_id: dict, elements: dict, name=""):
        """Build from global node IDs: ``coords_by_id {id: xyz}`` and
        ``elements {type_name: [[id, id, ...], ...]}``."""
        used = sorted({i for conn in elements.values() for e in conn for i in e})
        loc = {g: k for k, g in enumerate(used)}
        X = np.array([coords_by_id[g] for g in used], float)
        blocks = [ElementBlock(element_type(t), [[loc[g] for g in e] for e in conn])
                  for t, conn in elements.items() if len(conn)]
        return cls(X, blocks, np.array(used), name)

    # -- properties -----------------------------------------------------------
    @property
    def n(self):
        return len(self.x)

    @property
    def dim(self):
        """Topological dimension (max over blocks)."""
        return max(b.etype.dim for b in self.blocks)

    def element_size(self):
        hs = []
        for b in self.blocks:
            if b.etype.dim == 0:
                continue
            X = self.x[b.conn]
            hs.append(np.linalg.norm(X - np.roll(X, 1, axis=1), axis=2).ravel())    # all edges
        if not hs:
            d, _ = cKDTree(self.x).query(self.x, k=min(2, self.n))
            return float(np.median(d[:, -1])) if self.n > 1 else 1.0
        return float(np.mean(np.concatenate(hs)))

    def node_size(self):
        """Largest edge of the elements around each node (per node)."""
        h = np.full(self.n, self.element_size())
        for b in self.blocks:
            if b.etype.dim == 0:
                continue
            X = self.x[b.conn]
            e = np.linalg.norm(X - np.roll(X, 1, axis=1), axis=2).max(axis=1)
            np.maximum.at(h, b.conn.ravel(), np.repeat(e, b.conn.shape[1]))
        return h

    # -- geometry ------------------------------------------------------------
    def _centres(self):
        if self._tree is None:
            cs, owner = [], []
            for k, b in enumerate(self.blocks):
                cs.append(self.x[b.conn].mean(axis=1))
                owner += [(k, e) for e in range(len(b.conn))]
            self._owner = np.array(owner)
            self._tree = cKDTree(np.vstack(cs))
        return self._tree, self._owner

    def project(self, points, n_candidates=9, iters=15, backend=None):
        """Closest point on the mesh for each query point (Gauss-Newton on each
        candidate element, natural coordinates clamped to the reference domain).
        Uses the C++ backend when available."""
        from . import backend as _be
        p = np.atleast_2d(np.asarray(points, float))
        tree, owner = self._centres()
        k = min(n_candidates, len(owner))
        _, cand = tree.query(p, k=k)
        cand = np.asarray(cand).reshape(len(p), k)
        best = np.full(len(p), np.inf); bb = np.zeros(len(p), int); be = np.zeros(len(p), int)
        bxi = [None] * len(p)
        for kb, b in enumerate(self.blocks):
            et = b.etype
            sel = owner[cand][..., 0] == kb                                # (m, k)
            if not sel.any():
                continue
            rows, cols = np.nonzero(sel)
            el = owner[cand[rows, cols], 1]
            X = self.x[b.conn[el]]                                         # (q, nn, 3)
            xi, d = _be.project_on_elements(et, X, p[rows], iters=iters, prefer=backend)
            for r, e_, x_, d_ in zip(rows, el, xi, d):
                if d_ < best[r]:
                    best[r], bb[r], be[r], bxi[r] = d_, kb, e_, x_
        nodes, Ns, foot = [], [], np.zeros_like(p)
        for i in range(len(p)):
            b = self.blocks[bb[i]]
            N, _ = b.etype.shape(bxi[i])
            nodes.append(b.conn[be[i]]); Ns.append(N)
            foot[i] = N @ self.x[b.conn[be[i]]]
        return Projection(bb, be, bxi, nodes, Ns, best, foot)

    def mass(self, lumped=False):
        """Consistent (or lumped) scalar mass on the manifold (length / area /
        volume measure). For a 0D mesh, the identity (unit weights)."""
        if self.dim == 0:
            return np.eye(self.n)
        rows, cols, vals = [], [], []
        for b in self.blocks:
            et = b.etype
            if et.dim != self.dim:
                continue
            P, W = et.quadrature(2)
            X = self.x[b.conn]
            for xi, w in zip(P, W):
                N, dN = et.shape(xi)
                J = np.einsum("eai,aj->eij", X, dN)                        # (ne, 3, dim)
                meas = np.sqrt(np.linalg.det(np.einsum("eij,eik->ejk", J, J)))
                Me = (w * meas)[:, None, None] * np.outer(N, N)[None]
                rows.append(np.repeat(b.conn, et.nnodes, 1).ravel())
                cols.append(np.tile(b.conn, (1, et.nnodes)).ravel())
                vals.append(Me.ravel())
        M = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(self.n, self.n)).toarray()
        return np.diag(M.sum(1)) if lumped else M

    def quadrature_points(self, nsub=2, order=2):
        """Points, weights (measure) and (block, element, N) for integrating
        over this mesh, with ``nsub`` sub-divisions per parametric direction
        (line/quad) for accuracy on non-matching meshes."""
        out_x, out_w, out_nodes, out_N = [], [], [], []
        for b in self.blocks:
            et = b.etype
            if et.dim != self.dim or et.dim == 0:
                continue
            P, W = subdivided_rule(et, nsub, order)
            N, dN = et.shape(P)                                           # (ng, nn), (ng, nn, dim)
            X = self.x[b.conn]
            xg = np.einsum("ga,eai->egi", N, X)
            J = np.einsum("eai,gaj->egij", X, dN)
            meas = np.sqrt(np.linalg.det(np.einsum("egij,egik->egjk", J, J)))
            out_x.append(xg.reshape(-1, 3)); out_w.append((meas * W[None]).ravel())
            out_nodes.append(np.repeat(b.conn, len(P), axis=0)); out_N.append(np.tile(N, (len(X), 1)))
        if self.dim == 0:
            return self.x.copy(), np.ones(self.n), [np.array([i]) for i in range(self.n)], [np.ones(1)] * self.n
        nodes = np.concatenate(out_nodes) if len({a.shape[1] for a in out_nodes}) == 1 else \
            [r for a in out_nodes for r in a]
        Ns = np.concatenate(out_N) if len({a.shape[1] for a in out_N}) == 1 else [r for a in out_N for r in a]
        return np.vstack(out_x), np.concatenate(out_w), nodes, Ns

    def subset(self, node_mask):
        """Mesh restricted to the elements whose nodes are all in ``node_mask``.
        Nodes no longer used by any element are dropped (a node with no
        element has no measure: zero lumped mass); for a 0D mesh, the masked
        points."""
        keep = np.asarray(node_mask, bool)
        if self.dim == 0:
            return InterfaceMesh.points(self.x[keep], self.node_ids[keep], self.name)
        kept = [(b, keep[b.conn].all(axis=1), None if self.parts is None else self.parts[i])
                for i, b in enumerate(self.blocks) if b.etype.dim > 0]
        used = np.zeros(self.n, bool)
        for b, ok, _ in kept:
            used[b.conn[ok].ravel()] = True
        newid = -np.ones(self.n, int); newid[used] = np.arange(used.sum())
        blocks = [ElementBlock(b.etype, newid[b.conn[ok]], None if b.ids is None else b.ids[ok])
                  for b, ok, _ in kept if ok.any()]
        parts = None if self.parts is None else [p for b, ok, p in kept if ok.any()]
        if not blocks:
            return InterfaceMesh.points(self.x[keep], self.node_ids[keep], self.name)
        return InterfaceMesh(self.x[used], blocks, self.node_ids[used], self.name, parts)

    def __repr__(self):
        types = ", ".join(f"{len(b.conn)} {b.etype.name}" for b in self.blocks)
        return f"InterfaceMesh({self.name!r}, {self.n} nodes, dim={self.dim}: {types})"


def subdivided_rule(et, nsub, order):
    P, W = et.quadrature(order)
    if nsub <= 1 or et.name not in ("line2", "quad4"):
        return P, W
    edges = np.linspace(-1, 1, nsub + 1); c = 0.5 * (edges[:-1] + edges[1:]); h = 1.0 / nsub
    if et.name == "line2":
        return np.concatenate([cx + h * P for cx in c]), np.tile(W * h, nsub)
    Pq = [np.array([cx, cy]) + h * P for cy in c for cx in c]
    return np.vstack(Pq), np.tile(W * h * h, nsub * nsub)
