"""Feature edges and smooth patches of a master surface.

On a surface with sharp edges (a U or L profile, a box), a neighbourhood
measured with the Euclidean distance crosses the edges and, for a narrow
profile, the gap between facing flanges: an RBF or a correction pattern then
couples a slave node to master nodes of another face. The master is split into
smooth patches along its feature edges (dihedral angle above
``feature_angle``); a slave node may only use the nodes of the patches nearest
to it (a node on a feature edge is equidistant to both sides and keeps both).

A smooth fillet merges the flanges into one patch, so the patch split alone no
longer separates them. The detour test closes that hole: a master node within
the search radius of a slave node is dropped when its distance along the
master surface (shortest path on the element graph, from the projection of the
slave node) exceeds ``detour_ratio`` times its straight-line distance. Across
the gap of a U the path goes around the bottom and the ratio is large; around a
convex or concave corner it stays below sqrt(2).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .mesh import ElementBlock, InterfaceMesh


def face_normals(mesh: InterfaceMesh) -> list[np.ndarray]:
    """Unit normal of every face of each 2D block (diagonal cross product)."""
    out = []
    for b in mesh.blocks:
        X = mesh.x[b.conn]
        if b.etype.name == "quad4":
            n = np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 1])
        else:
            n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        out.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300))
    return out


def smooth_patches(mesh: InterfaceMesh, feature_angle: float = 30.0) -> list[np.ndarray]:
    """Patch id of every face (one array per block): faces joined across the
    edges whose dihedral angle is below ``feature_angle`` (degrees). The angle
    is measured between unsigned normals, so inconsistently oriented faces are
    not split."""
    if mesh.dim != 2:
        return [np.zeros(len(b.conn), int) for b in mesh.blocks]
    normals = face_normals(mesh)
    faces = [(k, e) for k, b in enumerate(mesh.blocks) for e in range(len(b.conn))]
    fid = {f: i for i, f in enumerate(faces)}
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    edges = {}
    for k, b in enumerate(mesh.blocks):
        nn = b.conn.shape[1]
        for e, c in enumerate(b.conn):
            for a in range(nn):
                edges.setdefault(tuple(sorted((c[a], c[(a + 1) % nn]))), []).append((k, e))
    cos_lim = np.cos(np.radians(feature_angle))
    for owners in edges.values():
        for f1, f2 in zip(owners, owners[1:]):
            if abs(normals[f1[0]][f1[1]] @ normals[f2[0]][f2[1]]) >= cos_lim:
                parent[find(fid[f1])] = find(fid[f2])
    roots = {r: i for i, r in enumerate(sorted({find(i) for i in range(len(faces))}))}
    out = [np.zeros(len(b.conn), int) for b in mesh.blocks]
    for i, (k, e) in enumerate(faces):
        out[k][e] = roots[find(i)]
    return out


def element_graph(mesh: InterfaceMesh):
    """Sparse graph of the master nodes: every pair of nodes of an element,
    weighted by its length (element diagonals included, so a path on a quad
    mesh overestimates the surface distance by a few percent only)."""
    rows, cols = [], []
    for b in mesh.blocks:
        nn = b.conn.shape[1]
        for a in range(nn):
            for c in range(a + 1, nn):
                rows.append(b.conn[:, a]); cols.append(b.conn[:, c])
    pairs = np.unique(np.sort(np.c_[np.concatenate(rows), np.concatenate(cols)], axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]       # shared edges once: a COO duplicate would add its length
    r, c = pairs[:, 0], pairs[:, 1]
    w = np.maximum(np.linalg.norm(mesh.x[r] - mesh.x[c], axis=1), 1e-300)
    return coo_matrix((w, (r, c)), shape=(mesh.n, mesh.n)).tocsr()


def detour_nodes(master: InterfaceMesh, slave_x, radius: float, detour_ratio: float = 1.5) -> list[np.ndarray]:
    """Master nodes within ``radius`` of each slave point whose distance along
    the master surface exceeds ``detour_ratio`` x their straight distance
    (the nodes reached across a gap); one sorted array per slave point."""
    x = np.atleast_2d(np.asarray(slave_x, float))
    if master.dim not in (1, 2):
        return [np.zeros(0, int)] * len(x)
    graph = element_graph(master)
    pr = master.project(x)
    tree = cKDTree(master.x)
    tol = 1e-6 * master.element_size()
    limit = detour_ratio * radius + 2 * master.element_size()
    cache: dict[tuple, np.ndarray] = {}
    out = []
    for j, xj in enumerate(x):
        near = np.array(tree.query_ball_point(xj, radius), int)
        if len(near) == 0:
            out.append(np.zeros(0, int)); continue
        seeds = np.asarray(pr.nodes[j])
        key = tuple(seeds)
        if key not in cache:
            cache[key] = dijkstra(graph, directed=False, indices=seeds, limit=limit)
        foot = pr.foot[j]
        geo = (np.linalg.norm(master.x[seeds] - foot, axis=1)[:, None] + cache[key][:, near]).min(axis=0)
        # both distances from the foot point: the normal gap of the slave
        # point is common to both paths and must not count as a detour
        straight = np.linalg.norm(master.x[near] - foot, axis=1)
        out.append(np.sort(near[geo > detour_ratio * straight + tol]))
    return out


def _patch_allowed(master, slave_x, feature_angle, rel_tol):
    """Nodes of the smooth patches whose
    distance to the point is within ``rel_tol`` x element size of the nearest
    one. ``None`` when the master has a single smooth patch (no restriction)."""
    if feature_angle is None or master.dim != 2:
        return None
    patch = smooth_patches(master, feature_angle)
    n_patch = 1 + max(int(p.max()) for p in patch if len(p))
    if n_patch == 1:
        return None
    x = np.atleast_2d(np.asarray(slave_x, float))
    dist = np.full((len(x), n_patch), np.inf)
    nodes_of = []
    for p in range(n_patch):
        blocks = [ElementBlock(b.etype, b.conn[patch[k] == p]) for k, b in enumerate(master.blocks) if (patch[k] == p).any()]
        sub = InterfaceMesh(master.x, blocks, master.node_ids)
        dist[:, p] = sub.project(x).dist
        nodes_of.append(np.unique(np.concatenate([b.conn.ravel() for b in blocks])))
    tol = rel_tol * master.element_size()
    near = dist <= dist.min(axis=1, keepdims=True) + tol
    return [np.unique(np.concatenate([nodes_of[p] for p in np.nonzero(row)[0]])) for row in near]


def allowed_master_nodes(master: InterfaceMesh, slave_x, feature_angle: float | None = 30.0,
                         rel_tol: float = 1e-6, radius: float | None = None,
                         detour_ratio: float | None = 1.5) -> list[np.ndarray] | None:
    """Master nodes each slave point may use: the nodes of the smooth patches
    nearest to it (within ``rel_tol`` x element size), minus, when ``radius``
    is given, the nodes within ``radius`` reached only by a detour
    (:func:`detour_nodes`). ``None`` when nothing is restricted."""
    x = np.atleast_2d(np.asarray(slave_x, float))
    allowed = _patch_allowed(master, x, feature_angle, rel_tol)
    if radius is None or detour_ratio is None or master.dim not in (1, 2):
        return allowed
    dropped = detour_nodes(master, x, radius, detour_ratio)
    if not any(len(d) for d in dropped):
        return allowed
    base = allowed if allowed is not None else [np.arange(master.n)] * len(x)
    return [np.setdiff1d(a, d, assume_unique=True) if len(d) else a for a, d in zip(base, dropped)]
