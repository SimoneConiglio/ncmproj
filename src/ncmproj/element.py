"""Baseline: consistent nearest-element (shape function) projection on
linear triangles, for comparison with WACA/MCN.  Discontinuous across element
edges for off-surface points; moment-exact only for points on the surface."""
import numpy as np
from scipy.spatial import cKDTree

from .waca import _as3d


class ElementProjection:
    def __init__(self, target_points, triangles):
        self.X = _as3d(target_points)
        self.T = np.asarray(triangles, int)
        self._tree = cKDTree(self.X[self.T].mean(axis=1))

    def _project(self, p, tri, ):
        a, b, c = self.X[tri]
        e1, e2 = b - a, c - a
        n = np.cross(e1, e2)
        q = p - np.dot(p - a, n) / np.dot(n, n) * n
        G = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
        l1, l2 = np.linalg.solve(G, [e1 @ (q - a), e2 @ (q - a)])
        lam = np.array([1 - l1 - l2, l1, l2])
        lam_c = np.clip(lam, 0, None); lam_c /= lam_c.sum()
        dist = np.linalg.norm(p - lam_c @ self.X[tri])
        return lam_c, dist

    def stencil(self, source_points, n_candidates=8):
        xs = _as3d(source_points)
        _, cand = self._tree.query(xs, k=min(n_candidates, len(self.T)))
        cand = np.atleast_2d(cand).reshape(len(xs), -1)
        idx = np.zeros((len(xs), 3), int); w = np.zeros((len(xs), 3))
        for i, p in enumerate(xs):
            best = None
            for e in cand[i]:
                lam, d = self._project(p, self.T[e])
                if best is None or d < best[0]:
                    best = (d, e, lam)
            idx[i], w[i] = self.T[best[1]], best[2]
        return idx, w

    def transfer_loads(self, source_points, source_forces):
        idx, w = self.stencil(source_points)
        F = np.asarray(source_forces, float)
        out = np.zeros_like(self.X)
        np.add.at(out, idx.ravel(), (w[..., None] * F[:, None, :]).reshape(-1, 3))
        return out
