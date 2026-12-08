"""Extending ncmproj: a new strategy (registry / factory) and a new correction
(composed with the built-in ones in a pipeline)."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

import ncmproj as ncm
from ncmproj.corrections import Correction, KinematicCorrection, Pipeline
from ncmproj.strategies import InterpolationStrategy, register


@register("nearest")
class NearestNodeStrategy(InterpolationStrategy):
    """Each slave node follows its nearest master node (node-level weights)."""

    def build(self, slave, master):
        _, j = cKDTree(master.x).query(slave.x)
        return csr_matrix((np.ones(slave.n), (np.arange(slave.n), j)), shape=(slave.n, master.n))


class Sparsify(Correction):
    """Drops the terms below ``threshold`` x the largest of their row, then
    rescales the rows to sum to one (rigid translations stay exact)."""

    def __init__(self, threshold=0.05):
        self.threshold = threshold

    def apply(self, Pi, slave, master):
        P = csr_matrix(Pi, copy=True)
        for r in range(P.shape[0]):
            a, b = P.indptr[r], P.indptr[r + 1]
            v = P.data[a:b]
            if len(v):
                v[np.abs(v) < self.threshold * np.abs(v).max()] = 0.0
                if v.sum():
                    v /= v.sum()
        P.eliminate_zeros()
        return P


def plate(n, z=0.0):
    x = np.linspace(0, 1, n + 1); X, Y = np.meshgrid(x, x)
    q = [[i + (n + 1) * j, i + 1 + (n + 1) * j, i + n + 2 + (n + 1) * j, i + n + 1 + (n + 1) * j]
         for j in range(n) for i in range(n)]
    return ncm.surface(np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)], quads=q)


master, slave = plate(4), plate(9, z=0.001)

# the new strategy is available by name, like the built-in ones
op = ncm.connect(master, slave, method="nearest", correction="rigid")
print("nearest + rigid:", op.check())

# a custom correction composed with the paper's moment correction (Composite)
op = ncm.connect(master, slave, method="rbf", correction=Pipeline(Sparsify(0.05), KinematicCorrection("rigid")))
print("rbf + sparsify + rigid:", op, op.check())
