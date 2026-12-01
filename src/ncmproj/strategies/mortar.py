"""Segment-to-segment (weighted residual / mortar) strategies, eq. (36)-(41)."""
import numpy as np
from scipy.linalg import solve
from scipy.sparse import coo_matrix

from .base import InterpolationStrategy, register
from .projection import ProjectionStrategy


def coupling_mass(slave, master, nsub=4):
    r"""M21[i, k] = ∫_{Γ2} N_i^{(2)} N_k^{(1)}(P x) dΓ: slave quadrature points
    projected on the master. Works for 1D or 2D slaves on 1D/2D/3D masters."""
    xg, w, nodes2, N2 = slave.quadrature_points(nsub=nsub)
    pr = master.project(xg)
    rows, cols, vals = [], [], []
    for g in range(len(xg)):
        n2, v2 = nodes2[g], N2[g]
        n1, v1 = pr.nodes[g], pr.N[g]
        rows.append(np.repeat(n2, len(n1))); cols.append(np.tile(n1, len(n2)))
        vals.append(w[g] * np.outer(v2, v1).ravel())
    return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(slave.n, master.n)).toarray()


@register("mortar", "wrm")
class MortarStrategy(InterpolationStrategy):
    """Π = M2^{-1} M21 (L2 projection on the slave space). For a 0D slave
    (points) there is nothing to integrate: falls back to projection."""

    def __init__(self, nsub=4):
        self.nsub: int = nsub

    def build(self, slave, master):
        if slave.dim == 0:
            return ProjectionStrategy().build(slave, master)
        return solve(slave.mass(), coupling_mass(slave, master, self.nsub), assume_a="sym")


@register("lumped-mortar", "lm")
class LumpedMortarStrategy(InterpolationStrategy):
    """Π = S2^{-1} M21 (lumped slave mass): local, rows sum to one."""

    def __init__(self, nsub=4):
        self.nsub: int = nsub

    def build(self, slave, master):
        if slave.dim == 0:
            return ProjectionStrategy().build(slave, master)
        M21 = coupling_mass(slave, master, self.nsub)
        return M21 / M21.sum(axis=1, keepdims=True)
