"""Element Shape Function (node-to-segment) projection, paper eq. (31)-(35)."""
import numpy as np
from scipy.sparse import csr_matrix

from .base import InterpolationStrategy, register


@register("projection", "esf", "node-to-segment")
class ProjectionStrategy(InterpolationStrategy):
    """Each slave node takes the master shape-function values at its closest
    point. Works for any slave dimension and master of dimension 1, 2 or 3
    (node-to-line, node-to-surface, node-in-volume).

    tol : slave nodes farther than ``tol`` from the master are left
          unconnected (zero row, eq. 35). ``None`` = always connect.
    """

    def __init__(self, tol=None):
        self.tol: float | None = tol

    def build(self, slave, master):
        self.check(slave, master)
        pr = master.project(slave.x)
        rows, cols, vals = [], [], []
        for i, (nodes, N, d) in enumerate(zip(pr.nodes, pr.N, pr.dist)):
            if self.tol is not None and d > self.tol:
                continue
            rows += [i] * len(nodes); cols += list(nodes); vals += list(N)
        self._projection = pr
        return csr_matrix((vals, (rows, cols)), shape=(slave.n, master.n))
