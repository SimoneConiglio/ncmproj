"""The result object of a connection: the interface operator Π and its services."""
from __future__ import annotations

import time
from dataclasses import dataclass

from typing import TYPE_CHECKING, Optional

import numpy as np
from scipy.sparse import csr_matrix, issparse, kron, identity

if TYPE_CHECKING:
    from .corrections import Correction
    from .derivatives import OperatorDerivative
    from .mesh import InterfaceMesh
    from .strategies.base import InterpolationStrategy


@dataclass
class MPCEquation:
    """One multi-point constraint: u(slave, comp) - Σ coef · u(master, comp) = 0."""
    slave: int
    comp: int
    terms: list            # [(master_id, comp, coefficient), ...]


class InterfaceOperator:
    """Interface operator ``u_slave = Π u_master`` (DOF level, 3 translational
    DOFs per node, node-major ordering) built by a strategy and optional
    correction.  Forces travel back as ``f_master = Πᵀ f_slave`` (eq. 21).

    Attributes
    ----------
    slave, master : :class:`~ncmproj.mesh.InterfaceMesh`
    matrix : scipy CSR (3 n_s x 3 n_m)
    strategy, correction : the objects used (kept to rebuild / differentiate)
    timings : dict of build times (s)
    diagnostics : list of :class:`~ncmproj.diagnostics.Diagnostic` found before
        building (filled by :func:`ncmproj.connect`)
    """

    def __init__(self, slave: InterfaceMesh, master: InterfaceMesh, strategy: InterpolationStrategy,
                 correction: Optional[Correction] = None, drop_tol: float = 1e-14):
        self.slave: InterfaceMesh = slave
        self.master: InterfaceMesh = master
        self.strategy: InterpolationStrategy = strategy.freeze(slave, master)
        self.correction: Optional[Correction] = correction
        self.drop_tol: float = drop_tol
        self.timings: dict = {}
        self.diagnostics: list = []
        self.matrix: csr_matrix = self._build(slave, master)

    # -- building ------------------------------------------------------------
    def _build(self, slave, master):
        t0 = time.perf_counter()
        P = self.strategy.build(slave, master)
        t1 = time.perf_counter()
        P = csr_matrix(P) if not issparse(P) else P.tocsr()
        self.node_matrix = P
        Pi = kron(P, identity(3), format="csr")
        if self.correction is not None:
            Pi = self.correction.apply(Pi, slave, master)
            Pi = csr_matrix(Pi) if not issparse(Pi) else Pi.tocsr()
        t2 = time.perf_counter()
        self.timings = {"strategy": t1 - t0, "correction": t2 - t1}
        if self.drop_tol:
            Pi.data[np.abs(Pi.data) < self.drop_tol * max(np.abs(Pi.data).max(), 1e-300)] = 0
            Pi.eliminate_zeros()
        return Pi

    def rebuild(self, slave_x=None, master_x=None):
        """New operator for moved nodes (same topology, same frozen parameters)."""
        from copy import copy
        s, m = copy(self.slave), copy(self.master)
        if slave_x is not None:
            s.x = np.asarray(slave_x, float).reshape(-1, 3); s._tree = None
        if master_x is not None:
            m.x = np.asarray(master_x, float).reshape(-1, 3); m._tree = None
        op = object.__new__(type(self))
        op.slave, op.master, op.strategy, op.correction, op.drop_tol = s, m, self.strategy, self.correction, 0
        op.timings = {}
        op.diagnostics = self.diagnostics
        op.matrix = op._build(s, m)
        return op

    # -- use -----------------------------------------------------------------
    @property
    def shape(self):
        return self.matrix.shape

    def interpolate(self, u_master):
        """Slave displacements (n_s, 3) from master displacements (n_m, 3)."""
        return (self.matrix @ np.asarray(u_master, float).ravel()).reshape(-1, 3)

    def transfer(self, f_slave):
        """Master nodal forces (n_m, 3) equivalent to slave forces (n_s, 3)."""
        return (self.matrix.T @ np.asarray(f_slave, float).ravel()).reshape(-1, 3)

    def check(self):
        """Conservation diagnostics: max row-sum error (eq. 22) and max
        moment-balance error (eq. 73) over all lines."""
        P = self.matrix
        e_force, e_moment = 0.0, 0.0
        L = np.ptp(self.master.x, axis=0).max() or 1.0
        for j in range(self.slave.n):
            for d in range(3):
                row = P.getrow(3 * j + d)
                cols, vals = row.indices, row.data
                nodes, comp = cols // 3, cols % 3
                f = np.zeros(3); np.add.at(f, comp, vals)
                tgt = np.zeros(3); tgt[d] = 1
                e_force = max(e_force, np.abs(f - tgt).max())
                r = (self.master.x[nodes] - self.slave.x[j]) / L
                e = np.zeros((len(vals), 3)); e[np.arange(len(vals)), comp] = vals
                e_moment = max(e_moment, np.abs(np.cross(r, e).sum(0)).max())
        return {"force_balance": e_force, "moment_balance": e_moment,
                "nnz_fraction": P.nnz / (P.shape[0] * P.shape[1]),
                "nnz_per_row": P.nnz / max(P.shape[0], 1)}

    # -- export --------------------------------------------------------------
    def mpc_equations(self, tol=1e-10):
        """MPC equations, one per slave DOF with a non-empty row."""
        P = self.matrix.tocsr()
        sid, mid = self.slave.node_ids, self.master.node_ids
        out = []
        for r in range(P.shape[0]):
            a, b = P.indptr[r], P.indptr[r + 1]
            cols, vals = P.indices[a:b], P.data[a:b]
            keep = np.abs(vals) > tol
            if not keep.any():
                continue
            out.append(MPCEquation(int(sid[r // 3]), r % 3 + 1,
                                   [(int(mid[c // 3]), int(c % 3 + 1), float(v)) for c, v in zip(cols[keep], vals[keep])]))
        return out

    def rbe3_weights(self, tol=1e-10):
        """Per slave node: [(master_id, weight)] (node-level weights, for RBE3)."""
        P = self.node_matrix.tocsr()
        out = {}
        for j in range(P.shape[0]):
            a, b = P.indptr[j], P.indptr[j + 1]
            out[int(self.slave.node_ids[j])] = [(int(self.master.node_ids[c]), float(v))
                                                for c, v in zip(P.indices[a:b], P.data[a:b]) if abs(v) > tol]
        return out

    # -- derivatives -----------------------------------------------------------
    def derivative(self, fd_step: float = 1e-6) -> OperatorDerivative:
        """:class:`~ncmproj.derivatives.OperatorDerivative` (∂Π/∂x, matrix free)."""
        from .derivatives import OperatorDerivative
        return OperatorDerivative(self, fd_step)

    def __repr__(self):
        return (f"InterfaceOperator({self.slave.dim}D slave {self.slave.n} nodes -> {self.master.dim}D master "
                f"{self.master.n} nodes, strategy={self.strategy}, correction={self.correction}, nnz={self.matrix.nnz})")
