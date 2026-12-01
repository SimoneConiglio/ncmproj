r"""Derivatives of the interface operator with respect to node positions.

For optimisation (shape / position variables) the operator provides

* ``jvp(dx_slave, dx_master)`` -> dΠ (sparse, DOF level): directional derivative;
* ``vjp(G)`` -> (g_slave, g_master): gradient of the scalar ⟨G, Π⟩ = Σ G_ij Π_ij
  with respect to all node coordinates (reverse mode);
* ``linear_operator(u_master)``: the matrix-free Jacobian
  ``dx ↦ (∂Π/∂x · dx) u_master`` as a :class:`scipy.sparse.linalg.LinearOperator`
  whose ``rmatvec`` is the adjoint (``w ↦ ∇_x (wᵀ Π u_master)``).

Analytic derivatives are implemented for the projection (ESF) and RBF
strategies without correction (implicit differentiation of the closest-point
condition; frozen RBF radius).  Every other combination (mortar, WACA,
corrections) uses central finite differences that replay the build: JVP costs
2 builds, VJP 6 (n_s + n_m) builds -- use the analytic strategies or the JVP
(forward) mode for large problems.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, identity, kron
from scipy.sparse.linalg import LinearOperator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .interface_operator import InterfaceOperator

from .strategies.projection import ProjectionStrategy
from .strategies.rbf import RBFStrategy, wendland, wendland_prime


def _node_to_dof(Pn):
    return kron(csr_matrix(Pn), identity(3), format="csr")


def _dof_to_node(G):
    """Node-level reduction Gn[j, m] = Σ_d G[3j+d, 3m+d] (Π = P ⊗ I3)."""
    G = G.tocoo() if hasattr(G, "tocoo") else coo_matrix(np.asarray(G))
    keep = (G.row % 3) == (G.col % 3)
    return coo_matrix((G.data[keep], (G.row[keep] // 3, G.col[keep] // 3)),
                      shape=(G.shape[0] // 3, G.shape[1] // 3)).toarray()


# -------------------------------------------------------------------------
# second derivatives of the shape functions (only bilinear / trilinear)
# -------------------------------------------------------------------------
def _d2N(et, xi):
    nn, d = et.nnodes, et.dim
    H = np.zeros((nn, d, d))
    if et.name == "quad4":
        s = et._n; H[:, 0, 1] = H[:, 1, 0] = s[:, 0] * s[:, 1] / 4
    elif et.name == "hex8":
        s = et._n
        for (i, j, k) in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            H[:, i, j] = H[:, j, i] = s[:, i] * s[:, j] * (1 + s[:, k] * xi[k]) / 8
    return H


def _free_basis(et, xi, tol=1e-9):
    """Tangent basis (d x f) of the free natural directions at xi (active set)."""
    d = et.dim
    if et.name in ("line2", "quad4", "hex8"):
        free = [k for k in range(d) if abs(xi[k]) < 1 - tol]
        return np.eye(d)[:, free]
    if et.name == "tri3":
        r, s = xi
        on = [r < tol, s < tol, r + s > 1 - tol]
        if sum(on) >= 2:
            return np.zeros((2, 0))
        if on[0]:
            return np.array([[0.0], [1.0]])
        if on[1]:
            return np.array([[1.0], [0.0]])
        if on[2]:
            return np.array([[1.0], [-1.0]]) / np.sqrt(2)
        return np.eye(2)
    if et.name == "tet4":
        return np.eye(3) if (xi > tol).all() and xi.sum() < 1 - tol else np.zeros((3, 0))
    return np.zeros((d, 0))


def _projection_terms(op):
    """Per slave row: (master nodes, N, dN, X, r, J, Minv-like K = T (T^T H T)^{-1} T^T)."""
    slave, master = op.slave, op.master
    pr = master.project(slave.x)
    out = []
    for j in range(slave.n):
        b = master.blocks[pr.block[j]]; et = b.etype
        nodes = pr.nodes[j]; xi = np.asarray(pr.xi[j], float)
        N, dN = et.shape(xi)
        X = master.x[nodes]
        if et.dim == 0:
            out.append((nodes, N, None, X, None, None, None)); continue
        J = X.T @ dN                                   # (3, d)
        r = N @ X - slave.x[j]
        H = J.T @ J + np.einsum("k,aij,ak->ij", r, _d2N(et, xi), X)
        T = _free_basis(et, xi)
        K = T @ np.linalg.pinv(T.T @ H @ T) @ T.T if T.shape[1] else np.zeros((et.dim, et.dim))
        out.append((nodes, N, dN, X, r, J, K))
    return out


class OperatorDerivative:
    """Derivatives of an :class:`~ncmproj.interface_operator.InterfaceOperator`."""

    def __init__(self, op: InterfaceOperator, fd_step: float = 1e-6):
        self.op: InterfaceOperator = op
        self.h = fd_step * max(np.ptp(np.vstack([op.slave.x, op.master.x]), axis=0).max(), 1e-300)
        s = op.strategy
        self.mode = "analytic" if (op.correction is None and isinstance(s, (ProjectionStrategy, RBFStrategy))
                                   and not (isinstance(s, ProjectionStrategy) and s.tol is not None)) else "fd"
        if isinstance(s, RBFStrategy):
            self._rs = s.radius(op.master)        # frozen radius

    # ---------------------------------------------------------------- JVP
    def jvp(self, dx_slave=None, dx_master=None):
        """Directional derivative dΠ (CSR, DOF level) for node moves
        ``dx_slave (n_s, 3)`` and ``dx_master (n_m, 3)`` (None = 0)."""
        ns, nm = self.op.slave.n, self.op.master.n
        ds = np.zeros((ns, 3)) if dx_slave is None else np.asarray(dx_slave, float).reshape(ns, 3)
        dm = np.zeros((nm, 3)) if dx_master is None else np.asarray(dx_master, float).reshape(nm, 3)
        if self.mode == "analytic":
            if isinstance(self.op.strategy, ProjectionStrategy):
                return _node_to_dof(self._jvp_projection(ds, dm))
            return _node_to_dof(self._jvp_rbf(ds, dm))
        h = self.h
        xs, xm = self.op.slave.x, self.op.master.x
        Pp = self.op.rebuild(xs + h * ds, xm + h * dm).matrix
        Pm = self.op.rebuild(xs - h * ds, xm - h * dm).matrix
        return ((Pp - Pm) / (2 * h)).tocsr()

    def _jvp_projection(self, ds, dm):
        rows, cols, vals = [], [], []
        for j, (nodes, N, dN, X, r, J, K) in enumerate(_projection_terms(self.op)):
            if dN is None:
                continue
            dX = dm[nodes]
            dg = -J.T @ ds[j] + dN.T @ (dX @ r) + J.T @ (N @ dX)       # (d,)
            dxi = -K @ dg
            rows += [j] * len(nodes); cols += list(nodes); vals += list(dN @ dxi)
        return coo_matrix((vals, (rows, cols)), shape=(self.op.slave.n, self.op.master.n)).tocsr()

    def _rbf_parts(self):
        s, m = self.op.slave.x, self.op.master.x
        rs = self._rs
        R11 = m[:, None] - m[None]; d11 = np.linalg.norm(R11, axis=-1)
        R21 = s[:, None] - m[None]; d21 = np.linalg.norm(R21, axis=-1)
        Phi, Psi = wendland(d11, rs), wendland(d21, rs)
        Phi_inv = np.linalg.inv(Phi)
        Q = Psi @ Phi_inv
        return R11, d11, R21, d21, Phi_inv, Q, rs

    def _jvp_rbf(self, ds, dm):
        R11, d11, R21, d21, Phi_inv, Q, rs = self._rbf_parts()
        with np.errstate(invalid="ignore", divide="ignore"):
            g11 = np.where(d11 > 0, wendland_prime(d11, rs) / d11, 0.0)
            g21 = np.where(d21 > 0, wendland_prime(d21, rs) / d21, 0.0)
        dPhi = g11 * np.einsum("ijk,ijk->ij", R11, dm[:, None] - dm[None])
        dPsi = g21 * np.einsum("ijk,ijk->ij", R21, ds[:, None] - dm[None])
        dQ = (dPsi - Q @ dPhi) @ Phi_inv
        if not self.op.strategy.relocalized:
            return csr_matrix(dQ)
        sum_ = Q.sum(1, keepdims=True)
        P = Q / sum_
        return csr_matrix((dQ - dQ.sum(1, keepdims=True) * P) / sum_)

    # ---------------------------------------------------------------- VJP
    def vjp(self, G):
        """Gradient of ⟨G, Π⟩ w.r.t. slave and master coordinates.
        ``G``: DOF-level (3n_s x 3n_m), dense or sparse. Returns
        ``(g_slave (n_s, 3), g_master (n_m, 3))``."""
        ns, nm = self.op.slave.n, self.op.master.n
        if self.mode == "analytic":
            Gn = _dof_to_node(G)
            if isinstance(self.op.strategy, ProjectionStrategy):
                return self._vjp_projection(Gn)
            return self._vjp_rbf(Gn)
        Gd = G.toarray() if hasattr(G, "toarray") else np.asarray(G)
        gs, gm = np.zeros((ns, 3)), np.zeros((nm, 3))
        for side, g, n in (("s", gs, ns), ("m", gm, nm)):
            for i in range(n):
                for k in range(3):
                    d = np.zeros((n, 3)); d[i, k] = 1
                    dP = self.jvp(d if side == "s" else None, d if side == "m" else None)
                    g[i, k] = np.sum(dP.multiply(Gd)) if hasattr(dP, "multiply") else np.sum(dP * Gd)
        return gs, gm

    def _vjp_projection(self, Gn):
        gs, gm = np.zeros((self.op.slave.n, 3)), np.zeros((self.op.master.n, 3))
        for j, (nodes, N, dN, X, r, J, K) in enumerate(_projection_terms(self.op)):
            if dN is None:
                continue
            c = dN.T @ Gn[j, nodes]                     # dJ/dxi
            lam = K @ c
            gs[j] += J @ lam
            np.add.at(gm, nodes, -np.outer(dN @ lam, r) - np.outer(N, J @ lam))
        return gs, gm

    def _vjp_rbf(self, Gn):
        R11, d11, R21, d21, Phi_inv, Q, rs = self._rbf_parts()
        if self.op.strategy.relocalized:
            ssum = Q.sum(1, keepdims=True); P = Q / ssum
            A = Gn / ssum - (np.sum(Gn * P, 1, keepdims=True) / ssum)
        else:
            A = Gn
        G_Psi = A @ Phi_inv
        G_Phi = -Q.T @ A @ Phi_inv
        with np.errstate(invalid="ignore", divide="ignore"):
            g11 = np.where(d11 > 0, wendland_prime(d11, rs) / d11, 0.0)
            g21 = np.where(d21 > 0, wendland_prime(d21, rs) / d21, 0.0)
        W21 = (G_Psi * g21)[..., None] * R21
        W11 = (G_Phi * g11)[..., None] * R11
        gs = W21.sum(1)
        gm = -W21.sum(0) + W11.sum(1) - W11.sum(0)
        return gs, gm

    # ---------------------------------------------------- matrix-free Jacobian
    def linear_operator(self, u_master, wrt="both"):
        """``dx ↦ (∂Π/∂x · dx) u_master`` (output 3n_s), matrix free.
        ``wrt``: 'slave', 'master' or 'both' (dx = [dx_slave, dx_master])."""
        u = np.asarray(u_master, float).ravel()
        ns, nm = self.op.slave.n, self.op.master.n
        nin = {"slave": 3 * ns, "master": 3 * nm, "both": 3 * (ns + nm)}[wrt]

        def split(x):
            if wrt == "slave":
                return x.reshape(ns, 3), None
            if wrt == "master":
                return None, x.reshape(nm, 3)
            return x[:3 * ns].reshape(ns, 3), x[3 * ns:].reshape(nm, 3)

        def mv(x):
            ds, dm = split(np.asarray(x, float).ravel())
            return self.jvp(ds, dm) @ u

        def rmv(w):
            G = coo_matrix(np.outer(np.asarray(w, float).ravel(), u))
            gs, gm = self.vjp(G)
            return {"slave": gs.ravel(), "master": gm.ravel(), "both": np.r_[gs.ravel(), gm.ravel()]}[wrt]

        return LinearOperator((3 * ns, nin), matvec=mv, rmatvec=rmv, dtype=float)
