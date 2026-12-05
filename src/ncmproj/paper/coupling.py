r"""Two-subdomain tying with non-matching interfaces.

Elimination methods (RBF, ESF, WRM/Mortar, WACA) solve the symmetric reduced
system of eq. (23)/(69): with :math:`u = T q` where the slave interface DOFs
are :math:`u_{Γ_s} = Π\, u_{Γ_m}`, :math:`K_r = T^T K T`, :math:`f_r = T^T f`.

Internodes (eq. 61) uses the same kinematics but balances the interface
forces with :math:`Q` instead of :math:`Π^T`: :math:`K_r = L^T K T` where
``L`` equals ``T`` with the slave block replaced by :math:`Q^T`.
"""
import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, identity, issparse, lil_matrix
from scipy.sparse.linalg import spsolve


class Subdomain:
    def __init__(self, K, f, iface_nodes, fixed_dofs=()):
        self.K = csr_matrix(K)
        self.f = np.asarray(f, float)
        self.iface_nodes = np.asarray(iface_nodes, int)
        self.fixed = np.asarray(fixed_dofs, int)

    @property
    def ndof(self):
        return self.K.shape[0]

    @property
    def iface_dofs(self):
        return (3 * self.iface_nodes[:, None] + np.arange(3)).ravel()


def tie_operators(master, slave, Pi, Q=None):
    """Kinematic map ``T`` (u = T q) and test map ``L`` (``L = T`` for
    elimination methods, slave block ``Q^T`` for Internodes).

    Returns ``(T, L, indep)`` with ``indep`` the global DOFs kept in ``q``
    (global numbering: master DOFs first, then slave DOFs).
    """
    nm, ns = master.ndof, slave.ndof
    s_if = nm + slave.iface_dofs
    m_if = master.iface_dofs
    fixed = np.r_[master.fixed, nm + slave.fixed].astype(int)
    indep = np.setdiff1d(np.arange(nm + ns), np.r_[s_if, fixed])
    col = -np.ones(nm + ns, int); col[indep] = np.arange(len(indep))

    def build(block):
        T = lil_matrix((nm + ns, len(indep)))
        T[indep, np.arange(len(indep))] = 1.0
        if issparse(block):
            cb = block.tocoo(); rows, cols, vals = cb.row, cb.col, cb.data
        else:
            block = np.asarray(block); rows, cols = np.nonzero(block); vals = block[rows, cols]
        B = coo_matrix((vals, (s_if[rows], col[m_if[cols]])), shape=(nm + ns, len(indep)))
        return T.tocsr() + B.tocsr()

    T = build(Pi)
    L = T if Q is None else build(Q.T)
    return T, L, indep


def block_diag2(A, B):
    return bmat([[A, None], [None, B]]).tocsr()


def solve_tied(master, slave, Pi, Q=None):
    """Solve the static tied problem.

    Parameters
    ----------
    master, slave : :class:`Subdomain` (interface nodes ordered like the
        corresponding :class:`~ncmproj.interface.Surface`).
    Pi : (3 n_s, 3 n_m) DOF-level operator, ``u_slave_iface = Pi u_master_iface``.
    Q : optional (3 n_m, 3 n_s) Internodes force operator. If given, the
        interface balance is ``r_m + Q r_s = 0`` (non-symmetric system).

    Returns
    -------
    tuple
        ``(u_master, u_slave)``, the full displacement vectors.
    """
    K = block_diag2(master.K, slave.K)
    f = np.r_[master.f, slave.f]
    T, L, _ = tie_operators(master, slave, Pi, Q)
    q = spsolve((L.T @ K @ T).tocsc(), L.T @ f)
    u = T @ q
    return u[:master.ndof], u[master.ndof:]


def interface_residual(sub, u):
    """Interface internal force (residual) vector r_Γ (3 n_iface,)."""
    return (sub.K @ u - sub.f)[sub.iface_dofs]
