r"""Interface projection operators between non-matching surfaces.

All operators are returned at *node* level (``n_slave x n_master``); use
:func:`expand` to get the DOF-level operator (``⊗ I_3``).  The naming follows
the paper: :math:`u_{Γ_2} = Π_{21} u_{Γ_1}` (Γ1 master, Γ2 slave).
"""
import numpy as np
from scipy.linalg import solve

from .interface import quad_shape


def expand(P, ndim=3):
    """Node-level operator -> DOF-level operator (DOF order: node-major)."""
    return np.kron(np.asarray(P), np.eye(ndim))


def wendland(r, rs):
    """Compactly supported B&W / Wendland C2 RBF (eq. 30)."""
    q = np.asarray(r) / rs
    return np.where(q < 1, (1 - q) ** 4 * (1 + 4 * q), 0.0)


# -- elimination (node to segment) ------------------------------------------
def rbf(slave, master, radius=None, relocalized=True):
    """RBF interpolation (eq. 24-30); ``relocalized`` rescales rows so that
    eq. (22) holds (RL-RBF, Deparis et al.)."""
    if radius is None:
        radius = 3.0 * master.element_size()
    d11 = np.linalg.norm(master.x[:, None] - master.x[None], axis=-1)
    d21 = np.linalg.norm(slave.x[:, None] - master.x[None], axis=-1)
    Phi, Psi = wendland(d11, radius), wendland(d21, radius)
    P = solve(Phi, Psi.T, assume_a="sym").T            # Ψ Φ^{-1}
    if relocalized:
        P = P / P.sum(axis=1, keepdims=True)
    return P


def esf(slave, master, tol=np.inf):
    """Element Shape Function interpolation (eq. 31, 35)."""
    e, N, d = master.project(slave.x)
    P = np.zeros((slave.n, master.n))
    keep = d <= tol
    rows = np.repeat(np.arange(slave.n)[keep], 4)
    np.add.at(P, (rows, master.quads[e[keep]].ravel()), N[keep].ravel())
    return P


# -- weighted residual (segment to segment) ---------------------------------
def mortar_mass(slave, master, nsub=4):
    r"""Coupling mass matrix :math:`M_{21}` (eq. 39).

    The integral over Γ2 is evaluated with 2x2 Gauss points on an
    ``nsub x nsub`` subdivision of each slave quad; each Gauss point is
    projected on the master surface to evaluate the master shape functions.
    This replaces the exact polygon-clipping of the paper and converges to it
    as ``nsub`` grows.
    """
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    edges = np.linspace(-1, 1, nsub + 1)
    c = 0.5 * (edges[:-1] + edges[1:]); h = 1.0 / nsub
    pts = np.array([[cx + h * a, cy + h * b] for cy in c for cx in c for b in g for a in g])
    w = h * h
    N2, dN2 = quad_shape(pts)                             # (ng,4), (ng,4,2)
    X = slave.x[slave.quads]                              # (nq,4,3)
    xg = np.einsum("ga,qai->qgi", N2, X)
    t1 = np.einsum("ga,qai->qgi", dN2[..., 0], X)
    t2 = np.einsum("ga,qai->qgi", dN2[..., 1], X)
    a = np.linalg.norm(np.cross(t1, t2), axis=-1) * w     # (nq, ng)
    e1, N1, _ = master.project(xg.reshape(-1, 3))
    nq, ng = a.shape
    N1 = N1.reshape(nq, ng, 4); m_nodes = master.quads[e1].reshape(nq, ng, 4)
    M21 = np.zeros((slave.n, master.n))
    vals = a[:, :, None, None] * N2[None, :, :, None] * N1[:, :, None, :]
    rows = np.broadcast_to(slave.quads[:, None, :, None], vals.shape)
    cols = np.broadcast_to(m_nodes[:, :, None, :], vals.shape)
    np.add.at(M21, (rows.ravel(), cols.ravel()), vals.ravel())
    return M21


def common_traction_forces(slave, master, nsub=4):
    r"""Constant-traction nodal forces of both sides integrated over the
    *common* surface Γ2ʰ (the slave facets), as in the WRM/Mortar coupling
    matrix :math:`M_{21}`:

    .. math:: F_2[3i+d,s] = \int_{Γ_2^h} N^{(2)}_i (σ_s n_2)_d\,dΓ,\qquad
              F_1[3k+d,s] = \int_{Γ_2^h} N^{(1)}_k(P x)\,(σ_s n_2)_d\,dΓ,

    with :math:`P x` the projection of the slave Gauss point on Γ1ʰ.
    Returns ``(F2 (3 n_s, 6), F1 (3 n_m, 6))``.
    """
    V = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    edges = np.linspace(-1, 1, nsub + 1)
    c = 0.5 * (edges[:-1] + edges[1:]); h = 1.0 / nsub
    pts = np.array([[cx + h * a, cy + h * b] for cy in c for cx in c for b in g for a in g])
    N2, dN2 = quad_shape(pts)
    X = slave.x[slave.quads]
    xg = np.einsum("ga,qai->qgi", N2, X)
    nA = np.cross(np.einsum("ga,qai->qgi", dN2[..., 0], X),
                  np.einsum("ga,qai->qgi", dN2[..., 1], X)) * h * h     # (nq, ng, 3)
    e1, N1, _ = master.project(xg.reshape(-1, 3))
    nq, ng = nA.shape[:2]
    N1 = N1.reshape(nq, ng, 4); m_nodes = master.quads[e1].reshape(nq, ng, 4)
    F2 = np.zeros((slave.n, 3, 6)); F1 = np.zeros((master.n, 3, 6))
    for s_, (a, b) in enumerate(V):
        t = np.zeros_like(nA)
        t[..., a] += nA[..., b]
        if a != b:
            t[..., b] += nA[..., a]
        v2 = N2[None, :, :, None] * t[:, :, None, :]                  # (nq,ng,4,3)
        np.add.at(F2[:, :, s_], np.broadcast_to(slave.quads[:, None, :], v2.shape[:3]).ravel(),
                  v2.reshape(-1, 3))
        v1 = N1[..., None] * t[:, :, None, :]
        np.add.at(F1[:, :, s_], m_nodes.ravel(), v1.reshape(-1, 3))
    return F2.reshape(-1, 6), F1.reshape(-1, 6)


def wrm(slave, master, nsub=4):
    """Weighted Residual Method / Mortar operator Π21 = M2^{-1} M21 (eq. 40)."""
    return solve(slave.mass(), mortar_mass(slave, master, nsub), assume_a="sym")


def lumped_mortar(slave, master, nsub=4):
    r"""Lumped mortar :math:`Π_{21} = S_2^{-1} M_{21}`: each slave node takes
    the shape-function weighted average of the master field over its support
    (row sums are 1 since :math:`M_{21} 1 = S_2 1`)."""
    M21 = mortar_mass(slave, master, nsub)
    return M21 / M21.sum(axis=1, keepdims=True)


# -- proposed: WACA ----------------------------------------------------------
def waca(base, slave, master):
    r"""Weighted Average Continuity Approach (eq. 62-66).

    Continuity is imposed on the shape-function weighted averages
    :math:`\bar u_{Γ_2} = Π_{21} \bar u_{Γ_1}`, giving
    :math:`Π^*_{21} = M_2^{-1} S_2 Π_{21} S_1^{-1} M_1` with ``S`` the
    lumped (row-sum) masses.  ``base`` is any node-to-segment Π21 (e.g. RL-RBF).
    """
    M1, M2 = master.mass(), slave.mass()
    S1, S2 = M1.sum(axis=1), M2.sum(axis=1)
    return solve(M2, (S2[:, None] * base / S1[None, :]) @ M1, assume_a="sym")


# -- Internodes --------------------------------------------------------------
def internodes_q(pi_ms, master, slave):
    r"""Internodes force operator :math:`Q_{12} = M_1 Π_{12} M_2^{-1}` (eq. 60),
    with ``pi_ms`` the interpolation from slave (Γ2) to master (Γ1)."""
    M1, M2 = master.mass(), slave.mass()
    return solve(M2, (M1 @ pi_ms).T, assume_a="sym").T
