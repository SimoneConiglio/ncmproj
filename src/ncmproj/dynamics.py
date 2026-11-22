r"""Free-vibration (dynamic) benchmark for tied non-matching meshes.

Tied semi-discrete system (elimination: ``L = T``; Internodes: ``L != T``)

.. math:: L^T M T\,\ddot q + L^T K T\,q = 0,\qquad u = T q,

integrated with the trapezoidal (average acceleration) Newmark scheme, which
conserves the discrete energy of a symmetric linear system exactly.  The two
blocks are free-floating, so the exact solution conserves

* total energy  :math:`E = \tfrac12 \dot u^T M \dot u + \tfrac12 u^T K u`,
* linear momentum :math:`P = \sum_i (M\dot u)_i`,
* angular momentum :math:`H = \sum_i X_i \times (M\dot u)_i` (linearized).

Conservation of P and H holds iff the rigid velocity fields lie in the range
of ``T`` (``Pi`` reproduces rigid motions = a priori moment correction); E is
conserved by every elimination operator and not by Internodes.

:func:`kinetic_energy_error` measures the *a priori* kinetic energy error of
the tied model for rigid and affine velocity fields.
"""
import numpy as np
from scipy.sparse.linalg import splu

from .coupling import block_diag2, tie_operators


def newmark(Mr, Kr, q0, v0, dt, nsteps, callback):
    """Average-acceleration Newmark, ``callback(step, q, v)`` each step."""
    a0 = splu(Mr.tocsc()).solve(-(Kr @ q0))
    S = splu((Kr + (4.0 / dt ** 2) * Mr).tocsc())
    q, v, a = q0.copy(), v0.copy(), a0
    callback(0, q, v)
    for n in range(1, nsteps + 1):
        rhs = Mr @ ((4.0 / dt ** 2) * q + (4.0 / dt) * v + a)
        qn = S.solve(rhs)
        an = (4.0 / dt ** 2) * (qn - q) - (4.0 / dt) * v - a
        v = v + 0.5 * dt * (a + an)
        q, a = qn, an
        callback(n, q, v)


def invariants(M, K, X, u, v):
    p = (M @ v).reshape(-1, 3)
    E = 0.5 * v @ (M @ v) + 0.5 * u @ (K @ u)
    return E, p.sum(axis=0), np.cross(X, p).sum(axis=0)


def velocity_field(X, omega=(0.0, 0.0, 0.0), G=None, t=(0.0, 0.0, 0.0)):
    v = np.asarray(t, float) + np.cross(np.asarray(omega, float), X)
    if G is not None:
        v = v + X @ np.asarray(G, float).T
    return v.ravel()


def kinetic_energy_error(M, T, indep, X, field):
    """Relative error of the tied model kinetic energy for an initial
    velocity field sampled at the independent DOFs: ``q_dot = v[indep]``."""
    v = field(X)
    vt = T @ v[indep]
    ek, ekt = 0.5 * v @ (M @ v), 0.5 * vt @ (M @ vt)
    return abs(ekt - ek) / ek


def run_dynamic(master, slave, Mm, Ms, Xm, Xs, Pi, Q=None, v_init=None,
                t_end=2e-4, nsteps=400):
    """Integrate free vibration; returns dict of histories and drifts."""
    T, L, indep = tie_operators(master, slave, Pi, Q)
    M, K = block_diag2(Mm, Ms), block_diag2(master.K, slave.K)
    X = np.vstack([Xm, Xs])
    Mr, Kr = (L.T @ M @ T).tocsc(), (L.T @ K @ T).tocsc()
    v_full = v_init(X)
    q0, v0 = np.zeros(len(indep)), v_full[indep].copy()
    hist = []

    def cb(n, q, v):
        hist.append(invariants(M, K, X, T @ q, T @ v))

    newmark(Mr, Kr, q0, v0, t_end / nsteps, nsteps, cb)
    E = np.array([h[0] for h in hist])
    P = np.array([h[1] for h in hist]); H = np.array([h[2] for h in hist])
    ref = 0.5 * v_full @ (M @ v_full)
    p_ref = np.linalg.norm((M @ v_full).reshape(-1, 3).sum(0)) or 1.0
    h_ref = np.linalg.norm(np.cross(X, (M @ v_full).reshape(-1, 3)).sum(0)) or 1.0
    return dict(
        E=E, P=P, H=H,
        dE=100 * np.abs(E - E[0]).max() / E[0],
        dP=100 * np.linalg.norm(P - P[0], axis=1).max() / p_ref,
        dH=100 * np.linalg.norm(H - H[0], axis=1).max() / h_ref,
        Ek0=100 * abs(E[0] - ref) / ref,
    )
