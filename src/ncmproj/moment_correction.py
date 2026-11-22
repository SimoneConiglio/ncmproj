r"""A priori conservation of moments (paper section 3.5, eq. 70-77).

For each line ``k2`` of the DOF-level operator Π21 (slave DOF = node ``j``,
direction ``d``) the balance of resultant (eq. 22) and of moments about the
slave node :math:`P_j` (eq. 72-73) read

.. math:: (Π_{21})_{k_2} A_{k_2}^T = b^T,\qquad
          A_{k_2}^T = [\,\mathbf 1_{Γ_1}\;\; B_{k_2}],\qquad
          (B_{k_2})_{(k_1,n_d)} = (P_jP_i \times n_d^{(k_1)})_{n_d},

with :math:`b^T = [(\mathbf 1_{Γ_2})_{k_2}\;\; \mathbf 0]`.  The corrected line
is the closest one to the original (eq. 76):

.. math:: (Π_{21})^{(c)T}_{k_2} = (Π_{21})^T_{k_2}
          + A_{k_2}^T (A_{k_2}A_{k_2}^T)^{-1}(b - A_{k_2}(Π_{21})^T_{k_2}).
"""
import numpy as np

# Extension (affine / kinematic patch test)
# -----------------------------------------
# Rigid velocities v = t + w x x pass through Pi exactly iff eq. (22) and
# eq. (73) hold, so the moment correction is equivalent to a priori
# conservation of linear/angular momentum and rigid-body kinetic energy.
# Requiring every affine field v = t + G x to pass through exactly adds
# 9 - 3 = 6 conditions (symmetric part of G: constant strain rates):
#     sum_i Pi_{k2,(i,d1)} (x_i - x_j)_m = 0      for all d1, m,
# 12 conditions per line in total, solved with the same closed form (77).


def constraint_matrix(x_master, xj):
    """A_k2 (6 x 3 n1) for slave node at ``xj`` (shared by its 3 DOF lines)."""
    n1 = len(x_master)
    E = np.eye(3)
    ones = np.tile(E, (n1, 1))                                 # 1_Γ1 (3n1 x 3)
    r = x_master - xj                                          # P_j P_i
    B = np.cross(r[:, None, :], E[None, :, :]).reshape(3 * n1, 3)
    return np.hstack([ones, B]).T


def moment_correction(Pi, x_master, x_slave, rcond=1e-12):
    """Correct a DOF-level operator Π21 (3 n2 x 3 n1) so that every line
    satisfies eq. (75). Returns the corrected (dense) operator."""
    Pi = np.array(Pi, float, copy=True)
    x_master = np.asarray(x_master, float)
    b = np.vstack([np.eye(3), np.zeros((3, 3))])               # (6, 3): one col per d
    for j, xj in enumerate(np.asarray(x_slave, float)):
        A = constraint_matrix(x_master, xj)
        G = np.linalg.pinv(A @ A.T, rcond=rcond)
        rows = Pi[3 * j:3 * j + 3]                             # (3, 3n1)
        Pi[3 * j:3 * j + 3] = rows + (A.T @ G @ (b - A @ rows.T)).T
    return Pi


def moment_balance_residual(Pi, x_master, x_slave):
    """max |(Π21)_k2 A_k2^T - b^T| over all lines (0 for a corrected operator)."""
    b = np.vstack([np.eye(3), np.zeros((3, 3))])
    err = 0.0
    for j, xj in enumerate(np.asarray(x_slave, float)):
        A = constraint_matrix(np.asarray(x_master, float), xj)
        err = max(err, np.abs(A @ Pi[3 * j:3 * j + 3].T - b).max())
    return err


def affine_constraint_matrix(x_master, xj, scale=1.0):
    """A_k2 (12 x 3 n1): 3 translation rows + 9 first-moment rows
    (``(x_i - x_j)_m`` on the ``d1`` component), the latter divided by ``scale``."""
    n1 = len(x_master)
    r = (x_master - xj) / scale
    A = np.zeros((12, 3 * n1))
    for d1 in range(3):
        A[d1, d1::3] = 1.0
        for m in range(3):
            A[3 + 3 * d1 + m, d1::3] = r[:, m]
    return A


def _rhs(nrows):
    b = np.zeros((nrows, 3)); b[:3] = np.eye(3)
    return b


def kinematic_correction(Pi, x_master, x_slave, level="rigid", rcond=1e-10):
    """Closest operator (line by line, eq. 76-77) transmitting exactly

    * ``level="rigid"``: rigid motions (= the a priori moment correction),
    * ``level="affine"``: all affine fields ``t + G x`` (kinematic patch test).

    Constraints that are (numerically) dependent, e.g. normal-direction
    moments on a flat interface, are handled by the pseudo-inverse.
    """
    if level == "rigid":
        return moment_correction(Pi, x_master, x_slave)
    if level != "affine":
        raise ValueError(level)
    Pi = np.array(Pi, float, copy=True)
    x_master = np.asarray(x_master, float)
    L = np.ptp(x_master, axis=0).max() or 1.0
    b = _rhs(12)
    for j, xj in enumerate(np.asarray(x_slave, float)):
        A = affine_constraint_matrix(x_master, xj, L)
        G = np.linalg.pinv(A @ A.T, rcond=rcond)
        rows = Pi[3 * j:3 * j + 3]
        Pi[3 * j:3 * j + 3] = rows + (A.T @ G @ (b - A @ rows.T)).T
    return Pi


def reproduction_error(Pi, x_master, x_slave, kind="rigid", seed=0, trials=5):
    """max |Pi v_1 - v_2| / max|v_2| over random rigid or affine fields."""
    rng = np.random.default_rng(seed)
    xm, xs = np.asarray(x_master, float), np.asarray(x_slave, float)
    err = 0.0
    for _ in range(trials):
        t = rng.normal(size=3)
        if kind == "rigid":
            w = rng.normal(size=3)
            f = lambda x: t + np.cross(w, x)
        else:
            G = rng.normal(size=(3, 3))
            f = lambda x: t + x @ G.T
        v1, v2 = f(xm).ravel(), f(xs).ravel()
        err = max(err, np.abs(Pi @ v1 - v2).max() / np.abs(v2).max())
    return err
