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
