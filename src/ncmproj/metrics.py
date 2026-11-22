"""Error measures of the paper (eq. 78-83), all in percent."""
import numpy as np


def _sum_and_moment(r, x):
    R = r.reshape(-1, 3)
    return R.sum(axis=0), np.cross(x, R).sum(axis=0)


def resultant_error(r1, r2):
    """E_R (eq. 78)."""
    R1, _ = _sum_and_moment(r1, np.zeros((len(r1) // 3, 3)))
    R2, _ = _sum_and_moment(r2, np.zeros((len(r2) // 3, 3)))
    return 100 * np.linalg.norm(R1 + R2) / np.linalg.norm(R1)


def moment_error(r1, x1, r2, x2):
    """E_M (eq. 78), moments about the origin."""
    _, M1 = _sum_and_moment(r1, x1)
    _, M2 = _sum_and_moment(r2, x2)
    return 100 * np.linalg.norm(M1 + M2) / np.linalg.norm(M1)


def compliance_error(r1, u1, r2, u2):
    """E_c (eq. 79): residual work at the interface."""
    return 100 * abs((r1 @ u1 + r2 @ u2) / (r1 @ u1))


def displacement_gap(u1, u2, pi12, pi21):
    """E_d (eq. 80) with DOF-level Π12 (Γ2->Γ1) and Π21 (Γ1->Γ2)."""
    return 100 * (np.linalg.norm(u1 - pi12 @ u2) / (2 * np.linalg.norm(u1))
                  + np.linalg.norm(u2 - pi21 @ u1) / (2 * np.linalg.norm(u2)))


def displacement_error(u, u_ref):
    """E_U (eq. 81): mean nodal relative displacement error on Γ1."""
    U, Ur = u.reshape(-1, 3), u_ref.reshape(-1, 3)
    return 100 * np.mean(np.linalg.norm(U - Ur, axis=1) / np.linalg.norm(Ur, axis=1))


def stress_errors(vm, vm_ref):
    """(E_S, E_sigma) (eq. 82-83): mean and max relative von Mises error."""
    e = np.abs(vm - vm_ref) / np.abs(vm_ref)
    return 100 * e.mean(), 100 * e.max()
