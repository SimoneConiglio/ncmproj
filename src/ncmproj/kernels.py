"""Numerical kernels shared by the corrections (public, stable names).

Row (kinematic) constraints, kinematic bases, linear equilibrated stress
states and the constrained least-squares solvers of the a priori corrections
(paper eq. 70-77 and the extensions of this library). Used by
:mod:`ncmproj.corrections` and by the paper reproduction in
:mod:`ncmproj.paper`.
"""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, lsmr

def constraint_matrix(x_master, xj):
    """A_k2 (6 x 3 n1) for slave node at ``xj`` (shared by its 3 DOF lines)."""
    n1 = len(x_master)
    E = np.eye(3)
    ones = np.tile(E, (n1, 1))                                 # 1_Γ1 (3n1 x 3)
    r = x_master - xj                                          # P_j P_i
    B = np.cross(r[:, None, :], E[None, :, :]).reshape(3 * n1, 3)
    return np.hstack([ones, B]).T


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


def row_matrix(xm, xj, level, L):
    if level == "affine":
        return affine_constraint_matrix(xm, xj, L)
    A = constraint_matrix(xm, xj)
    A[3:] /= L
    return A


def kinematic_basis(x, level):
    """Fields reproduced by the row conditions, as columns (3n x 6 or 12)."""
    n = len(x)
    B = []
    for d in range(3):
        e = np.zeros(3); e[d] = 1.0
        B.append(np.tile(e, n))
    if level == "affine":
        for d in range(3):
            for m in range(3):
                v = np.zeros((n, 3)); v[:, d] = x[:, m]
                B.append(v.ravel())
    else:
        for w in np.eye(3):
            B.append(np.cross(w, x).ravel())
    return np.array(B).T


VOIGT = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]


def equilibrated_linear_states(c, L):
    """Basis of linear symmetric stress fields with div σ = 0.

    σ(x) = σ0 + Σ_m ((x - c)_m / L) S_m.  Returns ``(sig0 (ns,3,3), S (ns,3,3,3))``
    with ``S[s, m]`` the 3x3 gradient tensor along ``x_m``; ns = 6 + 15 = 21.
    """
    def sym(k):
        a, b = VOIGT[k]; E = np.zeros((3, 3)); E[a, b] = E[b, a] = 1.0
        return E
    # 18 linear coefficients (m, k); divergence: sum_m S_m[d, m] = 0
    Dv = np.zeros((3, 18))
    for m in range(3):
        for k in range(6):
            E = sym(k)
            for d in range(3):
                Dv[d, 6 * m + k] = E[d, m]
    _, sv, Vt = np.linalg.svd(Dv)
    null = Vt[np.sum(sv > 1e-12):]                              # (15, 18)
    sig0, S = [], []
    for k in range(6):
        sig0.append(sym(k)); S.append(np.zeros((3, 3, 3)))
    for v in null:
        sig0.append(np.zeros((3, 3)))
        S.append(np.array([sum(v[6 * m + k] * sym(k) for k in range(6)) for m in range(3)]))
    return np.array(sig0), np.array(S), np.asarray(c, float), float(L)


def two_stage_row_correction(R, A, b, rcond=1e-10):
    """Rows (3 x m) corrected so that the 3 force rows of A hold exactly and the
    remaining (moment / first-moment) rows in the least-squares sense inside
    the force null space.  Equal to the joint minimum-norm solution whenever
    all rows can be met; on collinear masters (1D) only the unachievable axial
    moment is left over, the force balance stays exact."""
    Af, Am = A[:3], A[3:]
    Gf = np.linalg.pinv(Af @ Af.T, rcond=rcond)
    R = R + (Af.T @ Gf @ (b[:3] - Af @ R.T)).T
    Am_t = Am - (Am @ Af.T) @ Gf @ Af                     # moment rows projected on null(Af)
    R = R + (Am_t.T @ np.linalg.pinv(Am_t @ Am_t.T, rcond=rcond) @ (b[3:] - Am @ R.T)).T
    return R


def two_sided_solve(Pi0, A, F1, F2, b, rcond=1e-10):
    """min ||Π - Π0||_F s.t. rows ``A_j Π_(j,d)^T = b[:, d]`` and columns
    ``Π^T F2 = F1``.  Schur complement on the row multipliers (size q·N2),
    using ``G = (F2^T F2) ⊗ I`` for the column block."""
    n2, q, N1 = A.shape
    N2 = 3 * n2
    W = np.linalg.pinv(F2.T @ F2, rcond=rcond)
    Cm = F2 @ W @ F2.T                                            # (N2, N2)
    AA = np.einsum("jqn,kpn->jkqp", A, A)                         # (n2, n2, q, q)
    jr = np.repeat(np.arange(n2), 3)                              # node of row r
    K = -Cm[:, None, :, None] * AA[jr][:, jr].transpose(0, 2, 1, 3)   # (N2, q, N2, q)
    for r in range(N2):
        K[r, :, r, :] += AA[jr[r], jr[r]]
    K = K.reshape(N2 * q, N2 * q)
    dc = F1.T - F2.T @ Pi0                                        # (ns, N1)
    Ar = A[jr]                                                    # (N2, q, N1)
    dr = b.T[np.arange(N2) % 3] - np.einsum("rqn,rn->rq", Ar, Pi0)
    rhs = dr - np.einsum("rqn,rn->rq", Ar, F2 @ W @ dc)
    yr = np.linalg.lstsq(K, rhs.ravel(), rcond=rcond)[0].reshape(N2, q)
    Y = np.einsum("rqn,rq->rn", Ar, yr)
    yc = W @ (dc - F2.T @ Y)
    return Pi0 + Y + F2 @ yc


def node_dofs(nodes):
    return (3 * nodes[:, None] + np.arange(3)).ravel()


def two_sided_lsmr(P0, xm, xs, patterns, F1, F2, L, atol=1e-5, iter_lim=5000, info=None):
    """Hard rigid rows + least-squares columns ``Π^T F2 = F1`` on the patterns
    (F1, F2 already scaled, whitened and made compatible)."""
    P0 = P0.toarray() if hasattr(P0, "toarray") else np.asarray(P0, float)
    N2, N1 = P0.shape
    ns = F2.shape[1]
    # unknowns Delta[r, c], r = (j, d), c in dofs(pattern_j); padded per row
    mlen = np.array([3 * len(p) for p in patterns])
    mmax = mlen.max()
    idx = -np.ones((N2, mmax), int)              # column (master DOF) of each slot
    A = np.zeros((N2, 6, mmax)); G = np.zeros((N2, mmax, 6))
    for j, xj in enumerate(xs):
        cd = node_dofs(patterns[j]); m = len(cd)
        Aj = constraint_matrix(xm[patterns[j]], xj); Aj[3:] /= L
        Gj = Aj.T @ np.linalg.pinv(Aj @ Aj.T, rcond=1e-10)
        for d in range(3):
            r = 3 * j + d
            idx[r, :m] = cd; A[r, :, :m] = Aj; G[r, :m, :] = Gj
    mask = idx >= 0
    rows_of = np.repeat(np.arange(N2)[:, None], mmax, axis=1)
    b = np.zeros((6, 3)); b[:3] = np.eye(3)
    P0row = np.where(mask, P0[rows_of, np.maximum(idx, 0)], 0.0)
    # 1) exact minimum-norm row fix (rows hard)
    drow = b.T[np.arange(N2) % 3] - np.einsum("rqm,rm->rq", A, P0row)
    D0 = np.einsum("rmq,rq->rm", G, drow)                       # (N2, mmax)

    def null_proj(X):                                           # I - A^+ A, per row
        return X - np.einsum("rmq,rq->rm", G, np.einsum("rqm,rm->rq", A, X))

    # 2) columns: Π^T F2 = F1 in least squares, within the rows' null spaces
    vr, vc = rows_of[mask], idx[mask]
    Ccol = coo_matrix((F2[vr].T.ravel(),
                       ((np.arange(ns)[:, None] * N1 + vc[None, :]).ravel(),
                        np.tile(np.arange(len(vr)), ns))), shape=(ns * N1, len(vr))).tocsr()
    Ptr = csr_matrix((P0row[mask], (vr, vc)), shape=P0.shape)     # base truncated to the patterns
    rhs = (F1.T - (Ptr.T @ F2).T).ravel() - Ccol @ D0[mask]

    def mv(x):
        X = np.zeros((N2, mmax)); X[mask] = x
        return Ccol @ null_proj(X)[mask]

    def rmv(y):
        X = np.zeros((N2, mmax)); X[mask] = Ccol.T @ y
        return null_proj(X)[mask]

    op = LinearOperator((ns * N1, len(vr)), matvec=mv, rmatvec=rmv, dtype=float)
    sol = lsmr(op, rhs, atol=atol, btol=atol, maxiter=iter_lim)
    X = np.zeros((N2, mmax)); X[mask] = sol[0]
    Dfin = D0 + null_proj(X)
    if info is not None:
        info["iterations"] = int(sol[2])
        info["column_residual"] = float(np.linalg.norm(mv(sol[0]) - rhs) / max(np.linalg.norm(rhs), 1e-300))
    # entries outside the patterns are dropped (rows were fixed on the pattern)
    return csr_matrix(((P0row + Dfin)[mask], (vr, vc)), shape=P0.shape)
