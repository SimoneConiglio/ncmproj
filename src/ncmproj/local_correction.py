r"""Localised (sparse) versions of the a priori corrections.

The dense corrections of :mod:`ncmproj.moment_correction` and
:mod:`ncmproj.patch_correction` spread every corrected line of Π over all
master nodes (70-100 % non-zeros), which densifies the interface block of the
reduced stiffness and makes the two-sided corrections O(n^3) / O(n^2).

Here each slave node j may only use a **pattern** of master nodes: the
support of its base row plus ``rings`` rings of master neighbours (nodes
sharing a quad).  Within the pattern the same minimum-norm problems are solved:

* row corrections (rigid / affine): eq. (77) restricted to the pattern; the
  constraints are still satisfied exactly because the base row vanishes
  outside the pattern;
* two-sided corrections (rows + constant-traction or bending columns): the
  minimum-norm change on the pattern, solved as a sparse least-squares
  problem with LSMR (no dense Schur complement).
"""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, lsmr

from .moment_correction import affine_constraint_matrix, constraint_matrix
from .patch_correction import (_row_matrix, common_state_forces, equilibrated_linear_states,
                               kinematic_basis, stress_state_forces)


def master_adjacency(master, act=None):
    """Node-to-node adjacency (sharing a quad), restricted to active nodes.
    Returns a list of neighbour index arrays in the *active* numbering."""
    n = master.n
    act = np.ones(n, bool) if act is None else np.asarray(act)
    newid = -np.ones(n, int); newid[act] = np.arange(act.sum())
    nb = [set() for _ in range(act.sum())]
    for q in master.quads:
        ids = newid[q]; ids = ids[ids >= 0]
        for a in ids:
            nb[a].update(ids.tolist())
    return [np.array(sorted(s), int) for s in nb]


def row_patterns(Pi, adjacency, rings=1, tol=1e-6):
    """Master-node pattern of each slave node: support of its 3 base rows
    (DOF-level ``Pi``, 3n_s x 3n_m; entries below ``tol`` x row max are
    treated as zero, which prunes the numerical tails of M2^{-1}-based
    operators) grown by ``rings`` rings.  Entries outside the pattern are
    dropped by the local corrections, which then restore the constraints
    exactly on the pattern."""
    P = Pi.toarray() if hasattr(Pi, "toarray") else np.asarray(Pi)
    n_s, n_m = P.shape[0] // 3, P.shape[1] // 3
    mag = np.abs(P).reshape(n_s, 3, n_m, 3).max(axis=(1, 3))
    pats = []
    for j in range(n_s):
        sel = set(np.nonzero(mag[j] > tol * max(mag[j].max(), 1e-300))[0].tolist())
        for _ in range(rings):
            sel |= set(np.concatenate([adjacency[i] for i in sel]).tolist()) if sel else set()
        pats.append(np.array(sorted(sel), int))
    return pats


def projection_patterns(master, x_slave, adjacency, rings=2, act_master=None):
    """Geometric pattern: nodes of the master element containing the
    projection of each slave node, grown by ``rings`` rings (active numbering).
    Independent of the base operator; ~36 master nodes per row for rings=2
    (the default: 1 ring truncates RL-RBF/WACA weights too much)."""
    act = np.ones(master.n, bool) if act_master is None else np.asarray(act_master)
    newid = -np.ones(master.n, int); newid[act] = np.arange(act.sum())
    e, _, _ = master.project(np.asarray(x_slave, float))
    pats = []
    for q in master.quads[e]:
        sel = set(newid[q][newid[q] >= 0].tolist())
        for _ in range(rings):
            sel |= set(np.concatenate([adjacency[i] for i in sel]).tolist())
        pats.append(np.array(sorted(sel), int))
    return pats


def radius_patterns(master, slave, rings=3, act_master=None, act_slave=None):
    """Geometric pattern that adapts to the coarser mesh: master nodes within
    ``(rings + 0.5) * max(h_master, h_slave(j))`` of slave node j, where
    ``h_slave(j)`` is the largest edge of the slave quads around j.  For a
    coarse master it behaves like ``rings`` rings around the projection; for a
    fine master it covers the whole support of the slave shape function.
    Returns patterns in the active numbering."""
    from scipy.spatial import cKDTree
    am = np.ones(master.n, bool) if act_master is None else np.asarray(act_master)
    as_ = np.ones(slave.n, bool) if act_slave is None else np.asarray(act_slave)
    Xs = slave.x[slave.quads]
    edge = np.linalg.norm(Xs - np.roll(Xs, 1, axis=1), axis=2).max(axis=1)      # per quad
    hs = np.zeros(slave.n)
    np.maximum.at(hs, slave.quads.ravel(), np.repeat(edge, 4))
    Xm = master.x[master.quads]
    hm = np.linalg.norm(Xm - np.roll(Xm, 1, axis=1), axis=2).max()
    xm = master.x[am]
    tree = cKDTree(xm)
    pats = []
    for xj, h in zip(slave.x[as_], hs[as_]):
        r = (rings + 0.5) * max(hm, h)
        sel = tree.query_ball_point(xj, r)
        if len(sel) < 4:                                   # always enough for 6 constraints
            sel = tree.query(xj, k=min(9, len(xm)))[1].tolist()
        pats.append(np.array(sorted(sel), int))
    return pats


def _dofs(nodes):
    return (3 * nodes[:, None] + np.arange(3)).ravel()


def local_kinematic_correction(Pi, x_master, x_slave, patterns, level="rigid", rcond=1e-10):
    """Row correction (eq. 77) restricted to each slave node's pattern. Returns CSR."""
    P = Pi.toarray() if hasattr(Pi, "toarray") else np.asarray(Pi, float)
    xm = np.asarray(x_master, float)
    L = np.ptp(xm, axis=0).max() or 1.0
    q = 12 if level == "affine" else 6
    b = np.zeros((q, 3)); b[:3] = np.eye(3)
    rows, cols, vals = [], [], []
    for j, xj in enumerate(np.asarray(x_slave, float)):
        cd = _dofs(patterns[j])
        if level == "affine":
            A = affine_constraint_matrix(xm[patterns[j]], xj, L)
        else:
            A = constraint_matrix(xm[patterns[j]], xj); A[3:] /= L
        R = P[3 * j:3 * j + 3][:, cd]
        R = R + (A.T @ np.linalg.pinv(A @ A.T, rcond=rcond) @ (b - A @ R.T)).T
        for d in range(3):
            rows.append(np.full(len(cd), 3 * j + d)); cols.append(cd); vals.append(R[d])
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=P.shape)


def local_two_sided(Pi, master, slave, patterns, columns="static", static="own",
                    act_master=None, act_slave=None, atol=1e-5, iter_lim=5000, info=None):
    """Change of Π on the patterns with the rigid rows as **hard** constraints
    and the column conditions ``Π^T F2 = F1`` -- constant (``columns='static'``)
    or all 21 linear equilibrated (``'bending'``) stress states, integrated on
    each side's facets (``static='own'``) or on the common surface -- satisfied
    in the least-squares sense (exactly when the pattern allows it).

    Δ = Δ0 + (I - A^+A) x: Δ0 is the minimum-norm row fix, and x is the
    minimum-norm LSMR solution of the column equations restricted to the rows'
    null spaces (implicit, vectorised projector).  Returns CSR (3n_s x 3n_m).

    ``atol`` (LSMR tolerance) defaults to 1e-5: on curved interfaces the
    columns cannot be met exactly (geometric floor ~1e-3), and iterating the
    least-squares problem to full convergence only adds large oscillating
    weights (|ΔΠ| 5 -> 40) for no gain; early stopping regularises.
    """
    from .patch_correction import _VOIGT  # noqa: F401  (documentation of state order)
    am = np.ones(master.n, bool) if act_master is None else np.asarray(act_master)
    as_ = np.ones(slave.n, bool) if act_slave is None else np.asarray(act_slave)
    xm, xs = master.x[am], slave.x[as_]
    P0 = Pi.toarray() if hasattr(Pi, "toarray") else np.asarray(Pi, float)
    N2, N1 = P0.shape
    c0 = xm.mean(axis=0); L = np.ptp(xm, axis=0).max() or 1.0
    st = equilibrated_linear_states(c0, L)
    if columns == "static":
        st = (st[0][:6], st[1][:6], st[2], st[3])
    if static == "common":
        F2, F1 = common_state_forces(slave, master, st)
    else:
        F1, F2 = stress_state_forces(master, st), stress_state_forces(slave, st)
    F1, F2 = F1[np.repeat(am, 3)], F2[np.repeat(as_, 3)]
    fs = np.abs(F1).max(); F1, F2 = F1 / fs, F2 / fs
    # drop stress states the slave cannot see (e.g. sigma_xx on a z-normal face)
    U, sv, Vt = np.linalg.svd(F2, full_matrices=False)
    keep = sv > 1e-10 * sv[0]
    V = Vt[keep].T / sv[keep]          # whitening: orthonormal state forces on the slave
    F1, F2 = F1 @ V, F2 @ V
    B1, B2 = kinematic_basis(xm, "rigid"), kinematic_basis(xs, "rigid")
    shift = B1 @ np.linalg.pinv(B1.T @ B1) @ (F2.T @ B2 - F1.T @ B1).T
    if info is not None:
        info["shift"] = float(np.abs(shift).max() / max(np.abs(F1).max(), 1e-300))
    F1 = F1 + shift
    ns = F2.shape[1]

    return _two_sided_core(P0, xm, xs, patterns, F1, F2, L, atol, iter_lim, info)


def _two_sided_core(P0, xm, xs, patterns, F1, F2, L, atol=1e-5, iter_lim=5000, info=None):
    """Hard rigid rows + least-squares columns ``Π^T F2 = F1`` on the patterns
    (F1, F2 already scaled, whitened and made compatible)."""
    P0 = P0.toarray() if hasattr(P0, "toarray") else np.asarray(P0, float)
    N2, N1 = P0.shape
    ns = F2.shape[1]
    # unknowns Delta[r, c], r = (j, d), c in dofs(pattern_j); padded per row
    mlen = np.array([3 * len(p) for p in patterns])
    mmax = mlen.max()
    n2 = len(xs)
    idx = -np.ones((N2, mmax), int)              # column (master DOF) of each slot
    A = np.zeros((N2, 6, mmax)); G = np.zeros((N2, mmax, 6))
    for j, xj in enumerate(xs):
        cd = _dofs(patterns[j]); m = len(cd)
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
