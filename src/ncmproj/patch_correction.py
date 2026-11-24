r"""Two-sided (kinematic + static) correction: a priori patch test.

A constant stress state is reproduced exactly by the tied problem iff

* **rows** (kinematics): every affine (or rigid) field passes through Π21,
  :math:`(\Pi_{21})_{k_2} A_{k_2}^T = b_{k_2}^T` (see
  :mod:`ncmproj.moment_correction`);
* **columns** (statics): the consistent nodal forces of every constant stress
  are mapped onto each other by the force operator,
  :math:`\Pi_{21}^T F_{\Gamma_2} = F_{\Gamma_1}`, with
  :math:`F_{\Gamma_s}[\,3i+d, s] = \int N_i (\sigma_s n)_d\, d\Gamma`
  (6 unit stresses).  On a flat interface this is :math:`\Pi_{21}^T S_2 1 = S_1 1`.

The corrected operator is the closest one (Frobenius norm) satisfying both
sets:  :math:`\Pi = \Pi_0 + \Delta`, :math:`\Delta = C^T y`,
:math:`C C^T y = d`.  The row block of :math:`CC^T` is block diagonal, so the
system is reduced to a Schur complement on the column multipliers
(size :math:`6 \cdot 3 n_1`).  When the two surfaces do not coincide
(geometric inconsistency) the two sets are slightly incompatible; the
pseudo-inverse then returns the least-squares compromise.
"""
import numpy as np

from .moment_correction import affine_constraint_matrix, constraint_matrix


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


def _row_matrix(x_master, xj, level, L):
    if level == "affine":
        return affine_constraint_matrix(x_master, xj, L)
    A = constraint_matrix(x_master, xj)
    A[3:] /= L
    return A


def projected_slave_nodes(master, slave):
    """Projections P x_j of the slave nodes on the master facets."""
    e, N, _ = master.project(slave.x)
    return np.einsum("ma,mai->mi", N, master.x[master.quads[e]])


def patch_correction(Pi, master, slave, level="affine", act_master=None, act_slave=None,
                     static="own", target="nodes", rcond=1e-10, info=None):
    """Closest Π (3n_s x 3n_m) satisfying row (``level``: 'rigid'/'affine')
    and column (constant-traction) conditions.

    ``master``/``slave`` are :class:`~ncmproj.interface.Surface`; ``act_*`` are
    boolean masks of the interface nodes kept in Π (default: all).

    static : 'own'    -> each side integrated on its own facets;
             'common' -> both sides integrated on the slave facets Γ2ʰ, master
                         shape functions at the projected points (as WRM).
    target : 'nodes'     -> rows reproduce fields at the slave nodes x_j;
             'projected' -> rows reproduce fields at P x_j on Γ1ʰ (the common
                            surface geometry used by the columns).
    info : optional dict, receives the relative size of the compatibility shift.
    """
    am = np.ones(master.n, bool) if act_master is None else np.asarray(act_master)
    as_ = np.ones(slave.n, bool) if act_slave is None else np.asarray(act_slave)
    xm = master.x[am]
    xs = (projected_slave_nodes(master, slave) if target == "projected" else slave.x)[as_]
    dm = np.repeat(am, 3); ds = np.repeat(as_, 3)
    if static == "common":
        from .operators import common_traction_forces
        F2, F1 = common_traction_forces(slave, master)
        F1, F2 = F1[dm], F2[ds]
    else:
        F1, F2 = master.traction_forces()[dm], slave.traction_forces()[ds]
    fs = np.abs(F1).max()
    F1, F2 = F1 / fs, F2 / fs
    # Compatibility: rows give Pi B1 = B2, hence (Pi^T F2)^T B1 = F2^T B2.
    # Shift the master target minimally so that F1^T B1 = F2^T B2 (the work of
    # constant tractions on the reproduced fields); the shift is the
    # geometric inconsistency of the two surfaces and vanishes if Γ1 = Γ2.
    B1, B2 = kinematic_basis(xm, level), kinematic_basis(xs, level)
    shift = B1 @ np.linalg.pinv(B1.T @ B1) @ (F2.T @ B2 - F1.T @ B1).T
    if info is not None:
        info["shift"] = float(np.abs(shift).max() / np.abs(F1).max())
    F1 = F1 + shift
    Pi0 = np.asarray(Pi, float)
    N2, N1 = Pi0.shape
    L = np.ptp(xm, axis=0).max() or 1.0
    q = 12 if level == "affine" else 6
    b = np.zeros((q, 3)); b[:3] = np.eye(3)

    # per slave node: A_j, D_j^+, P_j = A^T D^+ A
    As, Dp = [], []
    S = np.kron(F2.T @ F2, np.eye(N1))
    for j, xj in enumerate(xs):
        A = _row_matrix(xm, xj, level, L)
        D = np.linalg.pinv(A @ A.T, rcond=rcond)
        As.append(A); Dp.append(D)
        Fj = F2[3 * j:3 * j + 3]
        S -= np.kron(Fj.T @ Fj, A.T @ D @ A)

    dc = (F1.T - F2.T @ Pi0)                                   # (6, N1)
    rhs = dc.ravel().copy()
    zr = np.zeros((N2, q))
    for r in range(N2):
        j, d = divmod(r, 3)
        dr = b[:, d] - As[j] @ Pi0[r]
        zr[r] = Dp[j] @ dr
        rhs -= np.outer(F2[r], As[j].T @ zr[r]).ravel()
    yc = np.linalg.lstsq(S, rhs, rcond=rcond)[0].reshape(6, N1)
    Pi = Pi0.copy()
    for r in range(N2):
        j, d = divmod(r, 3)
        g = F2[r] @ yc
        yr = zr[r] - Dp[j] @ (As[j] @ g)
        Pi[r] += As[j].T @ yr + g
    return Pi


def static_residual(Pi, master, slave, act_master=None, act_slave=None):
    """max |Π^T F_Γ2 - F_Γ1| / max |F_Γ1| (0 = constant tractions transfer exactly)."""
    am = np.ones(master.n, bool) if act_master is None else np.asarray(act_master)
    as_ = np.ones(slave.n, bool) if act_slave is None else np.asarray(act_slave)
    F1 = master.traction_forces()[np.repeat(am, 3)]
    F2 = slave.traction_forces()[np.repeat(as_, 3)]
    return np.abs(Pi.T @ F2 - F1).max() / np.abs(F1).max()


def constrained_mortar(slave, master, level="rigid", norm="energy", act_master=None,
                       act_slave=None, target="nodes", nsub=4, rcond=1e-10, columns="consistent"):
    r"""Interface operator built from scratch (no base operator Π0).

    .. math:: \min_\Pi \|M_2\Pi - M_{21}\|_W^2 \quad\text{s.t.}\quad
              (\Pi)_{k_2} A_{k_2}^T = b_{k_2}^T\ \ \forall k_2

    * columns: static consistency for **every** traction in the slave
      shape-function space, integrated on the common surface Γ2ʰ (as WRM);
      it is the objective, so its violation is minimised, never conflicting;
    * rows (hard): rigid motions (``level='rigid'``: resultant + moment balance,
      eq. 22 and 73, about the real node positions) or affine fields
      (``level='affine'``).
    * ``norm='energy'``: ``W = M_2^{-1}``  (constrained L2 projection),
      ``norm='l2'``:     ``W = I``.

    Both norms have the WRM operator ``M_2^{-1} M_{21}`` as unconstrained
    minimiser, so on interfaces where WRM already satisfies the rows the
    result is WRM.  Writing ``J = tr(Π^T H Π) - 2 tr(Π^T R)`` with
    ``H = M_2`` (energy) or ``M_2^2`` (l2), stationarity gives
    ``Π = Π_WRM - H^{-1} G`` with ``G_r = λ_r^T A_r``; since ``H = H_n ⊗ I_3``
    the multiplier system decouples per component ``d`` and has size
    ``q n_slave`` (q = 6 or 12).
    ``columns='lumped'`` replaces ``M_2`` by the lumped ``S_2`` in the
    objective (``min ||S_2 Π - M_21||``): the unconstrained minimiser is the
    local lumped mortar ``S_2^{-1} M_21`` (no inverse of a consistent mass).

    Note: for any objective of the form ``H ⊗ I_3`` the result equals the
    unconstrained minimiser plus the a priori moment (or affine) correction,
    because every row correction lies in the span of the rigid (affine) fields.
    Returns the DOF-level operator (3 n_s x 3 n_m).
    """
    from scipy.linalg import solve
    from .operators import expand, mortar_mass

    am = np.ones(master.n, bool) if act_master is None else np.asarray(act_master)
    as_ = np.ones(slave.n, bool) if act_slave is None else np.asarray(act_slave)
    M2 = slave.mass()[np.ix_(as_, as_)]
    M21 = mortar_mass(slave, master, nsub)[np.ix_(as_, am)]
    if columns == "lumped":
        M2 = np.diag(M2.sum(axis=1))
    elif columns != "consistent":
        raise ValueError(columns)
    Pw = solve(M2, M21, assume_a="sym")
    if norm == "energy":
        Hinv = np.linalg.inv(M2)
    elif norm == "l2":
        Hinv = np.linalg.inv(M2 @ M2)
    else:
        raise ValueError(norm)
    xm = master.x[am]
    xs = (projected_slave_nodes(master, slave) if target == "projected" else slave.x)[as_]
    L = np.ptp(xm, axis=0).max() or 1.0
    q = 12 if level == "affine" else 6
    A = np.stack([_row_matrix(xm, xj, level, L) for xj in xs])          # (n2, q, N1)
    n2 = len(xs)
    K = np.einsum("jk,jqn,kpn->jqkp", Hinv, A, A).reshape(n2 * q, n2 * q)
    P0 = expand(Pw)                                                      # (N2, N1)
    b = np.zeros((q, 3)); b[:3] = np.eye(3)
    rhs = np.einsum("jqn,jdn->jqd", A, P0.reshape(n2, 3, -1)) - b[None]  # (n2, q, 3)
    lam = np.linalg.lstsq(K, rhs.reshape(n2 * q, 3), rcond=rcond)[0].reshape(n2, q, 3)
    G = np.einsum("jqd,jqn->jdn", lam, A).reshape(3 * n2, -1)            # rows (j,d)
    return P0 - np.kron(Hinv, np.eye(3)) @ G


# ---------------------------------------------------------------------------
# Columns for linear, self-equilibrated stress fields ("bending" states)
# ---------------------------------------------------------------------------
_VOIGT = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]


def equilibrated_linear_states(c, L):
    """Basis of linear symmetric stress fields with div σ = 0.

    σ(x) = σ0 + Σ_m ((x - c)_m / L) S_m.  Returns ``(sig0 (ns,3,3), S (ns,3,3,3))``
    with ``S[s, m]`` the 3x3 gradient tensor along ``x_m``; ns = 6 + 15 = 21.
    """
    def sym(k):
        a, b = _VOIGT[k]; E = np.zeros((3, 3)); E[a, b] = E[b, a] = 1.0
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


def stress_state_forces(surface, states, ngauss=3):
    """``F[3i+d, s] = ∫ N_i (σ_s(x) n)_d dΓ`` on the surface's own facets."""
    from .interface import quad_shape
    sig0, S, c, L = states
    g, w = np.polynomial.legendre.leggauss(ngauss)
    X = surface.x[surface.quads]
    F = np.zeros((surface.n, 3, len(sig0)))
    for a, wa in zip(g, w):
        for b, wb in zip(g, w):
            N, dN = quad_shape(np.array([a, b]))
            xg = np.einsum("a,qai->qi", N, X)
            nA = np.cross(np.einsum("qai,a->qi", X, dN[:, 0]), np.einsum("qai,a->qi", X, dN[:, 1])) * wa * wb
            sig = sig0[None] + np.einsum("qm,smij->qsij", (xg - c) / L, S)       # (nq, ns, 3, 3)
            t = np.einsum("qsij,qj->qsi", sig, nA)                                 # (nq, ns, 3)
            vals = N[None, :, None, None] * t[:, None, :, :]                       # (nq, 4, ns, 3)
            np.add.at(F, surface.quads.ravel(), vals.reshape(-1, len(sig0), 3).transpose(0, 2, 1))
    return F.reshape(-1, len(sig0))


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


def bending_correction(Pi, master, slave, act_master=None, act_slave=None, rcond=1e-10, info=None,
                       static="own"):
    """Rigid rows + columns for all 21 linear self-equilibrated stress states
    (constant + bending/torsion-like), each side integrated on its own facets.

    Rigid rows and equilibrated columns are compatible (∫(σn)·(ω×x) = 0 for
    div σ = 0); the small remaining mismatch (edge strips) is removed from the
    master target as in :func:`patch_correction`.
    """
    am = np.ones(master.n, bool) if act_master is None else np.asarray(act_master)
    as_ = np.ones(slave.n, bool) if act_slave is None else np.asarray(act_slave)
    xm, xs = master.x[am], slave.x[as_]
    c = xm.mean(axis=0); L = np.ptp(xm, axis=0).max() or 1.0
    st = equilibrated_linear_states(c, L)
    if static == "common":
        F2, F1 = common_state_forces(slave, master, st)
        F1, F2 = F1[np.repeat(am, 3)], F2[np.repeat(as_, 3)]
    else:
        F1 = stress_state_forces(master, st)[np.repeat(am, 3)]
        F2 = stress_state_forces(slave, st)[np.repeat(as_, 3)]
    fs = np.abs(F1).max(); F1, F2 = F1 / fs, F2 / fs
    B1, B2 = kinematic_basis(xm, "rigid"), kinematic_basis(xs, "rigid")
    shift = B1 @ np.linalg.pinv(B1.T @ B1) @ (F2.T @ B2 - F1.T @ B1).T
    if info is not None:
        info["shift"] = float(np.abs(shift).max() / np.abs(F1).max())
    A = np.stack([_row_matrix(xm, xj, "rigid", L) for xj in xs])
    b = np.zeros((6, 3)); b[:3] = np.eye(3)
    return two_sided_solve(np.asarray(Pi, float), A, F1 + shift, F2, b, rcond)


def common_state_forces(slave, master, states, nsub=4):
    """Forces of the stress states integrated on the common surface Γ2ʰ
    (slave facets); master shape functions at the projected Gauss points.
    Returns ``(F2 (3n_s, ns), F1 (3n_m, ns))``."""
    from .interface import quad_shape
    sig0, S, c, L = states
    ns = len(sig0)
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    edges = np.linspace(-1, 1, nsub + 1)
    cc = 0.5 * (edges[:-1] + edges[1:]); h = 1.0 / nsub
    pts = np.array([[cx + h * a, cy + h * b] for cy in cc for cx in cc for b in g for a in g])
    N2, dN2 = quad_shape(pts)
    X = slave.x[slave.quads]
    xg = np.einsum("ga,qai->qgi", N2, X)
    nA = np.cross(np.einsum("ga,qai->qgi", dN2[..., 0], X), np.einsum("ga,qai->qgi", dN2[..., 1], X)) * h * h
    e1, N1, _ = master.project(xg.reshape(-1, 3))
    nq, ng = xg.shape[:2]
    N1 = N1.reshape(nq, ng, 4); mn = master.quads[e1].reshape(nq, ng, 4)
    F2 = np.zeros((slave.n, ns, 3)); F1 = np.zeros((master.n, ns, 3))
    xr = (xg - c) / L
    i2 = np.broadcast_to(slave.quads[:, None, :], (nq, ng, 4)).ravel()
    for s_ in range(ns):                       # one state at a time: O(nq ng) memory
        sig = sig0[s_][None, None] + np.einsum("qgm,mij->qgij", xr, S[s_])
        t = np.einsum("qgij,qgj->qgi", sig, nA)                                 # (nq, ng, 3)
        np.add.at(F2[:, s_, :], i2, (N2[None, :, :, None] * t[:, :, None, :]).reshape(-1, 3))
        np.add.at(F1[:, s_, :], mn.ravel(), (N1[..., None] * t[:, :, None, :]).reshape(-1, 3))
    return F2.transpose(0, 2, 1).reshape(-1, ns), F1.transpose(0, 2, 1).reshape(-1, ns)
