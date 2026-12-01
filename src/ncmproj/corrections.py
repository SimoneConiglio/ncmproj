"""A priori corrections of an interpolation operator (Decorator / pipeline).

Each :class:`Correction` maps a DOF-level operator Π (3n_s x 3n_m, dense or
sparse) to a corrected one.  They are composed in a :class:`Pipeline`:

>>> from ncmproj.corrections import make_correction
>>> make_correction("rigid")                         # paper moment correction (local)
>>> make_correction("rigid+static", local=True)      # + constant-traction columns
>>> make_correction("rigid+bending", integration="common")

Rows (kinematics, hard):  rigid (eq. 22 + 73, moment balance) or affine.
Columns (statics, least squares within the row null spaces): constant or
linear-equilibrated stress states (2D interfaces only).
``local=True`` restricts every row to a radius pattern of master nodes
(sparse Π, linear cost); ``local=False`` is the dense, globally minimal version.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.sparse import csr_matrix, issparse
from scipy.spatial import cKDTree

from .mesh import subdivided_rule
from .kernels import (equilibrated_linear_states, kinematic_basis, row_matrix, two_sided_lsmr,
                      two_sided_solve, two_stage_row_correction)


# --------------------------------------------------------------------------
# helpers shared by the corrections
# --------------------------------------------------------------------------
def radius_patterns(master, slave, rings=3, allowed=None):
    """Master nodes within (rings + ½)·max(h_master, h_slave(j)) of slave node j,
    restricted to ``allowed[j]`` (the nodes of the smooth patches nearest to
    the slave node, without the nodes reached across a gap,
    :func:`ncmproj.features.allowed_master_nodes`) when given."""
    hm = master.element_size()
    hs = slave.node_size() if slave.dim > 0 else np.full(slave.n, hm)
    tree = cKDTree(master.x)
    pats = []
    for j, (xj, h) in enumerate(zip(slave.x, hs)):
        sel = np.array(sorted(tree.query_ball_point(xj, (rings + 0.5) * max(hm, h))), int)
        if allowed is not None:
            sel = np.intersect1d(sel, allowed[j])
            if len(sel) < 4:                       # keep enough nodes: nearest allowed ones
                a = allowed[j]
                sel = np.sort(a[np.argsort(np.linalg.norm(master.x[a] - xj, axis=1))[:9]])
        elif len(sel) < 4:
            sel = np.array(sorted(tree.query(xj, k=min(9, master.n))[1].tolist()), int)
        pats.append(sel)
    return pats


def _patterns(master, slave, local, rings, feature_angle, detour_ratio=1.5):
    from .features import allowed_master_nodes
    radius = None
    if local:
        hs = slave.node_size() if slave.dim > 0 else np.zeros(slave.n)
        radius = (rings + 0.5) * max(master.element_size(), float(np.max(hs)))
    allowed = allowed_master_nodes(master, slave.x, feature_angle, radius=radius, detour_ratio=detour_ratio)
    if local:
        return radius_patterns(master, slave, rings, allowed)
    return allowed if allowed is not None else [np.arange(master.n)] * slave.n


def state_forces(mesh, states, nsub=2, other=None):
    """Consistent nodal forces ``∫ N_i (σ_s(x) n) dΓ`` of stress states on a 2D
    mesh (3n x ns). With ``other`` (the slave), integration is done on the
    slave facets and the master shape functions are evaluated at the
    projections (common surface, as WRM)."""
    integ = other if other is not None else mesh
    if integ.dim != 2:
        raise ValueError("static (traction) columns need a 2D interface")
    sig0, S, c, L = states
    F = np.zeros((mesh.n, 3, len(sig0)))
    for b in integ.blocks:
        et = b.etype
        if et.dim != 2:
            continue
        P, W = subdivided_rule(et, nsub, 2)
        N, dN = et.shape(P)
        X = integ.x[b.conn]
        xg = np.einsum("ga,eai->egi", N, X)
        nA = np.cross(np.einsum("ga,eai->egi", dN[..., 0], X), np.einsum("ga,eai->egi", dN[..., 1], X)) * W[None, :, None]
        if other is not None:
            pr = mesh.project(xg.reshape(-1, 3))
        for s_ in range(len(sig0)):
            sig = sig0[s_][None, None] + np.einsum("egm,mij->egij", (xg - c) / L, S[s_])
            t = np.einsum("egij,egj->egi", sig, nA)
            if other is None:
                np.add.at(F[:, :, s_], np.broadcast_to(b.conn[:, None, :], xg.shape[:2] + (et.nnodes,)).ravel(),
                          (N[None, :, :, None] * t[:, :, None, :]).reshape(-1, 3))
            else:
                tt = t.reshape(-1, 3)
                for g in range(len(tt)):
                    F[pr.nodes[g], :, s_] += np.outer(pr.N[g], tt[g])
    return F.reshape(-1, len(sig0))


# --------------------------------------------------------------------------
# corrections
# --------------------------------------------------------------------------
class Correction(ABC):
    """Maps a DOF-level Π (3n_s x 3n_m) to a corrected operator."""

    @abstractmethod
    def apply(self, Pi, slave, master):
        ...

    def __repr__(self):
        opts = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({opts})"


class KinematicCorrection(Correction):
    """Rows only: ``level='rigid'`` (paper a priori moment correction, eq. 77)
    or ``'affine'`` (kinematic patch test; flat interfaces only)."""

    def __init__(self, level="rigid", local=True, rings=3, feature_angle=30.0, detour_ratio=1.5):
        self.level: str = level
        self.local: bool = local
        self.rings: int = rings
        self.feature_angle: float | None = feature_angle
        self.detour_ratio: float | None = detour_ratio

    def apply(self, Pi, slave, master):
        P = Pi.toarray() if issparse(Pi) else np.asarray(Pi, float)
        xm, xs = master.x, slave.x
        L = np.ptp(xm, axis=0).max() or 1.0
        pats = _patterns(master, slave, self.local, self.rings, self.feature_angle, self.detour_ratio)
        from . import backend as _be
        if _be.active() == "cpp" and self.level == "rigid":
            return _be._core_local_rigid(P, xm, xs, pats, L)
        q = 12 if self.level == "affine" else 6
        b = np.zeros((q, 3)); b[:3] = np.eye(3)
        rows, cols, vals = [], [], []
        for j, xj in enumerate(xs):
            cd = (3 * pats[j][:, None] + np.arange(3)).ravel()
            A = row_matrix(xm[pats[j]], xj, self.level, L)
            R = two_stage_row_correction(P[3 * j:3 * j + 3][:, cd], A, b)
            for d in range(3):
                rows.append(np.full(len(cd), 3 * j + d)); cols.append(cd); vals.append(R[d])
        return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=P.shape)


class StaticCorrection(Correction):
    """Rigid rows (hard) + traction columns ``Π^T F2 = F1`` (least squares in
    the rows' null spaces).  ``columns='constant'`` (6 stress states) or
    ``'bending'`` (21 linear equilibrated states); ``integration='own'``
    (each side on its facets) or ``'common'`` (slave facets, as WRM).
    2D-2D interfaces only."""

    def __init__(self, columns="constant", integration="common", local=True, rings=3, atol=1e-5,
                 feature_angle=30.0, detour_ratio=1.5):
        self.columns: str = columns
        self.integration: str = integration
        self.local: bool = local
        self.rings: int = rings
        self.atol: float = atol
        self.feature_angle: float | None = feature_angle
        self.detour_ratio: float | None = detour_ratio

    def apply(self, Pi, slave, master):
        if slave.dim != 2 or master.dim != 2:
            raise ValueError("StaticCorrection needs a 2D-2D interface; use KinematicCorrection otherwise")
        P0 = Pi.toarray() if issparse(Pi) else np.asarray(Pi, float)
        xm, xs = master.x, slave.x
        L = np.ptp(xm, axis=0).max() or 1.0
        st = equilibrated_linear_states(xm.mean(0), L)
        if self.columns == "constant":
            st = (st[0][:6], st[1][:6], st[2], st[3])
        if self.integration == "common":
            F1, F2 = state_forces(master, st, other=slave), state_forces(slave, st)
        else:
            F1, F2 = state_forces(master, st), state_forces(slave, st)
            # orient the master normals like the slave ones
            T1 = F1.reshape(-1, 3, F1.shape[1]).sum(0); T2 = F2.reshape(-1, 3, F2.shape[1]).sum(0)
            if np.sum(T1 * T2) < 0:          # total force of each state: same normal orientation
                F1 = -F1
        fs = np.abs(F1).max(); F1, F2 = F1 / fs, F2 / fs
        U, sv, Vt = np.linalg.svd(F2, full_matrices=False)
        keep = sv > 1e-10 * sv[0]
        V = Vt[keep].T / sv[keep]
        F1, F2 = F1 @ V, F2 @ V
        B1, B2 = kinematic_basis(xm, "rigid"), kinematic_basis(xs, "rigid")
        F1 = F1 + B1 @ np.linalg.pinv(B1.T @ B1) @ (F2.T @ B2 - F1.T @ B1).T
        from .features import allowed_master_nodes
        if not self.local and allowed_master_nodes(master, xs, self.feature_angle) is None:
            A = np.stack([row_matrix(xm, xj, "rigid", L) for xj in xs])
            b = np.zeros((6, 3)); b[:3] = np.eye(3)
            return two_sided_solve(P0, A, F1, F2, b)
        pats = _patterns(master, slave, self.local, self.rings, self.feature_angle, self.detour_ratio)
        return two_sided_lsmr(P0, xm, xs, pats, F1, F2, L, self.atol)


class Pipeline(Correction):
    """Composite: applies several corrections in sequence."""

    def __init__(self, *steps):
        self.steps: list[Correction] = list(steps)

    def apply(self, Pi, slave, master):
        for s in self.steps:
            Pi = s.apply(Pi, slave, master)
        return Pi


def make_correction(spec=None, local=True, rings=3, integration="common", feature_angle=30.0,
                    detour_ratio=1.5):
    """Factory: None/'none', 'rigid', 'affine', 'rigid+static', 'rigid+bending',
    a :class:`Correction` instance, or a list of those (pipeline)."""
    if spec is None or spec == "none":
        return None
    if isinstance(spec, Correction):
        return spec
    if isinstance(spec, (list, tuple)):
        return Pipeline(*[make_correction(s, local, rings, integration, feature_angle, detour_ratio) for s in spec])
    if spec in ("rigid", "moment", "affine"):
        return KinematicCorrection("affine" if spec == "affine" else "rigid", local, rings, feature_angle, detour_ratio)
    if spec in ("rigid+static", "static"):
        return StaticCorrection("constant", integration, local, rings, feature_angle=feature_angle, detour_ratio=detour_ratio)
    if spec in ("rigid+bending", "bending"):
        return StaticCorrection("bending", integration, local, rings, feature_angle=feature_angle, detour_ratio=detour_ratio)
    raise ValueError(f"unknown correction {spec!r}")
