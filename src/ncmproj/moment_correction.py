r"""Moment Correction New (MCN).

WACA conserves the resultant force but, for each source point, its
distributed nodal forces :math:`\mathbf f_j = w_j\mathbf F_s` generate a
spurious moment about the source point

.. math:: \mathbf m_s = \sum_j \mathbf r_j\times w_j\mathbf F_s = \mathbf e_s\times\mathbf F_s,
          \qquad \mathbf r_j = \mathbf x_j-\mathbf x_s,\ \mathbf e_s=\sum_j w_j\mathbf r_j .

The correction adds a *self-equilibrated* set of nodal forces
:math:`\Delta\mathbf f_j` that cancels it:

.. math:: \min \sum_j \frac{|\Delta\mathbf f_j|^2}{w_j}
          \quad\text{s.t.}\quad \sum_j\Delta\mathbf f_j=\mathbf 0,\quad
          \sum_j\mathbf r_j\times\Delta\mathbf f_j=-\mathbf m_s .

With the constraint operator :math:`C` (6 x 3k) and :math:`W=\mathrm{diag}(w)`
the closed-form solution is
:math:`\Delta\mathbf f = W C^T (C W C^T)^{+} \mathbf b`.  The pseudo-inverse
handles stencils that cannot carry every moment component with forces
(e.g. collinear nodes or the drilling moment of coplanar nodes); the unresolved
part is returned and can optionally be applied as nodal moments for
structural elements with rotational DOFs (shells/beams).

Two modes are provided:

* ``"local"``  – per source point (default, also conserves the moment
  distribution locally, so it is mesh-independent);
* ``"global"`` – a single correction on the assembled structural loads
  restoring the total moment about a reference point.
"""
import numpy as np

from .waca import WeightedAverageContinuity, _as3d


def _skew(r):
    """Batched skew matrices so that skew(r) @ v == cross(r, v). r: (..., 3)."""
    z = np.zeros(r.shape[:-1])
    x, y, w = r[..., 0], r[..., 1], r[..., 2]
    return np.stack([np.stack([z, -w, y], -1),
                     np.stack([w, z, -x], -1),
                     np.stack([-y, x, z], -1)], -2)


def _constraint_matrix(r):
    """(..., k, 3) offsets -> (..., 6, 3k) equilibrium constraint matrix."""
    k = r.shape[-2]
    eye = np.broadcast_to(np.eye(3), r.shape[:-2] + (k, 3, 3))
    blocks = np.concatenate([eye, _skew(r)], axis=-2)          # (..., k, 6, 3)
    return np.moveaxis(blocks, -3, -2).reshape(r.shape[:-2] + (6, 3 * k))


def _min_norm_correction(r, w, m_target, rcond=1e-10):
    """Solve the weighted minimum-norm problem for batches.

    r: (n, k, 3), w: (n, k), m_target: (n, 3) moment to add.
    Returns (df (n, k, 3), residual moment (n, 3) not achievable by forces).
    """
    n, k, _ = r.shape
    C = _constraint_matrix(r)                                   # (n, 6, 3k)
    Wd = np.repeat(np.maximum(w, 1e-14), 3, axis=1)             # (n, 3k)
    # scale rows for conditioning: moment rows by characteristic length
    L = np.maximum(np.linalg.norm(r, axis=-1).max(axis=1), 1e-14)  # (n,)
    S = np.ones((n, 6)); S[:, 3:] = 1.0 / L[:, None]
    Cs = C * S[:, :, None]
    b = np.zeros((n, 6)); b[:, 3:] = m_target / L[:, None]
    A = np.einsum("nij,nj,nkj->nik", Cs, Wd, Cs)                # (n, 6, 6)
    lam = np.einsum("nij,nj->ni", np.linalg.pinv(A, rcond=rcond), b)
    df = Wd * np.einsum("nij,ni->nj", Cs, lam)
    df = df.reshape(n, k, 3)
    achieved = np.cross(r, df).sum(axis=1)
    return df, m_target - achieved


def local_moment_correction(source_points, source_forces, target_points, idx, w):
    """Per-source-point moment-corrected nodal forces.

    Returns ``(nodal_forces (n_t,3), residual_moments (n_s,3))``.
    """
    xs = _as3d(source_points)
    F = np.asarray(source_forces, float)
    xt = _as3d(target_points)
    r = xt[idx] - xs[:, None, :]                                # (n_s, k, 3)
    f = w[..., None] * F[:, None, :]                            # WACA part
    m_spurious = np.cross(r, f).sum(axis=1)
    df, resid = _min_norm_correction(r, w, -m_spurious)
    out = np.zeros_like(xt)
    np.add.at(out, idx.ravel(), (f + df).reshape(-1, 3))
    return out, -resid  # residual expressed as moment still to be applied


class MomentCorrectionNew:
    """WACA load transfer followed by the Moment Correction New step.

    Parameters
    ----------
    target_points : (n_t, 3) structural nodes.
    mode : {"local", "global"}
    nodal_moments : bool
        If True, any moment that cannot be produced by nodal forces is
        distributed (by WACA weights) as nodal moments, returned by
        :meth:`transfer_loads` as a second array.
    **waca_kwargs : forwarded to :class:`WeightedAverageContinuity`.
    """

    def __init__(self, target_points, mode="local", nodal_moments=False, **waca_kwargs):
        if mode not in ("local", "global"):
            raise ValueError("mode must be 'local' or 'global'")
        self.waca = WeightedAverageContinuity(target_points, **waca_kwargs)
        self.target_points = self.waca.target_points
        self.mode = mode
        self.nodal_moments = nodal_moments

    def transfer_loads(self, source_points, source_forces, source_moments=None, ref=None):
        xs = _as3d(source_points)
        F = np.asarray(source_forces, float)
        idx, w = self.waca.stencil(xs)
        self.idx, self.w = idx, w
        n_t = len(self.target_points)

        if self.mode == "local":
            Ft, resid = local_moment_correction(xs, F, self.target_points, idx, w)
            if source_moments is not None:
                resid = resid + np.asarray(source_moments, float)
                # also try to carry the applied moments with force couples
                r = self.target_points[idx] - xs[:, None, :]
                df, resid = _min_norm_correction(r, w, resid)
                np.add.at(Ft, idx.ravel(), df.reshape(-1, 3))
            Mt = np.zeros((n_t, 3))
            np.add.at(Mt, idx.ravel(), (w[..., None] * resid[:, None, :]).reshape(-1, 3))
        else:
            Ft = np.zeros((n_t, 3))
            np.add.at(Ft, idx.ravel(), (w[..., None] * F[:, None, :]).reshape(-1, 3))
            if ref is None:
                ref = xs.mean(axis=0)
            ref = np.asarray(ref, float)
            Msrc = np.cross(xs - ref, F).sum(axis=0)
            if source_moments is not None:
                Msrc = Msrc + np.asarray(source_moments, float).sum(axis=0)
            Mtgt = np.cross(self.target_points - ref, Ft).sum(axis=0)
            active = np.unique(idx)
            r = (self.target_points[active] - ref)[None]
            wa = np.bincount(idx.ravel(), w.ravel(), minlength=n_t)[active][None]
            df, res = _min_norm_correction(r, wa / wa.sum(), (Msrc - Mtgt)[None])
            Ft[active] += df[0]
            Mt = np.zeros((n_t, 3))
            Mt[active] = (wa[0] / wa.sum())[:, None] * res[0][None, :]

        if self.nodal_moments:
            return Ft, Mt
        return Ft
