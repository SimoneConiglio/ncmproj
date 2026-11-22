r"""Weighted Average Continuity Approach (WACA).

Every source point :math:`s` (e.g. an aerodynamic panel centroid carrying a
force :math:`\mathbf F_s`) is coupled to its ``k`` nearest structural nodes
:math:`j` with normalised weights

.. math:: w_{sj} = \frac{\phi(d_{sj}/R_s)}{\sum_l \phi(d_{sl}/R_s)},\qquad \sum_j w_{sj}=1,

where :math:`\phi` is a compactly supported, continuous kernel and
:math:`R_s` is a support radius slightly larger than the distance to the
``k``-th neighbour.  Because :math:`\phi(1)=0`, a node enters/leaves the
stencil with zero weight, so the interpolation is *continuous* as the source
point moves across the structural mesh (no jumps at element borders, unlike
nearest-element projection).

The weights form a transfer matrix :math:`H` (``n_src x n_tgt``):

* displacements (structure -> source):  :math:`\mathbf u_s = H\,\mathbf u_t`
* loads (source -> structure):          :math:`\mathbf F_t = H^T \mathbf F_s`

Using :math:`H^T` for loads makes the transfer conservative in virtual work
(:math:`\mathbf F_s\cdot\mathbf u_s = \mathbf F_t\cdot\mathbf u_t`) and,
thanks to the partition of unity, it preserves the total force exactly.  The
total moment is *not* preserved unless the weights reproduce linear fields
(:math:`\sum_j w_{sj}\mathbf x_j=\mathbf x_s`), which is what the moment
correction (see :mod:`ncmproj.moment_correction`) restores.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def wendland_c2(q):
    """Wendland C2 kernel, support [0, 1]."""
    q = np.clip(q, 0.0, 1.0)
    return (1.0 - q) ** 4 * (4.0 * q + 1.0)


def inverse_distance(q, power=2.0, eps=1e-12):
    """Shepard-type kernel tapered to zero at q=1 to keep continuity."""
    q = np.clip(q, 0.0, 1.0)
    return (1.0 / (q + eps) ** power) * (1.0 - q) ** 2


class WeightedAverageContinuity:
    """Weighted Average Continuity Approach transfer operator.

    Parameters
    ----------
    target_points : (n_t, 3) array
        Structural node coordinates.
    k : int
        Number of structural nodes in each source stencil.
    kernel : callable
        Kernel ``phi(q)`` on [0, 1] with ``phi(1) = 0``.
    support_factor : float or None
        None (default): ``R_s = d_{k+1}``, the distance to the (k+1)-th node,
        which makes the weights continuous in the source position.  A float
        gives ``R_s = support_factor * d_k`` (cheaper, only piecewise continuous).
    """

    def __init__(self, target_points, k=4, kernel=wendland_c2, support_factor=None):
        self.target_points = np.atleast_2d(np.asarray(target_points, float))
        if self.target_points.shape[1] == 2:
            self.target_points = np.c_[self.target_points, np.zeros(len(self.target_points))]
        if support_factor is not None and support_factor <= 1.0:
            raise ValueError("support_factor must be > 1")
        self.k = int(min(k, len(self.target_points)))
        self.kernel = kernel
        self.support_factor = support_factor
        self._tree = cKDTree(self.target_points)
        self.H = None

    # -- construction ----------------------------------------------------
    def stencil(self, source_points):
        """Return ``(idx, w)`` with shapes (n_s, k): node indices and weights."""
        xs = _as3d(source_points)
        kq = min(self.k + 1, len(self.target_points))
        d, idx = self._tree.query(xs, k=kq)
        d, idx = d.reshape(len(xs), -1), idx.reshape(len(xs), -1)
        if self.support_factor is None and kq > self.k:
            # Strictly continuous: R = distance to the (k+1)-th node, so a node
            # always enters/leaves the stencil with exactly zero weight.
            R = d[:, self.k:self.k + 1]
        else:
            R = (self.support_factor or 1.25) * d[:, self.k - 1:self.k]
        d, idx = d[:, :self.k], idx[:, :self.k]
        R = np.maximum(R, 1e-12)
        phi = self.kernel(d / R)
        exact = d[:, :1] < 1e-12  # coincident node: take it exactly
        phi = np.where(exact.any(axis=1, keepdims=True),
                       (d < 1e-12).astype(float), phi)
        bad = phi.sum(axis=1) <= 0  # equidistant degenerate case
        phi[bad] = 1.0
        w = phi / phi.sum(axis=1, keepdims=True)
        return idx, w

    def build(self, source_points):
        """Assemble and store the sparse transfer matrix ``H`` (n_s x n_t)."""
        self.source_points = _as3d(source_points)
        self.idx, self.w = self.stencil(self.source_points)
        n_s = len(self.source_points)
        rows = np.repeat(np.arange(n_s), self.idx.shape[1])
        self.H = csr_matrix((self.w.ravel(), (rows, self.idx.ravel())),
                            shape=(n_s, len(self.target_points)))
        return self.H

    # -- application -----------------------------------------------------
    def transfer_loads(self, source_points, source_forces):
        """Source forces (n_s, 3) -> structural nodal forces (n_t, 3)."""
        H = self.build(source_points)
        return np.asarray(H.T @ np.asarray(source_forces, float))

    def interpolate(self, target_values, source_points=None):
        """Structural nodal field (n_t, m) -> source points (n_s, m)."""
        if source_points is not None or self.H is None:
            self.build(source_points)
        return np.asarray(self.H @ np.asarray(target_values, float))


def _as3d(p):
    p = np.atleast_2d(np.asarray(p, float))
    if p.shape[1] == 2:
        p = np.c_[p, np.zeros(len(p))]
    return p
