"""(Re-localized) radial basis function interpolation, paper eq. (24)-(30)."""
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from .base import InterpolationStrategy, register


def wendland(r, rs):
    q = np.asarray(r) / rs
    return np.where(q < 1, (1 - q) ** 4 * (1 + 4 * q), 0.0)


def wendland_prime(r, rs):
    """d phi / d r."""
    q = np.asarray(r) / rs
    return np.where(q < 1, -20 * q * (1 - q) ** 3 / rs, 0.0)


@register("rbf", "rl-rbf")
class RBFStrategy(InterpolationStrategy):
    """Wendland C2 RBF interpolation on the master nodes.

    Parameters
    ----------
    radius_factor : float
        Support radius = factor x mean master element size.
    relocalized : bool
        Rescale rows to sum to one (RL-RBF, eq. 22).
    radius : float, optional
        Absolute support radius (frozen); ``None`` derives it from the mesh size.
    feature_angle : float or None
        Split a 2D master along its feature edges (degrees) and interpolate
        each slave node from the patches nearest to it only
        (:mod:`ncmproj.features`); ``None`` disables it.
    detour_ratio : float or None
        Drop the master nodes inside the support whose distance along the
        master exceeds this ratio x the straight one (stencils jumping across
        a gap, e.g. a filleted U); ``None`` disables it.
    """

    def __init__(self, radius_factor=3.0, relocalized=True, radius=None, feature_angle=30.0,
                 detour_ratio=1.5):
        self.radius_factor: float = radius_factor
        self.relocalized: bool = relocalized
        self.fixed_radius: float | None = radius           # absolute radius (frozen); None = from mesh size
        self.feature_angle: float | None = feature_angle
        self.detour_ratio: float | None = detour_ratio

    def radius(self, master):
        return self.fixed_radius if self.fixed_radius is not None else self.radius_factor * master.element_size()

    def freeze(self, slave, master):
        from copy import deepcopy
        c = deepcopy(self); c.fixed_radius = self.radius(master)
        return c

    def build(self, slave, master):
        from ..features import allowed_master_nodes
        rs = self.radius(master)
        allowed = allowed_master_nodes(master, slave.x, self.feature_angle, radius=rs,
                                       detour_ratio=self.detour_ratio)
        groups = {(): (np.arange(slave.n), np.arange(master.n))} if allowed is None else {}
        if allowed is not None:
            rows = {}
            for j, a in enumerate(allowed):
                rows.setdefault(tuple(a), []).append(j)
            groups = {k: (np.array(v), np.array(k)) for k, v in rows.items()}
        P = np.zeros((slave.n, master.n))
        for rows, cols in groups.values():
            Phi = wendland(cdist(master.x[cols], master.x[cols]), rs)
            Psi = wendland(cdist(slave.x[rows], master.x[cols]), rs)
            P[np.ix_(rows, cols)] = solve(Phi, Psi.T, assume_a="sym").T
        if self.relocalized:
            P = P / P.sum(axis=1, keepdims=True)
        return P
