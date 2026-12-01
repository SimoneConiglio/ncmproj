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

    radius_factor : support radius = factor x mean master element size.
    relocalized   : rescale rows to sum to one (RL-RBF, eq. 22).
    """

    def __init__(self, radius_factor=3.0, relocalized=True, radius=None):
        self.radius_factor: float = radius_factor
        self.relocalized: bool = relocalized
        self.fixed_radius: float | None = radius           # absolute radius (frozen); None = from mesh size

    def radius(self, master):
        return self.fixed_radius if self.fixed_radius is not None else self.radius_factor * master.element_size()

    def freeze(self, slave, master):
        from copy import deepcopy
        c = deepcopy(self); c.fixed_radius = self.radius(master)
        return c

    def build(self, slave, master):
        rs = self.radius(master)
        Phi = wendland(cdist(master.x, master.x), rs)
        Psi = wendland(cdist(slave.x, master.x), rs)
        P = solve(Phi, Psi.T, assume_a="sym").T
        if self.relocalized:
            P = P / P.sum(axis=1, keepdims=True)
        return P
