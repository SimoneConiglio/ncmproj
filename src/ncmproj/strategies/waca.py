"""Weighted Average Continuity Approach (Decorator over a base strategy)."""
import numpy as np
from scipy.linalg import solve

from .base import InterpolationStrategy, make_strategy, register


@register("waca")
class WACAStrategy(InterpolationStrategy):
    r"""Continuity of the shape-function weighted averages (paper eq. 62-66):

    .. math:: Π^* = M_2^{-1} S_2\, Π_{base}\, S_1^{-1} M_1

    ``base`` is any strategy spec (default RL-RBF). For a 0D slave or master
    the corresponding mass is the identity and WACA reduces to the base.
    """

    def __init__(self, base="rbf"):
        self.base: InterpolationStrategy = make_strategy(base)

    def freeze(self, slave, master):
        from copy import deepcopy
        c = deepcopy(self); c.base = self.base.freeze(slave, master)
        return c

    def build(self, slave, master):
        # a strongly graded master is reported by ncmproj.diagnostics ("graded_master")
        P = self.base.build(slave, master)
        P = P.toarray() if hasattr(P, "toarray") else np.asarray(P)
        M1, M2 = master.mass(), slave.mass()
        S1, S2 = M1.sum(1), M2.sum(1)
        return solve(M2, (S2[:, None] * P / S1[None, :]) @ M1, assume_a="sym")
