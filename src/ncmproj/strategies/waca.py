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

    #: ratio of the largest to the smallest master edge above which WACA is
    #: warned against: S1^-1 M1 then mixes very different supports and
    #: amplifies the ill-conditioning of the base (a coarse master with a
    #: finely discretised fillet: 30-60 % error in the fillet study)
    MAX_SIZE_RATIO = 6.0

    def build(self, slave, master):
        self._warn_size_ratio(master)
        P = self.base.build(slave, master)
        P = P.toarray() if hasattr(P, "toarray") else np.asarray(P)
        M1, M2 = master.mass(), slave.mass()
        S1, S2 = M1.sum(1), M2.sum(1)
        return solve(M2, (S2[:, None] * P / S1[None, :]) @ M1, assume_a="sym")

    def _warn_size_ratio(self, master):
        import warnings
        edges = [np.linalg.norm(master.x[b.conn] - np.roll(master.x[b.conn], 1, axis=1), axis=2).ravel()
                 for b in master.blocks if b.etype.dim > 0 and b.conn.shape[1] > 1]
        if not edges:
            return
        e = np.concatenate(edges)
        e = e[e > 0]
        if len(e) and e.max() > self.MAX_SIZE_RATIO * e.min():
            warnings.warn(f"WACA on a master whose edge lengths vary by {e.max() / e.min():.1f} x "
                          f"(> {self.MAX_SIZE_RATIO}): the averaging amplifies the base errors; "
                          "prefer 'mortar' or 'projection', or a graded master mesh", stacklevel=3)
