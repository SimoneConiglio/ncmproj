"""INTERNODES (Deparis, Forti, Gervasio & Quarteroni 2016): two interpolations.

The displacements go from master to slave by one interpolation, ``u_s = Π₂₁ u_m``; the
forces go from slave to master by another, ``f_m = Q f_s`` with

.. math:: Q = M_1\\, Π_{12}\\, M_2^{-1}

where ``M₂⁻¹`` turns the slave nodal forces into a traction density, ``Π₁₂`` interpolates
that density at the master nodes and ``M₁`` integrates it back into nodal forces.
``Q`` is not ``Π₂₁ᵀ``: the coupled system is not symmetric, and force, moment and work
balance only up to the discretisation error, ``O(h^p)`` (Deparis & Gervasio 2022), unless
the moment correction is applied to the columns of ``Q``.

Because the force transfer is not the transpose of the motion transfer, INTERNODES cannot
be written as MPC or RBE3 cards (a solver always transfers the forces of a constraint by
its transpose): the operator is for the Python API, with :func:`ncmproj.solve_tied`.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix, identity, issparse, kron

from .corrections import KinematicCorrection, make_correction
from .interface_operator import InterfaceOperator
from .mesh import InterfaceMesh
from .strategies import make_strategy

INTERPOLATIONS = ("lagrange", "rbf")

NOT_EXPORTABLE = ("INTERNODES transfers the forces with Q = M1 Pi12 M2^-1, not with the transpose of "
                  "its motion operator, and MPC or RBE3 cards always transfer the forces of a "
                  "constraint by its transpose: INTERNODES cannot be written into a deck. Use "
                  "ncmproj.solve_tied(master, slave, op.matrix, op.force_matrix) in Python, or a "
                  "method that can be exported (method='mortar').")


class InternodesOperator(InterfaceOperator):
    """INTERNODES interface operator.

    ``matrix`` is the motion operator ``Π₂₁`` (3 n_s x 3 n_m), as for every
    :class:`InterfaceOperator`; ``force_matrix`` is the force operator ``Q``
    (3 n_m x 3 n_s) used by :meth:`transfer` and :meth:`check`.

    interpolation : ``"lagrange"`` (default) interpolates the finite element trace of
        the other side (the node projection), the setting of the analysis of Deparis &
        Gervasio (2022) for interfaces whose geometries match; ``"rbf"`` uses the RL-RBF
        (Deparis, Forti & Quarteroni 2014), their option for slightly non-matching
        geometries. In three-dimensional elasticity the RL-RBF form is one to two orders
        of magnitude less accurate (the convergence study of the paper).
    correction : ``None`` or a kinematic correction (``"rigid"``): applied to the rows of
        ``Π₂₁`` and to the columns of ``Q``, so that resultant and moment are transferred
        exactly; it does not change the convergence of the method.
    """

    def __init__(self, slave: InterfaceMesh, master: InterfaceMesh, interpolation="lagrange",
                 correction=None, drop_tol: float = 1e-14, **strategy_options):
        if interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}, got {interpolation!r}")
        if slave.dim != 2 or master.dim != 2:
            raise ValueError(f"INTERNODES needs two surfaces (2D-2D); got a {slave.dim}D slave and a "
                             f"{master.dim}D master")
        self.interpolation = interpolation
        self._strategy_options = strategy_options
        name = "projection" if interpolation == "lagrange" else "rbf"
        super().__init__(slave, master, make_strategy(name, **strategy_options), correction, drop_tol)
        self.force_matrix: csr_matrix = self._build_force()

    def _reverse_strategy(self):
        name = "projection" if self.interpolation == "lagrange" else "rbf"
        return make_strategy(name, **self._strategy_options).freeze(self.master, self.slave)

    def _build_force(self):
        P12 = self._reverse_strategy().build(self.master, self.slave)       # n_m x n_s
        P12 = P12.toarray() if issparse(P12) else np.asarray(P12)
        M1, M2 = self.master.mass(), self.slave.mass()
        Qn = solve(M2, (M1 @ P12).T, assume_a="sym").T                       # M1 P12 M2^-1
        Q = kron(csr_matrix(Qn), identity(3), format="csr")
        if self.correction is not None:
            # the moment correction acts on the columns of Q, i.e. on the rows of Qᵀ, which
            # map master to slave like Π (Coniglio et al. 2018)
            Q = csr_matrix(self.correction.apply(Q.T.tocsr(), self.slave, self.master)).T.tocsr()
        if self.drop_tol:
            Q.data[np.abs(Q.data) < self.drop_tol * max(np.abs(Q.data).max(), 1e-300)] = 0
            Q.eliminate_zeros()
        return Q

    def rebuild(self, slave_x=None, master_x=None):
        """New operator for moved nodes (same topology, same options)."""
        op = super().rebuild(slave_x, master_x)
        op.interpolation, op._strategy_options = self.interpolation, self._strategy_options
        op.force_matrix = op._build_force()
        return op

    def transfer(self, f_slave):
        """Master nodal forces from slave nodal forces ``(n_s, 3)``: ``Q f``."""
        f = np.asarray(f_slave, float).reshape(self.slave.n, 3)
        return (self.force_matrix @ f.ravel()).reshape(-1, 3)

    def check(self):
        """Conservation diagnostics. ``force_balance`` / ``moment_balance`` are those of the
        motion rows (as for :class:`InterfaceOperator`); ``transfer_force_error`` /
        ``transfer_moment_error`` measure how far ``Q`` is from transferring the resultant
        and the moment (about the origin, lever arms scaled by the interface size) of any
        unit slave force: zero to round-off with the correction, ``O(h^p)`` without."""
        out = super().check()
        L = np.ptp(self.master.x, axis=0).max() or 1.0
        Rm, Rs = _rigid_modes(self.master.x / L), _rigid_modes(self.slave.x / L)
        E = (self.force_matrix.T @ Rm) - Rs                                    # (3 n_s, 6)
        out["transfer_force_error"] = float(np.abs(E[:, :3]).max())
        out["transfer_moment_error"] = float(np.abs(E[:, 3:]).max())
        return out

    def mpc_equations(self, *args, **kwargs):
        raise NotImplementedError(NOT_EXPORTABLE)

    def __repr__(self):
        return (f"InternodesOperator(interpolation={self.interpolation!r}, correction={self.correction!r}, "
                f"shape={self.shape})")


def _rigid_modes(x):
    """(3 n, 6) nodal values of the three translations and three infinitesimal rotations."""
    n = len(x)
    R = np.zeros((n, 3, 6))
    R[:, :, :3] = np.eye(3)
    for k in range(3):
        e = np.zeros(3); e[k] = 1.0
        R[:, :, 3 + k] = np.cross(e, x)
    return R.reshape(3 * n, 6)


def internodes(master: InterfaceMesh, slave: InterfaceMesh, interpolation="lagrange", correction=None,
               **strategy_options) -> InternodesOperator:
    """Build an INTERNODES operator tying ``slave`` to ``master`` (two surfaces).

    Returns an :class:`InternodesOperator`: ``op.matrix`` moves the displacements (master
    to slave), ``op.force_matrix`` the forces (slave to master). Solve a tied problem with
    ``ncmproj.solve_tied(master_sub, slave_sub, op.matrix, op.force_matrix)``. The operator
    cannot be written into a deck (:data:`NOT_EXPORTABLE`).

    Deparis et al. (2016) find each side most accurate when it carries the finer mesh;
    in the convergence study of the paper the fine side as master is the more accurate
    choice for equal element orders.
    """
    corr = correction if isinstance(correction, KinematicCorrection) else make_correction(correction)
    if corr is not None and not isinstance(corr, KinematicCorrection):
        raise ValueError("INTERNODES takes a kinematic correction only (None, 'rigid' or 'affine'): "
                         "its force operator Q is corrected through its columns, not by static columns")
    return InternodesOperator(slave, master, interpolation, corr, **strategy_options)
