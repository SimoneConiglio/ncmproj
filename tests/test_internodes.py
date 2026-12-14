"""INTERNODES: operators, conservation, the coupled solve and the export refusal."""
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

import ncmproj as ncm

sys.path.insert(0, os.path.dirname(__file__))
from test_api import grid  # noqa: E402


@pytest.mark.parametrize("interpolation", ["lagrange", "rbf"])
def test_force_operator_is_mass_weighted_reverse_interpolation(interpolation):
    m, s = grid(4), grid(7)
    op = ncm.internodes(m, s, interpolation=interpolation)
    name = "projection" if interpolation == "lagrange" else "rbf"
    reverse = ncm.make_strategy(name).freeze(m, s).build(m, s)
    reverse = reverse.toarray() if hasattr(reverse, "toarray") else reverse
    Qn = m.mass() @ reverse @ np.linalg.inv(s.mass())
    assert np.abs(op.force_matrix.toarray() - np.kron(Qn, np.eye(3))).max() < 1e-10
    assert op.matrix.shape == (3 * s.n, 3 * m.n) and op.force_matrix.shape == (3 * m.n, 3 * s.n)
    assert not np.allclose(op.force_matrix.toarray(), op.matrix.T.toarray())


def test_rigid_correction_makes_the_force_transfer_exact():
    m, s = grid(4), grid(7)                       # curved surfaces: no exact transfer without correction
    plain = ncm.internodes(m, s).check()
    fixed = ncm.internodes(m, s, correction="rigid").check()
    assert plain["transfer_moment_error"] > 1e-6
    assert fixed["transfer_force_error"] < 1e-10 and fixed["transfer_moment_error"] < 1e-10
    assert fixed["moment_balance"] < 1e-10


def test_transfer_uses_the_force_operator():
    m, s = grid(3), grid(5)
    op = ncm.internodes(m, s, correction="rigid")
    f = np.random.default_rng(0).normal(size=(s.n, 3))
    fm = op.transfer(f)
    assert np.allclose(fm.ravel(), op.force_matrix @ f.ravel())
    assert np.allclose(fm.sum(0), f.sum(0))       # resultant kept by the correction


def test_connect_dispatches_and_export_is_refused(tmp_path):
    m, s = grid(3), grid(5)
    op = ncm.connect(m, s, method="internodes", correction=None)
    assert isinstance(op, ncm.InternodesOperator) and op.interpolation == "lagrange"
    with pytest.raises(NotImplementedError, match="cannot be written"):
        ncm.write_mpc(op, tmp_path / "x.bdf")
    with pytest.raises(ValueError, match="kinematic correction"):
        ncm.internodes(m, s, correction="rigid+static")
    with pytest.raises(ValueError, match="interpolation"):
        ncm.internodes(m, s, interpolation="cubic")


def test_rebuild_keeps_the_force_operator():
    m, s = grid(3), grid(5)
    op = ncm.internodes(m, s)
    shift = np.array([1.0, -2.0, 0.5])            # a rigid translation of both sides changes nothing
    moved = op.rebuild(slave_x=s.x + shift, master_x=m.x + shift)
    assert moved.force_matrix.shape == op.force_matrix.shape
    assert np.abs(moved.force_matrix - op.force_matrix).max() < 1e-6


def test_solve_matches_the_paper_benchmark():
    """The block benchmark (flat, k = 1) solved with the package operator equals the
    benchmark's own INTERNODES-Lagrange."""
    from ncmproj.paper import benchmark as B, fem
    cfg = replace(B.CONFIG1, radius=float("inf"), n_upper=4, nz_upper=4, nz_lower=8, n_ref=4)
    m_up, K_up, S1 = B.domain(cfg, "upper", 4)
    m_lo, K_lo, S2 = B.domain(cfg, "lower", 3)
    f = fem.traction_load(m_up, m_up.face("zmax"), B.LOADS["bending-traction"])
    bottom = m_lo.face_nodes("zmin")
    up = ncm.Subdomain(K_up, f, S1.global_nodes)
    lo = ncm.Subdomain(K_lo, np.zeros(m_lo.ndof), S2.global_nodes, (3 * bottom[:, None] + np.arange(3)).ravel())
    master = ncm.surface(S2.x, S2.quads); slave = ncm.surface(S1.x, S1.quads)
    op = ncm.internodes(master, slave)
    u_m, u_s = ncm.solve_tied(lo, up, op.matrix, op.force_matrix)
    a1, a2 = np.ones(S1.n, bool), np.ones(S2.n, bool)
    Pi, Q = B.tie("Internodes-Lagrange", S1, S2, a1, a2, "2", None)
    v_m, v_s = ncm.solve_tied(lo, up, Pi, Q)
    assert np.abs(u_s - v_s).max() < 1e-10 * np.abs(v_s).max()
