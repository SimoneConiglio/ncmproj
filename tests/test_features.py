"""Surfaces with sharp edges: U profiles glued face to face (feature-edge patches)."""
import warnings

import numpy as np
import pytest

import ncmproj as ncm
from ncmproj.features import allowed_master_nodes, smooth_patches


def u_surface(width, height, n_side, n_bottom, length=6.0, n_len=4, kind="quad4"):
    """U channel section in (x, z), extruded along y."""
    sec = [(-width / 2, height - height * k / n_side) for k in range(n_side)] + \
          [(-width / 2 + width * k / n_bottom, 0.0) for k in range(n_bottom)] + \
          [(width / 2, height * k / n_side) for k in range(n_side + 1)]
    m = len(sec)
    X = np.array([[x, y, z] for y in np.linspace(0, length, n_len + 1) for (x, z) in sec])
    q = [[j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i] for j in range(n_len) for i in range(m - 1)]
    if kind == "tri3":
        return ncm.surface(X, tris=[t for e in q for t in ([e[0], e[1], e[2]], [e[0], e[2], e[3]])])
    return ncm.surface(X, quads=q)


def opening(X, width):
    """Flanks rotating outwards about the bottom corners: continuous, kink at the corners."""
    u = np.zeros_like(X)
    left, right = X[:, 0] <= -width / 2 + 1e-9, X[:, 0] >= width / 2 - 1e-9
    u[left, 0], u[right, 0] = -0.01 * X[left, 2], 0.01 * X[right, 2]
    return u


def gap_weight(op, width):
    """Largest weight a slave flank node takes from master nodes of the facing flank (above the bottom)."""
    def side(x):
        return np.where(x[:, 0] <= -width / 2 + 1e-9, 0, np.where(x[:, 0] >= width / 2 - 1e-9, 2, 1))
    fs, fm = side(op.slave.x), side(op.master.x)
    across = ((fs[:, None] == 0) & (fm[None, :] == 2) | (fs[:, None] == 2) & (fm[None, :] == 0)) \
        & (op.slave.x[:, 2] > 1e-9)[:, None] & (op.master.x[:, 2] > 1e-9)[None, :]
    W = np.abs(op.matrix.toarray()).reshape(op.slave.n, 3, op.master.n, 3).max(axis=(1, 3))
    return (W * across).sum(1).max()


@pytest.mark.parametrize("kind", ["quad4", "tri3"])
def test_u_profile_has_three_patches(kind):
    patches = smooth_patches(u_surface(1.0, 3.0, 3, 3, kind=kind))
    assert len(np.unique(np.concatenate(patches))) == 3


def test_smooth_surface_is_not_restricted():
    x = np.linspace(-5, 5, 5); X, Y = np.meshgrid(x, x)
    Z = np.sqrt(25.0 ** 2 - X ** 2 - Y ** 2) - 25.0
    s = ncm.surface(np.c_[X.ravel(), Y.ravel(), Z.ravel()],
                    quads=[[i + 5 * j, i + 1 + 5 * j, i + 6 + 5 * j, i + 5 + 5 * j] for j in range(4) for i in range(4)])
    assert allowed_master_nodes(s, s.x) is None


def test_corner_node_keeps_both_patches():
    M = u_surface(1.0, 3.0, 3, 3)
    corner = np.array([[-0.5, 3.0, 0.0]])
    a = allowed_master_nodes(M, corner)[0]
    xs = M.x[a]
    on_left_flank = (np.abs(xs[:, 0] + 0.5) < 1e-9) & (xs[:, 2] > 1e-9)
    on_bottom = (np.abs(xs[:, 2]) < 1e-9) & (xs[:, 0] > -0.5 + 1e-9)
    assert on_left_flank.any() and on_bottom.any()


@pytest.mark.parametrize("method,correction", [("rbf", None), ("rbf", "rigid"), ("waca", "rigid"),
                                               ("projection", "rigid+static"), ("mortar", "rigid")])
def test_no_weight_across_a_narrow_u(method, correction):
    """Without feature patches an RBF couples facing flanges through the gap (15 % here)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M, S = u_surface(1.0, 3.0, 3, 3), u_surface(1.0, 3.0, 7, 6, n_len=9)
        op = ncm.connect(M, S, method=method, correction=correction)
        assert gap_weight(op, 1.0) < 1e-12
        c = op.check()
        assert c["force_balance"] < 1e-12
        if correction:
            assert c["moment_balance"] < 1e-12


def test_feature_patches_reduce_the_rbf_error_on_a_narrow_u():
    M, S = u_surface(1.0, 3.0, 3, 3), u_surface(1.0, 3.0, 7, 6, n_len=9)
    um, us = opening(M.x, 1.0), opening(S.x, 1.0)
    err = {}
    for fa in (None, 30.0):
        op = ncm.connect(M, S, method="rbf", correction=None, feature_angle=fa)
        err[fa] = np.abs(op.interpolate(um) - us).max() / np.abs(us).max()
        if fa is None:
            assert gap_weight(op, 1.0) > 0.1                                 # the problem being fixed
    assert err[30.0] < 0.5 * err[None]
