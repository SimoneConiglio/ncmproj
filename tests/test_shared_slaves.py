"""A slave tied to several masters: merged masters, shared slave points, MPC chains."""
import logging
import os
import sys
import warnings

import numpy as np
import pytest

import ncmproj as ncm

sys.path.insert(0, os.path.dirname(__file__))
from make_decks import plate  # noqa: E402


def two_master_deck(path, chain=False, cycle=False):
    """Two master plates side by side (x 0-5 and 5-10, sharing the line x = 5),
    one slave plate over both. TIE 1: slave -> left master, TIE 2: slave ->
    right master (the slave points near x = 5 are within both searches).
    ``chain``: TIE 3 ties a spot point to the slave plate (a dependent point
    of TIE 1/2 becomes independent in TIE 3). ``cycle``: TIE 4 ties the left
    master back to the slave plate."""
    gl, ql = plate(2, 0.0, 1, 1, 1, size=5.0)
    gr, qr = plate(2, 0.0, 101, 101, 1, size=5.0)
    gr = {g: (x + 5.0, y, z) for g, (x, y, z) in gr.items()}
    # share the nodes of the line x = 5
    same = {g: next(k for k, v in gl.items() if np.allclose(v, x)) for g, x in gr.items() if np.isclose(x[0], 5.0)}
    gr = {g: x for g, x in gr.items() if g not in same}
    qr = [(e, p, [same.get(n, n) for n in nodes]) for e, p, nodes in qr]
    gs, qs = plate(4, 0.0, 1001, 1001, 2, size=10.0)
    lines = ["SUBCASE 1", "  SPC = 1", "  LOAD = 10", "BEGIN BULK"]
    spots = {5001: (4.0, 4.0, 0.0)}
    for g, x in {**gl, **gr, **gs, **spots}.items():
        lines.append(f"GRID,{g},,{x[0]:.10g},{x[1]:.10g},{x[2]:.10g}")
    for e, p, nodes in ql + qr + qs:
        lines.append(f"CQUAD4,{e},{p}," + ",".join(map(str, nodes)))
    el, er, es = [e for e, _, _ in ql], [e for e, _, _ in qr], [e for e, _, _ in qs]
    lines += ["PSHELL,1,1,1.0", "PSHELL,2,1,1.0", "MAT1,1,210000.,,0.3",
              "SURF,31,ELEM,LIST", "," + ",".join(map(str, el)),
              "SURF,32,ELEM,LIST", "," + ",".join(map(str, er)),
              "SURF,33,ELEM,PROP", ",2",
              "TIE,1,,33,31,,0.01", "TIE,2,,33,32,,0.01"]
    if chain or cycle:
        lines += ["SET,23,GRID,LIST", ",5001", "TIE,3,,23,33,,0.01"]
    if cycle:
        lines += ["SET,24,GRID,LIST", "," + ",".join(map(str, gl)), "TIE,4,,24,33,,0.01"]
    lines += ["SPC1,1,123456,1,2,3", "FORCE,10,1012,,1.,1.,0.,0.", "ENDDATA"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def test_merge_shares_nodes_and_drops_duplicate_elements():
    a = ncm.surface(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.]]), quads=[[0, 1, 2, 3]])
    b = ncm.surface(np.array([[1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0.]]), quads=[[0, 1, 2, 3]])
    a.node_ids, b.node_ids = np.array([1, 2, 3, 4]), np.array([2, 5, 6, 3])
    m = ncm.InterfaceMesh.merge([a, b, a])
    assert m.n == 6 and sum(len(bk.conn) for bk in m.blocks) == 2 and m.parts == [0, 1]
    b.x[0] += 0.5
    with pytest.raises(ValueError, match="different coordinates"):
        ncm.InterfaceMesh.merge([a, b])


def test_merged_masters_join_smoothly_or_split_at_an_angle():
    from ncmproj.features import smooth_patches
    left = ncm.surface(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.]]), quads=[[0, 1, 2, 3]])
    right = ncm.surface(np.array([[1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0.]]), quads=[[0, 1, 2, 3]])
    left.node_ids, right.node_ids = np.array([1, 2, 3, 4]), np.array([2, 5, 6, 3])
    m = ncm.InterfaceMesh.merge([left, right])
    assert len(np.unique(np.concatenate(smooth_patches(m)))) == 1        # coplanar: one surface
    right.x[[1, 2], 2] = 1.0                                             # folded by 45 degrees
    m = ncm.InterfaceMesh.merge([left, right])
    assert len(np.unique(np.concatenate(smooth_patches(m)))) == 2


def test_connect_to_two_masters_is_balanced():
    x = np.linspace(0, 1, 3)
    def plate_(x0, ids0):
        X, Y = np.meshgrid(x + x0, x)
        s = ncm.surface(np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()],
                        quads=[[i + 3 * j, i + 1 + 3 * j, i + 4 + 3 * j, i + 3 + 3 * j] for j in range(2) for i in range(2)])
        s.node_ids = ids0 + np.arange(9)
        return s
    left, right = plate_(0.0, 0), plate_(1.0, 100)
    right.node_ids[[0, 3, 6]] = left.node_ids[[2, 5, 8]]                 # shared junction line
    xs = np.linspace(0, 2, 8); X, Y = np.meshgrid(xs, np.linspace(0, 1, 5))
    slave = ncm.surface(np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()],
                        quads=[[i + 8 * j, i + 1 + 8 * j, i + 9 + 8 * j, i + 8 + 8 * j] for j in range(4) for i in range(7)])
    X1, Y1 = np.meshgrid(np.linspace(0, 2, 5), x)
    whole = ncm.surface(np.c_[X1.ravel(), Y1.ravel(), 0 * X1.ravel()],
                        quads=[[i + 5 * j, i + 1 + 5 * j, i + 6 + 5 * j, i + 5 + 5 * j] for j in range(2) for i in range(4)])
    for method in ("mortar", "waca", "rbf"):
        op = ncm.connect([left, right], slave, method=method)
        ref = ncm.connect(whole, slave, method=method)
        assert op.master.n == 15
        c = op.check()
        assert c["force_balance"] < 1e-12 and c["moment_balance"] < 1e-12
        # the union of the two masters behaves as the single plate they form
        u = lambda X: np.c_[X[:, 0], X[:, 1] ** 2, X[:, 0] * X[:, 1]] * 1e-3
        assert np.allclose(op.interpolate(u(op.master.x)), ref.interpolate(u(ref.master.x)), atol=1e-15)


def test_ties_sharing_slave_points_are_connected_once(tmp_path, caplog):
    deck, out = tmp_path / "t.fem", tmp_path / "o.fem"
    two_master_deck(str(deck))
    with caplog.at_level(logging.WARNING, logger="ncmproj"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops = ncm.replace_tie(str(deck), str(out), method="mortar")
    assert set(ops) == {1} and ops.merged == {2: 1}
    assert "[shared_slave]" in caplog.text
    eqs = ops[1].mpc_equations()
    dep = [(e.slave, e.comp) for e in eqs]
    assert len(dep) == len(set(dep)) == 3 * 15                           # the 15 slave points over the masters, once each
    text = out.read_text()
    assert "$ncmproj$ TIE,1" in text and "$ncmproj$ TIE,2" in text


def test_chain_is_reported_and_cycle_refused(tmp_path, caplog):
    deck, out = tmp_path / "t.fem", tmp_path / "o.fem"
    two_master_deck(str(deck), chain=True)
    with caplog.at_level(logging.INFO, logger="ncmproj"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ncm.replace_tie(str(deck), str(out), method="projection", correction=None)
    assert "[chain]" in caplog.text
    two_master_deck(str(deck), cycle=True)
    with pytest.raises(ValueError, match="circular MPC dependency"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ncm.replace_tie(str(deck), str(out), method="projection", correction=None)
