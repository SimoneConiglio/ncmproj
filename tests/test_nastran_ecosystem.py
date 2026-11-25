"""Integration tests with the owner's Nastran ecosystem: ``nastran_rw`` (reader / writer)
and ``nastran_sv`` (linear solver). Skipped when they are not installed.

* the decks ncmproj reads are read identically by nastran_rw;
* the MPC / RBE3 cards ncmproj writes read *strictly* in nastran_rw;
* nastran_sv's glued contact (node-to-segment on the translations, IGLUE 1) equals the
  same deck where ncmproj replaced the BCONECT by MPCs with the projection strategy;
* the other strategies / corrections, solved by nastran_sv, against a conforming mesh.
"""
import os
import sys

import numpy as np
import pytest

nr = pytest.importorskip("nastran_rw")
sv = pytest.importorskip("nastran_sv")

import ncmproj as ncm  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from make_decks import glued_blocks_deck, glued_plates_deck  # noqa: E402


def displacements(path):
    """{grid id: (6,)} of a SOL 101 deck solved by nastran_sv."""
    model = nr.Model.read(str(path), strict=True)
    static = sv.Solver(model, threads=1).statics()
    table = next(t for t in static.results.result_tables if str(t.kind) == "displacements")
    data = np.asarray(table.data)[0]
    return {int(n): data[r] for r, n in enumerate(np.asarray(table.node_ids))}


@pytest.fixture(scope="module")
def blocks(tmp_path_factory):
    d = tmp_path_factory.mktemp("blocks")
    glued = glued_blocks_deck(str(d / "glued.bdf"))
    ref = glued_blocks_deck(str(d / "reference.bdf"), n_low=6, n_up=6, nz=6, conforming=True)
    return d, glued, ref


# ------------------------------------------------------------------ reading
def test_reader_agrees_with_nastran_rw(tmp_path):
    """Positions in the basic system (CORD2R, free / small / large fields, INCLUDE) and connectivity."""
    deck = tmp_path / "plates.bdf"
    glued_plates_deck(str(deck))
    ours = ncm.read_deck(str(deck))
    theirs = nr.Model.read(str(deck), strict=True)
    t = theirs.queries.nodes_table().to_pydict()
    assert len(t["nid"]) == len(ours.grids)
    for k, gid in enumerate(t["nid"]):
        assert np.allclose(ours.grids[gid], [t["x"][k], t["y"][k], t["z"][k]], atol=1e-12)
    assert sorted(ours.elements) == sorted(int(i) for i in np.asarray(theirs.cquad4.ids))


def test_projection_agrees_with_nastran_rw_contact_pairs(blocks):
    """ncmproj's closest-point projection = nastran_rw's MSC geometric search (glued node pairs)."""
    _, glued, _ = blocks
    m = ncm.read_deck(glued)
    theirs = nr.Model.read(glued, strict=True).queries.contact_node_pairs(rule="msc").to_pydict()
    master = m.surface(bcbody=1)
    pts = np.array([m.grids[n] for n in theirs["nid"]])
    pr = master.project(pts)
    assert np.abs(pr.dist).max() < 1e-12 and np.abs(np.asarray(theirs["distance"])).max() < 1e-12
    feet = np.c_[theirs["x"], theirs["y"], theirs["z"]] + np.c_[theirs["surface_dx"], theirs["surface_dy"], theirs["surface_dz"]]
    assert np.abs(pr.foot - feet).max() < 1e-12
    # same set of glued grid points as ncmproj keeps with the BCONPRG ERROR distance
    slave = m.surface(bcbody=2)
    tied = slave.node_ids[master.project(slave.x).dist <= 1e-3]
    assert sorted(tied) == sorted(theirs["nid"])


# ------------------------------------------------------------------ writing
def test_written_mpc_and_rbe3_read_strictly(tmp_path, blocks):
    d, glued, _ = blocks
    out = tmp_path / "mpc.bdf"
    ncm.replace_bconect(glued, str(out), method="waca", correction="rigid")
    model = nr.Model.read(str(out), strict=True)
    assert "MPC" in model.to_string()
    plate = ncm.surface(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float), quads=[[0, 1, 2, 3]],
                        node_ids=[1, 2, 3, 4])
    op = ncm.connect(plate, ncm.nodes([[0.3, 0.6, 0.0]], node_ids=[10]))
    rbe = tmp_path / "rbe3.bdf"
    ncm.write_rbe3(op, str(rbe), eid0=50)
    txt = "SOL 101\nCEND\nBEGIN BULK\n" + "".join(f"GRID,{i},,{x},{y},0.\n" for i, (x, y) in
                                                   zip([1, 2, 3, 4, 10], [(0, 0), (1, 0), (1, 1), (0, 1), (.3, .6)]))
    (tmp_path / "rbe3_deck.bdf").write_text(txt + rbe.read_text() + "ENDDATA\n")
    nr.Model.read(str(tmp_path / "rbe3_deck.bdf"), strict=True)


# ------------------------------------------------------------ solving
def test_projection_mpcs_equal_nastran_sv_glued_contact(tmp_path, blocks):
    _, glued, _ = blocks
    out = tmp_path / "projection.bdf"
    ncm.replace_bconect(glued, str(out), method="projection", correction=None)
    u_glued, u_mpc = displacements(glued), displacements(out)
    scale = max(np.abs(v[:3]).max() for v in u_glued.values())
    err = max(np.abs(u_glued[n][:3] - u_mpc[n][:3]).max() for n in u_glued) / scale
    assert err < 1e-8, err


def _tip(u):
    return max(np.linalg.norm(v[:3]) for k, v in u.items() if k > 100000)


@pytest.fixture(scope="module")
def ladder(tmp_path_factory):
    """Tip displacement of each variant on two mesh levels, against a fine conforming mesh."""
    d = tmp_path_factory.mktemp("ladder")
    ref = _tip(displacements(glued_blocks_deck(str(d / "ref.bdf"), n_low=12, n_up=12, nz=12, conforming=True)))
    variants = [("projection", None), ("projection", "rigid"), ("mortar", None), ("mortar", "rigid"),
                ("waca", None), ("waca", "rigid"), ("waca", "rigid+static")]
    err = {}
    for level, (nl, nu, nz) in enumerate([(2, 3, 2), (4, 6, 4)]):
        glued = glued_blocks_deck(str(d / f"glued{level}.bdf"), n_low=nl, n_up=nu, nz=nz)
        for meth, corr in variants:
            out = d / f"{meth}_{corr}_{level}.bdf"
            ncm.replace_bconect(glued, str(out), method=meth, correction=corr)
            err[(meth, corr, level)] = abs(_tip(displacements(out)) - ref) / ref
    return variants, err


def test_every_variant_converges_to_the_conforming_mesh(ladder):
    variants, err = ladder
    for meth, corr in variants:
        assert err[(meth, corr, 1)] < err[(meth, corr, 0)] < 0.25, (meth, corr)


def test_moment_correction_does_not_degrade_and_improves_waca(ladder):
    """Within 0.1 percentage point for projection / mortar (already almost moment-balanced
    on this flat face), and a clear gain for WACA."""
    variants, err = ladder
    for level in (0, 1):
        for meth in ("projection", "mortar", "waca"):
            assert err[(meth, "rigid", level)] <= err[(meth, None, level)] + 1e-3
        assert err[("waca", "rigid", level)] < 0.8 * err[("waca", None, level)]
