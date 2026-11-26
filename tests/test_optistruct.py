"""OptiStruct TIE -> MPC conversion."""
import os
import sys
import warnings

import numpy as np
import pytest

import ncmproj as ncm

sys.path.insert(0, os.path.dirname(__file__))
from make_decks import optistruct_tie_deck  # noqa: E402


def _equations(model):
    return [t for eqs in model.mpcs.values() for t in eqs]


def test_reader_sets_surf_tie(tmp_path):
    deck = tmp_path / "tie.fem"
    optistruct_tie_deck(str(deck))
    m = ncm.read_deck(str(deck))
    assert m.set_types[21] == "ELEM" and len(m.sets[21]) == 16 and m.set_types[23] == "GRID"
    assert m.surf[31] == [21]
    assert m.tie[1]["slave"] == 22 and m.tie[1]["master"] == 31 and m.tie[1]["srchdis"] == 0.01
    assert m.optistruct_side(31).dim == 2 and m.optistruct_side(31).n == 25
    assert m.optistruct_side(22).n == 64 and m.optistruct_side(23).dim == 0


def test_replace_tie_surface_and_nodes(tmp_path):
    deck, out = tmp_path / "tie.fem", tmp_path / "tie_mpc.fem"
    optistruct_tie_deck(str(deck))
    ops = ncm.replace_tie(str(deck), str(out), method="waca", correction="rigid")
    assert set(ops) == {1, 2}
    assert ops[1].slave.dim == 2 and ops[1].slave.n == 64            # surface-to-surface
    assert ops[2].slave.dim == 0 and ops[2].slave.n == 3              # node-to-surface
    for op in ops.values():
        c = op.check()
        assert c["force_balance"] < 1e-12 and c["moment_balance"] < 1e-12
    m2 = ncm.read_deck(str(out))
    assert not m2.tie                                                  # TIE cards commented out
    eqs = _equations(m2)
    assert len(eqs) == sum(len(op.mpc_equations()) for op in ops.values())
    text = out.read_text().splitlines()
    # MPC request at the global level of the case control (before the first SUBCASE)
    assert text.index("MPC = " + str(next(iter(m2.mpcs)))) < next(i for i, l in enumerate(text) if l.startswith("SUBCASE"))


def test_existing_mpc_request_is_combined_by_mpcadd(tmp_path):
    deck, out = tmp_path / "tie.fem", tmp_path / "tie_mpc.fem"
    optistruct_tie_deck(str(deck), existing_mpc=True)
    ncm.replace_tie(str(deck), str(out), method="projection", correction=None, sid=500)
    lines = out.read_text().splitlines()
    first_sub = next(i for i, l in enumerate(lines) if l.startswith("SUBCASE"))
    assert "MPC = 500" in lines[:first_sub]                            # global: subcase 1 gets the TIEs
    assert "  MPC = 501" in lines and "MPCADD,501,7,500" in lines      # subcase 2 now asks for 7 + 500


def test_srchdis_limits_the_tied_points(tmp_path):
    deck, out = tmp_path / "tie.fem", tmp_path / "tie_mpc.fem"
    optistruct_tie_deck(str(deck), gap=0.05)                           # slave plate 0.05 above the master
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops = ncm.replace_tie(str(deck), str(out))                      # SRCHDIS 0.01 < gap
    assert set(ops) == {2} and 1 in ncm.replace_tie.skipped
    ops = ncm.replace_tie(str(deck), str(out), search=0.1)              # override
    assert set(ops) == {1, 2}


def test_adjust_is_reported(tmp_path):
    deck, out = tmp_path / "tie.fem", tmp_path / "tie_mpc.fem"
    optistruct_tie_deck(str(deck), adjust=True)
    with pytest.warns(UserWarning, match="ADJUST"):
        ncm.replace_tie(str(deck), str(out))


def test_bconect_request_is_global(tmp_path):
    """Regression: MPC = sid used to be inserted inside the last SUBCASE."""
    from make_decks import glued_plates_deck
    deck, out = tmp_path / "glue.bdf", tmp_path / "out.bdf"
    glued_plates_deck(str(deck))
    ncm.replace_bconect(str(deck), str(out))
    lines = out.read_text().splitlines()
    i_mpc = next(i for i, l in enumerate(lines) if l.startswith("MPC = "))
    assert lines[i_mpc - 1].strip().upper() == "CEND"


def test_existing_global_request_is_combined(tmp_path):
    deck, out = tmp_path / "tie.fem", tmp_path / "tie_mpc.fem"
    optistruct_tie_deck(str(deck), existing_mpc=True)
    deck.write_text("MPC = 7\n" + deck.read_text().replace("  MPC = 7\n", ""))
    ncm.replace_tie(str(deck), str(out), method="projection", correction=None, sid=500)
    lines = out.read_text().splitlines()
    assert lines[0] == "MPC = 501" and "MPC = 500" not in lines and "MPCADD,501,7,500" in lines
