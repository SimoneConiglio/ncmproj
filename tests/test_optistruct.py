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
    assert m.set_types[23] == "GRID" and m.sets[23] == [5001, 5002, 5003]
    assert m.surf[31]["form"] == "SET" and m.surf[32]["subtype"] == "PROP"
    t = m.tie[1]
    assert (t["slave"], t["master"], t["dof"], t["srchdis"]) == (32, 31, "123", 0.01)
    assert m.optistruct_side(31).dim == 2 and m.optistruct_side(31).n == 25
    assert m.optistruct_side(32).n == 64 and m.optistruct_side(23).dim == 0


def test_set_keywords_and_subtypes(tmp_path):
    from ncmproj.io.fields import expand_ids as _expand_ids
    assert _expand_ids(["11", "THRU", "22", "EXCEPT", "15", "16", "33", "THRU", "35"]) == \
        [11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 33, 34, 35]
    deck = tmp_path / "s.fem"
    optistruct_tie_deck(str(deck))
    txt = deck.read_text().replace("ENDDATA", "SET,40,GRID,ELEM\n,1,2\nSET,41,ELEM,PROP\n,1\nENDDATA")
    deck.write_text(txt)
    m = ncm.read_deck(str(deck))
    assert m.sets[40] == [1, 2, 3, 6, 7, 8] and len(m.sets[41]) == 16


def test_elface_surface_on_a_solid(tmp_path):
    from make_decks import glued_blocks_deck
    deck = tmp_path / "b.fem"
    glued_blocks_deck(str(deck), contact=False)
    m = ncm.read_deck(str(deck))
    # top face of the first lower CHEXA: grids 4 of its corners at z = 0.5; GA, GB diagonal
    card, _, g = m.elements[1]
    txt = deck.read_text().replace("ENDDATA", f"SURF,50,ELFACE\n,1,{g[4]},{g[6]},1\nENDDATA")
    deck.write_text(txt)
    s = ncm.read_deck(str(deck)).optistruct_side(50)
    assert s.dim == 2 and sorted(s.node_ids) == sorted(g[4:])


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
    assert ops.dofs[1] == [1, 2, 3] and ops.sid in ncm.read_deck(str(out)).mpcs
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
    assert set(ops) == {2} and 1 in ops.skipped and any("TIE left unchanged" in w for w in ops.warnings)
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


def test_dof_and_gsetid(tmp_path):
    deck, out = tmp_path / "tie.fem", tmp_path / "tie_mpc.fem"
    optistruct_tie_deck(str(deck), gap=0.05)
    # continuation: DISCRET _ _ GSETID ROT
    txt = deck.read_text().replace("TIE,1,,32,31,123,0.01,", "TIE,1,,32,31,3,0.01,,,+T1\n+T1,N2S,,,99,NO")
    deck.write_text(txt.replace("ENDDATA", "SET,99,GRID,LIST\n,1001,1002\nENDDATA"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops = ncm.replace_tie(str(deck), str(out))
    # SRCHDIS 0.01 < gap: only the GSETID grids are tied, and only DOF 3
    assert sorted(ops[1].slave.node_ids) == [1001, 1002] and ops.dofs[1] == [3]
    eqs = [t for e in ncm.read_deck(str(out)).mpcs.values() for t in e]
    assert {t[0][1] for t in eqs if t[0][0] in (1001, 1002)} == {3}


def _rotation_equations(ops, tid):
    eqs = ops.equations[tid]
    tr = {(e.slave, e.comp): e.terms for e in eqs if e.comp <= 3}
    rot = {(e.slave, e.comp): e.terms for e in eqs if e.comp > 3}
    return tr, rot


def test_rotations_tied_by_the_node_operator(tmp_path):
    deck, out = tmp_path / "tie.fem", tmp_path / "tie_mpc.fem"
    optistruct_tie_deck(str(deck))
    deck.write_text(deck.read_text().replace("TIE,1,,32,31,123,", "TIE,1,,32,31,123456,"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops = ncm.replace_tie(str(deck), str(out))
    tr, rot = _rotation_equations(ops, 1)
    assert len(rot) == len(tr) > 0
    w = ops[1].rbe3_weights(tol=1e-10)
    for (s, c), terms in rot.items():                  # θ_s = (P ⊗ I₃) θ_m: no translation term, node weights
        assert {(g, k): a for g, k, a in terms} == {(g, c): a for g, a in w[s]}


def test_reference_example_layout(tmp_path):
    """The example of the Altair TIE page: TIE 5 _ 7 8 _ 0.01 / N2S _ _ 2."""
    deck = tmp_path / "ex.fem"
    deck.write_text("BEGIN BULK\nTIE     5               7       8               0.01\n        N2S                     2\nENDDATA\n")
    t = ncm.read_deck(str(deck)).tie[5]
    assert (t["slave"], t["master"], t["dof"], t["srchdis"], t["discret"], t["gsetid"]) == (7, 8, "", 0.01, "N2S", 2)


def test_default_rot_ties_shell_rotations_and_rot_no_does_not(tmp_path):
    deck, out = tmp_path / "tie.fem", tmp_path / "tie_mpc.fem"
    optistruct_tie_deck(str(deck))
    deck.write_text(deck.read_text().replace("TIE,1,,32,31,123,", "TIE,1,,32,31,,"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops = ncm.replace_tie(str(deck), str(out))
    assert ops.dofs[1] == [1, 2, 3, 4, 5, 6] and _rotation_equations(ops, 1)[1]
    assert ops.dofs[2] == [1, 2, 3]                     # spot grids without elements: no rotation
    # continuation: DISCRET _ _ GSETID ROT
    text = deck.read_text().replace("TIE,1,,32,31,,0.01,", "TIE,1,,32,31,,0.01,\n,,,,,NO")
    deck.write_text(text)
    assert ncm.read_deck(str(deck)).tie[1]["rot"] == "NO"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops = ncm.replace_tie(str(deck), str(out))
    assert ops.dofs[1] == [1, 2, 3] and not _rotation_equations(ops, 1)[1]


def _solid_deck(tmp_path, extra):
    deck = tmp_path / "solids.fem"
    deck.write_text("BEGIN BULK\n"
                    "GRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nGRID,3,,0.,1.,0.\nGRID,4,,0.,0.,1.\n"
                    "GRID,5,,1.,1.,0.\nGRID,6,,1.,0.,1.\nGRID,7,,0.,1.,1.\n"
                    "CTETRA,1,1,1,2,3,4\n"
                    "CPENTA,2,1,1,2,3,4,6,7\n"
                    "PSOLID,1,1\nMAT1,1,1.,,.3\n" + extra + "ENDDATA\n")
    return ncm.read_deck(str(deck))


def test_elface_tetra_gb_is_the_opposite_corner(tmp_path):
    # face of CTETRA 1 holding grid 1 and opposite grid 4: the base (1, 2, 3)
    m = _solid_deck(tmp_path, "SURF,60,ELFACE\n,1,1,4\n")
    assert sorted(m.optistruct_side(60).node_ids) == [1, 2, 3]


def test_elface_penta_tria_and_quad_faces(tmp_path):
    m = _solid_deck(tmp_path, "SURF,61,ELFACE\n,2,4\nSURF,62,ELFACE\n,2,1,6\n")
    assert sorted(m.optistruct_side(61).node_ids) == [4, 6, 7]          # tria face holding 4, GB blank
    assert sorted(m.optistruct_side(62).node_ids) == [1, 2, 4, 6]       # quad face, 1 and 6 diagonal


def test_face_format_facets(tmp_path):
    m = _solid_deck(tmp_path, "SURF,63,FACE\n,1,2,5,3\n,2,6,4\n")
    s = m.optistruct_side(63)
    assert s.dim == 2 and sorted(s.node_ids) == [1, 2, 3, 4, 5, 6]
    assert {b.etype.name for b in s.blocks} == {"quad4", "tri3"}


# ----------------------------------------------- examples of the SET reference page
def _sets_deck(tmp_path, sets):
    lines = ["BEGIN BULK"]
    for g in range(1, 130):
        lines.append(f"GRID,{g},,{g % 10}.,{g // 10}.,0.")
    for e in range(1, 130):
        lines.append(f"CQUAD4,{e},{1 if e < 60 else 2},{e},{e + 1},{e + 11},{e + 10}")
    lines += ["PSHELL,1,1,1.", "PSHELL,2,1,1.", "MAT1,1,1.,,.3"] + sets + ["ENDDATA"]
    deck = tmp_path / "sets.fem"
    deck.write_text("\n".join(lines) + "\n")
    return ncm.read_deck(str(deck))


def test_set_reference_example_1_and_2(tmp_path):
    m = _sets_deck(tmp_path, [
        "SET     56      GRID    LIST",
        "        88      93      17      1       23      29      35      48",
        "        33      102     22",
        "SET     57      ELEM    LIST",
        "        11      THRU    22",
        "        33      THRU    45      EXCEPT  39      40",
        "        94      THRU    111     EXCEPT  100     101     102     103",
        "        104     105     ENDTHRU",
        "        120     121     125"])
    assert m.sets[56] == [1, 17, 22, 23, 29, 33, 35, 48, 88, 93, 102] or \
        sorted(m.sets[56]) == [1, 17, 22, 23, 29, 33, 35, 48, 88, 93, 102]
    expected = list(range(11, 23)) + [33, 34, 35, 36, 37, 38] + list(range(41, 46)) + \
        list(range(94, 100)) + list(range(106, 112)) + [120, 121, 125]
    assert sorted(m.sets[57]) == expected


def test_set_booleans_eltype_all_except_and_bbox(tmp_path):
    m = _sets_deck(tmp_path, [
        "SET,29,ELEM,LIST", ",1,THRU,10",
        "SET,30,ELEM,LIST", ",5,THRU,15",
        "SET,50,ELEM,OR", ",29,30",
        "SET,51,ELEM,AND", ",29,30",
        "SET,52,ELEM,MINUS", ",29,30",
        "SET,53,ELEM,ELTYPE", ",CQUAD4",
        "SET,54,ELEM,LIST", ",ALL,EXCEPT,1,2,3",
        "SET,55,GRID,BBOX", ",0.,0.,0.,2.,1.,0.",
        "SET,58,ELEM,PROP", ",2"])
    assert m.sets[50] == list(range(1, 16)) and m.sets[51] == list(range(5, 11))
    assert m.sets[52] == [1, 2, 3, 4] and len(m.sets[53]) == 129
    assert m.sets[54] == list(range(4, 130)) and m.sets[58] == list(range(60, 130))
    assert m.sets[55] == [1, 2, 10, 11, 12]


# ------------------------------------------------------------------ CPYRAM
def _pyramid_deck(tmp_path, extra=""):
    deck = tmp_path / "pyr.fem"
    deck.write_text("BEGIN BULK\n"
                    "GRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nGRID,3,,1.,1.,0.\nGRID,4,,0.,1.,0.\nGRID,5,,.5,.5,1.\n"
                    "CPYRAM,1,1,1,2,3,4,5\nPSOLID,1,1\nMAT1,1,1.,,.3\n" + extra + "ENDDATA\n")
    return ncm.read_deck(str(deck))


def test_pyramid_is_read_and_its_free_faces_found(tmp_path):
    m = _pyramid_deck(tmp_path)
    assert m.elements[1] == ("CPYRAM", 1, [1, 2, 3, 4, 5])
    s = m.surface(elements=[1])                               # all 5 faces are free
    assert {b.etype.name: len(b.conn) for b in s.blocks} == {"quad4": 1, "tri3": 4}


def test_elface_pyramid_quad_and_tria_faces(tmp_path):
    # quad face: GB blank; tria face: GA-GB = its edge on the base (SURF comment 1)
    m = _pyramid_deck(tmp_path, "SURF,70,ELFACE\n,1,2\nSURF,71,ELFACE\n,1,2,3\n")
    assert sorted(m.optistruct_side(70).node_ids) == [1, 2, 3, 4]
    assert sorted(m.optistruct_side(71).node_ids) == [2, 3, 5]
    with pytest.raises(ValueError, match="one face"):
        _pyramid_deck(tmp_path, "SURF,72,ELFACE\n,1,5\n").optistruct_side(72)   # apex, GB blank


def test_node_inside_a_pyramid(tmp_path):
    m = _pyramid_deck(tmp_path)
    vol = m.volume(elements=[1])
    op = ncm.connect(vol, ncm.nodes([[0.5, 0.4, 0.3]]))
    c = op.check()
    assert c["force_balance"] < 1e-12 and c["moment_balance"] < 1e-12
    # linear field reproduced (tetrahedral split)
    u = vol.x @ np.array([[1.0, 2.0, -1.0]]).T * np.ones((1, 3))
    assert np.allclose(op.interpolate(u), np.array([[0.5 * 1 + 0.4 * 2 - 0.3]] * 3).T)


def test_tie_near_miss_and_diagnostics_are_logged(tmp_path, caplog):
    deck, out = tmp_path / "tie.fem", tmp_path / "out.fem"
    optistruct_tie_deck(str(deck), gap=0.5)              # plates 10 x 10, master elements 2.5
    with caplog.at_level("INFO", logger="ncmproj"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops = ncm.replace_tie(str(deck), str(out), method="mortar", search=0.3)
    assert "just beyond the search distance" in caplog.text
    with caplog.at_level("INFO", logger="ncmproj"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ops = ncm.replace_tie(str(deck), str(out), method="mortar", search=1.0)
    assert any(d.code == "gap" for d in ops.diagnostics[1]) and "TIE 1: [gap]" in caplog.text


def test_shell_on_solid_keeps_translations_and_reports_rotations(tmp_path):
    grids = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0), 5: (0, 0, 1), 6: (1, 0, 1), 7: (1, 1, 1), 8: (0, 1, 1)}
    xs = [0.0, 0.5, 1.0]
    plate = {100 + i + 3 * j: (xs[i], xs[j], 1.0) for j in range(3) for i in range(3)}
    quads = [(200 + i + 2 * j, [100 + i + 3 * j, 101 + i + 3 * j, 104 + i + 3 * j, 103 + i + 3 * j])
             for j in range(2) for i in range(2)]
    lines = ["BEGIN BULK"] + [f"GRID,{g},,{x},{y},{z}" for g, (x, y, z) in {**grids, **plate}.items()]
    lines += ["CHEXA,1,1,1,2,3,4,5,6,", ",7,8", "PSOLID,1,1", "MAT1,1,1.,,.3", "PSHELL,2,1,0.1"]
    lines += [f"CQUAD4,{e},2," + ",".join(map(str, n)) for e, n in quads]
    lines += ["SURF,31,ELEM,LIST", ",1", "SURF,32,ELEM,PROP", ",2", "TIE,1,,32,31,,0.01", "ENDDATA"]
    deck, out = tmp_path / "shell_solid.fem", tmp_path / "o.fem"
    deck.write_text("\n".join(lines) + "\n")
    with pytest.warns(UserWarning, match="no rotation"):
        ops = ncm.replace_tie(str(deck), str(out), correction=None)
    assert ops.dofs[1] == [1, 2, 3, 4, 5, 6]
    assert {e.comp for e in ops.equations[1]} == {1, 2, 3}
