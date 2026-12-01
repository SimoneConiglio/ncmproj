"""A priori diagnostics of dangerous connections (ncmproj.diagnostics)."""
import logging

import numpy as np

import ncmproj as ncm


def plate(n, z=0.0, size=1.0):
    x = np.linspace(0, size, n + 1); X, Y = np.meshgrid(x, x)
    return ncm.surface(np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)],
                       quads=[[i + (n + 1) * j, i + 1 + (n + 1) * j, i + n + 2 + (n + 1) * j, i + n + 1 + (n + 1) * j]
                              for j in range(n) for i in range(n)])


def codes(op):
    return {d.code for d in op.diagnostics}


def test_clean_connection_has_no_diagnostic(caplog):
    with caplog.at_level(logging.INFO, logger="ncmproj"):
        op = ncm.connect(plate(4), plate(7), method="mortar")
    assert op.diagnostics == [] and not caplog.records


def test_gap_and_unmatched_nodes():
    op = ncm.connect(plate(4), plate(7, z=0.02), method="mortar")
    gap = [d for d in op.diagnostics if d.code == "gap"][0]
    assert gap.level == logging.INFO and len(gap.nodes) == plate(7).n
    op = ncm.connect(plate(4), plate(7, z=0.3), method="mortar")
    assert "unmatched" in codes(op)


def test_master_finer_than_slave_is_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="ncmproj"):
        op = ncm.connect(plate(8), plate(3), method="mortar")
    assert "master_finer" in codes(op) and "swap" in caplog.text


def test_degenerate_elements():
    m = plate(3); m.x[1] = m.x[0]
    assert "degenerate" in codes(ncm.connect(m, plate(5), method="projection", correction=None))


def test_inspect_without_building():
    d = ncm.inspect(plate(4), plate(7, z=0.3), "rbf")
    assert {"unmatched", "gap"} & {x.code for x in d}


def test_diagnose_can_be_disabled(caplog):
    with caplog.at_level(logging.INFO, logger="ncmproj"):
        op = ncm.connect(plate(4), plate(7, z=0.3), method="mortar", diagnose=False)
    assert op.diagnostics == [] and not caplog.records
