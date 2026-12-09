"""Tests of the object-oriented / high-level API, backends, derivatives and I/O."""
import os
import sys

import numpy as np
import pytest

import ncmproj as ncm
from ncmproj import backend as be

sys.path.insert(0, os.path.dirname(__file__))
from make_decks import glued_plates_deck  # noqa: E402


def grid(n, kind="quad4", R=25.0, a=5.0, z=0.0):
    x = np.linspace(-a, a, n + 1); X, Y = np.meshgrid(x, x); X, Y = X.ravel(), Y.ravel()
    Z = z + np.sqrt(R ** 2 - X ** 2 - Y ** 2) - R
    nid = lambda i, j: i + (n + 1) * j
    q = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for j in range(n) for i in range(n)]
    if kind == "tri3":
        q = [t for e in q for t in ([e[0], e[1], e[2]], [e[0], e[2], e[3]])]
    return ncm.InterfaceMesh(np.c_[X, Y, Z], {kind: q})


# ---------------------------------------------------------------- strategies
def test_strategies_match_legacy_functions():
    from test_paper import surf
    from ncmproj.paper.operators import lumped_mortar
    L1, L2 = surf(4), surf(10)
    M = ncm.InterfaceMesh(L1.x, {"quad4": L1.quads}); S = ncm.InterfaceMesh(L2.x, {"quad4": L2.quads})
    for name, ref in [("rbf", ncm.rbf(L2, L1)), ("mortar", ncm.wrm(L2, L1)), ("esf", ncm.esf(L2, L1)),
                      ("waca", ncm.waca(ncm.rbf(L2, L1), L2, L1)), ("lm", lumped_mortar(L2, L1))]:
        P = ncm.make_strategy(name).build(S, M)
        P = P.toarray() if hasattr(P, "toarray") else P
        assert np.abs(P - ref).max() < 1e-12, name


def test_registry_and_factory():
    assert {"waca", "mortar", "rbf", "projection"} <= set(ncm.available_strategies())
    s = ncm.make_strategy({"name": "waca", "base": "mortar"})
    assert type(s.base).__name__ == "MortarStrategy"
    with pytest.raises(ValueError):
        ncm.make_strategy("nope")


# ------------------------------------------------------- mixed dimensions
def _cube(h=4.0):
    return ncm.volume(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * h,
                      hexes=[list(range(8))])


@pytest.mark.parametrize("case", ["2D-2D", "1D-2D", "0D-2D", "0D-3D", "1D-3D", "tri-quad"])
def test_connections_conserve_force_and_moment(case):
    M = grid(4)
    if case == "2D-2D":
        S, Mm = grid(7, z=0.02), M
    elif case == "1D-2D":
        S, Mm = ncm.line(np.c_[np.linspace(-4, 4, 7), np.full(7, 0.3), np.full(7, 0.2)]), M
    elif case == "0D-2D":
        S, Mm = ncm.nodes([[0.4, 0.7, 0.3], [1.0, 1.0, -0.2]]), M
    elif case == "0D-3D":
        S, Mm = ncm.nodes([[1, 2, 3]]), _cube()
    elif case == "1D-3D":
        S, Mm = ncm.line(np.c_[np.full(5, 2.0), np.full(5, 2.0), np.linspace(0.5, 3.5, 5)]), _cube()
    else:
        S, Mm = grid(6, "tri3", z=0.01), M
    op = ncm.connect(Mm, S)
    c = op.check()
    assert c["force_balance"] < 1e-12 and c["moment_balance"] < 1e-12


def test_line_on_line_keeps_force_balance_exact():
    edge = ncm.line(np.c_[np.full(7, 5.0), np.linspace(-5, 5, 7), np.zeros(7)])
    medge = ncm.line(np.c_[np.full(4, 5.0), np.linspace(-5, 5, 4), np.full(4, 0.05)])
    c = ncm.connect(medge, edge).check()
    assert c["force_balance"] < 1e-12            # the axial moment of a collinear master cannot be balanced


@pytest.mark.parametrize("corr", ["rigid+static", "rigid+bending"])
def test_static_corrections_2d(corr):
    op = ncm.connect(grid(4), grid(7, z=0.02), correction=corr)
    assert op.check()["moment_balance"] < 1e-12


def test_static_correction_rejects_1d():
    with pytest.raises(ValueError):
        ncm.connect(grid(4), ncm.line(np.c_[np.linspace(-4, 4, 5), np.zeros(5), np.zeros(5)]), correction="rigid+static")


# ---------------------------------------------------------------- backend
@pytest.mark.skipif(not be.HAVE_CPP, reason="C++ backend not built")
def test_cpp_backend_matches_python():
    M, S = grid(6), grid(11, z=0.03)
    out = {}
    for mode in ("python", "cpp"):
        with be.use(mode):
            assert be.active() == mode
            out[mode] = ncm.connect(M, S, method="rbf").matrix.toarray()
    assert be.mode() == "auto"                                          # restored
    assert np.abs(out["python"] - out["cpp"]).max() < 1e-12


# ------------------------------------------------------------ derivatives
def _adjoint_and_fd(op, rng):
    D = op.derivative()
    ds, dm = rng.normal(size=(op.slave.n, 3)), rng.normal(size=(op.master.n, 3))
    a = D.jvp(ds, dm).toarray(); h = 1e-6
    fd = (op.rebuild(op.slave.x + h * ds, op.master.x + h * dm).matrix
          - op.rebuild(op.slave.x - h * ds, op.master.x - h * dm).matrix).toarray() / (2 * h)
    G = rng.normal(size=op.shape)
    gs, gm = D.vjp(G)
    adj = abs(np.sum(gs * ds) + np.sum(gm * dm) - np.sum(G * a)) / abs(np.sum(G * a))
    return np.abs(a - fd).max() / np.abs(fd).max(), adj, D.mode


@pytest.mark.parametrize("method,kind", [("projection", "quad4"), ("rbf", "quad4")])
def test_analytic_derivatives(method, kind):
    rng = np.random.default_rng(0)
    op = ncm.connect(grid(4, kind), grid(7, kind, a=4.3, z=0.05), method=method, correction=None)
    err, adj, mode = _adjoint_and_fd(op, rng)
    assert mode == "analytic" and err < 1e-6 and adj < 1e-10


def test_fd_derivatives_with_correction_and_linear_operator():
    rng = np.random.default_rng(1)
    op = ncm.connect(grid(3), grid(4, z=0.02), method="waca", correction="rigid")
    err, adj, mode = _adjoint_and_fd(op, rng)
    assert mode == "fd" and err < 1e-6 and adj < 1e-6
    u = rng.normal(size=3 * op.master.n)
    J = op.derivative().linear_operator(u, wrt="master")
    x, w = rng.normal(size=J.shape[1]), rng.normal(size=J.shape[0])
    assert abs(w @ J.matvec(x) - x @ J.rmatvec(w)) < 1e-6 * abs(w @ J.matvec(x))


# ------------------------------------------------------------------ I/O
def test_deck_reading_and_bconect_replacement(tmp_path):
    deck = tmp_path / "glue.bdf"
    gm, gs, _, _ = glued_plates_deck(str(deck))
    m = ncm.read_deck(str(deck))
    assert max(np.abs(m.grids[g] - np.array(x)).max() for g, x in {**gm, **gs}.items()) < 1e-6
    assert m.bconect[1]["slave"] == 2 and m.bconect[1]["master"] == 1
    ops = ncm.replace_bconect(str(deck), str(tmp_path / "out.bdf"), method="mortar", correction="rigid")
    op = ops[1]
    m2 = ncm.read_deck(str(tmp_path / "out.bdf"))
    eqs = next(iter(m2.mpcs.values()))
    # shells on both sides: translations by Π, rotations by the uncorrected node operator
    full = op.mpc_equations(rotations=True)
    assert len(eqs) == len(full) == 2 * len(op.mpc_equations())
    ref = {(e.slave, e.comp): {(g, c): a for g, c, a in e.terms} for e in full}
    w = op.rbe3_weights(tol=1e-10)
    for (s, c), terms in ref.items():
        if c > 3:
            assert terms == {(g, c): a for g, a in w[s]}
    for t in eqs:
        (g0, c0, a0) = t[0]
        for g, c, a in t[1:]:
            assert abs(-a / a0 - ref[(g0, c0)][(g, c)]) < 1e-8
    text = (tmp_path / "out.bdf").read_text()
    assert "$ncmproj$   BCONTACT" in text and "\nMPC = " in text


def test_free_edges_and_rbe3(tmp_path):
    deck = tmp_path / "glue.bdf"
    glued_plates_deck(str(deck))
    m = ncm.read_deck(str(deck))
    edges = m.edges(pids=[2])                 # free edges of the slave plate
    assert edges.dim == 1 and len(edges.blocks[0].conn) == 4 * 7
    op = ncm.connect(m.surface(pids=[1]), ncm.nodes([[2.0, 3.0, 0.5]], node_ids=[99999]))
    n = ncm.write_rbe3(op, str(tmp_path / "rbe3.bdf"), eid0=5000)
    assert n == 1 and "RBE3*" in (tmp_path / "rbe3.bdf").read_text()


def test_backend_choice_is_scoped_and_per_thread():
    import threading
    seen = {}
    with be.use("python"):
        t = threading.Thread(target=lambda: seen.setdefault("thread", be.mode()))
        t.start(); t.join()
        assert be.mode() == "python"
    assert be.mode() == "auto" and seen["thread"] == "auto"            # no leak to other threads
    with pytest.raises(ValueError):
        be.use("gpu")


def test_rotations_use_the_uncorrected_node_operator():
    x = np.linspace(0, 1, 4); X, Y = np.meshgrid(x, x)
    plate = ncm.surface(np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()],
                        quads=[[i + 4 * j, i + 1 + 4 * j, i + 5 + 4 * j, i + 4 + 4 * j] for j in range(3) for i in range(3)])
    rng = np.random.default_rng(0)
    um = rng.normal(size=(plate.n, 6))
    # stick node: a node slave follows the projection on translations and rotations alike
    stick = ncm.connect(plate, ncm.nodes([[0.4, 0.55, 0.0]]))
    assert type(stick.strategy).__name__ == "ProjectionStrategy"
    us = stick.interpolate(um)
    assert us.shape == (1, 6)
    assert np.allclose(us[:, :3], stick.interpolate(um[:, :3])) and np.allclose(us[:, 3:], stick.interpolate(um[:, 3:]))
    # no coupling: moving the master translations leaves the slave rotations unchanged
    um2 = um.copy(); um2[:, :3] += 1.0
    assert np.allclose(stick.interpolate(um2)[:, 3:], us[:, 3:])
    # loads: forces and moments by the transpose, block by block
    f = stick.transfer(np.array([[0, 0, 1.0, 0.5, 0, 0]]))
    assert np.allclose(f.sum(0), [0, 0, 1.0, 0.5, 0, 0])
    eqs = stick.mpc_equations(rotations=True)
    assert sorted(e.comp for e in eqs) == [1, 2, 3, 4, 5, 6]


def _patch(n, z=0.0, R=None, a=5.0):
    x = np.linspace(-a, a, n + 1); X, Y = np.meshgrid(x, x); X, Y = X.ravel(), Y.ravel()
    Z = z + (np.sqrt(R**2 - X**2 - Y**2) - R if R else 0 * X)
    nid = lambda i, j: i + (n + 1) * j
    return ncm.surface(np.c_[X, Y, Z], quads=[[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                                              for j in range(n) for i in range(n)])


def test_rotations_are_not_corrected():
    """The moment correction targets the lever arm of the forces; a rigid
    rotation is constant and a moment has no lever arm. Applied to the
    rotations it would only mix the components: the node operator keeps a
    linear rotation field exact on a flat interface, where Π does not."""
    master, slave = _patch(5), _patch(7, z=0.1)
    op = ncm.connect(master, slave)
    assert op.correction is not None
    lin = lambda x: np.c_[1e-3 * x[:, 0], 2e-3 * x[:, 1], 1e-4 * (x[:, 0] + x[:, 1])]
    um = np.hstack([np.zeros((master.n, 3)), lin(master.x)])
    th = op.interpolate(um)[:, 3:]
    assert np.abs(th - lin(slave.x)).max() < 1e-12
    corrected = (op.matrix @ lin(master.x).ravel()).reshape(-1, 3)
    assert np.abs(corrected - lin(slave.x)).max() > 1e-6       # what the corrected Π would give
    # constant rotation (rigid motion) and the moment resultant stay exact, on a curved interface too
    op = ncm.connect(_patch(4, R=25.0), _patch(10, z=0.01, R=25.0))
    um = np.tile([0, 0, 0, 1e-3, -2e-3, 5e-4], (op.master.n, 1))
    assert np.abs(op.interpolate(um)[:, 3:] - um[0, 3:]).max() < 1e-9
    ms = np.tile([0, 0, 0, 1.0, 0.5, -0.2], (op.slave.n, 1))
    assert np.abs(op.transfer(ms).sum(0) - ms.sum(0)).max() < 1e-8
