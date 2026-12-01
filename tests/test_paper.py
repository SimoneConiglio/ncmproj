import numpy as np
import pytest

from ncmproj import (Surface, esf, expand, internodes_q, moment_balance_residual,
                     moment_correction, rbf, waca, wrm)
from ncmproj.paper.benchmark import Config, run


def surf(n, radius=15.0, a=5.0, z0=20.0, jitter=0.0):
    x = np.linspace(-a, a, n + 1)
    X, Y = np.meshgrid(x, x)
    X, Y = X.ravel(), Y.ravel()
    Z = z0 + (np.sqrt(radius ** 2 - X ** 2 - Y ** 2) - radius if radius else 0 * X)
    nid = lambda i, j: i + (n + 1) * j
    quads = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
             for j in range(n) for i in range(n)]
    return Surface(np.c_[X, Y, Z], quads)


@pytest.fixture(scope="module")
def pair():
    return surf(10), surf(4)  # Γ1 fine (master), Γ2 coarse (slave)


@pytest.mark.parametrize("name", ["rbf", "esf", "wrm", "waca"])
def test_resultant_condition_eq22(pair, name):
    S1, S2 = pair
    P = {"rbf": lambda: rbf(S2, S1), "esf": lambda: esf(S2, S1),
         "wrm": lambda: wrm(S2, S1), "waca": lambda: waca(rbf(S2, S1), S2, S1)}[name]()
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-6)


def test_waca_identity_on_matching_meshes():
    S = surf(5)
    assert np.allclose(waca(np.eye(S.n), S, S), np.eye(S.n))
    assert np.allclose(esf(S, S), np.eye(S.n), atol=1e-8)


def test_moment_correction_eq75(pair):
    S1, S2 = pair
    Pi = expand(rbf(S2, S1))
    assert moment_balance_residual(Pi, S1.x, S2.x) > 1e-6
    Pc = moment_correction(Pi, S1.x, S2.x)
    assert moment_balance_residual(Pc, S1.x, S2.x) < 1e-9
    # closest admissible operator: correcting twice changes nothing
    assert np.allclose(moment_correction(Pc, S1.x, S2.x), Pc)


def test_internodes_q_moment_correction(pair):
    S1, S2 = pair
    Q = expand(internodes_q(rbf(S1, S2), S1, S2))
    Qc = moment_correction(Q.T, S1.x, S2.x).T
    assert moment_balance_residual(Qc.T, S1.x, S2.x) < 1e-9


small = Config(n_upper=4, nz_upper=3, nz_lower=4)


@pytest.mark.parametrize("method", ["RL-RBF", "WRM/Mortar", "WACA"])
@pytest.mark.parametrize("master", ["1", "2"])
def test_elimination_conserves_force_and_work(method, master):
    r, _, _ = run(method, 3, master, "bending-traction", False, small)
    assert r["E_R"] < 1e-5 and r["E_c"] < 1e-6
    rc, _, _ = run(method, 3, master, "bending-traction", True, small)
    assert rc["E_R"] < 1e-8 and rc["E_M"] < 1e-8 and rc["E_c"] < 1e-8


def test_internodes_corrected_balances_moments():
    r, _, _ = run("Internodes", 3, "1", "bending-traction", False, small)
    rc, _, _ = run("Internodes", 3, "1", "bending-traction", True, small)
    assert r["E_R"] > 1e-4
    assert rc["E_R"] < 1e-8 and rc["E_M"] < 1e-8


def test_conforming_tie_is_exact():
    r, _, _ = run("ESF", 4, "1", "bending-traction", False, small)
    assert r["E_d"] < 1e-8 and r["E_M"] < 1e-8


small2 = Config(name="2", n_upper=4, nz_upper=3, half_width_lower=10.0, h_lower=10.0,
                nz_lower=2, n_ref=8)


@pytest.mark.parametrize("n", [6, 7])
@pytest.mark.parametrize("master", ["1", "2"])
def test_config2_different_boundaries(n, master):
    rc, _, _ = run("WACA", n, master, "bending-traction", True, small2)
    assert rc["E_R"] < 1e-8 and rc["E_M"] < 1e-8 and rc["E_c"] < 1e-8


def test_config2_conforming_reference_is_exact():
    r, _, _ = run("ESF", 8, "1", "bending-traction", False, small2)
    assert r["E_d"] < 1e-8 and r["E_M"] < 1e-8


from ncmproj.paper.moment_correction import kinematic_correction, reproduction_error


@pytest.mark.parametrize("level,kinds", [("rigid", ["rigid"]), ("affine", ["rigid", "affine"])])
def test_kinematic_correction_reproduces_fields(pair, level, kinds):
    S1, S2 = surf(4), surf(10)       # coarse master, fine slave
    P = kinematic_correction(expand(rbf(S2, S1)), S1.x, S2.x, level)
    for k in kinds:
        assert reproduction_error(P, S1.x, S2.x, k) < 1e-10
    assert np.allclose(P @ np.tile([1.0, 0, 0], S1.n), np.tile([1.0, 0, 0], S2.n))


def test_affine_includes_moment_balance():
    S1, S2 = surf(4), surf(10)
    P = kinematic_correction(expand(wrm(S2, S1)), S1.x, S2.x, "affine")
    assert moment_balance_residual(P, S1.x, S2.x) < 1e-9


@pytest.mark.parametrize("level", [None, "rigid", "affine"])
def test_dynamic_conservation(level):
    from ncmproj.paper.dynamic_benchmark import dynamic_case
    r = dynamic_case("WACA", 3, "2", level, small, t_end=5e-5, nsteps=50)
    assert r["dE"] < 1e-6 and r["dP"] < 1e-6          # any elimination operator
    if level:
        assert r["dH"] < 1e-6 and r["Ek_rigid"] < 1e-10
    else:
        assert r["dH"] > 1e-3
    if level == "affine":
        assert r["Ek_affine"] < 1e-10


from dataclasses import replace
from ncmproj.paper.patch_correction import patch_correction, static_residual


def test_patch_correction_both_sides_flat():
    S1, S2 = surf(4, radius=None), surf(10, radius=None)
    P = patch_correction(expand(rbf(S2, S1)), S1, S2, "affine")
    assert static_residual(P, S1, S2) < 1e-10
    assert reproduction_error(P, S1.x, S2.x, "affine") < 1e-10


def test_rigid_static_compatible_on_curved():
    S1, S2 = surf(4), surf(10)
    P = patch_correction(expand(wrm(S2, S1)), S1, S2, "rigid")
    assert reproduction_error(P, S1.x, S2.x, "rigid") < 1e-10
    assert static_residual(P, S1, S2) < 1e-2      # only edge-strip inconsistency left


@pytest.mark.parametrize("method", ["RL-RBF", "WACA", "Internodes"])
def test_constant_stress_patch_test_flat(method):
    from ncmproj.paper.benchmark import patch_test
    flat = replace(small, radius=float("inf"))
    assert patch_test(method, 3, "2", None, flat) > 1e-3
    assert patch_test(method, 3, "2", "affine+static", flat) < 1e-8


from ncmproj.paper.operators import common_traction_forces


def test_wrm_satisfies_common_static_condition():
    S1, S2 = surf(4), surf(10)
    F2, F1 = common_traction_forces(S2, S1)
    P = expand(wrm(S2, S1))
    assert np.abs(P.T @ F2 - F1).max() / np.abs(F1).max() < 1e-3


def test_common_surface_reduces_incompatibility():
    S1, S2 = surf(4), surf(10)
    own, com = {}, {}
    patch_correction(expand(rbf(S2, S1)), S1, S2, "affine", info=own)
    patch_correction(expand(rbf(S2, S1)), S1, S2, "affine", static="common", target="projected", info=com)
    assert com["shift"] < 0.2 * own["shift"]


def test_common_levels_balance_force_and_work():
    from ncmproj.paper.benchmark import run
    r, _, _ = run("WACA", 3, "2", "bending-traction", "rigid+common", small)
    # force and work exact; moments balanced about the projected points P x_j,
    # so the moment error about the real node positions is small but not zero
    assert r["E_R"] < 1e-8 and r["E_c"] < 1e-8 and 1e-6 < r["E_M"] < 1.0


from ncmproj.paper.patch_correction import constrained_mortar


@pytest.mark.parametrize("norm", ["energy", "l2"])
def test_constrained_mortar_is_wrm_on_flat(norm):
    S1, S2 = surf(4, radius=None), surf(10, radius=None)
    P = constrained_mortar(S2, S1, "rigid", norm)
    assert np.allclose(P, expand(wrm(S2, S1)), atol=1e-10)


@pytest.mark.parametrize("norm", ["energy", "l2"])
@pytest.mark.parametrize("level", ["rigid", "affine"])
def test_constrained_mortar_rows_exact_on_curved(norm, level):
    S1, S2 = surf(4), surf(10)
    P = constrained_mortar(S2, S1, level, norm)
    assert moment_balance_residual(P, S1.x, S2.x) < 1e-8
    assert reproduction_error(P, S1.x, S2.x, level) < 1e-8


def test_constrained_mortar_benchmark_conserves():
    from ncmproj.paper.benchmark import run
    r, _, _ = run("CM-energy", 3, "2", "bending-traction", "rigid", small)
    assert r["E_R"] < 1e-8 and r["E_M"] < 1e-8 and r["E_c"] < 1e-8


from ncmproj.paper.operators import lumped_mortar


def test_from_scratch_equals_corrected_minimiser_lumped():
    """Any H⊗I objective + rigid rows = unconstrained minimiser + moment correction."""
    S1, S2 = surf(4), surf(10)
    Lc = moment_correction(expand(lumped_mortar(S2, S1)), S1.x, S2.x)
    P = constrained_mortar(S2, S1, "rigid", "energy", columns="lumped")
    assert np.abs(P - Lc).max() < 1e-8


def test_lumped_mortar_satisfies_constant_traction_columns():
    S1, S2 = surf(4, radius=None), surf(10, radius=None)
    L = lumped_mortar(S2, S1)
    assert np.allclose(L.sum(axis=1), 1)
    assert np.allclose(L.T @ S2.mass().sum(1), S1.mass().sum(1))


from ncmproj.paper.patch_correction import (bending_correction, equilibrated_linear_states,
                                      stress_state_forces, two_sided_solve)


def test_equilibrated_states_are_divergence_free():
    sig0, S, c, L = equilibrated_linear_states(np.zeros(3), 1.0)
    assert len(sig0) == 21
    div = np.einsum("smdm->sd", S)          # sum_m dσ_dm/dx_m
    assert np.abs(div).max() < 1e-12
    assert np.allclose(S, S.transpose(0, 1, 3, 2))


def test_bending_correction_flat_is_exact():
    S1, S2 = surf(4, radius=None), surf(10, radius=None)
    P = bending_correction(expand(rbf(S2, S1)), S1, S2)
    st = equilibrated_linear_states(S1.x.mean(0), np.ptp(S1.x, axis=0).max())
    G1, G2 = stress_state_forces(S1, st), stress_state_forces(S2, st)
    assert np.abs(P.T @ G2 - G1).max() / np.abs(G1).max() < 1e-10
    assert moment_balance_residual(P, S1.x, S2.x) < 1e-10


from ncmproj.paper.local_correction import (local_kinematic_correction, local_two_sided,
                                      master_adjacency, projection_patterns)


def test_local_full_pattern_equals_dense():
    S1, S2 = surf(4), surf(10)
    P = expand(rbf(S2, S1)); full = [np.arange(S1.n)] * S2.n
    assert np.allclose(local_kinematic_correction(P, S1.x, S2.x, full).toarray(),
                       moment_correction(P, S1.x, S2.x), atol=1e-12)
    assert np.allclose(local_two_sided(P, S1, S2, full, "static", atol=1e-14).toarray(),
                       patch_correction(P, S1, S2, "rigid"), atol=1e-10)
    assert np.allclose(local_two_sided(P, S1, S2, full, "bending", atol=1e-14).toarray(),
                       bending_correction(P, S1, S2), atol=1e-9)


@pytest.mark.parametrize("columns,static", [(None, None), ("static", "own"), ("bending", "common")])
def test_local_corrections_sparse_and_exact_rows(columns, static):
    S1, S2 = surf(6), surf(12)
    P = expand(rbf(S2, S1))
    pats = projection_patterns(S1, S2.x, master_adjacency(S1), rings=1)
    if columns is None:
        R = local_kinematic_correction(P, S1.x, S2.x, pats)
    else:
        R = local_two_sided(P, S1, S2, pats, columns, static)
    assert R.nnz / np.prod(R.shape) < 0.35                      # stays sparse
    assert moment_balance_residual(R.toarray(), S1.x, S2.x) < 1e-9


def test_local_two_sided_flat_meets_columns():
    S1, S2 = surf(6, radius=None), surf(12, radius=None)
    pats = projection_patterns(S1, S2.x, master_adjacency(S1), rings=1)
    R = local_two_sided(expand(rbf(S2, S1)), S1, S2, pats, "static", "own", atol=1e-12)
    assert static_residual(R.toarray(), S1, S2) < 1e-8
