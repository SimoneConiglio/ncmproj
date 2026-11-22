import numpy as np
import pytest

from ncmproj import (WeightedAverageContinuity, MomentCorrectionNew,
                     ElementProjection, transfer_report)


def plate(nx, ny, L=2.0, W=1.0, jitter=0.0, seed=0):
    x, y = np.meshgrid(np.linspace(0, L, nx), np.linspace(0, W, ny))
    p = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    if jitter:
        p[:, :2] += np.random.default_rng(seed).normal(0, jitter, (len(p), 2))
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            tris += [[a, a + 1, a + nx + 1], [a, a + nx + 1, a + nx]]
    return p, np.array(tris)


@pytest.fixture
def case():
    tgt, tris = plate(9, 5)
    rng = np.random.default_rng(1)
    src = np.c_[rng.uniform(0, 2, 300), rng.uniform(0, 1, 300), rng.normal(0, 0.02, 300)]
    F = np.c_[rng.normal(0, .1, 300), rng.normal(0, .1, 300), rng.uniform(0.5, 1.5, 300)]
    return src, F, tgt, tris


def test_waca_partition_of_unity_and_force(case):
    src, F, tgt, _ = case
    op = WeightedAverageContinuity(tgt, k=6)
    Ft = op.transfer_loads(src, F)
    assert np.allclose(np.asarray(op.H.sum(axis=1)).ravel(), 1)
    assert transfer_report(src, F, tgt, Ft)["force_rel_error"] < 1e-12


def test_waca_virtual_work(case):
    src, F, tgt, _ = case
    op = WeightedAverageContinuity(tgt, k=6)
    Ft = op.transfer_loads(src, F)
    ut = np.random.default_rng(3).normal(size=tgt.shape)
    assert np.isclose(np.sum(F * op.interpolate(ut)), np.sum(Ft * ut))


def test_waca_continuity():
    tgt, _ = plate(5, 5)
    op = WeightedAverageContinuity(tgt, k=4)
    t = np.linspace(0.1, 0.9, 4001)
    path = np.c_[t, 0.37 + 0 * t, 0 * t]
    vals = op.interpolate(tgt[:, 0] ** 2 + tgt[:, 1], path)
    assert np.max(np.abs(np.diff(vals))) < 5e-3  # no jumps


@pytest.mark.parametrize("mode", ["local", "global"])
def test_moment_correction_conserves_moment(case, mode):
    src, F, tgt, _ = case
    raw = transfer_report(src, F, tgt, WeightedAverageContinuity(tgt, k=6).transfer_loads(src, F))
    op = MomentCorrectionNew(tgt, mode=mode, k=6, nodal_moments=True)
    Ft, Mt = op.transfer_loads(src, F)
    ref = src.mean(axis=0)
    from ncmproj import moment_about
    Ms = moment_about(src, F, ref)
    Mtot = moment_about(tgt, Ft, ref, Mt)
    assert np.allclose(Ft.sum(0), F.sum(0))
    assert np.linalg.norm(Mtot - Ms) < 1e-9 * np.linalg.norm(Ms)
    assert raw["moment_rel_error"] > 1e-4  # correction actually did something


def test_local_correction_forces_only_out_of_plane():
    # Out-of-plane pressure on a planar mesh: moment fully recoverable by forces.
    tgt, _ = plate(9, 5)
    rng = np.random.default_rng(2)
    src = np.c_[rng.uniform(0, 2, 200), rng.uniform(0, 1, 200), np.zeros(200)]
    F = np.c_[np.zeros(200), np.zeros(200), rng.uniform(1, 2, 200)]
    Ft, Mt = MomentCorrectionNew(tgt, k=6, nodal_moments=True).transfer_loads(src, F)
    assert np.abs(Mt).max() < 1e-10
    r = transfer_report(src, F, tgt, Ft)
    assert r["moment_rel_error"] < 1e-10


def test_element_projection_baseline(case):
    src, F, tgt, tris = case
    src = src.copy(); src[:, 2] = 0
    Ft = ElementProjection(tgt, tris).transfer_loads(src, F)
    r = transfer_report(src, F, tgt, Ft)
    assert r["force_rel_error"] < 1e-12 and r["moment_rel_error"] < 1e-9
