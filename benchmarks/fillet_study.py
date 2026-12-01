"""U profiles glued with a fillet on one side only (docs/user_guide.md, filleted corners)."""
import warnings
import numpy as np
import ncmproj as ncm
from ncmproj.features import smooth_patches
warnings.simplefilter("ignore")

W, H, L = 1.0, 3.0, 6.0          # narrow U (gap ~ one master element)


def section(n_side, n_bottom, r=0.0, k=4):
    """U section (x, z): left flank down, bottom, right flank up; fillet radius r with k segments."""
    pts = []
    top, bot = H, r
    pts += [(-W / 2, top - (top - bot) * i / n_side) for i in range(n_side)]
    if r > 0:
        c = (-W / 2 + r, r)
        pts += [(c[0] - r * np.cos(t), c[1] - r * np.sin(t)) for t in np.linspace(0, np.pi / 2, k + 1)[:-1]]
    x0, x1 = -W / 2 + r, W / 2 - r
    pts += [(x0 + (x1 - x0) * i / n_bottom, 0.0) for i in range(n_bottom)]
    if r > 0:
        c = (W / 2 - r, r)
        pts += [(c[0] + r * np.sin(t), c[1] - r * np.cos(t)) for t in np.linspace(0, np.pi / 2, k + 1)[:-1]]
    pts += [(W / 2, bot + (top - bot) * i / n_side) for i in range(n_side + 1)]
    return np.array(pts)


def extrude(sec, n_len):
    m = len(sec)
    X = np.array([[x, y, z] for y in np.linspace(0, L, n_len + 1) for (x, z) in sec])
    q = [[j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i] for j in range(n_len) for i in range(m - 1)]
    return ncm.surface(X, quads=q)


G = np.array([[1.0, 0.3, -0.2], [0.1, -0.5, 0.4], [0.2, 0.0, 0.7]]) * 1e-3
affine = lambda X: (np.array([1e-3, -2e-3, 5e-4]) + np.cross([2e-4, -1e-4, 3e-4], X) + X @ G.T)
opening = lambda X: np.c_[0.01 * X[:, 2] * np.sign(X[:, 0]), 0 * X[:, 0], 0 * X[:, 0]]


def gap_weight(op):
    fs = np.sign(op.slave.x[:, 0]) * (op.slave.x[:, 2] > 0.6)       # flank nodes well above the fillet
    fm = np.sign(op.master.x[:, 0]) * (op.master.x[:, 2] > 0.6)
    across = (fs[:, None] * fm[None, :]) < 0
    Wt = np.abs(op.matrix.toarray()).reshape(op.slave.n, 3, op.master.n, 3).max(axis=(1, 3))
    return (Wt * across).sum(1).max()


def run(label, master, slave):
    n_patch = len(np.unique(np.concatenate(smooth_patches(master))))
    gap = master.project(slave.x).dist.max()
    fillet_nodes = (slave.x[:, 2] > 1e-9) & (slave.x[:, 2] < 0.3) & (np.abs(np.abs(slave.x[:, 0]) - W / 2) > 1e-9)
    print(f"\n== {label}: master patches {n_patch}, max gap slave->master {gap:.3f}")
    print(f"{'strategy':11s} {'corr':13s} {'affine %':>9s} {'open all %':>10s} {'open fillet %':>13s} {'gap w':>7s} {'force':>7s} {'moment':>7s}")
    for method in ["projection", "mortar", "rbf", "waca"]:
        for corr in [None, "rigid", "rigid+static"]:
            op = ncm.connect(master, slave, method=method, correction=corr)
            ea = np.abs(op.interpolate(affine(master.x)) - affine(slave.x)).max() / np.abs(affine(slave.x)).max() * 100
            uo = opening(slave.x); eo = np.abs(op.interpolate(opening(master.x)) - uo).max(1) / np.abs(uo).max() * 100
            ef = eo[fillet_nodes].max() if fillet_nodes.any() else float("nan")
            c = op.check()
            print(f"{method:11s} {str(corr):13s} {ea:9.3f} {eo.max():10.2f} {ef:13.2f} {gap_weight(op):7.1e} {c['force_balance']:7.0e} {c['moment_balance']:7.0e}")


r = 0.2
sharp_coarse = extrude(section(3, 3), 4)
sharp_fine = extrude(section(7, 6), 9)
for k in (4, 2):
    run(f"master sharp (coarse) / slave fillet r={r}, {k} segments (fine)", sharp_coarse, extrude(section(7, 6, r, k), 9))
    run(f"master fillet r={r}, {k} segments (coarse) / slave sharp (fine)", extrude(section(3, 3, r, k), 4), sharp_fine)
