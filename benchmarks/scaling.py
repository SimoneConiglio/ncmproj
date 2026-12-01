"""CPU time and peak memory of interface operators and corrections vs interface size.

Curved (R=25) square interface; master m x m quads, slave 2m x 2m (coarse master).
Peak memory is measured with tracemalloc (numpy allocations included).
Usage: python benchmarks/scaling.py [m ...]
"""
import sys
import time
import tracemalloc

import numpy as np

from ncmproj import Surface, expand, esf, rbf, wrm, waca, internodes_q, kinematic_correction
from ncmproj.paper.operators import lumped_mortar
from ncmproj.paper.patch_correction import patch_correction, bending_correction, constrained_mortar
from ncmproj.paper.local_correction import local_kinematic_correction, local_two_sided, radius_patterns


def surf(n, R=25.0, a=5.0, z0=20.0):
    x = np.linspace(-a, a, n + 1)
    X, Y = np.meshgrid(x, x); X, Y = X.ravel(), Y.ravel()
    Z = z0 + np.sqrt(R ** 2 - X ** 2 - Y ** 2) - R
    nid = lambda i, j: i + (n + 1) * j
    q = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for j in range(n) for i in range(n)]
    return Surface(np.c_[X, Y, Z], q)


def measure(fn):
    tracemalloc.start(); t = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    return out, dt, peak


def main(ms):
    print(f"{'m':>3s} {'n_m':>5s} {'n_s':>5s} {'operator':32s} {'time [s]':>9s} {'peak [MB]':>10s} {'nnz %':>7s}")
    for m in ms:
        S1, S2 = surf(m), surf(2 * m)
        base = expand(rbf(S2, S1))
        wb = expand(wrm(S2, S1))
        pats = radius_patterns(S1, S2, rings=3)
        big = S2.n > 700          # dense two-sided corrections need O(n^2) memory: skip
        cases = {
            "ESF": lambda: esf(S2, S1),
            "RL-RBF": lambda: rbf(S2, S1),
            "WRM/Mortar": lambda: wrm(S2, S1),
            "Internodes (Pi + Q)": lambda: (rbf(S2, S1), internodes_q(rbf(S1, S2), S1, S2)),
            "WACA (RL-RBF base)": lambda: waca(rbf(S2, S1), S2, S1),
            "LM (lumped mortar)": lambda: lumped_mortar(S2, S1),
            "+ rigid (moment corr.)": lambda: kinematic_correction(base, S1.x, S2.x, "rigid"),
            "+ affine": lambda: kinematic_correction(base, S1.x, S2.x, "affine"),
            "+ rigid+static": None if big else (lambda: patch_correction(base, S1, S2, "rigid")),
            "+ rigid+bending": None if big else (lambda: bending_correction(base, S1, S2)),
            "+ rigid+bending-common": None if big else (lambda: bending_correction(base, S1, S2, static="common")),
            "CM-energy (from scratch)": None if big else (lambda: constrained_mortar(S2, S1, "rigid", "energy")),
            "+ rigid, local": lambda: local_kinematic_correction(base, S1.x, S2.x, pats),
            "+ rigid+static, local": lambda: local_two_sided(base, S1, S2, pats, "static", "own"),
            "+ rigid+bending-common, local": lambda: local_two_sided(base, S1, S2, pats, "bending", "common"),
        }
        for name, fn in cases.items():
            if fn is None:
                print(f"{m:3d} {S1.n:5d} {S2.n:5d} {name:32s} {'skipped (dense, too large)':>28s}", flush=True)
                continue
            out, dt, pk = measure(fn)
            P = out[0] if isinstance(out, tuple) else out
            nnz = (P.nnz / np.prod(P.shape) if hasattr(P, "nnz") else (np.abs(P) > 0).mean()) * 100
            print(f"{m:3d} {S1.n:5d} {S2.n:5d} {name:32s} {dt:9.3f} {pk:10.1f} {nnz:7.1f}", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [4, 8, 12, 16, 24])
