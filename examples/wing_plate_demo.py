"""Compare WACA, WACA+MCN and element projection on a non-conforming
aero (fine, offset) -> structure (coarse, distorted) load transfer."""
import numpy as np
from ncmproj import (WeightedAverageContinuity, MomentCorrectionNew,
                     ElementProjection, transfer_report)

rng = np.random.default_rng(0)
# coarse structural plate 4 x 1 m, 11 x 4 nodes
x, y = np.meshgrid(np.linspace(0, 4, 11), np.linspace(0, 1, 4))
tgt = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
nx = 11
tris = np.array([t for j in range(3) for i in range(10)
                 for t in ([j*nx+i, j*nx+i+1, (j+1)*nx+i+1], [j*nx+i, (j+1)*nx+i+1, (j+1)*nx+i])])
# fine aero panels, slightly offset from the structural mid-surface
xa, ya = np.meshgrid(np.linspace(0.02, 3.98, 80), np.linspace(0.02, 0.98, 25))
src = np.c_[xa.ravel(), ya.ravel(), 0.03 * np.sin(np.pi * ya.ravel())]
cp = (1 - ya.ravel()) ** 2 * (1 - 0.2 * xa.ravel())          # chordwise pressure shape
area = (3.96 / 79) * (0.96 / 24)
F = np.c_[0.05 * cp, np.zeros_like(cp), cp] * area * 1e3      # N

methods = {
    "WACA": WeightedAverageContinuity(tgt, k=6).transfer_loads(src, F),
    "WACA + MCN (local)": MomentCorrectionNew(tgt, mode="local", k=6).transfer_loads(src, F),
    "WACA + MCN (global)": MomentCorrectionNew(tgt, mode="global", k=6).transfer_loads(src, F),
    "Element projection": ElementProjection(tgt, tris).transfer_loads(src, F),
}
print(f"{'method':24s} {'|dF|/|F|':>12s} {'|dM|/|M|':>12s}")
for name, Ft in methods.items():
    r = transfer_report(src, F, tgt, Ft, ref=(0, 0, 0))
    print(f"{name:24s} {r['force_rel_error']:12.3e} {r['moment_rel_error']:12.3e}")
