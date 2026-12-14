"""h-convergence of the coupling error (answer to Deparis & Gervasio 2022, Sect. 4.1.3).

Block benchmark, both subdomains refined together: upper mesh 4k x 4k x 4k,
lower mesh 3k x 3k x 8k (non-matching ratio 4:3), k = 1, 2, 3, 4, master = lower.
The coupling error is measured against the conforming tie of the *same* level
(lower mesh 4k, coincident nodes), so that the discretisation error of the
subdomains cancels and only the consistency error of the interface remains:

    e_C(h) = |C_tie(h) - C_conf(h)| / C_conf(h),   C = f . u (compliance),
    e_U(h) = max |u_tie - u_conf| / max |u_conf| on the loaded face.

Trilinear hexahedra converge like h^2 in compliance; a tie whose consistency error is
O(h) shows a slope of 1. Prints a table and the fitted slopes; with a folder argument
also writes convergence.png and convergence.csv there.

    python benchmarks/convergence.py results/figures
"""
import sys
from dataclasses import replace

import numpy as np

from ncmproj.paper import benchmark as B, fem
from ncmproj.paper.coupling import Subdomain, solve_tied

LEVELS = (1, 2, 3, 4)
CASES = [("WACA", "WACA", None), ("WACA + rigid", "WACA", "rigid"),
         ("RL-RBF", "RL-RBF", None), ("RL-RBF + rigid", "RL-RBF", "rigid"),
         ("Internodes", "Internodes", None),
         ("Mortar", "WRM/Mortar", None), ("Mortar + rigid", "WRM/Mortar", "rigid")]
GEOMETRIES = {"flat": float("inf"), "curved": 25.0}


def solve(cfg, n_lower, method, level, master):
    m_up, K_up, S1 = B.domain(cfg, "upper", cfg.n_upper)
    m_lo, K_lo, S2 = B.domain(cfg, "lower", n_lower)
    tol = 0.25 * min(S1.element_size(), S2.element_size())
    a1, a2 = B.other_tol(S1, S2, tol), B.other_tol(S2, S1, tol)
    f_up = fem.traction_load(m_up, m_up.face("zmax"), B.LOADS["bending-traction"])
    bottom = m_lo.face_nodes("zmin")
    up = Subdomain(K_up, f_up, S1.global_nodes[a1])
    lo = Subdomain(K_lo, np.zeros(m_lo.ndof), S2.global_nodes[a2], (3 * bottom[:, None] + np.arange(3)).ravel())
    Pi, Q = B.tie(method, S1, S2, a1, a2, master, level)
    Mm, Ms = (up, lo) if master == "1" else (lo, up)
    u_m, u_s = solve_tied(Mm, Ms, Pi, Q)
    u_up = u_m if master == "1" else u_s
    top = (3 * m_up.face_nodes("zmax")[:, None] + np.arange(3)).ravel()
    return float(f_up @ u_up), u_up[top]


def study():
    rows = []
    for geo, radius in GEOMETRIES.items():
        for k in LEVELS:
            cfg = replace(B.CONFIG1, radius=radius, n_upper=4 * k, nz_upper=4 * k, nz_lower=8 * k, n_ref=4 * k)
            c_ref, u_ref = solve(cfg, 4 * k, "ESF", None, "1")
            for label, method, level in CASES:
                c, u = solve(cfg, 3 * k, method, level, "2")
                rows.append(dict(geometry=geo, k=k, h=10.0 / (4 * k), case=label,
                                 e_C=abs(c - c_ref) / abs(c_ref),
                                 e_U=np.abs(u - u_ref).max() / np.abs(u_ref).max()))
    return rows


def slope(rows, geo, case, key):
    r = [x for x in rows if x["geometry"] == geo and x["case"] == case]
    h, e = np.array([x["h"] for x in r]), np.array([max(x[key], 1e-16) for x in r])
    return np.polyfit(np.log(h), np.log(e), 1)[0]


def main():
    rows = study()
    print(f"{'geometry':8} {'case':16} " + " ".join(f"e_C(k={k})" for k in LEVELS) + "  slope_C slope_U")
    for geo in GEOMETRIES:
        for label, _, _ in CASES:
            r = [x for x in rows if x["geometry"] == geo and x["case"] == label]
            print(f"{geo:8} {label:16} " + " ".join(f"{x['e_C']:9.2e}" for x in r)
                  + f"  {slope(rows, geo, label, 'e_C'):6.2f}  {slope(rows, geo, label, 'e_U'):6.2f}")
    if len(sys.argv) > 1:
        import csv
        import os
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        out = sys.argv[1]
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "convergence.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, geo in zip(axes, GEOMETRIES):
            for label, _, level in CASES:
                r = [x for x in rows if x["geometry"] == geo and x["case"] == label]
                ax.loglog([x["h"] for x in r], [max(x["e_C"], 1e-16) for x in r], "o-" if level else "s--",
                          label=f"{label} ({slope(rows, geo, label, 'e_C'):.1f})")
            h = np.array([10.0 / (4 * k) for k in LEVELS])
            ax.loglog(h, 1e-2 * (h / h[0]), "k:", lw=1, label="slope 1")
            ax.loglog(h, 1e-3 * (h / h[0]) ** 2, "k-.", lw=1, label="slope 2")
            ax.set_title(f"{geo} interface"); ax.set_xlabel("h (mm)"); ax.grid(True, which="both", alpha=.3)
        axes[0].set_ylabel("compliance coupling error"); axes[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(out, "convergence.png"), dpi=150)


if __name__ == "__main__":
    main()
