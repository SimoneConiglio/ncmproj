"""h-convergence of the coupling error (answer to Deparis & Gervasio 2022, Sect. 4.1.3).

Block benchmark, both subdomains refined together: upper mesh 4k x 4k x 4k,
lower mesh 3k x 3k x 8k (non-matching ratio 4:3), k = 1, 2, 3, 4, master = lower.
The coupling error is measured against the conforming tie of the *same* level
(lower mesh 4k, coincident nodes), so that the discretisation error of the
subdomains cancels and only the consistency error of the interface remains:

    e_C(h) = |C_tie(h) - C_conf(h)| / C_conf(h),   C = f . u (compliance),
    e_U(h) = max |u_tie - u_conf| / max |u_conf| on the loaded face,
    e_S(h) = max |vm_tie - vm_conf| / load over the Gauss points of the upper block.

The upper mesh is the same in both, so e_S is a pointwise comparison. The compliance is a
global energy: its error is dominated by the coarse master trace, common to every consistent
operator, and it hides the local defects that e_S shows.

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
LOAD = 30.25          # MPa, traction magnitude: unit of the stress error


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
    vm = fem.von_mises(fem.gauss_stresses(m_up, u_up, cfg.E, cfg.nu))
    return float(f_up @ u_up), u_up[top], vm


def study():
    rows = []
    for geo, radius in GEOMETRIES.items():
        for k in LEVELS:
            cfg = replace(B.CONFIG1, radius=radius, n_upper=4 * k, nz_upper=4 * k, nz_lower=8 * k, n_ref=4 * k)
            c_ref, u_ref, vm_ref = solve(cfg, 4 * k, "ESF", None, "1")
            for label, method, level in CASES:
                c, u, vm = solve(cfg, 3 * k, method, level, "2")
                rows.append(dict(geometry=geo, k=k, h=10.0 / (4 * k), case=label,
                                 e_C=abs(c - c_ref) / abs(c_ref),
                                 e_U=np.abs(u - u_ref).max() / np.abs(u_ref).max(),
                                 e_S=np.abs(vm - vm_ref).max() / LOAD))
    return rows


def slope(rows, geo, case, key):
    r = [x for x in rows if x["geometry"] == geo and x["case"] == case]
    h, e = np.array([x["h"] for x in r]), np.array([max(x[key], 1e-16) for x in r])
    return np.polyfit(np.log(h), np.log(e), 1)[0]


def main():
    rows = study()
    print(f"{'geometry':8} {'case':16} " + " ".join(f"e_C(k={k})" for k in LEVELS) + "  slope_C slope_S " + " ".join(f"e_S(k={k})" for k in LEVELS))
    for geo in GEOMETRIES:
        for label, _, _ in CASES:
            r = [x for x in rows if x["geometry"] == geo and x["case"] == label]
            print(f"{geo:8} {label:16} " + " ".join(f"{x['e_C']:9.2e}" for x in r)
                  + f"  {slope(rows, geo, label, 'e_C'):6.2f}  {slope(rows, geo, label, 'e_S'):6.2f} "
                  + " ".join(f"{x['e_S']:9.3f}" for x in r))
    if len(sys.argv) > 1:
        write(rows, sys.argv[1])


STYLE = {"WACA": ("s", "--", 9), "WACA + rigid": ("s", "-", 11), "RL-RBF": ("^", "--", 9),
         "RL-RBF + rigid": ("^", "-", 8), "Internodes": ("D", "--", 7), "Mortar": ("o", "--", 6),
         "Mortar + rigid": ("x", "-", 9)}


def write(rows, out):
    """convergence.csv and convergence.png in ``out``. Curves that coincide are told apart by
    hollow markers of different shapes and a small horizontal shift of each operator."""
    import csv
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "convergence.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fig, grid = plt.subplots(2, 2, figsize=(11, 8), sharey="row")
    colors = plt.get_cmap("tab10").colors
    h = np.array([10.0 / (4 * k) for k in LEVELS])
    for axes, key, ylabel, ref in ((grid[0], "e_C", "compliance coupling error", 1e-3),
                                   (grid[1], "e_S", "max von Mises error / load", 1e-2)):
        for ax, geo in zip(axes, GEOMETRIES):
            for i, (label, _, _) in enumerate(CASES):
                r = [x for x in rows if x["geometry"] == geo and x["case"] == label]
                mk, ls, ms = STYLE[label]
                dodge = 1 + 0.03 * (i - 3)          # small horizontal shift: equal curves stay visible
                ax.loglog([x["h"] * dodge for x in r], [max(x[key], 1e-16) for x in r], ls=ls, marker=mk,
                          ms=ms, mfc="none", mew=1.6, color=colors[i], lw=1.4, label=label)
            ax.loglog(h, 10 * ref * (h / h[0]), "k:", lw=1, label="slope 1")
            ax.loglog(h, ref * (h / h[0]) ** 2, "k-.", lw=1, label="slope 2")
            ax.set_title(f"{geo} interface"); ax.grid(True, which="both", alpha=.3)
        axes[0].set_ylabel(ylabel)
    for ax in grid[1]:
        ax.set_xlabel("h (mm)")
    handles, labels = grid[0][1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(out, "convergence.png"), dpi=150)


if __name__ == "__main__":
    main()
