"""h-convergence of the coupling error (answer to Deparis & Gervasio 2022, Sect. 4.1.3).

Block benchmark, both subdomains refined together: upper mesh 4k x 4k x 4k,
lower mesh 3k x 3k x 8k (non-matching ratio 4:3), k = 1, 2, 3, 4, bending-traction load.
Each tie is compared with the conforming tie of the *same* level (lower mesh 4k, coincident
nodes), so that the discretisation error of the subdomains cancels and only the error of
the interface remains. The upper mesh is the same in both solutions, so the comparison is
pointwise on the upper block:

    e_C = |C - C_conf| / C_conf,                 C = f . u (compliance, global),
    e_E = ||u - u_conf||_K / ||u_conf||_K        (energy norm, ~ H1: the measure of
                                                   Deparis et al. 2016 and 2022),
    e_S = max |vm - vm_conf| / load              (largest von Mises error, local).

The energy norm and the maximum stress tell different stories: an error confined to a
layer of elements at the interface keeps its maximum while its energy vanishes with h.

INTERNODES is run with Lagrange interpolation of the finite element trace (its setting for
geometrically matching interfaces) and with RL-RBF (its option for non-matching geometries,
Deparis et al. 2016), each with the coarse and with the fine side as master.

Prints a table and the fitted slopes (levels 2 to 4); with a folder argument also writes
convergence.png and convergence.csv there.

    python benchmarks/convergence.py results/figures
"""
import sys
from dataclasses import replace

import numpy as np

from ncmproj.paper import benchmark as B, fem
from ncmproj.paper.coupling import Subdomain, solve_tied

LEVELS = (1, 2, 3, 4)
FIT_LEVELS = (2, 3, 4)          # level 1 is pre-asymptotic for several operators
COARSE, FINE = "2", "1"         # master side: lower (coarse) or upper (fine) block
# label, method, correction, master side
CASES = [("WACA", "WACA", None, COARSE), ("WACA + rigid", "WACA", "rigid", COARSE),
         ("RL-RBF", "RL-RBF", None, COARSE), ("RL-RBF + rigid", "RL-RBF", "rigid", COARSE),
         ("INTERNODES RL-RBF", "Internodes", None, COARSE),
         ("INTERNODES RL-RBF, fine master", "Internodes", None, FINE),
         ("INTERNODES Lagrange", "Internodes-Lagrange", None, COARSE),
         ("INTERNODES Lagrange, fine master", "Internodes-Lagrange", None, FINE),
         ("Mortar", "WRM/Mortar", None, COARSE), ("Mortar + rigid", "WRM/Mortar", "rigid", COARSE)]
GEOMETRIES = {"flat": float("inf"), "curved": 25.0}
LOAD = 30.25          # MPa, traction magnitude: unit of the stress error


def solve(cfg, n_lower, method, level, master):
    """Upper-block displacement, stiffness and Gauss-point von Mises stress, and the compliance."""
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
    vm = fem.von_mises(fem.gauss_stresses(m_up, u_up, cfg.E, cfg.nu))
    return float(f_up @ u_up), u_up, K_up, vm


def study():
    rows = []
    for geo, radius in GEOMETRIES.items():
        for k in LEVELS:
            cfg = replace(B.CONFIG1, radius=radius, n_upper=4 * k, nz_upper=4 * k, nz_lower=8 * k, n_ref=4 * k)
            c_ref, u_ref, K, vm_ref = solve(cfg, 4 * k, "ESF", None, "1")
            energy_ref = np.sqrt(u_ref @ (K @ u_ref))
            for label, method, level, master in CASES:
                c, u, _, vm = solve(cfg, 3 * k, method, level, master)
                d = u - u_ref
                rows.append(dict(geometry=geo, k=k, h=10.0 / (4 * k), case=label,
                                 e_C=abs(c - c_ref) / abs(c_ref),
                                 e_E=float(np.sqrt(d @ (K @ d)) / energy_ref),
                                 e_S=float(np.abs(vm - vm_ref).max() / LOAD)))
    return rows


def slope(rows, geo, case, key):
    r = [x for x in rows if x["geometry"] == geo and x["case"] == case and x["k"] in FIT_LEVELS]
    h, e = np.array([x["h"] for x in r]), np.array([max(x[key], 1e-16) for x in r])
    return np.polyfit(np.log(h), np.log(e), 1)[0]


def main():
    rows = study()
    print(f"{'geometry':8} {'case':32} " + " ".join(f"e_E(k={k})" for k in LEVELS)
          + "  slope_E slope_S " + " ".join(f"e_S(k={k})" for k in LEVELS))
    for geo in GEOMETRIES:
        for label, *_ in CASES:
            r = [x for x in rows if x["geometry"] == geo and x["case"] == label]
            print(f"{geo:8} {label:32} " + " ".join(f"{x['e_E']:9.2e}" for x in r)
                  + f"  {slope(rows, geo, label, 'e_E'):6.2f}  {slope(rows, geo, label, 'e_S'):6.2f} "
                  + " ".join(f"{x['e_S']:9.3f}" for x in r))
    if len(sys.argv) > 1:
        write(rows, sys.argv[1])


STYLE = {"WACA": ("s", "--", 9), "WACA + rigid": ("s", "-", 11), "RL-RBF": ("^", "--", 9),
         "RL-RBF + rigid": ("^", "-", 8), "INTERNODES RL-RBF": ("D", "--", 7),
         "INTERNODES RL-RBF, fine master": ("D", ":", 7), "INTERNODES Lagrange": ("P", "--", 9),
         "INTERNODES Lagrange, fine master": ("P", ":", 9), "Mortar": ("o", "--", 6),
         "Mortar + rigid": ("x", "-", 9)}


def write(rows, out):
    """convergence.csv and convergence.png in ``out``: energy-norm error (top) and maximum
    von Mises error (bottom). Curves that come close are told apart by hollow markers of
    different shapes and a small horizontal shift of each operator."""
    import csv
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "convergence.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fig, grid = plt.subplots(2, 2, figsize=(11, 8.5), sharey="row")
    colors = plt.get_cmap("tab10").colors
    h = np.array([10.0 / (4 * k) for k in LEVELS])
    for axes, key, ylabel, ref in ((grid[0], "e_E", "energy-norm error (~H1)", 1e-3),
                                   (grid[1], "e_S", "max von Mises error / load", 1e-2)):
        for ax, geo in zip(axes, GEOMETRIES):
            for i, (label, *_) in enumerate(CASES):
                r = [x for x in rows if x["geometry"] == geo and x["case"] == label]
                mk, ls, ms = STYLE[label]
                dodge = 1 + 0.025 * (i - len(CASES) / 2)     # small shift: close curves stay visible
                ax.loglog([x["h"] * dodge for x in r], [max(x[key], 1e-16) for x in r], ls=ls, marker=mk,
                          ms=ms, mfc="none", mew=1.6, color=colors[i % 10], lw=1.4, label=label)
            ax.loglog(h, 10 * ref * (h / h[0]), "k:", lw=1, label="slope 1")
            ax.loglog(h, ref * (h / h[0]) ** 2, "k-.", lw=1, label="slope 2")
            ax.set_title(f"{geo} interface"); ax.grid(True, which="both", alpha=.3)
        axes[0].set_ylabel(ylabel)
    for ax in grid[1]:
        ax.set_xlabel("h (mm)")
    handles, labels = grid[0][1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(os.path.join(out, "convergence.png"), dpi=150)


if __name__ == "__main__":
    main()
