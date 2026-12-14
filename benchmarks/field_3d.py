"""3D renders of the von Mises stress and displacement fields of the block benchmark.

Configuration (1), curved interface, bending-traction load, lower mesh n = 5 (master).
One panel per tie (conforming reference, then each operator without and with its
correction), deformed shape magnified. Writes stress_3d.png, stress_error_3d.png and displacement_3d.png into
the folder given as the first argument (default: the current folder). Needs matplotlib.

    python benchmarks/field_3d.py results/figures
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from ncmproj.paper import benchmark as B, fem, metrics
from ncmproj.paper.coupling import Subdomain, solve_tied

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
CFG, LOAD, N, MASTER, SCALE = B.CONFIG1, "bending-traction", 5, "2", 20.0
CASES = [("Conforming reference", "ESF", None, True),
         ("WACA", "WACA", None, False), ("WACA + rigid", "WACA", "rigid", False),
         ("RL-RBF", "RL-RBF", None, False), ("RL-RBF + rigid + bending", "RL-RBF", "rigid+bending", False),
         ("Mortar", "WRM/Mortar", None, False), ("Mortar + rigid + static", "WRM/Mortar", "rigid+static", False)]
HEX_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
INK, PAPER = "#14213D", "#F7F6F2"


def solve(method, level, conforming):
    n = CFG.n_ref if conforming else N
    master = "1" if conforming else MASTER
    m_up, K_up, S1 = B.domain(CFG, "upper", CFG.n_upper)
    m_lo, K_lo, S2 = B.domain(CFG, "lower", n)
    tol = 0.25 * min(S1.element_size(), S2.element_size())
    a1, a2 = B.other_tol(S1, S2, tol), B.other_tol(S2, S1, tol)
    f_up = fem.traction_load(m_up, m_up.face("zmax"), B.LOADS[LOAD])
    bottom = m_lo.face_nodes("zmin")
    fixed = (3 * bottom[:, None] + np.arange(3)).ravel()
    up = Subdomain(K_up, f_up, S1.global_nodes[a1])
    lo = Subdomain(K_lo, np.zeros(m_lo.ndof), S2.global_nodes[a2], fixed)
    Pi, Q = B.tie(method, S1, S2, a1, a2, master, level)
    (Mm, Ms) = (up, lo) if master == "1" else (lo, up)
    u_m, u_s = solve_tied(Mm, Ms, Pi, Q)
    u_up, u_lo = (u_m, u_s) if master == "1" else (u_s, u_m)
    return (m_up, u_up), (m_lo, u_lo)


def boundary(mesh, elem_values, u, nodal):
    """Outer quads of a hex mesh (deformed) with one colour value each."""
    seen = {}
    for e, conn in enumerate(mesh.elems):
        for f in HEX_FACES:
            q = tuple(conn[list(f)])
            k = tuple(sorted(q))
            seen[k] = None if k in seen else (q, e)
    x = mesh.nodes + SCALE * np.asarray(u).reshape(-1, 3)
    quads, vals = [], []
    for item in seen.values():
        if item is None:
            continue
        q, e = item
        quads.append(x[list(q)])
        vals.append(nodal[list(q)].mean() if nodal is not None else elem_values[e])
    return quads, np.array(vals)


def element_vm(mesh, u):
    return fem.von_mises(fem.gauss_stresses(mesh, u, CFG.E, CFG.nu)).reshape(-1, 8).mean(1)


def render(name, results, key, label, view=(16, -58), skip_ref=False):
    shown = results[1:] if skip_ref else results
    vals = np.concatenate([np.concatenate([v for _, v in r[key]]) for r in shown])
    norm = colors.Normalize(0, np.percentile(vals, 99.5))
    cmap = matplotlib.colormaps["turbo"]
    fig = plt.figure(figsize=(16, 9.2), facecolor=PAPER)
    # columns: one operator each, without (top) and with (bottom) its correction
    grid, slots = ((2, 3), [1, 4, 2, 5, 3, 6]) if skip_ref else ((2, 4), [1, 2, 6, 3, 7, 4, 8])
    for slot, r in zip(slots, shown):
        ax = fig.add_subplot(*grid, slot, projection="3d")
        ax.set_facecolor(PAPER)
        for quads, v in r[key]:
            ax.add_collection3d(Poly3DCollection(quads, facecolors=cmap(norm(v)),
                                                 edgecolor=(0, 0, 0, 0.25), linewidths=0.2))
        zlim = (14, 31) if skip_ref else (-1, 31)
        ax.set_xlim(-7, 7); ax.set_ylim(-7, 7); ax.set_zlim(*zlim)
        ax.set_box_aspect((1, 1, (zlim[1] - zlim[0]) / 14)); ax.set_axis_off(); ax.view_init(*view)
        ax.set_title(r["title"] + ("\n" + r["stat"][key] if r["stat"] else ""), fontsize=19, color=INK)
    cax = fig.add_axes([0.03, 0.1, 0.012, 0.34] if not skip_ref else [0.03, 0.3, 0.012, 0.4])
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb = cax; cb.tick_params(labelsize=15); cb.set_ylabel(label, color=INK, fontsize=17)
    fig.subplots_adjust(left=0.09 if skip_ref else 0.0, right=1.0, top=0.92, bottom=0.0, wspace=0.0, hspace=0.12)
    fig.savefig(os.path.join(OUT, name), dpi=100, facecolor=PAPER)


def main():
    os.makedirs(OUT, exist_ok=True)
    results, ref_vm, ref_u, ref_el = [], None, None, None
    for title, method, level, conforming in CASES:
        (m_up, u_up), (m_lo, u_lo) = solve(method, level, conforming)
        vm_up, vm_lo = element_vm(m_up, u_up), element_vm(m_lo, u_lo)
        gauss_vm = fem.von_mises(fem.gauss_stresses(m_up, u_up, CFG.E, CFG.nu))
        if conforming:
            ref_vm, ref_u, ref_el, stat = gauss_vm, u_up, vm_up, {}
        else:
            es, esig = metrics.stress_errors(gauss_vm, ref_vm)
            du = 100 * np.abs(u_up - ref_u).max() / np.abs(ref_u).max()
            stat = {"vm": f"σ: mean {es:.2g} %, max {esig:.2g} %", "err": f"σ: mean {es:.2g} %, max {esig:.2g} %",
                    "u": f"u: max {du:.2g} %"}
        mag = lambda u: np.linalg.norm(np.asarray(u).reshape(-1, 3), axis=1)
        results.append(dict(
            title=title, stat=stat,
            vm=[boundary(m_up, vm_up, u_up, None), boundary(m_lo, vm_lo, u_lo, None)],
            u=[boundary(m_up, None, u_up, mag(u_up)), boundary(m_lo, None, u_lo, mag(u_lo))],
            err=[boundary(m_up, np.abs(vm_up - ref_el), u_up, None)] if not conforming else []))
        print(title, stat.get("vm", ""), stat.get("u", ""))
    render("stress_3d.png", results, "vm", "von Mises stress [MPa]")
    render("displacement_3d.png", results, "u", "displacement magnitude [mm]")
    render("stress_error_3d.png", results, "err", "|von Mises - reference| [MPa]",
           view=(-25, -58), skip_ref=True)


if __name__ == "__main__":
    main()
