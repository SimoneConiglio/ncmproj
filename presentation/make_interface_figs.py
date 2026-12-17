"""Figures of the operators on an interface surface, for the slides of the presentation.

Two non-matching quad meshes of one flat interface (master 4 x 4, slave 5 x 5 turned by 9 degrees) show what
each operator needs to build the row of one slave node j:

- ``figs/methods_surface.png``: projection, RL-RBF, mortar and WACA side by side;
- ``figs/mortar_m12.png``: the polygons and quadrature points of the mixed mass M12 for the support of psi_j,
  and the sparsity of M12 next to that of the projection operator.

Run ``python make_interface_figs.py`` from this folder.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

OUT = Path(__file__).parent / "figs"
OUT.mkdir(exist_ok=True)
MASTER_C, SLAVE_C, HL = "#2f6db5", "#d9822b", "#2e8b57"
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Serif"})


def quad_mesh(n, size, angle=0.0, centre=(2.0, 2.0)):
    """Nodes (n+1)^2 x 2 and faces (n^2 x 4, counter-clockwise) of a square grid, turned about its centre."""
    t = np.linspace(-size / 2, size / 2, n + 1)
    x, y = np.meshgrid(t, t, indexing="xy")
    c, s = np.cos(angle), np.sin(angle)
    nodes = np.column_stack([c * x.ravel() - s * y.ravel(), s * x.ravel() + c * y.ravel()]) + centre
    faces = [[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i]
             for j in range(n) for i in range(n)]
    return nodes, np.array(faces)


def clip(subject, window):
    """Sutherland-Hodgman clipping of a convex polygon by a convex counter-clockwise window."""
    out = list(subject)
    for k in range(len(window)):
        a, b = window[k], window[(k + 1) % len(window)]
        inside = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12  # noqa: E731
        src, out = out, []
        for i in range(len(src)):
            p, q = src[i], src[(i + 1) % len(src)]
            if inside(q):
                if not inside(p):
                    out.append(cross(p, q, a, b))
                out.append(q)
            elif inside(p):
                out.append(cross(p, q, a, b))
        if not out:
            return []
    return out


def cross(p, q, a, b):
    d1, d2 = np.subtract(q, p), np.subtract(b, a)
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / (d1[0] * d2[1] - d1[1] * d2[0])
    return np.asarray(p) + t * d1


def area(poly):
    x, y = np.asarray(poly).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inside_quad(p, quad):
    return len(clip([p + d for d in ([-1e-9, -1e-9], [1e-9, -1e-9], [0, 1e-9])], quad)) > 0


MN, MF = quad_mesh(4, 4.0)
SN, SF = quad_mesh(5, 3.6, angle=np.radians(9))
J = 3 * 6 + 2  # an interior slave node
SUPPORT = [f for f in range(len(SF)) if J in SF[f]]


def draw_meshes(ax, fade=1.0):
    for f in MF:
        ax.add_patch(Polygon(MN[f], fill=False, ec=MASTER_C, lw=1.6, alpha=fade))
    for f in SF:
        ax.add_patch(Polygon(SN[f], fill=False, ec=SLAVE_C, lw=1.0, ls="--", alpha=fade))
    ax.set_xlim(-0.15, 4.15), ax.set_ylim(-0.15, 4.15), ax.set_aspect("equal"), ax.axis("off")


def mark_slave(ax):
    ax.plot(*SN[J], "o", ms=10, mfc=SLAVE_C, mec="black", zorder=6)
    ax.annotate("j", SN[J], xytext=(6, 6), textcoords="offset points", fontsize=14, weight="bold", zorder=7)


def mark_master(ax, ids):
    ax.plot(*MN[ids].T, "s", ms=8, mfc=HL, mec="black", zorder=5)


def overlaps():
    """Polygons of slave faces of the support of psi_j clipped by every master face, with their master face."""
    polys = []
    for s in SUPPORT:
        for m in range(len(MF)):
            p = clip([MN[i] for i in MF[m]], [SN[i] for i in SF[s]])
            if len(p) >= 3 and area(p) > 1e-9:
                polys.append((s, m, np.array(p)))
    return polys


def methods_surface():
    fig, axs = plt.subplots(1, 4, figsize=(17, 5.2))
    # projection: the master face that holds the foot point, its four nodes
    ax = axs[0]
    draw_meshes(ax)
    m = next(k for k in range(len(MF)) if inside_quad(SN[J], MN[MF[k]]))
    ax.add_patch(Polygon(MN[MF[m]], fc=HL, alpha=0.25))
    mark_master(ax, MF[m]), mark_slave(ax)
    ax.set_title("Projection\n1 point, 1 master face: 4 terms", fontsize=14)
    # RBF: every master node inside the support radius
    ax = axs[1]
    draw_meshes(ax)
    r = 1.6
    ax.add_patch(Circle(SN[J], r, fc=HL, alpha=0.12, ec=HL, lw=1.5))
    ids = np.where(np.linalg.norm(MN - SN[J], axis=1) < r)[0]
    mark_master(ax, ids), mark_slave(ax)
    ax.set_title(f"RL-RBF\nnodes within the radius: {len(ids)} terms", fontsize=14)
    # mortar: support of psi_j cut by every master face
    ax = axs[2]
    draw_meshes(ax, fade=0.5)
    polys = overlaps()
    cmap = plt.get_cmap("tab20")
    for k, (_, _, p) in enumerate(polys):
        ax.add_patch(Polygon(p, fc=cmap(k % 20), ec="black", lw=0.6, alpha=0.75))
    ids = np.unique(np.concatenate([MF[m] for _, m, _ in polys]))
    mark_master(ax, ids), mark_slave(ax)
    ax.set_title(f"Mortar\n{len(polys)} intersection polygons: {len(ids)} terms", fontsize=14)
    # WACA: each side integrated on its own mesh, joined by the base operator
    ax = axs[3]
    draw_meshes(ax)
    for s in SUPPORT:
        ax.add_patch(Polygon(SN[SF[s]], fc=SLAVE_C, alpha=0.3))
    base = np.unique(np.concatenate([MF[m] for m in range(len(MF))
                                     if any(inside_quad(SN[i], MN[MF[m]]) for i in SF[SUPPORT].ravel())]))
    for m in range(len(MF)):
        if set(MF[m]) & set(base):
            ax.add_patch(Polygon(MN[MF[m]], fc=MASTER_C, alpha=0.08))
    mark_master(ax, base), mark_slave(ax)
    ax.set_title("WACA\neach side on its own mesh, no intersection", fontsize=14)
    fig.legend(handles=[plt.Line2D([], [], color=MASTER_C, lw=2, label="master faces"),
                        plt.Line2D([], [], color=SLAVE_C, lw=1.2, ls="--", label="slave faces"),
                        plt.Line2D([], [], ls="", marker="s", mfc=HL, mec="black", label="master nodes in row j")],
               loc="lower center", ncol=3, frameon=False, fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "methods_surface.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def triangles(poly):
    return [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]


def mortar_m12():
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axs[0]
    polys = overlaps()
    cmap = plt.get_cmap("tab20")
    npts = 0
    for k, (_, _, p) in enumerate(polys):
        ax.add_patch(Polygon(p, fc=cmap(k % 20), ec="black", lw=0.8, alpha=0.6))
        for a, b, c in triangles(p):
            ax.plot(*np.array([a, b, c, a]).T, color="black", lw=0.3, alpha=0.6)
            # 3-point Gauss rule on each triangle, exact for the degree-2 product of two bilinear functions
            for w in ([2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]):
                ax.plot(*(w[0] * a + w[1] * b + w[2] * c), ".", color="black", ms=4)
                npts += 1
    for f in MF:
        ax.add_patch(Polygon(MN[f], fill=False, ec=MASTER_C, lw=1.6))
    for s in SUPPORT:
        ax.add_patch(Polygon(SN[SF[s]], fill=False, ec=SLAVE_C, lw=2.0, ls="--"))
    mark_slave(ax)
    box = np.vstack([SN[SF[s]] for s in SUPPORT])
    lo, hi = box.min(0) - 0.15, box.max(0) + 0.15
    ax.set_xlim(lo[0], hi[0]), ax.set_ylim(lo[1], hi[1]), ax.set_aspect("equal"), ax.axis("off")
    ntri = sum(len(p) - 2 for _, _, p in polys)
    ax.set_title(f"(M12)_jk = ∫ ψ_j φ_k dΓ over the support of ψ_j\n{len(polys)} polygons, {ntri} triangles, "
                 f"{npts} quadrature points", fontsize=13)
    # sparsity of the whole M12 against the projection operator
    m12 = np.zeros((len(SN), len(MN)), bool)
    for s in range(len(SF)):
        for m in range(len(MF)):
            p = clip([MN[i] for i in MF[m]], [SN[i] for i in SF[s]])
            if len(p) >= 3 and area(p) > 1e-9:
                m12[np.ix_(SF[s], MF[m])] = True
    proj = np.zeros_like(m12)
    for i, x in enumerate(SN):
        m = [k for k in range(len(MF)) if inside_quad(x, MN[MF[k]])]
        if m:
            proj[i, MF[m[0]]] = True
        else:  # node on the master boundary: the closest master face
            k = int(np.argmin([np.linalg.norm(MN[MF[q]].mean(0) - x) for q in range(len(MF))]))
            proj[i, MF[k]] = True
    for ax, mat, name, col in ((axs[1], proj, "Projection Π", HL), (axs[2], m12, "Mortar M12", "#7b3fa0")):
        ax.spy(mat, markersize=3.2, color=col, aspect="auto")
        ax.set_title(f"{name}: {mat.sum()} terms\n({mat.sum(1).mean():.1f} per slave row)", fontsize=13)
        ax.set_xlabel("master nodes"), ax.set_ylabel("slave nodes")
        ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "mortar_m12.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    methods_surface()
    mortar_m12()
