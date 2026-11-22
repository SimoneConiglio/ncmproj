"""Benchmark modelled on configuration (1) of the paper (section 4).

Column with a square cross-section, made of two hex8 subdomains tied along a
curved (spherical cap) interface:

* upper domain Ω1: 10 x 10 x 10 elements (constant mesh, interface Γ1);
* lower domain Ω2: n x n x 20 elements (varied mesh, interface Γ2);
* bottom face clamped; top face loaded with a uniform traction of 30.25 MPa
  along z ("pure traction") or along z and x ("bending-traction").

Dimensions, material and interface radius are not given in the paper and are
assumptions of this reproduction (see ``Config1``).  The reference solution is
the conforming mesh n = 10.

Run ``python -m ncmproj.benchmark --help``.
"""
import argparse
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import fem, metrics
from .coupling import Subdomain, interface_residual, solve_tied
from .interface import Surface
from .moment_correction import moment_correction
from .operators import esf, expand, internodes_q, rbf, waca, wrm

METHODS = ("RL-RBF", "WRM/Mortar", "Internodes", "WACA")
LOADS = {"pure traction": (0.0, 0.0, 30.25), "bending-traction": (30.25, 0.0, 30.25)}


@dataclass(frozen=True)
class Config1:
    half_width: float = 5.0      # mm
    h_lower: float = 20.0        # mm
    h_upper: float = 10.0        # mm
    radius: float = 15.0         # interface sphere radius, mm (None/inf: flat)
    E: float = 210000.0          # MPa
    nu: float = 0.3
    n_upper: int = 10
    nz_upper: int = 10
    nz_lower: int = 20

    def interface_z(self, x, y):
        if not self.radius or np.isinf(self.radius):
            return self.h_lower + 0 * x
        return self.h_lower + np.sqrt(self.radius ** 2 - x ** 2 - y ** 2) - self.radius


@lru_cache(maxsize=None)
def _domain(cfg, which, n):
    a = cfg.half_width
    zi = cfg.interface_z
    if which == "upper":
        top = cfg.h_lower + cfg.h_upper
        mesh = fem.box_mesh(n, n, cfg.nz_upper, (-a, a), (-a, a),
                            lambda x, y, t: zi(x, y) + t * (top - zi(x, y)))
        face = "zmin"
    else:
        mesh = fem.box_mesh(n, n, cfg.nz_lower, (-a, a), (-a, a),
                            lambda x, y, t: t * zi(x, y))
        face = "zmax"
    K = fem.assemble_stiffness(mesh, cfg.E, cfg.nu)
    surf = Surface(mesh.nodes, mesh.face(face))
    return mesh, K, surf


def node_operator(method, slave, master):
    """Node-level Π (slave x master) of the base interpolation of a method."""
    if method == "RL-RBF" or method == "Internodes":
        return rbf(slave, master)
    if method == "WRM/Mortar":
        return wrm(slave, master)
    if method == "WACA":
        return waca(rbf(slave, master), slave, master)
    if method == "ESF":
        return esf(slave, master)
    raise ValueError(method)


def run(method, n, master="1", load="pure traction", corrected=False, cfg=Config1()):
    """Solve one case. Returns (dict of results, upper displacement, Γ1 u)."""
    m_up, K_up, S1 = _domain(cfg, "upper", cfg.n_upper)
    m_lo, K_lo, S2 = _domain(cfg, "lower", n)
    top = m_up.face("zmax")
    f_up = fem.traction_load(m_up, top, LOADS[load])
    bottom = m_lo.face_nodes("zmin")
    fixed = (3 * bottom[:, None] + np.arange(3)).ravel()
    up = Subdomain(K_up, f_up, S1.global_nodes)
    lo = Subdomain(K_lo, np.zeros(m_lo.ndof), S2.global_nodes, fixed)

    t0 = time.perf_counter()
    (Ms, Mm, Ss, Sm) = (lo, up, S2, S1) if master == "1" else (up, lo, S1, S2)
    Pi = expand(node_operator(method, Ss, Sm))
    Q = None
    if method == "Internodes":
        Q = expand(internodes_q(rbf(Sm, Ss), Sm, Ss))
        if corrected:
            Q = moment_correction(Q.T, Sm.x, Ss.x).T
    elif corrected:
        Pi = moment_correction(Pi, Sm.x, Ss.x)
    t_op = time.perf_counter() - t0
    u_m, u_s = solve_tied(Mm, Ms, Pi, Q)
    t_tot = time.perf_counter() - t0
    u_up, u_lo = (u_m, u_s) if master == "1" else (u_s, u_m)

    r1, r2 = interface_residual(up, u_up), interface_residual(lo, u_lo)
    g1, g2 = u_up[up.iface_dofs], u_lo[lo.iface_dofs]
    if master == "1":
        pi21, pi12 = Pi, expand(node_operator(method, S1, S2))
    else:
        pi12, pi21 = Pi, expand(node_operator(method, S2, S1))
    res = dict(
        method=method + (" (corrected)" if corrected else ""), n=n, master=master, load=load,
        E_R=metrics.resultant_error(r1, r2),
        E_M=metrics.moment_error(r1, S1.x, r2, S2.x),
        E_c=metrics.compliance_error(r1, g1, r2, g2),
        E_d=metrics.displacement_gap(g1, g2, pi12, pi21),
        t_operator=t_op, t_total=t_tot,
    )
    return res, u_up, g1


@lru_cache(maxsize=None)
def reference(load, cfg=Config1()):
    """Conforming solution (n = n_upper, coincident interface nodes)."""
    _, u_up, g1 = run("ESF", cfg.n_upper, "1", load, cfg=cfg)
    m_up = _domain(cfg, "upper", cfg.n_upper)[0]
    vm = fem.von_mises(fem.gauss_stresses(m_up, u_up, cfg.E, cfg.nu))
    return g1, vm


def benchmark(ns=(4, 5, 6, 7, 8, 9), methods=METHODS, masters=("1", "2"),
              loads=tuple(LOADS), cfg=Config1()):
    rows = []
    m_up = _domain(cfg, "upper", cfg.n_upper)[0]
    for load in loads:
        g_ref, vm_ref = reference(load, cfg)
        for n in ns:
            for master in masters:
                for method in methods:
                    for corr in (False, True):
                        res, u_up, g1 = run(method, n, master, load, corr, cfg)
                        vm = fem.von_mises(fem.gauss_stresses(m_up, u_up, cfg.E, cfg.nu))
                        res["E_U"] = metrics.displacement_error(g1, g_ref)
                        res["E_S"], res["E_sigma"] = metrics.stress_errors(vm, vm_ref)
                        rows.append(res)
    return rows


COLS = ("E_R", "E_M", "E_c", "E_d", "E_U", "E_S", "E_sigma", "t_total")


def format_table(rows):
    head = f"{'load':17s} {'n':>2s} {'M':>1s} {'method':26s}" + "".join(f"{c:>10s}" for c in COLS)
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['load']:17s} {r['n']:2d} {r['master']:>1s} {r['method']:26s}"
                     + "".join(f"{r[c]:10.2e}" for c in COLS))
    return "\n".join(lines)


def summary(rows):
    """Median of each metric per method (aggregate of Fig. 21)."""
    out = {}
    for r in rows:
        out.setdefault((r["load"], r["method"]), []).append([r[c] for c in COLS])
    head = f"{'load':17s} {'method':26s}" + "".join(f"{c:>10s}" for c in COLS)
    lines = ["median over n and master choice", head, "-" * len(head)]
    for (load, m), v in out.items():
        lines.append(f"{load:17s} {m:26s}" + "".join(f"{x:10.2e}" for x in np.median(v, axis=0)))
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, nargs="+", default=[4, 5, 6, 7, 8, 9])
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--masters", nargs="+", default=["1", "2"], choices=["1", "2"])
    p.add_argument("--loads", nargs="+", default=list(LOADS), choices=list(LOADS))
    p.add_argument("--flat", action="store_true", help="flat interface instead of spherical")
    p.add_argument("--csv", help="write all results to this CSV file")
    a = p.parse_args(argv)
    cfg = Config1(radius=float("inf")) if a.flat else Config1()
    rows = benchmark(a.n, a.methods, a.masters, a.loads, cfg)
    print(format_table(rows)); print(); print(summary(rows))
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
