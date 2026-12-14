"""Benchmarks modelled on configurations (1) and (2) of the paper (section 4).

Two hex8 subdomains tied along a curved interface.  As in the paper, every
mesh is obtained by translating a constant-curvature spherical cap
``delta(x, y) = sqrt(R^2 - x^2 - y^2) - R`` along z, so every layer of nodes
(interface, top and bottom ends included) lies on the same sphere shifted
in z.

* Configuration (1): column. Upper Ω1 10x10x10, lower Ω2 n x n x 20, same
  cross-section; reference n = 10.
* Configuration (2): the lower Ω2 is wider (twice the width) and shorter,
  meshed m x m x 5; reference m = 20.  The interface surfaces do not have
  the same boundaries: Γ2 nodes outside the intersection are eliminated from
  the tie (paper p. 23) and stay free.

Bottom face clamped, top face loaded with 30.25 MPa along z ("pure
traction") or along z and x ("bending-traction").  Dimensions, material and
sphere radius are not given in the paper and are assumptions (``Config``).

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
from .moment_correction import kinematic_correction
from .patch_correction import bending_correction, constrained_mortar, patch_correction
from .local_correction import (local_kinematic_correction, local_two_sided, master_adjacency,
                               projection_patterns, radius_patterns)
from .operators import esf, expand, internodes_q, lumped_mortar, rbf, waca, wrm

METHODS = ("RL-RBF", "WRM/Mortar", "Internodes", "WACA", "LM", "WACA-LM")
# operators built from scratch: min ||M2 Pi - M21||_W s.t. rigid/affine rows
SCRATCH = {"CM-energy": "energy", "CM-L2": "l2", "CM-lumped": "energy"}
SCRATCH_LEVELS = ("rigid", "affine")
LOADS = {"pure traction": (0.0, 0.0, 30.25), "bending-traction": (30.25, 0.0, 30.25)}


@dataclass(frozen=True)
class Config:
    name: str = "1"
    half_width_upper: float = 5.0   # mm
    half_width_lower: float = 5.0   # mm
    h_upper: float = 10.0           # mm
    h_lower: float = 20.0           # mm
    radius: float = 25.0            # sphere radius, mm (inf: flat)
    E: float = 210000.0             # MPa
    nu: float = 0.3
    n_upper: int = 10
    nz_upper: int = 10
    nz_lower: int = 20
    n_ref: int = 10                 # conforming lower mesh (reference)
    n_values: tuple = (4, 5, 6, 7, 8, 9)

    def cap(self, x, y):
        if not self.radius or np.isinf(self.radius):
            return 0 * x
        return np.sqrt(self.radius ** 2 - x ** 2 - y ** 2) - self.radius


CONFIG1 = Config()
CONFIG2 = Config(name="2", half_width_lower=10.0, h_lower=10.0, nz_lower=5, n_ref=20,
                 n_values=(8, 12, 16))  # Γ2 element edges aligned with the Γ1 boundary
CONFIGS = {"1": CONFIG1, "2": CONFIG2}


@lru_cache(maxsize=None)
def domain(cfg, which, n):
    if which == "upper":
        a, z0, h, nz, face = cfg.half_width_upper, cfg.h_lower, cfg.h_upper, cfg.nz_upper, "zmin"
    else:
        a, z0, h, nz, face = cfg.half_width_lower, 0.0, cfg.h_lower, cfg.nz_lower, "zmax"
    mesh = fem.box_mesh(n, n, nz, (-a, a), (-a, a), lambda x, y, t: z0 + t * h + cfg.cap(x, y))
    K = fem.assemble_stiffness(mesh, cfg.E, cfg.nu)
    quads = mesh.face(face)
    if which == "lower" and cfg.half_width_lower > cfg.half_width_upper:
        # candidate Γ2: face quads whose centroid lies in the upper footprint
        c = mesh.nodes[quads].mean(axis=1)
        b = cfg.half_width_upper * (1 + 1e-9)
        quads = quads[(np.abs(c[:, 0]) <= b) & (np.abs(c[:, 1]) <= b)]
    return mesh, K, Surface(mesh.nodes, quads)


def node_operator(method, slave, master):
    """Node-level Π (slave x master) of the base interpolation of a method."""
    if method == "RL-RBF" or method == "Internodes":
        return rbf(slave, master)
    if method == "Internodes-Lagrange":
        # Lagrange interpolation of the finite element trace (Deparis & Gervasio 2022,
        # Assumption 2: geometrically conforming interface)
        return esf(slave, master)
    if method == "WRM/Mortar":
        return wrm(slave, master)
    if method == "WACA":
        return waca(rbf(slave, master), slave, master)
    if method == "ESF":
        return esf(slave, master)
    if method == "LM":
        return lumped_mortar(slave, master)
    if method == "WACA-LM":
        return waca(lumped_mortar(slave, master), slave, master)
    if method in SCRATCH:          # base interpolation used for the reverse map (E_d)
        return wrm(slave, master)
    raise ValueError(method)


def _level(corrected):
    """False/None -> None, True -> 'rigid', or 'rigid'/'affine'."""
    if corrected is True:
        return "rigid"
    return corrected or None


LABEL = {None: "", "rigid": " (corrected)", "affine": " (affine corr.)",
         "rigid+static": " (rigid+static)", "affine+static": " (affine+static)",
         "rigid+common": " (rigid+common)", "affine+common": " (affine+common)",
         "rigid+bending": " (rigid+bending)", "rigid+bending-common": " (rigid+bending, common)",
         "rigid-local": " (rigid, local)", "rigid+static-local": " (rigid+static, local)",
         "rigid+bending-common-local": " (rigid+bending, common, local)"}
LOCAL = {"rigid-local": None, "rigid+static-local": ("static", "own"),
         "rigid+bending-common-local": ("bending", "common")}
LOCAL_RINGS = 3
LOCAL_PATTERN = "radius"     # or "projection"


def _local_patterns(Sm, Ss, Am, As):
    if LOCAL_PATTERN == "radius":
        return radius_patterns(Sm, Ss, LOCAL_RINGS, Am, As)
    return projection_patterns(Sm, Ss.x[As], master_adjacency(Sm, Am), LOCAL_RINGS, Am)
LEVELS = (None, "rigid", "affine", "rigid+static", "affine+static", "rigid+common", "affine+common",
          "rigid+bending", "rigid+bending-common",
          "rigid-local", "rigid+static-local", "rigid+bending-common-local")
# two-sided levels: (row level, static integration, row target)
TWO_SIDED = {"rigid+static": ("rigid", "own", "nodes"), "affine+static": ("affine", "own", "nodes"),
             "rigid+common": ("rigid", "common", "projected"),
             "affine+common": ("affine", "common", "projected")}
_TIE_CACHE = {}


def tie(method, S1, S2, a1, a2, master, corrected):
    """Interface operators for a method. Returns (Pi, Q) at DOF level,
    Pi mapping master -> slave active interface DOFs (memoized)."""
    level = _level(corrected)
    key = (method, id(S1), id(S2), master, level)
    if key in _TIE_CACHE:
        return _TIE_CACHE[key]
    (Ss, Sm, As, Am) = (S2, S1, a2, a1) if master == "1" else (S1, S2, a1, a2)

    def fix(P):
        if not level:
            return P
        if level in LOCAL:
            pats = _local_patterns(Sm, Ss, Am, As)
            if LOCAL[level] is None:
                return local_kinematic_correction(P, Sm.x[Am], Ss.x[As], pats, "rigid")
            cols, st = LOCAL[level]
            return local_two_sided(P, Sm, Ss, pats, cols, st, Am, As)
        if level in ("rigid+bending", "rigid+bending-common"):
            return bending_correction(P, Sm, Ss, Am, As,
                                      static="common" if level.endswith("common") else "own")
        if level in TWO_SIDED:
            lv, st, tg = TWO_SIDED[level]
            return patch_correction(P, Sm, Ss, lv, Am, As, static=st, target=tg)
        return kinematic_correction(P, Sm.x[Am], Ss.x[As], level)

    if method in SCRATCH:
        Pi = constrained_mortar(Ss, Sm, level or "rigid", SCRATCH[method], Am, As,
                                columns="lumped" if method == "CM-lumped" else "consistent")
        _TIE_CACHE[key] = (Pi, None)
        return Pi, None
    Pi = expand(restrict(node_operator(method, Ss, Sm), As, Am))
    Q = None
    if method in ("Internodes", "Internodes-Lagrange"):
        pi_ms = rbf(Sm, Ss) if method == "Internodes" else esf(Sm, Ss)
        Q = fix(expand(internodes_q(pi_ms, Sm, Ss)[np.ix_(Am, As)]).T).T
        if level in TWO_SIDED or (level or "").startswith("rigid+bending") or level in LOCAL:   # kinematic rows on Pi as well
            if level in LOCAL:
                pats = _local_patterns(Sm, Ss, Am, As)
                Pi = local_kinematic_correction(Pi, Sm.x[Am], Ss.x[As], pats, "rigid")
            else:
                Pi = kinematic_correction(Pi, Sm.x[Am], Ss.x[As], level.split("+")[0].split("-")[0])
    else:
        Pi = fix(Pi)
    _TIE_CACHE[key] = (Pi, Q)
    return Pi, Q


def _free_column(cfg, n, f_up_fn, f_lo_fn, method, master, corrected):
    m_up, K_up, S1 = domain(cfg, "upper", cfg.n_upper)
    m_lo, K_lo, S2 = domain(cfg, "lower", n)
    tol = 0.25 * min(S1.element_size(), S2.element_size())
    a1, a2 = other_tol(S1, S2, tol), other_tol(S2, S1, tol)
    nx = m_lo.shape[0]
    A, B, C = 0, nx, (nx + 1) * nx          # bottom corners (-a,-a), (a,-a), (-a,a)
    fixed = [3 * A, 3 * A + 1, 3 * A + 2, 3 * B + 1, 3 * B + 2, 3 * C + 2]
    up = Subdomain(K_up, f_up_fn(m_up), S1.global_nodes[a1])
    lo = Subdomain(K_lo, f_lo_fn(m_lo), S2.global_nodes[a2], fixed)
    Pi, Q = tie(method, S1, S2, a1, a2, master, corrected)
    (Mm, Ms) = (up, lo) if master == "1" else (lo, up)
    u_m, u_s = solve_tied(Mm, Ms, Pi, Q)
    u_up, u_lo = (u_m, u_s) if master == "1" else (u_s, u_m)
    return m_up, m_lo, u_up, u_lo


def bending_patch_test(method, n, master="2", corrected=None, cfg=CONFIG1, kappa=30.25):
    """Pure bending sigma_zz = kappa * x / a (self-equilibrated, linear) on the
    free column.  Hex8 cannot represent it exactly, so the upper-domain Gauss
    point stresses are compared with the conforming tie (lower mesh n_ref).
    Returns (max, mean) von Mises error in % of kappa."""
    a = cfg.half_width_upper

    def sig(x):
        out = np.zeros((len(x), 3, 3)); out[:, 2, 2] = kappa * x[:, 0] / a
        return out

    fu = lambda m: fem.stress_load(m, m.face("zmax"), sig, +1.0)
    fl = lambda m: fem.stress_load(m, m.face("zmin"), sig, -1.0)
    m_up, _, u_up, _ = _free_column(cfg, n, fu, fl, method, master, corrected)
    vm = fem.von_mises(fem.gauss_stresses(m_up, u_up, cfg.E, cfg.nu))
    key = ("bend-ref", cfg, kappa)
    if key not in _TIE_CACHE:
        m_r, _, u_r, _ = _free_column(cfg, cfg.n_ref, fu, fl, "ESF", "1", None)
        _TIE_CACHE[key] = fem.von_mises(fem.gauss_stresses(m_r, u_r, cfg.E, cfg.nu))
    e = 100 * np.abs(vm - _TIE_CACHE[key]) / kappa
    return e.max(), e.mean()


def patch_test(method, n, master="2", corrected=None, cfg=CONFIG1, sigma_zz=30.25):
    """Constant stress patch test: uniaxial sigma_zz on the free column
    (3-2-1 supports). Returns max relative stress error (%) over all Gauss
    points of both subdomains."""
    m_up, K_up, S1 = domain(cfg, "upper", cfg.n_upper)
    m_lo, K_lo, S2 = domain(cfg, "lower", n)
    tol = 0.25 * min(S1.element_size(), S2.element_size())
    a1, a2 = other_tol(S1, S2, tol), other_tol(S2, S1, tol)
    sig = np.zeros((3, 3)); sig[2, 2] = sigma_zz
    f_up = fem.stress_load(m_up, m_up.face("zmax"), sig, +1.0)
    f_lo = fem.stress_load(m_lo, m_lo.face("zmin"), sig, -1.0)
    nx = m_lo.shape[0]
    A, B, C = 0, nx, (nx + 1) * nx          # bottom corners (-a,-a), (a,-a), (-a,a)
    fixed = [3 * A, 3 * A + 1, 3 * A + 2, 3 * B + 1, 3 * B + 2, 3 * C + 2]
    up = Subdomain(K_up, f_up, S1.global_nodes[a1])
    lo = Subdomain(K_lo, f_lo, S2.global_nodes[a2], fixed)
    Pi, Q = tie(method, S1, S2, a1, a2, master, corrected)
    (Mm, Ms) = (up, lo) if master == "1" else (lo, up)
    u_m, u_s = solve_tied(Mm, Ms, Pi, Q)
    u_up, u_lo = (u_m, u_s) if master == "1" else (u_s, u_m)
    s = np.vstack([fem.gauss_stresses(m_up, u_up, cfg.E, cfg.nu),
                   fem.gauss_stresses(m_lo, u_lo, cfg.E, cfg.nu)])
    ref = np.array([0, 0, sigma_zz, 0, 0, 0.0])
    return 100 * np.abs(s - ref).max() / sigma_zz


def run(method, n, master="1", load="pure traction", corrected=False, cfg=CONFIG1):
    """Solve one case. ``corrected``: False, True/'rigid' or 'affine'.
    Returns (dict of results, upper displacement, Γ1 u)."""
    m_up, K_up, S1 = domain(cfg, "upper", cfg.n_upper)
    m_lo, K_lo, S2 = domain(cfg, "lower", n)
    tol = 0.25 * min(S1.element_size(), S2.element_size())
    a1 = other_tol(S1, S2, tol)
    a2 = other_tol(S2, S1, tol)
    f_up = fem.traction_load(m_up, m_up.face("zmax"), LOADS[load])
    bottom = m_lo.face_nodes("zmin")
    fixed = (3 * bottom[:, None] + np.arange(3)).ravel()
    up = Subdomain(K_up, f_up, S1.global_nodes[a1])
    lo = Subdomain(K_lo, np.zeros(m_lo.ndof), S2.global_nodes[a2], fixed)

    t0 = time.perf_counter()
    (Ms, Mm) = (lo, up) if master == "1" else (up, lo)
    Pi, Q = tie(method, S1, S2, a1, a2, master, corrected)
    t_op = time.perf_counter() - t0
    u_m, u_s = solve_tied(Mm, Ms, Pi, Q)
    t_tot = time.perf_counter() - t0
    u_up, u_lo = (u_m, u_s) if master == "1" else (u_s, u_m)

    r1, r2 = interface_residual(up, u_up), interface_residual(lo, u_lo)
    g1, g2 = u_up[up.iface_dofs], u_lo[lo.iface_dofs]
    if master == "1":
        pi21, pi12 = Pi, expand(restrict(node_operator(method, S1, S2), a1, a2))
    else:
        pi12, pi21 = Pi, expand(restrict(node_operator(method, S2, S1), a2, a1))
    res = dict(
        config=cfg.name, method=method + (f" ({_level(corrected) or 'rigid'})" if method in SCRATCH else LABEL[_level(corrected)]), n=n,
        master=master, load=load,
        E_R=metrics.resultant_error(r1, r2),
        E_M=metrics.moment_error(r1, S1.x[a1], r2, S2.x[a2]),
        E_c=metrics.compliance_error(r1, g1, r2, g2),
        E_d=metrics.displacement_gap(g1, g2, pi12, pi21),
        t_operator=t_op, t_total=t_tot,
    )
    gfull = u_up[(3 * S1.global_nodes[:, None] + np.arange(3)).ravel()]
    return res, u_up, gfull


def other_tol(S, other, tol):
    """Boolean mask of the nodes of S whose projection on ``other`` is within tol."""
    return other.project(S.x)[2] <= tol


def restrict(P, act_rows, act_cols):
    """Eliminate nodes outside the interface intersection and restore eq. (22)."""
    P = P[np.ix_(act_rows, act_cols)]
    return P / P.sum(axis=1, keepdims=True)


@lru_cache(maxsize=None)
def reference(load, cfg=CONFIG1):
    """Conforming solution (lower mesh n_ref, coincident interface nodes)."""
    _, u_up, g1 = run("ESF", cfg.n_ref, "1", load, cfg=cfg)
    m_up = domain(cfg, "upper", cfg.n_upper)[0]
    vm = fem.von_mises(fem.gauss_stresses(m_up, u_up, cfg.E, cfg.nu))
    return g1, vm


def benchmark(ns=None, methods=METHODS, masters=("1", "2"),
              loads=tuple(LOADS), cfg=CONFIG1, corrections=LEVELS):
    ns = cfg.n_values if ns is None else ns
    rows = []
    m_up = domain(cfg, "upper", cfg.n_upper)[0]
    for load in loads:
        g_ref, vm_ref = reference(load, cfg)
        for n in ns:
            for master in masters:
                for method in methods:
                    for corr in (SCRATCH_LEVELS if method in SCRATCH else corrections):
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


def summary(rows):  # noqa: D401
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
    p.add_argument("--config", choices=["1", "2"], default="1")
    p.add_argument("--n", type=int, nargs="+", help="lower mesh sizes (default: config values)")
    p.add_argument("--methods", nargs="+", default=list(METHODS) + list(SCRATCH),
                   choices=list(METHODS) + list(SCRATCH))
    p.add_argument("--masters", nargs="+", default=["1", "2"], choices=["1", "2"])
    p.add_argument("--loads", nargs="+", default=list(LOADS), choices=list(LOADS))
    p.add_argument("--corrections", nargs="+", default=["none", "rigid", "affine", "rigid+static", "affine+static", "rigid+common", "affine+common", "rigid+bending", "rigid+bending-common", "rigid-local", "rigid+static-local", "rigid+bending-common-local"],
                   choices=["none", "rigid", "affine", "rigid+static", "affine+static", "rigid+common", "affine+common", "rigid+bending", "rigid+bending-common", "rigid-local", "rigid+static-local", "rigid+bending-common-local"])
    p.add_argument("--flat", action="store_true", help="flat interface instead of spherical")
    p.add_argument("--csv", help="write all results to this CSV file")
    a = p.parse_args(argv)
    from dataclasses import replace
    cfg = CONFIGS[a.config]
    if a.flat:
        cfg = replace(cfg, radius=float("inf"))
    corr = tuple(None if c == "none" else c for c in a.corrections)
    rows = benchmark(a.n, a.methods, a.masters, a.loads, cfg, corr)
    print(format_table(rows)); print(); print(summary(rows))
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
