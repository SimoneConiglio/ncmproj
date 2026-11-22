"""Dynamic benchmark: free vibration of the two tied blocks of
configuration (1) (or 2), unconstrained, with an initial velocity made of a
rigid motion plus a constant strain-rate field.

For every method and correction level it reports

* ``Ek_rigid``, ``Ek_affine``: a priori kinetic energy error (%) of the tied
  model for a rigid / affine initial velocity field;
* ``dE``, ``dP``, ``dH``: maximum drift (%) of total energy, linear and
  angular momentum during the Newmark integration.

Run ``python -m ncmproj.dynamic_benchmark --help``.
"""
import argparse

import numpy as np

from . import fem
from .benchmark import CONFIGS, METHODS, LABEL, _domain, other_tol, tie
from .coupling import Subdomain, tie_operators, block_diag2
from .dynamics import kinetic_energy_error, run_dynamic, velocity_field

RHO = 7.85e-9  # t/mm^3 (steel, consistent with mm, MPa, s)


def dynamic_case(method, n, master, level, cfg, t_end, nsteps, rho=RHO):
    m_up, K_up, S1 = _domain(cfg, "upper", cfg.n_upper)
    m_lo, K_lo, S2 = _domain(cfg, "lower", n)
    tol = 0.25 * min(S1.element_size(), S2.element_size())
    a1, a2 = other_tol(S1, S2, tol), other_tol(S2, S1, tol)
    up = Subdomain(K_up, np.zeros(m_up.ndof), S1.global_nodes[a1])
    lo = Subdomain(K_lo, np.zeros(m_lo.ndof), S2.global_nodes[a2])
    M_up, M_lo = fem.assemble_mass(m_up, rho), fem.assemble_mass(m_lo, rho)
    Pi, Q = tie(method, S1, S2, a1, a2, master, level)
    if master == "1":
        mm, ms, Mm, Ms, Xm, Xs = up, lo, M_up, M_lo, m_up.nodes, m_lo.nodes
    else:
        mm, ms, Mm, Ms, Xm, Xs = lo, up, M_lo, M_up, m_lo.nodes, m_up.nodes

    c = np.vstack([Xm, Xs]).mean(axis=0)
    w = np.array([20.0, -35.0, 50.0])                           # rad/s
    G = 40.0 * np.array([[1.0, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.8]])  # 1/s
    rigid = lambda X: velocity_field(X - c, omega=w, t=(100.0, -50.0, 80.0))
    affine = lambda X: rigid(X) + velocity_field(X - c, G=G)

    T, _, indep = tie_operators(mm, ms, Pi, Q)
    M, X = block_diag2(Mm, Ms), np.vstack([Xm, Xs])
    out = dict(method=method + LABEL[level], n=n, master=master,
               Ek_rigid=100 * kinetic_energy_error(M, T, indep, X, rigid),
               Ek_affine=100 * kinetic_energy_error(M, T, indep, X, affine))
    r = run_dynamic(mm, ms, Mm, Ms, Xm, Xs, Pi, Q, v_init=affine, t_end=t_end, nsteps=nsteps)
    out.update(dE=r["dE"], dP=r["dP"], dH=r["dH"])
    return out


COLS = ("Ek_rigid", "Ek_affine", "dE", "dP", "dH")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=["1", "2"], default="1")
    p.add_argument("--n", type=int, nargs="+", default=[5])
    p.add_argument("--masters", nargs="+", default=["2", "1"], choices=["1", "2"])
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--t-end", type=float, default=2e-4, help="s")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--csv")
    a = p.parse_args(argv)
    cfg = CONFIGS[a.config]
    rows = []
    head = f"{'n':>2s} {'M':>1s} {'method':28s}" + "".join(f"{c:>11s}" for c in COLS)
    print(head); print("-" * len(head))
    for n in a.n:
        for master in a.masters:
            for method in a.methods:
                for level in (None, "rigid", "affine"):
                    r = dynamic_case(method, n, master, level, cfg, a.t_end, a.steps)
                    rows.append(r)
                    print(f"{n:2d} {master:>1s} {r['method']:28s}" + "".join(f"{r[c]:11.2e}" for c in COLS), flush=True)
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
