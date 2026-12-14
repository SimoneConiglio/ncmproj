"""Audit the MPC cards of a deck independently of the operator that wrote them.

Each MPC equation ties one slave component to master components:
``u_(j,d) = sum_k w_k u_(i_k, e_k)`` with ``w_k = -A_k / A_dep``. The equation transfers
rigid motions exactly when, for the slave grid y_j and master grids x_i,

* translations: ``sum_{k: e_k = e} w_k = delta_de`` (the force resultant), and
* rotations: ``sum_k w_k ((x_ik - y_j) x e_ek)_m = 0`` (the moment about y_j);

rotational components (4-6) are tied by the node operator and only their resultant is
checked. Components are taken in the basic system (grids without a CD system),

the conditions the moment correction imposes. Only the deck is read: GRID coordinates
(resolved to the basic system) and MPC cards.

    python examples/audit_mpc.py model_mpc.bdf
"""
import sys

import numpy as np

import ncmproj as ncm


def audit(path):
    model = ncm.read_deck(path)
    rows = []
    for sid, equations in model.mpcs.items():
        for eq in equations:
            (gj, d, a_dep), terms = eq[0], eq[1:]
            y = np.asarray(model.grids[gj])
            force, moment = np.zeros(3), np.zeros(3)
            rotational = d > 3                   # rotations: the node operator, resultant only
            for gi, e, a in terms:
                w = -a / a_dep
                if (e > 3) != rotational:
                    raise ValueError(f"MPC SID {sid}, grid {gj}: translations and rotations mixed")
                e0 = e - 4 if rotational else e - 1
                force[e0] += w
                if not rotational:
                    lever = np.asarray(model.grids[gi]) - y
                    moment += w * np.cross(lever, np.eye(3)[e0])
            force[(d - 4) if rotational else (d - 1)] -= 1.0
            rows.append((sid, gj, d, np.abs(force).max(), np.abs(moment).max()))
    return rows


def main(path):
    rows = audit(path)
    if not rows:
        print("no MPC equations found")
        return
    f = max(r[3] for r in rows)
    m = max(r[4] for r in rows)
    sids = sorted({r[0] for r in rows})
    print(f"{len(rows)} MPC equations in SID {sids}")
    print(f"max resultant error  {f:.2e}")
    print(f"max moment error     {m:.2e}  (length units)")
    worst = max(rows, key=lambda r: r[4])
    print(f"worst moment: SID {worst[0]}, slave grid {worst[1]}, component {worst[2]}")


if __name__ == "__main__":
    main(sys.argv[1])
