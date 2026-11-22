# ncmproj — projection between non-conforming meshes

A Python library for moving loads (and displacements) between meshes that do not
match, for example a fine CFD/aero surface and a coarse structural FE mesh. It has two strategies:

| Strategy | Module | Keeps resultant force | Keeps moment | Continuous |
|---|---|---|---|---|
| **Weighted Average Continuity Approach (WACA)** | `ncmproj.waca` | exactly | no (small error) | yes |
| **Moment Correction New (MCN)**: WACA plus a self-equilibrated correction | `ncmproj.moment_correction` | exactly | exactly | yes |
| Nearest-element shape-function projection (baseline) | `ncmproj.element` | exactly | only for points on the surface | no |

## Method

**WACA.** Each source point `s` is linked to its `k` nearest structural nodes. The weights are
`w_sj = φ(d_sj/R_s) / Σ φ`. The kernel `φ` is Wendland C2 and `R_s` is the distance to the
(k+1)-th nearest node. A node therefore always enters or leaves the stencil with zero
weight, so the operator changes continuously with the source position. The weights form
`H`, giving `u_s = H u_t` for displacements and `F_t = Hᵀ F_s` for loads. This conserves
virtual work, and the force is kept because the weights sum to 1.

**MCN.** The WACA forces produce a spurious moment `m_s = (Σ w_j r_j) × F_s` about each
source point. MCN adds nodal forces `Δf` that solve

    min Σ |Δf_j|²/w_j   s.t.  Σ Δf_j = 0,   Σ r_j × Δf_j = −m_s

The closed-form solution is `Δf = W Cᵀ (C W Cᵀ)⁺ b`, evaluated in batches. Some moment
components cannot be made from nodal forces, such as drilling about the normal of a
planar stencil. With `nodal_moments=True`, that remaining part is returned as nodal
moments for shell or beam DOFs. `mode="global"` instead applies a single correction to
the total moment about a reference point.

## Usage

```python
from ncmproj import MomentCorrectionNew, transfer_report
op = MomentCorrectionNew(struct_nodes, mode="local", k=6, nodal_moments=True)
F_nodes, M_nodes = op.transfer_loads(aero_points, aero_forces)
print(transfer_report(aero_points, aero_forces, struct_nodes, F_nodes))
```

```bash
pip install -e .[test] && pytest && python examples/wing_plate_demo.py
```

Example output (aero panels offset from the structural plate):

```
method                       |dF|/|F|     |dM|/|M|
WACA                        8.520e-16    5.148e-03
WACA + MCN (local)          5.690e-16    3.249e-15
WACA + MCN (global)         2.840e-16    3.664e-15
Element projection          5.671e-16    5.425e-04
```
