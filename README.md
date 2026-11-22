# ncmproj

A Python reproduction of

> S. Coniglio, C. Gogu, J. Morlier, *Weighted Average Continuity Approach and Moment
> Correction: new strategies for non-consistent mesh projection in structural mechanics*,
> Archives of Computational Methods in Engineering (2018). doi:10.1007/s11831-018-9285-0 ·
> [hal-01881073](https://hal.science/hal-01881073)

Two finite element subdomains Ω1 and Ω2 are tied along an interface whose meshes do not
match (Γ1ʰ ≠ Γ2ʰ). Slave interface DOFs are written in terms of master DOFs,
`u_Γ2 = Π21 u_Γ1` (eq. 18). The library builds Π21 with the methods reviewed and
proposed in the paper, solves the coupled problem, and evaluates the paper's error measures.

## What is implemented

| Paper | Module / function |
|---|---|
| RBF / RL-RBF interpolation, Wendland C2 (eq. 24–30) | `operators.rbf` |
| Element Shape Function projection (eq. 31–35) | `operators.esf`, `Surface.project` |
| Weighted Residual / Mortar, `Π21 = M2⁻¹ M21` (eq. 36–41) | `operators.wrm`, `operators.mortar_mass` |
| Internodes, `Q12 = M1 Π12 M2⁻¹` (eq. 55–61) | `operators.internodes_q` |
| **WACA**, `Π*21 = M2⁻¹ S2 Π21 S1⁻¹ M1` (eq. 62–69) | `operators.waca` |
| **A priori moment correction** (eq. 70–77) | `moment_correction.moment_correction` |
| Reduced systems (eq. 23, 61, 69) | `coupling.solve_tied` |
| Error measures E_R, E_M, E_c, E_d, E_U, E_S, E_σ (eq. 78–83) | `metrics` |
| Hex8 linear elasticity, configuration (1) benchmark (section 4) | `fem`, `benchmark` |

The moment correction works one line at a time. For each slave DOF `k2`, the line of Π21
is replaced by the closest line (in the least-squares sense) that satisfies the resultant
condition (eq. 22) and the moment balance about the slave node (eq. 73):
`s = Π_k2 + A_k2ᵀ (A_k2 A_k2ᵀ)⁻¹ (b − A_k2 Π_k2)`. It applies to any elimination operator.
For Internodes it is applied to the columns of Q12, as the paper prescribes.

## Usage

```python
import numpy as np
from ncmproj import Surface, rbf, waca, expand, moment_correction, Subdomain, solve_tied

S1 = Surface(nodes1, quads1)            # master interface Γ1 (quad4 faces)
S2 = Surface(nodes2, quads2)            # slave interface Γ2
Pi = expand(waca(rbf(S2, S1), S2, S1))  # WACA built on RL-RBF, DOF level
Pi = moment_correction(Pi, S1.x, S2.x)  # corrected WACA
u1, u2 = solve_tied(Subdomain(K1, f1, S1.global_nodes, fixed1),
                    Subdomain(K2, f2, S2.global_nodes, fixed2), Pi)
```

## Benchmark (configuration 1)

```bash
pip install -e .[test]
pytest
python -m ncmproj.benchmark --csv results/results_config1.csv
```

The upper domain is a 10×10×10 hex8 mesh and is never changed. The lower domain is
n×n×20 with n = 4…9. The interface is a spherical cap, the bottom face is clamped, and the
top face carries a 30.25 MPa traction (pure traction, or bending-traction). Both master
choices are run, with and without the correction. The reference solution is the conforming
mesh (n = 10). Full results are in `results/`. Medians over n and master choice
(errors in %):

| bending-traction | E_R | E_M | E_c | E_U | E_S | E_σ |
|---|---|---|---|---|---|---|
| RL-RBF | 3e-12 | 0.16 | 2e-12 | 0.57 | 2.94 | 81 |
| RL-RBF corrected | 5e-12 | 2e-12 | 2e-12 | 0.37 | 0.61 | 12.8 |
| WRM/Mortar | 4e-09 | 0.09 | 2e-12 | 0.58 | 0.10 | 2.1 |
| WRM/Mortar corrected | 4e-12 | 4e-12 | 4e-12 | 0.35 | 0.10 | 1.8 |
| Internodes | 1.72 | 2.04 | 2.02 | 2.88 | 1.31 | 33.8 |
| Internodes corrected | 5e-12 | 3e-12 | 0.20 | 0.48 | 1.33 | 34.0 |
| WACA | 4e-12 | 0.99 | 2e-12 | 1.72 | 4.86 | 87.5 |
| **WACA corrected** | 6e-12 | 4e-12 | 3e-12 | 0.35 | 0.35 | 9.5 |

These results reproduce the paper's conclusions:
- The elimination methods (RL-RBF, WRM, WACA) conserve the resultant force and the
  interface work, and Internodes does not.
- No method conserves moments a priori.
- The correction enforces moment balance exactly and greatly improves displacement and
  stress accuracy.
- WRM/Mortar is the most accurate but the most expensive. Corrected WACA is the best of
  the cheap methods on stresses.

## Differences from the paper

- **Geometry and material.** The paper gives no dimensions or material, so these are
  assumed: a 10×10 mm section, a 20 mm lower and 10 mm upper height, an interface sphere
  radius of 15 mm, E = 210 GPa and ν = 0.3. The top and bottom ends are flat, not
  spherical. Absolute error levels therefore differ from the paper's figures.
- **Configuration (2)** is not reproduced. This is the one with different interface
  boundaries and removal of the unconnected nodes.
- **M21 quadrature.** M21 is integrated with Gauss points on a sub-grid of each slave quad,
  each projected onto the master surface. The paper instead clips the intersection polygons
  (Gander et al.). The sub-grid version converges to the same result as `nsub` grows, and
  the remaining E_R of WRM (~1e-9 %) comes from this quadrature.
- **RL-RBF radius.** The support radius defaults to 3× the mean master edge length.
- **E_M with pure traction.** Under pure traction the interface moment about the origin is
  zero by symmetry. The E_M ratio in eq. 78 is then round-off divided by round-off, so it
  is only meaningful for the bending-traction case.
- **E_d** uses the method's own operator in the reverse direction for Π12.
