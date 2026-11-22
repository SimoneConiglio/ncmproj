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
| Extension: affine (kinematic patch test) correction, dynamics | `moment_correction.kinematic_correction`, `dynamics`, `dynamic_benchmark` |
| Reduced systems (eq. 23, 61, 69) | `coupling.solve_tied` |
| Error measures E_R, E_M, E_c, E_d, E_U, E_S, E_σ (eq. 78–83) | `metrics` |
| Hex8 linear elasticity, configurations (1) and (2) (section 4) | `fem`, `benchmark` |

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

## Benchmarks (configurations 1 and 2)

```bash
pip install -e .[test]
pytest
python -m ncmproj.benchmark --config 1 --csv results/results_config1.csv
python -m ncmproj.benchmark --config 2 --csv results/results_config2.csv
```

As in the paper, each mesh is built by translating a constant-curvature spherical cap,
`δ(x,y) = √(R² − x² − y²) − R`, along z. Every layer of nodes therefore lies on the same
sphere shifted in z, including the interface and both spherical ends. Each mesh's own facets
approximate the sphere, so Γ1ʰ ≠ Γ2ʰ (geometric inconsistency, Fig. 6). The bottom face
is clamped. The top face carries a 30.25 MPa traction along z ("pure traction") or along
z and x ("bending-traction"). Both master choices are run, with and without the correction.

| | Upper Ω1 (fixed) | Lower Ω2 (varied) | Reference |
|---|---|---|---|
| Config. (1), column | 10×10 mm, 10×10×10 elements | 10×10 mm, n×n×20, n = 4…9 | n = 10 |
| Config. (2), wide base | 10×10 mm, 10×10×10 elements | 20×20×10 mm, m×m×5, m = 8, 12, 16 | m = 20 |

In configuration (2) the two interface surfaces have different boundaries. As the paper
describes on p. 23, nodes outside the intersection are eliminated from the tie, and the
outer part of the lower top face stays free. Full results and medians per load case are
in `results/`.

**Bending-traction, medians over mesh size and master choice (errors in %)**

| Method | (1) E_M | (1) E_U | (1) E_S | (1) E_σ | (2) E_M | (2) E_U | (2) E_S | (2) E_σ |
|---|---|---|---|---|---|---|---|---|
| RL-RBF | 0.14 | 0.46 | 3.32 | 79 | 0.22 | 1.91 | 1.32 | 27 |
| RL-RBF corrected | 6e-12 | 0.20 | 0.61 | 12 | 2e-13 | 2.77 | 1.92 | 32 |
| WRM/Mortar | 0.04 | 0.30 | 0.08 | 1.6 | 0.08 | 2.00 | 1.11 | 29 |
| WRM/Mortar corrected | 5e-12 | 0.17 | 0.08 | 1.5 | 2e-13 | 1.92 | 1.11 | 28 |
| Internodes | 1.49 | 1.38 | 1.51 | 34 | 4.26 | 6.77 | 2.07 | 45 |
| Internodes corrected | 2e-12 | 0.33 | 1.52 | 34 | 2e-13 | 2.99 | 1.95 | 39 |
| WACA | 0.91 | 1.40 | 5.58 | 95 | 1.61 | 2.70 | 1.13 | 24 |
| **WACA corrected** | 5e-12 | 0.18 | 0.41 | 8.6 | 2e-13 | 1.62 | 0.78 | 20 |

In every case the resultant error E_R stays below 1e-11 % for the elimination methods and
reaches 1–8 % for uncorrected Internodes. These results reproduce the paper's conclusions:
- The elimination methods (RL-RBF, WRM, WACA) conserve the resultant force and the
  interface work, and Internodes does not.
- No method conserves moments a priori.
- The correction enforces moment balance exactly and in most cases improves
  displacement and stress accuracy.
- WRM/Mortar is the most accurate in configuration (1), but at about twice the cost.
  Corrected WACA is the best cheap method, and it has the lowest median stress errors in
  configuration (2).

In configuration (2) the errors against the m = 20 reference include the lower plate's own
discretisation error. For example, even a conforming-node ESF tie gives E_U = 39 %, 10 %
and 1.6 % for m = 8, 12 and 16. The paper notes this limitation of E_U, E_S and E_σ.

**Lower meshes not aligned with the Γ1 boundary.** With m not a multiple of 4, the lower
elements straddle the edge of the upper footprint. Eliminating the nodes outside the
intersection then leaves a rim of Γ1 untied, and errors grow by an order of magnitude
(`results/*config2_unaligned*`, m = 10 and 14). For this reason m = 8, 12, 16 is the default.
Run any m with `--n`.

## Extension: dynamics and a priori conservation of kinetic energy

The paper's conclusion leaves dynamics as future work. This section answers that
perspective. In free vibration the tied system is `LᵀMT q̈ + LᵀKT q = 0` with `u = T q`;
for elimination methods `L = T`, and for Internodes the slave block of `L` is `Qᵀ`.

- **Total energy.** Every elimination operator conserves it, with or without
  correction. Π is constant in time, so `v_Γ2 = Π v_Γ1`, and eq. (21) gives zero
  interface power. Internodes does not conserve it, because `Q12 ≠ Π21ᵀ`.
- **Rigid motions.** Π transmits every rigid velocity `t + ω×x` exactly if and only if
  eq. (22) and eq. (73) hold. **The a priori moment correction is therefore the same as
  a priori conservation of linear and angular momentum, and of rigid-body kinetic
  energy.**
- **Affine motions (new).** Asking that every affine field `t + G x` pass through
  exactly gives 12 conditions per line of Π. The extra conditions are
  `Σᵢ Π_{k2,(i,d1)} (xᵢ − x_j)_m = 0`, i.e. constant strain rates; this is a kinematic
  patch test. They are enforced with the same closed form as eq. (77), via
  `kinematic_correction(Pi, x_master, x_slave, level="affine")`. The rigid conditions
  are a subset, so moment balance still holds.

```bash
python -m ncmproj.dynamic_benchmark --n 5 --csv results/dynamic_config1.csv
```

The benchmark uses the configuration (1) blocks, unconstrained (free-free), with an
initial velocity made of a rigid motion plus a constant strain rate. It integrates
400 trapezoidal Newmark steps over 0.2 ms. The table shows the coarse lower interface
as master (n = 5); all values are in %.

| Method | Ek rigid | Ek affine | energy drift | momentum drift | angular mom. drift |
|---|---|---|---|---|---|
| RL-RBF | 7.5e-3 | 6.6e-3 | 1e-9 | 1e-9 | **144** |
| RL-RBF, rigid corr. | 0 | 1.6e-3 | 2e-9 | 1e-9 | 1e-9 |
| RL-RBF, affine corr. | 0 | **0** | 2e-9 | 1e-9 | 8e-10 |
| WRM/Mortar | 2.8e-4 | 6.8e-4 | 2e-9 | 1e-9 | **11** |
| WRM/Mortar, rigid corr. | 0 | 2.5e-4 | 2e-9 | 1e-9 | 4e-10 |
| WRM/Mortar, affine corr. | 0 | **0** | 2e-9 | 1e-9 | 1e-9 |
| Internodes | 7.5e-3 | 6.6e-3 | **unstable** | 2e4 | 1e13 |
| Internodes, rigid corr. (Q) | 7.5e-3 | 6.6e-3 | **290** | 1e-9 | 9e-10 |
| WACA | 2.7e-2 | 2.5e-2 | 9e-10 | 5e-10 | **220** |
| WACA, rigid corr. | 0 | 6.2e-3 | 1e-9 | 1e-9 | 3e-10 |
| WACA, affine corr. | 0 | **0** | 2e-9 | 8e-10 | 2e-10 |

"Ek rigid" and "Ek affine" are the a priori kinetic energy errors of the tied model for
a rigid and an affine velocity field.

In statics the affine level gives stresses similar to the rigid correction (see the
`(affine corr.)` rows in `results/summary_config*.txt`). Its benefit is kinematic: exact
kinetic energy and inertia for every constant-strain-rate motion of the interface.

## Differences from the paper

- **Geometry and material.** The paper gives no dimensions or material, so these are
  assumed: the dimensions in the table above, a sphere radius R = 25 mm, E = 210 GPa and
  ν = 0.3. Absolute error levels therefore differ from the paper's figures.
- **Node elimination.** In configuration (2), interface nodes count as inside the
  intersection when their projection onto the other surface is within 0.25× the smallest
  element size. The eliminated rows and columns are removed from Π, and its rows are
  rescaled so that eq. (22) still holds.
- **M21 quadrature.** M21 is integrated with Gauss points on a sub-grid of each slave quad,
  each projected onto the master surface. The paper instead clips the intersection polygons
  (Gander et al.). The sub-grid version converges to the same result as `nsub` grows, and
  the remaining E_R of WRM (~1e-9 %) comes from this quadrature.
- **RL-RBF radius.** The support radius defaults to 3× the mean master edge length.
- **E_M with pure traction.** Under pure traction the interface moment about the origin is
  zero by symmetry. The E_M ratio in eq. 78 is then round-off divided by round-off, so it
  is only meaningful for the bending-traction case.
- **E_d** uses the method's own operator in the reverse direction for Π12.
