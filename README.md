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

## Python API (v0.4)

```bash
pip install -e .          # builds the optional C++/OpenMP backend if a compiler is available
```

```python
import ncmproj as ncm

op = ncm.connect(master, slave)                          # WACA + local moment correction for 2D-2D
op = ncm.connect(plate, ncm.line(beam_xyz))              # beam on shell (1D-2D), node-to-surface (0D-2D), ...
op.check(); op.interpolate(u_m); op.transfer(f_s)

model = ncm.read_deck("model.bdf")
op = ncm.connect(model.surface(pids=[1]), model.surface(pids=[2]), correction="rigid+static")
ncm.write_mpc(op, "glue.bdf", sid=100)
ncm.replace_bconect("in.bdf", "out.bdf")                 # MSC Nastran glued contact -> MPC
ncm.replace_tie("in.fem", "out.fem")                     # OptiStruct TIE -> MPC

D = op.derivative(); D.jvp(dx_slave, dx_master); D.vjp(G); D.linear_operator(u_m)
```

The library covers:
- **Connections:** 0D, 1D, 2D and 3D interfaces (node-to-surface, beam-on-shell,
  shell-edge-on-shell-edge, beam-into-solid).
- **Design:** pluggable strategies (Strategy pattern + registry) and composable
  corrections (Decorator / Pipeline).
- **Solver decks:** Nastran/OptiStruct reading and MPC/RBE3 writing.
- **Speed:** a C++/OpenMP backend.
- **Optimisation:** matrix-free derivatives with respect to node positions.

Full guide: [`docs/user_guide.md`](docs/user_guide.md). Examples: `examples/`.

## What is implemented

The paper reproduction is in `ncmproj.paper` (the paths below are relative to `ncmproj`);
the object-oriented API (section "Python API") shares its numerical kernels through
`ncmproj.kernels`.

| Paper | Module / function |
|---|---|
| RBF / RL-RBF interpolation, Wendland C2 (eq. 24–30) | `paper.operators.rbf` |
| Element Shape Function projection (eq. 31–35) | `paper.operators.esf`, `Surface.project` |
| Weighted Residual / Mortar, `Π21 = M2⁻¹ M21` (eq. 36–41) | `paper.operators.wrm`, `paper.operators.mortar_mass` |
| Internodes, `Q12 = M1 Π12 M2⁻¹` (eq. 55–61) | `paper.operators.internodes_q` |
| **WACA**, `Π*21 = M2⁻¹ S2 Π21 S1⁻¹ M1` (eq. 62–69) | `paper.operators.waca` |
| **A priori moment correction** (eq. 70–77) | `paper.moment_correction.moment_correction` |
| Extension: localised sparse corrections | `paper.local_correction` (`radius_patterns`, `local_kinematic_correction`, `local_two_sided`) |
| Extension: bending columns (21 equilibrated linear stress states) | `paper.patch_correction.bending_correction`, `paper.benchmark.bending_patch_test` |
| Extension: from-scratch constrained mortar | `paper.patch_correction.constrained_mortar` (`CM-energy`, `CM-L2`) |
| Extension: two-sided patch-test correction | `paper.patch_correction.patch_correction`, `paper.benchmark.patch_test` |
| Extension: affine (kinematic patch test) correction, dynamics | `paper.moment_correction.kinematic_correction`, `paper.dynamics`, `paper.dynamic_benchmark` |
| Reduced systems (eq. 23, 61, 69) | `paper.coupling.solve_tied` |
| Error measures E_R, E_M, E_c, E_d, E_U, E_S, E_σ (eq. 78–83) | `paper.metrics` |
| Hex8 linear elasticity, configurations (1) and (2) (section 4) | `paper.fem`, `paper.benchmark` |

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
python -m ncmproj.paper.benchmark --config 1 --csv results/results_config1.csv
python -m ncmproj.paper.benchmark --config 2 --csv results/results_config2.csv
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
python -m ncmproj.paper.dynamic_benchmark --n 5 --csv results/dynamic_config1.csv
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

## Extension: a priori patch test (two-sided correction)

The coupling cannot cancel the stress error a priori in general, because part of that
error is each subdomain's own discretisation error. It can, however, add **zero** error
for constant stress states. This requires two dual conditions on Π21:

- **Rows (kinematics):** every affine (or rigid) field passes through Π. This is the
  correction described above.
- **Columns (statics):** constant tractions transfer exactly, `Π21ᵀ F_Γ2 = F_Γ1`, where
  `F_Γs[3i+d, s] = ∫ N_i (σ_s n)_d dΓ` for the 6 unit stress states. On a flat interface
  this reduces to `Π21ᵀ S2 1 = S1 1`.

WRM/Mortar satisfies the column condition by construction (`Πᵀ M2 1 = M21ᵀ 1 = S1 1`),
which explains its accurate stresses. The row-only corrections break this property, which
is why WRM's stresses got worse with the affine correction. RL-RBF and WACA don't satisfy
it. `patch_correction(Pi, master, slave, level)` computes the closest operator, in the
Frobenius norm, that satisfies both sets at once. The row block of the system is block
diagonal, so the solve reduces to a Schur complement of size 18·n_master.

**Geometric limit.** By the divergence theorem, the work of a constant σ on an affine field
`Gx` differs between the two faceted surfaces by `σ:G × (volume between Γ1ʰ and Γ2ʰ)`.
- **Rigid fields** (G antisymmetric): σ:G = 0, so `rigid+static` is always compatible.
- **Affine fields:** `affine+static` can be satisfied exactly only when Γ1ʰ = Γ2ʰ, which
  is Puso's patch-test obstruction for curved non-conforming interfaces.

**Constant-stress patch test** (`results/patch_test.txt`). Uniaxial σ_zz on the free
column, coarse master, n = 5. Values are the maximum stress error over all Gauss points (%):

| Interface | Method | none | rigid | affine | rigid+static | affine+static |
|---|---|---|---|---|---|---|
| flat | RL-RBF | 15 | 15 | 14 | 5.8 | **2e-10** |
| flat | WRM/Mortar | 2e-10 | 2e-10 | 2e-10 | 2e-10 | 2e-10 |
| flat | Internodes | 130 | 8.5 | 10 | 8.5 | **2e-10** |
| flat | WACA | 9.0 | 9.0 | 6.4 | 7.7 | **2e-10** |
| curved | RL-RBF | 14 | 14 | 31 | **4.6** | 30 |
| curved | WRM/Mortar | 1.6 | 1.6 | 29 | 2.5 | 29 |
| curved | Internodes | 160 | 10 | 29 | 10 | 33 |
| curved | WACA | 9.6 | 9.6 | 28 | 9.5 | 29 |

**Benchmarks, bending-traction, configuration (1), max von Mises error E_σ (%):**

| Method | none | rigid | affine | rigid+static | affine+static |
|---|---|---|---|---|---|
| RL-RBF | 79 | 12.1 | 11.5 | 13.1 | 12.5 |
| WRM/Mortar | 1.62 | 1.52 | 2.63 | **1.42** | 2.61 |
| Internodes | 34 | 34 | 34 | **4.8** | 6.5 |
| WACA | 95 | 8.6 | 9.7 | 9.5 | 10.3 |

**Summary:**
- **Flat interface:** affine+static makes every method pass the patch test exactly.
- **Curved interface:** exact affine reproduction is harmful, because the facetings
  enclose different volumes. Rigid+static is the right level there.
- **WRM:** rigid+static fixes its degradation and gives the best stresses of all.
- **Internodes:** rigid+static, which also corrects Π, cuts its stress error by 7×.
- **WACA:** almost unchanged, since its error is dominated by curvature.
- **Configuration (2):** the levels barely differ, because the lower plate's own
  discretisation error dominates (`results/summary_config2.txt`).

## Extension: operators from scratch (constrained mortar)

Instead of staying close to a base operator, build Π from scratch by minimising the
violation of static consistency for **every** traction in the slave space, integrated on
the common surface as in WRM, with the kinematic rows as hard constraints:

    min_Π ‖M2 Π − M21‖²_W   s.t.   (Π)_k2 A_k2ᵀ = b_k2ᵀ  for every slave row

Two norms are available: `W = M2⁻¹` (energy, `CM-energy`) and `W = I` (`CM-L2`).
Use `constrained_mortar(slave, master, level, norm)`. Both norms have WRM as their
unconstrained minimiser. The multiplier system decouples per displacement component
and has size q·n_slave.

**Result: this is exactly the moment-corrected WRM, and it doesn't depend on the norm.**
For every slave row, the correction directions `A_jᵀ` span the same space: the rigid
fields `{1, x × e}` on the master (or the affine fields, for the affine level), whatever
the slave node j. For any objective of the form `H ⊗ I`, stationarity keeps each row's
change in that shared space, and the constraints then fix it uniquely. So:
- the paper's a priori moment correction, applied to WRM, *is* the optimal
  moment-conserving mortar operator;
- the choice of norm is immaterial (‖CM − corrected WRM‖ = 0 to round-off).

Benchmark checks:
- **Flat interface:** the from-scratch operator equals WRM.
- **Curved interface, rigid rows:** it matches WRM on the constant-stress patch test
  (1.6 % at R = 25, 0.37 % at R = 100) while balancing moments exactly. Configuration
  (1), bending: E_M = 5e-12, E_S = 0.082 %, E_σ = 1.52 %, the same as corrected WRM.
- **Curved interface, affine rows:** harmful (patch test 29 %). On a curved surface a 3D
  affine field is quadratic in the surface coordinates, so bilinear elements can't
  reproduce it without distortion.

Overall, the best stresses come from WRM with `rigid+static` (E_σ = 1.42 %), i.e. moment
rows plus constant-traction columns integrated on each surface's own facets. The
common-surface variants (`+common`) give up exact moment balance about the real node
positions and gain nothing in these benchmarks.

### WACA-type operators from scratch (lumped columns)

Replacing M2 with the lumped S2 in the objective, `min ‖S2 Π − M21‖`, gives as its
unconstrained minimiser the **lumped mortar** `LM = S2⁻¹ M21`. This is local (no inverse
of a consistent mass) and satisfies the constant-traction columns by construction
(`LMᵀ S2 1 = M21ᵀ 1 = S1 1`). WACA built on it gives
`WACA-LM = M2⁻¹ M21 S1⁻¹ M1`. As the equivalence above predicts, the from-scratch
operator with rigid rows (`CM-lumped`) equals LM plus the moment correction (to 8e-10).

**Negative result.** Both are worse than WACA built on RL-RBF
(`results/patch_test_lumped.txt`, `results/summary_lumped_config*.txt`):

| | Patch test, flat, n=5 | Patch test, R=25, n=8 | Config. (1) E_σ, corrected | Config. (2) E_σ, corrected |
|---|---|---|---|---|
| WACA (RL-RBF base) | 9.0 % | 5.9 % | 8.6 % | 20.1 % |
| LM | 11.3 % | 11.6 % | 10.7 % | 33.1 % |
| WACA-LM | 10.8 % | 12.5 % | 9.2 % | 28.6 % |
| WRM/Mortar | 2e-10 | 0.11 % | 1.5 % | 27.8 % |

LM transfers constant tractions exactly but does not reproduce linear displacements. The
weighted average of a linear field over a node's support equals the field at the
support's centroid, not at the node, so the kinematic half of the patch test fails. It
also needs M21 (mesh intersections), which removes WACA's main advantage. **WACA on
RL-RBF, with the moment correction, remains the best cheap option.**

## Extension: bending columns (rigid + linear equilibrated stress states)

**Moment balance needs no column condition.** With `r_Γ1 = −Π21ᵀ r_Γ2` and rows giving
`Π21 B1 = B2` (B = rigid fields), we get `B1ᵀ r_Γ1 = −B2ᵀ r_Γ2` for any slave forces.
The resultant and moment of the transferred forces are therefore already balanced by the
rows (eq. 70–75 read the other way). The columns control something else: the
*distribution* of the forces.

**The `rigid+bending` level** extends the columns from the 6 constant stress states to
all 21 **linear, self-equilibrated** stress fields (div σ = 0): 6 constant ones plus 15
linear ones (bending and torsion-like). It keeps the rigid rows. Using the divergence
theorem, `∫(σn)·(ω×x) dΓ = 0` for div σ = 0, so these columns stay compatible with the
rigid rows even on curved interfaces, up to the edge strips (0.46 % mismatch here).
- **Solve:** the Schur complement is taken on the row multipliers (`G = (F2ᵀF2) ⊗ I`),
  with size q·3n_slave. On the constant case it gives the same result as the earlier
  solver to 6e-16.
- **Code:** `bending_correction(Pi, master, slave, static="own" | "common")`, levels
  `rigid+bending` and `rigid+bending-common`. The common variant integrates both sides on
  the slave facets, as WRM does.

**Patch tests** (`results/patch_test_bending.txt`, n = 5, coarse master). Bending is
pure bending σ_zz = κx/a, scored by the max / mean von Mises error in the upper domain
against the conforming tie:

| | Flat, bending: rigid+static | Flat, bending: rigid+bending | Curved, constant: rigid+bending (own / common) | Curved, bending: rigid+static | Curved, bending: rigid+bending-common |
|---|---|---|---|---|---|
| RL-RBF | 7.8 / 0.44 | **3.8 / 0.16** | 19 / 6.2 | 7.8 / 0.47 | **5.3 / 0.18** |
| WRM/Mortar | 1.1 / 0.08 | 1.1 / 0.08 | 16 / **1.6** | 2.6 / 0.13 | 2.6 / 0.12 |
| Internodes | 6.7 / 0.45 | 6.7 / 0.45 | 10 / 10 | 7.5 / 0.43 | 7.4 / 0.42 |
| WACA | 6.2 / 0.28 | 6.1 / **0.19** | 19 / 12 | 5.7 / 0.21 | 8.5 / 0.21 |

**Bending-traction benchmark, configuration (1)** (`results/summary_bending_config1.txt`),
medians of E_S and E_σ (%):

| Method | rigid (moment corr.) | rigid+static | rigid+bending | rigid+bending-common |
|---|---|---|---|---|
| RL-RBF | 0.61 / 12.1 | 0.61 / 13.1 | 0.20 / 5.0 | **0.18 / 4.9** |
| WRM/Mortar | 0.082 / 1.52 | 0.076 / **1.42** | 0.119 / 2.08 | 0.082 / 1.54 |
| Internodes | 1.52 / 34.1 | 0.31 / 4.8 | **0.18 / 2.9** | 0.19 / 3.8 |
| WACA | 0.41 / 8.6 | 0.41 / 9.5 | 0.33 / 7.7 | **0.32 / 7.2** |

In configuration (2) the differences are small: RL-RBF's E_S improves from 1.9 % to
1.0 %, and WACA and WRM change by ±10 %, because the lower plate's own discretisation
error dominates.

**Summary:**
- **Node-to-segment methods benefit most.** RL-RBF's stress error drops 3× and
  Internodes' by 1.7×; WACA improves by 15–20 %.
- **WRM gains nothing.** It already satisfies static consistency for all slave tractions.
- **Integrate on the common surface on curved interfaces.** With own-facet integration the
  bending columns break the constant-stress patch test (16–19 %); `rigid+bending-common`
  avoids that.
- **Recommended cheap combination:** `rigid+bending-common`.

## Overall comparison: accuracy, complexity, CPU time, memory

`benchmarks/scaling.py` measures the time to build each operator and its peak memory
(tracemalloc, numpy included). The interface is curved (R = 25), with an m×m master and a
2m×2m slave, so `n_s ≈ 4 n_m`. Raw data: `results/scaling.txt`. Exponents are fitted
between m = 8 and m = 12, against n_s.

| Approach | Implementation effort | Time at m=12 (n_m=169, n_s=625) | Peak RAM at m=12 | Measured scaling (time / RAM) | Π non-zeros | Accuracy, config. (1) bending: E_S / E_σ |
|---|---|---|---|---|---|---|
| ESF | low (projection) | 0.04 s | 3 MB | ~n_s / ~n_s | 0.6 % | n/a (not benchmarked) |
| RL-RBF | very low | 0.02 s | 7 MB | ~n_m³ + n_s·n_m | 24 % | 3.3 / 79 |
| Internodes (Π + Q) | low | 0.16 s | 25 MB | ~n² | 24 % | 1.5 / 34 |
| **WACA** | low (two surface mass matrices) | 0.12 s | 7 MB | ~n² | 33 % | 5.6 / 95 |
| WRM/Mortar | **high** (intersections, projected quadrature) | 3.0 s | 183 MB | ~n¹ (quadrature-bound) / ~n | 17 % | **0.08 / 1.6** |
| LM (lumped mortar) | high (needs M21) | 2.8 s | 180 MB | as WRM | – | 6.2 / 104 |
| + rigid (**moment correction**) | very low (6×6 per row) | 0.22 s | 7 MB | ~n_s·n_m / ~n_s·n_m | **70 %** (rows fill) | RL-RBF 0.61 / 12; WACA 0.41 / 8.6; WRM 0.08 / 1.5 |
| + affine | very low (12×12 per row) | 0.12 s | 7 MB | ~n_s·n_m | dense | flat only; harmful on curved |
| + rigid+static | moderate (Schur solve) | 20 s | 160 MB | ~n³ / ~n² | 95 % | WRM **0.076 / 1.42** (best); Internodes 0.31 / 4.8 |
| + rigid+bending(-common) | moderate (Schur, 21 states) | 179 s | 2.1 GB | **~n³ / ~n²** | dense | RL-RBF 0.18 / 4.9; Internodes 0.19 / 3.8; WACA 0.32 / 7.2 |
| CM from scratch (= corrected WRM) | high (needs M21) + KKT | 26 s | 250 MB | ~n^2.4 / ~n^1.3 | dense | 0.08 / 1.52 (= WRM + moment corr.) |

The times are the operator build only. The coupled FE solve is the same for every
method, except that denser rows of Π densify the interface block of `TᵀKT`.

**How the approaches compare:**
- **Cheapest accurate option: WACA or RL-RBF + moment correction.** It costs a few tenths
  of a second, scales as n_s·n_m, needs no mesh intersections, and conserves moments
  exactly. Its weakness is that the corrected rows become non-local (70 % non-zeros), so
  the interface block of the reduced stiffness densifies.
- **Most accurate: WRM/Mortar (+ rigid or rigid+static).** It has the highest
  implementation effort (intersections, projection and quadrature) but scales well in
  time and memory, and gives the best stresses everywhere.
- **The two-sided corrections are diagnostic or small-interface tools.** rigid+static and
  rigid+bending scale as n³ in time and n² in memory (2 GB already at n_s ≈ 600) because
  they assemble and solve a dense Schur complement. rigid+bending brings RL-RBF and
  Internodes close to WRM accuracy, but costs much more than WRM itself.
- **For large interfaces:** localise the corrections, i.e. restrict each row's correction
  to the base operator's support plus one ring of master nodes. This keeps Π sparse and
  makes the row correction O(n_s), with the Schur system banded. This is not implemented yet.

## Extension: localised (sparse) corrections

The dense corrections make every row of Π span all master nodes (70–100 % non-zeros).
They also need a dense Schur solve for the column conditions, which costs O(n³) time and
O(n²) memory. `ncmproj.paper.local_correction` restricts each slave node to a **pattern** of
master nodes and solves the same problems on that pattern:

- **Pattern:** `radius_patterns(master, slave, rings=3)` takes the master nodes within
  (rings + ½) × max(h_master, local h_slave) of the slave node. It adapts to whichever
  mesh is coarser. With a fine master, a pattern built from master rings around the
  projection truncates the slave support and degrades accuracy (WRM E_σ 2 % → 22 %).
  `projection_patterns` (projection element + rings) is kept as an option.
- **Rows** (`local_kinematic_correction`): eq. 77 restricted to the pattern. The rows hold
  exactly, and the cost is O(n_s × pattern).
- **Rows + columns** (`local_two_sided`): rows are **hard** (minimum-norm row fix Δ0), and
  the column violation is minimised by LSMR inside the null space of each row's
  constraints, using an implicit, vectorised projector. With the full pattern this
  reproduces the dense corrections (to 1e-16 / 7e-16 / 5e-14).
  - **Stopping tolerance:** LSMR stops at `atol = 1e-5`. On curved interfaces the columns
    can't be met exactly (geometric floor ~1e-3). Iterating to the exact least-squares
    optimum only adds oscillating weights (‖ΔΠ‖ 5 → 42), so early stopping acts as
    regularisation.
- **Benchmark levels:** `rigid-local`, `rigid+static-local`, `rigid+bending-common-local`.

**Scalability** (`results/scaling.txt`; curved interface, master m×m, slave 2m×2m):

| n_s | dense rigid | local rigid | dense rigid+static | local rigid+static | dense rigid+bending | local rigid+bending-common |
|---|---|---|---|---|---|---|
| 625 | 0.24 s, 7 MB, 100 % nnz | 0.34 s, 11 MB, 19 % | 24 s, 160 MB | 1.9 s, 67 MB | 181 s, 2.1 GB | 48 s, 179 MB |
| 1089 | 0.46 s, 22 MB, 100 % | 0.54 s, 21 MB, 12 % | not feasible (dense) | 7.9 s, 120 MB | not feasible | 99 s, 318 MB |
| 2401 | 1.3 s, 103 MB, 100 % | 1.3 s, 49 MB, **5.7 %** | not feasible | 46 s, 272 MB | not feasible | 233 s, 716 MB |

**Accuracy against the dense corrections**, configuration (1), bending-traction, median
E_S / E_σ (%) (`results/summary_local_config1.txt`):

| Method | rigid | rigid-local | rigid+static | rigid+static-local | rigid+bending-common | rigid+bending-common-local |
|---|---|---|---|---|---|---|
| RL-RBF | 0.61 / 12.1 | 0.64 / 11.4 | 0.61 / 13.1 | 0.49 / 9.7 | 0.18 / 4.9 | 0.28 / 7.9 |
| WRM/Mortar | 0.082 / 1.52 | 0.094 / 2.10 | 0.076 / 1.42 | 0.110 / 2.21 | 0.082 / 1.54 | 0.25 / 4.95 |
| Internodes | 1.52 / 34 | 0.54 / 9.6 | 0.31 / 4.8 | 0.53 / 9.3 | 0.19 / 3.8 | 0.17 / 3.7 |
| WACA | 0.41 / 8.6 | 0.43 / 7.8 | 0.41 / 9.5 | **0.30 / 7.6** | 0.32 / 7.2 | 0.35 / 8.9 |

In configuration (2) the local and dense values agree to within ±10 %, except for the
local bending level with WACA (E_σ 21 → 30 %) and the local levels with Internodes. The
curved patch tests (`results/patch_test_local.txt`) agree in the same way.

**Summary:**
- **Rigid rows** localise at essentially no accuracy cost. Π drops from 100 % to 6 %
  non-zeros at n_s = 2400, and the cost is linear.
- **Rigid+static-local** is as accurate as the dense version, and for RL-RBF and WACA
  slightly better. Its cost grows about as n² (the dense one as n³), and it runs where
  the dense version can't.
- **Bending columns** lose some of their benefit when localised (RL-RBF 4.9 → 7.9 %,
  WRM 1.5 → 5.0 %). Use rigid+static-local at scale.
- **Recommended at scale:** WACA + `rigid+static-local`, i.e. moment-exact,
  traction-consistent, sparse, and with no mesh intersections.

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
