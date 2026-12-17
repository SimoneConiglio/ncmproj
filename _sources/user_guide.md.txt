# User guide

`ncmproj` builds interface operators Π that tie a **slave** mesh to a **master**
mesh: $u_{\text{slave}} = \Pi\, u_{\text{master}}$ for displacements and $f_{\text{master}} = \Pi^T f_{\text{slave}}$ for
forces. It implements the paper's strategies (RL-RBF, ESF, WRM/Mortar,
Internodes, WACA) and its a priori moment correction, plus the extensions
developed in this repository.

## 1. High-level API

```python
import ncmproj as ncm

op = ncm.connect(master, slave)                                  # defaults by interface type
op = ncm.connect(master, slave, method="mortar", correction="rigid+static")
op = ncm.connect(master, slave, method={"name": "waca", "base": "mortar"}, correction=None)

op.check()                 # {'force_balance', 'moment_balance', 'nnz_fraction', ...}
op.interpolate(u_master)   # (n_s, 3)
op.transfer(f_slave)       # (n_m, 3)
op.matrix                  # scipy CSR, 3 n_s x 3 n_m (translational DOFs, node-major)
ncm.write_mpc(op, "glue.bdf", sid=100)
```

### Building interface meshes

| Constructor | Dimension | Typical use |
|---|---|---|
| `ncm.surface(coords, quads=..., tris=...)` | 2D | shell mid-surface, solid face |
| `ncm.line(coords, segments=None)` | 1D | beam line, shell edge |
| `ncm.nodes(coords, node_ids=None)` | 0D | spot connections, beam end nodes |
| `ncm.volume(coords, hexes=..., tets=...)` | 3D | solid master for 0D/1D connections |
| `ncm.InterfaceMesh(coords, {type: conn}, node_ids)` | any | mixed element types |

Element types: `point`, `line2`, `tri3`, `quad4`, `tet4`, `hex8`.

### Connection types and defaults

The default is **mortar with the moment correction**, except for node (0D) slaves, which
use the closest-point projection:

| Slave \ master | 1D | 2D | 3D |
|---|---|---|---|
| 0D (nodes) | projection | projection | projection |
| 1D (lines) | mortar | mortar | mortar |
| 2D (surfaces) | – | mortar | mortar |

Mortar integrates the slave shape functions against the master ones on the common
surface. It is consistent, transfers constant tractions exactly, and stays accurate on
sharp edges, fillets and narrow gaps, where the RBF-based strategies need the feature
and detour safeguards (see below). A 0D slave has nothing to integrate: its nodes are
projected onto the master. The default correction is `"rigid"`, the paper's
a priori moment correction, applied locally (sparse, linear cost): force and moment
balance hold to round-off. Any other strategy is one argument away (`method="waca"`,
`"rbf"`, `"projection"`, ...).

### Strategies (`method=`)

| Name | Operator | Notes |
|---|---|---|
| `"projection"` / `"esf"` | master shape functions at the closest point | any dimension; `tol=` leaves far nodes free |
| `"rbf"` / `"rl-rbf"` | Wendland C2 RBF, rows renormalised | `radius_factor=` |
| `"mortar"` / `"wrm"` | $M_2^{-1} M_{21}$ | 1D/2D slaves (0D falls back to projection); `nsub=` |
| `"lumped-mortar"` | $S_2^{-1} M_{21}$ | local |
| `"waca"` | $M_2^{-1} S_2\, \Pi_{\text{base}}\, S_1^{-1} M_1$ | `base=` any strategy (default `"rbf"`) |
| `"internodes"` | motion $\Pi_{21}$, forces $Q = M_1 \Pi_{12} M_2^{-1}$ | 2D-2D, Python only (see below) |

New strategies subclass `ncmproj.strategies.InterpolationStrategy` and register
themselves with `@register("name")`.

### Internodes

Internodes moves the displacements with one interpolation and the forces with another,
$Q = M_1\,\Pi_{12}\,M_2^{-1}$, so it converges for the local stresses at the interface like
the mortar method, where WACA, RBF and projection do not ([theory](theory.md)). Its force
operator is not the transpose of its motion operator, so it **cannot be written as MPC
or RBE3 cards**: use it from Python.

```python
op = ncm.internodes(master, slave, interpolation="lagrange", correction="rigid")
op.matrix          # u_slave = Π21 u_master      (3 n_s x 3 n_m)
op.force_matrix    # f_master = Q f_slave         (3 n_m x 3 n_s)
op.check()         # also transfer_force_error / transfer_moment_error of Q
u_m, u_s = ncm.solve_tied(ncm.Subdomain(K_m, f_m, iface_m, fixed_m),
                          ncm.Subdomain(K_s, f_s, iface_s, fixed_s),
                          op.matrix, op.force_matrix)
```

- `interpolation="lagrange"` (default) interpolates the finite element trace; `"rbf"`
  uses the RL-RBF, for slightly non-matching geometries, much less accurate in 3D
  elasticity.
- `correction="rigid"` corrects the rows of $\Pi_{21}$ and the columns of $Q$: resultant
  and moment are then transferred exactly (`transfer_moment_error` at round-off); only
  kinematic corrections are accepted.
- Put the finer mesh on the master side.
- `ncm.connect(master, slave, method="internodes")` returns the same operator;
  `write_mpc`, `replace_bconect` and `replace_tie` raise `NotImplementedError`.

### Corrections (`correction=`)

| Name | Rows (hard) | Columns (least squares) | Interfaces |
|---|---|---|---|
| `"rigid"` (default) | force + moment balance (eq. 22, 73) | – | all |
| `"affine"` | + constant strain rates | – | flat interfaces only |
| `"rigid+static"` | rigid | constant tractions | 2D-2D |
| `"rigid+bending"` | rigid | 21 linear equilibrated stress states | 2D-2D |

Options: `local=True` (sparse, radius pattern of `rings` element sizes) or
`False` (dense, global minimum); `integration="common"` (slave facets, as
mortar) or `"own"`. A list of corrections, or `ncm.Pipeline(...)`, chains them.

**A priori diagnostics.** Before building, `connect` looks for dangerous situations
(`ncmproj.diagnostics`), logs them on the `"ncmproj"` logger and keeps them on
`operator.diagnostics` (a list of `Diagnostic(code, level, message, nodes)`, `nodes` being the
slave nodes concerned). `ncm.inspect(master, slave, method)` runs the checks without building;
`diagnose=False` turns them off, `label="..."` prefixes the messages.

| Code | Level | Situation |
|---|---|---|
| `unmatched` | WARNING | slave nodes farther than `search` (default ½ master element) from the master: extrapolated |
| `gap` | INFO, WARNING above 20 % of an element | geometric gap (fillet against a sharp corner, offset mid-surfaces): an error of that order remains |
| `graded_master` | WARNING for RBF / WACA | master edge lengths varying by more than 6 x: ill-conditioned RBF, amplified by WACA |
| `master_finer` | WARNING | master finer than slave: swap them |
| `narrow_gap` | INFO (WARNING with `detour_ratio=None`) | facing parts of the master inside a stencil, reached only by a detour |
| `sharp_edges` | INFO for WACA | feature edges on the master: WACA smooths the kinks |
| `degenerate` | WARNING | zero-length edges |

Deck conversions (`replace_bconect`, `replace_tie`) label the messages with the card
(`TIE 1: [gap] ...`), keep the findings in `result.diagnostics[card_id]`, also log their
conversion warnings, and warn when slave grid points lie just beyond the search distance
(up to 3 x): probably meant to be tied (a fillet or offset gap).

```python
import logging
logging.basicConfig(filename="ncmproj.log", level=logging.INFO)   # INFO to keep everything
op = ncm.connect(master, slave)
for d in op.diagnostics:
    print(d.code, d.message)
```

**A slave tied to several masters.** `connect([master_1, master_2], slave)` merges the masters
(`InterfaceMesh.merge`, by node ID: shared junction nodes once, duplicate elements once) and
ties every slave node once, to the master nearest to it; force and moment balance hold for
the union. A smooth junction stays one surface (the union behaves exactly as the single plate
it forms); a junction at an angle is split by the feature edges.

Deck conversions apply the same rule. A grid point may be dependent in one MPC equation only
(Nastran and OptiStruct reject a DOF dependent twice), so the TIE / BCONECT cards whose slave
points overlap (a T junction, one slave surface tied to two masters) are connected once, to
the union of their masters: the operator is stored under the first card, `result.merged`
maps the others to it, and a `[shared_slave]` warning is logged. The dependencies are then
checked across all cards:

* a dependent point that is independent in another connection (an MPC chain, which the
  solver handles) is logged as `[chain]` (INFO);
* a circular dependency (a point dependent, directly or through other tied points, on itself)
  raises `ValueError` with the points involved;
* a slave point that is already dependent in an MPC of the deck is reported as a warning.

**Sharp edges (U / L profiles, boxes).** A neighbourhood measured with the Euclidean
distance crosses sharp edges and, on a narrow profile, the gap between facing flanges:
without care, an RBF couples a slave node of one flange to master nodes of the other (15 %
of the weight on a U whose gap is one element wide). `connect(..., feature_angle=30)`
(the default) splits a 2D master into smooth patches along the edges whose dihedral angle
exceeds the angle (`ncmproj.features`). The RBF / WACA stencils and the correction patterns
of a slave node then use only the patches nearest to it; a node on a corner is equidistant
to both sides and keeps both. Smooth masters have one patch and are not affected;
`feature_angle=None` disables the split. Projection and mortar are local by construction
and need no split.

Narrow U profile (flange gap ≈ one master element), coarse master / fine slave, field opening
the U (kink at the corners), max interpolation error:

| Strategy | without patches | with patches (default) |
|---|---|---|
| projection, mortar (± rigid) | 0.00–0.04 % | 0.00–0.01 % |
| RBF / RBF + rigid | 5.4 / 4.8 % | 1.9 / 0.73 % |
| WACA / WACA + rigid | 16.9 / 17.1 % | 8.2 / 2.6 % |
| projection + rigid+static | 0.34 % | 0.09 % |

WACA keeps an error at the corners: its weighted averages ($S^{-1} M$) are taken over shape
functions whose support straddles the corner, so the kink of the field is smoothed; the
moment correction removes most of it. Projection or mortar are preferable on profiles
with sharp edges.

**Filleted corners.** A fillet discretised finely enough (segments below the feature angle)
merges the flanges of a U into one smooth patch, and the split above no longer separates
them. The **detour test** (`connect(..., detour_ratio=1.5)`, the default) covers that case: a
master node inside an RBF support or a correction pattern is dropped when its distance along
the master (shortest path on the element graph, diagonals included, from the projection of
the slave node) exceeds `detour_ratio` times its straight distance. Across the gap of a U the
path goes around the bottom; around a corner the ratio stays below √2. `detour_ratio=None`
disables it. Nothing is dropped on smooth surfaces, so the results there are unchanged.

Narrow U (W = 1, H = 3), fillet r = 0.2 on one side only, coarse master / fine slave, max error
on the opening field (force and moment balance exact in every corrected case):

| Case | projection / mortar | RBF + rigid, without → with detour | WACA + rigid |
|---|---|---|---|
| sharp master / filleted slave (4 or 2 segments) | 0.9–1.9 % | 0.2–0.5 % (unchanged) | 1.5–2.2 % |
| filleted master, 4 segments of 22.5° (one patch) | 1.1–2.0 % | 7.0 → 2.0 %, gap weight 0.14 → 6·10⁻⁴ | 40–64 % |
| filleted master, 2 segments of 45° (three patches) | 1.3–1.8 % | 1.4 % (unchanged) | 3.4 % |

The remaining ~1–2 % comes from the geometric gap between the fillet and the sharp corner
(≈ 0.3 r): no operator removes it, and a deck conversion needs a search distance (`SRCHDIS`,
BCONECT `ERROR`) at least as large. WACA fails on the coarse filleted master for another
reason: fillet edges twelve times shorter than their neighbours make the RBF base
ill-conditioned (weights of ±2.8), and $S^{-1} M$ amplifies it, even with a projection base
(12 %). The a priori diagnostics log a `graded_master` warning when the master edge lengths vary
by more than 6 x; on a graded
master (fillet elements close to their neighbours) WACA + rigid is back to 3.6 %.

On collinear (1D) masters the force balance is kept exact. Only the moment
about the line axis can't be balanced, since translational forces on collinear
nodes produce no axial moment.

## 2. Nastran / OptiStruct decks

```python
model = ncm.read_deck("model.bdf")              # free / small / large field, INCLUDE, CORD2R/C/S
master = model.surface(pids=[1])                # shells, or free faces of solids
slave  = model.surface(elements=[...])          # also set_id=..., bcbody=...
edges  = model.edges(pids=[2])                  # beams / rods, shell free edges
pts    = model.nodes(set_id=10)                 # 0D
solid  = model.volume(pids=[5])                 # 3D master (CPENTA / CPYRAM split into tetrahedra)

op = ncm.connect(master, slave)
ncm.write_mpc(op, "mpc.bdf", sid=100)           # MPC* large field, 10 significant digits
ncm.write_mpc(op, "mpc6.bdf", sid=100, rotations=True)   # also θ_s = P θ_m (shells, beams)

# MSC Nastran glued contact -> MPC
ops = ncm.replace_bconect("in.bdf", "out.bdf", method=None, correction="rigid", search=None)   # mortar

# OptiStruct TIE -> MPC
ops = ncm.replace_tie("in.fem", "out.fem", method=None, correction="rigid", search=None)   # mortar
ops[1]; ops.skipped; ops.dofs; ops.equations; ops.warnings; ops.sid    # ConversionResult
```

**Rotational DOFs.** Where grid points carry rotations (shells, beams), the rotations are
tied **independently of the translations, by the node operator P without the moment
correction** (`op.rotation_matrix`):

$$
u_s = \Pi\, u_m, \qquad \theta_s = (P \otimes I_3)\, \theta_m ,
$$

with no term coupling a translation and a rotation. The correction balances the lever
arm of the forces; a rigid rotation is constant and a moment has no lever arm, so the
rotations need none (it would only mix their components, see the
[theory](theory.md)). A node slave is then a **stick node**: the projection on the
master, the same weights for translations and rotations. The slave moments reach the
master with the same resultant, $\sum m_m = \sum m_s$. `interpolate` and `transfer` accept `(n, 6)` arrays;
`mpc_equations(rotations=True)` and `write_mpc(..., rotations=True)` add the equations
for components 4–6. The deck conversions tie the rotations of every slave grid point
that has them (BCONECT: whenever the slave side has shells or beams; TIE: DOF 4–6 or
ROT), wherever all its master points have them too. `write_rbe3` remains for
compatibility only: an RBE3 makes the slave rotation follow the master translations.

`replace_tie` converts OptiStruct `TIE` cards, following the Altair OptiStruct
reference (TIE, SURF and SET bulk data entries):

| Card | Layout read | Meaning |
|---|---|---|
| `TIE` | `TID _ SSID MSID DOF SRCHDIS ADJUST` / `DISCRET _ _ GSETID ROT` (`_` = blank field) | SSID: secondary side, always grid points (SURF, GRID SET, or ELEM SET: their nodes); MSID: main side (SURF or ELEM SET) |
| `SURF`, SET-like form | `SURF SID ELEM <LIST/PROP> ids` | shells + exposed faces of solids |
| `SURF`, ELFACE form | `SURF SID ELFACE` / `EID GA GB NORMAL` per line | shell (GA blank); CHEXA: face holding GA and the diagonally opposite GB; CPENTA: quad face as CHEXA, tria face with GB blank; CTETRA: face holding GA, **opposite** GB; CPYRAM: base (quad) with GB blank, tria face holding the base edge GA–GB |
| `SURF`, FACE form | `SURF SID FACE` / `GA GB GC [GD]` per line | facets of 3 or 4 grids |
| `SET` | `SET SID TYPE SUBTYPE …` / IDs from field 2 of the continuation lines | TYPE GRID / ELEM; SUBTYPE LIST, PROP, ELTYPE, ELEM (grids of the elements), BBOX (grids), booleans OR / AND / NOT / MINUS; THRU, EXCEPT … ENDTHRU, ALL [EXCEPT] |

The conversion works as follows:
- **DOF:** the listed components are tied (default 123, plus 456 when ROT applies).
  Rotations are tied by the node operator without the correction (see *Rotational
  DOFs* above).
- **SRCHDIS:** only the secondary points within SRCHDIS of the main surface are tied
  (`search` overrides it; default half of the main element size, as in OptiStruct).
  The GSETID grids are tied whatever their distance.
- **ROT (default YES):** the rotations of shell or beam secondary nodes are tied to the
  main patch, as OptiStruct does; `ROT = NO` ties translations only.
- **ADJUST (NO, AUTO, depth, or GRID SET):** not applied. The nodes are tied where
  they are, and a warning names the TIEs.
- **Not converted:** a GRID-set main side (node-to-node discretisation) and the SET
  subtypes BBOX, MAT and ELTYPE. They are reported.
- **Deck rewrite:** the TIE cards are commented out and the MPCs written before
  `ENDDATA`.
- **No CEND:** decks without `CEND` (usual in OptiStruct) are read with the lines
  before `BEGIN BULK` as case control.

The TIE, SURF and SET layouts are those of the Altair OptiStruct reference pages
(Format tables, examples and comments); the examples of the pages are tests. Not
supported (reported): string labels, SET subtypes MAT, BBOXC, EXTER,
RGTYPE, DMIG, ELEM BBOX, and part-qualified references (`PartName.number`).

**MPC request in the case control (both converters).** `MPC = sid` is added at the
global level (after `CEND`, or before the first `SUBCASE`), so every subcase uses it.
Existing requests are combined by `MPCADD new, old, sid` and renamed: a global one, or
one inside a subcase (a subcase request overrides the global one).

`replace_bconect` handles each BCONECT (MSC 2024 layout:
`BCONECT ID BCGPARA BCPARA IDSLA IDMA`) as follows:
1. Reads the slave and master BCBODYs (through BSURF or BCPROP) as interface meshes:
   shell mid-surfaces or solid free faces.
2. Keeps the slave grid points within `search` of the master. The default is the
   `ERROR` distance of the BCONPRG, else 5 % of the master element size. A BCONECT
   whose BCONPRG has `IGLUE 0` (touching contact) is left unchanged and reported.
3. Writes the MPCs before `ENDDATA`.
4. Comments out the BCONECT cards and the `BCONTACT =` requests, and adds
   `MPC = sid` to the case control.

**Limits:**
- Rotations can only be tied to a main side that has them: a shell or beam slave on a
  solid master keeps its translations tied, and a warning counts the rotational DOFs
  left free.
- OptiStruct `CONTACT` with `FREEZE` is not converted (only `TIE`).
- Slave nodes that already have SPCs, MPCs or rigid elements must be checked by the
  user.

## 3. Derivatives for optimisation

```python
D = op.derivative()
dPi = D.jvp(dx_slave, dx_master)        # forward mode: sparse dΠ
gs, gm = D.vjp(G)                       # reverse mode: ∇_x <G, Π>
J = D.linear_operator(u_master, wrt="both")   # matrix free: dx -> (∂Π/∂x dx) u ; J.rmatvec = adjoint
```

- **Analytic** (`D.mode == "analytic"`): projection and RBF strategies without
  correction. The projection uses implicit differentiation of the closest-point
  condition, with active constraints on element edges. The RBF radius is frozen
  when the operator is created.
- **Finite differences** otherwise. The build is replayed, with the same frozen
  parameters: 2 builds per JVP, and 6(n_s + n_m) builds for a full VJP.
- **Non-smooth points:** node-to-segment projection is not differentiable where
  the closest point jumps between non-coplanar facets, or sits exactly on the
  boundary of the master.

## 4. Backend

`ncmproj.backend.use("auto" | "cpp" | "python")`, alone (for the rest of the current
context) or scoped: `with ncmproj.backend.use("python"): ...`. The choice is held in a
`ContextVar`, so it does not leak to other threads or asyncio tasks.

The C++/OpenMP extension (`cpp/ncm_core.cpp`, built by `pip install -e .`)
provides two kernels:
- **Closest-point projection** for every element type: exact for line2/tri3,
  Gauss-Newton for quad4/tet4/hex8. 4–7× faster than NumPy.
- **Local rigid correction:** 11× faster (0.03 s for 2401 slave nodes on 4 threads).

If the build fails (no compiler), the pure-Python backend is used.

## 5. Architecture

```
api.py                connect() facade + mesh constructors
mesh.py               InterfaceMesh, ElementType flyweights (point/line2/tri3/quad4/tet4/hex8)
strategies/           Strategy pattern + registry/factory; WACA = decorator over a base strategy
corrections.py        Correction strategies, Pipeline composite, make_correction factory
kernels.py            shared numerical kernels (row constraints, stress states, constrained solvers)
features.py           feature edges and smooth patches (sharp-edged masters)
diagnostics.py        a priori checks of dangerous connections, logged on "ncmproj"
interface_operator.py InterfaceOperator: result object (apply, check, export, derivative, rebuild)
derivatives.py        OperatorDerivative: JVP / VJP / LinearOperator
backend.py, cpp/      C++/OpenMP kernels with Python fallback; scoped backend choice
io/                   independent Nastran / OptiStruct parser and writer:
  fields.py             field reader (free / small / large field, continuations, ID lists)
  coords.py             CORD2R / CORD2C / CORD2S
  cards.py              element and face tables, MPC cards
  optistruct.py         SET / SURF resolution
  model.py              BulkModel, read_deck, interface extraction
  writers.py            MPC* / RBE3* writers
  convert.py            replace_bconect, replace_tie, ConversionResult (only io module using api)
  nastran.py            compatibility facade
paper/                reproduction of the paper (reference implementations, hex8 FEM, benchmarks)
```

Dependencies go one way: `api` → `corrections`, `strategies`, `interface_operator` →
`kernels`, `mesh` → `backend`; `io.convert` → `api`; `paper` → `kernels` only. The
object-oriented API never imports `paper`.
