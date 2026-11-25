# ncmproj user guide (v0.4)

`ncmproj` builds interface operators Π that tie a **slave** mesh to a **master**
mesh: `u_slave = Π u_master` for displacements and `f_master = Πᵀ f_slave` for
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

| Slave \ master | 1D | 2D | 3D |
|---|---|---|---|
| 0D (nodes) | projection | projection | projection |
| 1D (lines) | mortar | mortar | projection |
| 2D (surfaces) | – | **WACA** | projection |

The default correction is `"rigid"`, the paper's a priori moment correction,
applied locally (sparse, linear cost).

### Strategies (`method=`)

| Name | Operator | Notes |
|---|---|---|
| `"projection"` / `"esf"` | master shape functions at the closest point | any dimension; `tol=` leaves far nodes free |
| `"rbf"` / `"rl-rbf"` | Wendland C2 RBF, rows renormalised | `radius_factor=` |
| `"mortar"` / `"wrm"` | `M2⁻¹ M21` | 1D/2D slaves (0D falls back to projection); `nsub=` |
| `"lumped-mortar"` | `S2⁻¹ M21` | local |
| `"waca"` | `M2⁻¹ S2 Π_base S1⁻¹ M1` | `base=` any strategy (default `"rbf"`) |

New strategies subclass `ncmproj.strategies.InterpolationStrategy` and register
themselves with `@register("name")`.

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
solid  = model.volume(pids=[5])                 # 3D master

op = ncm.connect(master, slave)
ncm.write_mpc(op, "mpc.bdf", sid=100)           # MPC* large field, 10 significant digits
ncm.write_rbe3(op, "rbe3.bdf", eid0=90000)      # one RBE3 per slave node (0D/1D slaves with rotations)

# MSC Nastran glued contact -> MPC
ops = ncm.replace_bconect("in.bdf", "out.bdf", method="waca", correction="rigid", search=None)
```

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
- Only translational DOFs (1–3) are tied by MPCs. Use RBE3 to carry moments into
  beam or shell rotational DOFs.
- OptiStruct TIE / CONTACT FREEZE cards are not converted automatically yet. Build
  the interfaces from element, property or SET selections instead.
- Slave nodes that already have SPCs, MPCs or rigid elements must be checked by the
  user.

## 3. Validation with nastran_rw and nastran_sv

`tests/test_nastran_ecosystem.py` runs when the owner's packages `nastran_rw` (reader /
writer) and `nastran_sv` (linear solver) are installed, and is skipped otherwise:

- `read_deck` gives the same basic-system positions and connectivity as
  `nastran_rw.Model.read(strict=True)` (free / small / large fields, CORD2R, INCLUDE).
- The MPC* and RBE3* cards written by ncmproj read **strictly** in nastran_rw.
- The projection agrees with nastran_rw's MSC geometric search
  (`contact_node_pairs(rule="msc")`): same glued grid points and same feet on the faces.
- **nastran_sv's glued contact = BCONECT replaced by ncmproj MPCs** with
  `method="projection", correction=None` (SOL 101, glued solid blocks, IGLUE 1),
  to the 10 significant digits of the MPC cards.
- Every strategy and correction, solved by nastran_sv, converges to a fine conforming
  mesh. The moment correction degrades no method by more than 0.1 percentage point,
  and improves WACA.

Glued CHEXA blocks (lower n×n×nz, upper 1.5n×1.5n×nz), tip displacement error against
a conforming 12×12×24 mesh (`benchmarks/nastran_sv_blocks.py`,
`results/nastran_sv_blocks.txt`):

| Variant | n = 2 | n = 4 | n = 6 |
|---|---|---|---|
| nastran_sv glued contact | −4.52 % | −1.15 % | −0.56 % |
| projection (± rigid) | −4.52 % | −1.15 % | −0.56 % |
| mortar (± rigid) | −4.53 % | −1.46 % | −0.76 % |
| WACA | −20.2 % | −6.60 % | −3.23 % |
| WACA + rigid | −13.5 % | −3.78 % | −1.80 % |
| WACA + rigid+static | −13.0 % | −3.24 % | −1.29 % |
| RL-RBF + rigid | −3.59 % | −1.55 % | −0.81 % |

On this flat face, projection and mortar are already almost moment-balanced. WACA on its
RL-RBF base smooths the joint and is too stiff. The moment correction recovers about
half of that error.

Installing the two packages from source (Linux):
- **nastran_rw** needs HDF5 ≥ 1.12. Ubuntu 24.04 ships 1.10, so build 1.14 and pass
  `CMAKE_ARGS="-DHDF5_ROOT=<prefix> -DCMAKE_INSTALL_RPATH=<prefix>/lib"` to
  `pip install ./nastran_rw`.
- **nastran_sv** declares Python 3.12 only. It was built and tested here on 3.13 with
  `--ignore-requires-python`; its glued-contact tests pass.

## 4. Derivatives for optimisation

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

## 5. Backend

`ncmproj.backend.use("auto" | "cpp" | "python")`.

The C++/OpenMP extension (`cpp/ncm_core.cpp`, built by `pip install -e .`)
provides two kernels:
- **Closest-point projection** for every element type: exact for line2/tri3,
  Gauss-Newton for quad4/tet4/hex8. 4–7× faster than NumPy.
- **Local rigid correction:** 11× faster (0.03 s for 2401 slave nodes on 4 threads).

If the build fails (no compiler), the pure-Python backend is used.

## 6. Architecture

```
mesh.py               InterfaceMesh, ElementType flyweights (point/line2/tri3/quad4/tet4/hex8)
strategies/           Strategy pattern + registry/factory; WACA = decorator over a base strategy
corrections.py        Correction decorators, Pipeline composite, make_correction factory
interface_operator.py InterfaceOperator: result object (apply, check, export, derivative, rebuild)
derivatives.py        OperatorDerivative: JVP / VJP / LinearOperator
io/nastran.py         BulkModel reader, MPC/RBE3 writers, replace_bconect
api.py                connect() facade + mesh constructors
backend.py, cpp/      C++/OpenMP kernels with Python fallback
(legacy)              operators.py, moment_correction.py, patch_correction.py, local_correction.py,
                      fem.py, benchmark.py: paper reproduction and reference implementations
```
