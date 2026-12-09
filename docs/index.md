# ncmproj

**Tying non-matching finite element meshes.** `ncmproj` builds the interface operator Π
that ties a *slave* mesh to a *master* mesh, $u_{\text{slave}} = \Pi\, u_{\text{master}}$ for displacements and
$f_{\text{master}} = \Pi^T f_{\text{slave}}$ for forces, with the strategies of Coniglio, Gogu and Morlier (2018):
RL-RBF, element shape function projection, weighted residuals / mortar, Internodes and the
**Weighted Average Continuity Approach (WACA)**, with the **a priori moment correction** that
makes the force and moment transfer exact.

On top of the paper, the package offers:

- a high-level, documented Python API (`ncmproj.connect`) for 0D, 1D, 2D and 3D interfaces
  (node-to-surface, beam-on-shell, shell edges, beams in solids);
- pluggable strategies and composable corrections (rigid, affine, traction columns, localised);
- an independent Nastran / OptiStruct reader and writer: MPC / RBE3 output, conversion of
  MSC `BCONECT` glued contacts and OptiStruct `TIE` cards to MPCs;
- robustness on real geometry: sharp edges, filleted U profiles, slaves tied to several
  masters, and a priori diagnostics logged before building;
- matrix-free derivatives with respect to node positions, for shape optimisation;
- an optional C++ / OpenMP backend.

```python
import ncmproj as ncm

op = ncm.connect(master, slave)          # mortar + local moment correction (default)
op.check()                               # force and moment balance
ncm.write_mpc(op, "glue.bdf", sid=100)
ncm.replace_tie("model.fem", "model_mpc.fem")
```

```{toctree}
:maxdepth: 2
:caption: Using ncmproj

installation
quickstart
user_guide
examples
```

```{toctree}
:maxdepth: 2
:caption: Design and background

theory
architecture
design_patterns
paper
testing
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```

## License

`ncmproj` is free software under the GNU Lesser General Public License, version 3 or
(at your option) any later version (`LGPL-3.0-or-later`): see `COPYING.LESSER` and
`COPYING` in the [repository](https://github.com/SimoneConiglio/ncmproj).
