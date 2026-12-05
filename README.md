# ncmproj

**Tying non-matching finite element meshes.** `ncmproj` builds the interface operator Π that
ties a *slave* mesh to a *master* mesh: `u_slave = Π u_master` for displacements and
`f_master = Πᵀ f_slave` for forces. It implements, and extends, the strategies of

> S. Coniglio, C. Gogu, J. Morlier, *Weighted Average Continuity Approach and Moment
> Correction: new strategies for non-consistent mesh projection in structural mechanics*,
> Archives of Computational Methods in Engineering (2018). doi:10.1007/s11831-018-9285-0 ·
> [hal-01881073](https://hal.science/hal-01881073)

These are RL-RBF, element shape function projection, weighted residuals / mortar and
Internodes. The paper's two contributions are the **Weighted Average Continuity Approach
(WACA)** and the **a priori moment correction**, which makes the force and moment transfer
exact.

## Features

- **One call for any interface.** `ncm.connect(master, slave)` handles 0D, 1D, 2D and 3D
  interfaces: node-to-surface, beam-on-shell, shell edges, beams in solids, and a slave tied
  to several masters. It picks sensible defaults for each case.
- **Pluggable strategies, composable corrections.** Corrections can be rigid (moment),
  affine, rigid + traction columns, or rigid + bending, and can be localised for a sparse
  operator at linear cost.
- **Solver decks.** An independent Nastran / OptiStruct reader and writer (no external
  dependency) writes MPC / RBE3 cards. It converts MSC `BCONECT` glued contacts and
  OptiStruct `TIE` cards (with `SURF`, `SET`, solid faces, pyramids) to MPCs.
- **Real geometry.** Feature edges and a detour test keep stencils from crossing sharp edges
  or the gap of a filleted U profile. Cards sharing slave points are connected once.
  Circular MPC dependencies are refused.
- **A priori diagnostics.** Gaps, unmatched nodes, strongly graded or finer masters, narrow
  gaps and degenerate elements are found before building and logged on the `"ncmproj"`
  logger.
- **Optimisation.** Matrix-free derivatives of Π with respect to node positions (JVP, VJP,
  `LinearOperator`).
- **Speed.** An optional C++ / OpenMP backend, with a pure-Python fallback that gives the
  same results.

## Installation

```bash
git clone https://github.com/SimoneConiglio/ncmproj.git
cd ncmproj
pip install -e ".[test]"
```

This needs Python ≥ 3.9, NumPy and SciPy. The C++ backend is built when a compiler and
`pybind11` are available. With uv: `uv sync --group dev`, then `uv run pytest -q`.

Prebuilt wheels for Linux, Windows and macOS, which need no compiler, are attached to the
GitHub Releases. They are built by `.github/workflows/release.yml` on every `v*` tag, and
PyPI publishing is ready for when the package goes public. See
[`docs/installation.md`](docs/installation.md).

## Quick start

```python
import ncmproj as ncm

op = ncm.connect(master, slave)                       # WACA + local moment correction (2D-2D)
op = ncm.connect(master, slave, method="mortar", correction="rigid+static")
op = ncm.connect([left, right], slave)                # one slave on two masters
op = ncm.connect(plate, ncm.line(beam_xyz))           # beam on shell (1D-2D)

op.check()                                            # force / moment balance
u_s = op.interpolate(u_m); f_m = op.transfer(f_s)
op.diagnostics                                        # dangerous situations found a priori

ncm.write_mpc(op, "glue.bdf", sid=100)
ncm.replace_bconect("model.bdf", "model_mpc.bdf")     # MSC Nastran glued contact -> MPC
ncm.replace_tie("model.fem", "model_mpc.fem")         # OptiStruct TIE -> MPC

D = op.derivative(); D.jvp(dx_slave, dx_master); D.vjp(G)
```

More examples are in `examples/`: the quick start, mixed dimensions, a BCONECT
conversion and derivatives.

## Documentation

The Sphinx documentation is in `docs/`:

```bash
pip install -r docs/requirements.txt
python -m sphinx -b html docs docs/_build/html      # then open docs/_build/html/index.html
```

It covers:

- installation and a quick start;
- the user guide: the API, decks, sharp edges and fillets, diagnostics, several masters,
  derivatives and the backend;
- the paper reproduction and its research extensions: benchmarks, kinetic energy, patch
  tests, constrained mortar, bending columns, localised corrections, and the
  accuracy / CPU / memory comparison;
- the architecture, with the interactive ArchLens report;
- the API reference.

The same pages can be read as Markdown: [`docs/user_guide.md`](docs/user_guide.md),
[`docs/paper.md`](docs/paper.md) and [`docs/architecture/README.md`](docs/architecture/README.md).

## Paper reproduction

`ncmproj.paper` holds the reference implementations of the paper on quad surfaces. It also
holds a hex8 linear-elasticity solver for configurations (1) and (2), and the error
measures E_R, E_M, E_c, E_d, E_U, E_S and E_σ. Run the benchmarks with:

```bash
python -m ncmproj.paper.benchmark
```

The results are in `results/`, and the explainer video sources are in `video/`. The
details, and the differences from the paper, are in [`docs/paper.md`](docs/paper.md).

## Tests

```bash
python -m pytest -q
```

## Citing

If you use `ncmproj`, please cite the paper above.
