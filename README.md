# ncmproj

[![tests](https://github.com/SimoneConiglio/ncmproj/actions/workflows/tests.yml/badge.svg)](https://github.com/SimoneConiglio/ncmproj/actions/workflows/tests.yml)
[![docs](https://github.com/SimoneConiglio/ncmproj/actions/workflows/docs.yml/badge.svg)](https://simoneconiglio.github.io/ncmproj/)
[![PyPI](https://img.shields.io/pypi/v/ncmproj)](https://pypi.org/project/ncmproj/)
[![Python](https://img.shields.io/pypi/pyversions/ncmproj)](https://pypi.org/project/ncmproj/)
[![License: LGPL v3](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue)](COPYING.LESSER)

**Documentation: <https://simoneconiglio.github.io/ncmproj/>**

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

- **One call for any interface.** `ncm.connect(master, slave)` (mortar with the moment
  correction by default; projection for node slaves) handles 0D, 1D, 2D and 3D
  interfaces: node-to-surface, beam-on-shell, shell edges, beams in solids, and a slave tied
  to several masters.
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
pip install ncmproj        # or: uv add ncmproj
```

Wheels with the compiled backend are published for Linux (x86_64, aarch64), Windows and
macOS, CPython 3.9 to 3.13. From the sources, for development:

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

op = ncm.connect(master, slave)                       # mortar + local moment correction (default)
op = ncm.connect(master, slave, method="waca", correction="rigid+static")   # another strategy / correction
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

The documentation is published at <https://simoneconiglio.github.io/ncmproj/>. It is built
from `docs/` by `.github/workflows/docs.yml` on every push to `main`, and covers:

- [Installation](https://simoneconiglio.github.io/ncmproj/installation.html), a [quick start](https://simoneconiglio.github.io/ncmproj/quickstart.html) and the
  [user guide](https://simoneconiglio.github.io/ncmproj/user_guide.html): the API, decks, sharp edges and fillets, diagnostics,
  several masters, derivatives and the backend;
- the runnable [examples](https://simoneconiglio.github.io/ncmproj/examples.html);
- the [theory](https://simoneconiglio.github.io/ncmproj/theory.html): the tied problem, the interpolation strategies, WACA, the
  moment correction and its extensions, the geometric tools and the derivatives, in LaTeX;
- the [architecture](https://simoneconiglio.github.io/ncmproj/architecture.html) (layers, modules, the
  [ArchLens report](https://simoneconiglio.github.io/ncmproj/archlens/index.html)) and the
  [workflow and design patterns](https://simoneconiglio.github.io/ncmproj/design_patterns.html) of a connection, with how to extend them;
- the [paper reproduction and its research extensions](https://simoneconiglio.github.io/ncmproj/paper.html);
- the [tests and the continuous integration](https://simoneconiglio.github.io/ncmproj/testing.html);
- the [API reference](https://simoneconiglio.github.io/ncmproj/api/index.html).

Build it locally:

```bash
pip install -r docs/requirements.txt      # or: uv sync --group docs
python -m sphinx -W -b html docs docs/_build/html
```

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

## License

Copyright (C) 2018-2026 Simone Coniglio.

`ncmproj` is free software: you can redistribute it and/or modify it under the terms of
the GNU Lesser General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version. It is
distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See
[COPYING.LESSER](COPYING.LESSER) and [COPYING](COPYING) (the GNU General Public License
it supplements).
