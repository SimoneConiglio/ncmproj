# Installation

`ncmproj` needs Python ≥ 3.9, NumPy and SciPy.

From PyPI, from the first release on (prebuilt wheels for Linux, Windows and macOS, no
compiler needed):

```bash
pip install ncmproj          # or: uv add ncmproj
```

From GitHub (the latest `main`; builds the C++ extension if a compiler is available):

```bash
pip install "git+https://github.com/SimoneConiglio/ncmproj.git"
```

For development, from a clone:

```bash
git clone https://github.com/SimoneConiglio/ncmproj.git
cd ncmproj
pip install -e ".[test]"
```

The install builds the optional C++ / OpenMP extension `ncmproj._core` when a C++ compiler
and `pybind11` are available; otherwise the pure-Python backend is used, with the same
results. Check which one is active:

```python
import ncmproj as ncm
print(ncm.backend.mode())        # "cpp" or "python"
```

With [uv](https://docs.astral.sh/uv/) (development environment, locked by `uv.lock`):

```bash
uv sync --group dev          # creates .venv, builds the extension, installs the dev tools
uv run pytest -q
```

Run the tests:

```bash
python -m pytest -q
```

Build this documentation:

```bash
pip install -r docs/requirements.txt       # or: uv sync --group docs
python -m sphinx -W -b html docs docs/_build/html
```

The published documentation is at <https://simoneconiglio.github.io/ncmproj/>.

## Build options

Environment variables read by the build (`setup.py`):

| Variable | Effect |
|---|---|
| `NCMPROJ_NO_CPP=1` | pure-Python package, no extension |
| `NCMPROJ_NO_OPENMP=1` | extension built single-threaded (always so on macOS: Apple clang has no OpenMP) |
| `NCMPROJ_REQUIRE_CPP=1` | fail instead of falling back to Python when the extension does not build |

## Distribution

Build a wheel and the source archive locally:

```bash
uv build                     # dist/ncmproj-<version>-<python>-<platform>.whl and .tar.gz
```

Releases are built by GitHub Actions (`.github/workflows/release.yml`) when a version tag is
pushed:

```bash
git tag v0.5.0
git push origin v0.5.0
```

[cibuildwheel](https://cibuildwheel.pypa.io) builds and tests the wheels for Linux (x86-64,
ARM), Windows and macOS (Intel, Apple silicon), CPython 3.9 to 3.13, with the extension
required. The wheels and the sdist are attached to a GitHub Release, from which they install
without a compiler:

```bash
pip install https://github.com/SimoneConiglio/ncmproj/releases/download/v0.5.0/<wheel file>
```

**Publishing on PyPI** is prepared with trusted publishing (no token): declare the
repository as a trusted publisher of the `ncmproj` project on pypi.org (workflow
`release.yml`, environment `pypi`), then set the repository variable `PUBLISH_PYPI` to
`true`. The next tag then also publishes on PyPI, and `pip install ncmproj` /
`uv add ncmproj` work. A conda-forge recipe can then be generated from the PyPI package
with `grayskull pypi ncmproj`.
