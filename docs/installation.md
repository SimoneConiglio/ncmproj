# Installation

`ncmproj` needs Python ≥ 3.9, NumPy and SciPy. There is no package index release yet:
install it from a clone of the repository.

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

Run the tests:

```bash
python -m pytest -q
```

Build this documentation:

```bash
pip install -r docs/requirements.txt
python -m sphinx -b html docs docs/_build/html
```
