# Tests

## Running them

```bash
python -m pytest -q                 # or: uv run pytest -q
python -m pytest -q tests/test_features.py -k fillet   # one file / one pattern
```

The suite runs in about 30 seconds. The C++ backend is used when it is built; the tests that
compare both backends switch with `ncmproj.backend.use`.

## What is covered

| File | Covers |
|---|---|
| `test_paper.py` | the paper: operators (RBF, ESF, WRM, Internodes, WACA), moment correction, error measures, patch tests, constrained mortar, local corrections, dynamics |
| `test_api.py` | `connect` for every interface dimension, strategies, corrections, the operator, the backends, derivatives (checked against finite differences), MPC / RBE3 writing |
| `test_optistruct.py` | the deck reader (fields, continuations, coordinate systems, INCLUDE), OptiStruct `SET` / `SURF` / `TIE` (reference layouts, solid faces including pyramids), BCONECT and TIE conversion, case-control rewriting |
| `test_features.py` | sharp edges: U profiles, smooth patches, the detour test, filleted masters |
| `test_diagnostics.py` | the a priori diagnostics and their logging |
| `test_shared_slaves.py` | merged masters, cards sharing slave points, MPC chains and cycles |
| `test_examples.py` | every script of `examples/` runs |

`tests/make_decks.py` writes the small Nastran / OptiStruct decks the tests and examples
use: glued plates, glued blocks and OptiStruct TIE decks.

## What a test checks

Every numerical result is checked against one of these references:

- an exact property, such as force and moment balance to round-off, or rigid and affine
  fields reproduced;
- an analytic solution;
- a consistency check, such as derivatives against finite differences, the C++ backend
  against Python, or a merged master against the single plate it forms.

## Continuous integration

GitHub Actions run:

- **`tests.yml`** on every push: the suite on Linux and Windows, under Python 3.9 and 3.13,
  with the C++ extension required;
- **`tests-macos.yml`**: the same on macOS (Apple silicon, Python 3.13), kept apart
  because GitHub's macOS runners are scarce;
- **`docs.yml`**: this documentation with warnings as errors (`sphinx -W`), published on
  GitHub Pages (branch `gh-pages`) from `main`;
- **`release.yml`** on a `v*` tag: wheels built and tested by cibuildwheel on every
  platform, attached to a GitHub Release and published on PyPI.
