# Examples

The scripts of `examples/` run as they are (`python examples/<name>.py`). The test suite
runs every one of them (`tests/test_examples.py`), so they stay in step with the API.

## Quick start: two curved patches

Coarse master, fine slave: connect them, check the balance, use the operator, export MPCs.

```{literalinclude} ../examples/quickstart.py
:language: python
```

## Mixed dimensions: 0D, 1D, 2D, 3D

Node-to-surface, beam on shell, shell edge on shell edge, beam into a solid and node in a
solid. The RBE3 export is for beam nodes with rotations.

```{literalinclude} ../examples/mixed_dimensions.py
:language: python
```

## Nastran: BCONECT to MPCs, MPCs from selections

Converts a whole deck, then builds a connection by hand from property selections and from
free edges.

```{literalinclude} ../examples/nastran_bconect.py
:language: python
```

## Derivatives with respect to node positions

Forward mode (JVP), reverse mode (VJP) and a matrix-free `LinearOperator`, for shape
optimisation.

```{literalinclude} ../examples/derivatives.py
:language: python
```

## Extending: a new strategy and a new correction

See [Workflow and design patterns](design_patterns.md) for the rules.

```{literalinclude} ../examples/custom_strategy.py
:language: python
```

## Studies

`benchmarks/` holds longer studies:

- `scaling.py`: cost and memory of every strategy and correction as the mesh grows;
- `fillet_study.py`: U profiles with a fillet on one side, the case behind the detour test.

`python -m ncmproj.paper.benchmark` reproduces the paper's tables
(see [the paper page](paper.md)).
