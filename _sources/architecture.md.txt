# Architecture

## Layers

The package has three parts:

- the **object-oriented API**: meshes, strategies, corrections, the operator, derivatives
  and diagnostics;
- the **deck I/O**: an independent Nastran / OptiStruct parser and writer;
- the **paper reproduction** (`ncmproj.paper`).

Dependencies go one way, from top to bottom:

```{mermaid}
flowchart TD
    subgraph facade [Facade]
      api["api<br/>connect · surface · line · nodes · volume"]
      convert["io.convert<br/>replace_bconect · replace_tie"]
    end
    subgraph core [Core]
      op["interface_operator<br/>InterfaceOperator"]
      der["derivatives<br/>OperatorDerivative"]
      strat["strategies/<br/>projection · rbf · mortar · waca"]
      corr["corrections<br/>Kinematic · Static · Pipeline"]
      diag["diagnostics"]
      feat["features<br/>smooth patches · detour test"]
    end
    subgraph base [Foundations]
      kern["kernels<br/>constraints · stress states · solvers"]
      mesh["mesh<br/>InterfaceMesh · ElementType"]
      be["backend<br/>C++ / OpenMP or Python"]
    end
    subgraph io [Deck I/O]
      model["io.model · io.optistruct · io.cards<br/>io.coords · io.fields · io.writers"]
    end
    paper["paper/<br/>reference implementations, hex8 FEM, benchmarks"]
    api --> op & strat & corr & diag
    convert --> api & model
    op --> der
    op --> strat & corr
    strat --> feat --> mesh
    corr --> kern & feat
    diag --> feat
    mesh --> be
    model --> mesh
    paper --> kern
```

The object-oriented API never imports `paper`. Within `io`, only `convert` imports the API.
No module imports another at load time in a cycle.

## Modules

| Module | Role |
|---|---|
| `api` | `connect()` facade, mesh constructors, defaults by interface type |
| `mesh` | `InterfaceMesh` (projection, mass, quadrature, `subset`, `merge`), `ElementType` flyweights |
| `strategies/` | `InterpolationStrategy`, registry and factory; projection, RBF, mortar, lumped mortar, WACA |
| `corrections` | `KinematicCorrection` (rigid / affine rows), `StaticCorrection` (traction columns), `Pipeline` |
| `kernels` | numerical kernels shared with `paper`: constraint rows, stress states, constrained solvers |
| `features` | feature edges, smooth patches, the detour test (sharp edges, filleted gaps) |
| `diagnostics` | a priori checks, `Diagnostic` records, `"ncmproj"` logger |
| `interface_operator` | `InterfaceOperator`: apply, check, MPC / RBE3 export, rebuild, derivative |
| `derivatives` | `OperatorDerivative`: JVP, VJP, `LinearOperator` with respect to node positions |
| `backend`, `cpp/` | C++ / OpenMP projection and local correction, Python fallback, scoped choice |
| `io/` | fields, coordinate systems, cards, OptiStruct sets and surfaces, `BulkModel`, writers, conversions |
| `paper/` | the paper's reference implementations, hex8 elasticity, benchmarks, metrics |

## Data model

- An `InterfaceMesh` holds the node coordinates `x (n × 3)`, external `node_ids`, and
  element blocks of one type each (`ElementBlock(etype, conn)`).
- An operator holds `matrix`, a CSR `3 n_slave × 3 n_master` with node-major translational
  DOFs, and `node_matrix`, the node-level matrix before correction.
- Forces travel back by the transpose: `f_master = Πᵀ f_slave`.

See [Workflow and design patterns](design_patterns.md) for the build sequence.

## Static analysis (ArchLens)

The interactive [ArchLens](https://github.com/SimoneConiglio/archlens) report, with class
diagrams per package and module and the design patterns found, is published with this
documentation: <a href="archlens/index.html">open the report</a>.

```{include} architecture/README.md
:heading-offset: 1
:relative-docs: architecture/
:relative-images:
```
