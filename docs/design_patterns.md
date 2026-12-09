# Workflow and design patterns

This page follows one call, `ncm.connect(master, slave)`, from the meshes to the finished
operator. It names the design pattern behind each step and shows how to extend each one.

## The workflow of a connection

```{mermaid}
flowchart TD
    A["connect(master, slave, method, correction, ...)"] --> B{"master / slave<br/>lists?"}
    B -- yes --> C["InterfaceMesh.merge<br/>(one mesh per side)"]
    B -- no --> D
    C --> D["defaults by (slave dim, master dim)<br/>DEFAULTS table"]
    D --> E["make_strategy(method)<br/>registry + factory"]
    D --> F["make_correction(correction)<br/>factory → Correction / Pipeline"]
    E --> G["configure: feature_angle, detour_ratio<br/>(forwarded through the WACA decorator)"]
    G --> H["diagnostics.inspect(...)<br/>logged on 'ncmproj'"]
    F --> H
    H --> I["InterfaceOperator(slave, master, strategy, correction)"]
    I --> J["strategy.freeze(slave, master)<br/>fix mesh-dependent parameters"]
    J --> K["strategy.build → node-level P"]
    K --> L["kron(P, I3) → DOF-level Π"]
    L --> M["correction.apply(Π) → corrected Π"]
    M --> N["InterfaceOperator<br/>interpolate · transfer · check · mpc_equations · derivative"]
```

1. **Meshes.** `surface`, `line`, `nodes` and `volume` build `InterfaceMesh` objects.
   Lists of meshes are merged by node ID, for a slave tied to several masters.
2. **Defaults.** The pair of topological dimensions selects the default strategy:
   mortar for line and surface slaves, the closest-point projection for node slaves.
3. **Strategy.** A name, a dict or an instance goes through the factory.
4. **Correction.** `"rigid"`, `"affine"`, `"rigid+static"`, `"rigid+bending"`, an instance
   or a list (a pipeline).
5. **Diagnostics.** Dangerous situations are found and logged *before* anything is built.
6. **Build.** The operator freezes the strategy, builds the node-level matrix, expands it to
   the 3 translational DOFs and applies the correction.
7. **Use.** The result object interpolates displacements, transfers forces, checks the
   balance, writes MPC / RBE3 cards and gives the derivatives.

A deck conversion (`replace_bconect`, `replace_tie`) wraps the same workflow:

```{mermaid}
flowchart LR
    R["read_deck"] --> S["BulkModel<br/>SET / SURF / BCBODY resolution"]
    S --> P["one (slave, master, search) per card<br/>near-miss warning"]
    P --> G["group cards whose slaves overlap<br/>(merge: one dependent per DOF)"]
    G --> C["connect() per group"]
    C --> K["MPC dependency check<br/>chains: info · cycles: error"]
    K --> W["rewrite the deck<br/>cards commented out, MPC = sid, MPC* cards"]
```

## The patterns

| Pattern | Where | Why |
|---|---|---|
| **Facade** | `ncmproj.api.connect`, `replace_bconect`, `replace_tie` | one documented entry point hides meshes, factories, corrections and diagnostics |
| **Strategy** | `InterpolationStrategy` (projection, RBF, mortar, lumped mortar, WACA), used by `InterfaceOperator` | interchangeable ways of building Π with one interface: `build(slave, master)` |
| **Registry + Factory** | `@register("name")`, `make_strategy`, `make_correction` | strategies are chosen by name or dict, and new ones plug in without touching the core |
| **Decorator** | `WACAStrategy(base=...)` | WACA wraps *any* base strategy: $M_2^{-1} S_2\, \Pi_{\text{base}}\, S_1^{-1} M_1$ |
| **Strategy + Composite** | `Correction`, `KinematicCorrection`, `StaticCorrection`, `Pipeline` | corrections are interchangeable and chain in sequence |
| **Command** | `Correction.apply(Pi, slave, master)` | a correction is a reusable operation on an operator |
| **Flyweight** | `ElementType` (`point`, `line2`, `tri3`, `quad4`, `tet4`, `hex8`) | one shared object per element type: shape functions, quadrature, faces |
| **Result object** | `InterfaceOperator`, `ConversionResult` | keeps what was built and how, to apply, check, export, rebuild and differentiate |
| **Context manager** | `with ncmproj.backend.use("python"):` | scoped backend choice (a `ContextVar`, safe across threads and tasks) |
| **Data classes** | `Diagnostic`, `MPCEquation`, `ElementBlock`, `Projection` | plain records |

```{mermaid}
classDiagram
    class InterfaceOperator {
      matrix
      diagnostics
      interpolate(u_master)
      transfer(f_slave)
      check()
      mpc_equations()
      derivative()
    }
    class InterpolationStrategy {
      <<abstract>>
      build(slave, master)
      freeze(slave, master)
    }
    class Correction {
      <<abstract>>
      apply(Pi, slave, master)
    }
    InterfaceOperator o-- InterpolationStrategy
    InterfaceOperator o-- Correction
    InterfaceOperator --> InterfaceMesh : slave, master
    InterpolationStrategy <|-- ProjectionStrategy
    InterpolationStrategy <|-- RBFStrategy
    InterpolationStrategy <|-- MortarStrategy
    InterpolationStrategy <|-- LumpedMortarStrategy
    InterpolationStrategy <|-- WACAStrategy
    WACAStrategy o-- InterpolationStrategy : base
    Correction <|-- KinematicCorrection
    Correction <|-- StaticCorrection
    Correction <|-- Pipeline
    Pipeline o-- Correction : steps
```

## Extending the package

A new strategy subclasses `InterpolationStrategy` and registers itself under a name. A new
correction subclasses `Correction` and composes with the built-in ones in a `Pipeline`:

```{literalinclude} ../examples/custom_strategy.py
:language: python
```

Rules for a strategy:

- `build(slave, master)` returns a node-level matrix (`n_slave × n_master`, dense or sparse).
  The operator expands it to the 3 translational DOFs.
- `freeze(slave, master)` returns a copy whose mesh-dependent parameters are fixed, for
  example the RBF radius. `InterfaceOperator.rebuild` and the derivatives rely on it.
- A strategy that reads `feature_angle` or `detour_ratio` receives the values given to
  `connect`.

A correction gets and returns the DOF-level operator (`3 n_slave × 3 n_master`). The
kernels it can reuse are in `ncmproj.kernels`: row constraints, kinematic bases, the
equilibrated stress states and the constrained solvers.
