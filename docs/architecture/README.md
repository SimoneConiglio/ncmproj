# ncmproj — architecture review (ArchLens)

Static review of `src/ncmproj` (Python) and `cpp/ncm_core.cpp` (C++) with
[ArchLens](https://github.com/SimoneConiglio/archlens) 0.x, plus an import-graph
analysis. The interactive report is in [`archlens/index.html`](archlens/index.html)
(open it from disk: class diagrams per package / module, pattern pages).

Regenerate:

```bash
pip install 'archlens[cpp]'            # from github.com/SimoneConiglio/archlens
cp -r cpp src/ncmproj/cpp              # temporarily, to include the C++ core
archlens src/ncmproj -o docs/architecture/archlens -t "ncmproj architecture"
```

## 1. Size

28 modules, 30 classes, ~3 600 non-blank lines of Python, 1 C++ translation unit
(12 free functions, no class). Two layers coexist:

| Layer | Modules | LOC | Role |
|---|---|---|---|
| **Object-oriented API** (v0.4) | `api`, `mesh`, `strategies/*`, `corrections`, `interface_operator`, `derivatives`, `io/nastran`, `backend` | ~1 900 | public API: meshes of any dimension, strategies, corrections, operator, decks |
| **Paper reproduction / reference** (v0.1–0.3) | `operators`, `moment_correction`, `patch_correction`, `local_correction`, `interface`, `coupling`, `fem`, `metrics`, `benchmark`, `dynamics`, `dynamic_benchmark` | ~1 500 | functional implementations on quad surfaces, hex8 FEM, benchmarks |

Largest modules: `io/nastran` (748 LOC, 39 functions), `mesh` (328), `benchmark` (327),
`patch_correction` (289).

## 2. Design patterns

ArchLens on the code as it is finds **Factory Method** (`InterpolationStrategy.build()`
deferred to 5 strategies), **Command** + **Interface** (`Correction.apply()` with 3
implementations) and 4 **data classes** (`ElementBlock`, `Projection`, `MPCEquation`,
`Config`, the last one frozen).

It misses most of the intended design because the attributes that carry it have **no
type annotation** (ArchLens cannot infer `self.strategy = strategy.freeze(...)`). With 6
annotations added on a copy of the code (`InterfaceOperator.strategy / correction /
slave / master`, `WACAStrategy.base`, `Pipeline.steps`, `OperatorDerivative.op`,
`InterfaceMesh.blocks`), ArchLens recovers 6 more relations and the patterns below:

| Pattern | Participants | Confidence | Found without annotations |
|---|---|---|---|
| Strategy | `InterfaceOperator` (context) → `InterpolationStrategy` (5 concrete) | 0.85 | no |
| Strategy | `InterfaceOperator` → `Correction` (3 concrete) | 0.85 | no |
| Decorator | `WACAStrategy` wraps an `InterpolationStrategy` in `base`, forwards `build()` / `freeze()` | 0.90 | no |
| Composite | `Pipeline` holds `steps: list[Correction]` and iterates over them | 0.90 | no |
| Command | `Correction.apply()`; `InterfaceOperator` as invoker | 0.70 | yes (0.55, no invoker) |
| Factory Method | `InterpolationStrategy.build()` | 0.80 | yes |

Not detectable by ArchLens (module-level code), but present:

* **Registry + Factory** — `strategies/base.py`: `_REGISTRY`, the `@register(...)`
  class decorator and `make_strategy(spec)`; `corrections.make_correction(spec)`.
* **Facade** — `api.connect(...)` and the mesh constructors.
* **Flyweight** — one `ElementType` instance per element type (`ELEMENT_TYPES`).
* **Prototype** — `InterpolationStrategy.freeze()` deep-copies a strategy with its
  geometry-dependent parameters fixed.

The "Factory Method" label on the strategies is a false positive of the heuristic:
`build()` returns a matrix, not an object of a product hierarchy; the role is Strategy.

## 3. Dependencies between modules

```
api ─► corrections ─► moment_correction, patch_correction, local_correction   (legacy)
 │  └─► strategies ─► mesh ─► backend ─► _core (C++)
 └─► interface_operator ─► derivatives ─► strategies
io.nastran ─► api, mesh
benchmark, dynamics ─► coupling, interface, operators, fem, ... (legacy only)
```

Findings:

1. **New layer depends on the legacy layer.** `corrections` imports
   `moment_correction`, `patch_correction` and `local_correction`
   (`affine_constraint_matrix`, `equilibrated_linear_states`, `two_sided_solve`,
   `_two_sided_core`). The legacy modules are therefore not optional: they are the
   numerical kernel of the public corrections.
2. **Private names cross module boundaries** (6 imports): `corrections` ←
   `local_correction._two_sided_core`, `mesh._subdivided_rule`;
   `local_correction` ← `patch_correction._row_matrix`, `_VOIGT`;
   `dynamic_benchmark` ← `benchmark._domain`. They are de facto public APIs without
   the stability of one.
3. **Inverted layering in I/O.** `io/nastran.replace_bconect / replace_tie` call
   `api.connect`: the file-format layer depends on the high-level facade.
4. **Duplications between the two layers**: `interface.Surface` (quads only) and
   `mesh.InterfaceMesh` (any element type); `operators.mortar_mass` and
   `strategies.mortar.coupling_mass`; `local_correction.radius_patterns` and
   `corrections.radius_patterns`; `operators.rbf/esf/wrm/waca` and the strategies
   (kept equal by `test_strategies_match_legacy_functions`).
5. **Global mutable state**: `backend._MODE` (process-wide backend choice), the
   strategy `_REGISTRY` (expected for a registry), and `replace_tie.skipped` /
   `replace_bconect.skipped` (results stored as function attributes).

## 4. Hot spots

* **`io/nastran.py` (748 LOC)**: one module does lexing (`_logical_cards`, fields,
  reals), the model (`BulkModel`: 13 dictionaries, OptiStruct SET resolution, surface /
  edge / volume extraction), writing (`write_mpc`, `write_rbe3`) and two deck
  conversions (`replace_bconect`, `replace_tie`, with case-control rewriting).
  `BulkModel` is close to a god class.
* **`mesh.py` (328 LOC, 44 functions)**: element types, meshes, projection, mass and
  quadrature in one module; cohesive, but the element types could live apart.
* **C++ core**: flat free functions behind a tagged `enum ET` switch — fine at this size;
  a per-element-type template would be the next step if more elements are added.

## 5. Recommendations (by value / effort)

| # | Action | Effort | Effect |
|---|---|---|---|
| 1 | Annotate the attributes that carry the design (the 8 above, then the public classes) | low | ArchLens (and IDEs, mypy) see the Strategy / Decorator / Composite structure; documents the API |
| 2 | Move the numerical kernels used by `corrections` (`constraint_matrix`, `affine_constraint_matrix`, `two_sided_solve`, `_two_sided_core`, `equilibrated_linear_states`, `kinematic_basis`) into a `ncmproj.kernels` module with public names | medium | removes the new → legacy dependency and the private imports |
| 3 | Split `io/nastran.py` into `io/fields.py` (lexer), `io/model.py` (`BulkModel`), `io/optistruct.py` (SET / SURF / TIE resolution), `io/writers.py` (MPC / RBE3), `io/convert.py` (`replace_bconect`, `replace_tie`) | medium | smaller modules; the conversions, not the model, depend on `api` |
| 4 | Return a result object from `replace_*` (`ConversionResult(operators, skipped, warnings)`) instead of function attributes | low | no hidden global state |
| 5 | Move the paper reproduction (`operators`, `interface`, `coupling`, `fem`, `benchmark`, `dynamics`, ...) under `ncmproj.paper` (or `ncmproj.legacy`), re-implemented on `InterfaceMesh` where it is kept | high | one mesh class, one implementation per method |
| 6 | Make the backend choice a context manager / parameter (`with ncm.backend.use("cpp"):`) | low | no process-wide switch in tests and threads |

The `archlens/` folder is generated from the code as it is (without the annotations of
recommendation 1).
