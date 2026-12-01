# ncmproj — architecture review (ArchLens)

Static review of `src/ncmproj` (Python) and `cpp/ncm_core.cpp` (C++) with
[ArchLens](https://github.com/SimoneConiglio/archlens) 0.x, plus an import-graph
analysis. The interactive report is in [`archlens/index.html`](archlens/index.html)
(open it from disk: class diagrams per package / module, pattern pages). The pages load
`archlens/assets/`; [`archlens_standalone/`](archlens_standalone/index.html) holds the same
pages with the CSS and scripts inlined, which open on their own.

Regenerate (on a copy of the package that includes the C++ core):

```bash
pip install 'archlens[cpp]'            # from github.com/SimoneConiglio/archlens
mkdir -p /tmp/ncm && cp -r src/ncmproj /tmp/ncm/ && cp -r cpp /tmp/ncm/ncmproj/cpp
archlens /tmp/ncm/ncmproj -o docs/architecture/archlens -t "ncmproj architecture"
```

**Status: all six recommendations of section 5 are applied** (v0.5). Sections 3 and 4
describe the code before and after them.

## 1. Size

37 modules, 33 classes, ~3 700 non-blank lines of Python, 1 C++ translation unit
(12 free functions). Three parts:

| Part | Modules | Role |
|---|---|---|
| **Object-oriented API** | `api`, `mesh`, `strategies/*`, `corrections`, `kernels`, `interface_operator`, `derivatives`, `backend` | meshes of any dimension, strategies, corrections, operator, derivatives |
| **Deck I/O** | `io/fields`, `coords`, `cards`, `optistruct`, `model`, `writers`, `convert` (+ `nastran` facade) | independent Nastran / OptiStruct parser and writer, BCONECT / TIE conversion |
| **Paper reproduction** | `paper/*` (11 modules) | reference implementations on quad surfaces, hex8 FEM, benchmarks |

Largest modules: `mesh` (328 LOC), `paper/benchmark` (327), `io/model` (227),
`paper/patch_correction` (221); before the split, `io/nastran.py` had 748.

## 2. Design patterns

ArchLens on the current code (the attributes that carry the design are annotated since
recommendation 1 was applied) finds:

| Pattern | Participants | Confidence |
|---|---|---|
| Strategy | `InterfaceOperator` (context) → `InterpolationStrategy` (5 concrete) | 0.85 |
| Strategy | `InterfaceOperator` → `Correction` (3 concrete) | 0.85 |
| Decorator | `WACAStrategy` wraps an `InterpolationStrategy` in `base`, forwards `build()` / `freeze()` | 0.90 |
| Composite | `Pipeline` holds `steps: list[Correction]` and iterates over them | 0.90 |
| Command | `Correction.apply()` (3 implementations) | 0.70 |
| Factory Method | `InterpolationStrategy.build()` (false positive, see below) | 0.80 |
| Context Manager | `backend.use` | 1.0 |
| Interface, Data Class | `Correction`; `ElementBlock`, `Projection`, `MPCEquation`, `Config` (frozen) | 1.0 |

Before the annotations, ArchLens found only the Factory Method, the Command and the
idioms: the Strategy, Decorator and Composite were invisible because
`self.strategy = strategy.freeze(...)`, `self.base = make_strategy(base)` or
`self.steps = list(steps)` carry no type.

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

Now (v0.5):

```
api ─► corrections ─► kernels, mesh ─► backend ─► _core (C++)
 │  └─► strategies ─► mesh
 └─► interface_operator ─► derivatives ─► strategies
io.convert ─► api, io.model ─► io.optistruct, io.cards, io.coords, io.fields, mesh
paper.* ─► kernels                       (the API never imports paper)
```

No module imports a private name of another module, and only `io.convert` (the
contact conversion) uses the `api` facade.

Before (v0.4), the review found:

1. **The new layer depended on the legacy layer**: `corrections` imported
   `moment_correction`, `patch_correction` and `local_correction`. *Fixed*: the shared
   numerics are in `ncmproj.kernels` (`constraint_matrix`, `affine_constraint_matrix`,
   `row_matrix`, `kinematic_basis`, `VOIGT`, `equilibrated_linear_states`,
   `two_stage_row_correction`, `two_sided_solve`, `two_sided_lsmr`, `node_dofs`).
2. **Private names crossed module boundaries** (6 imports). *Fixed*: they are public
   kernels, `mesh.subdivided_rule` and `paper.benchmark.domain`.
3. **Inverted layering in I/O**: the file-format code called `api.connect`. *Fixed*:
   confined to `io.convert`; reading and writing (`io.model`, `io.writers`) do not.
4. **Duplications between the two layers** (`Surface` / `InterfaceMesh`, two mortar
   coupling matrices, two `radius_patterns`, paper operators / strategies). *Contained*:
   the paper copies are in `ncmproj.paper`, kept as the reference implementations the
   strategies are tested against; the API does not use them.
5. **Global mutable state**. *Fixed*: `ContextVar` backend with a scoped
   `with backend.use(...)`; `ConversionResult` instead of function attributes.

## 4. Hot spots

* `io/nastran.py` (748 LOC, model + lexer + OptiStruct + writers + conversions) is split
  into seven modules of 30–230 LOC; `nastran.py` is a 40-line compatibility facade.
* `mesh.py` (328 LOC) stays the largest module of the API: element types, meshes,
  projection, mass and quadrature; cohesive, splittable if more element types come.
* The C++ core is flat free functions behind a tagged `enum ET` switch; fine at this size.

## 5. Recommendations (by value / effort)

Status: **all done**. 1, 4 and 6 in v0.4.x; 2, 3 and 5 in v0.5 (`ncmproj.kernels`, the
`io` split, `ncmproj.paper`). For 5, the paper code was moved, not re-implemented on
`InterfaceMesh`: it stays the reference the strategies are tested against.

| # | Action | Effort | Effect |
|---|---|---|---|
| 1 | Annotate the attributes that carry the design (the 8 above, then the public classes) | low | ArchLens (and IDEs, mypy) see the Strategy / Decorator / Composite structure; documents the API |
| 2 | Move the numerical kernels used by `corrections` (`constraint_matrix`, `affine_constraint_matrix`, `two_sided_solve`, `_two_sided_core`, `equilibrated_linear_states`, `kinematic_basis`) into a `ncmproj.kernels` module with public names | medium | removes the new → legacy dependency and the private imports |
| 3 | Split `io/nastran.py` into `io/fields.py` (lexer), `io/model.py` (`BulkModel`), `io/optistruct.py` (SET / SURF / TIE resolution), `io/writers.py` (MPC / RBE3), `io/convert.py` (`replace_bconect`, `replace_tie`) | medium | smaller modules; the conversions, not the model, depend on `api` |
| 4 | Return a result object from `replace_*` (`ConversionResult(operators, skipped, warnings)`) instead of function attributes | low | no hidden global state |
| 5 | Move the paper reproduction (`operators`, `interface`, `coupling`, `fem`, `benchmark`, `dynamics`, ...) under `ncmproj.paper` (or `ncmproj.legacy`), re-implemented on `InterfaceMesh` where it is kept | high | one mesh class, one implementation per method |
| 6 | Make the backend choice a context manager / parameter (`with ncm.backend.use("cpp"):`) | low | no process-wide switch in tests and threads |

The `archlens/` folder is generated from the current code.

## 6. Review after the detour test, diagnostics and shared slaves (2026-12-01)

ArchLens on the current code: 39 modules, 34 classes, 31 relations; ~4 240 non-blank lines
of Python. Patterns found (unchanged design, one new data class):

| Pattern | Participants | Confidence |
|---|---|---|
| Strategy | `InterfaceOperator` → `InterpolationStrategy` (5 concrete) | 0.85 |
| Strategy | `InterfaceOperator` → `Correction` (3 concrete) | 0.85 |
| Decorator | `WACAStrategy` over `InterpolationStrategy` | 0.90 |
| Composite | `Pipeline` of `Correction`s | 0.90 |
| Factory | `InterpolationStrategy` registry (`make_strategy`) | 0.80 |
| Command | `Correction.apply` | 0.70 |
| Context manager | `backend.use` | 1.00 |
| Data classes | `Diagnostic` (new), `MPCEquation`, `ElementBlock`, `Projection`, `paper.benchmark.Config` | 1.00 |

No top-level import cycle. The new modules sit low in the layers: `features` and
`diagnostics` import only `mesh` (and `features`); `api` and `io.convert` import
`diagnostics`.

Recommendations (not yet applied):

1. **Duck typing across the strategy boundary.** `diagnostics._uses_rbf` / the support
   radius lookup and `api._set_feature_angle` walk `strategy.base` and test attributes
   (`radius`, `feature_angle`, `detour_ratio`) or class names. A small protocol on
   `InterpolationStrategy` (`support_radius(master) -> float | None`,
   `configure(feature_angle=..., detour_ratio=...)`, overridden by RBF and forwarded by the
   WACA decorator) would remove the `hasattr` / name checks.
2. **`io/convert.py` has three jobs** (307 lines): deck rewriting, grouping of cards with
   shared slaves, MPC dependency checks. Move `_connect_pairs` and `_check_dependencies` to
   `io/dependencies.py`.
3. **`mesh.py` is the largest module** (380 lines): the element types (`ElementType` and
   its flyweights) could move to `elements.py`, leaving `InterfaceMesh` (with `merge`,
   `subset`, projection) in `mesh.py`.
4. **One warning channel.** Conversions still issue `UserWarning` and log the same message;
   the strategies and corrections log through `diagnostics`. Keep the `UserWarning`s for
   compatibility, but document the logger as the primary channel.
