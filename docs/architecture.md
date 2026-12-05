# Architecture

The package has three parts: the object-oriented API (meshes, strategies, corrections,
operator, derivatives, diagnostics), the deck I/O (an independent Nastran / OptiStruct parser
and writer) and the paper reproduction (`ncmproj.paper`). Dependencies go one way: `api` →
`corrections`, `strategies`, `interface_operator` → `kernels`, `mesh` → `backend`;
`io.convert` → `api`; `paper` → `kernels` only.

The interactive ArchLens report (`archlens/index.html` next to these pages,
`docs/architecture/archlens_standalone/` in the repository) (class diagrams per package and
module, design patterns) is served with this documentation.

```{include} architecture/README.md
:heading-offset: 1
:relative-docs: architecture/
:relative-images:
```
