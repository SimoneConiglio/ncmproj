---
title: 'ncmproj: tying non-matching finite element meshes with a priori conservation of moments'
tags:
  - Python
  - finite elements
  - non-matching meshes
  - mesh tying
  - mortar methods
  - structural mechanics
  - Nastran
authors:
  - name: Simone Coniglio
    orcid: 0000-0000-0000-0000  # TODO: the author's ORCID
    affiliation: 1
affiliations:
  - name: TODO, the author's institution, Country
    index: 1
date: 10 December 2026
bibliography: paper.bib
---

# Summary

Large structural finite element models are assembled from parts meshed independently: a
stiffener on a skin panel, a fuselage section on the next, a beam on a shell, a solid
fitting on a plate. Their meshes do not match along the interfaces, and they must be tied
by a linear operator $\Pi$. With $u_m$ and $u_s$ the nodal displacements of the master and
slave interface nodes, and $f_m$ and $f_s$ the nodal forces on them, $\Pi$ gives the slave
displacements from the master ones, $u_s = \Pi\, u_m$, and transfers the slave forces back
to the master, $f_m = \Pi^T f_s$.
Commercial solvers provide such ties (RBE3 elements, surface-to-surface glue, tied
contact), but their operators are not documented, cannot be inspected and are not
conservative in general: the resultant moment of the transferred forces is not the moment
of the original ones, which biases the loads that sizing relies on.

`ncmproj` builds this operator explicitly, inspects it and writes it back as standard
multi-point constraints. It implements the strategies compared by @Coniglio2018: node
projection, radial basis function interpolation [@Wendland1995; @Beckert2001], the mortar
method [@Bernardi1994; @Puso2004], INTERNODES [@Deparis2016] and the Weighted Average
Continuity Approach (WACA), with the a priori moment correction of @Coniglio2018, which
makes any of them transfer forces and moments exactly. It ties node, line and surface
slaves to line, surface and solid masters, and connects to MSC Nastran and Altair OptiStruct decks.

# Statement of need

Mesh tying is a building block of structural analysis, sizing and optimisation, yet the
open tools that compute interface operators target other needs. Coupling libraries such as
preCICE [@Chourdakis2022] map fields between solvers in multi-physics simulations, without
the conservation of moments a structural tie needs, and finite element frameworks provide
mortar methods inside their own solvers only. An engineer who wants to replace the
non-conservative glue of a commercial deck, or a researcher who wants to compare tying
strategies on the same interfaces, has no open tool that computes, checks and exports the
operator itself.

`ncmproj` fills that gap. It is intended for structural engineers, who use it on existing
decks, and for researchers in computational mechanics, who use it to study and compare
interface operators. It was used to reproduce every benchmark of @Coniglio2018 and to
study the extensions documented with the package.

# Functionality

- **Strategies.** Node projection, RL-RBF, mortar and lumped mortar, INTERNODES and WACA
  (a decorator over any base strategy) build a node-level operator.
- **Corrections.** They act on the DOF-level operator and are composed in a pipeline:
  - *rigid rows*, the moment correction of @Coniglio2018: each row becomes the closest
    one that transfers the resultant and the moment about its slave node (a 6 x 6 system
    per node);
  - *affine rows*: every constant-strain motion passes exactly, a kinematic patch test
    for flat interfaces;
  - *two-sided corrections* (`rigid+static`, `rigid+bending`): the rows above plus
    columns that transfer the consistent forces of the 6 constant or the 21 linear
    self-equilibrated stress states exactly, integrated on each side or on the common
    surface; in dense form they give the closest operator satisfying both sets;
  - *local form*: every correction is restricted to a pattern of master nodes around
    each slave node, which keeps $\Pi$ sparse and its cost linear in the size of the
    interface; the two-sided problems are then solved matrix-free.
- **Geometry.** Feature edges split a master surface into smooth patches, and a detour
  test drops the stencil terms that would jump across a gap, so that U profiles, fillets
  and facing flanges are tied to the right side. A slave can be tied to several masters,
  and a diagnostic pass logs the dangerous situations (gaps, unmatched nodes, a master
  finer than the slave) before the operator is built.
- **Rotations.** Where the grid points carry rotations (shells, beams), they are tied
  by the node operator, without the moment correction, independently of the translations;
  a node slave is a stick node.
- **Derivatives.** The derivatives of $\Pi$ with respect to the node coordinates are
  available matrix-free, in forward and reverse mode, for shape and layout optimisation.
- **Interfaces with solvers.** MSC Nastran `BCONECT` and OptiStruct `TIE` definitions
  are converted into `MPC` cards; the operators are also available as SciPy sparse
  matrices.
- **Performance.** The kernels have an optional C++/OpenMP backend; a pure-Python fallback
  gives the same results. Wheels are published on PyPI for Linux, Windows and macOS.

The documentation describes the theory, the architecture and the reproduction of the
paper's benchmarks, and the test suite checks every operator against analytical
references (conservation, patch tests, finite differences of the derivatives).

# Acknowledgements

TODO.

# References
