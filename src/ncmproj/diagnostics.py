"""A priori diagnostics: dangerous situations spotted before building an operator.

:func:`inspect` looks at the two meshes (and the strategy / correction about to
be used) and returns a list of :class:`Diagnostic`; :func:`ncmproj.connect`
runs it by default, logs every finding on the ``"ncmproj"`` logger and keeps
the list on ``InterfaceOperator.diagnostics``.

The logger follows the standard :mod:`logging` rules: the findings appear on
stderr with Python's default configuration (level WARNING); route them to a
file with, e.g.::

    import logging
    logging.basicConfig(filename="ncmproj.log", level=logging.INFO)

Situations detected (code, level):

``unmatched`` (WARNING)
    slave nodes farther from the master than ``search`` (default half of the
    master element size): the operator extrapolates them.
``gap`` (INFO, WARNING above 0.2 element)
    a geometric gap between the surfaces (a fillet glued to a sharp corner,
    offset mid-surfaces): an error of the order of gap / size that no
    operator removes; a deck conversion needs a search distance above it.
``graded_master`` (WARNING for RBF / WACA)
    master edge lengths varying by more than ``MAX_SIZE_RATIO``: an ill
    conditioned RBF, amplified by the WACA averaging.
``master_finer`` (WARNING)
    the master is finer than the slave: the slave (dependent) side should be
    the finer one, else master modes are lost.
``narrow_gap`` (INFO, WARNING when the detour test is off)
    facing parts of the master within an RBF support / correction pattern of a
    slave node but reached only by a detour (a narrow U, two flanges).
``sharp_edges`` (INFO for WACA)
    feature edges on the master: WACA smooths the kinks at the corners.
``degenerate`` (WARNING)
    elements of zero length / area.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .mesh import InterfaceMesh

LOGGER = logging.getLogger("ncmproj")

#: edge length ratio above which a master is called strongly graded (the
#: fillet study: 12 x gives RBF weights of +-2.8 and 40-64 % WACA error)
MAX_SIZE_RATIO = 6.0
#: gap / master element size reported as information, and as a warning
GAP_INFO, GAP_WARNING = 0.02, 0.2
#: master / slave size ratio below which the master is called finer
MASTER_FINER_RATIO = 0.5


@dataclass
class Diagnostic:
    """One finding: ``code`` (see the module doc), ``level`` (a :mod:`logging`
    level), a message, and the slave node indices concerned (may be empty)."""
    code: str
    level: int
    message: str
    nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    def __str__(self):
        return f"[{self.code}] {self.message}"


def _edges(mesh: InterfaceMesh) -> np.ndarray:
    e = [np.linalg.norm(mesh.x[b.conn] - np.roll(mesh.x[b.conn], 1, axis=1), axis=2).ravel()
         for b in mesh.blocks if b.etype.dim > 0 and b.conn.shape[1] > 1]
    return np.concatenate(e) if e else np.zeros(0)


def _strategy_name(strategy) -> str:
    if strategy is None:
        return ""
    if isinstance(strategy, str):
        return strategy.lower()
    return type(strategy).__name__.lower().replace("strategy", "")


def _uses_rbf(strategy) -> bool:
    s = strategy
    while s is not None:
        if _strategy_name(s) in ("rbf", "rl-rbf"):
            return True
        s = getattr(s, "base", None)
    return False


def inspect(master: InterfaceMesh, slave: InterfaceMesh, strategy=None, correction=None,
            search: float | None = None, detour_ratio: float | None = 1.5,
            feature_angle: float | None = 30.0) -> list[Diagnostic]:
    """Dangerous situations of a connection, found before building it."""
    out: list[Diagnostic] = []
    name = _strategy_name(strategy)
    is_waca, is_rbf = name == "waca", _uses_rbf(strategy)
    hm = master.element_size() if master.dim > 0 else None

    for side, mesh in (("master", master), ("slave", slave)):
        e = _edges(mesh)
        if len(e) and (e <= 1e-12 * max(e.max(), 1e-300)).any():
            out.append(Diagnostic("degenerate", logging.WARNING,
                                  f"{side} has {(e <= 1e-12 * e.max()).sum()} edge(s) of zero length"))

    if hm:
        d = master.project(slave.x).dist
        tol = search if search is not None else 0.5 * hm
        far = np.nonzero(d > tol)[0]
        if len(far):
            out.append(Diagnostic("unmatched", logging.WARNING,
                                  f"{len(far)} slave node(s) farther than {tol:.3g} from the master "
                                  f"(max {d.max():.3g}): extrapolated", far))
        gap = d[d <= tol]
        if len(gap) and gap.max() > GAP_INFO * hm:
            g = gap.max()
            out.append(Diagnostic("gap", logging.WARNING if g > GAP_WARNING * hm else logging.INFO,
                                  f"geometric gap up to {g:.3g} ({g / hm:.0%} of the master element size): "
                                  f"an error of that order remains; a deck conversion needs a search "
                                  f"distance above {g:.3g}", np.nonzero(d > GAP_INFO * hm)[0]))

        e = _edges(master); e = e[e > 0]
        if len(e) and e.max() > MAX_SIZE_RATIO * e.min():
            level = logging.WARNING if (is_rbf or is_waca) else logging.INFO
            out.append(Diagnostic("graded_master", level,
                                  f"master edge lengths vary by {e.max() / e.min():.1f} x (> {MAX_SIZE_RATIO:g})"
                                  + (": ill-conditioned RBF, amplified by WACA; prefer 'mortar' or "
                                     "'projection', or a graded master mesh" if level == logging.WARNING else "")))

        if slave.dim > 0 and slave.dim == master.dim:
            hs = slave.element_size()
            if hm < MASTER_FINER_RATIO * hs:
                out.append(Diagnostic("master_finer", logging.WARNING,
                                      f"master finer than slave ({hm:.3g} < {hs:.3g}): the dependent (slave) side "
                                      "should be the finer one; swap them"))

        if master.dim == 2 and (is_rbf or correction is not None):
            from .features import detour_nodes, smooth_patches
            radius = 3.0 * hm
            if is_rbf:
                s = strategy
                while s is not None and not hasattr(s, "radius"):
                    s = getattr(s, "base", None)
                if s is not None and not isinstance(s, str):
                    radius = s.radius(master)
            dropped = detour_nodes(master, slave.x, radius, 1.5)
            hit = np.array([j for j, x in enumerate(dropped) if len(x)], int)
            if len(hit):
                on = detour_ratio is not None
                out.append(Diagnostic("narrow_gap", logging.INFO if on else logging.WARNING,
                                      f"{len(hit)} slave node(s) see facing parts of the master within "
                                      f"{radius:.3g} reached only by a detour"
                                      + (" (dropped by the detour test)" if on else
                                         ": stencils couple across the gap; set detour_ratio"), hit))
            if is_waca and feature_angle is not None:
                n_patch = len(np.unique(np.concatenate(smooth_patches(master, feature_angle))))
                if n_patch > 1:
                    out.append(Diagnostic("sharp_edges", logging.INFO,
                                          f"master has {n_patch} smooth patches: WACA smooths the field at "
                                          "the sharp edges; 'mortar' or 'projection' keep the kinks"))
    return out


def log(diagnostics: list[Diagnostic], label: str = "") -> None:
    """Log the findings on the ``"ncmproj"`` logger."""
    prefix = f"{label}: " if label else ""
    for d in diagnostics:
        LOGGER.log(d.level, "%s%s", prefix, d)
