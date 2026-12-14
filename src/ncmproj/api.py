"""High-level API.

The whole library behind three calls::

    import ncmproj as ncm

    op = ncm.connect(master, slave)                       # sensible defaults
    op = ncm.connect(master, slave, method="mortar", correction="rigid+static")
    u_s = op.interpolate(u_m);  f_m = op.transfer(f_s);  op.check()

    model = ncm.read_deck("model.bdf")
    op = ncm.connect(model.surface(pids=[1]), model.surface(pids=[2]))
    ncm.write_mpc(op, "glue.bdf", sid=100)

    ncm.replace_bconect("in.bdf", "out.bdf", method="mortar", correction="rigid")

Interface types are inferred from the topological dimension of the meshes:

================  ==================================  ==============================
slave \\ master    1D (lines)                          2D (surfaces) / 3D (solids)
================  ==================================  ==============================
0D (nodes)        node-to-line                        node-to-surface / -in-volume
1D (lines)        line-to-line (shell edge to beam,   line-to-surface (shell edge
                  shell edge to shell edge)           on shell, beam on solid face)
2D (surfaces)     --                                  surface-to-surface (glue)
================  ==================================  ==============================
"""
from __future__ import annotations

from .corrections import Correction, make_correction
from .interface_operator import InterfaceOperator
from .mesh import InterfaceMesh
from .strategies import make_strategy

#: default strategy per (slave dim, master dim)
#: Default strategy by (slave dim, master dim), with the default rigid moment
#: correction: mortar for line and surface slaves, the closest-point projection for
#: node slaves (nothing to integrate). The supported pairs are the keys.
DEFAULTS = {
    (0, 1): "projection", (0, 2): "projection", (0, 3): "projection",
    (1, 1): "mortar", (1, 2): "mortar", (1, 3): "mortar",
    (2, 2): "mortar", (2, 3): "mortar",
}


def connect(master: InterfaceMesh, slave: InterfaceMesh, method=None, correction="rigid",
            local=True, rings=3, integration="common", feature_angle=30.0,
            detour_ratio=1.5, diagnose=True, search=None, label="",
            **strategy_options) -> InterfaceOperator:
    """Build the interface operator tying ``slave`` to ``master``.

    Parameters
    ----------
    master, slave : :class:`~ncmproj.mesh.InterfaceMesh` (0D, 1D, 2D; 3D master),
        or a list of meshes sharing a node numbering, merged by
        :meth:`~ncmproj.mesh.InterfaceMesh.merge`: a slave tied to several
        masters (a T junction, a BCONECT with several IDMA) is tied once to
        their union, each slave node to the master nearest to it (a junction
        at an angle is split by the feature edges).
    method : strategy name (``"waca"``, ``"mortar"``, ``"rbf"``, ``"projection"``,
        ``"lumped-mortar"``, or ``"internodes"``, which returns an
        :class:`~ncmproj.internodes.InternodesOperator` that cannot be written into
        a deck, see :func:`ncmproj.internodes.internodes`), a dict ``{"name": ..., **options}`` or an
        :class:`~ncmproj.strategies.InterpolationStrategy`. Default depends on
        the interface type (see :data:`DEFAULTS`).
    correction : ``None``, ``"rigid"`` (a priori moment correction, default),
        ``"affine"``, ``"rigid+static"``, ``"rigid+bending"``, a
        :class:`~ncmproj.corrections.Correction` or a list (pipeline).
        Static / bending columns need a 2D-2D interface.
    local : sparse (pattern-restricted) corrections, linear cost (default).
    rings : pattern radius in element sizes for local corrections.
    integration : ``"common"`` (slave facets, as mortar) or ``"own"`` for the
        traction columns.
    feature_angle : feature-edge angle (degrees) splitting a 2D master into
        smooth patches; RBF / WACA stencils and correction patterns of a slave
        node stay on the patches nearest to it (U / L profiles, boxes, narrow
        gaps between facing flanges). ``None`` disables it.
    detour_ratio : a master node inside an RBF support or a correction pattern
        is dropped when its distance along the master exceeds this ratio x its
        straight distance (a stencil jumping across a gap, e.g. a U profile
        with filleted corners, which feature edges do not split). ``None``
        disables it.
    diagnose : look for dangerous situations before building (gaps, unmatched
        nodes, graded or finer master, narrow gaps, ...), log them on the
        ``"ncmproj"`` logger and keep them on ``operator.diagnostics``
        (:mod:`ncmproj.diagnostics`).
    search : distance beyond which a slave node is reported unmatched
        (default half of the master element size).
    label : prefix of the logged messages (e.g. the card being converted).
    **strategy_options : passed to the strategy factory (e.g. ``base="mortar"``
        for WACA, ``radius_factor=4`` for RBF, ``tol=1.0`` for projection).

    Returns
    -------
    :class:`~ncmproj.interface_operator.InterfaceOperator`
    """
    if isinstance(master, (list, tuple)):
        master = InterfaceMesh.merge(master, name="+".join(m.name for m in master if m.name))
    if isinstance(slave, (list, tuple)):
        slave = InterfaceMesh.merge(slave, name="+".join(m.name for m in slave if m.name))
    key = (slave.dim, master.dim)
    if key not in DEFAULTS:
        raise ValueError(f"unsupported connection: {slave.dim}D slave on {master.dim}D master "
                         f"(supported: {sorted(DEFAULTS)})")
    name = method or DEFAULTS[key]
    if isinstance(name, str) and name.lower() == "internodes":
        from .internodes import internodes
        return internodes(master, slave, correction=correction, **strategy_options)
    if feature_angle != 30.0 and isinstance(name, str) and name.lower() in ("rbf", "rl-rbf"):
        strategy_options.setdefault("feature_angle", feature_angle)
    strategy = make_strategy(name, **strategy_options)
    _set_feature_angle(strategy, feature_angle, detour_ratio)
    corr = correction if isinstance(correction, Correction) else \
        make_correction(correction, local=local, rings=rings, integration=integration, feature_angle=feature_angle,
                        detour_ratio=detour_ratio)
    if corr is not None and slave.dim < 2 and _needs_2d(corr):
        raise ValueError("static/bending corrections need a 2D-2D interface; use correction='rigid'")
    diags = []
    if diagnose:
        from .diagnostics import inspect, log
        diags = inspect(master, slave, strategy, corr, search=search, detour_ratio=detour_ratio,
                        feature_angle=feature_angle)
        log(diags, label)
    op = InterfaceOperator(slave, master, strategy, corr)
    op.diagnostics = diags
    return op


def _set_feature_angle(strategy, angle, detour_ratio=1.5):
    """Propagate the feature angle and detour ratio to the RBF strategies (also inside WACA)."""
    if hasattr(strategy, "feature_angle"):
        strategy.feature_angle = angle
    if hasattr(strategy, "detour_ratio"):
        strategy.detour_ratio = detour_ratio
    if hasattr(strategy, "base"):
        _set_feature_angle(strategy.base, angle, detour_ratio)


def _needs_2d(corr):
    from .corrections import Pipeline, StaticCorrection
    if isinstance(corr, Pipeline):
        return any(_needs_2d(c) for c in corr.steps)
    return isinstance(corr, StaticCorrection)


# convenience constructors --------------------------------------------------
def surface(coords, quads=None, tris=None, node_ids=None, name=""):
    """2D interface mesh from coordinates and quad / triangle connectivity."""
    blocks = {}
    if quads is not None and len(quads):
        blocks["quad4"] = quads
    if tris is not None and len(tris):
        blocks["tri3"] = tris
    return InterfaceMesh(coords, blocks, node_ids, name)


def line(coords, segments=None, node_ids=None, name=""):
    """1D interface mesh (beam line, shell edge). Default: a polyline."""
    n = len(coords)
    segments = [[i, i + 1] for i in range(n - 1)] if segments is None else segments
    return InterfaceMesh(coords, {"line2": segments}, node_ids, name)


def nodes(coords, node_ids=None, name=""):
    """0D interface (node-to-surface / node-to-line connections)."""
    return InterfaceMesh.points(coords, node_ids, name)


def volume(coords, hexes=None, tets=None, node_ids=None, name=""):
    """3D master mesh (solid elements) for 0D / 1D -> 3D connections."""
    blocks = {}
    if hexes is not None and len(hexes):
        blocks["hex8"] = hexes
    if tets is not None and len(tets):
        blocks["tet4"] = tets
    return InterfaceMesh(coords, blocks, node_ids, name)
