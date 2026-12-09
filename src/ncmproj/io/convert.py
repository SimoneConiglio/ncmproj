"""Conversion of glued contacts to MPCs: MSC Nastran BCONECT and OptiStruct TIE.

The only part of :mod:`ncmproj.io` that depends on :func:`ncmproj.api.connect`.
"""
import re

import numpy as np

from ..diagnostics import LOGGER
from ..mesh import InterfaceMesh
from .fields import nastran_float, parse_int
from .model import read_deck
from .optistruct import slave_has_rotations
from .writers import write_mpc


class ConversionResult(dict):
    """Result of :func:`replace_bconect` / :func:`replace_tie`.

    A ``{contact_id: InterfaceOperator}`` dictionary (the converted contacts)
    with the conversion report:

    * ``sid``: the MPC set written;
    * ``skipped``: ``{contact_id: reason}`` of the contacts left unchanged;
    * ``dofs``: ``{contact_id: [components]}`` of the tied DOFs (1-3
      translations, 4-6 rotations, the latter by the uncorrected node operator);
    * ``equations``: ``{contact_id: [MPCEquation]}`` as written;
    * ``warnings``: the messages of the conversion (also issued as
      :class:`UserWarning` and logged on the ``"ncmproj"`` logger);
    * ``diagnostics``: card id -> the a priori findings of its connection
      (:mod:`ncmproj.diagnostics`), also logged.
    """

    def __init__(self, sid):
        super().__init__()
        self.sid = sid
        self.skipped: dict = {}
        self.dofs: dict = {}
        self.equations: dict = {}         # card id -> MPC equations written
        self.warnings: list[str] = []
        self.merged: dict = {}            # card id -> id of the card whose operator includes it
        self.diagnostics: dict = {}       # card id -> list of Diagnostic (ncmproj.diagnostics)

    def warn(self, message):
        import warnings
        self.warnings.append(message)
        LOGGER.warning(message)
        warnings.warn(message, stacklevel=3)

    def __repr__(self):
        return (f"ConversionResult(sid={self.sid}, converted={sorted(self)}, skipped={self.skipped}, "
                f"{len(self.warnings)} warning(s))")


def _card_id(line):
    f = line.split(",") if "," in line else [line[:8], line[8:16]]
    try:
        return int(f[1])
    except (ValueError, IndexError):
        return None


def _prepare_pair(slave, master, tol, label, forced=()):
    """Restrict slave / master to the zone within ``tol``: (slave, master) or None."""
    from scipy.spatial import cKDTree
    d = master.project(slave.x).dist
    keep = (d <= tol) | np.isin(slave.node_ids, list(forced))
    near_miss = (~keep) & (d <= 3 * tol)
    if near_miss.any():
        LOGGER.warning("%s: %d slave grid point(s) just beyond the search distance %.3g (up to %.3g): "
                       "probably meant to be tied (a fillet or offset gap); raise the search distance",
                       label, near_miss.sum(), tol, d[near_miss].max())
    if not keep.any():
        return None
    slave = slave.subset(keep) if slave.dim and keep.sum() >= 3 else \
        InterfaceMesh.points(slave.x[keep], slave.node_ids[keep], slave.name)
    if slave.n == 0:
        return None
    near = cKDTree(slave.x).query(master.x)[0] <= tol + 2 * master.element_size()
    return slave, master.subset(near)


def _connect_pairs(ops, pairs, card, method, correction, kw):
    """Build the operators of the prepared pairs ``{card_id: (slave, master, tol)}``.

    Pairs whose slaves share grid points are connected once: a grid point may
    be dependent in one MPC equation only (Nastran and OptiStruct reject a DOF
    dependent twice), so the slaves and the masters of such a group are merged
    (:meth:`InterfaceMesh.merge`) and each slave point is tied to the master
    nearest to it. The operator is stored under the first card id; the others
    are listed in ``ops.merged``."""
    from ..api import connect
    ids = list(pairs)
    parent = {c: c for c in ids}

    def find(c):
        while parent[c] != c:
            c = parent[c]
        return c

    owner = {}
    for c in ids:
        for g in pairs[c][0].node_ids.tolist():
            if g in owner and find(owner[g]) != find(c):
                parent[find(c)] = find(owner[g])
            owner.setdefault(g, c)
    # the operators are stored under the first card id of a group: keep the deck order
    groups = {}
    for c in ids:
        groups.setdefault(find(c), []).append(c)
    for members in groups.values():
        first = members[0]
        if len(members) == 1:
            slave, master, tol = pairs[first]
            label = f"{card} {first}"
        else:
            counts = np.unique(np.concatenate([pairs[c][0].node_ids for c in members]), return_counts=True)[1]
            shared = counts[counts > 1]
            label = f"{card} {'+'.join(map(str, members))}"
            LOGGER.warning("%s: [shared_slave] %d slave grid point(s) belong to several %s cards: "
                           "the cards are connected once, to the union of their masters", label, len(shared), card)
            slave = InterfaceMesh.merge([pairs[c][0] for c in members], name=label)
            master = InterfaceMesh.merge([pairs[c][1] for c in members], name=label)
            tol = max(pairs[c][2] for c in members)
            dofs = {tuple(ops.dofs.get(c, (1, 2, 3))) for c in members}
            if len(dofs) > 1:
                ops.warn(f"{label}: merged cards tie different DOFs {sorted(dofs)}: their union is tied")
                ops.dofs[first] = sorted({d for t in dofs for d in t})
            for c in members[1:]:
                ops.merged[c] = first
        op = connect(master, slave, method=method, correction=correction, search=tol, label=label, **kw)
        ops[first] = op
        ops.diagnostics[first] = op.diagnostics


def _equations(ops, m, card):
    """MPC equations of every operator, with its tied components. Rotations
    (4-6) use the node operator without the correction, independently, for the
    slave points with rotational DOFs whose master points all have them."""
    rg = m.rotational_grids()
    missing = {}
    for cid, op in ops.items():
        dofs = ops.dofs.get(cid, [1, 2, 3])
        wants_rot = any(c > 3 for c in dofs)
        eqs = op.mpc_equations(rotations=wants_rot, slave_rotations=rg, master_rotations=rg)
        ops.equations[cid] = [e for e in eqs if e.comp in dofs]
        if wants_rot and op.rotations_skipped:
            missing[cid] = op.rotations_skipped
    if missing:
        ops.warn(f"{card} {sorted(missing)}: {sum(missing.values())} rotational slave DOF(s) not tied, their "
                 "master points have no rotation (solid elements): translations only there")


def _check_dependencies(ops, m):
    """A grid point dependent in an MPC must not be independent in a chain
    that leads back to it (a cycle: Nastran stops), and should not be the
    dependent of an MPC already in the deck. Chains are reported."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    eqs = [(e.slave, [g for g, _, _ in e.terms]) for cid, op in ops.items()
           for e in (ops.equations.get(cid) or op.mpc_equations())]
    existing = {t[0][0] for sid in m.mpcs for t in m.mpcs[sid] if t}
    dep = {s for s, _ in eqs}
    clash = sorted(dep & existing)
    if clash:
        ops.warn(f"grid points {clash[:10]}{' ...' if len(clash) > 10 else ''} are already dependent in an MPC "
                 "of the deck: dependent twice once both MPC sets are active")
    chained = sorted({g for _, ms in eqs for g in ms if g in dep})
    if not chained:
        return
    nodes = sorted(dep | {g for _, ms in eqs for g in ms})
    idx = {g: i for i, g in enumerate(nodes)}
    r = [idx[s] for s, ms in eqs for g in ms if g != s]
    c = [idx[g] for s, ms in eqs for g in ms if g != s]
    graph = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(nodes), len(nodes)))
    _, comp = connected_components(graph, directed=True, connection="strong")
    sizes = np.bincount(comp)
    selfloop = sorted({s for s, ms in eqs if s in ms})
    cyc = sorted({nodes[i] for i in range(len(nodes)) if sizes[comp[i]] > 1} | set(selfloop))
    if cyc:
        raise ValueError(f"circular MPC dependency through grid points {cyc[:20]}: a grid point is "
                         "(directly or through other tied points) dependent on itself; make it a master "
                         "point of one connection only")
    LOGGER.info("[chain] %d dependent grid point(s) are independent in another connection (MPC chain, "
                "solved by the solver): %s", len(chained), chained[:20])


def _rewrite_deck(deck_in, deck_out, m, ops, card, case_request=None):
    """Comment out the ``card`` entries replaced by ``ops`` (and the case-control
    ``case_request`` lines), add the MPC request at the global level of the case
    control (combined by MPCADD with an existing one) and write the MPCs before
    ENDDATA."""
    sid = ops.sid
    with open(deck_in) as fh:
        text = fh.read().splitlines()
    existing = sorted({int(x) for l in m.case for x in re.findall(r"^\s*MPC\s*=\s*(\d+)", l, re.I)})
    mpcadd = {}
    if existing:
        nxt = max(existing + [sid]) + 1
        for k in existing:
            mpcadd[k] = nxt; nxt += 1
    has_cend = any(l.strip().upper().startswith("CEND") for l in text)
    has_begin = any(l.strip().upper().startswith("BEGIN") and "BULK" in l.upper() for l in text)
    out, in_card = [], False
    section = "exec" if has_cend else ("case" if has_begin else "bulk")
    # A subcase request overrides the global one: the global request MPC = sid is always
    # added, unless a global request already exists (it is then combined by MPCADD).
    first_sub = next((i for i, l in enumerate(m.case) if l.strip().upper().startswith("SUBCASE")), len(m.case))
    global_done = any(re.match(r"\s*MPC\s*=", l, re.I) for l in m.case[:first_sub])
    if section == "bulk" and ops:
        ops.warn(f"no case control in {deck_in}: add 'MPC = {sid}' to the subcases yourself")
    for ln in text:
        u = ln.strip().upper()
        if section == "exec":
            out.append(ln)
            if u.startswith("CEND"):
                section = "case"
                if not global_done:
                    out.append(f"MPC = {sid}"); global_done = True
            continue
        if section == "case":
            if case_request and re.match(case_request, u) and ops:
                out.append("$ncmproj$ " + ln); continue
            mm = re.match(r"(\s*MPC\s*=\s*)(\d+)(.*)", ln, re.I)
            if mm and int(mm.group(2)) in mpcadd:
                out.append(f"{mm.group(1)}{mpcadd[int(mm.group(2))]}{mm.group(3)}"); continue
            # global level = before the first SUBCASE (OptiStruct decks without CEND)
            if not global_done and (u.startswith("SUBCASE") or (u.startswith("BEGIN") and "BULK" in u)):
                out.append(f"MPC = {sid}"); global_done = True
            if u.startswith("BEGIN") and "BULK" in u:
                section = "bulk"
            out.append(ln); continue
        if u.startswith(card) and (_card_id(ln) in ops or _card_id(ln) in ops.merged):
            in_card = True; out.append("$ncmproj$ " + ln); continue
        if in_card and (u.startswith("+") or u.startswith("*") or u.startswith(",") or (ln[:8].strip() == "" and u)):
            out.append("$ncmproj$ " + ln); continue
        in_card = False
        if u.startswith("ENDDATA"):
            out.extend(_mpc_block(ops, card, mpcadd))
        out.append(ln)
    if not any(l.strip().upper().startswith("ENDDATA") for l in text):
        out.extend(_mpc_block(ops, card, mpcadd))
    with open(deck_out, "w") as fh:
        fh.write("\n".join(out) + "\n")


def _mpc_block(ops, card, mpcadd):
    import io as _io
    sid = ops.sid
    out = []
    for cid, op in ops.items():
        out.append(f"$ ncmproj: {card} {cid} replaced by MPC SID {sid} ({op.strategy}, {op.correction})")
        eqs = ops.equations.get(cid) or [e for e in op.mpc_equations() if e.comp in ops.dofs.get(cid, (1, 2, 3))]
        buf = _io.StringIO(); write_mpc(eqs, buf, sid, header=False); out.append(buf.getvalue().rstrip("\n"))
    for old, new in mpcadd.items():
        out.append(f"MPCADD,{new},{old},{sid}")
    return out


def replace_bconect(deck_in, deck_out, method=None, correction="rigid", sid=None, search=None, **kw):
    """Replace the glued contacts (BCONECT) of an MSC Nastran deck by MPCs.

    For every BCONECT (MSC 2024: ``BCONECT ID BCGPARA BCPARA IDSLA IDMA``) the
    slave / master BCBODYs become interface meshes (shell mid-surfaces or solid
    free faces); the slave grid points farther than ``search`` from the master
    are dropped (default: the ERROR distance of the BCONPRG, else 5 % of the
    master element size); BCONECTs with IGLUE 0 (touching contact) are left
    unchanged. The operators (``method``, default mortar as in :func:`ncmproj.connect`,
    and ``correction``) are written as MPC
    cards, BCONECT cards and BCONTACT requests are commented out and
    ``MPC = sid`` is added at the global level of the case control (combined
    with an existing MPC request by MPCADD).
    Returns a :class:`ConversionResult` (``{bconect_id: InterfaceOperator}``
    with ``skipped`` and ``warnings``).
    """
    m = read_deck(deck_in)
    if not m.bconect:
        raise ValueError("no BCONECT card in the deck")
    ops = ConversionResult(sid or (max(list(m.sets) + list(m.bconect) + list(m.mpcs) + [0]) + 1000))
    skipped, pairs = ops.skipped, {}
    for cid, c in m.bconect.items():
        prg = m.bconprg.get(c["bcgpara"], {})
        if c["bcgpara"] in m.bconprg and parse_int(prg.get("IGLUE", "1")) == 0:
            skipped[cid] = "IGLUE 0 (touching contact): left unchanged"; continue
        slave = m.surface(bcbody=c["slave"], name=f"BCBODY {c['slave']}")
        master = m.surface(name=f"BCBODY {c['masters']}",
                           elements=sorted({e for b in c["masters"] for e in m.select(bcbody=b)}))
        tol = search if search is not None else (
            nastran_float(prg["ERROR"]) if "ERROR" in prg else 0.05 * master.element_size())
        pair = _prepare_pair(slave, master, tol, f"BCONECT {cid}")
        if pair is None:
            skipped[cid] = f"no slave grid point within {tol:g} of the master"; continue
        pairs[cid] = (*pair, tol)
        # rotational DOFs are tied whenever the slave grids carry them (shells, beams)
        ops.dofs[cid] = [1, 2, 3, 4, 5, 6] if set(pair[0].node_ids.tolist()) & m.rotational_grids() else [1, 2, 3]
    _connect_pairs(ops, pairs, "BCONECT", method, correction, kw)
    _equations(ops, m, "BCONECT")
    _check_dependencies(ops, m)
    if skipped:
        ops.warn(f"BCONECT left unchanged: {skipped}")
    _rewrite_deck(deck_in, deck_out, m, ops, "BCONECT", r"BCONTACT\s*=")
    return ops


def replace_tie(deck_in, deck_out, method=None, correction="rigid", sid=None, search=None, **kw):
    """Replace the OptiStruct TIE contacts of a deck by MPCs.

    ``TIE TID _ SSID MSID DOF SRCHDIS ADJUST / DISCRET _ _ GSETID ROT``
    (OptiStruct reference, TIE bulk data entry; ``_`` = blank field):

    * SSID (secondary, always grid points): a ``SURF`` or a ``SET`` of GRIDs;
      MSID (main): a ``SURF`` or an ELEM ``SET`` (shells, exposed solid faces).
      A GRID-set main side (node-to-node discretisation) is not converted.
    * DOF: the components tied (default 123, plus 456 when ROT applies).
      Rotations are tied independently of the translations, by the node
      operator without the correction (``θ_s = (P ⊗ I₃) θ_m``), wherever the main points have
      rotational DOFs; a solid main side cannot take them (reported).
    * SRCHDIS: only the secondary points within it are tied (``search``
      overrides it; default half of the main element size, as OptiStruct);
      the grid points of GSETID are tied whatever their distance.
    * ROT (default YES): the rotations of shell / beam secondary nodes are
      tied to the main patch, as OptiStruct does.
    * ADJUST (moving the secondary nodes onto the main surface) is not applied:
      the MPCs tie the nodes where they are, and a warning lists the TIEs.

    TIE cards are commented out and ``MPC = sid`` is added at the global level of the case control.
    Returns a :class:`ConversionResult` (``{tie_id: InterfaceOperator}`` with
    ``skipped``, ``dofs`` and ``warnings``).
    """
    m = read_deck(deck_in)
    if not m.tie:
        raise ValueError("no TIE card in the deck")
    ops = ConversionResult(sid or (max(list(m.sets) + list(m.tie) + list(m.mpcs) + [0]) + 1000))
    skipped, adjust, pairs = ops.skipped, [], {}
    for tid, t in m.tie.items():
        slave, master = m.optistruct_side(t["slave"]), m.optistruct_side(t["master"])
        if master.dim == 0:
            skipped[tid] = "master is a GRID set (node-to-node TIE): not converted"; continue
        # SRCHDIS default: half of the main element size (Altair reference)
        tol = search if search is not None else (t["srchdis"] or 0.5 * master.element_size())
        forced = set(m.sets.get(t["gsetid"], [])) if t["gsetid"] else set()
        pair = _prepare_pair(slave, master, tol, f"TIE {tid}", forced)
        if pair is None:
            skipped[tid] = f"no slave grid point within {tol:g} of the master"; continue
        if t["dof"]:
            dofs = sorted({int(c) for c in t["dof"] if c in "123456"})
        else:
            # ROT (default YES): the rotations of shell / beam secondary nodes are tied too
            dofs = [1, 2, 3] + ([4, 5, 6] if t["rot"] != "NO" and slave_has_rotations(m, t["slave"]) else [])
        ops.dofs[tid] = dofs
        pairs[tid] = (*pair, tol)
        if t["adjust"] and t["adjust"] not in ("NO", "0", "0.", "0.0"):
            adjust.append(tid)
    _connect_pairs(ops, pairs, "TIE", method, correction, kw)
    _equations(ops, m, "TIE")
    _check_dependencies(ops, m)
    if m.unsupported:
        ops.warn("; ".join(m.unsupported))
    if adjust:
        ops.warn(f"TIE {adjust}: ADJUST is not applied (slave nodes kept at their positions)")
    if skipped:
        ops.warn(f"TIE left unchanged: {skipped}")
    _rewrite_deck(deck_in, deck_out, m, ops, "TIE")
    return ops

