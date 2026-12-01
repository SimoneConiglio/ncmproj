"""Conversion of glued contacts to MPCs: MSC Nastran BCONECT and OptiStruct TIE.

The only part of :mod:`ncmproj.io` that depends on :func:`ncmproj.api.connect`.
"""
import re

import numpy as np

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
    * ``dofs``: ``{contact_id: [components]}`` of the tied translational DOFs;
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
        self.warnings: list[str] = []
        self.diagnostics: dict = {}       # card id -> list of Diagnostic (ncmproj.diagnostics)

    def warn(self, message):
        import warnings
        from ..diagnostics import LOGGER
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


def _tie_pair(m, slave, master, tol, method, correction, kw, forced=()):
    """Restrict slave / master to the zone within ``tol`` and build the operator."""
    from ..api import connect
    from scipy.spatial import cKDTree
    d = master.project(slave.x).dist
    keep = (d <= tol) | np.isin(slave.node_ids, list(forced))
    near_miss = (~keep) & (d <= 3 * tol)
    if near_miss.any():
        from ..diagnostics import LOGGER
        LOGGER.warning("%s: %d slave grid point(s) just beyond the search distance %.3g (up to %.3g): "
                       "probably meant to be tied (a fillet or offset gap); raise the search distance",
                       kw.get("label", ""), near_miss.sum(), tol, d[near_miss].max())
    if not keep.any():
        return None
    slave = slave.subset(keep) if slave.dim and keep.sum() >= 3 else \
        InterfaceMesh.points(slave.x[keep], slave.node_ids[keep], slave.name)
    if slave.n == 0:
        return None
    near = cKDTree(slave.x).query(master.x)[0] <= tol + 2 * master.element_size()
    master = master.subset(near)
    return connect(master, slave, method=method, correction=correction, search=tol, **kw)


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
        if u.startswith(card) and _card_id(ln) in ops:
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
        eqs = [e for e in op.mpc_equations() if e.comp in ops.dofs.get(cid, (1, 2, 3))]
        buf = _io.StringIO(); write_mpc(eqs, buf, sid, header=False); out.append(buf.getvalue().rstrip("\n"))
    for old, new in mpcadd.items():
        out.append(f"MPCADD,{new},{old},{sid}")
    return out


def replace_bconect(deck_in, deck_out, method="waca", correction="rigid", sid=None, search=None, **kw):
    """Replace the glued contacts (BCONECT) of an MSC Nastran deck by MPCs.

    For every BCONECT (MSC 2024: ``BCONECT ID BCGPARA BCPARA IDSLA IDMA``) the
    slave / master BCBODYs become interface meshes (shell mid-surfaces or solid
    free faces); the slave grid points farther than ``search`` from the master
    are dropped (default: the ERROR distance of the BCONPRG, else 5 % of the
    master element size); BCONECTs with IGLUE 0 (touching contact) are left
    unchanged. The operators (``method`` / ``correction``) are written as MPC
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
    skipped = ops.skipped
    for cid, c in m.bconect.items():
        prg = m.bconprg.get(c["bcgpara"], {})
        if c["bcgpara"] in m.bconprg and parse_int(prg.get("IGLUE", "1")) == 0:
            skipped[cid] = "IGLUE 0 (touching contact): left unchanged"; continue
        slave = m.surface(bcbody=c["slave"], name=f"BCBODY {c['slave']}")
        master = m.surface(name=f"BCBODY {c['masters']}",
                           elements=sorted({e for b in c["masters"] for e in m.select(bcbody=b)}))
        tol = search if search is not None else (
            nastran_float(prg["ERROR"]) if "ERROR" in prg else 0.05 * master.element_size())
        op = _tie_pair(m, slave, master, tol, method, correction, {**kw, "label": f"BCONECT {cid}"})
        if op is None:
            skipped[cid] = f"no slave grid point within {tol:g} of the master"; continue
        ops[cid] = op
        ops.diagnostics[cid] = op.diagnostics
    if skipped:
        ops.warn(f"BCONECT left unchanged: {skipped}")
    _rewrite_deck(deck_in, deck_out, m, ops, "BCONECT", r"BCONTACT\s*=")
    return ops


def replace_tie(deck_in, deck_out, method="waca", correction="rigid", sid=None, search=None, **kw):
    """Replace the OptiStruct TIE contacts of a deck by MPCs.

    ``TIE TID _ SSID MSID DOF SRCHDIS ADJUST / DISCRET _ _ GSETID ROT``
    (OptiStruct reference, TIE bulk data entry; ``_`` = blank field):

    * SSID (secondary, always grid points): a ``SURF`` or a ``SET`` of GRIDs;
      MSID (main): a ``SURF`` or an ELEM ``SET`` (shells, exposed solid faces).
      A GRID-set main side (node-to-node discretisation) is not converted.
    * DOF: the components tied (default 123); rotational components are not
      tied by the MPCs and are reported.
    * SRCHDIS: only the secondary points within it are tied (``search``
      overrides it; default half of the main element size, as OptiStruct);
      the grid points of GSETID are tied whatever their distance.
    * ROT (default YES): OptiStruct also matches the rotations of shell / beam
      secondary nodes to the main patch; the MPCs do not (warning).
    * ADJUST (moving the secondary nodes onto the main surface) is not applied:
      the MPCs tie the nodes where they are, and a warning lists the TIEs. TIE cards are commented out and
    ``MPC = sid`` is added at the global level of the case control.
    Returns a :class:`ConversionResult` (``{tie_id: InterfaceOperator}`` with
    ``skipped``, ``dofs`` and ``warnings``).
    """
    m = read_deck(deck_in)
    if not m.tie:
        raise ValueError("no TIE card in the deck")
    ops = ConversionResult(sid or (max(list(m.sets) + list(m.tie) + list(m.mpcs) + [0]) + 1000))
    skipped, adjust, rot, rot_default = ops.skipped, [], [], []
    for tid, t in m.tie.items():
        slave, master = m.optistruct_side(t["slave"]), m.optistruct_side(t["master"])
        if master.dim == 0:
            skipped[tid] = "master is a GRID set (node-to-node TIE): not converted"; continue
        # SRCHDIS default: half of the main element size (Altair reference)
        tol = search if search is not None else (t["srchdis"] or 0.5 * master.element_size())
        forced = set(m.sets.get(t["gsetid"], [])) if t["gsetid"] else set()
        op = _tie_pair(m, slave, master, tol, method, correction, {**kw, "label": f"TIE {tid}"}, forced)
        if op is None:
            skipped[tid] = f"no slave grid point within {tol:g} of the master"; continue
        dofs = [int(c) for c in t["dof"] if c in "123456"] if t["dof"] else [1, 2, 3]
        if any(c > 3 for c in dofs):
            rot.append(tid)
        ops.dofs[tid] = [c for c in dofs if c <= 3] or [1, 2, 3]
        ops[tid] = op
        ops.diagnostics[tid] = op.diagnostics
        if t["adjust"] and t["adjust"] not in ("NO", "0", "0.", "0.0"):
            adjust.append(tid)
        if t["rot"] != "NO" and slave_has_rotations(m, t["slave"]):
            rot_default.append(tid)
    if rot:
        ops.warn(f"TIE {rot}: rotational DOFs (4-6) are not tied by the MPCs (translations only)")
    if rot_default:
        ops.warn(f"TIE {rot_default}: ROT is YES (default): OptiStruct also matches the rotations of the "
                 "secondary (shell / beam) nodes to the main patch; the MPCs tie translations only")
    if m.unsupported:
        ops.warn("; ".join(m.unsupported))
    if adjust:
        ops.warn(f"TIE {adjust}: ADJUST is not applied (slave nodes kept at their positions)")
    if skipped:
        ops.warn(f"TIE left unchanged: {skipped}")
    _rewrite_deck(deck_in, deck_out, m, ops, "TIE")
    return ops

