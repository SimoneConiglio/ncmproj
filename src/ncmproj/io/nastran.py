r"""Nastran / OptiStruct bulk data: reading, interface extraction, MPC writing.

Reading
-------
* formats: free field (commas), small field (8 chars), large field (``*``,
  16 chars), continuations (``+``/``*``/blank first field, or free-field
  trailing lines), ``$`` comments, ``INCLUDE``, Nastran reals (``1.-3``);
* cards: GRID (with CORD2R / CORD2C / CORD2S, nested), CQUAD4/CQUADR/CQUAD8,
  CTRIA3/CTRIAR/CTRIA6, CBAR/CBEAM/CROD/CONROD, CHEXA, CTETRA, CPENTA,
  PSHELL/PCOMP/PCOMPG/PSOLID/PBAR/PBARL/PBEAM/PBEAML/PROD, SET1, SET3,
  BSURF, BCPROP, BCBODY, BCONECT; unknown cards are kept verbatim.

Interfaces (``BulkModel``)
--------------------------
``surface(...)``  2D: shell mid-surfaces, or solid free faces;
``edges(...)``    1D: beam/rod lines or shell free edges;
``nodes(...)``    0D: node sets;
selection by element IDs, property IDs, SET ids or BCBODY ids.

Writing
-------
``write_mpc`` (large-field MPC*, full precision) and ``write_rbe3``;
``replace_bconect`` turns every glued ``BCONECT`` of an MSC Nastran deck into
MPCs computed with any strategy / correction, comments the BCONECT cards and
``BCONTACT`` requests out and adds ``MPC = sid`` to the case control.
Only translational DOFs (1-3) are tied by MPCs; use RBE3 output to transfer
moments to 0D/1D slave nodes with rotational DOFs.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict

import numpy as np

from ..mesh import InterfaceMesh

SHELLS = {"CQUAD4": 4, "CQUADR": 4, "CQUAD8": 4, "CTRIA3": 3, "CTRIAR": 3, "CTRIA6": 3}
BEAMS = {"CBAR": 2, "CBEAM": 2, "CROD": 2, "CONROD": 2}
SOLIDS = {"CHEXA": 8, "CTETRA": 4, "CPENTA": 6}
PROPS = {"PSHELL", "PCOMP", "PCOMPG", "PSOLID", "PBAR", "PBARL", "PBEAM", "PBEAML", "PROD"}
_HEX_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
_TET_FACES = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
_PENTA_FACES = [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]


# --------------------------------------------------------------------------
# low level parsing
# --------------------------------------------------------------------------
def nastran_float(s):
    s = s.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        m = re.match(r"^([+-]?[\d.]+)([+-]\d+)$", s.replace("D", "E").replace("d", "e"))
        if m:
            return float(f"{m.group(1)}e{m.group(2)}")
        return float(s.replace("D", "E"))


def _int(s, default=0):
    s = str(s).strip()
    return int(s) if s else default


def _split_fixed(line, large):
    name = line[:8]
    w = 16 if large else 8
    n = 4 if large else 8
    body = line[8:8 + n * w]
    return name, [body[i * w:(i + 1) * w].strip() for i in range(n)]


def _free_fields(tokens):
    """Data fields of one free-field physical line: 8 fields (2..9), field 10
    (continuation marker) dropped, padded to 8."""
    t = [x.strip() for x in tokens]
    if len(t) >= 9 and (t[8] == "" or t[8][:1] in "+*"):
        t = t[:8] + t[9:]
    return t + [""] * (-len(t) % 8 if len(t) % 8 else 0) if len(t) <= 8 else t


def _logical_cards(lines):
    """Yield (name, fields[2..], raw_lines) for each logical bulk card.
    Free (comma), small (8) and large (16, ``*``) field lines can be mixed;
    continuation lines start with ``+``, ``*``, ``,`` or a blank first field."""
    cur, raw = None, []
    for line in lines:
        line = line.rstrip("\n").split("$", 1)[0].rstrip()
        if not line.strip():
            continue
        first = line[:8].strip()
        free = "," in line
        cont = line[:1] in "+*," or (first == "" and not free)
        if cont and cur is not None:
            if free:
                cur[1].extend(_free_fields(line.split(",")[1:]))
            else:
                large = line[:1] == "*"
                _, f = _split_fixed(line.ljust(80 if not large else 72), large)
                cur[1].extend(f)
            raw.append(line)
            continue
        if cur:
            yield cur + (raw,)
        if free:
            parts = line.split(",")
            cur, raw = (parts[0].strip().rstrip("*").upper(), _free_fields(parts[1:])), [line]
        else:
            large = first.endswith("*")
            name, f = _split_fixed(line.ljust(80 if not large else 72), large)
            cur, raw = (name.strip().rstrip("*").upper(), list(f)), [line]
    if cur:
        yield cur + (raw,)


def _expand_ids(tokens):
    """Integer list with THRU (and ``THRU ... BY``) support."""
    out, i = [], 0
    toks = [t.strip().upper() for t in tokens if str(t).strip()]
    while i < len(toks):
        t = toks[i]
        if t == "THRU" and out:
            a, b = out[-1], int(toks[i + 1]); step = 1; i += 2
            if i < len(toks) and toks[i] == "BY":
                step = int(toks[i + 1]); i += 2
            out.extend(range(a + step, b + 1, step))
            continue
        try:
            out.append(int(t))
        except ValueError:
            pass
        i += 1
    return out


# --------------------------------------------------------------------------
# coordinate systems
# --------------------------------------------------------------------------
class _Cord:
    def __init__(self, kind, rid, A, B, C):
        self.kind, self.rid, self.abc = kind, rid, (np.array(A), np.array(B), np.array(C))
        self.resolved = False

    def resolve(self, cords):
        if self.resolved:
            return
        A, B, C = self.abc
        if self.rid:
            ref = cords[self.rid]; ref.resolve(cords)
            A, B, C = ref.to_basic(A), ref.to_basic(B), ref.to_basic(C)
        ez = (B - A) / np.linalg.norm(B - A)
        ex = (C - A) - np.dot(C - A, ez) * ez; ex /= np.linalg.norm(ex)
        self.origin, self.R = A, np.c_[ex, np.cross(ez, ex), ez]
        self.resolved = True

    def to_basic(self, x):
        x = np.asarray(x, float)
        if self.kind == "C":
            r, th, z = x; th = np.radians(th); x = np.array([r * np.cos(th), r * np.sin(th), z])
        elif self.kind == "S":
            r, th, ph = x; th, ph = np.radians(th), np.radians(ph)
            x = np.array([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)])
        return self.origin + self.R @ x


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def _parse_mpc(f):
    """MPC logical fields -> [(grid, comp, coef), ...] (first term = dependent)."""
    terms = []
    def add(g, c, a):
        if str(g).strip():
            terms.append((_int(g), _int(c), nastran_float(a)))
    add(*f[1:4]); add(*f[4:7])
    k = 8
    while k + 7 <= len(f) and any(str(x).strip() for x in f[k:k + 8]):
        add(*f[k + 1:k + 4]); add(*f[k + 4:k + 7]); k += 8
    return terms


class BulkModel:
    """In-memory bulk data with interface extraction helpers."""

    def __init__(self):
        self.grids = {}                       # id -> xyz (basic)
        self.elements = {}                    # eid -> (card, pid, [grids])
        self.props = {}                       # pid -> card name
        self.sets = {}                        # SET1 / SET3 id -> ids
        self.bsurf, self.bcprop, self.bcbody, self.bconect, self.bconprg = {}, {}, {}, {}, {}
        self.executive, self.case, self.bulk_raw = [], [], []
        self.cords = {}
        self.mpcs = defaultdict(list)          # sid -> [MPCEquation-like tuples]

    # -- reading --------------------------------------------------------------
    @classmethod
    def read(cls, path):
        m = cls()
        lines = m._read_lines(path)
        section = "exec"
        bulk = []
        for ln in lines:
            u = ln.strip().upper()
            if section == "exec":
                m.executive.append(ln)
                if u.startswith("CEND"):
                    section = "case"
                continue
            if section == "case":
                if u.startswith("BEGIN") and "BULK" in u:
                    m.case.append(ln); section = "bulk"; continue
                m.case.append(ln); continue
            if u.startswith("ENDDATA"):
                break
            bulk.append(ln)
        if section == "exec":           # bulk-only file
            bulk, m.executive = m.executive, []
        grid_raw = []
        for name, f, raw in _logical_cards(bulk):
            m.bulk_raw.append((name, raw))
            f = f + [""] * 24
            if name == "GRID":
                grid_raw.append((_int(f[0]), _int(f[1]), [nastran_float(v) for v in f[2:5]]))
            elif name in ("CORD2R", "CORD2C", "CORD2S"):
                v = [nastran_float(x) for x in f[2:11]]
                m.cords[_int(f[0])] = _Cord(name[-1], _int(f[1]), v[0:3], v[3:6], v[6:9])
            elif name in SHELLS:
                m.elements[_int(f[0])] = (name, _int(f[1]), [_int(x) for x in f[2:2 + SHELLS[name]]])
            elif name in ("CBAR", "CBEAM", "CROD"):
                m.elements[_int(f[0])] = (name, _int(f[1]), [_int(f[2]), _int(f[3])])
            elif name == "CONROD":
                m.elements[_int(f[0])] = (name, 0, [_int(f[1]), _int(f[2])])
            elif name in SOLIDS:
                n = SOLIDS[name]
                g = [_int(x) for x in f[2:2 + (8 if name == "CHEXA" else 6 if name == "CPENTA" else 4)]]
                m.elements[_int(f[0])] = (name, _int(f[1]), g[:n])
            elif name in PROPS:
                m.props[_int(f[0])] = name
            elif name == "SET1":
                m.sets[_int(f[0])] = _expand_ids(f[1:])
            elif name == "SET3":
                m.sets[_int(f[0])] = _expand_ids(f[2:])
            elif name == "BSURF":
                m.bsurf[_int(f[0])] = _expand_ids(f[1:])
            elif name == "BCPROP":
                m.bcprop[_int(f[0])] = _expand_ids(f[1:])
            elif name == "BCBODY":
                m.bcbody[_int(f[0])] = {"dim": f[1].upper() or "3D", "behav": f[2].upper() or "DEFORM",
                                        "bsid": _int(f[3])}
            elif name == "MPC":
                m.mpcs[_int(f[0])].append(_parse_mpc(f))
            elif name == "BCONECT":
                # MSC 2024: BCONECT ID BCGPARA BCPARA IDSLA IDMA (+ more IDMA on continuations)
                masters = [_int(x) for x in f[4:] if str(x).strip()]
                m.bconect[_int(f[0])] = {"bcgpara": _int(f[1]), "bcpara": _int(f[2]),
                                         "slave": _int(f[3]), "master": masters[0] if masters else 0,
                                         "masters": masters, "raw": raw}
            elif name == "BCONPRG":
                # BCONPRG ID (blank) then keyword / value pairs (ERROR, IGLUE, ISEARCH, ...)
                kv = {}
                toks = [x for x in f[1:] if str(x).strip()]
                for k in range(0, len(toks) - 1, 2):
                    kv[toks[k].upper()] = toks[k + 1]
                m.bconprg[_int(f[0])] = kv
        for c in m.cords.values():
            c.resolve(m.cords)
        for gid, cp, x in grid_raw:
            m.grids[gid] = m.cords[cp].to_basic(x) if cp else np.array(x)
        return m

    @staticmethod
    def _read_lines(path, depth=0):
        out = []
        base = os.path.dirname(os.path.abspath(path))
        with open(path) as fh:
            for ln in fh:
                if ln.strip().upper().startswith("INCLUDE") and depth < 10:
                    inc = ln.split(None, 1)[1].strip().strip("'\"")
                    out.extend(BulkModel._read_lines(os.path.join(base, inc), depth + 1))
                else:
                    out.append(ln)
        return out

    # -- selections -----------------------------------------------------------
    def select(self, elements=None, pids=None, set_id=None, bcbody=None):
        """Element IDs from explicit IDs, property IDs, an element SET or a BCBODY."""
        ids = set()
        if elements is not None:
            ids |= set(elements)
        if pids is not None:
            ids |= {e for e, (_, p, _) in self.elements.items() if p in set(pids)}
        if set_id is not None:
            ids |= set(self.sets[set_id]) & set(self.elements)
        if bcbody is not None:
            b = self.bcbody[bcbody]["bsid"]
            if b in self.bsurf:
                ids |= set(self.bsurf[b])
            if b in self.bcprop:
                ids |= {e for e, (_, p, _) in self.elements.items() if p in set(self.bcprop[b])}
        return sorted(ids)

    def surface(self, name="", **sel):
        """2D interface: shell mid-surfaces + free faces of solids in the selection."""
        eids = self.select(**sel)
        quads, tris = [], []
        solid_faces = defaultdict(list)
        for e in eids:
            card, _, g = self.elements[e]
            if card in SHELLS:
                (quads if len(g) == 4 else tris).append(g)
            elif card in SOLIDS:
                faces = {"CHEXA": _HEX_FACES, "CTETRA": _TET_FACES, "CPENTA": _PENTA_FACES}[card]
                for f in faces:
                    face = [g[i] for i in f]
                    solid_faces[tuple(sorted(face))].append(face)
        for faces in solid_faces.values():
            if len(faces) == 1:                                   # free face
                (quads if len(faces[0]) == 4 else tris).append(faces[0])
        return InterfaceMesh.from_global(self.grids, {"quad4": quads, "tri3": tris}, name)

    def edges(self, name="", free_shell_edges=True, **sel):
        """1D interface: beam / rod lines and (optionally) free edges of shells."""
        eids = self.select(**sel)
        lines = []
        edge_count = defaultdict(list)
        for e in eids:
            card, _, g = self.elements[e]
            if card in BEAMS:
                lines.append(g)
            elif card in SHELLS and free_shell_edges:
                for a in range(len(g)):
                    ed = [g[a], g[(a + 1) % len(g)]]
                    edge_count[tuple(sorted(ed))].append(ed)
        lines += [v[0] for v in edge_count.values() if len(v) == 1]
        return InterfaceMesh.from_global(self.grids, {"line2": lines}, name)

    def nodes(self, ids=None, set_id=None, name=""):
        """0D interface from grid IDs or a grid SET."""
        g = sorted(set(ids or []) | set(self.sets.get(set_id, [])))
        return InterfaceMesh.points(np.array([self.grids[i] for i in g]), np.array(g), name)

    def volume(self, name="", **sel):
        """3D master (solid elements) for 0D/1D -> 3D connections."""
        hexes, tets = [], []
        for e in self.select(**sel):
            card, _, g = self.elements[e]
            if card == "CHEXA":
                hexes.append(g)
            elif card == "CTETRA":
                tets.append(g)
        return InterfaceMesh.from_global(self.grids, {"hex8": hexes, "tet4": tets}, name)

    def next_id(self, kind="set"):
        used = set(self.sets) | set(self.bconect) | set(self.elements)
        return (max(used) if used else 0) + 1


def read_deck(path) -> BulkModel:
    """Read a Nastran / OptiStruct deck (executive, case control and bulk)."""
    return BulkModel.read(path)


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------
def _fmt16(v):
    if isinstance(v, (int, np.integer)):
        return f"{int(v):16d}"
    if v == "" or v is None:
        return " " * 16
    s = f"{float(v):16.9E}"
    return s if len(s) == 16 else f"{float(v):16.8E}"


def _large_card(name, fields):
    """Large-field card from the logical small-field fields 2..9 (+ rows)."""
    lines = []
    for k in range(0, len(fields), 4):
        chunk = list(fields[k:k + 4]) + [""] * (4 - len(fields[k:k + 4]))
        head = f"{name + '*':8s}" if k == 0 else "*       "
        lines.append(head + "".join(_fmt16(c) for c in chunk))
    return "\n".join(lines)


def write_mpc(op_or_equations, path_or_file, sid=1, tol=1e-10, header=True):
    """Write MPC* cards (large field) for an InterfaceOperator or a list of
    :class:`~ncmproj.interface_operator.MPCEquation`."""
    eqs = op_or_equations.mpc_equations(tol) if hasattr(op_or_equations, "mpc_equations") else op_or_equations
    out = []
    if header:
        out.append(f"$ ncmproj: {len(eqs)} MPC equations, SID {sid}")
    for eq in eqs:
        terms = [(eq.slave, eq.comp, 1.0)] + [(g, c, -a) for g, c, a in eq.terms]
        fields = [sid]
        # logical layout: SID G1 C1 A1 G2 C2 A2 _ | _ G3 C3 A3 G4 C4 A4 _ | ...
        first = terms[:2]; rest = terms[2:]
        for g, c, a in first:
            fields += [g, c, a]
        fields += [""] * (8 - len(fields))
        for k in range(0, len(rest), 2):
            row = [""]
            for g, c, a in rest[k:k + 2]:
                row += [g, c, a]
            fields += row + [""] * (8 - len(row))
        out.append(_large_card("MPC", fields))
    text = "\n".join(out) + "\n"
    if hasattr(path_or_file, "write"):
        path_or_file.write(text)
    else:
        with open(path_or_file, "w") as fh:
            fh.write(text)
    return len(eqs)


def write_rbe3(op, path_or_file, eid0=1, refc="123", comps="123", tol=1e-10):
    """One RBE3 per slave node (reference = slave node, weights = Π node row).
    Suited to 0D / 1D slaves (beam nodes on shells or solids)."""
    out = []
    eid = eid0
    for slave, ws in op.rbe3_weights(tol).items():
        fields = [eid, "", slave, int(refc)]
        for g, w in ws:
            fields += [abs(w), int(comps), g]
        fields += [""] * (-len(fields) % 8)
        out.append(_large_card("RBE3", fields)); eid += 1
    text = "\n".join(out) + "\n"
    if hasattr(path_or_file, "write"):
        path_or_file.write(text)
    else:
        with open(path_or_file, "w") as fh:
            fh.write(text)
    return eid - eid0


def _bconect_id(line):
    f = line.split(",") if "," in line else [line[:8], line[8:16]]
    try:
        return int(f[1])
    except ValueError:
        return None


def replace_bconect(deck_in, deck_out, method="waca", correction="rigid", sid=None, search=None, **kw):
    """Replace the glued contacts (BCONECT) of an MSC Nastran deck by MPCs.

    For every BCONECT, the slave / master BCBODYs become interface meshes
    (shell mid-surfaces or solid free faces), the slave nodes farther than
    ``search`` from the master are dropped (default: the ERROR distance of
    the BCONPRG, else 5 % of the master element size; BCONECTs with IGLUE 0,
    touching contact, are left unchanged),
    the operator is built with ``method`` / ``correction`` and written as MPC
    cards. BCONECT cards and BCONTACT requests are commented out and
    ``MPC = sid`` is added to the case control.
    Returns ``{bconect_id: InterfaceOperator}``.
    """
    from ..api import connect
    from scipy.spatial import cKDTree
    m = read_deck(deck_in)
    if not m.bconect:
        raise ValueError("no BCONECT card in the deck")
    sid = sid or (max(list(m.sets) + list(m.bconect) + [0]) + 1000)
    ops, skipped = {}, {}
    for cid, c in m.bconect.items():
        prg = m.bconprg.get(c["bcgpara"], {})
        iglue = _int(prg.get("IGLUE", "1"))
        if c["bcgpara"] in m.bconprg and iglue == 0:
            skipped[cid] = "IGLUE 0 (touching contact): left unchanged"
            continue
        slave = m.surface(bcbody=c["slave"], name=f"BCBODY {c['slave']}")
        master = m.surface(name=f"BCBODY {c['masters']}",
                           elements=sorted({e for b in c["masters"] for e in m.select(bcbody=b)}))
        tol = search if search is not None else (
            nastran_float(prg["ERROR"]) if "ERROR" in prg else 0.05 * master.element_size())
        d = master.project(slave.x).dist
        slave = slave.subset(d <= tol) if slave.dim and (d <= tol).sum() >= 3 else \
            InterfaceMesh.points(slave.x[d <= tol], slave.node_ids[d <= tol], slave.name)
        if slave.n == 0:
            skipped[cid] = f"no slave grid point within {tol:g} of the master"
            continue
        # keep the master faces near the tied slave points
        near = cKDTree(slave.x).query(master.x)[0] <= tol + 2 * master.element_size()
        master = master.subset(near)
        ops[cid] = connect(master, slave, method=method, correction=correction, **kw)
    replace_bconect.skipped = skipped
    skipped_all = lambda o: len(o) == 0
    if skipped:
        import warnings
        warnings.warn(f"BCONECT left unchanged: {skipped}")
    with open(deck_in) as fh:
        text = fh.read().splitlines()
    out, in_bconect = [], False
    bulk_started = False
    case_has_mpc = any(re.match(r"\s*MPC\s*=", l, re.I) for l in m.case)
    for ln in text:
        u = ln.strip().upper()
        if not bulk_started and re.match(r"BCONTACT\s*=", u) and not skipped_all(ops):
            out.append("$ncmproj$ " + ln); continue
        if not bulk_started and u.startswith("BEGIN") and "BULK" in u:
            if not case_has_mpc:
                out.append(f"MPC = {sid}")
            bulk_started = True; out.append(ln); continue
        if bulk_started and u.startswith("BCONECT") and _bconect_id(ln) in ops:
            in_bconect = True; out.append("$ncmproj$ " + ln); continue
        if in_bconect and (u.startswith("+") or u.startswith("*") or (ln[:8].strip() == "" and u)):
            out.append("$ncmproj$ " + ln); continue
        in_bconect = False
        if u.startswith("ENDDATA"):
            for cid, op in ops.items():
                out.append(f"$ ncmproj: BCONECT {cid} replaced by MPC SID {sid} ({op.strategy}, {op.correction})")
                import io as _io
                buf = _io.StringIO(); write_mpc(op, buf, sid, header=False); out.append(buf.getvalue().rstrip("\n"))
        out.append(ln)
    if not any(l.strip().upper().startswith("ENDDATA") for l in text):
        for cid, op in ops.items():
            import io as _io
            buf = _io.StringIO(); write_mpc(op, buf, sid, header=False); out.append(buf.getvalue().rstrip("\n"))
    if case_has_mpc:
        out.insert(0, f"$ ncmproj WARNING: case control already has an MPC request; add SID {sid} via MPCADD")
    with open(deck_out, "w") as fh:
        fh.write("\n".join(out) + "\n")
    return ops
