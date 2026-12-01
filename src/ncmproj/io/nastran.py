r"""Nastran / OptiStruct bulk data: reading, interface extraction, MPC writing.

Reading
-------
* formats: free field (commas), small field (8 chars), large field (``*``,
  16 chars), continuations (``+``/``*``/blank first field, or free-field
  trailing lines), ``$`` comments, ``INCLUDE``, Nastran reals (``1.-3``);
* cards: GRID (with CORD2R / CORD2C / CORD2S, nested), CQUAD4/CQUADR/CQUAD8,
  CTRIA3/CTRIAR/CTRIA6, CBAR/CBEAM/CROD/CONROD, CHEXA, CTETRA, CPENTA, CPYRAM,
  PSHELL/PCOMP/PCOMPG/PSOLID/PBAR/PBARL/PBEAM/PBEAML/PROD, SET1, SET3,
  BSURF, BCPROP, BCBODY, BCONECT, BCONPRG, MPC; OptiStruct SET, SURF, TIE;
  unknown cards are kept verbatim. Decks without CEND (OptiStruct) take the
  lines before BEGIN BULK as case control.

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
``BCONTACT`` requests out and adds ``MPC = sid`` to the case control; ``replace_tie`` does the same for the
OptiStruct TIE cards.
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
SOLIDS = {"CHEXA": 8, "CTETRA": 4, "CPENTA": 6, "CPYRAM": 5}
PROPS = {"PSHELL", "PCOMP", "PCOMPG", "PSOLID", "PBAR", "PBARL", "PBEAM", "PBEAML", "PROD"}
_HEX_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
_TET_FACES = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
_PENTA_FACES = [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
# CPYRAM: G1-G4 base (quad), G5 apex; four triangles on the base edges
_PYRAM_FACES = [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
_SOLID_FACES = {"CHEXA": _HEX_FACES, "CTETRA": _TET_FACES, "CPENTA": _PENTA_FACES, "CPYRAM": _PYRAM_FACES}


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


def _expand_ids(tokens, universe=None):
    """Integer list of an ID list (Nastran / OptiStruct SET rules):

    * ``N1 THRU N2`` (``BY step``): the range;
    * ``N1 THRU N2 EXCEPT N3 N4 ... [ENDTHRU]``: IDs removed from that range;
      the exception list goes on (across lines) until ``ENDTHRU`` or an ID
      beyond N2, which starts the list again;
    * ``ALL [EXCEPT ids]`` (first entry): every ID of ``universe``.
    """
    toks = [str(t).strip().upper() for t in tokens if str(t).strip()]
    out, excl = [], set()
    i, rng_end, excepting = 0, None, False
    if toks and toks[0] == "ALL":
        out = sorted(universe or []); i = 1
        if i < len(toks) and toks[i] == "EXCEPT":
            excl.update(int(t) for t in toks[i + 1:] if t.lstrip("+-").isdigit())
        return [v for v in out if v not in excl]
    while i < len(toks):
        t = toks[i]
        if t == "THRU" and out:
            a, b = out[-1], int(toks[i + 1]); step = 1; i += 2
            if i < len(toks) and toks[i] == "BY":
                step = int(toks[i + 1]); i += 2
            out.extend(range(a + step, b + 1, step)); rng_end, excepting = b, False
            continue
        if t == "EXCEPT":
            excepting = rng_end is not None; i += 1; continue
        if t == "ENDTHRU":
            excepting = False; i += 1; continue
        try:
            v = int(t)
        except ValueError:
            i += 1; continue
        if excepting and v <= rng_end:
            excl.add(v)
        else:
            excepting = False
            out.append(v)
        i += 1
    return [v for v in out if v not in excl]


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
        self.set_types, self.surf, self.tie, self._os_sets = {}, {}, {}, {}
        self.unsupported = []
        self.executive, self.case, self.bulk_raw = [], [], []
        self.cords = {}
        self.mpcs = defaultdict(list)          # sid -> [MPCEquation-like tuples]

    # -- reading --------------------------------------------------------------
    @classmethod
    def read(cls, path):
        m = cls()
        lines = m._read_lines(path)
        has_cend = any(l.strip().upper().startswith("CEND") for l in lines)
        has_begin = any(l.strip().upper().startswith("BEGIN") and "BULK" in l.upper() for l in lines)
        # MSC: executive ... CEND, case control, BEGIN BULK. OptiStruct often has no CEND: the
        # lines before BEGIN BULK are then the case control (I/O options included).
        section = "exec" if has_cend else ("case" if has_begin else "bulk")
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
                g = [_int(x) for x in f[2:2 + n]]       # corner grids (mid-side grids ignored)
                m.elements[_int(f[0])] = (name, _int(f[1]), g[:n])
            elif name in PROPS:
                m.props[_int(f[0])] = name
            elif name == "SET1":
                m.sets[_int(f[0])] = _expand_ids(f[1:])
            elif name == "SET3":
                m.sets[_int(f[0])] = _expand_ids(f[2:])
                m.set_types[_int(f[0])] = f[1].strip().upper()
            elif name == "SET":
                # OptiStruct: SET SID TYPE SUBTYPE ids (TYPE GRID / ELEM ...; SUBTYPE LIST default,
                # PROP, ELEM; THRU / EXCEPT / ENDTHRU); resolved once the elements are known
                # IDs start on the continuation line (field 2); fields 5+ of the first line
                # hold options (SUBSYS, ISOL, OPTIONi...). Tolerated: IDs on the first line.
                head = [x for x in f[3:8] if str(x).strip()]
                body = f[8:] if any(str(x).strip() for x in f[8:]) else head
                m._os_sets[_int(f[0])] = (f[1].strip().upper(), (f[2].strip().upper() or "LIST"), body)
            elif name == "SURF":
                # OptiStruct SURF: ELFACE form (EID GA GB NORMAL per continuation line) or the
                # SET-like form (SURF SID ELEM SUBTYPE ids: shells + exposed solid faces)
                # (Altair reference: SURF SRFID ELFACE / EID GA GB NORMAL per line, fields 2-5;
                #  SURF SRFID FACE / GA GB GC GD per line; or the SET-like form)
                form = f[1].strip().upper()
                if form in ("ELFACE", "FACE"):
                    rows = []
                    for k in range(8, len(f) - 3, 8):
                        if str(f[k]).strip():
                            rows.append(tuple(_int(x) for x in f[k:k + 4]))
                    m.surf[_int(f[0])] = {"form": form, "faces": rows}
                else:
                    head = [x for x in f[3:8] if str(x).strip()]
                    body = f[8:] if any(str(x).strip() for x in f[8:]) else head
                    m.surf[_int(f[0])] = {"form": "SET", "type": f[1].strip().upper() or "ELEM",
                                          "subtype": f[2].strip().upper() or "LIST", "ids": body}
            elif name == "TIE":
                # OptiStruct TIE (Altair reference, Format table; field 3 and fields 3-4 of the
                # continuation are blank):
                #   TIE  TID  _  SSID  MSID  DOF  SRCHDIS  ADJUST
                #        DISCRET  _  _  GSETID  ROT
                for k in (2, 3, 11):
                    if str(f[k]).strip() and not str(f[k]).strip().lstrip("+-").isdigit():
                        raise ValueError(f"TIE {f[0]}: string labels are not supported ({f[k]!r})")
                m.tie[_int(f[0])] = {"slave": _int(f[2]), "master": _int(f[3]), "dof": f[4].strip(),
                                     "srchdis": nastran_float(f[5]) if str(f[5]).strip() else None,
                                     "adjust": f[6].strip().upper(), "discret": f[8].strip().upper(),
                                     "gsetid": _int(f[11]), "rot": f[12].strip().upper(), "raw": raw}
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
        m._resolve_optistruct_sets()          # needs the grids and the elements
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

    _BOOLEAN = ("OR", "AND", "NOT", "MINUS")

    def _element_ids(self, subtype, tokens, what):
        """Element IDs of an ELEM set definition (LIST, PROP, ELTYPE, BBOX, booleans)."""
        return self._set_members("ELEM", subtype, tokens, what)

    def _set_members(self, typ, sub, toks, what, _stack=()):
        grid = typ.startswith("GRID")
        universe = self.grids if grid else self.elements
        if sub in self._BOOLEAN:                                   # SET comments 5-7
            sids = [int(t) for t in toks if str(t).strip().lstrip("+-").isdigit()]
            parts = []
            for k in sids:
                if k in _stack:
                    raise ValueError(f"{what}: circular boolean SET reference {k}")
                if k not in self._os_sets:
                    raise KeyError(f"{what}: SET {k} is not defined")
                t2, s2, b2 = self._os_sets[k]
                parts.append(set(self._set_members(t2, s2, b2, f"SET {k}", _stack + (k,))))
            if sub == "OR":
                res = set().union(*parts)
            elif sub == "AND":
                res = set.intersection(*parts) if parts else set()
            elif sub == "NOT":
                res = set(universe) - parts[0]
            else:                                                  # MINUS
                res = parts[0] - parts[1]
            return sorted(res)
        if sub == "LIST":
            return [i for i in _expand_ids(toks, universe) if i in universe]
        if sub == "PROP":
            pids = set(_expand_ids(toks, self.props))
            eids = [e for e, (_, p, _) in self.elements.items() if p in pids]
            return sorted({g for e in eids for g in self.elements[e][2]}) if grid else sorted(eids)
        if sub == "ELEM" and grid:                                 # grids of the listed elements
            return sorted({g for e in _expand_ids(toks, self.elements) if e in self.elements
                           for g in self.elements[e][2]})
        if sub == "ELTYPE":
            names = {str(t).strip().upper() for t in toks if str(t).strip()}
            eids = [e for e, (c, _, _) in self.elements.items() if c in names]
            return sorted({g for e in eids for g in self.elements[e][2]}) if grid else sorted(eids)
        if sub == "BBOX" and grid:                                 # X1 Y1 Z1 X2 Y2 Z2, or G1 G2
            vals = [str(t).strip() for t in toks if str(t).strip()]
            if len(vals) >= 6:
                c = np.array([nastran_float(v) for v in vals[:6]]).reshape(2, 3)
            else:
                c = np.array([self.grids[int(vals[0])], self.grids[int(vals[1])]])
            lo, hi = c.min(0), c.max(0)
            return sorted(g for g, x in self.grids.items() if np.all(x >= lo) and np.all(x <= hi))
        self.unsupported.append(f"{what}: TYPE {typ} SUBTYPE {sub} not supported "
                                f"(LIST, PROP, ELTYPE, ELEM for GRID, BBOX for GRID, OR/AND/NOT/MINUS)")
        return []

    def _resolve_optistruct_sets(self):
        for sid, (typ, sub, toks) in self._os_sets.items():
            self.set_types[sid] = typ
            if typ.startswith("GRID") or typ.startswith("ELEM"):
                self.sets[sid] = self._set_members(typ, sub, toks, f"SET {sid}", (sid,))
            else:
                self.sets[sid] = []

    def _elface_surface(self, faces, name):
        """Faces of a SURF ELFACE (Altair reference, SURF comment 1):
        shell: the element (GA blank); CHEXA: the face holding GA and GB
        (diagonally opposite corners); CPENTA: quad face as CHEXA, tria face
        with GB blank (the triangle holding GA); CTETRA: the face holding GA
        and *not* GB (GB is the corner opposite the face); CPYRAM: quad face
        (the base) with GB blank, tria face holding the edge GA-GB it shares
        with the base."""
        quads, tris = [], []
        for eid, ga, gb, _normal in faces:
            card, _, g = self.elements[eid]
            if card in SHELLS:
                (quads if len(g) == 4 else tris).append(g); continue
            cand = _SOLID_FACES.get(card)
            if cand is None:
                raise ValueError(f"SURF ELFACE: element {eid} ({card}) is not supported")
            fs = [[g[i] for i in f] for f in cand]
            if card == "CTETRA":
                hit = [f for f in fs if ga in f and gb not in f]
            elif card == "CPYRAM":
                hit = [f for f in fs if len(f) == 3 and ga in f and gb in f] if gb else \
                    [f for f in fs if len(f) == 4 and ga in f]
            elif gb:
                hit = [f for f in fs if ga in f and gb in f]
            else:                                  # CPENTA tria face
                hit = [f for f in fs if ga in f and len(f) == 3]
            if len(hit) != 1:
                raise ValueError(f"SURF ELFACE: element {eid}: GA {ga}, GB {gb} do not identify one face")
            (quads if len(hit[0]) == 4 else tris).append(hit[0])
        return InterfaceMesh.from_global(self.grids, {"quad4": quads, "tri3": tris}, name)

    def _facet_surface(self, rows, name):
        """SURF FACE: facets given by 3 or 4 grids (GA GB GC [GD])."""
        quads = [list(r) for r in rows if all(r)]
        tris = [list(r[:3]) for r in rows if not r[3]]
        return InterfaceMesh.from_global(self.grids, {"quad4": quads, "tri3": tris}, name)

    def optistruct_side(self, sid, name=""):
        """Interface mesh of a TIE side.

        * ``SURF`` (ELFACE form or SET-like ELEM form) or ``SET`` of TYPE ELEM ->
          surface (shell mid-surfaces, exposed faces of solids);
        * ``SET`` of TYPE GRID -> 0D (grid points)."""
        if sid in self.surf:
            s = self.surf[sid]
            if s["form"] == "ELFACE":
                return self._elface_surface(s["faces"], name or f"SURF {sid}")
            if s["form"] == "FACE":
                return self._facet_surface(s["faces"], name or f"SURF {sid}")
            eids = self._set_members("ELEM", s["subtype"], s["ids"], f"SURF {sid}")
            return self.surface(elements=[e for e in eids if e in self.elements], name=name or f"SURF {sid}")
        if sid in self.sets:
            kind = self.set_types.get(sid, "GRID")
            if kind.startswith("GRID"):
                return self.nodes(set_id=sid, name=name or f"SET {sid}")
            return self.surface(elements=[e for e in self.sets[sid] if e in self.elements], name=name or f"SET {sid}")
        raise KeyError(f"TIE side {sid}: no SURF or SET with this id")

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
                faces = _SOLID_FACES[card]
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
        """3D master (solid elements) for 0D/1D -> 3D connections. CPENTA and
        CPYRAM are split into tetrahedra (3 and 2): inside them the
        interpolation is piecewise linear, not their own shape functions."""
        hexes, tets = [], []
        for e in self.select(**sel):
            card, _, g = self.elements[e]
            if card == "CHEXA":
                hexes.append(g)
            elif card == "CTETRA":
                tets.append(g)
            elif card == "CPYRAM":
                tets += [[g[0], g[1], g[2], g[4]], [g[0], g[2], g[3], g[4]]]
            elif card == "CPENTA":
                tets += [[g[0], g[1], g[2], g[3]], [g[1], g[2], g[3], g[4]], [g[2], g[3], g[4], g[5]]]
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


class ConversionResult(dict):
    """Result of :func:`replace_bconect` / :func:`replace_tie`.

    A ``{contact_id: InterfaceOperator}`` dictionary (the converted contacts)
    with the conversion report:

    * ``sid``: the MPC set written;
    * ``skipped``: ``{contact_id: reason}`` of the contacts left unchanged;
    * ``dofs``: ``{contact_id: [components]}`` of the tied translational DOFs;
    * ``warnings``: the messages of the conversion (also issued as
      :class:`UserWarning`).
    """

    def __init__(self, sid):
        super().__init__()
        self.sid = sid
        self.skipped: dict = {}
        self.dofs: dict = {}
        self.warnings: list[str] = []

    def warn(self, message):
        import warnings
        self.warnings.append(message)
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
    if not keep.any():
        return None
    slave = slave.subset(keep) if slave.dim and keep.sum() >= 3 else \
        InterfaceMesh.points(slave.x[keep], slave.node_ids[keep], slave.name)
    if slave.n == 0:
        return None
    near = cKDTree(slave.x).query(master.x)[0] <= tol + 2 * master.element_size()
    master = master.subset(near)
    return connect(master, slave, method=method, correction=correction, **kw)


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
        if c["bcgpara"] in m.bconprg and _int(prg.get("IGLUE", "1")) == 0:
            skipped[cid] = "IGLUE 0 (touching contact): left unchanged"; continue
        slave = m.surface(bcbody=c["slave"], name=f"BCBODY {c['slave']}")
        master = m.surface(name=f"BCBODY {c['masters']}",
                           elements=sorted({e for b in c["masters"] for e in m.select(bcbody=b)}))
        tol = search if search is not None else (
            nastran_float(prg["ERROR"]) if "ERROR" in prg else 0.05 * master.element_size())
        op = _tie_pair(m, slave, master, tol, method, correction, kw)
        if op is None:
            skipped[cid] = f"no slave grid point within {tol:g} of the master"; continue
        ops[cid] = op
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
        op = _tie_pair(m, slave, master, tol, method, correction, kw, forced)
        if op is None:
            skipped[tid] = f"no slave grid point within {tol:g} of the master"; continue
        dofs = [int(c) for c in t["dof"] if c in "123456"] if t["dof"] else [1, 2, 3]
        if any(c > 3 for c in dofs):
            rot.append(tid)
        ops.dofs[tid] = [c for c in dofs if c <= 3] or [1, 2, 3]
        ops[tid] = op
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


def slave_has_rotations(m, sid):
    """True when the secondary side of a TIE has shell or beam grid points (rotational DOFs)."""
    if sid in m.surf and m.surf[sid]["form"] == "SET":
        eids = m._element_ids(m.surf[sid]["subtype"], m.surf[sid]["ids"], "")
    elif sid in m.surf and m.surf[sid]["form"] == "ELFACE":
        eids = [f[0] for f in m.surf[sid]["faces"]]
    elif sid in m.surf:                         # FACE: grids used by shells / beams
        g = {x for r in m.surf[sid]["faces"] for x in r if x}
        return any(c in SHELLS or c in BEAMS for c, _, gs in m.elements.values() if g & set(gs))
    elif m.set_types.get(sid, "").startswith("ELEM"):
        eids = m.sets.get(sid, [])
    else:                                       # GRID set: grids used by shells / beams
        g = set(m.sets.get(sid, []))
        return any(c in SHELLS or c in BEAMS for c, _, gs in m.elements.values() if g & set(gs))
    return any(m.elements[e][0] in SHELLS or m.elements[e][0] in BEAMS for e in eids if e in m.elements)


