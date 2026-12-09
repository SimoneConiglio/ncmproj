"""Nastran / OptiStruct bulk data: reading, interface extraction, MPC writing.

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
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np

from ..mesh import InterfaceMesh
from .cards import BEAMS, PROPS, SHELLS, SOLID_FACES, SOLIDS, parse_mpc
from .coords import CoordinateSystem
from .fields import expand_ids, logical_cards, nastran_float, parse_int
from .optistruct import OptiStructSets


class BulkModel(OptiStructSets):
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
        for name, f, raw in logical_cards(bulk):
            m.bulk_raw.append((name, raw))
            f = f + [""] * 24
            if name == "GRID":
                grid_raw.append((parse_int(f[0]), parse_int(f[1]), [nastran_float(v) for v in f[2:5]]))
            elif name in ("CORD2R", "CORD2C", "CORD2S"):
                v = [nastran_float(x) for x in f[2:11]]
                m.cords[parse_int(f[0])] = CoordinateSystem(name[-1], parse_int(f[1]), v[0:3], v[3:6], v[6:9])
            elif name in SHELLS:
                m.elements[parse_int(f[0])] = (name, parse_int(f[1]), [parse_int(x) for x in f[2:2 + SHELLS[name]]])
            elif name in ("CBAR", "CBEAM", "CROD"):
                m.elements[parse_int(f[0])] = (name, parse_int(f[1]), [parse_int(f[2]), parse_int(f[3])])
            elif name == "CONROD":
                m.elements[parse_int(f[0])] = (name, 0, [parse_int(f[1]), parse_int(f[2])])
            elif name in SOLIDS:
                n = SOLIDS[name]
                g = [parse_int(x) for x in f[2:2 + n]]       # corner grids (mid-side grids ignored)
                m.elements[parse_int(f[0])] = (name, parse_int(f[1]), g[:n])
            elif name in PROPS:
                m.props[parse_int(f[0])] = name
            elif name == "SET1":
                m.sets[parse_int(f[0])] = expand_ids(f[1:])
            elif name == "SET3":
                m.sets[parse_int(f[0])] = expand_ids(f[2:])
                m.set_types[parse_int(f[0])] = f[1].strip().upper()
            elif name == "SET":
                # OptiStruct: SET SID TYPE SUBTYPE ids (TYPE GRID / ELEM ...; SUBTYPE LIST default,
                # PROP, ELEM; THRU / EXCEPT / ENDTHRU); resolved once the elements are known
                # IDs start on the continuation line (field 2); fields 5+ of the first line
                # hold options (SUBSYS, ISOL, OPTIONi...). Tolerated: IDs on the first line.
                head = [x for x in f[3:8] if str(x).strip()]
                body = f[8:] if any(str(x).strip() for x in f[8:]) else head
                m._os_sets[parse_int(f[0])] = (f[1].strip().upper(), (f[2].strip().upper() or "LIST"), body)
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
                            rows.append(tuple(parse_int(x) for x in f[k:k + 4]))
                    m.surf[parse_int(f[0])] = {"form": form, "faces": rows}
                else:
                    head = [x for x in f[3:8] if str(x).strip()]
                    body = f[8:] if any(str(x).strip() for x in f[8:]) else head
                    m.surf[parse_int(f[0])] = {"form": "SET", "type": f[1].strip().upper() or "ELEM",
                                          "subtype": f[2].strip().upper() or "LIST", "ids": body}
            elif name == "TIE":
                # OptiStruct TIE (Altair reference, Format table; field 3 and fields 3-4 of the
                # continuation are blank):
                #   TIE  TID  _  SSID  MSID  DOF  SRCHDIS  ADJUST
                #        DISCRET  _  _  GSETID  ROT
                for k in (2, 3, 11):
                    if str(f[k]).strip() and not str(f[k]).strip().lstrip("+-").isdigit():
                        raise ValueError(f"TIE {f[0]}: string labels are not supported ({f[k]!r})")
                m.tie[parse_int(f[0])] = {"slave": parse_int(f[2]), "master": parse_int(f[3]), "dof": f[4].strip(),
                                     "srchdis": nastran_float(f[5]) if str(f[5]).strip() else None,
                                     "adjust": f[6].strip().upper(), "discret": f[8].strip().upper(),
                                     "gsetid": parse_int(f[11]), "rot": f[12].strip().upper(), "raw": raw}
            elif name == "BSURF":
                m.bsurf[parse_int(f[0])] = expand_ids(f[1:])
            elif name == "BCPROP":
                m.bcprop[parse_int(f[0])] = expand_ids(f[1:])
            elif name == "BCBODY":
                m.bcbody[parse_int(f[0])] = {"dim": f[1].upper() or "3D", "behav": f[2].upper() or "DEFORM",
                                        "bsid": parse_int(f[3])}
            elif name == "MPC":
                m.mpcs[parse_int(f[0])].append(parse_mpc(f))
            elif name == "BCONECT":
                # MSC 2024: BCONECT ID BCGPARA BCPARA IDSLA IDMA (+ more IDMA on continuations)
                masters = [parse_int(x) for x in f[4:] if str(x).strip()]
                m.bconect[parse_int(f[0])] = {"bcgpara": parse_int(f[1]), "bcpara": parse_int(f[2]),
                                         "slave": parse_int(f[3]), "master": masters[0] if masters else 0,
                                         "masters": masters, "raw": raw}
            elif name == "BCONPRG":
                # BCONPRG ID (blank) then keyword / value pairs (ERROR, IGLUE, ISEARCH, ...)
                kv = {}
                toks = [x for x in f[1:] if str(x).strip()]
                for k in range(0, len(toks) - 1, 2):
                    kv[toks[k].upper()] = toks[k + 1]
                m.bconprg[parse_int(f[0])] = kv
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

    def rotational_grids(self):
        """IDs of the grid points that carry rotational DOFs (4-6): the grids of
        shell and beam elements (solid grids have translations only)."""
        from .cards import BEAMS, SHELLS
        return {g for card, _, gs in self.elements.values() if card in SHELLS or card in BEAMS for g in gs}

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
                faces = SOLID_FACES[card]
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

