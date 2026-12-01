"""OptiStruct SET / SURF resolution (Altair OptiStruct reference, SET and SURF
bulk data entries): SET subtypes LIST / PROP / ELTYPE / ELEM / BBOX and the
boolean OR / AND / NOT / MINUS sets, SURF in its SET-like, ELFACE and FACE
forms. Mixed into :class:`~ncmproj.io.model.BulkModel`.
"""
import numpy as np

from ..mesh import InterfaceMesh
from .cards import BEAMS, SHELLS, SOLID_FACES
from .fields import expand_ids, nastran_float


class OptiStructSets:
    """OptiStruct SET / SURF resolution for :class:`~ncmproj.io.model.BulkModel`."""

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
            return [i for i in expand_ids(toks, universe) if i in universe]
        if sub == "PROP":
            pids = set(expand_ids(toks, self.props))
            eids = [e for e, (_, p, _) in self.elements.items() if p in pids]
            return sorted({g for e in eids for g in self.elements[e][2]}) if grid else sorted(eids)
        if sub == "ELEM" and grid:                                 # grids of the listed elements
            return sorted({g for e in expand_ids(toks, self.elements) if e in self.elements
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
            cand = SOLID_FACES.get(card)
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

