"""Element and face tables, and the interpretation of MPC cards."""
from .fields import nastran_float, parse_int

SHELLS = {"CQUAD4": 4, "CQUADR": 4, "CQUAD8": 4, "CTRIA3": 3, "CTRIAR": 3, "CTRIA6": 3}
BEAMS = {"CBAR": 2, "CBEAM": 2, "CROD": 2, "CONROD": 2}
SOLIDS = {"CHEXA": 8, "CTETRA": 4, "CPENTA": 6, "CPYRAM": 5}
PROPS = {"PSHELL", "PCOMP", "PCOMPG", "PSOLID", "PBAR", "PBARL", "PBEAM", "PBEAML", "PROD"}
HEX_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
TET_FACES = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
PENTA_FACES = [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
# CPYRAM: G1-G4 base (quad), G5 apex; four triangles on the base edges
PYRAM_FACES = [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
SOLID_FACES = {"CHEXA": HEX_FACES, "CTETRA": TET_FACES, "CPENTA": PENTA_FACES, "CPYRAM": PYRAM_FACES}


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def parse_mpc(f):
    """MPC logical fields -> [(grid, comp, coef), ...] (first term = dependent)."""
    terms = []
    def add(g, c, a):
        if str(g).strip():
            terms.append((parse_int(g), parse_int(c), nastran_float(a)))
    add(*f[1:4]); add(*f[4:7])
    k = 8
    while k + 7 <= len(f) and any(str(x).strip() for x in f[k:k + 8]):
        add(*f[k + 1:k + 4]); add(*f[k + 4:k + 7]); k += 8
    return terms

