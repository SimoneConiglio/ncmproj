"""Writing MPC* and RBE3* cards (large field, full precision)."""
import numpy as np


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


def write_mpc(op_or_equations, path_or_file, sid=1, tol=1e-10, header=True, rotations=False):
    """Write MPC* cards (large field) for an InterfaceOperator or a list of
    :class:`~ncmproj.interface_operator.MPCEquation`. With ``rotations``, the
    rotational DOFs (4-6) are tied too, independently of the translations,
    by the node operator without the moment correction."""
    eqs = op_or_equations.mpc_equations(tol, rotations=rotations) if hasattr(op_or_equations, "mpc_equations") \
        else op_or_equations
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

    Kept for compatibility. The recommended tie of rotational DOFs is
    :func:`write_mpc` with ``rotations=True``: Π on the translations
    and, independently, the node operator without the correction on the
    rotations (a stick node for a node
    slave), where an RBE3 makes the slave rotation follow the master
    translations."""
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

