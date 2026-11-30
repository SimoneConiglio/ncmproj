"""Small Nastran decks used by the tests and the examples."""
import os

import numpy as np


def _grid_free(gid, x, cp=0):
    return f"GRID,{gid},{cp},{x[0]:.8g},{x[1]:.8g},{x[2]:.8g}"


def _grid_small(gid, x):
    f = lambda v: f"{v:8.4f}"[:8]
    return f"GRID    {gid:8d}        {f(x[0])}{f(x[1])}{f(x[2])}"


def _grid_large(gid, x):
    return f"GRID*   {gid:16d}{'':16s}{x[0]:16.9E}{x[1]:16.9E}\n*       {x[2]:16.9E}"


def plate(n, z, gid0, eid0, pid, size=10.0):
    xs = np.linspace(0, size, n + 1)
    grids, quads = {}, []
    for j in range(n + 1):
        for i in range(n + 1):
            grids[gid0 + i + (n + 1) * j] = (xs[i], xs[j], z)
    for j in range(n):
        for i in range(n):
            g = lambda a, b: gid0 + a + (n + 1) * b
            quads.append((eid0 + i + n * j, pid, [g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)]))
    return grids, quads


def glued_plates_deck(path, n_master=4, n_slave=7, gap=0.0):
    """Two overlapping shell plates glued by BCONECT (MSC Nastran SOL 101), with
    free, small and large field cards, a rotated CORD2R and an INCLUDE."""
    gm, qm = plate(n_master, 0.0, 1, 1, 1)
    gs, qs = plate(n_slave, gap, 1001, 1001, 2)
    inc = os.path.splitext(path)[0] + "_slave.inc"
    with open(inc, "w") as fh:
        fh.write("$ slave plate, large field grids\n")
        for g, x in gs.items():
            fh.write(_grid_large(g, x) + "\n")
        for e, p, nodes in qs:
            fh.write(f"CQUAD4  {e:8d}{p:8d}" + "".join(f"{v:8d}" for v in nodes) + "\n")
    lines = ["SOL 101", "CEND", "TITLE = glued plates", "SUBCASE 1", "  LOAD = 10", "  BCONTACT = 100",
             "  DISP = ALL", "BEGIN BULK",
             "$ rotated rectangular system: 90 deg about z, origin (0,0,0)",
             "CORD2R,5,0,0.,0.,0.,0.,0.,1.,+C5", "+C5,0.,1.,0."]
    for k, (g, x) in enumerate(gm.items()):
        if k % 3 == 0:
            # same point given in CORD2R 5 (x' = y, y' = -x)
            lines.append(_grid_free(g, (x[1], -x[0], x[2]), cp=5))
        elif k % 3 == 1:
            lines.append(_grid_small(g, x))
        else:
            lines.append(_grid_free(g, x))
    for e, p, nodes in qm:
        lines.append(f"CQUAD4,{e},{p}," + ",".join(map(str, nodes)))
    lines += ["PSHELL,1,1,1.0,1", "PSHELL,2,1,1.0,1", "MAT1,1,210000.,,0.3",
              f"INCLUDE '{os.path.basename(inc)}'",
              "BSURF   " + f"{11:8d}" + "".join(f"{e:8d}" for e, _, _ in qm[:6]) + "\n+       " +
              f"{qm[6][0]:8d}    THRU{qm[-1][0]:8d}",
              "BCPROP,12,2",
              "BCBODY,1,3D,DEFORM,11", "BCBODY,2,3D,DEFORM,12",
              "BCTABL1,100,1",
              # MSC 2024: BCONECT ID BCGPARA BCPARA IDSLA IDMA; glue parameters in BCONPRG
              "BCONPRG,1,,ERROR,0.001,IGLUE,1,ISEARCH,1",
              "BCONECT " + f"{1:8d}{1:8d}{'':8s}{2:8d}{1:8d}",
              "FORCE,10,1001,,1.,0.,0.,1.", "ENDDATA"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return gm, gs, qm, qs


def glued_blocks_deck(path, n_low=2, n_up=3, nz=2, conforming=False, contact=True):
    """Two CHEXA blocks: [0,1]² x [0,1] (n_low x n_low x nz, clamped at z = 0) and [0,1]² x [1,2]
    (n_up x n_up x nz, loaded at z = 2), glued face to face by MSC 2024 contact cards (IGLUE 1).
    ``conforming=True`` builds a single conforming mesh (n_low cells for both blocks, shared grid points)
    as reference. Returns the path."""
    lines = ["SOL 101", "CEND", "SUBCASE 1", "  SPC = 1", "  LOAD = 2", "  DISP = ALL"]
    if contact and not conforming:
        lines.append("  BCONTACT = 11")
    lines.append("BEGIN BULK")
    lines += ["MAT1,1,2.0E11,,0.29,7850.0", "PSOLID,1,1"]

    def block(first, n, z0, share=None):
        gid = lambda i, j, k: first + i * (n + 1) ** 2 + j * (n + 1) + k
        h = 1.0 / n; hz = 1.0 / nz
        for i in range(n + 1):
            for j in range(n + 1):
                for k in range(nz + 1):
                    if share is not None and k == 0:
                        continue
                    lines.append(f"GRID,{gid(i, j, k)},,{i * h:.12g},{j * h:.12g},{z0 + k * hz:.12g}")
        return gid

    g_low = block(1, n_low, 0.0)
    n2 = n_low if conforming else n_up
    g_up_raw = block(100001, n2, 1.0, share=True if conforming else None)
    g_up = (lambda i, j, k: g_low(i, j, nz) if k == 0 else g_up_raw(i, j, k)) if conforming else g_up_raw
    eid = 1
    low_ids, up_ids = [], []
    for gid, n, ids in ((g_low, n_low, low_ids), (g_up, n2, up_ids)):
        for i in range(n):
            for j in range(n):
                for k in range(nz):
                    c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    nodes = [gid(a, b, k) for a, b in c] + [gid(a, b, k + 1) for a, b in c]
                    lines.append(f"CHEXA,{eid},1," + ",".join(map(str, nodes[:6])) + ",+H" + str(eid))
                    lines.append(f"+H{eid}," + ",".join(map(str, nodes[6:])))
                    ids.append(eid); eid += 1
    lines.append("SPC1,1,123," + ",".join(str(g_low(i, j, 0)) for i in range(n_low + 1) for j in range(n_low + 1)))
    for i in range(n2 + 1):
        for j in range(n2 + 1):
            lines.append(f"FORCE,2,{g_up(i, j, nz)},,{1.0e4 / (n2 + 1) ** 2 * 9:.10g},1.0,-0.4,0.5")
    if contact and not conforming:
        def bsurf(sid, ids):
            out = [f"BSURF,{sid}," + ",".join(map(str, ids[:7])) + f",+S{sid}a"]
            rest = ids[7:]; k = 0
            while rest:
                tag = f"+S{sid}{chr(97 + k)}"; nxt = f"+S{sid}{chr(98 + k)}"
                chunk, rest = rest[:8], rest[8:]
                out.append(f"{tag}," + ",".join(map(str, chunk)) + (f",{nxt}" if rest else ""))
                k += 1
            return out
        lines += bsurf(1, low_ids) + bsurf(2, up_ids)
        lines += ["BCBODY,1,3D,DEFORM,1", "BCBODY,2,3D,DEFORM,2",
                  "BCONPRG,1,,ERROR,0.001,IGLUE,1,ISEARCH,1",
                  "BCONECT,1,1,,2,1", "BCTABL1,11,1"]
    lines.append("ENDDATA")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def optistruct_tie_deck(path, n_master=4, n_slave=7, gap=0.0, existing_mpc=False, adjust=False):
    """OptiStruct deck: two overlapping plates tied by TIE 1 (slave ELEM SET, master
    SURF of an ELEM SET) and three spot nodes tied to the master by TIE 2 (GRID SET).
    Two subcases; ``existing_mpc`` adds ``MPC = 7`` (with an MPC card) to subcase 2."""
    gm, qm = plate(n_master, 0.0, 1, 1, 1)
    gs, qs = plate(n_slave, gap, 1001, 1001, 2)
    spots = {5001: (2.2, 3.3, 0.0), 5002: (7.1, 6.4, 0.0), 5003: (9.0, 1.0, 0.0)}
    lines = ["SUBCASE 1", "  LABEL = pull", "  SPC = 1", "  LOAD = 10",
             "SUBCASE 2", "  LABEL = shear", "  SPC = 1", "  LOAD = 11"]
    if existing_mpc:
        lines.append("  MPC = 7")
    lines += ["BEGIN BULK"]
    for g, x in {**gm, **gs, **spots}.items():
        lines.append(f"GRID,{g},,{x[0]:.10g},{x[1]:.10g},{x[2]:.10g}")
    for e, p, nodes in qm + qs:
        lines.append(f"CQUAD4,{e},{p}," + ",".join(map(str, nodes)))
    lines += ["PSHELL,1,1,1.0", "PSHELL,2,1,1.0", "MAT1,1,210000.,,0.3"]
    em, es = [e for e, _, _ in qm], [e for e, _, _ in qs]
    # OptiStruct reference layouts: SET SID TYPE SUBTYPE ids; SURF in its SET-like form;
    # TIE TID _ SSID MSID DOF SRCHDIS ADJUST
    # IDs on the continuation line (field 2 on), as in the SET reference format
    lines += ["SURF,31,ELEM,LIST", f",{em[0]},THRU,{em[-1]}",                 # main surface
              "SURF,32,ELEM,PROP", ",2",                                        # secondary surface (PSHELL 2)
              "SET,23,GRID,LIST", "," + ",".join(map(str, spots)),             # spot nodes
              # TIE TID _ SSID MSID DOF SRCHDIS ADJUST (field 3 blank)
              f"TIE,1,,32,31,123,0.01,{'AUTO' if adjust else ''}",
              "TIE,2,,23,31,,0.01"]
    lines += ["SPC1,1,123456," + ",".join(str(g) for g in list(gm)[:5]),
              "FORCE,10,1049,,1.,1.,0.,0.", "FORCE,11,1049,,1.,0.,1.,0."]
    if existing_mpc:
        lines.append("MPC,7,1064,3,1.,1063,3,-1.")
    lines.append("ENDDATA")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return gm, gs, spots
