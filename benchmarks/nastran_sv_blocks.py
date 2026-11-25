"""Glued solid blocks solved by nastran_sv: nastran_sv's own glued contact vs the BCONECT
replaced by ncmproj MPCs (every strategy / correction), against a fine conforming mesh.
Needs nastran_rw and nastran_sv. Usage: python benchmarks/nastran_sv_blocks.py [workdir]"""
import os, sys, tempfile, numpy as np, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
warnings.simplefilter("ignore")
import nastran_rw as nr, nastran_sv as sv, ncmproj as ncm
from make_decks import glued_blocks_deck
from test_nastran_ecosystem import displacements
d = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(d, exist_ok=True)
for (nl, nu, nz) in [(2, 3, 2), (4, 6, 4), (6, 9, 6)]:
    glued = glued_blocks_deck(f"{d}/glued_{nl}.bdf", n_low=nl, n_up=nu, nz=nz)
    ref = glued_blocks_deck(f"{d}/ref.bdf", n_low=12, n_up=12, nz=12, conforming=True)
    uref = displacements(ref)
    tip = lambda u: max(np.linalg.norm(v[:3]) for k, v in u.items() if k > 100000)
    tr = tip(uref)
    rows = [("nastran_sv glued contact", displacements(glued))]
    for meth, corr in [("projection", None), ("projection", "rigid"), ("mortar", None), ("mortar", "rigid"),
                       ("waca", None), ("waca", "rigid"), ("waca", "rigid+static"), ("rbf", "rigid")]:
        out = f"{d}/{meth}_{corr}_{nl}.bdf"
        ncm.replace_bconect(glued, out, method=meth, correction=corr)
        rows.append((f"{meth} + {corr}", displacements(out)))
    print(f"\nlower {nl}x{nl}x{nz}, upper {nu}x{nu}x{nz} (reference: conforming 12x12x24)")
    for name, u in rows:
        print(f"  {name:28s} tip |u| {tip(u):.4e}   error vs reference {100 * (tip(u) - tr) / tr:+7.2f} %")
