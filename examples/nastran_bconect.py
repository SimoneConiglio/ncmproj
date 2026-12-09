"""Replace the glued contact (BCONECT) of a Nastran deck by MPCs, or build MPCs
from element / property selections."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from make_decks import glued_plates_deck          # writes a small example deck
import ncmproj as ncm

glued_plates_deck("glued.bdf")

# 1) one call: every BCONECT -> MPC cards (deck rewritten, BCONECT / BCONTACT commented out)
ops = ncm.replace_bconect("glued.bdf", "glued_mpc.bdf", correction="rigid")   # mortar by default
for cid, op in ops.items():
    print(f"BCONECT {cid}:", op.check())

# 2) by hand from element / property selections
model = ncm.read_deck("glued.bdf")
master = model.surface(pids=[1])          # also: elements=[...], set_id=..., bcbody=...
slave = model.surface(pids=[2])
op = ncm.connect(master, slave, method="mortar", correction="rigid+static")
ncm.write_mpc(op, "glue_pid1_pid2.bdf", sid=200)
print("wrote glue_pid1_pid2.bdf")

# shell-to-shell along a line: free edges of the slave plate onto the master surface
edges = model.edges(pids=[2])
print(ncm.connect(master, edges))
