"""Quick start: glue two non-matching curved patches, check, use, export."""
import numpy as np
import ncmproj as ncm


def patch(n, z=0.0, R=25.0, a=5.0):
    x = np.linspace(-a, a, n + 1)
    X, Y = np.meshgrid(x, x); X, Y = X.ravel(), Y.ravel()
    coords = np.c_[X, Y, z + np.sqrt(R**2 - X**2 - Y**2) - R]
    nid = lambda i, j: i + (n + 1) * j
    quads = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for j in range(n) for i in range(n)]
    return ncm.surface(coords, quads=quads)


master, slave = patch(4), patch(10, z=0.01)          # coarse master, fine slave

op = ncm.connect(master, slave)                        # mortar + local moment correction (default)
print(op)
print("checks:", op.check())

# other strategies / corrections
op_w = ncm.connect(master, slave, method="waca")                     # WACA (RL-RBF base) + rigid
op_r = ncm.connect(master, slave, method={"name": "waca", "base": "mortar"}, correction=None)

# use it: displacements master -> slave, forces slave -> master
u_m = np.tile([0.0, 0.0, 1e-3], (master.n, 1))
f_s = np.tile([0.0, 0.0, 1.0], (slave.n, 1))
print("slave displacement (rigid translation):", op.interpolate(u_m)[:2])
print("total force transferred:", op.transfer(f_s).sum(0))

# export
ncm.write_mpc(op, "glue_mpc.bdf", sid=100)
print("wrote glue_mpc.bdf with", len(op.mpc_equations()), "MPC equations")
