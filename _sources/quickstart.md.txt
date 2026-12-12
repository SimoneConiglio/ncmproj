# Quick start

Two curved patches that do not match: a coarse master and a fine slave, 0.01 apart.

```python
import numpy as np
import ncmproj as ncm


def patch(n, z=0.0, R=25.0, a=5.0):
    """Spherical cap (radius R) over a 2a x 2a square, n x n quads, shifted by z."""
    x = np.linspace(-a, a, n + 1)
    X, Y = np.meshgrid(x, x); X, Y = X.ravel(), Y.ravel()
    coords = np.c_[X, Y, z + np.sqrt(R**2 - X**2 - Y**2) - R]
    nid = lambda i, j: i + (n + 1) * j
    quads = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for j in range(n) for i in range(n)]
    return ncm.surface(coords, quads=quads)


master, slave = patch(4), patch(10, z=0.01)      # the slave (dependent) side is the finer one
op = ncm.connect(master, slave)                    # mortar + local moment correction (default)
print(op.check())                                  # force_balance, moment_balance ~ 1e-15
```

**Use the operator.** Displacements go from the master to the slave, forces from the slave
to the master:

```python
u_m = np.tile([0.0, 0.0, 1e-3], (master.n, 1))
u_s = op.interpolate(u_m)                          # (n_slave, 3)
f_m = op.transfer(np.tile([0.0, 0.0, 1.0], (slave.n, 1)))
```

**Choose a strategy and a correction.**

```python
op = ncm.connect(master, slave, correction="rigid+static")           # mortar + traction columns
op = ncm.connect(master, slave, method="waca")                     # WACA (RL-RBF base) + rigid
op = ncm.connect(master, slave, method={"name": "waca", "base": "mortar"}, correction=None)
```

**Export to a solver deck,** or convert a whole deck:

```python
ncm.write_mpc(op, "glue_mpc.bdf", sid=100)
ncm.replace_bconect("model.bdf", "model_mpc.bdf")     # MSC Nastran glued contact -> MPC
ncm.replace_tie("model.fem", "model_mpc.fem")         # OptiStruct TIE -> MPC
```

**See what could go wrong.** The a priori diagnostics are logged on the `"ncmproj"` logger
and kept on the operator:

```python
import logging
logging.basicConfig(level=logging.INFO)
for d in op.diagnostics:
    print(d.code, d.message)
```

More: the [user guide](user_guide.md) and the scripts of `examples/` (quick start, mixed
dimensions, BCONECT conversion, derivatives).
