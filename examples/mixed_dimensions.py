"""0D / 1D / 2D / 3D connections: node-to-surface, beam-on-shell, shell edge on
shell edge (1D-1D), beam into a solid."""
import numpy as np
import ncmproj as ncm

# shell plate (master, 2D)
x = np.linspace(0, 10, 6); X, Y = np.meshgrid(x, x)
plate = ncm.surface(np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)],
                    quads=[[i + 6 * j, i + 1 + 6 * j, i + 7 + 6 * j, i + 6 + 6 * j] for j in range(5) for i in range(5)])

cases = {
    "node -> surface (0D-2D)": (plate, ncm.nodes([[3.3, 4.1, 0.0], [7.0, 2.5, 0.2]])),
    "beam on shell (1D-2D)": (plate, ncm.line(np.c_[np.linspace(1, 9, 9), np.full(9, 5.2), np.full(9, 0.1)])),
    "shell edge on shell edge (1D-1D)": (ncm.line(np.c_[np.full(6, 10.0), x, np.zeros(6)]),
                                         ncm.line(np.c_[np.full(11, 10.0), np.linspace(0, 10, 11), np.zeros(11)])),
}
cube = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * 4
solid = ncm.volume(cube, hexes=[list(range(8))])
cases["beam into solid (1D-3D)"] = (solid, ncm.line(np.c_[np.full(5, 2.0), np.full(5, 2.0), np.linspace(0.5, 3.5, 5)]))
cases["node in solid (0D-3D)"] = (solid, ncm.nodes([[1.0, 2.0, 3.0]]))

for name, (master, slave) in cases.items():
    op = ncm.connect(master, slave)
    c = op.check()
    print(f"{name:36s} {type(op.strategy).__name__:20s} force {c['force_balance']:.1e}  moment {c['moment_balance']:.1e}")

# beam end on the shell (stick node): translations and rotations follow the same
# projection, independently: u_s = Π u_m, θ_s = P θ_m (no correction on rotations)
op = ncm.connect(plate, ncm.nodes([[3.3, 4.1, 0.0]], node_ids=[9001]))
ncm.write_mpc(op, "beam_end_mpc.bdf", sid=300, rotations=True)
print("wrote beam_end_mpc.bdf with", len(op.mpc_equations(rotations=True)), "MPC equations (DOFs 1-6)")
