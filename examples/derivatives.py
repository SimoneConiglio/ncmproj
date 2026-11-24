"""Derivatives of the interface operator w.r.t. node positions (optimisation)."""
import numpy as np
import ncmproj as ncm

x = np.linspace(-5, 5, 5); X, Y = np.meshgrid(x, x)
master = ncm.surface(np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)],
                     quads=[[i + 5 * j, i + 1 + 5 * j, i + 6 + 5 * j, i + 5 + 5 * j] for j in range(4) for i in range(4)])
beam = ncm.line(np.c_[np.linspace(-4, 4, 9), np.full(9, 0.3), np.full(9, 0.1)])

op = ncm.connect(master, beam, method="projection", correction=None)     # analytic derivatives
D = op.derivative()
print("derivative mode:", D.mode)

# forward mode: how Π changes if the beam moves by dx
dx = np.zeros((beam.n, 3)); dx[:, 1] = 1.0                               # move the beam along y
dPi = D.jvp(dx_slave=dx)
print("|dΠ| for a unit y translation of the beam:", abs(dPi).sum())

# reverse mode: gradient of J = w^T Π u w.r.t. every node coordinate (matrix free)
u = np.random.default_rng(0).normal(size=3 * master.n)
J = D.linear_operator(u, wrt="both")                                     # (3 n_s) x 3 (n_s + n_m)
w = np.ones(J.shape[0])
grad = J.rmatvec(w)
print("gradient shape:", grad.shape, " |grad| =", np.linalg.norm(grad))
