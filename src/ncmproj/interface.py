"""Interface surfaces made of bilinear quads: mass matrices and
node-to-element closest-point projection (paper eq. 32-35)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

_g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
GAUSS_QUAD = np.array([[a, b] for b in _g for a in _g])
_QN = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)


def quad_shape(xi):
    """Bilinear N (..., 4) and dN/dxi (..., 4, 2) at xi (..., 2)."""
    xi = np.asarray(xi, float)
    t = 1.0 + _QN * xi[..., None, :]
    N = t.prod(axis=-1) / 4.0
    dN = np.stack([_QN[:, 0] * t[..., 1], _QN[:, 1] * t[..., 0]], axis=-1) / 4.0
    return N, dN


class Surface:
    """Interface surface Γ_s.

    Parameters
    ----------
    coords : (n_nodes_global, 3) node coordinates of the subdomain.
    quads : (nq, 4) quad connectivity in global node ids.
    """

    def __init__(self, coords, quads):
        quads = np.asarray(quads, int)
        self.global_nodes, inv = np.unique(quads, return_inverse=True)
        self.quads = inv.reshape(quads.shape)
        self.x = np.asarray(coords, float)[self.global_nodes]
        self._tree = cKDTree(self.x[self.quads].mean(axis=1))

    @property
    def n(self):
        return len(self.x)

    def element_size(self):
        X = self.x[self.quads]
        return float(np.mean(np.linalg.norm(X - np.roll(X, 1, axis=1), axis=2)))

    def mass(self):
        """Consistent scalar interface mass matrix M (eq. 38)."""
        X = self.x[self.quads]
        Me = np.zeros((len(X), 4, 4))
        for xi in GAUSS_QUAD:
            N, dN = quad_shape(xi)
            a = np.linalg.norm(np.cross(X.transpose(0, 2, 1) @ dN[:, 0],
                                        X.transpose(0, 2, 1) @ dN[:, 1]), axis=1)
            Me += a[:, None, None] * np.outer(N, N)[None]
        rows = np.repeat(self.quads, 4, axis=1).ravel()
        cols = np.tile(self.quads, (1, 4)).ravel()
        return coo_matrix((Me.ravel(), (rows, cols)), shape=(self.n, self.n)).toarray()

    def project(self, points, n_candidates=9, iters=12):
        """Closest point on the surface for each point (eq. 32).

        Returns ``(elem (m,), N (m, 4), dist (m,))``.
        """
        p = np.atleast_2d(np.asarray(points, float))
        k = min(n_candidates, len(self.quads))
        _, cand = self._tree.query(p, k=k)
        cand = cand.reshape(len(p), k)
        X = self.x[self.quads[cand]]                      # (m, k, 4, 3)
        xi = np.zeros(cand.shape + (2,))
        P = p[:, None, :]
        for _ in range(iters):                            # Gauss-Newton
            N, dN = quad_shape(xi)
            x = np.einsum("mka,mkai->mki", N, X)
            J = np.einsum("mkai,mkaj->mkij", X, dN)       # (m,k,3,2)
            g = np.einsum("mkij,mki->mkj", J, x - P)
            H = np.einsum("mkij,mkil->mkjl", J, J) + 1e-14 * np.eye(2)
            xi = np.clip(xi - np.linalg.solve(H, g[..., None])[..., 0], -1, 1)
        N, _ = quad_shape(xi)
        d = np.linalg.norm(np.einsum("mka,mkai->mki", N, X) - P, axis=-1)
        best = d.argmin(axis=1)
        r = np.arange(len(p))
        return cand[r, best], N[r, best], d[r, best]

    def traction_forces(self):
        """Consistent nodal forces of the 6 unit constant stress states
        (Voigt: xx, yy, zz, xy, yz, xz): ``F[3i+d, s] = int N_i (sigma_s n)_d dΓ``
        with the area normal ``x_xi x x_eta`` (same orientation on both sides
        for faces ordered counter-clockwise seen from +z). Shape (3n, 6)."""
        V = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
        X = self.x[self.quads]
        F = np.zeros((self.n, 3, 6))
        for xi in GAUSS_QUAD:
            N, dN = quad_shape(xi)
            nA = np.cross(np.einsum("qai,a->qi", X, dN[:, 0]), np.einsum("qai,a->qi", X, dN[:, 1]))
            for s_, (a, b) in enumerate(V):
                t = np.zeros((len(X), 3))
                t[:, a] += nA[:, b]
                if a != b:
                    t[:, b] += nA[:, a]
                np.add.at(F[:, :, s_], self.quads.ravel(), (N[None, :, None] * t[:, None, :]).reshape(-1, 3))
        return F.reshape(-1, 6)
