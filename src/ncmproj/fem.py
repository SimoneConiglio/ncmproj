"""Minimal linear-elastic hexahedral (hex8) finite element toolkit.

Enough to reproduce the benchmarks of the paper: structured (mapped) brick
meshes, stiffness assembly with complete 2x2x2 Gauss quadrature, surface
traction loads and Gauss-point stresses / von Mises stress.
"""
import numpy as np
from scipy.sparse import coo_matrix

_G = np.array([-1.0, 1.0]) / np.sqrt(3.0)
_HEX_NODES = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                       [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
GAUSS_HEX = np.array([[a, b, c] for c in _G for b in _G for a in _G])


def hex8_shape(xi):
    """Shape functions N (8,) and derivatives dN/dxi (8, 3) at xi (3,)."""
    s = _HEX_NODES
    t = 1.0 + s * xi
    N = t.prod(axis=1) / 8.0
    dN = np.empty((8, 3))
    dN[:, 0] = s[:, 0] * t[:, 1] * t[:, 2] / 8.0
    dN[:, 1] = s[:, 1] * t[:, 0] * t[:, 2] / 8.0
    dN[:, 2] = s[:, 2] * t[:, 0] * t[:, 1] / 8.0
    return N, dN


class HexMesh:
    """Structured hex8 mesh. Node id = i + (nx+1)*(j + (ny+1)*k)."""

    def __init__(self, nodes, elems, shape):
        self.nodes = np.asarray(nodes, float)
        self.elems = np.asarray(elems, int)
        self.shape = shape  # (nx, ny, nz)

    @property
    def ndof(self):
        return 3 * len(self.nodes)

    def face(self, which):
        """Quad connectivity (global node ids) of a boundary face:
        'zmin' or 'zmax'. Ordered counter-clockwise seen from +z."""
        nx, ny, nz = self.shape
        k = 0 if which == "zmin" else nz
        nid = lambda i, j: i + (nx + 1) * (j + (ny + 1) * k)
        return np.array([[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                         for j in range(ny) for i in range(nx)])

    def face_nodes(self, which):
        return np.unique(self.face(which))


def box_mesh(nx, ny, nz, xlim, ylim, zmap):
    """Mapped box mesh. ``zmap(x, y, t)`` gives z for t in [0, 1]."""
    x = np.linspace(*xlim, nx + 1)
    y = np.linspace(*ylim, ny + 1)
    t = np.linspace(0.0, 1.0, nz + 1)
    T, Y, X = np.meshgrid(t, y, x, indexing="ij")
    X, Y, T = X.ravel(), Y.ravel(), T.ravel()
    nodes = np.c_[X, Y, zmap(X, Y, T)]
    nid = lambda i, j, k: i + (nx + 1) * (j + (ny + 1) * k)
    elems = [[nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
              nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
             for k in range(nz) for j in range(ny) for i in range(nx)]
    return HexMesh(nodes, elems, (nx, ny, nz))


def elasticity_matrix(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def _B_matrices(mesh):
    """Yield (B (ne,6,24), detJ (ne,)) for each of the 8 Gauss points."""
    X = mesh.nodes[mesh.elems]
    ne = len(X)
    for xi in GAUSS_HEX:
        _, dN = hex8_shape(xi)
        J = np.einsum("eai,aj->eij", X, dN)
        detJ = np.linalg.det(J)
        dNdx = np.einsum("aj,eji->eai", dN, np.linalg.inv(J))
        B = np.zeros((ne, 6, 24))
        for a in range(8):
            gx, gy, gz = dNdx[:, a, 0], dNdx[:, a, 1], dNdx[:, a, 2]
            c = 3 * a
            B[:, 0, c], B[:, 1, c + 1], B[:, 2, c + 2] = gx, gy, gz
            B[:, 3, c], B[:, 3, c + 1] = gy, gx
            B[:, 4, c + 1], B[:, 4, c + 2] = gz, gy
            B[:, 5, c], B[:, 5, c + 2] = gz, gx
        yield B, detJ


def _elem_dofs(mesh):
    return (3 * mesh.elems[:, :, None] + np.arange(3)).reshape(len(mesh.elems), 24)


def assemble_stiffness(mesh, E, nu):
    D = elasticity_matrix(E, nu)
    Ke = np.zeros((len(mesh.elems), 24, 24))
    for B, detJ in _B_matrices(mesh):
        Ke += np.einsum("eki,kl,elj,e->eij", B, D, B, detJ)
    dofs = _elem_dofs(mesh)
    rows = np.repeat(dofs, 24, axis=1).ravel()
    cols = np.tile(dofs, (1, 24)).ravel()
    return coo_matrix((Ke.ravel(), (rows, cols)), shape=(mesh.ndof, mesh.ndof)).tocsr()


def assemble_mass(mesh, rho):
    """Consistent mass matrix (2x2x2 Gauss)."""
    X = mesh.nodes[mesh.elems]
    Me = np.zeros((len(X), 8, 8))
    for xi in GAUSS_HEX:
        N, dN = hex8_shape(xi)
        detJ = np.linalg.det(np.einsum("eai,aj->eij", X, dN))
        Me += rho * detJ[:, None, None] * np.outer(N, N)[None]
    Me3 = np.einsum("eab,cd->eacbd", Me, np.eye(3)).reshape(len(X), 24, 24)
    dofs = _elem_dofs(mesh)
    rows = np.repeat(dofs, 24, axis=1).ravel()
    cols = np.tile(dofs, (1, 24)).ravel()
    return coo_matrix((Me3.ravel(), (rows, cols)), shape=(mesh.ndof, mesh.ndof)).tocsr()


def gauss_stresses(mesh, u, E, nu):
    """Stress (ne*8, 6) at all Gauss points (Voigt: xx, yy, zz, xy, yz, xz)."""
    D = elasticity_matrix(E, nu)
    ue = np.asarray(u)[_elem_dofs(mesh)]
    out = [np.einsum("kl,elj,ej->ek", D, B, ue) for B, _ in _B_matrices(mesh)]
    return np.stack(out, axis=1).reshape(-1, 6)


def von_mises(s):
    sx, sy, sz, txy, tyz, txz = s.T
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                   + 3 * (txy ** 2 + tyz ** 2 + txz ** 2))


def traction_load(mesh, quads, traction):
    """Consistent nodal loads (ndof,) of a constant traction (force/area)."""
    from .interface import quad_shape, GAUSS_QUAD
    f = np.zeros(mesh.ndof)
    X = mesh.nodes[quads]
    for xi in GAUSS_QUAD:
        N, dN = quad_shape(xi)
        a = np.linalg.norm(np.cross(np.einsum("qai,a->qi", X, dN[:, 0]),
                                    np.einsum("qai,a->qi", X, dN[:, 1])), axis=1)
        for c in range(3):
            np.add.at(f, 3 * quads + c, traction[c] * a[:, None] * N[None, :])
    return f


def stress_load(mesh, quads, sigma, sign=1.0):
    """Nodal loads of a constant (or callable ``sigma(x)``) stress on a face: ``int N sigma n dA`` with
    ``n = sign * (x_xi x x_eta)/|.|`` (quads counter-clockwise from +z,
    so ``sign=+1`` is +z-ish, ``-1`` for a bottom face)."""
    from .interface import quad_shape, GAUSS_QUAD
    f = np.zeros(mesh.ndof)
    X = mesh.nodes[quads]
    for xi in GAUSS_QUAD:
        N, dN = quad_shape(xi)
        nA = sign * np.cross(np.einsum("qai,a->qi", X, dN[:, 0]), np.einsum("qai,a->qi", X, dN[:, 1]))
        if callable(sigma):                      # sigma(x) -> (nq, 3, 3)
            t = np.einsum("qij,qj->qi", sigma(np.einsum("a,qai->qi", N, X)), nA)
        else:
            t = nA @ np.asarray(sigma, float).T
        for c in range(3):
            np.add.at(f, 3 * quads + c, t[:, c:c + 1] * N[None, :])
    return f
