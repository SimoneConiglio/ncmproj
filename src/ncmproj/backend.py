"""Compute backend selection: C++/OpenMP extension (``ncmproj._core``) with a
pure NumPy fallback.

>>> from ncmproj import backend
>>> with backend.use("python"):        # scoped: restored on exit
...     op = ncm.connect(master, slave)
>>> backend.use("cpp")                 # or for the rest of the current context

The mode is held in a :class:`contextvars.ContextVar`: a scoped choice does not
leak to other threads or asyncio tasks.
"""
from contextvars import ContextVar

import numpy as np

try:
    from . import _core  # type: ignore
    HAVE_CPP = True
except ImportError:          # extension not built
    _core = None
    HAVE_CPP = False

_MODE: ContextVar[str] = ContextVar("ncmproj_backend", default="auto")


class use:
    """Select the backend: ``'auto'`` (C++ when built), ``'cpp'`` or ``'python'``.

    Called alone, the choice holds for the rest of the current context; used
    as a context manager, the previous choice is restored on exit.
    """

    def __init__(self, mode):
        if mode not in ("auto", "cpp", "python"):
            raise ValueError(f"backend mode {mode!r}: expected 'auto', 'cpp' or 'python'")
        if mode == "cpp" and not HAVE_CPP:
            raise RuntimeError("C++ backend not built (pip install -e . with a C++ compiler)")
        self.mode = mode
        self._token = _MODE.set(mode)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        _MODE.reset(self._token)
        return False


def mode():
    """The backend mode of the current context ('auto', 'cpp' or 'python')."""
    return _MODE.get()


def active(prefer=None):
    """The backend that will run: 'cpp' or 'python'."""
    m = prefer or _MODE.get()
    return "cpp" if (m in ("auto", "cpp") and HAVE_CPP) else "python"


def threads():
    return _core.num_threads() if HAVE_CPP else 1


# -- closest-point projection ---------------------------------------------
def project_on_elements(et, X, P, iters=15, prefer=None):
    """Project each point P[q] on element X[q] (nn x 3). Returns (xi (q, dim), dist (q,))."""
    if et.dim == 0:
        return np.zeros((len(P), 0)), np.linalg.norm(X[:, 0] - P, axis=1)
    if active(prefer) == "cpp" and et.name in ("line2", "tri3", "quad4", "tet4", "hex8"):
        xi, d = _core.project(et.name, np.ascontiguousarray(X, float), np.ascontiguousarray(P, float), iters)
        return xi, d
    return _project_python(et, X, P, iters)


def _closest_on_segment(A, B, P):
    d = B - A
    t = np.clip(np.einsum("qi,qi->q", P - A, d) / np.maximum(np.einsum("qi,qi->q", d, d), 1e-300), 0, 1)
    return t


def _closest_on_triangle(A, B, C, P):
    """Exact closest point (barycentric r, s) on triangles (Ericson, RTCD 5.1.5)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.einsum("qi,qi->q", ab, ap), np.einsum("qi,qi->q", ac, ap)
    bp = P - B; d3, d4 = np.einsum("qi,qi->q", ab, bp), np.einsum("qi,qi->q", ac, bp)
    cp = P - C; d5, d6 = np.einsum("qi,qi->q", ab, cp), np.einsum("qi,qi->q", ac, cp)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = np.where(va + vb + vc == 0, 1e-300, va + vb + vc)
    r, s = vb / den, vc / den                                      # interior
    # edges / vertices
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); t = d1 / np.where(d1 - d3 == 0, 1e-300, d1 - d3)
    r = np.where(m, t, r); s = np.where(m, 0, s)
    m2 = (vb <= 0) & (d2 >= 0) & (d6 <= 0); t = d2 / np.where(d2 - d6 == 0, 1e-300, d2 - d6)
    r = np.where(m2, 0, r); s = np.where(m2, t, s)
    m3 = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1e-300, (d4 - d3) + (d5 - d6))
    r = np.where(m3, 1 - t, r); s = np.where(m3, t, s)
    mA = (d1 <= 0) & (d2 <= 0); r = np.where(mA, 0, r); s = np.where(mA, 0, s)
    mB = (d3 >= 0) & (d4 <= d3); r = np.where(mB, 1, r); s = np.where(mB, 0, s)
    mC = (d6 >= 0) & (d5 <= d6); r = np.where(mC, 0, r); s = np.where(mC, 1, s)
    return np.stack([r, s], -1)


def _project_python(et, X, P, iters):
    if et.name == "line2":
        t = _closest_on_segment(X[:, 0], X[:, 1], P)
        xi = (2 * t - 1)[:, None]
        N, _ = et.shape(xi)
        return xi, np.linalg.norm(np.einsum("qa,qai->qi", N, X) - P, axis=1)
    if et.name == "tri3":
        xi = _closest_on_triangle(X[:, 0], X[:, 1], X[:, 2], P)
        N, _ = et.shape(xi)
        return xi, np.linalg.norm(np.einsum("qa,qai->qi", N, X) - P, axis=1)
    xi = np.tile(et.centre(), (len(P), 1))
    for _ in range(iters):
        N, dN = et.shape(xi)
        x = np.einsum("qa,qai->qi", N, X)
        J = np.einsum("qai,qaj->qij", X, dN)                       # (q, 3, dim)
        g = np.einsum("qij,qi->qj", J, x - P)
        H = np.einsum("qij,qik->qjk", J, J) + 1e-14 * np.eye(et.dim)
        xi = et.clamp(xi - np.linalg.solve(H, g[..., None])[..., 0])
    N, _ = et.shape(xi)
    d = np.linalg.norm(np.einsum("qa,qai->qi", N, X) - P, axis=1)
    return xi, d


# -- local rigid (moment) correction ---------------------------------------
def _core_local_rigid(P, xm, xs, patterns, L):
    from scipy.sparse import csr_matrix
    ptr = np.zeros(len(patterns) + 1, np.int64); ptr[1:] = np.cumsum([len(p) for p in patterns])
    idx = np.concatenate(patterns).astype(np.int64)
    ip, ii, dd = _core.local_rigid(np.ascontiguousarray(P, float), np.ascontiguousarray(xm, float),
                                   np.ascontiguousarray(xs, float), ptr, idx, float(L))
    return csr_matrix((dd, ii, ip), shape=P.shape)
