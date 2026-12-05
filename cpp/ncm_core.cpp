// ncmproj C++/OpenMP core: closest-point projection and local rigid (moment)
// correction of interface operators.  Built as ncmproj._core (pybind11).
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#ifdef _OPENMP
#include <omp.h>
#endif
#endif

namespace py = pybind11;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using IArr = py::array_t<long long, py::array::c_style | py::array::forcecast>;

// ---------------------------------------------------------------- elements
enum class ET { Line2, Tri3, Quad4, Tet4, Hex8 };

static ET parse(const std::string& n) {
    if (n == "line2") return ET::Line2;
    if (n == "tri3") return ET::Tri3;
    if (n == "quad4") return ET::Quad4;
    if (n == "tet4") return ET::Tet4;
    if (n == "hex8") return ET::Hex8;
    throw std::invalid_argument("unsupported element type " + n);
}
static int nn_of(ET e) { switch (e) { case ET::Line2: return 2; case ET::Tri3: return 3; case ET::Quad4: return 4; case ET::Tet4: return 4; default: return 8; } }
static int dim_of(ET e) { switch (e) { case ET::Line2: return 1; case ET::Tri3: case ET::Quad4: return 2; default: return 3; } }

// N[nn], dN[nn*dim] at xi
static void shape(ET e, const double* xi, double* N, double* dN) {
    switch (e) {
    case ET::Line2: N[0] = (1 - xi[0]) / 2; N[1] = (1 + xi[0]) / 2; dN[0] = -0.5; dN[1] = 0.5; break;
    case ET::Tri3: N[0] = 1 - xi[0] - xi[1]; N[1] = xi[0]; N[2] = xi[1];
        dN[0] = -1; dN[1] = -1; dN[2] = 1; dN[3] = 0; dN[4] = 0; dN[5] = 1; break;
    case ET::Quad4: { static const double s[4][2] = {{-1,-1},{1,-1},{1,1},{-1,1}};
        for (int a = 0; a < 4; ++a) { double t0 = 1 + s[a][0]*xi[0], t1 = 1 + s[a][1]*xi[1];
            N[a] = t0*t1/4; dN[2*a] = s[a][0]*t1/4; dN[2*a+1] = s[a][1]*t0/4; } break; }
    case ET::Tet4: N[0] = 1 - xi[0] - xi[1] - xi[2]; N[1] = xi[0]; N[2] = xi[1]; N[3] = xi[2];
        for (int k = 0; k < 12; ++k) dN[k] = 0; dN[0] = dN[1] = dN[2] = -1; dN[3] = 1; dN[7] = 1; dN[11] = 1; break;
    case ET::Hex8: { static const double s[8][3] = {{-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},{-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}};
        for (int a = 0; a < 8; ++a) { double t0 = 1+s[a][0]*xi[0], t1 = 1+s[a][1]*xi[1], t2 = 1+s[a][2]*xi[2];
            N[a] = t0*t1*t2/8; dN[3*a] = s[a][0]*t1*t2/8; dN[3*a+1] = s[a][1]*t0*t2/8; dN[3*a+2] = s[a][2]*t0*t1/8; } break; }
    }
}
static void clamp(ET e, double* xi) {
    int d = dim_of(e);
    if (e == ET::Tri3 || e == ET::Tet4) {
        double s = 0; for (int k = 0; k < d; ++k) { xi[k] = std::max(xi[k], 0.0); s += xi[k]; }
        if (s > 1) for (int k = 0; k < d; ++k) xi[k] /= s;
    } else for (int k = 0; k < d; ++k) xi[k] = std::min(1.0, std::max(-1.0, xi[k]));
}
static inline double dot3(const double* a, const double* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

// exact closest point on triangle (Ericson RTCD 5.1.5) -> (r, s)
static void tri_closest(const double* A, const double* B, const double* C, const double* P, double* rs) {
    double ab[3], ac[3], ap[3], bp[3], cp[3];
    for (int i = 0; i < 3; ++i) { ab[i] = B[i]-A[i]; ac[i] = C[i]-A[i]; ap[i] = P[i]-A[i]; bp[i] = P[i]-B[i]; cp[i] = P[i]-C[i]; }
    double d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0 && d2 <= 0) { rs[0] = 0; rs[1] = 0; return; }
    double d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0 && d4 <= d3) { rs[0] = 1; rs[1] = 0; return; }
    double vc = d1*d4 - d3*d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { rs[0] = d1/(d1-d3); rs[1] = 0; return; }
    double d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0 && d5 <= d6) { rs[0] = 0; rs[1] = 1; return; }
    double vb = d5*d2 - d1*d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { rs[0] = 0; rs[1] = d2/(d2-d6); return; }
    double va = d3*d6 - d5*d4;
    if (va <= 0 && (d4-d3) >= 0 && (d5-d6) >= 0) { double w = (d4-d3)/((d4-d3)+(d5-d6)); rs[0] = 1-w; rs[1] = w; return; }
    double den = 1.0/(va+vb+vc); rs[0] = vb*den; rs[1] = vc*den;
}

// small symmetric pseudo-inverse via cyclic Jacobi (n <= 12)
static void pinv_sym(int n, const double* A, double* out, double rcond) {
    std::vector<double> a(A, A + n*n), v(n*n, 0.0);
    for (int i = 0; i < n; ++i) v[i*n+i] = 1;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0; for (int i = 0; i < n; ++i) for (int j = i+1; j < n; ++j) off += a[i*n+j]*a[i*n+j];
        if (off < 1e-30) break;
        for (int p = 0; p < n; ++p) for (int q = p+1; q < n; ++q) {
            double apq = a[p*n+q]; if (std::fabs(apq) < 1e-300) continue;
            double th = (a[q*n+q] - a[p*n+p]) / (2*apq);
            double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th*th + 1)), c = 1/std::sqrt(t*t+1), s = t*c;
            for (int k = 0; k < n; ++k) { double akp = a[k*n+p], akq = a[k*n+q]; a[k*n+p] = c*akp - s*akq; a[k*n+q] = s*akp + c*akq; }
            for (int k = 0; k < n; ++k) { double apk = a[p*n+k], aqk = a[q*n+k]; a[p*n+k] = c*apk - s*aqk; a[q*n+k] = s*apk + c*aqk; }
            for (int k = 0; k < n; ++k) { double vkp = v[k*n+p], vkq = v[k*n+q]; v[k*n+p] = c*vkp - s*vkq; v[k*n+q] = s*vkp + c*vkq; }
        }
    }
    double emax = 0; for (int i = 0; i < n; ++i) emax = std::max(emax, std::fabs(a[i*n+i]));
    for (int i = 0; i < n*n; ++i) out[i] = 0;
    for (int k = 0; k < n; ++k) { double e = a[k*n+k]; if (std::fabs(e) <= rcond*emax) continue;
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) out[i*n+j] += v[i*n+k]*v[j*n+k]/e; }
}

// ---------------------------------------------------------------- projection
py::tuple project(const std::string& name, Arr X, Arr P, int iters) {
    ET e = parse(name); int nn = nn_of(e), d = dim_of(e);
    auto x = X.unchecked<3>(); auto p = P.unchecked<2>();
    py::ssize_t q = p.shape(0);
    Arr XI({q, (py::ssize_t)d}); Arr D({q});
    auto xi_out = XI.mutable_unchecked<2>(); auto d_out = D.mutable_unchecked<1>();
    const double* Xp = X.data(); const double* Pp = P.data();
    double* XIp = XI.mutable_data(); double* Dp = D.mutable_data();
    {
    py::gil_scoped_release release;
    #pragma omp parallel for schedule(static)
    for (py::ssize_t i = 0; i < q; ++i) {
        const double* Xe = Xp + i*nn*3; const double* pt = Pp + i*3;
        double xi[3] = {0, 0, 0}, N[8], dN[24];
        if (e == ET::Line2) {
            double dd[3], ap[3]; for (int k = 0; k < 3; ++k) { dd[k] = Xe[3+k]-Xe[k]; ap[k] = pt[k]-Xe[k]; }
            double t = std::min(1.0, std::max(0.0, dot3(ap, dd)/std::max(dot3(dd, dd), 1e-300))); xi[0] = 2*t-1;
        } else if (e == ET::Tri3) { tri_closest(Xe, Xe+3, Xe+6, pt, xi);
        } else {
            if (e == ET::Tet4) { xi[0] = xi[1] = xi[2] = 0.25; }
            for (int it = 0; it < iters; ++it) {
                shape(e, xi, N, dN);
                double r[3] = {-pt[0], -pt[1], -pt[2]}, J[3][3] = {{0}};
                for (int a = 0; a < nn; ++a) for (int k = 0; k < 3; ++k) { r[k] += N[a]*Xe[3*a+k];
                    for (int j = 0; j < d; ++j) J[k][j] += Xe[3*a+k]*dN[d*a+j]; }
                double H[9] = {0}, g[3] = {0};
                for (int a = 0; a < d; ++a) { for (int k = 0; k < 3; ++k) g[a] += J[k][a]*r[k];
                    for (int b = 0; b < d; ++b) for (int k = 0; k < 3; ++k) H[a*d+b] += J[k][a]*J[k][b];
                    H[a*d+a] += 1e-14; }
                double Hi[9]; pinv_sym(d, H, Hi, 1e-14);
                for (int a = 0; a < d; ++a) { double s = 0; for (int b = 0; b < d; ++b) s += Hi[a*d+b]*g[b]; xi[a] -= s; }
                clamp(e, xi);
            }
        }
        shape(e, xi, N, dN);
        double r[3] = {-pt[0], -pt[1], -pt[2]};
        for (int a = 0; a < nn; ++a) for (int k = 0; k < 3; ++k) r[k] += N[a]*Xe[3*a+k];
        for (int k = 0; k < d; ++k) XIp[i*d+k] = xi[k];
        Dp[i] = std::sqrt(dot3(r, r));
    }
    }
    (void)xi_out; (void)d_out; (void)x;
    return py::make_tuple(XI, D);
}

// ------------------------------------------------- local rigid (moment) correction
// P: (3ns x 3nm) dense, xm (nm x 3), xs (ns x 3), patterns as CSR (ptr, idx).
// Returns CSR (indptr, indices, data) of the corrected operator.
py::tuple local_rigid(Arr P, Arr xm, Arr xs, IArr ptr, IArr idx, double L) {
    auto Pp = P.data(); auto Xm = xm.data(); auto Xs = xs.data();
    const long long* pp = ptr.data(); const long long* ii = idx.data();
    py::ssize_t N1 = P.shape(1), ns = xs.shape(0);
    std::vector<long long> indptr(3*ns + 1, 0);
    for (py::ssize_t j = 0; j < ns; ++j) for (int d = 0; d < 3; ++d) indptr[3*j+d+1] = indptr[3*j+d] + 3*(pp[j+1]-pp[j]);
    IArr Iout(indptr[3*ns]); Arr Dout(indptr[3*ns]);
    long long* Io = Iout.mutable_data(); double* Do = Dout.mutable_data();
    {
    py::gil_scoped_release release;
    #pragma omp parallel for schedule(dynamic, 16)
    for (py::ssize_t j = 0; j < ns; ++j) {
        long long m = pp[j+1]-pp[j], nc = 3*m;
        std::vector<double> A(6*nc, 0.0);
        for (long long k = 0; k < m; ++k) {
            long long node = ii[pp[j]+k];
            double r[3]; for (int c = 0; c < 3; ++c) r[c] = (Xm[3*node+c]-Xs[3*j+c])/L;
            for (int d1 = 0; d1 < 3; ++d1) {
                A[d1*nc + 3*k+d1] = 1.0;
                // (r x e_d1)
                double e[3] = {0, 0, 0}; e[d1] = 1;
                double cr[3] = {r[1]*e[2]-r[2]*e[1], r[2]*e[0]-r[0]*e[2], r[0]*e[1]-r[1]*e[0]};
                for (int c = 0; c < 3; ++c) A[(3+c)*nc + 3*k+d1] = cr[c];
            }
        }
        // two stages: force rows (0..2) exact, moment rows (3..5) least squares in null(Af)
        // Af Af^T = m I3 (each force row has m ones) -> projection = subtract per-component mean
        std::vector<double> Am(3*nc);
        for (int a = 0; a < 3; ++a) {
            double mean[3] = {0, 0, 0};
            for (long long k = 0; k < m; ++k) for (int c = 0; c < 3; ++c) mean[c] += A[(3+a)*nc + 3*k+c];
            for (int c = 0; c < 3; ++c) mean[c] /= (double)m;
            for (long long k = 0; k < m; ++k) for (int c = 0; c < 3; ++c) Am[a*nc + 3*k+c] = A[(3+a)*nc + 3*k+c] - mean[c];
        }
        double MM[9] = {0}, Gm[9];
        for (int a = 0; a < 3; ++a) for (int b2 = 0; b2 < 3; ++b2) { double s = 0;
            for (long long c = 0; c < nc; ++c) s += Am[a*nc+c]*Am[b2*nc+c]; MM[a*3+b2] = s; }
        pinv_sym(3, MM, Gm, 1e-10);
        for (int d = 0; d < 3; ++d) {
            long long row = 3*j+d, o = indptr[row];
            std::vector<double> R(nc);
            for (long long k = 0; k < m; ++k) for (int c = 0; c < 3; ++c) {
                long long col = 3*ii[pp[j]+k]+c; R[3*k+c] = Pp[row*N1 + col]; Io[o+3*k+c] = col; }
            // stage 1: force rows exact (per component c: sum_k R[3k+c] = delta_cd)
            for (int c = 0; c < 3; ++c) { double s = (c == d) ? 1.0 : 0.0;
                for (long long k = 0; k < m; ++k) s -= R[3*k+c];
                for (long long k = 0; k < m; ++k) R[3*k+c] += s/(double)m; }
            // stage 2: moment rows in the force null space
            double res[3]; for (int a = 0; a < 3; ++a) { double s = 0;
                for (long long c = 0; c < nc; ++c) s -= A[(3+a)*nc+c]*R[c]; res[a] = s; }
            double y[3]; for (int a = 0; a < 3; ++a) { double s = 0; for (int b2 = 0; b2 < 3; ++b2) s += Gm[a*3+b2]*res[b2]; y[a] = s; }
            for (long long c = 0; c < nc; ++c) { double s = R[c]; for (int a = 0; a < 3; ++a) s += Am[a*nc+c]*y[a]; Do[o+c] = s; }
        }
    }
    }
    IArr Ip(indptr.size()); std::copy(indptr.begin(), indptr.end(), Ip.mutable_data());
    return py::make_tuple(Ip, Iout, Dout);
}

int num_threads() {
#ifdef _OPENMP
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;  // built without OpenMP (e.g. Apple clang)
#endif
#else
    return 1;
#endif
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "ncmproj C++/OpenMP kernels";
    m.def("project", &project, py::arg("etype"), py::arg("X"), py::arg("P"), py::arg("iters") = 15,
          "Closest-point projection of P[q] on element X[q] -> (xi, dist)");
    m.def("local_rigid", &local_rigid, "Local a priori rigid (moment) correction -> CSR arrays");
    m.def("num_threads", &num_threads);
}
