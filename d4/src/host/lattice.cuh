// Lattice points and Ewald search use mctc-lib and multicharge (Apache-2.0).

using V3 = std::array<double, 3>;

void cross(const double* a, const double* b, double* c)
{
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

double det3(const double* L) { double c[3]; cross(L + 3, L + 6, c); return L[0] * c[0] + L[1] * c[1] + L[2] * c[2]; }

void inv3(const double* L, double* I)
{
    const double d = det3(L);
    I[0] = (L[4] * L[8] - L[5] * L[7]) / d, I[1] = (L[2] * L[7] - L[1] * L[8]) / d, I[2] = (L[1] * L[5] - L[2] * L[4]) / d;
    I[3] = (L[5] * L[6] - L[3] * L[8]) / d, I[4] = (L[0] * L[8] - L[2] * L[6]) / d, I[5] = (L[2] * L[3] - L[0] * L[5]) / d;
    I[6] = (L[3] * L[7] - L[4] * L[6]) / d, I[7] = (L[1] * L[6] - L[0] * L[7]) / d, I[8] = (L[0] * L[4] - L[1] * L[3]) / d;
}

void translations(const double* L, double rc, int* rep)
{
    for (int k = 0; k < 3; ++k) {
        double n[3];
        cross(L + 3 * ((k + 1) % 3), L + 3 * ((k + 2) % 3), n);
        const double nn = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        const double c = (n[0] * L[3 * k] + n[1] * L[3 * k + 1] + n[2] * L[3 * k + 2]) / nn;
        rep[k] = (int)std::ceil(std::fabs(rc / c));
    }
}

std::vector<double> lattice_points(const double* L, const int* rep, bool origin)
{
    std::vector<double> out;
    for (int ix = 0; ix <= rep[0]; ++ix)
        for (int iy = 0; iy <= rep[1]; ++iy)
            for (int iz = 0; iz <= rep[2]; ++iz) {
                if (!origin && ix == 0 && iy == 0 && iz == 0) continue;
                for (int jx = 1; jx >= (ix > 0 ? -1 : 1); jx -= 2)
                    for (int jy = 1; jy >= (iy > 0 ? -1 : 1); jy -= 2)
                        for (int jz = 1; jz >= (iz > 0 ? -1 : 1); jz -= 2)
                            for (int d = 0; d < 3; ++d)
                                out.push_back(L[d] * ix * jx + L[3 + d] * iy * jy + L[6 + d] * iz * jz);
            }
    return out;
}

double search_alpha(const double* L)
{
    const double vol = std::fabs(det3(L));
    double I[9], R[9];
    inv3(L, I);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) R[3 * a + b] = 2 * PI * I[3 * b + a];
    double rlen = 1e300, dlen = 1e300;
    for (int k = 0; k < 3; ++k) {
        rlen = std::min(rlen, R[3 * k] * R[3 * k] + R[3 * k + 1] * R[3 * k + 1] + R[3 * k + 2] * R[3 * k + 2]);
        dlen = std::min(dlen, L[3 * k] * L[3 * k] + L[3 * k + 1] * L[3 * k + 1] + L[3 * k + 2] * L[3 * k + 2]);
    }
    rlen = std::sqrt(rlen), dlen = std::sqrt(dlen);
    const double tol = std::sqrt(DEPS);
    auto rec = [&](double g, double a) { return 4.0 * PI * (std::exp(-0.25 * g * g / (a * a)) / (vol * g * g)); };
    auto dir = [&](double r, double a) { return std::erfc(a * r) / r; };
    auto diff = [&](double a) { return (rec(4 * rlen, a) - rec(5 * rlen, a)) - (dir(2 * dlen, a) - dir(3 * dlen, a)); };
    const double big = 1.7976931348623157e308, a0 = 1e-8;
    int stat = 0;
    double alpha = a0, d = diff(alpha), al = 0, ar = 0;
    while (d < -tol && alpha <= big) alpha *= 2, d = diff(alpha);
    if (alpha > big) stat = 1;
    else if (alpha == a0) stat = 2;
    if (!stat) {
        al = 0.5 * alpha;
        while (d < tol && alpha <= big) alpha *= 2, d = diff(alpha);
        if (alpha > big) stat = 3;
    }
    if (!stat) {
        ar = alpha;
        alpha = 0.5 * (al + ar);
        int ibs = 0;
        d = diff(alpha);
        while (std::fabs(d) > tol && ibs <= 30) {
            if (d < 0) al = alpha;
            else ar = alpha;
            alpha = 0.5 * (al + ar);
            d = diff(alpha);
            ++ibs;
        }
        if (ibs > 30) stat = 4;
    }
    return stat ? 0.25 : alpha;
}

// Adapted from dftd4 4.3.0 utils.f90 (LGPL-3.0-or-later), 2026-10-19.
__host__ __device__ inline double shift_back(double v)
{
    const double e = 1e-14;
    double o = v;
    if (v < -e) o = v + ceil(-v);
    if (v > 1.0 + e) o = v - floor(v);
    if (fabs(v - 1.0) < e) o = v - 1.0;
    return o;
}

__host__ __device__ inline void wrap_atom(const double* xa, bool per, const double* L, const double* I, double* x)
{
    double v[3];
    for (int d = 0; d < 3; ++d) v[d] = xa[d] / BOHR;
    if (!per) {
        for (int d = 0; d < 3; ++d) x[d] = v[d];
        return;
    }
    double f[3];
    for (int b = 0; b < 3; ++b) f[b] = shift_back(fma(v[2], I[6 + b], fma(v[0], I[b], v[1] * I[3 + b])));
    for (int d = 0; d < 3; ++d) x[d] = fma(L[6 + d], f[2], fma(L[d], f[0], f[1] * L[3 + d]));
}
struct M9 {
    double v[9];
};
__global__ void k_wrap(int N, const double* __restrict__ xa, const int* __restrict__ ord, int per, M9 L, M9 I, double* __restrict__ x)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) wrap_atom(xa + 3 * (size_t)(ord ? ord[i] : i), per, L.v, I.v, x + 3 * (size_t)i);
}

int fft_size(int n)
{
    for (;; ++n) {
        int m = n;
        for (int f : {2, 3, 5, 7})
            while (m % f == 0) m /= f;
        if (m == 1) return n;
    }
}

double bspline(int p, double x)
{
    if (p == 2) return (x < 0 || x > 2) ? 0.0 : 1.0 - std::fabs(x - 1.0);
    return (x * bspline(p - 1, x) + (p - x) * bspline(p - 1, x - 1)) / (p - 1);
}
