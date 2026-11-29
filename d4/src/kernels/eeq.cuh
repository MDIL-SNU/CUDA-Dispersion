
// Wigner–Seitz tie rules follow multicharge 0.5.0 (Apache-2.0).
__device__ unsigned ws_ties(const Ew& E, double dx, double dy, double dz, int& nimg)
{
    double r2k[27], rmin = 1e300;
    for (int k = 0; k < 27; ++k) {
        const double vx = dx - E.ws[3 * k], vy = dy - E.ws[3 * k + 1], vz = dz - E.ws[3 * k + 2];
        const double r2 = vx * vx + vy * vy + vz * vz;
        r2k[k] = r2 < SQEPS ? 1e300 : r2;
        rmin = fmin(rmin, r2k[k]);
    }
    unsigned m = 0;
    nimg = 0;
    for (int k = 0; k < 27; ++k)
        if (r2k[k] < 1e299 && r2k[k] - rmin <= 0.01) {
            m |= 1u << k;
            ++nimg;
        }
    return m;
}

template <bool DER>
__device__ void rs_sum(const Ew& E, double vx, double vy, double vz, double gam, double& val, double* g, double* s)
{
    const double al = E.alpha;
    for (int t = 0; t < E.nd; ++t) {
        const double ux = vx + E.dt[3 * t], uy = vy + E.dt[3 * t + 1], uz = vz + E.dt[3 * t + 2];
        const double r2 = ux * ux + uy * uy + uz * uz;
        if (E.mode == 2 && r2 > E.rcut2) continue;
        if (E.mode == 1 && fmin(al, gam) * fmin(al, gam) * r2 >= (DER ? 74.0 : 36.6)) continue;
        const double r = sqrt(r2);
        if (r < SQEPS) continue;
        double w;
        if (E.mode == 1) {
            val += erf(gam * r) / r - erf(al * r) / r;
            if (!DER) continue;
            w = 2 * gam * exp(-r2 * gam * gam) / (SQRTPI * r2) - erf(r * gam) / (r2 * r) - 2 * al * exp(-r2 * al * al) / (SQRTPI * r2) +
                erf(r * al) / (r2 * r);
        } else {
            const double phi = (erfc(al * r) - erfc(gam * r)) / r;
            val += phi;
            if (!DER) continue;
            w = (2 / SQRTPI * (gam * exp(-r2 * gam * gam) - al * exp(-r2 * al * al)) - phi) / r2;
        }
        g[0] += w * ux;
        g[1] += w * uy;
        g[2] += w * uz;
        s[0] += w * ux * ux;
        s[1] += w * uy * uy;
        s[2] += w * uz * uz;
        s[3] += w * uy * uz;
        s[4] += w * ux * uz;
        s[5] += w * ux * uy;
    }
}

template <bool DER>
__device__ void amat_entry(const Ew& E, const double* xa, const double* xb, bool diag, double gam, double& val, double* g, double* s)
{
    val = 0.0;
    if (DER)
        for (int k = 0; k < 6; ++k) s[k] = (k < 3 ? (g[k] = 0.0) : 0.0);
    const double vx = xb[0] - xa[0], vy = xb[1] - xa[1], vz = xb[2] - xa[2];
    if (E.mode == 0) {
        if (diag) return;
        const double r2 = vx * vx + vy * vy + vz * vz, r = sqrt(r2);
        val = erf(gam * r) / r;
        if (DER) {
            const double w = 2 * gam * exp(-gam * gam * r2) / (SQRTPI * r2) - erf(gam * r) / (r2 * r);
            g[0] = w * vx, g[1] = w * vy, g[2] = w * vz;
            s[0] = w * vx * vx, s[1] = w * vy * vy, s[2] = w * vz * vz, s[3] = w * vy * vz, s[4] = w * vx * vz, s[5] = w * vx * vy;
        }
        return;
    }
    if (E.mode == 2) {
        rs_sum<DER>(E, diag ? 0.0 : vx, diag ? 0.0 : vy, diag ? 0.0 : vz, gam, val, g, s);
        return;
    }
    int nimg;
    const unsigned m = ws_ties(E, -vx, -vy, -vz, nimg);
    double gg[3] = {0, 0, 0}, ss[6] = {0, 0, 0, 0, 0, 0}, v = 0;
    for (int k = 0; k < 27; ++k) {
        if (!(m >> k & 1u)) continue;
        const int ks = diag ? k - 1 : k;
        const double ix = (diag ? 0.0 : vx) + E.ws[3 * ks], iy = (diag ? 0.0 : vy) + E.ws[3 * ks + 1], iz = (diag ? 0.0 : vz) + E.ws[3 * ks + 2];
        rs_sum<DER>(E, ix, iy, iz, gam, v, gg, ss);
    }
    const double wsw = 1.0 / nimg;
    val = v * wsw;
    if (DER) {
        for (int k = 0; k < 3; ++k) g[k] = gg[k] * wsw;
        for (int k = 0; k < 6; ++k) s[k] = ss[k] * wsw;
    }
}

__global__ void k_amat(int N, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Ew E, double* __restrict__ A)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)N * (N + 1) / 2) return;
    long i = (long)((sqrt(8.0 * id + 1.0) - 1.0) / 2.0);
    while (i * (i + 1) / 2 > id) --i;
    while ((i + 1) * (i + 2) / 2 <= id) ++i;
    const long j = id - i * (i + 1) / 2;
    const int si = sp[i], sj = sp[j];
    const bool diag = i == j;
    const double ri = S.rad[si], rj = S.rad[sj];
    const double gam = 1.0 / sqrt(ri * ri + rj * rj);
    double v;
    amat_entry<false>(E, x + 3 * i, x + 3 * j, diag, gam, v, nullptr, nullptr);
    if (diag) v += S.eeta[si] + SQRT2PI / ri - (E.mode ? 2 * E.alpha / SQRTPI : 0.0);
    A[i + j * (long)N] = v;
}

__global__ void k_sf(int N, const double* __restrict__ x, Ew E, double* C, double* Sn)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)N * E.ng) return;
    const int i = (int)(id / E.ng), g = (int)(id - (long)i * E.ng);
    const double p = x[3 * i] * E.G[3 * g] + x[3 * i + 1] * E.G[3 * g + 1] + x[3 * i + 2] * E.G[3 * g + 2];
    double s, c;
    sincos(p, &s, &c);
    C[id] = c;
    Sn[id] = s;
}

__device__ double a_entry(int i, int j, const double* __restrict__ x, const int* __restrict__ sp, const Spec& S, const Ew& E,
                          const double* __restrict__ C, const double* __restrict__ Sn)
{
    const int a = max(i, j), c = min(i, j), sa = sp[a], sc = sp[c];
    const bool diag = a == c;
    const double ra = S.rad[sa], rc = S.rad[sc];
    double v;
    amat_entry<false>(E, x + 3 * a, x + 3 * c, diag, 1.0 / sqrt(ra * ra + rc * rc), v, nullptr, nullptr);
    if (diag) v += S.eeta[sa] + SQRT2PI / ra - (E.mode ? 2 * E.alpha / SQRTPI : 0.0);
    if (E.ng) {
        const double *ca = C + (size_t)a * E.ng, *cc = C + (size_t)c * E.ng, *sa_ = Sn + (size_t)a * E.ng, *sc_ = Sn + (size_t)c * E.ng;
        double r = 0;
        for (int g = 0; g < E.ng; ++g) r += E.gfac[g] * (ca[g] * cc[g] + sa_[g] * sc_[g]);
        v += r;
    }
    return v;
}

__global__ void k_rec_p(int N, Ew E, const double* __restrict__ C, const double* __restrict__ Sn, const double* __restrict__ p,
                        double* __restrict__ out)
{
    const int g = blockIdx.x;
    double acc[2] = {0, 0};
    for (int j = threadIdx.x; j < N; j += BT) acc[0] += p[j] * C[(size_t)j * E.ng + g], acc[1] += p[j] * Sn[(size_t)j * E.ng + g];
    block_store<2>(acc, out + 2 * g);
}

__global__ void k_aop(int b, int N, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Ew E, const double* __restrict__ C,
                      const double* __restrict__ Sn, const double* __restrict__ rp, const double* __restrict__ p, double* __restrict__ y)
{
    const int i = b + blockIdx.x, si = sp[i];
    const double ri = S.rad[si];
    double acc[1] = {0.0};
    for (int j = threadIdx.x; j < N; j += BT) {
        const int a = max(i, j), c = min(i, j);
        const double rj = S.rad[sp[j]];
        double v;
        amat_entry<false>(E, x + 3 * a, x + 3 * c, i == j, 1.0 / sqrt(ri * ri + rj * rj), v, nullptr, nullptr);
        if (i == j) v += S.eeta[si] + SQRT2PI / ri - (E.mode ? 2 * E.alpha / SQRTPI : 0.0);
        acc[0] += v * p[j];
    }
    for (int g = threadIdx.x; g < E.ng; g += BT)
        acc[0] += E.gfac[g] * (C[(size_t)i * E.ng + g] * rp[2 * g] + Sn[(size_t)i * E.ng + g] * rp[2 * g + 1]);
    block_store<1>(acc, y + i);
}

__global__ void k_amat_rec(int N, Ew E, const double* __restrict__ C, const double* __restrict__ Sn, double* __restrict__ A)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)N * (N + 1) / 2) return;
    long i = (long)((sqrt(8.0 * id + 1.0) - 1.0) / 2.0);
    while (i * (i + 1) / 2 > id) --i;
    while ((i + 1) * (i + 2) / 2 <= id) ++i;
    const long j = id - i * (i + 1) / 2;
    const double *ci = C + i * E.ng, *cj = C + j * E.ng, *si = Sn + i * E.ng, *sj = Sn + j * E.ng;
    double v = 0;
    for (int g = 0; g < E.ng; ++g) v += E.gfac[g] * (ci[g] * cj[g] + si[g] * sj[g]);
    A[i + j * (long)N] += v;
}
