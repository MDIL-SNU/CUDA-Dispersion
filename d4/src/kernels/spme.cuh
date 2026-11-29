

template <bool FILL>
__global__ void k_ell(int b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Grid G, double alpha, double rc2, int cap,
                      int* __restrict__ cnt, int* __restrict__ cmax, int* __restrict__ ej, double* __restrict__ ev, double* __restrict__ ew,
                      double* __restrict__ ed, float* __restrict__ ev32)
{
    extern __shared__ int pre[];
    __shared__ int wc[BT / 32];
    const int row = blockIdx.x, i = b + row;
    const int tot = pairs_prefix(G, i, pre);
    const double ri = S.rad[sp[i]];
    int n = 0;
    for (int base = 0; base < tot; base += BT) {
        const int c = base + threadIdx.x;
        double d[3] = {0, 0, 0}, r2 = 1e300;
        int j = 0;
        if (c < tot) {
            j = pair_at(G, i, x, pre, c, d);
            r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        }
        const bool in = r2 <= rc2 && r2 >= SQEPS * SQEPS;
        int t;
        const int k = n + block_compact(in, wc, t);
        if (FILL && in) {
            const double r = sqrt(r2), rj = S.rad[sp[j]], gam = 1.0 / sqrt(ri * ri + rj * rj);
            const double phi = (erfc(alpha * r) - erfc(gam * r)) / r;
            const size_t e = (size_t)row * cap + k;
            ej[e] = j, ev[e] = phi, ev32[e] = (float)phi;
            ew[e] = (2 / SQRTPI * (gam * exp(-r2 * gam * gam) - alpha * exp(-r2 * alpha * alpha)) - phi) / r2;
            ed[3 * e] = d[0], ed[3 * e + 1] = d[1], ed[3 * e + 2] = d[2];
        }
        n += t;
    }
    if (threadIdx.x == 0) {
        cnt[row] = n;
        if (!FILL) atomicMax(cmax, n);
    }
}

__global__ void k_split_diag(int N, const int* __restrict__ sp, Spec S, double alpha, double* dg)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dg[i] = S.eeta[sp[i]] + SQRT2PI / S.rad[sp[i]] - 2 * alpha / SQRTPI;
}

template <class T>
__global__ void k_ell_mv(int b, int no, int cap, const int* __restrict__ cnt, const int* __restrict__ ej, const T* __restrict__ ev,
                         const double* __restrict__ dg, const T* __restrict__ rec, const double* __restrict__ p, double* __restrict__ y)
{
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= no) return;
    const int i = b + w, n = cnt[w];
    const size_t o = (size_t)w * cap;
    T s = 0;
    for (int k = lane; k < n; k += 32) s += ev[o + k] * (T)p[ej[o + k]];
    for (int k = 16; k > 0; k >>= 1) s += __shfl_down_sync(0xffffffffu, s, k);
    if (lane == 0) y[i] = (double)(s + (T)(dg[i] * p[i]) + rec[i]);
}

struct Pme {
    int K[3], p;
    double KI[9];
    double R[9];
};
constexpr int PMAX = 8;

__global__ void k_pme_spl(int N, const double* __restrict__ x, Pme P, int* __restrict__ kb, double* __restrict__ w, double* __restrict__ dw)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 3 * N) return;
    const int i = id / 3, a = id - 3 * i, p = P.p;
    const double u = x[3 * i] * P.KI[a] + x[3 * i + 1] * P.KI[3 + a] + x[3 * i + 2] * P.KI[6 + a];
    const double fl = floor(u), t = u - fl;
    double d[PMAX];
    for (int k = 0; k < PMAX; ++k) d[k] = 0.0;
    d[1] = t, d[0] = 1.0 - t;
    auto raise = [&](int k) {
        const double div = 1.0 / (k - 1);
        d[k - 1] = div * t * d[k - 2];
        for (int j = 1; j <= k - 2; ++j) d[k - j - 1] = div * ((t + j) * d[k - j - 2] + (k - j - t) * d[k - j - 1]);
        d[0] = div * (1.0 - t) * d[0];
    };
    for (int k = 3; k <= p - 1; ++k) raise(k);
    double* wo = w + (size_t)id * p;
    double* dwo = dw + (size_t)id * p;
    dwo[0] = -d[0];
    for (int j = 1; j < p; ++j) dwo[j] = d[j - 1] - d[j];
    raise(p);
    for (int j = 0; j < p; ++j) wo[j] = d[j];
    int k0 = ((int)fl - p + 1) % P.K[a];
    kb[id] = k0 < 0 ? k0 + P.K[a] : k0;
}

__global__ void k_pme_scale(int N, const double* __restrict__ p, double* sc)
{
    __shared__ double sh[BT];
    double m = 0.0;
    for (int i = threadIdx.x; i < N; i += BT) m = fmax(m, fabs(p[i]));
    sh[threadIdx.x] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < BT; ++k) m = fmax(m, sh[k]);
        sc[0] = m > 0.0 ? ldexp(1.0, 40 - ilogb(m)) : 1.0;
    }
}

__global__ void k_pme_spread(int N, Pme P, const int* __restrict__ kb, const double* __restrict__ w, const double* __restrict__ p,
                             const double* __restrict__ sc, unsigned long long* __restrict__ acc)
{
    const int pp = P.p * P.p, id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= N * pp) return;
    const int i = id / pp, r = id - i * pp, j0 = r / P.p, j1 = r - j0 * P.p;
    const double v = p[i] * sc[0] * w[(size_t)(3 * i) * P.p + j0] * w[(size_t)(3 * i + 1) * P.p + j1];
    if (v == 0.0) return;
    int i0 = kb[3 * i] + j0, i1 = kb[3 * i + 1] + j1;
    i0 -= i0 >= P.K[0] ? P.K[0] : 0, i1 -= i1 >= P.K[1] ? P.K[1] : 0;
    const size_t row = ((size_t)i0 * P.K[1] + i1) * P.K[2];
    const double* w2 = w + (size_t)(3 * i + 2) * P.p;
    for (int j2 = 0; j2 < P.p; ++j2) {
        int i2 = kb[3 * i + 2] + j2;
        i2 -= i2 >= P.K[2] ? P.K[2] : 0;
        atomicAdd(&acc[row + i2], (unsigned long long)__double2ll_rn(v * w2[j2]));
    }
}

template <class T>
__global__ void k_pme_fix(size_t n, unsigned long long* __restrict__ acc, const double* __restrict__ sc, T* __restrict__ g)
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    g[k] = (T)((double)(long long)acc[k] / sc[0]);
    acc[k] = 0ull;
}

template <class C, class T>
__global__ void k_pme_mul(size_t n, C* __restrict__ s, const T* __restrict__ infl)
{
    const size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) s[k].x *= infl[k], s[k].y *= infl[k];
}

template <class T>
__global__ void k_pme_gather(int b, int e, Pme P, const int* __restrict__ kb, const double* __restrict__ w, const T* __restrict__ g, T* __restrict__ out)
{
    const int i = b + ((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31, p = P.p;
    if (i >= e) return;
    T s = 0;
    for (int k = lane; k < p * p * p; k += 32) {
        const int j0 = k / (p * p), j1 = (k / p) % p, j2 = k % p;
        int i0 = kb[3 * i] + j0, i1 = kb[3 * i + 1] + j1, i2 = kb[3 * i + 2] + j2;
        i0 -= i0 >= P.K[0] ? P.K[0] : 0, i1 -= i1 >= P.K[1] ? P.K[1] : 0, i2 -= i2 >= P.K[2] ? P.K[2] : 0;
        s += (T)(w[(size_t)(3 * i) * p + j0] * w[(size_t)(3 * i + 1) * p + j1] * w[(size_t)(3 * i + 2) * p + j2]) *
             g[((size_t)i0 * P.K[1] + i1) * P.K[2] + i2];
    }
    for (int k = 16; k > 0; k >>= 1) s += __shfl_down_sync(0xffffffffu, s, k);
    if (lane == 0) out[i] = s;
}
