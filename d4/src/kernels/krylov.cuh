
__global__ void k_sai_apply(int N, int nJmax, const int* __restrict__ J, const double* __restrict__ M, const double* __restrict__ r,
                            double* __restrict__ z)
{
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    double s = 0;
    for (int k = lane; k < nJmax; k += 32) {
        const int j = J[(size_t)i * nJmax + k];
        if (j >= 0) s += M[(size_t)i * nJmax + k] * r[j];
    }
    for (int k = 16; k > 0; k >>= 1) s += __shfl_down_sync(0xffffffffu, s, k);
    if (lane == 0) z[i] = s;
}

__global__ void __launch_bounds__(1024) k_proj(int N, double* v)
{
    __shared__ double sh[1024];
    double s = 0.0;
    for (int i = threadIdx.x; i < N; i += 1024) s += v[i];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = 512; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    const double m = sh[0] / N;
    for (int i = threadIdx.x; i < N; i += 1024) v[i] -= m;
}

constexpr int KMAX = 300;

// Adapted from glibc 2.39 e_hypot.c (LGPL-2.1-or-later).
// Original copyright (C) 2021-2024 Free Software Foundation, Inc.
__host__ __device__ double hypot_glibc(double x, double y)
{
#ifdef __CUDA_ARCH__
#define HMUL(a, b) __dmul_rn(a, b)
#else
#define HMUL(a, b) ((a) * (b))
#endif
    const double ax = fabs(x), ay = fabs(y);
    if (!(ax <= DBL_MAX) || !(ay <= DBL_MAX)) return (isinf(x) || isinf(y)) ? (double)INFINITY : x + y;
    double a = fmax(ax, ay), b = fmin(ax, ay), sc = 1.0;
    if (a > 0x1p+511) {
        if (HMUL(a, 0x1p-54) >= b) return a + b;
        a = HMUL(a, 0x1p-600), b = HMUL(b, 0x1p-600), sc = 0x1p+600;
    } else if (b < 0x1p-511) {
        if (HMUL(b, 0x1p+54) <= a) return a + b;
        a = HMUL(a, 0x1p+600), b = HMUL(b, 0x1p+600), sc = 0x1p-600;
    } else if (HMUL(a, 0x1p-54) >= b) return a + b;
    const double t1 = b + b;
    double r;
    if (a <= t1) {
        const double t2 = a - b;
        r = sqrt(fma(a, t1, HMUL(t2, t2)));
    } else r = sqrt(fma(a, a, HMUL(b, b)));
    return HMUL(r, sc);
#undef HMUL
}

#if CUDART_VERSION >= 12040
struct KS {
    double one, mone, zero;
    double d0, d1, dB, dP;
    double a, ap, ib, sigM1;
    double bn, gbn, rtol, rb;
    double nb, fl;
    double rz, rz2, pw, al, mal, be;
    int o, it, iters, err, n64, n32;
    double H[KMAX * (KMAX + 1)], cs[KMAX], sn[KMAX], g[KMAX + 1], hk[KMAX + 1];
};

__device__ __forceinline__ void kset(cudaGraphConditionalHandle h, bool v) { cudaGraphSetConditional(h, v ? 1u : 0u); }

__global__ void k_kpre(KS* s, int ref)
{
    s->one = 1.0, s->mone = -1.0, s->zero = 0.0;
    if (ref) s->bn = __dsqrt_rn(s->d0), s->fl = __dmul_rn(1e-12, __dsqrt_rn(s->nb));
    s->o = 0, s->iters = 0, s->err = 0, s->n64 = 0, s->n32 = 0;
}

__global__ void k_kref(KS* s, double gtol, cudaGraphConditionalHandle outer, cudaGraphConditionalHandle inner)
{
    const double nr = __dsqrt_rn(s->d0);
    bool go = false;
    ++s->n64;
    const double st = __dmul_rn(s->bn, gtol);
    if (s->err || nr <= (st < s->fl ? s->fl : st)) {
    } else if (s->o == 30) s->err = 2;
    else {
        const double r = __ddiv_rn(__dmul_rn(__dmul_rn(gtol, 0.3), s->bn), nr);
        s->rtol = r < 1e-4 ? 1e-4 : r;
        go = true;
    }
    ++s->o;
    kset(outer, go), kset(inner, go);
}

__global__ void k_kinit(KS* s, int sq, int x0, double rtol, cudaGraphConditionalHandle go)
{
    s->gbn = sq ? __dsqrt_rn(s->d0) : s->d0;
    const double beta = sq ? __dsqrt_rn(s->d1) : s->d1;
    if (!x0) ++s->n64;
    if (rtol > 0) s->rtol = rtol;
    const double rb = __dmul_rn(s->rtol, s->gbn), fl = x0 ? 0.0 : __dmul_rn(1e-12, sq ? __dsqrt_rn(s->nb) : s->nb);
    s->rb = rb < fl ? fl : rb;
    s->g[0] = beta, s->it = 0;
    s->ib = beta > 0 ? __ddiv_rn(1.0, beta) : 1.0;
    if (!isfinite(beta)) s->err = 4;
    kset(go, !(fabs(beta) <= s->rb) && isfinite(beta));
}

__global__ void k_kb(KS* s) { s->a = __ddiv_rn(-s->dB, s->sigM1); }

__global__ void k_kproj(KS* s, int N) { s->ap = __ddiv_rn(-s->dP, (double)N); }

__global__ void k_kstep(KS* s, int j, int sq, int f32, int nl, const double* hb0, const double* hb1, cudaGraphConditionalHandle fin,
                        cudaGraphConditionalHandle go)
{
    double* hk = s->hk;
    for (int i = 0; i <= j; ++i) hk[i] = __dadd_rn(__dadd_rn(0.0, hb0[i]), hb1[i]);
    hk[j + 1] = sq ? __dsqrt_rn(s->d1) : s->d1;
    s->ib = hk[j + 1] > 0 ? __ddiv_rn(1.0, hk[j + 1]) : 1.0;
    for (int i = 0; i < j; ++i) {
        const double t = __fma_rn(s->cs[i], hk[i], __dmul_rn(s->sn[i], hk[i + 1]));
        hk[i + 1] = __fma_rn(-s->sn[i], hk[i], __dmul_rn(s->cs[i], hk[i + 1]));
        hk[i] = t;
    }
    const double den = hypot_glibc(hk[j], hk[j + 1]);
    s->cs[j] = __ddiv_rn(hk[j], den), s->sn[j] = __ddiv_rn(hk[j + 1], den);
    hk[j] = den, hk[j + 1] = 0.0;
    s->g[j + 1] = -__dmul_rn(s->sn[j], s->g[j]);
    s->g[j] = __dmul_rn(s->cs[j], s->g[j]);
    for (int i = 0; i <= j + 1; ++i) s->H[(size_t)j * (KMAX + 1) + i] = hk[i];
    ++(f32 ? s->n32 : s->n64);
    const int k = j + 1;
    const bool stop = fabs(s->g[k]) <= s->rb;
    if (!stop && k == KMAX) s->err = 1;
    else if (!stop && k == nl) s->err = 3;
    if (stop || k == KMAX || k == nl) s->it = k;
    kset(fin, stop), kset(go, !stop && k < nl);
}

__global__ void k_kback(const KS* s, int k, double* y)
{
    for (int i = k - 1; i >= 0; --i) {
        double t = s->g[i];
        for (int j = i + 1; j < k; ++j) t = __fma_rn(-s->H[(size_t)j * (KMAX + 1) + i], y[j], t);
        y[i] = __ddiv_rn(t, s->H[(size_t)i * (KMAX + 1) + i]);
    }
}

__global__ void k_kiter(KS* s) { s->iters += s->it; }

__global__ void k_cinit(KS* s, int sq, int x0, double rtol, cudaGraphConditionalHandle go)
{
    s->gbn = sq ? __dsqrt_rn(s->d0) : s->d0;
    const double rn = sq ? __dsqrt_rn(s->d1) : s->d1;
    if (!x0) ++s->n64;
    if (rtol > 0) s->rtol = rtol;
    const double rb = __dmul_rn(s->rtol, s->gbn), fl = x0 ? 0.0 : __dmul_rn(1e-12, sq ? __dsqrt_rn(s->nb) : s->nb);
    s->rb = rb < fl ? fl : rb;
    s->it = 0;
    if (!isfinite(rn)) s->err = 4;
    kset(go, !(rn <= s->rb) && isfinite(rn));
}
__global__ void k_cb(KS* s, int j)
{
    s->be = j ? __ddiv_rn(s->rz2, s->rz) : 0.0;
    s->rz = s->rz2;
}
__global__ void k_ca(KS* s, int brk)
{
    if (!isfinite(s->pw) || !isfinite(s->rz)) s->err = 4;
    else if (brk || s->pw <= 0 || s->rz <= 0) s->err = 5;
    s->al = s->err ? 0.0 : __ddiv_rn(s->rz, s->pw), s->mal = -s->al;
}
__global__ void k_ct(KS* s, int j, int sq, int f32, int nl, cudaGraphConditionalHandle go)
{
    const double rn = sq ? __dsqrt_rn(s->d1) : s->d1;
    ++(f32 ? s->n32 : s->n64);
    const int k = j + 1;
    const bool stop = rn <= s->rb;
    if (!stop && !s->err && !isfinite(rn)) s->err = 4;
    else if (!stop && !s->err && k == KMAX) s->err = 1;
    else if (!stop && !s->err && k == nl) s->err = 3;
    s->it = k;
    kset(go, !stop && !s->err && k < nl);
}
#endif
