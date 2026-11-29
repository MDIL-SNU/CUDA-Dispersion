
__global__ void k_col(int N, const double* __restrict__ two, int c, double* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = two[15 * (size_t)i + c];
}

__global__ void k_dedcn(int N, const double* __restrict__ two, const unsigned long long* __restrict__ acc, const double* __restrict__ lam,
                        const double* __restrict__ dxdcn, double* __restrict__ dedcn, double* __restrict__ cq, float2* __restrict__ dc32)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double d = __dadd_rn(two[15 * (size_t)i + 4], __ddiv_rn((double)(long long)acc[3 * (size_t)N + i], FX)),
                 c = __dmul_rn(lam[i], dxdcn[i]);
    dedcn[i] = d, cq[i] = c, dc32[i] = make_float2(__double2float_rn(d), __double2float_rn(c));
}

__device__ double i128_rn(__int128 t)
{
    if (!t) return 0.0;
    const unsigned __int128 u = t < 0 ? -(unsigned __int128)t : (unsigned __int128)t;
    const unsigned long long hi = (unsigned long long)(u >> 64);
    double d;
    if (!hi) d = __ull2double_rn((unsigned long long)u);
    else {
        const int sh = 64 - __clzll((long long)hi);
        unsigned long long m = (unsigned long long)(u >> sh);
        if (u & (((unsigned __int128)1 << sh) - 1)) m |= 1;
        d = __dmul_rn(__ull2double_rn(m), (double)((unsigned __int128)1 << sh));
    }
    return t < 0 ? -d : d;
}

constexpr int KO_T = 768, KO_A = 256;
__global__ void __launch_bounds__(KO_T) k_out_sum(int N, int nc, const unsigned long long* __restrict__ cl, const unsigned long long* __restrict__ acc,
                                                  int na, const double* __restrict__ elag, const double* __restrict__ rsig,
                                                  const double* __restrict__ two, const double* __restrict__ eqf, const double* __restrict__ cng,
                                                  double* __restrict__ E, double* __restrict__ vir, int* nf)
{
    __shared__ double ch[34], tile[10][KO_A + 1];
    __shared__ __int128 part[34][32];
    const int t = threadIdx.x, w = t >> 5;
    if (w < 24) {
        __int128 v = 0;
        if (cl)
            for (int k = t & 31; k < nc; k += 32) v += (long long)cl[(size_t)w * nc + k];
        part[w][t & 31] = v;
    }
    if (w < 10) {
        __int128 v = (t & 31) ? 0 : (long long)acc[4 * (size_t)N + w];
        for (int k = t & 31; k < na; k += 32) v += (long long)acc[4 * (size_t)N + 11 + 10 * (size_t)k + w];
        part[24 + w][t & 31] = v;
    }
    __syncthreads();
    if (t < 34) {
        __int128 v = 0;
        for (int l = 0; l < 32; ++l) v += part[t][l];
        ch[t] = t < 24 ? __ddiv_rn(i128_rn(v), cpd4::S56) : __ddiv_rn(i128_rn(v), FXE);
    }
    __syncthreads();
    const int m[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
    double s = 0.0;
    if (t == 0) s = __dadd_rn(__dadd_rn(ch[24], *elag), __dadd_rn(ch[0], ch[1]));
    else if (t < 10) {
        const int k = t - 1;
        const double cps = __dadd_rn(__dadd_rn(ch[2 + m[k]], ch[8 + m[k]]), ch[16 + m[k]]);
        s = __dadd_rn(__dadd_rn(ch[25 + k], rsig[k]), cps);
    }
    for (int a0 = 0; a0 < N; a0 += KO_A) {
        const int na = min(KO_A, N - a0);
        for (int j = t; j < 10 * na; j += KO_T) {
            const int r = j / na, a = j % na;
            const size_t i = a0 + (size_t)a;
            tile[r][a] = r == 0 ? two[15 * i] : __dadd_rn(__dadd_rn(two[15 * i + 5 + r], eqf[12 * i + 2 + r]), cng[12 * i + 2 + r]);
        }
        __syncthreads();
        if (t < 10)
            for (int a = 0; a < na; ++a) s = __dadd_rn(s, tile[t][a]);
        __syncthreads();
    }
    if (t == 0) {
        if (E) *E = __dmul_rn(s, HARTREE);
    } else if (t < 10 && vir) vir[t - 1] = __dmul_rn(-s, HARTREE);
    if (t < 10 && !isfinite(s)) *nf = 1;
}

__global__ void k_out_f(int b, int n, const int* __restrict__ inv, const double* __restrict__ two, const double* __restrict__ eqf,
                        const double* __restrict__ rg, const double* __restrict__ cng, const unsigned long long* __restrict__ acc, double* __restrict__ F)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 3 * n) return;
    const size_t r = b + id / 3, i = inv ? inv[r] : r, d = id % 3;
    double g = __dadd_rn(__dadd_rn(__dadd_rn(two[15 * i + 1 + d], eqf[12 * i + d]), rg[3 * i + d]), cng[12 * i + d]);
    g = __dadd_rn(g, __ddiv_rn((double)(long long)acc[3 * i + d], FX));
    F[id] = __ddiv_rn(__dmul_rn(-g, HARTREE), BOHR);
}

__global__ void k_in_chk(int N, const int* __restrict__ Z, const int* __restrict__ zc, const int* __restrict__ tag, const int* __restrict__ tc,
                         const double* __restrict__ cell, const double* __restrict__ cc, BSt* st)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool d = i < N && (Z[i] != zc[i] || (tag && tag[i] != tc[i]));
    if (cell && i < 9) d = d || __double_as_longlong(cell[i]) != __double_as_longlong(cc[i]);
    if (d) atomicOr(&st->over, OV_IN);
}

struct HistP {
    const double* s[4];
};

__global__ void k_predict(int N, int n, HistP h, double* __restrict__ g)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int c[4][4] = {{1, 0, 0, 0}, {2, -1, 0, 0}, {3, -3, 1, 0}, {4, -6, 4, -1}};
    double v = 0.0;
    for (int k = 0; k < n; ++k) v = __fma_rn((double)c[n - 1][k], h.s[k][i], v);
    g[i] = v;
}

__global__ void k_shift_sum(int N, int adj, double Q, const double* __restrict__ g, double* __restrict__ sh)
{
    double s = 0.0;
    for (int i = 0; i < N; ++i) s = __dadd_rn(s, g[i]);
    *sh = adj ? __ddiv_rn(s, (double)N) : __ddiv_rn(__dsub_rn(Q, s), (double)N);
}

__global__ void k_shift(int N, int adj, const double* __restrict__ sh, double* __restrict__ g)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) g[i] = adj ? __dsub_rn(g[i], *sh) : __dadd_rn(g[i], *sh);
}

__global__ void k_fill(size_t n, double v, double* __restrict__ out)
{
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = v;
}

__global__ void k_remap(int N, const int* __restrict__ map, const double* __restrict__ old, double* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = map[i] >= 0 ? old[map[i]] : 0.0;
}


__global__ void kb_q(int B, const int* __restrict__ aoff, const int* __restrict__ ip, const int* __restrict__ info, const double* __restrict__ chg,
                     const double* __restrict__ s, const double* __restrict__ t, double* __restrict__ q, double* __restrict__ st, int* __restrict__ bad)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= B) return;
    const int a0 = aoff[k], a1 = aoff[k + 1];
    double ss = 0.0, tt = 0.0;
    for (int i = a0; i < a1; ++i) ss = __dadd_rn(ss, s[i]), tt = __dadd_rn(tt, t[i]);
    const double c = __ddiv_rn(__dsub_rn(ss, chg[k]), tt);
    if (info[ip[k]] || !isfinite(c)) {
        for (int i = a0; i < a1; ++i) q[i] = 0.0;
        st[k] = 0.0, bad[k] = 1;
        return;
    }
    for (int i = a0; i < a1; ++i) q[i] = __fma_rn(-t[i], c, s[i]);
    st[k] = tt, bad[k] = 0;
}

__global__ void kb_lam(int B, const int* __restrict__ aoff, const double* __restrict__ st, const double* __restrict__ mu, const double* __restrict__ t,
                       double* __restrict__ lam)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= B) return;
    const int a0 = aoff[k], a1 = aoff[k + 1];
    if (st[k] == 0.0) {
        for (int i = a0; i < a1; ++i) lam[i] = 0.0;
        return;
    }
    double sm = 0.0;
    for (int i = a0; i < a1; ++i) sm = __dadd_rn(sm, mu[i]);
    const double c = __ddiv_rn(sm, st[k]);
    for (int i = a0; i < a1; ++i) lam[i] = __fma_rn(-t[i], c, mu[i]);
}

__global__ void __launch_bounds__(32) kb_out_sum(int N, int nc, const int* __restrict__ aoff, const int* __restrict__ coff,
                                                 const unsigned long long* __restrict__ cl, const unsigned long long* __restrict__ acc,
                                                 const double* __restrict__ rsig, const double* __restrict__ two, const double* __restrict__ eqf,
                                                 const double* __restrict__ cng, double* __restrict__ E, double* __restrict__ vir, int* nf)
{
    __shared__ double ch[24];
    const int s = blockIdx.x, t = threadIdx.x, a0 = aoff[s], a1 = aoff[s + 1];
    if (t < 24) {
        __int128 v = 0;
        for (int k = coff[s]; k < coff[s + 1]; ++k) v += (long long)cl[(size_t)t * nc + k];
        ch[t] = __ddiv_rn(i128_rn(v), cpd4::S56);
    }
    __syncthreads();
    const int m[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
    const size_t e0 = 4 * (size_t)N + 10 * (size_t)s;
    if (t == 0) {
        double e = __dadd_rn(__dadd_rn(__ddiv_rn((double)(long long)acc[e0], FXE), 0.0), __dadd_rn(ch[0], ch[1]));
        for (int i = a0; i < a1; ++i) e = __dadd_rn(e, two[15 * (size_t)i]);
        E[s] = __dmul_rn(e, HARTREE);
        if (!isfinite(e)) *nf = 1;
    } else if (t < 10) {
        const int k = t - 1;
        const double cps = __dadd_rn(__dadd_rn(ch[2 + m[k]], ch[8 + m[k]]), ch[16 + m[k]]);
        double v = __dadd_rn(__dadd_rn(__ddiv_rn((double)(long long)acc[e0 + 1 + k], FXE), rsig[9 * (size_t)s + k]), cps);
        for (int i = a0; i < a1; ++i)
            v = __dadd_rn(v, __dadd_rn(__dadd_rn(two[15 * (size_t)i + 6 + k], eqf[12 * (size_t)i + 3 + k]), cng[12 * (size_t)i + 3 + k]));
        vir[9 * (size_t)s + k] = __dmul_rn(-v, HARTREE);
        if (!isfinite(v)) *nf = 1;
    }
}

__global__ void kb_scatter(int N, int B, const long long* __restrict__ dst, const int* __restrict__ a2s, const int* __restrict__ idx,
                           const int* __restrict__ bad, const double* __restrict__ o, double* __restrict__ E, double* __restrict__ F,
                           double* __restrict__ vir, double* __restrict__ q)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double *oE = o, *oV = o + B, *oF = o + 10 * (size_t)B, *oq = oF + 3 * (size_t)N;
    if (i < N && !bad[a2s[i]]) {
        if (F)
            for (int d = 0; d < 3; ++d) F[3 * dst[i] + d] = oF[3 * (size_t)i + d];
        if (q) q[dst[i]] = oq[i];
    }
    if (i < B && !bad[i]) {
        if (E) E[idx[i]] = oE[i];
        if (vir)
            for (int k = 0; k < 9; ++k) vir[9 * (size_t)idx[i] + k] = oV[9 * (size_t)i + k];
    }
}
