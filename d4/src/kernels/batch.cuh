
struct BEw {
    const Ew* E;
    const int *aoff, *a2s;
    const long long *eoff, *moff, *foff, *goff;
    int B;
};
__device__ __forceinline__ int bstruct(const long long* off, int B, long long v)
{
    int lo = 0, hi = B;
    while (hi - lo > 1) {
        const int m = (lo + hi) >> 1;
        if (off[m] <= v) lo = m;
        else hi = m;
    }
    return lo;
}

__global__ void kb_sf(BEw b, const double* __restrict__ x, double* C, double* Sn)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= b.foff[b.B]) return;
    const int s = bstruct(b.foff, b.B, id);
    const Ew& E = b.E[s];
    const long l = id - b.foff[s];
    const int i = b.aoff[s] + (int)(l / E.ng), g = (int)(l - (l / E.ng) * E.ng);
    const double p = x[3 * i] * E.G[3 * g] + x[3 * i + 1] * E.G[3 * g + 1] + x[3 * i + 2] * E.G[3 * g + 2];
    double sv, cv;
    sincos(p, &sv, &cv);
    C[id] = cv;
    Sn[id] = sv;
}

__global__ void kb_amat(BEw b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, const double* __restrict__ C,
                        const double* __restrict__ Sn, double* __restrict__ A)
{
    const long id0 = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id0 >= b.eoff[b.B]) return;
    const int s = bstruct(b.eoff, b.B, id0), a0 = b.aoff[s];
    const long N = b.aoff[s + 1] - a0, id = id0 - b.eoff[s];
    const Ew E = b.E[s];
    x += 3 * a0, sp += a0, A += b.moff[s];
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
    if (E.ng) {
        const double *f = C + b.foff[s], *g = Sn + b.foff[s];
        const double *ci = f + i * E.ng, *cj = f + j * E.ng, *si_ = g + i * E.ng, *sj_ = g + j * E.ng;
        double r = 0;
        for (int k = 0; k < E.ng; ++k) r += E.gfac[k] * (ci[k] * cj[k] + si_[k] * sj_[k]);
        v += r;
    }
    A[i + j * N] = v;
}

__global__ void kb_eeq_force(BEw b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, const double* __restrict__ q,
                             const double* __restrict__ lam, double* __restrict__ out)
{
    const int s = b.a2s[blockIdx.x], a0 = b.aoff[s], N = b.aoff[s + 1] - a0, m = blockIdx.x - a0, sm = sp[a0 + m];
    const Ew E = b.E[s];
    x += 3 * a0, sp += a0, q += a0, lam += a0;
    double acc[12];
    for (int k = 0; k < 12; ++k) acc[k] = 0.0;
    for (int i = threadIdx.x; i < N; i += BT) {
        const bool diag = i == m;
        if (diag && E.mode == 0) continue;
        const double ri = S.rad[sp[i]], rm = S.rad[sm];
        const double gam = 1.0 / sqrt(ri * ri + rm * rm);
        double val, g[3], st[6];
        amat_entry<true>(E, x + 3 * i, x + 3 * m, diag, gam, val, g, st);
        if (!diag) {
            const double W = lam[i] * q[m] + q[i] * lam[m];
            acc[0] -= W * g[0], acc[1] -= W * g[1], acc[2] -= W * g[2];
        }
        const double ws = lam[m] * q[i];
        acc[3] -= ws * st[0], acc[4] -= ws * st[5], acc[5] -= ws * st[4];
        acc[6] -= ws * st[5], acc[7] -= ws * st[1], acc[8] -= ws * st[3];
        acc[9] -= ws * st[4], acc[10] -= ws * st[3], acc[11] -= ws * st[2];
    }
    block_store<12>(acc, out + 12 * (size_t)(a0 + m));
}

__global__ void kb_rec_sums(BEw b, const double* __restrict__ C, const double* __restrict__ Sn, const double* __restrict__ q,
                            const double* __restrict__ lam, double* __restrict__ out)
{
    const int s = bstruct(b.goff, b.B, blockIdx.x), a0 = b.aoff[s], N = b.aoff[s + 1] - a0, g = (int)(blockIdx.x - b.goff[s]);
    const int ng = b.E[s].ng;
    C += b.foff[s], Sn += b.foff[s], q += a0, lam += a0;
    double acc[4] = {0, 0, 0, 0};
    for (int j = threadIdx.x; j < N; j += BT) {
        const double c = C[(size_t)j * ng + g], sv = Sn[(size_t)j * ng + g];
        acc[0] += q[j] * c, acc[1] += q[j] * sv, acc[2] += lam[j] * c, acc[3] += lam[j] * sv;
    }
    block_store<4>(acc, out + 4 * (size_t)blockIdx.x);
}

__global__ void kb_rec_grad(int N, BEw b, const double* __restrict__ C, const double* __restrict__ Sn, const double* __restrict__ q,
                            const double* __restrict__ lam, const double* __restrict__ sums, double* __restrict__ grad)
{
    const int mg = blockIdx.x * blockDim.x + threadIdx.x;
    if (mg >= N) return;
    const int s = b.a2s[mg], m = mg - b.aoff[s];
    const Ew& E = b.E[s];
    if (!E.ng) return;
    C += b.foff[s], Sn += b.foff[s], sums += 4 * b.goff[s];
    double g0 = 0, g1 = 0, g2 = 0;
    for (int g = 0; g < E.ng; ++g) {
        const double c = C[(size_t)m * E.ng + g], sv = Sn[(size_t)m * E.ng + g];
        const double* sm = sums + 4 * g;
        const double f = E.gfac[g] * (lam[mg] * (-sv * sm[0] + c * sm[1]) + q[mg] * (-sv * sm[2] + c * sm[3]));
        g0 += f * E.G[3 * g], g1 += f * E.G[3 * g + 1], g2 += f * E.G[3 * g + 2];
    }
    grad[3 * mg] = -g0, grad[3 * mg + 1] = -g1, grad[3 * mg + 2] = -g2;
}

__global__ void kb_rec_sigma(BEw b, const double* __restrict__ sums, double* __restrict__ out)
{
    const int s = blockIdx.x;
    const Ew& E = b.E[s];
    sums += 4 * b.goff[s];
    double acc[9];
    for (int k = 0; k < 9; ++k) acc[k] = 0.0;
    for (int g = threadIdx.x; g < E.ng; g += BT) {
        const double* G = E.G + 3 * g;
        const double* sm = sums + 4 * g;
        const double g2 = G[0] * G[0] + G[1] * G[1] + G[2] * G[2];
        const double f = -E.gfac[g] * (sm[2] * sm[0] + sm[3] * sm[1]), h = 2.0 / g2 + 0.5 / (E.alpha * E.alpha);
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) acc[3 * a + c] += f * (h * G[a] * G[c] - (a == c ? 1.0 : 0.0));
    }
    block_store<9>(acc, out + 9 * (size_t)s);
}
