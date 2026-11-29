
__global__ void k_eeq_force(int b, int N, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Ew E, const double* __restrict__ q,
                            const double* __restrict__ lam, double* __restrict__ out)
{
    const int m = b + blockIdx.x, sm = sp[m];
    double acc[12];
    for (int k = 0; k < 12; ++k) acc[k] = 0.0;
    for (int i = threadIdx.x; i < N; i += BT) {
        const bool diag = i == m;
        if (diag && E.mode == 0) continue;
        const double ri = S.rad[sp[i]], rm = S.rad[sm];
        const double gam = 1.0 / sqrt(ri * ri + rm * rm);
        double val, g[3], s[6];
        amat_entry<true>(E, x + 3 * i, x + 3 * m, diag, gam, val, g, s);
        if (!diag) {
            const double W = lam[i] * q[m] + q[i] * lam[m];
            acc[0] -= W * g[0], acc[1] -= W * g[1], acc[2] -= W * g[2];
        }
        const double ws = lam[m] * q[i];
        acc[3] -= ws * s[0], acc[4] -= ws * s[5], acc[5] -= ws * s[4];
        acc[6] -= ws * s[5], acc[7] -= ws * s[1], acc[8] -= ws * s[3];
        acc[9] -= ws * s[4], acc[10] -= ws * s[3], acc[11] -= ws * s[2];
    }
    block_store<12>(acc, out + 12 * m);
}

__global__ void k_rec_sums(int N, Ew E, const double* __restrict__ C, const double* __restrict__ Sn, const double* __restrict__ q,
                           const double* __restrict__ lam, double* __restrict__ out)
{
    const int g = blockIdx.x;
    double acc[4] = {0, 0, 0, 0};
    for (int j = threadIdx.x; j < N; j += BT) {
        const double c = C[(size_t)j * E.ng + g], s = Sn[(size_t)j * E.ng + g];
        acc[0] += q[j] * c, acc[1] += q[j] * s, acc[2] += lam[j] * c, acc[3] += lam[j] * s;
    }
    block_store<4>(acc, out + 4 * g);
}

__global__ void k_rec_grad(int b, int e, Ew E, const double* __restrict__ C, const double* __restrict__ Sn, const double* __restrict__ q,
                           const double* __restrict__ lam, const double* __restrict__ sums, double* __restrict__ grad)
{
    const int m = b + blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= e) return;
    double g0 = 0, g1 = 0, g2 = 0;
    for (int g = 0; g < E.ng; ++g) {
        const double c = C[(size_t)m * E.ng + g], s = Sn[(size_t)m * E.ng + g];
        const double* sm = sums + 4 * g;
        const double f = E.gfac[g] * (lam[m] * (-s * sm[0] + c * sm[1]) + q[m] * (-s * sm[2] + c * sm[3]));
        g0 += f * E.G[3 * g], g1 += f * E.G[3 * g + 1], g2 += f * E.G[3 * g + 2];
    }
    grad[3 * m] = -g0, grad[3 * m + 1] = -g1, grad[3 * m + 2] = -g2;
}

__global__ void k_rec_sigma(Ew E, const double* __restrict__ sums, double* __restrict__ out)
{
    double acc[9];
    for (int k = 0; k < 9; ++k) acc[k] = 0.0;
    for (int g = threadIdx.x; g < E.ng; g += BT) {
        const double* G = E.G + 3 * g;
        const double* sm = sums + 4 * g;
        const double g2 = G[0] * G[0] + G[1] * G[1] + G[2] * G[2];
        const double f = -E.gfac[g] * (sm[2] * sm[0] + sm[3] * sm[1]), h = 2.0 / g2 + 0.5 / (E.alpha * E.alpha);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) acc[3 * a + b] += f * (h * G[a] * G[b] - (a == b ? 1.0 : 0.0));
    }
    block_store<9>(acc, out);
}

__global__ void k_ell_force(int b, int no, int cap, const int* __restrict__ cnt, const int* __restrict__ ej, const double* __restrict__ ew,
                            const double* __restrict__ ed, const double* __restrict__ q, const double* __restrict__ lam, double* __restrict__ out)
{
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= no) return;
    const int m = b + w, n = cnt[w];
    const size_t o = (size_t)w * cap;
    double a[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = lane; k < n; k += 32) {
        const int j = ej[o + k];
        const double wv = ew[o + k], *d = ed + 3 * (o + k);
        if (j != m) {
            const double W = (lam[j] * q[m] + q[j] * lam[m]) * wv;
            a[0] -= W * d[0], a[1] -= W * d[1], a[2] -= W * d[2];
        }
        const double ws = lam[m] * q[j] * wv;
        a[3] -= ws * d[0] * d[0], a[4] -= ws * d[1] * d[1], a[5] -= ws * d[2] * d[2];
        a[6] -= ws * d[1] * d[2], a[7] -= ws * d[0] * d[2], a[8] -= ws * d[0] * d[1];
    }
    for (int c = 0; c < 9; ++c)
        for (int k = 16; k > 0; k >>= 1) a[c] += __shfl_down_sync(0xffffffffu, a[c], k);
    if (lane == 0) {
        double* r = out + 12 * (size_t)m;
        r[0] = a[0], r[1] = a[1], r[2] = a[2];
        r[3] = a[3], r[4] = a[8], r[5] = a[7], r[6] = a[8], r[7] = a[4], r[8] = a[6], r[9] = a[7], r[10] = a[6], r[11] = a[5];
    }
}

__global__ void k_pme_grad(int b, int e, Pme P, const int* __restrict__ kb, const double* __restrict__ w, const double* __restrict__ dw,
                           const double* __restrict__ gq, const double* __restrict__ gl, const double* __restrict__ q,
                           const double* __restrict__ lam, double* __restrict__ grad)
{
    const int i = b + ((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31, p = P.p;
    if (i >= e) return;
    double s[6] = {0, 0, 0, 0, 0, 0};
    const double *w0 = w + (size_t)(3 * i) * p, *w1 = w0 + p, *w2 = w1 + p, *d0 = dw + (size_t)(3 * i) * p, *d1 = d0 + p, *d2 = d1 + p;
    for (int k = lane; k < p * p * p; k += 32) {
        const int j0 = k / (p * p), j1 = (k / p) % p, j2 = k % p;
        int i0 = kb[3 * i] + j0, i1 = kb[3 * i + 1] + j1, i2 = kb[3 * i + 2] + j2;
        i0 -= i0 >= P.K[0] ? P.K[0] : 0, i1 -= i1 >= P.K[1] ? P.K[1] : 0, i2 -= i2 >= P.K[2] ? P.K[2] : 0;
        const size_t o = ((size_t)i0 * P.K[1] + i1) * P.K[2] + i2;
        const double u0 = d0[j0] * w1[j1] * w2[j2], u1 = w0[j0] * d1[j1] * w2[j2], u2 = w0[j0] * w1[j1] * d2[j2];
        s[0] += u0 * gq[o], s[1] += u1 * gq[o], s[2] += u2 * gq[o];
        s[3] += u0 * gl[o], s[4] += u1 * gl[o], s[5] += u2 * gl[o];
    }
    for (int c = 0; c < 6; ++c)
        for (int k = 16; k > 0; k >>= 1) s[c] += __shfl_down_sync(0xffffffffu, s[c], k);
    if (lane == 0)
        for (int d = 0; d < 3; ++d) {
            double g = 0;
            for (int a = 0; a < 3; ++a) g += P.KI[3 * d + a] * (lam[i] * s[a] + q[i] * s[3 + a]);
            grad[3 * i + d] = -g;
        }
}

constexpr int VIR_BLOCKS = 120;
__global__ void k_pme_vir(Pme P, double alpha, const double2* __restrict__ fq, const double2* __restrict__ fl, const double* __restrict__ infl,
                          double* __restrict__ part)
{
    const int K2h = P.K[2] / 2 + 1;
    const size_t n = (size_t)P.K[0] * P.K[1] * K2h;
    double acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += (size_t)gridDim.x * blockDim.x) {
        if (infl[k] == 0.0) continue;
        const int k3 = (int)(k % K2h), k1 = (int)((k / K2h) % P.K[1]), k0 = (int)(k / ((size_t)K2h * P.K[1]));
        const int m[3] = {k0 <= P.K[0] / 2 ? k0 : k0 - P.K[0], k1 <= P.K[1] / 2 ? k1 : k1 - P.K[1], k3};
        double G[3];
        for (int d = 0; d < 3; ++d) G[d] = m[0] * P.R[d] + m[1] * P.R[3 + d] + m[2] * P.R[6 + d];
        const double g2 = G[0] * G[0] + G[1] * G[1] + G[2] * G[2], h = 2.0 / g2 + 0.5 / (alpha * alpha);
        const double wt = (k3 == 0 || 2 * k3 == P.K[2]) ? 1.0 : 2.0;
        const double f = -wt * infl[k] * (fl[k].x * fq[k].x + fl[k].y * fq[k].y);
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) acc[3 * a + c] += f * (h * G[a] * G[c] - (a == c ? 1.0 : 0.0));
    }
    block_store<9>(acc, part + 9 * blockIdx.x);
}
