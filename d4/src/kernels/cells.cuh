
struct GridGeo {
    int nb[3], per, noff;
    double L[9];
};
struct Grid {
    GridGeo g;
    const int *start, *atoms, *bin, *off;
};

__host__ __device__ inline bool grid_off(const GridGeo& G, const int* off, int bi, int k, int& bn, double* T, int* s)
{
    const int* o = off + 3 * k;
    int b[3] = {bi / (G.nb[1] * G.nb[2]), (bi / G.nb[2]) % G.nb[1], bi % G.nb[2]};
    for (int d = 0; d < 3; ++d) {
        const int v = b[d] + o[d];
        s[d] = v >= 0 ? v / G.nb[d] : -((-v + G.nb[d] - 1) / G.nb[d]);
        b[d] = v - s[d] * G.nb[d];
        if (!G.per && s[d] != 0) return false;
    }
    bn = (b[0] * G.nb[1] + b[1]) * G.nb[2] + b[2];
    for (int d = 0; d < 3; ++d) T[d] = s[0] * G.L[d] + s[1] * G.L[3 + d] + s[2] * G.L[6 + d];
    return true;
}

__device__ int pairs_prefix(const Grid& G, int i, int* pre)
{
    const int bi = G.bin[i];
    for (int k = threadIdx.x; k < G.g.noff; k += blockDim.x) {
        int bn, s[3];
        double T[3];
        pre[k + 1] = grid_off(G.g, G.off, bi, k, bn, T, s) ? G.start[bn + 1] - G.start[bn] : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        pre[0] = 0;
        for (int k = 0; k < G.g.noff; ++k) pre[k + 1] += pre[k];
    }
    __syncthreads();
    return pre[G.g.noff];
}

__device__ __forceinline__ int pair_at(const Grid& G, int i, const double* __restrict__ x, const int* pre, int c, double* d)
{
    int lo = 0, hi = G.g.noff;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (pre[mid] <= c) lo = mid;
        else hi = mid;
    }
    int bn, s[3];
    double T[3];
    grid_off(G.g, G.off, G.bin[i], lo, bn, T, s);
    const int j = G.atoms[G.start[bn] + c - pre[lo]];
    for (int k = 0; k < 3; ++k) d[k] = x[3 * i + k] - (x[3 * j + k] + T[k]);
    return j;
}

template <class F>
__device__ void for_pairs(const Grid& G, int i, const double* __restrict__ x, int* pre, F f)
{
    const int tot = pairs_prefix(G, i, pre);
    for (int c = threadIdx.x; c < tot; c += blockDim.x) {
        double d[3];
        const int j = pair_at(G, i, x, pre, c, d);
        f(j, d[0], d[1], d[2]);
    }
}

struct PairX {
    const float4 *xh, *xl;
    const float* ts;
    int smax;
    const float4* pc;
    const float4* pt;
};

__device__ __forceinline__ bool grid_off_i(const GridGeo& G, const int* off, int bi, int k, int& bn, int* s)
{
    const int* o = off + 3 * k;
    int b[3] = {bi / (G.nb[1] * G.nb[2]), (bi / G.nb[2]) % G.nb[1], bi % G.nb[2]};
    for (int d = 0; d < 3; ++d) {
        const int v = b[d] + o[d];
        s[d] = v >= 0 ? v / G.nb[d] : -((-v + G.nb[d] - 1) / G.nb[d]);
        b[d] = v - s[d] * G.nb[d];
        if (!G.per && s[d] != 0) return false;
    }
    bn = (b[0] * G.nb[1] + b[1]) * G.nb[2] + b[2];
    return true;
}

__device__ __forceinline__ void a_of(const PairX& P, const int* s, float4 xh, float4 xl, float4& ah, float4& al)
{
    const int n = 2 * P.smax + 1;
    const float* t = P.ts + 6 * (((s[0] + P.smax) * n + s[1] + P.smax) * n + s[2] + P.smax);
    pairp::df_sub(xh.x, xl.x, t[0], t[3], ah.x, al.x);
    pairp::df_sub(xh.y, xl.y, t[1], t[4], ah.y, al.y);
    pairp::df_sub(xh.z, xl.z, t[2], t[5], ah.z, al.z);
}

__host__ __device__ inline size_t smem32(int noff, int nsh, bool tab, int extra)
{
    return (tab ? 32 * (size_t)nsh + 8 * (size_t)noff : 0) + 4 * (size_t)(noff + 1) + 8 * (size_t)pairp::KN * BT + 4 * (size_t)(BT + 1) +
           4 * (size_t)extra;
}

template <bool TAB, class Far, class Near, class Setup>
__device__ void loop32(const Grid& G, const PairX& P, int i, float*& extra, int*& pre, Far far, Near near, Setup setup)
{
    extern __shared__ float4 sm4[];
    const int noff = G.g.noff, ns1 = 2 * P.smax + 1, nsh = TAB ? ns1 * ns1 * ns1 : 0;
    float4 *Ah = sm4, *Al = sm4 + nsh;
    pre = (int*)(sm4 + 2 * nsh);
    int* sb = pre + noff + 1;
    int* sh = sb + (TAB ? noff : 0);
    int* nl = sh + (TAB ? noff : 0);
    extra = (float*)(nl + 2 * pairp::KN * BT + BT + 1);
    setup();
    const float4 xih = P.xh[i], xil = P.xl[i];
    const int bi = G.bin[i];
    for (int k = threadIdx.x; k < nsh; k += BT) {
        const int s[3] = {k / (ns1 * ns1) - P.smax, (k / ns1) % ns1 - P.smax, k % ns1 - P.smax};
        a_of(P, s, xih, xil, Ah[k], Al[k]);
    }
    for (int k = threadIdx.x; k < noff; k += BT) {
        int bn, s[3];
        const bool ok = grid_off_i(G.g, G.off, bi, k, bn, s);
        pre[k + 1] = ok ? G.start[bn + 1] - G.start[bn] : 0;
        if (TAB) {
            sb[k] = ok ? G.start[bn] : 0;
            sh[k] = ok ? ((s[0] + P.smax) * ns1 + s[1] + P.smax) * ns1 + s[2] + P.smax : 0;
        }
    }
    __syncthreads();
    const int tot = block_prefix(pre, noff);
    if (TAB) {
        for (int k = threadIdx.x; k < noff; k += BT) sb[k] -= pre[k];
        __syncthreads();
    }
    int k = 0, nn = 0, c = threadIdx.x;
    for (;;) {
        for (; c < tot && nn < pairp::KN; c += BT) {
            while (pre[k + 1] <= c) ++k;
            int j;
            float4 ah, al;
            if (TAB) {
                j = G.atoms[c + sb[k]];
                ah = Ah[sh[k]], al = Al[sh[k]];
            } else {
                int bn, s[3];
                grid_off_i(G.g, G.off, bi, k, bn, s);
                j = G.atoms[G.start[bn] + c - pre[k]];
                a_of(P, s, xih, xil, ah, al);
            }
            const float4 h = P.xh[j], l = P.xl[j];
            const float dx = pairp::dcomp(ah.x, al.x, h.x, l.x), dy = pairp::dcomp(ah.y, al.y, h.y, l.y),
                        dz = pairp::dcomp(ah.z, al.z, h.z, l.z);
            if (far(j, __float_as_int(h.w), dx, dy, dz, pairp::r2_32(dx, dy, dz))) nl[nn++ * BT + threadIdx.x] = c;
        }
        if (c >= tot) break;
        for (int q = 0; q < nn; ++q) near(nl[q * BT + threadIdx.x]);
        nn = 0;
    }
    int *cl = nl + pairp::KN * BT, *cnt = cl + pairp::KN * BT;
    cnt[threadIdx.x + 1] = nn;
    __syncthreads();
    const int nall = block_prefix(cnt, BT), o = cnt[threadIdx.x];
    for (int q = 0; q < nn; ++q) cl[o + q] = nl[q * BT + threadIdx.x];
    __syncthreads();
    for (int e = threadIdx.x; e < nall; e += BT) near(cl[e]);
}

inline Cut cut_of(double cn, double cnq, double d2, double d3)
{
    const float lo = 1.f - pairp::GB, hi = 1.f + pairp::GB;
    auto b = [](double r, float g) { return (float)(r * r) * g; };
    return Cut{cn, cnq, d2, d3, b(cn, lo), b(cn, hi), b(cnq, lo), b(cnq, hi), b(d2, lo), b(d2, hi)};
}
constexpr float RN2F = (float)(pairp::RNEAR * pairp::RNEAR);

__global__ void k_px(int N, const double* __restrict__ x, const int* __restrict__ sp, float4* xh, float4* xl)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float h[3], l[3];
    for (int d = 0; d < 3; ++d) h[d] = (float)x[3 * i + d], l[d] = (float)(x[3 * i + d] - (double)h[d]);
    xh[i] = make_float4(h[0], h[1], h[2], __int_as_float(sp[i]));
    xl[i] = make_float4(l[0], l[1], l[2], 0.f);
}
