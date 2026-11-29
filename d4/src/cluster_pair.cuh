#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

#ifndef CPAIR_MINB
#define CPAIR_MINB 0
#endif
#ifndef CPAIR_X
#define CPAIR_X 0
#endif

namespace cpair {

constexpr int W = 32;
constexpr int WPB = 4;
constexpr int QN = 512;
constexpr float GB = 9.5367431640625e-07f;

struct Ent {
    int I, J;
    unsigned jm;
    int sh;
    float oh[3], ol[3];
    int toff, pad;
};
struct Item {
    int I, e0, e1, cost;
};

struct View {
    const Ent* ent;
    const Item* item;
    const float4 *ph, *pl;
    const double* x;
    const double* T;
    unsigned long long *acc;
    unsigned long long *gacc;
    double L[9];
    int nslot, nc;
};

struct Pair {
    float dx, dy, dz, r2;
    int sj, aj, tix;
    bool on;
};
struct Near {
    int e, ai, aj, si, sj, tix;
    double d[3], r2;
};

__host__ __device__ inline double lat(double n0, double n1, double n2, const double* L, int d)
{
    return fma(n2, L[6 + d], fma(n0, L[d], n1 * L[3 + d]));
}
__host__ __device__ inline double box_gap2(const double* loP, const double* hiP, const double* tP, const double* loQ, const double* hiQ,
                                           const double* tQ)
{
    double s = 0.0;
    for (int d = 0; d < 3; ++d) {
        const double g = fmax(0.0, fmax(loQ[d] + tQ[d] - hiP[d] - tP[d], loP[d] + tP[d] - hiQ[d] - tQ[d]));
        s = fma(g, g, s);
    }
    return s;
}
__host__ __device__ inline double pt_gap2(const double* lo, const double* hi, const double* y)
{
    double s = 0.0;
    for (int d = 0; d < 3; ++d) {
        const double g = fmax(0.0, fmax(lo[d] - y[d], y[d] - hi[d]));
        s = fma(g, g, s);
    }
    return s;
}
__host__ __device__ inline int ceil_log2(double v)
{
    int e;
    const double m = frexp(v, &e);
    return m == 0.5 ? e - 1 : e;
}

__device__ __forceinline__ long long fix(float v, double s) { return __float2ll_rn(v * (float)s); }
__device__ __forceinline__ long long fix(double v, double s) { return __double2ll_rn(v * s); }

template <int NG, class T>
__device__ __forceinline__ T rsg(const T (&a)[NG], int lane)
{
    T k[NG];
#pragma unroll
    for (int t = 0; t < NG; ++t) k[t] = a[t];
#pragma unroll
    for (int h = NG / 2, o = 16; h >= 1; h /= 2, o /= 2) {
        const bool up = lane & o;
#pragma unroll
        for (int t = 0; t < h; ++t) k[t] = (up ? k[h + t] : k[t]) + __shfl_xor_sync(0xffffffffu, up ? k[t] : k[h + t], o);
    }
    T s = k[0];
#pragma unroll
    for (int o = 32 / NG / 2; o >= 1; o /= 2) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

template <class B>
struct WarpSh {
    float4 jh[W], jl[W];
    int q[QN];
    typename B::JSh jb;
};

template <int NG>
__device__ __forceinline__ void flush_g(const View& v, int I, const long long (&g)[NG])
{
#pragma unroll
    for (int c = 0; c < NG; ++c) {
        long long s = g[c];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if ((threadIdx.x & 31) == 0 && s) atomicAdd(v.gacc + (size_t)c * v.nc + I, (unsigned long long)s);
    }
}

template <class B>
__device__ __forceinline__ void near_batch(const B& b, const View& v, const Item& it, int k, bool ok)
{
    constexpr int NA = B::NA, NG = B::NG;
#if CPAIR_X == 1
    return;
#endif
    long long ga[NG];
#pragma unroll
    for (int c = 0; c < NG; ++c) ga[c] = 0;
    if (ok) {
    const int e = it.e0 + (k >> 15), jpos = (k >> 10) & 31, jj = (k >> 5) & 31, li = k & 31;
    const Ent en = v.ent[e];
    Near n;
    n.e = e, n.si = it.I * W + li, n.sj = en.J * W + jj, n.tix = en.toff + jpos * W + li;
    n.ai = __float_as_int(v.pl[n.si].w), n.aj = __float_as_int(v.pl[n.sj].w);
    double r2 = 0.0;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        n.d[c] = v.x[3 * n.ai + c] - (v.x[3 * n.aj + c] + v.T[3 * (size_t)e + c]);
        r2 += n.d[c] * n.d[c];
    }
    n.r2 = r2;
    double oi[NA > 0 ? NA : 1], oj[NA > 0 ? NA : 1], og[NG];
#pragma unroll
    for (int c = 0; c < (NA > 0 ? NA : 1); ++c) oi[c] = oj[c] = 0.0;
#pragma unroll
    for (int c = 0; c < NG; ++c) og[c] = 0.0;
    b.near(n, oi, oj, og);
#pragma unroll
    for (int c = 0; c < NA; ++c) {
        if (oi[c] != 0.0) atomicAdd(v.acc + (size_t)c * v.nslot + n.si, (unsigned long long)fix(oi[c], b.sa(c)));
        if (oj[c] != 0.0) atomicAdd(v.acc + (size_t)c * v.nslot + n.sj, (unsigned long long)fix(oj[c], b.sa(c)));
    }
#pragma unroll
    for (int c = 0; c < NG; ++c) ga[c] = fix(og[c], b.sg(c));
    }
    flush_g<NG>(v, it.I, ga);
}

template <class B>
#if CPAIR_MINB > 0
__global__ void __launch_bounds__(W * WPB, CPAIR_MINB) k_cp(B b, View v, int ib, int ie)
#else
__global__ void __launch_bounds__(W * WPB) k_cp(B b, View v, int ib, int ie)
#endif
{
    using T = typename B::T;
    constexpr int NA = B::NA, NG = B::NG, NA1 = NA > 0 ? NA : 1, G = B::G, LS = 32 / G;
    __shared__ WarpSh<B> shm[WPB];
    WarpSh<B>& sh = shm[threadIdx.x >> 5];
    const int lane = threadIdx.x & 31, it = ib + blockIdx.x * WPB + (threadIdx.x >> 5);
    if (it >= ie) return;
    const unsigned lt = (1u << lane) - 1u;
    const Item item = v.item[it];
    const int si = item.I * W + lane;
    const float4 hi = v.ph[si], li = v.pl[si];
    const int spi = __float_as_int(hi.w);
    const bool vi = spi >= 0;
    typename B::IS is;
    b.load_i(is, si, __float_as_int(li.w), spi, vi);
    int qh = 0, qt = 0;
    Ent nen = v.ent[item.e0];
    float4 nh, nl;
    typename B::JR njr;
    {
        const int sj = nen.J * W + lane;
        nh = v.ph[sj], nl = v.pl[sj];
        b.load_j(njr, lane, sj, __float_as_int(nl.w), __float_as_int(nh.w));
    }
    for (int e = item.e0; e < item.e1; ++e) {
        const Ent en = nen;
        const float4 jh0 = nh, jl0 = nl;
        const typename B::JR jr = njr;
        if (e + 1 < item.e1) {
            nen = v.ent[e + 1];
            const int sj = nen.J * W + lane;
            nh = v.ph[sj], nl = v.pl[sj];
            b.load_j(njr, lane, sj, __float_as_int(nl.w), __float_as_int(nh.w));
        }
        const bool diag = (en.sh >> 24) & 1;
        b.entry(is, en);
        float ah[3], al[3];
        if (B::GEO) {
            ah[0] = __fsub_rn(hi.x, en.oh[0]), ah[1] = __fsub_rn(hi.y, en.oh[1]), ah[2] = __fsub_rn(hi.z, en.oh[2]);
            al[0] = __fsub_rn(li.x, en.ol[0]), al[1] = __fsub_rn(li.y, en.ol[1]), al[2] = __fsub_rn(li.z, en.ol[2]);
        }
        __syncwarp();
        if (B::GEO) sh.jh[lane] = jh0, sh.jl[lane] = jl0;
        b.store_j(sh.jb, lane, jr);
        __syncwarp();
        T ai[NA1], ag[NG];
#pragma unroll
        for (int c = 0; c < NA1; ++c) ai[c] = 0;
#pragma unroll
        for (int c = 0; c < NG; ++c) ag[c] = 0;
        unsigned m = en.jm;
        int jpos = 0;
        while (m) {
            unsigned mm = m;
            for (int g = 0; g < (lane & (G - 1)); ++g) mm &= mm - 1u;
            int myj = mm ? __ffs(mm) - 1 : -1;
            const int mys = (B::GEO && myj >= 0) ? __float_as_int(sh.jh[myj].w) : 0, s0 = __shfl_sync(0xffffffffu, mys, 0);
            const int cnt = __ffs(~__ballot_sync(0xffffffffu, lane < G && myj >= 0 && mys == s0)) - 1;
            if (lane >= cnt) myj = -1;
            b.group(is, s0);
            T aj[G][NA1];
            bool nr[G];
            int jg[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int jq = __shfl_sync(0xffffffffu, myj, g), jj = max(jq, 0);
                jg[g] = jj;
#pragma unroll
                for (int c = 0; c < NA1; ++c) aj[g][c] = 0;
                Pair p;
                p.on = jq >= 0 && vi && (!diag || jj > lane);
                p.tix = en.toff + (jpos + g) * W + lane;
                p.sj = p.aj = 0;
                if (B::GEO) {
                    const float4 h = sh.jh[jj], l = sh.jl[jj];
                    p.sj = __float_as_int(h.w), p.aj = __float_as_int(l.w);
                    p.dx = __fadd_rn(__fsub_rn(ah[0], h.x), __fsub_rn(al[0], l.x));
                    p.dy = __fadd_rn(__fsub_rn(ah[1], h.y), __fsub_rn(al[1], l.y));
                    p.dz = __fadd_rn(__fsub_rn(ah[2], h.z), __fsub_rn(al[2], l.z));
                    p.r2 = fmaf(p.dz, p.dz, fmaf(p.dy, p.dy, p.dx * p.dx));
                }
                nr[g] = b.pair(is, sh.jb, jj, p, ai, aj[g], ag) == 2 && p.on;
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const unsigned bm = __ballot_sync(0xffffffffu, nr[g]);
                if (nr[g]) sh.q[(qt + __popc(bm & lt)) & (QN - 1)] = (e - item.e0) << 15 | (jpos + g) << 10 | jg[g] << 5 | lane;
                qt += __popc(bm);
            }
            if (NA > 0 && CPAIR_X != 4) {
                const int gi = lane / LS, jl = __shfl_sync(0xffffffffu, myj, gi);
#pragma unroll
                for (int c = 0; c < NA; ++c) {
                    T col[G];
#pragma unroll
                    for (int g = 0; g < G; ++g) col[g] = aj[g][c];
                    const T s = rsg<G>(col, lane);
                    if ((lane & (LS - 1)) == (c & (LS - 1)) && jl >= 0 && s != T(0))
                        atomicAdd(v.acc + (size_t)c * v.nslot + en.J * W + jl, (unsigned long long)fix(s, b.sa(c)));
                }
            }
            for (int g = 0; g < cnt; ++g) m &= m - 1u;
            jpos += cnt;
            __syncwarp();
            while (qt - qh >= W) {
                const int k = sh.q[(qh + lane) & (QN - 1)];
                near_batch(b, v, item, k, true);
                qh += W;
            }
        }
        if (vi)
#pragma unroll
            for (int c = 0; c < NA; ++c)
                if (ai[c] != T(0)) atomicAdd(v.acc + (size_t)c * v.nslot + si, (unsigned long long)fix(ai[c], b.sa(c)));
        long long g[NG];
#pragma unroll
        for (int c = 0; c < NG; ++c) g[c] = fix(ag[c], b.sg(c));
        flush_g<NG>(v, item.I, g);
    }
    __syncwarp();
    if (qt > qh) near_batch(b, v, item, sh.q[(qh + lane) & (QN - 1)], qh + lane < qt);
}

__host__ __device__ inline int k_of(double rcmax, double skin, double ext)
{
    const double v = fma(ext, 2.0 * 1.7320508075688772, fma(skin, 4.0, rcmax)) + 1.0;
    const int k = 24 - ceil_log2(v + v);
    return k < 20 ? k : 20;
}

__host__ __device__ inline void unwrap_inv(const double* L, double* I)
{
    const double n[9] = {fma(L[4], L[8], -(L[5] * L[7])), fma(L[7], L[2], -(L[8] * L[1])), fma(L[5], L[1], -(L[4] * L[2])),
                         fma(-L[8], L[3], L[5] * L[6]),    fma(L[0], L[8], -(L[6] * L[2])), fma(L[3], L[2], -(L[0] * L[5])),
                         fma(L[7], L[3], -(L[4] * L[6])), fma(L[1], L[6], -(L[0] * L[7])), fma(L[0], L[4], -(L[1] * L[3]))};
    const double d = fma(L[2], n[6], fma(L[0], n[0], -(L[1] * fma(L[8], L[3], -(L[5] * L[6])))));
    for (int k = 0; k < 9; ++k) I[k] = n[k] / d;
}
__host__ __device__ inline double unwrap_atom(bool per, const double* L, const double* I, const double* x, const double* x0, double* xu)
{
    double dd[3], n[3] = {0, 0, 0}, r2 = 0;
    for (int c = 0; c < 3; ++c) dd[c] = x[c] - x0[c];
    if (per)
        for (int b = 0; b < 3; ++b) n[b] = rint(fma(I[6 + b], dd[2], fma(I[b], dd[0], I[3 + b] * dd[1])));
    for (int c = 0; c < 3; ++c) {
        xu[c] = x[c] - fma(L[6 + c], n[2], fma(L[c], n[0], n[1] * L[3 + c]));
        const double v = xu[c] - x0[c];
        r2 = fma(v, v, r2);
    }
    return r2;
}
inline double unwrap(int N, const double* x0, bool per, const double* L, const double* x, std::vector<double>& xu)
{
    xu.resize(3 * (size_t)N);
    double I[9] = {0}, m2 = 0;
    if (per) unwrap_inv(L, I);
    for (int i = 0; i < N; ++i) m2 = std::max(m2, unwrap_atom(per, L, I, x + 3 * (size_t)i, x0 + 3 * (size_t)i, xu.data() + 3 * (size_t)i));
    return std::sqrt(m2);
}
struct Mat9 {
    double v[9];
};
__global__ void k_unwrap(int N, int per, Mat9 L, Mat9 I, const double* __restrict__ x, const double* __restrict__ x0, double* __restrict__ xu,
                         unsigned long long* m2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double r2 = unwrap_atom(per, L.v, I.v, x + 3 * (size_t)i, x0 + 3 * (size_t)i, xu + 3 * (size_t)i);
    atomicMax(m2, (unsigned long long)__double_as_longlong(r2));
}

__device__ __forceinline__ void slot_rec(int g, int k, const int* __restrict__ slot, const int* __restrict__ sp, const double* __restrict__ xu,
                                         const double* __restrict__ ctr, float4* __restrict__ ph, float4* __restrict__ pl)
{
    const int a = slot[g], c = g / W;
    if (a < 0) {
        ph[g] = make_float4(0.f, 0.f, 0.f, __int_as_float(-1)), pl[g] = make_float4(0.f, 0.f, 0.f, __int_as_float(0));
        return;
    }
    const double q = ldexp(1.0, k);
    float h[3], l[3];
    for (int d = 0; d < 3; ++d) {
        const double v = xu[3 * a + d] - ctr[3 * c + d], t = rint(v * q) / q;
        h[d] = (float)t, l[d] = (float)(v - t);
    }
    ph[g] = make_float4(h[0], h[1], h[2], __int_as_float(sp[a])), pl[g] = make_float4(l[0], l[1], l[2], __int_as_float(a));
}
__global__ void k_slots(int nslot, const int* __restrict__ k, const int* __restrict__ slot, const int* __restrict__ sp, const double* __restrict__ xu,
                        const double* __restrict__ ctr, float4* __restrict__ ph, float4* __restrict__ pl)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < nslot) slot_rec(g, *k, slot, sp, xu, ctr, ph, pl);
}

template <class B>
inline void launch(const B& b, const View& v, int ib, int ie, cudaStream_t s)
{
    if (ie > ib) k_cp<B><<<(ie - ib + WPB - 1) / WPB, W * WPB, 0, s>>>(b, v, ib, ie);
}

}
