#include <chrono>
#include <functional>

#include "cluster_pair.cuh"
#include <map>
#include <thread>
#include <unordered_map>

namespace atm2 {

constexpr int W = 32;
constexpr int NW = 1;
constexpr int G = 4;
constexpr double QH = 131072.0;
constexpr double FXG = 1152921504606846976.0;
constexpr double FXE = CUDAD4_FXE;

struct SpecF {
    int ns, nrm, K;
    int off[8];
    float r0sq[64];
    float s9;
};
struct Lat {
    double L[9];
};

struct Item {
    int L, Y, t0, nt, mLY;
    float yh[3], yl[3];
    int anchor;
    float w;
};
struct Trip {
    int Z, mLZ, mYZ;
    float zh[3], zl[3];
};
struct Args {
    const Item* items;
    const Trip* trips;
    const unsigned* mask;
    const float4 *ph, *pl;
    const float* vec;
    const int* atom;
    int NS;
    unsigned long long *grad, *dedcn, *esig, *cnt;
    const int* cstr;
    SpecF S;
    int ecl;
};

__device__ __forceinline__ unsigned long long fx(float v) { return (unsigned long long)__double2ll_rn((double)v * FXG); }
__device__ __forceinline__ unsigned long long fxe(float v) { return (unsigned long long)__double2ll_rn((double)v * FXE); }
__device__ __forceinline__ float rcpa(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rsqa(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float lg2a(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ex2a(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

struct AV {
    float* p;
    int st;
    __device__ __forceinline__ float operator()(int row, int i) const { return p[row * st + i]; }
    __device__ __forceinline__ int sp(int i) const { return __float_as_int(p[6 * st + i]); }
};
struct Pos {
    float h[3], l[3];
};
__device__ __forceinline__ Pos pos(AV v, int i) { return {{v(0, i), v(1, i), v(2, i)}, {v(3, i), v(4, i), v(5, i)}}; }

struct Rec {
    float a, m, x, ia, ic6, dcp, dco, d[3];
};
struct C6D4 {
    struct Tab {};
    __device__ __forceinline__ static void fix(const Args&, const Tab&, AV, int, AV, int, float&, float&, float&) {}
};
template <int N, class M = C6D4>
__device__ __forceinline__ Rec record(const Args& A, const typename M::Tab& T, AV P, int p, const Pos& pp, AV O, int o, const Pos& po)
{
    Rec r;
    for (int c = 0; c < 3; ++c) r.d[c] = (po.h[c] - pp.h[c]) + (po.l[c] - pp.l[c]);
    r.a = fmaf(r.d[2], r.d[2], fmaf(r.d[1], r.d[1], r.d[0] * r.d[0]));
    const int n = N, sp_ = max(P.sp(p), 0), so = max(O.sp(o), 0), bo = 7 + 2 * n + A.S.off[so], bp = 7 + 2 * n + A.S.off[sp_];
    float c6 = 0.f, dco = 0.f, dcp = 0.f;
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const float vp = P(bo + k, p);
        c6 = fmaf(vp, O(7 + k, o), c6), dco = fmaf(vp, O(7 + n + k, o), dco), dcp = fmaf(O(bp + k, o), P(7 + n + k, p), dcp);
    }
    M::fix(A, T, P, p, O, o, c6, dco, dcp);
    float ri = rsqa(r.a);
    ri = ri * fmaf(-0.5f * r.a, ri * ri, 1.5f);
    r.ia = ri * ri;
    const float rc = rsqa(c6), s0 = c6 * rc;
    r.m = fmaf(fmaf(-s0, s0, c6), 0.5f * rc, s0) * (r.ia * ri);
    const float R0 = A.S.r0sq[sp_ * A.S.ns + so], y0 = R0 * r.ia, y = fmaf(fmaf(-y0, r.a, R0), r.ia, y0);
    r.x = (1.8171206f * (y * y)) * ex2a(0.6666667f * lg2a(y));
    const float i0 = rcpa(c6);
    r.ic6 = fmaf(fmaf(-c6, i0, 1.f), i0, i0), r.dcp = dcp, r.dco = dco;
    return r;
}

template <int N, class M = C6D4>
__device__ __forceinline__ void c6dots(const Args& A, const typename M::Tab& T, AV P, int p, AV O, int o, float& c6, float& dco, float& dcp)
{
    const int n = N, sp_ = max(P.sp(p), 0), so = max(O.sp(o), 0), bo = 7 + 2 * n + A.S.off[so], bp = 7 + 2 * n + A.S.off[sp_];
    c6 = 0.f, dco = 0.f, dcp = 0.f;
#pragma unroll
    for (int k = 0; k < N; ++k) {
        const float vp = P(bo + k, p);
        c6 = fmaf(vp, O(7 + k, o), c6), dco = fmaf(vp, O(7 + n + k, o), dco), dcp = fmaf(O(bp + k, o), P(7 + n + k, p), dcp);
    }
    M::fix(A, T, P, p, O, o, c6, dco, dcp);
}
__device__ __forceinline__ float rcp1(float c6)
{
    const float i0 = rcpa(c6);
    return fmaf(fmaf(-c6, i0, 1.f), i0, i0);
}

template <bool COMP>
__device__ __forceinline__ void tri(float a1, float m1, float x1, float a2, float m2, float x2, float a3, float m3, float x3, float& E,
                                    float& h1, float& h2, float& h3)
{
    const float P = a1 * a2 * a3, M = m1 * m2 * m3, U = x1 * x2 * x3;
    const float g = rcpa(fmaf(U, P, P));
    const float Mg = M * g, fU = (g * P) * U;
    float N, D1, D2, D3;
    if (!COMP) {
        const float d23 = a2 - a3, t23 = a2 + a3, t13 = a1 + a3, d13 = a1 - a3;
        N = (a1 + d23) * (a1 - d23) * (t23 - a1);
        D1 = fmaf(t23 * d23, d23, (a1 * a1) * fmaf(-2.f, a1, t23));
        D2 = fmaf(t13 * d13, d13, (a2 * a2) * fmaf(-2.f, a2, t13));
        D3 = -(D1 + D2);
    } else {
        float s, e1, e2;
        atmp::two_sum(a1, a2, s, e1);
        atmp::two_sum(s, a3, s, e2);
        const float sl = __fadd_rn(e1, e2);
        const float F1 = __fadd_rn(fmaf(-2.f, a1, s), sl), F2 = __fadd_rn(fmaf(-2.f, a2, s), sl), F3 = __fadd_rn(fmaf(-2.f, a3, s), sl);
        const float P12 = F1 * F2, P13 = F1 * F3, P23 = F2 * F3;
        N = P12 * F3;
        D1 = fmaf(2.f * (a1 * a1), F1, -((a2 + a3) * P23));
        D2 = fmaf(2.f * (a2 * a2), F2, -((a1 + a3) * P13));
        D3 = fmaf(2.f * (a3 * a3), F3, -((a1 + a2) * P12));
    }
    E = Mg * fmaf(0.375f, N, P);
    const float c0 = E * fU, K38 = 0.140625f * Mg;
    h1 = fmaf(K38, D1, c0), h2 = fmaf(K38, D2, c0), h3 = fmaf(K38, D3, c0);
}

__device__ __forceinline__ void flush(const Args& A, const float* d, float ia, float ic6, float dcp, float dco, float Wv, float Hv, float* g,
                                      float& kp, float& ko, float* vir)
{
    const float c = 2.f * A.S.s9 * fmaf(-1.5f, Wv, 2.6666667f * Hv) * ia, al = 0.5f * A.S.s9 * Wv * ic6;
    g[0] = c * d[0], g[1] = c * d[1], g[2] = c * d[2];
    kp += al * dcp, ko += al * dco;
    vir[0] = fmaf(g[0], d[0], vir[0]), vir[1] = fmaf(g[1], d[1], vir[1]), vir[2] = fmaf(g[2], d[2], vir[2]);
    vir[3] = fmaf(g[1], d[2], vir[3]), vir[4] = fmaf(g[0], d[2], vir[4]), vir[5] = fmaf(g[0], d[1], vir[5]);
}

__host__ __device__ inline int kp2(int K) { return (K + 1) & ~1; }
__host__ __device__ inline size_t sh_bytes(int K) { return (size_t)(8 + kp2(K)) * 96 * 4 + W * 16 + 2 * W * 8 * 4; }
struct Sh {
    AV ly, z;
    float4* ftab;
    float* part;
};
__device__ inline Sh sh_of(char* b, int K)
{
    Sh s;
    s.ly = {(float*)b, 64};
    char* p = b + (size_t)(8 + kp2(K)) * 64 * 4;
    s.z = {(float*)p, 32};
    p += (size_t)(8 + kp2(K)) * 32 * 4;
    s.ftab = (float4*)p, p += W * 16;
    s.part = (float*)p;
    return s;
}

__device__ __forceinline__ void stage(const Args& A, AV v, int row0, int c, const float* oh, const float* ol)
{
    const int lane = threadIdx.x & 31, g = c * W + lane, i = row0 + lane;
    const float4 h = A.ph[g], l = A.pl[g];
    v.p[0 * v.st + i] = h.x + oh[0], v.p[1 * v.st + i] = h.y + oh[1], v.p[2 * v.st + i] = h.z + oh[2];
    v.p[3 * v.st + i] = l.x + ol[0], v.p[4 * v.st + i] = l.y + ol[1], v.p[5 * v.st + i] = l.z + ol[2];
    v.p[6 * v.st + i] = h.w;
    const int K = A.S.K;
    for (int k0 = 0; k0 < K; k0 += 8) {
        float t[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) t[q] = A.vec[(size_t)min(k0 + q, K - 1) * A.NS + g];
#pragma unroll
        for (int q = 0; q < 8; ++q)
            if (k0 + q < K) v.p[(7 + k0 + q) * v.st + i] = t[q];
    }
}

__device__ __forceinline__ float wsum(float v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void esig_out(unsigned long long* esig, float& en, float* vir)
{
    const float e = wsum(en);
    float sg[6];
    for (int c = 0; c < 6; ++c) sg[c] = wsum(vir[c]), vir[c] = 0.f;
    en = 0.f;
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&esig[0], fxe(e));
        const int map[9] = {0, 5, 4, 5, 1, 3, 4, 3, 2};
        for (int c = 0; c < 9; ++c) atomicAdd(&esig[1 + c], fxe(sg[map[c]]));
    }
}

__device__ __forceinline__ void ly_out(const Args& A, const Item& it, float* gL, float& kL, float* gU, float& kU)
{
    const int lane = threadIdx.x & 31, ax = A.atom[it.L * W + lane], ay = A.atom[it.Y * W + lane];
    if (ax >= 0) {
        for (int c = 0; c < 3; ++c) atomicAdd(&A.grad[3 * ax + c], fx(gL[c]));
        atomicAdd(&A.dedcn[ax], fx(kL));
    }
    if (ay >= 0) {
        for (int c = 0; c < 3; ++c) atomicAdd(&A.grad[3 * ay + c], fx(gU[c]));
        atomicAdd(&A.dedcn[ay], fx(kU));
    }
    gL[0] = gL[1] = gL[2] = kL = gU[0] = gU[1] = gU[2] = kU = 0.f;
}

template <int N>
__device__ __forceinline__ float* dead(const Args& A, const Sh& s, int i)
{
    const int lane = threadIdx.x & 31, rk = 7 + A.S.K;
    if (i < N) return s.ly.p + (7 + i) * 64 + lane;
    i -= N;
    return i == 0 ? s.ly.p + rk * 64 + lane : i == 1 ? s.ly.p + rk * 64 + W + lane : s.z.p + rk * 32 + lane;
}

template <int N, bool COMP, bool CNT, bool PRF, bool BAT = false, class M = C6D4>
__global__ void __launch_bounds__(W) k_atm2(const __grid_constant__ Args A, const __grid_constant__ typename M::Tab T)
{
    long long tp = PRF ? clock64() : 0, tph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    auto tick = [&](int ph) {
        if (PRF) {
            const long long c = clock64();
            tph[ph] += c - tp, tp = c;
        }
    };
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x;
    const Sh s = sh_of(smem, A.S.K);
    const unsigned FULL = 0xffffffffu;
    const Item it = A.items[blockIdx.x];
    auto esig = [&] { return BAT ? A.esig + 10 * (size_t)A.cstr[it.L] : A.esig + (size_t)A.ecl * it.L; };
    const float zero3[3] = {0.f, 0.f, 0.f};
    stage(A, s.ly, 0, it.L, zero3, zero3);
    stage(A, s.ly, W, it.Y, it.yh, it.yl);
    __syncwarp();
    auto px = [&] { return pos(s.ly, lane); };
    auto pu = [&] { return pos(s.ly, W + lane); };
    auto xub_of = [&] { return A.mask[(size_t)it.mLY * W + lane]; };
    const unsigned xub = xub_of();
    float RA[W], RM[W], RX[W], RW[W], RH[W];
#pragma unroll
    for (int j = 0; j < W; ++j) {
        RA[j] = 1.f, RM[j] = 0.f, RX[j] = 0.f, RW[j] = 0.f, RH[j] = 0.f;
        if ((xub >> j) & 1u) {
            const Rec r = record<N, M>(A, T, s.ly, lane, px(), s.ly, W + j, pos(s.ly, W + j));
            RA[j] = r.a, RM[j] = r.m, RX[j] = r.x;
        }
    }
    float vir[6] = {0, 0, 0, 0, 0, 0}, en_r = 0.f, gL[3] = {0, 0, 0}, kL_r = 0.f, gU[3] = {0, 0, 0}, kU_r = 0.f;
    float& en = N >= 2 ? *dead<N>(A, s, 4) : en_r;
    float& kL = N >= 3 ? *dead<N>(A, s, 5) : kL_r;
    float& kU = N >= 4 ? *dead<N>(A, s, 6) : kU_r;
    en = kL = kU = 0.f;
    unsigned long long nslot = 0, ntri = 0, nrun = 0, ntrip = 0;
    tick(0);
    for (int t = 0; t < it.nt; ++t) {
        const Trip tr = A.trips[it.t0 + t];
        __syncwarp();
        stage(A, s.z, 0, tr.Z, tr.zh, tr.zl);
        const unsigned xvb = A.mask[(size_t)tr.mLZ * W + lane], frow = A.mask[(size_t)tr.mYZ * W + lane];
        __syncwarp();
        if (CNT) ++ntrip;
        tick(1);
        unsigned myrun = 0;
        const unsigned xut = xub_of();
        for (int v = 0; v < W; ++v) {
            const unsigned fb = __ballot_sync(FULL, (frow >> v) & 1u);
            const unsigned rb = __reduce_or_sync(FULL, ((xvb >> v) & 1u) ? xut : 0u);
            if (lane == v) myrun = fb & rb;
        }
        float* const zg[3] = {dead<N>(A, s, 1), dead<N>(A, s, 2), dead<N>(A, s, 3)};
        float& zk = *dead<N>(A, s, 0);
        *zg[0] = *zg[1] = *zg[2] = zk = 0.f;
        tick(2);
        auto run_rec = [&](int v, Rec& rv, Rec& rf, bool& okx, bool& oku, unsigned& bits) {
            bits = __shfl_sync(FULL, myrun, v);
            const Pos pv = pos(s.z, v);
            okx = (xvb >> v) & 1u, oku = (bits >> lane) & 1u;
            rv = record<N, M>(A, T, s.ly, lane, px(), s.z, v, pv);
            rf = record<N, M>(A, T, s.ly, W + lane, pu(), s.z, v, pv);
            if (!okx) rv.a = 1.f, rv.m = 0.f, rv.x = 0.f, rv.ia = 0.f, rv.ic6 = 0.f;
            if (!oku) rf.a = 1.f, rf.m = 0.f, rf.x = 0.f, rf.ia = 0.f, rf.ic6 = 0.f;
        };
        unsigned todo = __ballot_sync(FULL, myrun != 0u);
        if (todo) {
            int v = __ffs(todo) - 1;
            unsigned bits;
            bool okx, oku;
            Rec rv, rf;
            run_rec(v, rv, rf, okx, oku, bits);
            for (;;) {
                s.ftab[lane] = make_float4(rf.a, rf.m, rf.x, rf.ia);
                __syncwarp();
                if (CNT) ++nrun;
                tick(3);
                float Wv = 0.f, Hv = 0.f;
                const bool hi = lane & 16, mid = lane & 8;
#pragma unroll
                for (int j0 = 0; j0 < W; j0 += G) {
                    if ((bits >> j0) & ((1u << G) - 1u)) {
                        float e[G], h[G];
#pragma unroll
                        for (int q = 0; q < G; ++q) {
                            const int j = j0 + q;
                            const float4 fr = s.ftab[j];
                            float h2, h3;
                            tri<COMP>(fr.x, fr.y, fr.z, RA[j], RM[j], RX[j], rv.a, rv.m, rv.x, e[q], h[q], h2, h3);
                            RW[j] += e[q], RH[j] += h2, Wv += e[q], Hv += h3;
                            if (CNT && ((bits >> j) & 1u)) ntri += __popc(__ballot_sync(FULL, RM[j] != 0.f && rv.m != 0.f && fr.y != 0.f)), ++nslot;
                        }
                        float k0 = hi ? e[2] : e[0], k1 = hi ? e[3] : e[1], m0 = hi ? h[2] : h[0], m1 = hi ? h[3] : h[1];
                        k0 += __shfl_xor_sync(FULL, hi ? e[0] : e[2], 16), k1 += __shfl_xor_sync(FULL, hi ? e[1] : e[3], 16);
                        m0 += __shfl_xor_sync(FULL, hi ? h[0] : h[2], 16), m1 += __shfl_xor_sync(FULL, hi ? h[1] : h[3], 16);
                        const float k = (mid ? k1 : k0) + __shfl_xor_sync(FULL, mid ? k0 : k1, 8);
                        const float m = (mid ? m1 : m0) + __shfl_xor_sync(FULL, mid ? m0 : m1, 8);
                        s.part[j0 * 8 + lane] = k, s.part[W * 8 + j0 * 8 + lane] = m;
                    }
                }
                __syncwarp();
                tick(4);
                todo &= todo - 1u;
                const int vn = todo ? __ffs(todo) - 1 : v;
                unsigned bn;
                bool okxn, okun;
                Rec rvn, rfn;
                run_rec(vn, rvn, rfn, okxn, okun, bn);
                {
                    rf.ia = ((volatile float*)s.ftab)[4 * lane + 3];
                    const Pos pv = pos(s.z, v), pl = px(), py = pu();
                    for (int c = 0; c < 3; ++c) rv.d[c] = (pv.h[c] - pl.h[c]) + (pv.l[c] - pl.l[c]), rf.d[c] = (pv.h[c] - py.h[c]) + (pv.l[c] - py.l[c]);
                    float ri = rsqa(rv.a);
                    ri = ri * fmaf(-0.5f * rv.a, ri * ri, 1.5f);
                    rv.ia = okx ? ri * ri : 0.f;
                    if constexpr (N <= 2) {
                        float c6, dco, dcp;
                        c6dots<N, M>(A, T, s.ly, lane, s.z, v, c6, dco, dcp);
                        rv.ic6 = okx ? rcp1(c6) : 0.f, rv.dco = dco, rv.dcp = dcp;
                        c6dots<N, M>(A, T, s.ly, W + lane, s.z, v, c6, dco, dcp);
                        rf.ic6 = oku ? rcp1(c6) : 0.f, rf.dco = dco, rf.dcp = dcp;
                    }
                }
                const float4 *pe = (const float4*)(s.part + lane * 8), *pq = (const float4*)(s.part + W * 8 + lane * 8);
                const float4 e0 = pe[0], e1 = pe[1], h0 = pq[0], h1 = pq[1];
                const float Wf = oku ? ((e0.x + e0.y) + (e0.z + e0.w)) + ((e1.x + e1.y) + (e1.z + e1.w)) : 0.f;
                const float Hf = oku ? ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w)) : 0.f;
                float gv[3] = {0.f, 0.f, 0.f}, kv = 0.f, g[3], f[3];
                flush(A, rv.d, rv.ia, rv.ic6, rv.dcp, rv.dco, Wv, Hv, g, kL, kv, vir);
                flush(A, rf.d, rf.ia, rf.ic6, rf.dcp, rf.dco, Wf, Hf, f, kU, kv, vir);
                for (int c = 0; c < 3; ++c) gL[c] -= g[c], gU[c] -= f[c], gv[c] = g[c] + f[c];
                en += A.S.s9 * Wf;
                gv[0] = wsum(gv[0]), gv[1] = wsum(gv[1]), gv[2] = wsum(gv[2]), kv = wsum(kv);
                if (lane == v) *zg[0] += gv[0], *zg[1] += gv[1], *zg[2] += gv[2], zk += kv;
                __syncwarp();
                tick(5);
                if (!todo) break;
                v = vn, bits = bn, okx = okxn, oku = okun, rv = rvn, rf = rfn;
            }
        }
        const int az = A.atom[tr.Z * W + lane];
        if (az >= 0) {
            for (int c = 0; c < 3; ++c) atomicAdd(&A.grad[3 * az + c], fx(*zg[c]));
            atomicAdd(&A.dedcn[az], fx(zk));
        }
        if ((t & 3) == 3) esig_out(esig(), en, vir), ly_out(A, it, gL, kL, gU, kU);
        tick(6);
    }
    const unsigned xube = xub_of();
#pragma unroll
    for (int j = 0; j < W; ++j) {
        float g[3] = {0.f, 0.f, 0.f}, ko = 0.f;
        if (((xube >> j) & 1u) && (RW[j] != 0.f || RH[j] != 0.f)) {
            const Rec r = record<N, M>(A, T, s.ly, lane, px(), s.ly, W + j, pos(s.ly, W + j));
            flush(A, r.d, r.ia, r.ic6, r.dcp, r.dco, RW[j], RH[j], g, kL, ko, vir);
            for (int c = 0; c < 3; ++c) gL[c] -= g[c];
        }
        g[0] = wsum(g[0]), g[1] = wsum(g[1]), g[2] = wsum(g[2]), ko = wsum(ko);
        if (lane == j) gU[0] += g[0], gU[1] += g[1], gU[2] += g[2], kU += ko;
    }
    ly_out(A, it, gL, kL, gU, kU);
    esig_out(esig(), en, vir);
    if (CNT && lane == 0) atomicAdd(&A.cnt[0], nslot), atomicAdd(&A.cnt[1], ntri), atomicAdd(&A.cnt[2], nrun), atomicAdd(&A.cnt[3], ntrip);
    tick(7);
    if (PRF && lane == 0)
        for (int i = 0; i < 8; ++i) atomicAdd(&A.cnt[4 + i], (unsigned long long)tph[i]);
}

using KFn = void (*)(Args, C6D4::Tab);
template <bool COMP, bool CNT, bool PRF, bool BAT = false>
inline KFn kfn(int nrm)
{
    static const KFn t[NR] = {k_atm2<1, COMP, CNT, PRF, BAT>, k_atm2<2, COMP, CNT, PRF, BAT>, k_atm2<3, COMP, CNT, PRF, BAT>,
                              k_atm2<4, COMP, CNT, PRF, BAT>, k_atm2<5, COMP, CNT, PRF, BAT>, k_atm2<6, COMP, CNT, PRF, BAT>,
                              k_atm2<7, COMP, CNT, PRF, BAT>};
    return t[nrm - 1];
}

__device__ __forceinline__ unsigned mask_row(const int* k, int i, const int* __restrict__ slot, const double* __restrict__ xu, const double* L,
                                              double c3)
{
    const bool self = k[0] == k[1] && k[2] == 0 && k[3] == 0 && k[4] == 0;
    double t[3];
    for (int d = 0; d < 3; ++d) t[d] = cpair::lat(k[2], k[3], k[4], L, d);
    unsigned row = 0;
    const int a = slot[k[0] * W + i];
    for (int j = 0; j < W && a >= 0; ++j) {
        const int b = slot[k[1] * W + j];
        if (b < 0 || (self && j <= i)) continue;
        double r2 = 0;
        for (int d = 0; d < 3; ++d) {
            const double dd = __dadd_rn(__dadd_rn(xu[3 * b + d], t[d]), -xu[3 * a + d]);
            r2 = __fma_rn(dd, dd, r2);
        }
        if (r2 <= c3) row |= 1u << j;
    }
    return row;
}
__global__ void k_atm2_mask(int nm, const int* __restrict__ key, const int* __restrict__ slot, const double* __restrict__ xu, Lat Lt,
                            double c3, unsigned* __restrict__ mask)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nm * W) return;
    const int m = id / W, i = id - m * W;
    mask[id] = mask_row(key + 5 * m, i, slot, xu, Lt.L, c3);
}

__global__ void k_atm2_count(int n, const Item* __restrict__ it, const Trip* __restrict__ tr, const unsigned* __restrict__ mask,
                             unsigned long long* out)
{
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= n) return;
    const Item I = it[w];
    const unsigned ly = mask[(size_t)I.mLY * W + lane];
    unsigned long long c = 0;
    for (int t = 0; t < I.nt; ++t) {
        const Trip T = tr[I.t0 + t];
        const unsigned lz = mask[(size_t)T.mLZ * W + lane], yz = mask[(size_t)T.mYZ * W + lane];
        for (int u = 0; u < W; ++u) {
            const unsigned r = __shfl_sync(0xffffffffu, yz, u);
            if ((ly >> u) & 1u) c += __popc(lz & r);
        }
    }
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane == 0 && c) atomicAdd(out, c);
}

__global__ void k_atm2_pack(int NS, int ns, const int* __restrict__ slot, const int* __restrict__ sp, const int* __restrict__ nref,
                            const double* __restrict__ xu, const double* __restrict__ ctr, const double* __restrict__ gw,
                            const double* __restrict__ vdI, const double* __restrict__ v0, float4* __restrict__ ph, float4* __restrict__ pl,
                            float* __restrict__ vec, const __grid_constant__ SpecF S)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= NS) return;
    const int a = slot[g], c = g / W, K = S.K;
    for (int k = 0; k < K; ++k) vec[(size_t)k * NS + g] = 0.f;
    if (a < 0) {
        ph[g] = make_float4(0.f, 0.f, 0.f, __int_as_float(-1)), pl[g] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    float h[3], l[3];
    for (int d = 0; d < 3; ++d) {
        const double v = xu[3 * a + d] - ctr[3 * c + d], q = rint(v * QH) / QH;
        h[d] = (float)q, l[d] = (float)(v - q);
    }
    const int s = sp[a];
    ph[g] = make_float4(h[0], h[1], h[2], __int_as_float(s)), pl[g] = make_float4(l[0], l[1], l[2], 0.f);
    for (int r = 0; r < nref[s]; ++r) {
        vec[(size_t)r * NS + g] = (float)gw[(size_t)a * NR + r];
        vec[(size_t)(S.nrm + r) * NS + g] = (float)vdI[(size_t)a * ns * NR + r];
    }
    for (int t = 0; t < ns; ++t)
        for (int r = 0; r < nref[t]; ++r) vec[(size_t)(2 * S.nrm + S.off[t] + r) * NS + g] = (float)v0[((size_t)a * ns + t) * NR + r];
}

}
