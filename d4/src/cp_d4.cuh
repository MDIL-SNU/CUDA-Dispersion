#pragma once
#include "cluster_pair.cuh"
#include "gbuild.cuh"

namespace cpd4 {
using cpair::Near;
using cpair::Pair;
using cpair::W;

constexpr double S56 = 72057594037927936.0;
#ifndef CUDAD4_TILE_MAX
#define CUDAD4_TILE_MAX 2147483647
#endif
constexpr long long TILE_MAX = CUDAD4_TILE_MAX;

__device__ __forceinline__ float rcp_rn(float x)
{
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return fmaf(y, fmaf(-x, y, 1.f), y);
}
__device__ __forceinline__ float sqrt_rn(float x)
{
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    const float s = x * y, h = y * 0.5f;
    return fmaf(fmaf(-s, s, x), h, s);
}
__device__ __forceinline__ void two32(float r2, float R6, float R8, float s6, float s8rr, float& e, float& gd)
{
    const float r4 = r2 * r2, r6 = r4 * r2, r8 = r4 * r4;
    const float d6 = r6 + R6, d8 = r8 + R8;
    const float q = rcp_rn(d6 * d8);
    const float t6 = d8 * q, t8 = d6 * q;
    e = fmaf(s8rr, t8, s6 * t6);
    gd = -(s6 * (6.f * r4 * t6 * t6) + s8rr * (8.f * r6 * t8 * t8));
}

struct CN {
    using T = float;
    static constexpr int NA = 2, NG = 1, G = 8;
    static constexpr bool GEO = true;
    struct IS {
        int s, cur;
        float4 pc;
    };
    struct JSh {};
    Spec S;
    const float4* pc;
    int ns;
    __device__ void load_i(IS& is, int, int, int sp, bool) const { is.s = max(sp, 0), is.cur = -1; }
    __device__ void entry(IS&, const cpair::Ent&) const {}
    struct JR {};
    __device__ void load_j(JR&, int, int, int, int) const {}
    __device__ void store_j(JSh&, int, const JR&) const {}
    __device__ void group(IS& is, int sj) const
    {
        if (sj != is.cur) is.cur = sj, is.pc = __ldg(pc + is.s * ns + sj);
    }
    __device__ int pair(IS& is, const JSh&, int, const Pair& p, float (&ai)[2], float (&aj)[2], float (&)[1]) const
    {
        const float r2 = p.r2;
        const bool in = p.on && r2 <= cut.cn_hi;
        const float y = pairp::cn_y(sqrt_rn(r2), is.pc.x);
        const bool nr = in && (r2 >= cut.cn_lo || r2 < 1.f || y < pairp::Y0 || (r2 >= cut.cnq_lo && r2 <= cut.cnq_hi));
        const float f = in && !nr ? pairp::cn_far(y) : 0.f, e = is.pc.y * f, q = r2 < cut.cnq_lo ? f : 0.f;
        ai[0] += e, ai[1] += q, aj[0] = e, aj[1] = q;
        return nr ? 2 : 0;
    }
    __device__ void near(const Near& n, double (&oi)[2], double (&oj)[2], double (&)[1]) const
    {
        if (n.r2 > cut.cn * cut.cn || n.r2 < 1e-12) return;
        const int si = n.ai >= 0 ? sp_of(n.ai) : 0, sj = sp_of(n.aj);
        const double r = sqrt(n.r2), rc = S.rcov[si] + S.rcov[sj], f = 0.5 * erfc(KCN * (r - rc) / rc);
        oi[0] = oj[0] = en_factor(S, si, sj) * f;
        if (n.r2 <= cut.cnq * cut.cnq) oi[1] = oj[1] = f;
    }
    const int* spa;
    Cut cut;
    __device__ int sp_of(int a) const { return spa[a]; }
    __device__ double sa(int) const { return S56; }
    __device__ double sg(int) const { return S56; }
};

struct Two {
    using T = float;
#ifndef CPD4_TWO_G
#define CPD4_TWO_G 4
#endif
    static constexpr int NA = 5, NG = 8, G = CPD4_TWO_G;
    static constexpr bool GEO = true;
    struct IS {
        int a, s, cur;
        float w[7];
        float v[21];
        float4 pt;
    };
    struct JSh {
        float4 w[W][2];
    };
    Spec S;
    Damp D;
    int ns;
    const int* spa;
    const float4* pt;
    const float4* vv32;
    const float4* w32;
    const double *gw, *v, *vd, *vq;
    Cut cut;
    __device__ void load_i(IS& is, int, int a, int sp, bool ok) const
    {
        is.a = ok ? a : 0, is.s = max(sp, 0), is.cur = -1;
        const float4 a0 = __ldg(w32 + 2 * (size_t)is.a), a1 = __ldg(w32 + 2 * (size_t)is.a + 1);
        is.w[0] = a0.x, is.w[1] = a0.y, is.w[2] = a0.z, is.w[3] = a0.w, is.w[4] = a1.x, is.w[5] = a1.y, is.w[6] = a1.z;
    }
    __device__ void entry(IS&, const cpair::Ent&) const {}
    struct JR {
        float4 w0, w1;
    };
    __device__ void load_j(JR& r, int, int, int a, int sp) const
    {
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        r.w0 = sp >= 0 ? __ldg(w32 + 2 * (size_t)a) : z, r.w1 = sp >= 0 ? __ldg(w32 + 2 * (size_t)a + 1) : z;
    }
    __device__ void store_j(JSh& sh, int lane, const JR& r) const { sh.w[lane][0] = r.w0, sh.w[lane][1] = r.w1; }
    __device__ void group(IS& is, int sj) const
    {
        if (sj == is.cur) return;
        is.cur = sj;
        is.pt = __ldg(pt + is.s * ns + sj);
        const float4* src = vv32 + ((size_t)is.a * ns + sj) * 6;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float4 t0 = __ldg(src + 2 * k), t1 = __ldg(src + 2 * k + 1);
            float* o = is.v + 7 * k;
            o[0] = t0.x, o[1] = t0.y, o[2] = t0.z, o[3] = t0.w, o[4] = t1.x, o[5] = t1.y, o[6] = t1.z;
        }
    }
    __device__ int pair(IS& is, const JSh& sh, int jj, const Pair& p, float (&ai)[5], float (&aj)[5], float (&ag)[8]) const
    {
#if CPAIR_X == 3
        return 0;
#endif
        const bool in = p.on && p.r2 <= cut.d2_hi, nr = in && (p.r2 >= cut.d2_lo || p.r2 < RN2F), fa = in && !nr;
        const float r2 = fa ? p.r2 : 3600.f;
        const float4 w0 = sh.w[jj][0], w1 = sh.w[jj][1];
        const float4* vj = vv32 + ((size_t)p.aj * ns + is.s) * 6;
#if CPAIR_X == 2
        const float4 d0 = w0, d1 = w1, q0 = w1, q1 = w0;
        (void)vj;
#else
        const float4 d0 = __ldg(vj + 2), d1 = __ldg(vj + 3), q0 = __ldg(vj + 4), q1 = __ldg(vj + 5);
#endif
        const float4 u0 = make_float4(is.w[0], is.w[1], is.w[2], is.w[3]), u1 = make_float4(is.w[4], is.w[5], is.w[6], 0.f);
        const float dd[7] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z}, qq[7] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z};
        float e, gd;
        two32(r2, is.pt.x, is.pt.y, is.pt.w, is.pt.z, e, gd);
        e = fa ? e : 0.f;
        const float c6 = pairp::dot7f(is.v, w0, w1), dci = pairp::dot7f(is.v + 7, w0, w1), dqi = pairp::dot7f(is.v + 14, w0, w1);
        const float dcj = pairp::dot7f(dd, u0, u1), dqj = pairp::dot7f(qq, u0, u1);
        const float f = fa ? -c6 * gd : 0.f, gx = f * p.dx, gy = f * p.dy, gz = f * p.dz;
        ai[0] += gx, ai[1] += gy, ai[2] += gz, aj[0] = -gx, aj[1] = -gy, aj[2] = -gz;
        ai[3] += -dci * e, aj[3] = -dcj * e, ai[4] += -dqi * e, aj[4] = -dqj * e;
        float s, er;
        pairp::two_sum(ag[0], -c6 * e, s, er);
        ag[0] = s, ag[1] += er;
        ag[2] += gx * p.dx, ag[3] += gx * p.dy, ag[4] += gx * p.dz, ag[5] += gy * p.dy, ag[6] += gy * p.dz, ag[7] += gz * p.dz;
        return nr ? 2 : 0;
    }
    __device__ void near(const Near& n, double (&oi)[5], double (&oj)[5], double (&og)[8]) const
    {
        const double r2 = n.r2;
        if (r2 > cut.d2 * cut.d2 || r2 < DEPS) return;
        const int si = spa[n.ai], sj = spa[n.aj];
        const double rrij = 3 * S.r4r2[si] * S.r4r2[sj];
        const double r0 = D.a1 * sqrt(rrij) + D.a2, r02 = r0 * r0, r04 = r02 * r02;
        const double r4 = r2 * r2, r6 = r4 * r2, r8 = r4 * r4;
        const double t6 = 1.0 / (r6 + r04 * r02), t8 = 1.0 / (r8 + r04 * r04);
        const double d6 = -6 * r4 * t6 * t6, d8 = -8 * r6 * t8 * t8;
        const double e = D.s6 * t6 + D.s8 * rrij * t8, gd = D.s6 * d6 + D.s8 * rrij * d8;
        const double *wi = gw + (size_t)n.ai * NR, *wj = gw + (size_t)n.aj * NR;
        const size_t o = ((size_t)n.ai * ns + sj) * NR, ow = ((size_t)n.aj * ns + si) * NR;
        const double c6 = dot7(v + o, wj), dci = dot7(vd + o, wj), dqi = dot7(vq + o, wj), dcj = dot7(vd + ow, wi), dqj = dot7(vq + ow, wi);
        const double f = -c6 * gd;
        for (int k = 0; k < 3; ++k) oi[k] = f * n.d[k], oj[k] = -f * n.d[k];
        oi[3] = -dci * e, oj[3] = -dcj * e, oi[4] = -dqi * e, oj[4] = -dqj * e;
        og[0] = -c6 * e;
        og[2] = oi[0] * n.d[0], og[3] = oi[0] * n.d[1], og[4] = oi[0] * n.d[2], og[5] = oi[1] * n.d[1], og[6] = oi[1] * n.d[2], og[7] = oi[2] * n.d[2];
    }
    __device__ double sa(int) const { return S56; }
    __device__ double sg(int) const { return S56; }
};

struct CNGrad {
    using T = float;
    static constexpr int NA = 3, NG = 6, G = 8;
    static constexpr bool GEO = true;
    struct IS {
        int s, cur;
        float4 pc;
        float2 D;
    };
    struct JSh {
        float2 D[W];
    };
    Spec S;
    int ns;
    const int* spa;
    const float4* pc;
    const float2* dc32;
    const double *dedcn, *cq;
    Cut cut;
    __device__ void load_i(IS& is, int, int a, int sp, bool ok) const
    {
        is.s = max(sp, 0), is.cur = -1, is.D = ok ? __ldg(dc32 + a) : make_float2(0.f, 0.f);
    }
    __device__ void entry(IS&, const cpair::Ent&) const {}
    struct JR {
        float2 D;
    };
    __device__ void load_j(JR& r, int, int, int a, int sp) const { r.D = sp >= 0 ? __ldg(dc32 + a) : make_float2(0.f, 0.f); }
    __device__ void store_j(JSh& sh, int lane, const JR& r) const { sh.D[lane] = r.D; }
    __device__ void group(IS& is, int sj) const
    {
        if (sj != is.cur) is.cur = sj, is.pc = __ldg(pc + is.s * ns + sj);
    }
    __device__ int pair(IS& is, const JSh& sh, int jj, const Pair& p, float (&ai)[3], float (&aj)[3], float (&ag)[6]) const
    {
        const float r2 = p.r2;
        const bool in = p.on && r2 <= cut.cn_hi;
        const float r = sqrt_rn(r2), y = pairp::cn_y(r, is.pc.x);
        const bool nr = in && (r2 >= cut.cn_lo || r2 < 1.f || y < pairp::Y0 || (r2 >= cut.cnq_lo && r2 <= cut.cnq_hi));
        const bool fa = in && !nr;
        const float f0 = pairp::cng_far(fa ? r : 30.f, fa ? y : 9.f, is.pc, is.D, sh.D[jj], r2 < cut.cnq_lo);
        const float f = fa ? f0 : 0.f, gx = f * p.dx, gy = f * p.dy, gz = f * p.dz;
        ai[0] += gx, ai[1] += gy, ai[2] += gz, aj[0] = -gx, aj[1] = -gy, aj[2] = -gz;
        ag[0] += gx * p.dx, ag[1] += gx * p.dy, ag[2] += gx * p.dz, ag[3] += gy * p.dy, ag[4] += gy * p.dz, ag[5] += gz * p.dz;
        return nr ? 2 : 0;
    }
    __device__ void near(const Near& n, double (&oi)[3], double (&oj)[3], double (&og)[6]) const
    {
        const double r2 = n.r2;
        if (r2 > cut.cn * cut.cn || r2 < 1e-12) return;
        const int si = spa[n.ai], sj = spa[n.aj];
        const double r = sqrt(r2), rc = S.rcov[si] + S.rcov[sj], y = KCN * (r - rc) / rc;
        const double dc = -(KCN * exp(-y * y)) / (SQRTPI * rc);
        double coef = en_factor(S, si, sj) * dc * (dedcn[n.ai] + dedcn[n.aj]);
        if (r2 <= cut.cnq * cut.cnq) coef += dc * (cq[n.ai] + cq[n.aj]);
        const double f = coef / r;
        for (int k = 0; k < 3; ++k) oi[k] = f * n.d[k], oj[k] = -f * n.d[k];
        og[0] = oi[0] * n.d[0], og[1] = oi[0] * n.d[1], og[2] = oi[0] * n.d[2], og[3] = oi[1] * n.d[1], og[4] = oi[1] * n.d[2], og[5] = oi[2] * n.d[2];
    }
    __device__ double sa(int) const { return S56; }
    __device__ double sg(int) const { return S56; }
};

struct EeqSetup {
    using T = float;
    static constexpr int NA = 0, NG = 1, G = 8;
    static constexpr bool GEO = true;
    struct IS {};
    struct JSh {};
    Spec S;
    const int* spa;
    double alpha, rc2;
    float rc2hi;
    double *phi, *wt;
    float* phi32;
    __device__ void load_i(IS&, int, int, int, bool) const {}
    __device__ void entry(IS&, const cpair::Ent&) const {}
    __device__ void group(IS&, int) const {}
    struct JR {};
    __device__ void load_j(JR&, int, int, int, int) const {}
    __device__ void store_j(JSh&, int, const JR&) const {}
    __device__ int pair(IS&, const JSh&, int, const Pair& p, float (&)[1], float (&)[1], float (&)[1]) const
    {
        return p.on && p.r2 <= rc2hi ? 2 : 0;
    }
    __device__ void near(const Near& n, double (&)[1], double (&)[1], double (&)[1]) const
    {
        const double r2 = n.r2;
        if (!(r2 <= rc2 && r2 >= SQEPS * SQEPS)) return;
        const double r = sqrt(r2), ri = S.rad[spa[n.ai]], rj = S.rad[spa[n.aj]], gam = 1.0 / sqrt(ri * ri + rj * rj);
        const double ph = (erfc(alpha * r) - erfc(gam * r)) / r;
        phi[n.tix] = ph, phi32[n.tix] = (float)ph;
        wt[n.tix] = (2 / SQRTPI * (gam * exp(-r2 * gam * gam) - alpha * exp(-r2 * alpha * alpha)) - ph) / r2;
    }
    __device__ double sa(int) const { return 1.0; }
    __device__ double sg(int) const { return 1.0; }
};

template <class T_>
struct EeqApply {
    using T = T_;
    static constexpr int NA = 1, NG = 1, G = 8;
    static constexpr bool GEO = false;
    struct IS {
        T p;
    };
    struct JSh {
        T p[W];
    };
    const T* phi;
    const double* p;
    const double* sc;
    __device__ void load_i(IS& is, int, int a, int, bool ok) const { is.p = ok ? (T)p[a] : T(0); }
    __device__ void entry(IS&, const cpair::Ent&) const {}
    __device__ void group(IS&, int) const {}
    struct JR {
        T p;
    };
    __device__ void load_j(JR& r, int, int, int a, int sp) const { r.p = sp >= 0 ? (T)p[a] : T(0); }
    __device__ void store_j(JSh& sh, int lane, const JR& r) const { sh.p[lane] = r.p; }
    __device__ int pair(IS& is, const JSh& sh, int jj, const Pair& q, T (&ai)[1], T (&aj)[1], T (&)[1]) const
    {
        const T f = q.on ? phi[q.tix] : T(0);
        ai[0] += f * sh.p[jj], aj[0] = f * is.p;
        return 0;
    }
    __device__ void near(const Near&, double (&)[1], double (&)[1], double (&)[1]) const {}
    __device__ double sa(int) const { return *sc * mul; }
    __device__ double sg(int) const { return 1.0; }
    double mul;
};

struct EeqForce {
    using T = float;
    static constexpr int NA = 3, NG = 6, G = 8;
    static constexpr bool GEO = true;
    struct IS {};
    struct JSh {};
    const double *wt, *q, *lam;
    float rc2hi;
    __device__ void load_i(IS&, int, int, int, bool) const {}
    __device__ void entry(IS&, const cpair::Ent&) const {}
    __device__ void group(IS&, int) const {}
    struct JR {};
    __device__ void load_j(JR&, int, int, int, int) const {}
    __device__ void store_j(JSh&, int, const JR&) const {}
    __device__ int pair(IS&, const JSh&, int, const Pair& p, float (&)[3], float (&)[3], float (&)[6]) const
    {
        return p.on && p.r2 <= rc2hi ? 2 : 0;
    }
    __device__ void near(const Near& n, double (&oi)[3], double (&oj)[3], double (&og)[6]) const
    {
        const double w = wt[n.tix];
        if (w == 0.0) return;
        const double Ww = (lam[n.aj] * q[n.ai] + q[n.aj] * lam[n.ai]) * w;
        for (int k = 0; k < 3; ++k) oi[k] = -Ww * n.d[k], oj[k] = Ww * n.d[k];
        og[0] = oi[0] * n.d[0], og[1] = oi[0] * n.d[1], og[2] = oi[0] * n.d[2], og[3] = oi[1] * n.d[1], og[4] = oi[1] * n.d[2], og[5] = oi[2] * n.d[2];
    }
    __device__ double sa(int) const { return S56; }
    __device__ double sg(int) const { return S56; }
};

struct EeqForceL {
    using T = double;
    static constexpr int NA = 3, NG = 6, G = 8;
    static constexpr bool GEO = false;
    struct IS {
        double x[3], q, l, t[3];
    };
    struct JSh {
        double x[W][3], q[W], l[W];
    };
    const double *wt, *q, *lam, *xu;
    double L[9];
    __device__ void load_i(IS& is, int, int a, int, bool ok) const
    {
        const int b = ok ? a : 0;
        for (int c = 0; c < 3; ++c) is.x[c] = xu[3 * b + c];
        is.q = ok ? q[b] : 0.0, is.l = ok ? lam[b] : 0.0;
    }
    __device__ void group(IS&, int) const {}
    __device__ void entry(IS& is, const cpair::Ent& en) const
    {
        const int s0 = (en.sh & 255) - 128, s1 = ((en.sh >> 8) & 255) - 128, s2 = ((en.sh >> 16) & 255) - 128;
        for (int c = 0; c < 3; ++c) is.t[c] = s0 * L[c] + s1 * L[3 + c] + s2 * L[6 + c];
    }
    struct JR {
        double x[3], q, l;
    };
    __device__ void load_j(JR& r, int, int, int a, int sp) const
    {
        const int b = sp >= 0 ? a : 0;
        for (int c = 0; c < 3; ++c) r.x[c] = xu[3 * b + c];
        r.q = sp >= 0 ? q[b] : 0.0, r.l = sp >= 0 ? lam[b] : 0.0;
    }
    __device__ void store_j(JSh& sh, int lane, const JR& r) const
    {
        for (int c = 0; c < 3; ++c) sh.x[lane][c] = r.x[c];
        sh.q[lane] = r.q, sh.l[lane] = r.l;
    }
    __device__ int pair(IS& is, const JSh& sh, int jj, const Pair& p, double (&ai)[3], double (&aj)[3], double (&ag)[6]) const
    {
        const double w = p.on ? wt[p.tix] : 0.0;
        double d[3];
        for (int c = 0; c < 3; ++c) d[c] = is.x[c] - (sh.x[jj][c] + is.t[c]);
        const double Ww = (sh.l[jj] * is.q + sh.q[jj] * is.l) * w;
        for (int c = 0; c < 3; ++c) ai[c] -= Ww * d[c], aj[c] = Ww * d[c];
        ag[0] -= Ww * d[0] * d[0], ag[1] -= Ww * d[0] * d[1], ag[2] -= Ww * d[0] * d[2], ag[3] -= Ww * d[1] * d[1], ag[4] -= Ww * d[1] * d[2],
            ag[5] -= Ww * d[2] * d[2];
        return 0;
    }
    __device__ void near(const Near&, double (&)[3], double (&)[3], double (&)[6]) const {}
    __device__ double sa(int) const { return S56; }
    __device__ double sg(int) const { return S56; }
};

__global__ void k_out(int nslot, int na, const int* __restrict__ slot, const unsigned long long* __restrict__ acc, double sc, int os,
                      int off, double* __restrict__ out)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nslot) return;
    const int a = slot[g];
    if (a < 0) return;
    for (int c = 0; c < na; ++c) out[(size_t)a * os + off + c] = (double)(long long)acc[(size_t)c * nslot + g] / sc;
}
template <class T>
__global__ void k_eeq_y(int nslot, const int* __restrict__ slot, int b, int e, const unsigned long long* __restrict__ acc,
                        const double* __restrict__ sc, const double* __restrict__ dg, const T* __restrict__ rec, const double* __restrict__ p,
                        double* __restrict__ y)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nslot) return;
    const int a = slot[g];
    if (a < b || a >= e) return;
    y[a] = (double)(long long)acc[g] / (sc[0] * 65536.0) + dg[a] * p[a] + (double)rec[a];
}
__global__ void k_rows(int b, int e, int cap, const int* __restrict__ aslot, const int* __restrict__ slot, const cpair::Ent* __restrict__ ent,
                       const double* __restrict__ T, const int* __restrict__ ibeg, const int* __restrict__ jbeg, const int* __restrict__ jent,
                       const double* __restrict__ phi, const float* __restrict__ phi32, const double* __restrict__ wt, const double* __restrict__ xu,
                       int* __restrict__ cnt, int* __restrict__ ej, double* __restrict__ ev, double* __restrict__ ew, double* __restrict__ ed,
                       float* __restrict__ ev32)
{
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31, a = b + w;
    if (a >= e) return;
    const int sa = aslot[a], c = sa / W, l = sa % W;
    const size_t o = (size_t)w * cap;
    int n = 0;
    auto put = [&](bool in, int tix, int p, const double* t, double sg) {
        const unsigned m = __ballot_sync(0xffffffffu, in);
        const int j = n + __popc(m & ((1u << lane) - 1u));
        if (in && j < cap) {
            const size_t k = o + j;
            ej[k] = p, ev[k] = phi[tix], ev32[k] = phi32[tix], ew[k] = wt[tix];
            for (int d = 0; d < 3; ++d) ed[3 * k + d] = sg > 0 ? xu[3 * a + d] - (xu[3 * p + d] + t[d]) : (xu[3 * a + d] + t[d]) - xu[3 * p + d];
        }
        n += __popc(m);
    };
    for (int q = ibeg[c]; q < ibeg[c + 1]; ++q) {
        const cpair::Ent en = ent[q];
        const int np = __popc(en.jm);
        for (int k0 = 0; k0 < np; k0 += 32) {
            const int k = k0 + lane;
            bool in = false;
            int tix = 0, p = 0;
            if (k < np) {
                const int jj = __fns(en.jm, 0, k + 1);
                tix = en.toff + k * W + l, p = slot[en.J * W + jj];
                in = phi[tix] != 0.0;
            }
            put(in, tix, p, T + 3 * (size_t)q, 1.0);
        }
    }
    for (int r = jbeg[c]; r < jbeg[c + 1]; ++r) {
        const int q = jent[r];
        const cpair::Ent en = ent[q];
        if (!((en.jm >> l) & 1)) continue;
        const int tix = en.toff + __popc(en.jm & ((1u << l) - 1u)) * W + lane, p = slot[en.I * W + lane];
        put(p >= 0 && phi[tix] != 0.0, tix, max(p, 0), T + 3 * (size_t)q, -1.0);
    }
    if (lane == 0) cnt[w] = min(n, cap);
}
__global__ void k_row_chk(int cap, BSt* st)
{
    if (st->rowcap > cap) st->over |= OV_ROW;
}
__global__ void k_two_pack(int N, int ns, const double* __restrict__ gw, const double* __restrict__ v, const double* __restrict__ vd,
                           const double* __restrict__ vq, float* __restrict__ w32, float* __restrict__ vv32)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= N) return;
    for (int k = 0; k < NR; ++k) w32[8 * (size_t)a + k] = (float)gw[(size_t)a * NR + k];
    w32[8 * (size_t)a + 7] = 0.f;
    for (int t = 0; t < ns; ++t) {
        float* u = vv32 + 24 * ((size_t)a * ns + t);
        const size_t s = ((size_t)a * ns + t) * NR;
        for (int k = 0; k < NR; ++k) u[k] = (float)v[s + k], u[8 + k] = (float)vd[s + k], u[16 + k] = (float)vq[s + k];
        u[7] = u[15] = u[23] = 0.f;
    }
}
__global__ void k_apply_scale(int N, const double* __restrict__ p, double* sc)
{
    __shared__ double sh[128];
    double m = 0.0;
    for (int i = threadIdx.x; i < N; i += 128) m = fmax(m, fabs(p[i]));
    sh[threadIdx.x] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < 128; ++k) m = fmax(m, sh[k]);
        sc[0] = m > 0.0 ? ldexp(1.0, 56 - ilogb(m)) : 1.0;
    }
}

struct Lists {
    double skin = 0.5, rce = 0.0, rcn = CUT_CN, rc2 = CUT_2;
    int builds = 0, nitem = 8192, last = 0;
    double build_ms = 0, disp = 0;
    std::vector<double> x0, xu;
    std::vector<int> key;
    struct DL {
        DBuf<cpair::Ent> ent;
        DBuf<cpair::Item> item, ritem;
        DBuf<double> T;
        long ne = 0, ni = 0, ntile = 0;
        int b = 0, e = 0;
        const cpair::Item* li = nullptr;
        int lb = 0, le = 0;
    } d30, d60, drc;
    DBuf<int> slot, aslot, ibeg, jbeg, jent;
    DBuf<double> ctr, x;
    DBuf<float4> ph, pl;
    int N = 0, nc = 0, cap = 1;
    double L[9] = {0};
    bool per = false;
    long long cne[3] = {0, 0, 0}, cni[3] = {0, 0, 0}, ctile = 0;
    DBuf<long long> cnt, off, tcnt, joff, tv, tvo, icnt, ioff, cost, cpre, info;
    DBuf<int> rowc, mx, dk;
    gb::Tmp tmp;
    DBuf<double> x0d, x0s;
    DBuf<unsigned long long> m2;
#if CUDART_VERSION >= 12040
    CondGraph cg;
#endif
    bool cond = false;
    struct Sv {
        const cpair::Item* li[3];
        int lb[3], le[3], cap;
        long ntile[3];
    } sv{};
    Lists() = default;
    Lists(const Lists&) = delete;

    void counts()
    {
        for (DL* d : {&d30, &d60, &drc}) {
            const bool own = d != &drc;
            d->li = d->ritem.n ? d->ritem.p : d->item.p;
            d->lb = own && !d->ritem.n ? d->b : 0, d->le = own ? (d->ritem.n ? d->e - d->b : d->e) : (int)d->ni;
        }
    }
    void counts(const BSt& st)
    {
        DL* ds[3] = {&d30, &d60, &drc};
        for (int l = 0; l < 3; ++l) ds[l]->ne = st.ne[l], ds[l]->ni = st.cp[4 * l], ds[l]->b = (int)st.cp[4 * l + 1], ds[l]->e = (int)st.cp[4 * l + 2],
                                   ds[l]->ntile = st.cp[4 * l + 3];
        cap = st.rowcap;
        counts();
    }
    void build_gpu(gb::Clusters& cl, const double* dx, int r, int R, cudaStream_t s, bool probe, BSt* st)
    {
        probe = probe || !cni[0] || (rce > 0 && (!cni[2] || !ctile));
        nc = cl.nc;
        const long np = (long)nc * nc;
        DL* ds[3] = {&d30, &d60, &drc};
        const double lims[3] = {rcn + 2 * skin, rc2 + 2 * skin, rce + 2 * skin};
        const int nl = rce > 0 ? 3 : 2;
        gb::CpIn in{cl.lo.p, cl.hi.p, cl.ctr.p, cl.hd.p, dx, cl.scp.p, gb::geo(per, L), nc, 0, 0};
        cnt.keep(3 * (np + 1)), off.keep(3 * (np + 1)), tcnt.keep(np + 1), joff.keep(np + 1), info.keep(12), dk.keep(4);
        CK(cudaMemsetAsync(cnt.p, 0, 3 * (np + 1) * 8, s));
        int* err = &st->ecp;
        const unsigned gw = (unsigned)((np * 32 + 127) / 128);
        for (int l = 0; l < nl; ++l) {
            gb::k_cp_list<<<gw, 128, 0, s>>>(in, lims[l], cnt.p + l * (np + 1), nullptr, nullptr, nullptr, nullptr, nullptr, err, nullptr, st);
            tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, cnt.p + l * (np + 1), off.p + l * (np + 1), np + 1, s); });
        }
        CK(cudaGetLastError());
        if (probe) {
            long long h1[3] = {0, 0, 0};
            int e1 = 0;
            for (int l = 0; l < nl; ++l) CK(cudaMemcpyAsync(h1 + l, off.p + l * (np + 1) + np, 8, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(&e1, err, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            if (e1) throw std::runtime_error("cluster pairs: cell much smaller than the cutoff");
            for (int l = 0; l < nl; ++l) {
                if (h1[l] >= (1L << 31)) throw std::runtime_error("cluster pairs: more than 2^31 entries");
                cne[l] = std::max(cne[l], std::max(h1[l], 1LL) + h1[l] / 8), ds[l]->ne = h1[l];
            }
        }
        gb::Caps ce{{cne[0], cne[1], cne[2]}};
        gb::k_cp_size<<<1, 1, 0, s>>>(nl, off.p, np, nitem, cl.ext.p, skin, std::max(rcn, rc2), ce, dk.p, st);
        CK(cudaMemsetAsync(info.p, 0, 12 * 8, s));
        for (int l = 0; l < nl; ++l) {
            DL& d = *ds[l];
            const long ne1 = (long)cne[l];
            d.ent.keep(ne1), d.T.keep(3 * (size_t)ne1);
            int* je = nullptr;
            if (l == 2) {
                gb::k_transpose<<<(unsigned)((np + 127) / 128), 128, 0, s>>>(nc, cnt.p + 2 * (np + 1), tcnt.p);
                CK(cudaMemsetAsync(tcnt.p + np, 0, 8, s));
                tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, tcnt.p, joff.p, np + 1, s); });
                jent.keep(ne1), je = jent.p;
            }
            in.cap = ne1;
            gb::k_cp_list<<<gw, 128, 0, s>>>(in, lims[l], nullptr, off.p + l * (np + 1), joff.p, d.ent.p, d.T.p, je, err, dk.p, st);
            tv.keep(ne1 + 1), tvo.keep(ne1 + 1);
            const unsigned ge = (unsigned)(ne1 + 127) / 128;
            gb::k_tiles<<<(unsigned)(ne1 + 128) / 128, 128, 0, s>>>(ne1 + 1, off.p + l * (np + 1) + np, d.ent.p, tv.p);
            tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, tv.p, tvo.p, ne1 + 1, s); });
            gb::k_toff<<<ge, 128, 0, s>>>(ne1, tvo.p, d.ent.p);
            icnt.keep(nc + 1), ioff.keep(nc + 1);
            gb::k_items_count<<<(nc + 127) / 128, 128, 0, s>>>(nc, dk.p + 1 + l, off.p + l * (np + 1), icnt.p);
            CK(cudaMemsetAsync(icnt.p + nc, 0, 8, s));
            tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, icnt.p, ioff.p, nc + 1, s); });
            if (probe) {
                long long ni = 0;
                CK(cudaMemcpyAsync(&ni, ioff.p + nc, 8, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                cni[l] = std::max(cni[l], std::max(ni, 1LL) + ni / 8);
            }
            const long imax = (long)cni[l];
            d.item.keep(imax), cost.keep(imax + 1), cpre.keep(imax + 1);
            CK(cudaMemsetAsync(cost.p, 0, (imax + 1) * 8, s));
            if (l == 2) ibeg.keep(nc + 1), jbeg.keep(nc + 1);
            gb::k_items<<<(nc + 1 + 127) / 128, 128, 0, s>>>(nc, dk.p + 1 + l, off.p + l * (np + 1), ioff.p, d.ent.p, d.item.p, cost.p,
                                                              l == 2 ? ibeg.p : nullptr, imax, st);
            tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, cost.p, cpre.p, imax + 1, s); });
            gb::k_info<<<1, 1, 0, s>>>(ioff.p + nc, cpre.p, tvo.p, off.p + l * (np + 1) + np, ne1, imax, r, R, info.p + 4 * l);
            if (l == 2) {
                gb::k_jbeg<<<(nc + 1 + 127) / 128, 128, 0, s>>>(nc, joff.p, jbeg.p);
                rowc.keep((size_t)N), mx.keep(1);
                CK(cudaMemsetAsync(rowc.p, 0, (size_t)N * 4, s));
                gb::k_rowcap<<<(unsigned)((ne1 * 32 + 127) / 128), 128, 0, s>>>(off.p + l * (np + 1) + np, ne1, d.ent.p, d.T.p, cl.scp.p, dx, lims[2],
                                                                                  rowc.p, st);
                tmp.run([&](void* t, size_t& b) { return cub::DeviceReduce::Max(t, b, rowc.p, mx.p, N, s); });
            }
            CK(cudaGetLastError());
        }
        const size_t ns = (size_t)nc * W;
        slot.keep(ns), ctr.keep(3 * (size_t)nc), aslot.keep(N);
        CK(cudaMemcpyAsync(slot.p, cl.scp.p, ns * 4, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(ctr.p, cl.ctr.p, 3 * (size_t)nc * 8, cudaMemcpyDeviceToDevice, s));
        gb::k_aslot<<<(unsigned)((ns + 127) / 128), 128, 0, s>>>((int)ns, slot.p, aslot.p);
        if (probe) {
            long long h2[12];
            int c = 1, e2 = 0;
            CK(cudaMemcpyAsync(h2, info.p, 12 * 8, cudaMemcpyDeviceToHost, s));
            if (nl == 3) CK(cudaMemcpyAsync(&c, mx.p, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(&e2, err, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            if (e2) throw std::runtime_error("cluster pairs: cell much smaller than the cutoff");
            if (nl == 3) ctile = std::min(std::max(ctile, std::max(h2[11], 1LL) + h2[11] / 8), TILE_MAX);
            for (int l = 0; l < 3; ++l) {
                DL& d = *ds[l];
                d.ne = l < nl ? d.ne : 0;
                d.ni = h2[4 * l], d.b = (int)h2[4 * l + 1], d.e = (int)h2[4 * l + 2], d.ntile = h2[4 * l + 3];
                if (l == 2 && d.ntile > TILE_MAX) throw std::runtime_error("cluster pairs: EEQ tile index exceeds int");
                d.ritem.alloc(0);
            }
            cap = std::max(1, c);
        }
        gb::Caps ci{{cni[0], cni[1], cni[2]}};
        gb::k_cp_fin<<<1, 128, 0, s>>>(nl, nc, info.p, ci, ctile, mx.p, ibeg.p, jbeg.p, gb::Ents{{d30.ent.p, d60.ent.p, drc.ent.p}}, st);
        for (int l = 0; l < 3; ++l) {
            DL& d = *ds[l];
            const bool own = l < 2 && R > 1;
            if (own) d.ritem.keep(cni[l]);
            else d.ritem.alloc(0);
            if (l < nl)
                gb::k_items_launch<<<(unsigned)((cni[l] + 127) / 128), 128, 0, s>>>(cni[l], info.p + 4 * l, own, d.item.p, own ? d.ritem.p : d.item.p, st);
        }
        CK(cudaGetLastError());
        if (probe) counts();
        else capacity();
    }
    void capacity()
    {
        DL* ds[3] = {&d30, &d60, &drc};
        const int nl = rce > 0 ? 3 : 2;
        for (int l = 0; l < 3; ++l) {
            DL& d = *ds[l];
            d.li = d.ritem.n ? d.ritem.p : d.item.p, d.lb = 0, d.le = l < nl ? (int)cni[l] : 0, d.ntile = l == 2 ? ctile : 0;
        }
        cap = 0;
    }
    void settle(const BSt& st)
    {
        DL* ds[3] = {&d30, &d60, &drc};
        cond = false;
        if (st.built & 1) {
            counts(st);
            ++builds, last = 2, disp = 0, x0.clear();
            return;
        }
        for (int l = 0; l < 3; ++l) ds[l]->li = sv.li[l], ds[l]->lb = sv.lb[l], ds[l]->le = sv.le[l], ds[l]->ntile = sv.ntile[l];
        cap = sv.cap, last = 0, disp = st.disp[0];
    }
    void unsettle(cudaStream_t s)
    {
        if (!cond) return;
        DL* ds[3] = {&d30, &d60, &drc};
        for (int l = 0; l < 3; ++l) ds[l]->li = sv.li[l], ds[l]->lb = sv.lb[l], ds[l]->le = sv.le[l], ds[l]->ntile = sv.ntile[l];
        cap = sv.cap, cond = false;
        CK(cudaMemcpyAsync(x0d.p, x0s.p, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, s));
    }
    void update(int N_, const double* xh, const double* dx, const int* sp_h, const int* dsp, bool per_, const double* L_, double rc_eeq, int r,
                int R, bool keep, bool force, gb::Clusters& cl, bool& built, cudaStream_t s, bool probe, BSt* st)
    {
        std::vector<int> kk(sp_h, sp_h + N_);
        kk.insert(kk.end(), {per_, r, R});
        for (int i = 0; i < 9; ++i) kk.push_back((int)std::lround(L_[i] * 1e6));
        kk.push_back((int)std::lround(rc_eeq * 1e6));
        kk.push_back((int)std::lround(skin * 1e6));
        kk.push_back((int)std::lround(rcn * 1e6)), kk.push_back((int)std::lround(rc2 * 1e6));
        bool build = !keep || force || kk != key;
        cond = false;
        if (!build && (!xh || x0.size() != 3 * (size_t)N_)) {
#if CUDART_VERSION >= 12040
            cond = !probe;
#endif
            if (!cond) x0 = x0d.down(s);
        }
        if (!build && !cond) {
            disp = cpair::unwrap(N_, x0.data(), per, L, xh, xu);
            build = disp > skin;
        }
        last = build ? 2 : 0;
        if (build) {
            const auto t0 = std::chrono::steady_clock::now();
            key = kk, N = N_, per = per_, rce = rc_eeq;
            std::copy(L_, L_ + 9, L);
            if (!built) cl.build(N, dx, dsp, s), built = true;
            build_gpu(cl, dx, r, R, s, probe, st);
            ++builds, disp = 0;
            if (keep) {
                if (xh) x0.assign(xh, xh + 3 * (size_t)N);
                else x0.clear();
                x0d.keep(3 * (size_t)N);
                CK(cudaMemcpyAsync(x0d.p, dx, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, s));
            }
            build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        const size_t ns = (size_t)nc * W;
        x.keep(3 * (size_t)N), ph.keep(ns), pl.keep(ns);
        if (build) CK(cudaMemcpyAsync(x.p, dx, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, s));
#if CUDART_VERSION >= 12040
        else if (cond) {
            DL* ds[3] = {&d30, &d60, &drc};
            for (int l = 0; l < 3; ++l) sv.li[l] = ds[l]->li, sv.lb[l] = ds[l]->lb, sv.le[l] = ds[l]->le, sv.ntile[l] = ds[l]->ntile;
            sv.cap = cap, last = -1;
            if (cl.N != N) cl.tree(N, s);
            x0s.keep(3 * (size_t)N);
            CK(cudaMemcpyAsync(x0s.p, x0d.p, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, s));
            double I[9] = {0};
            if (per) cpair::unwrap_inv(L, I);
            cpair::Mat9 Lm, Im;
            std::copy(L, L + 9, Lm.v), std::copy(I, I + 9, Im.v);
            m2.keep(1);
            std::vector<unsigned char> k;
            for (long long v : {(long long)N, (long long)r, (long long)R, (long long)per, cne[0], cne[1], cne[2], cni[0], cni[1], cni[2], ctile})
                key_add(k, v);
            for (double v : {rce, skin, rcn, rc2}) key_add(k, v);
            key_add(k, Lm), key_add(k, Im);
            for (const void* p : {(const void*)dx, (const void*)dsp, (const void*)x0d.p, (const void*)x.p, (const void*)m2.p, (const void*)st,
                                  (const void*)cl.key.p, (const void*)cl.key2.p, (const void*)cl.ival.p, (const void*)std::min(cl.perm.p, cl.perm2.p), (const void*)std::max(cl.perm.p, cl.perm2.p),
                                  (const void*)cl.rank.p, (const void*)cl.axis.p, (const void*)cl.ext.p, (const void*)cl.scp.p, (const void*)cl.sa2.p,
                                  (const void*)cl.lo.p, (const void*)cl.hi.p, (const void*)cl.ctr.p, (const void*)cl.hd.p, (const void*)cl.tmp.b.p,
                                  (const void*)slot.p, (const void*)ctr.p, (const void*)aslot.p, (const void*)ibeg.p, (const void*)jbeg.p,
                                  (const void*)jent.p, (const void*)cnt.p, (const void*)off.p, (const void*)tcnt.p, (const void*)joff.p, (const void*)tv.p,
                                  (const void*)tvo.p, (const void*)icnt.p, (const void*)ioff.p, (const void*)cost.p, (const void*)cpre.p,
                                  (const void*)info.p, (const void*)rowc.p, (const void*)mx.p, (const void*)dk.p, (const void*)tmp.b.p})
                key_add(k, p);
            for (DL* d : ds)
                for (const void* p : {(const void*)d->ent.p, (const void*)d->T.p, (const void*)d->item.p, (const void*)d->ritem.p}) key_add(k, p);
            cg.run(
                k, s,
                [&](cudaGraphConditionalHandle hc) {
                    CK(cudaMemsetAsync(m2.p, 0, 8, s));
                    cpair::k_unwrap<<<(N + 127) / 128, 128, 0, s>>>(N, per, Lm, Im, dx, x0d.p, x.p, m2.p);
                    k_skin<<<1, 1, 0, s>>>(m2.p, skin, &st->over, st->disp, hc);
                },
                [&] {
                    cl.build(N, dx, dsp, s);
                    build_gpu(cl, dx, r, R, s, false, st);
                    CK(cudaMemcpyAsync(x0d.p, dx, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, s));
                    CK(cudaMemcpyAsync(x.p, dx, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, s));
                    k_built<<<1, 1, 0, s>>>(&st->built, 1);
                });
            capacity();
        }
#endif
        else h2d(x.p, xu.data(), 3 * (size_t)N * 8, s);
        cpair::k_slots<<<(unsigned)((ns + 127) / 128), 128, 0, s>>>((int)ns, dk.p, slot.p, dsp, x.p, ctr.p, ph.p, pl.p);
        CK(cudaGetLastError());
    }
    cpair::View view(const DL& d, unsigned long long* acc, unsigned long long* gacc) const
    {
        cpair::View v{};
        v.ent = d.ent.p, v.item = d.li, v.ph = ph.p, v.pl = pl.p, v.x = x.p, v.T = d.T.p, v.acc = acc, v.gacc = gacc;
        std::copy(L, L + 9, v.L);
        v.nslot = nc * W, v.nc = nc;
        return v;
    }
    int nslot() const { return nc * W; }
};

}
