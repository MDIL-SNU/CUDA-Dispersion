#pragma once
#include <cuda_runtime.h>

namespace atmp {

constexpr float CQ = 0.72112478f, C6R = 1.8171206f;
constexpr float CQ_H = 7.211247683e-01f, CQ_L = 1.689656237e-08f;
constexpr float C6R_H = 1.817120552e+00f, C6R_L = 4.076915161e-08f;
constexpr double U = 5.9604644775390625e-08;

__device__ __forceinline__ float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rsq_approx(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float lg2_approx(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

__device__ __forceinline__ void two_sum(float a, float b, float& s, float& e)
{
    s = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}

struct Tri {
    float E, v1, v2, v3;
};

__device__ __forceinline__ float a32_of(float dx, float dy, float dz) { return fmaf(dz, dz, fmaf(dy, dy, dx * dx)); }
__device__ __forceinline__ float r3_32(float a, float& ia)
{
    float ri = rsq_approx(a);
    ri = ri * fmaf(-0.5f * a, ri * ri, 1.5f);
    ia = ri * ri;
    return ia * ri;
}
__device__ __forceinline__ float x32(float a, float R0sq)
{
    const float y = __fdiv_rn(R0sq, a);
    return (C6R * (y * y)) * ex2_approx(0.6666667f * lg2_approx(y));
}
__device__ __forceinline__ void rec32(float a, float sC, float R0sq, float& m, float& x, float& q)
{
    float ia;
    m = sC * r3_32(a, ia);
    x = x32(a, R0sq);
    q = CQ * ia;
}
__device__ __forceinline__ float f32(float u6) { return rcp_approx(1.f + u6); }

template <bool IEEE = false>
__device__ __forceinline__ Tri tri32(float a1, float m1, float x1, float q1, float a2, float m2, float x2, float q2, float a3, float m3,
                                     float x3, float q3)
{
    const float a1sq = a1 * a1;
    const float u6 = x1 * x2 * x3;
    const float f = IEEE ? __frcp_rn(1.f + u6) : f32(u6);
    const float M = m1 * m2 * m3;
    const float Q = q1 * q2 * q3;
    const float B = M * f;
    const float K = B * Q;
    const float d23 = a2 - a3, t23 = a2 + a3;
    const float N = (a1 + d23) * (a1 - d23) * (t23 - a1);
    Tri r;
    r.E = fmaf(K, N, B);
    const float Ew = r.E * (f * u6);
    const float K38 = 0.375f * K;
    const float D1 = fmaf(t23 * d23, d23, a1sq * fmaf(-2.f, a1, t23));
    const float t13 = a1 + a3, d13 = a1 - a3;
    const float D2 = fmaf(t13 * d13, d13, (a2 * a2) * fmaf(-2.f, a2, t13));
    const float D3 = -(D1 + D2);
    r.v1 = fmaf(K38, D1, Ew);
    r.v2 = fmaf(K38, D2, Ew);
    r.v3 = fmaf(K38, D3, Ew);
    return r;
}

__device__ __forceinline__ float q32c(float ah, float al, float ri)
{
    const float q0 = __fmul_rn(CQ_H, ri);
    const float r = fmaf(-q0, al, fmaf(-q0, ah, CQ_H) + CQ_L);
    return fmaf(r, ri, q0);
}
__device__ __forceinline__ float m32c(float ah, float al, float sCh, float sCl)
{
    const float rs = rsq_approx(ah);
    const float s0 = __fmul_rn(ah, rs);
    const float sl = (fmaf(-s0, s0, ah) + al) * (0.5f * rs);
    const float th = __fmul_rn(ah, s0);
    const float tl = fmaf(ah, s0, -th) + fmaf(ah, sl, al * s0);
    const float rt = rcp_approx(th);
    const float m0 = __fmul_rn(sCh, rt);
    const float r = fmaf(-m0, tl, fmaf(-m0, th, sCh) + sCl);
    return fmaf(r, rt, m0);
}
__device__ __forceinline__ float x32c(float ah, float al, float R0h, float R0l, float ri)
{
    const float yh = __fmul_rn(R0h, ri);
    const float yl = fmaf(-yh, al, fmaf(-yh, ah, R0h) + R0l) * ri;
    const float wh = __fmul_rn(yh, yh);
    const float wl = fmaf(yh, yh, -wh) + 2.f * yh * yl;
    const float c0 = ex2_approx(0.33333334f * lg2_approx(wh));
    const float ph = __fmul_rn(c0, c0), pl = fmaf(c0, c0, -ph);
    const float th = __fmul_rn(ph, c0), tl = fmaf(ph, c0, -th) + pl * c0;
    const float cl = __fadd_rn(__fsub_rn(wh, th), __fsub_rn(wl, tl)) * (0.33333334f * rcp_approx(ph));
    const float vh = __fmul_rn(wh, c0);
    const float vl = fmaf(wh, c0, -vh) + fmaf(wh, cl, wl * c0);
    const float xh = __fmul_rn(C6R_H, vh);
    return xh + (fmaf(C6R_H, vh, -xh) + fmaf(C6R_H, vl, C6R_L * vh));
}
__device__ __forceinline__ void rec32c(float ah, float al, float sCh, float sCl, float R0h, float R0l, float& m, float& x, float& q)
{
    const float ri = rcp_approx(ah);
    q = q32c(ah, al, ri);
    m = m32c(ah, al, sCh, sCl);
    x = x32c(ah, al, R0h, R0l, ri);
}
__device__ __forceinline__ float f32c(float u6)
{
    const float d = 1.f + u6;
    const float f0 = rcp_approx(d);
    return fmaf(f0, fmaf(-d, f0, 1.f), f0);
}

__device__ __forceinline__ Tri tri32c(float a1h, float a1l, float m1, float x1, float q1, float a2h, float a2l, float m2, float x2, float q2,
                                      float a3h, float a3l, float m3, float x3, float q3)
{
    const float u6 = x1 * x2 * x3;
    const float f = f32c(u6);
    const float M = m1 * m2 * m3;
    const float Q = q1 * q2 * q3;
    const float B = M * f;
    const float K = B * Q;
    float s, e1, e2;
    two_sum(a1h, a2h, s, e1);
    two_sum(s, a3h, s, e2);
    const float sl = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(e1, e2), a1l), a2l), a3l);
    const float F1 = __fadd_rn(fmaf(-2.f, a1h, s), fmaf(-2.f, a1l, sl));
    const float F2 = __fadd_rn(fmaf(-2.f, a2h, s), fmaf(-2.f, a2l, sl));
    const float F3 = __fadd_rn(fmaf(-2.f, a3h, s), fmaf(-2.f, a3l, sl));
    const float P12 = F1 * F2, P13 = F1 * F3, P23 = F2 * F3;
    Tri r;
    r.E = fmaf(K, P12 * F3, B);
    const float Ew = r.E * (f * u6);
    const float K38 = 0.375f * K;
    const float D1 = fmaf(2.f * (a1h * a1h), F1, -((a2h + a3h) * P23));
    const float D2 = fmaf(2.f * (a2h * a2h), F2, -((a1h + a3h) * P13));
    const float D3 = fmaf(2.f * (a3h * a3h), F3, -((a1h + a2h) * P12));
    r.v1 = fmaf(K38, D1, Ew);
    r.v2 = fmaf(K38, D2, Ew);
    r.v3 = fmaf(K38, D3, Ew);
    return r;
}

__device__ __forceinline__ void atm_tri(double s9, double a1, double m1, double x1, double a2, double m2, double x2, double a3, double m3,
                                        double x3, double& E, double& g1, double& g2, double& g3)
{
    const double u = x1 * x2 * x3, f = 1.0 / (1.0 + 6.0 * u);
    const double M = s9 * m1 * m2 * m3, Q = 0.375 / (a1 * a2 * a3);
    const double N = (a1 + a2 - a3) * (a1 - a2 + a3) * (-a1 + a2 + a3);
    E = M * f * (1.0 + Q * N);
    const double K = M * f * Q, base = E * (16.0 * f * u - 1.5);
    const double s1 = a2 + a3, d1 = a2 - a3, s2 = a1 + a3, d2 = a1 - a3, s3 = a1 + a2, d3 = a1 - a2;
    g1 = base + K * (a1 * a1 * (s1 - 2 * a1) + s1 * d1 * d1);
    g2 = base + K * (a2 * a2 * (s2 - 2 * a2) + s2 * d2 * d2);
    g3 = base + K * (a3 * a3 * (s3 - 2 * a3) + s3 * d3 * d3);
}

constexpr double E_R3 = 7.92, E_X = 12.24, E_Q = 5.97, E_F = 2.21, E_RCP = 1.51;
constexpr double E_MC = 1.01, E_XC = 1.01, E_QC = 1.01, E_FC = 1.51;

struct EB {
    double v, e;
};
__device__ __forceinline__ EB eb_in(double v, double rel) { return {v, fabs(v) * rel}; }
__device__ __forceinline__ EB eb_r(double v, double p, double u) { return {v, p + u * (fabs(v) + p)}; }
__device__ __forceinline__ EB eb_add(EB x, EB y, double u = U) { return eb_r(x.v + y.v, x.e + y.e, u); }
__device__ __forceinline__ EB eb_sub(EB x, EB y, double u = U) { return eb_r(x.v - y.v, x.e + y.e, u); }
__device__ __forceinline__ EB eb_mul(EB x, EB y, double u = U) { return eb_r(x.v * y.v, fabs(x.v) * y.e + fabs(y.v) * x.e + x.e * y.e, u); }
__device__ __forceinline__ EB eb_fma(EB x, EB y, EB z, double u = U)
{
    return eb_r(x.v * y.v + z.v, fabs(x.v) * y.e + fabs(y.v) * x.e + x.e * y.e + z.e, u);
}
__device__ __forceinline__ EB eb_x2(EB x, double c) { return {x.v * c, x.e * fabs(c)}; }
__device__ __forceinline__ double rel_of(EB x) { return x.e / fmax(fabs(x.v) - x.e, 1e-300); }
__device__ __forceinline__ EB eb_fn(double gv, EB x, double eps, double sens)
{
    const double r = sens * rel_of(x);
    return {gv, fabs(gv) * ((1 + eps * U) * (1 + r * (1 + 2 * r)) - 1)};
}

struct TriB {
    EB E, v[3];
};

struct EdgeX {
    double a, m, x, q;
};

__device__ __forceinline__ void eb_rec32(const double d[3], const EdgeX& X, EB& a, EB& m, EB& x, EB& q)
{
    const EB dx = eb_in(d[0], U), dy = eb_in(d[1], U), dz = eb_in(d[2], U);
    a = eb_fma(dz, dz, eb_fma(dy, dy, eb_mul(dx, dx)));
    a.v = X.a;
    const double ra = rel_of(a);
    m = {X.m, fabs(X.m) * ((1 + E_R3 * U) * (1 + U) * (1 + U) * (1 + 1.5 * ra * (1 + 3 * ra)) - 1)};
    const double ry = (1 + U) * (1 + ra) / (1 - ra) - 1;
    x = {X.x, fabs(X.x) * ((1 + E_X * U) * (1 + 8.0 / 3 * ry * (1 + 6 * ry)) - 1)};
    q = {X.q, fabs(X.q) * ((1 + E_Q * U) * (1 + ra * (1 + 2 * ra)) - 1)};
}

template <bool IEEE = false>
__device__ __forceinline__ TriB eb_tri32(EB a1, EB m1, EB x1, EB q1, EB a2, EB m2, EB x2, EB q2, EB a3, EB m3, EB x3, EB q3)
{
    const EB a1sq = eb_mul(a1, a1);
    const EB u6 = eb_mul(eb_mul(x1, x2), x3);
    const EB f = eb_fn(1.0 / (1.0 + u6.v), u6, IEEE ? E_RCP : E_F, u6.v / (1.0 + u6.v));
    const EB M = eb_mul(eb_mul(m1, m2), m3);
    const EB Q = eb_mul(eb_mul(q1, q2), q3);
    const EB B = eb_mul(M, f);
    const EB K = eb_mul(B, Q);
    const EB d23 = eb_sub(a2, a3), t23 = eb_add(a2, a3);
    const EB N = eb_mul(eb_mul(eb_add(a1, d23), eb_sub(a1, d23)), eb_sub(t23, a1));
    TriB r;
    r.E = eb_fma(K, N, B);
    const EB Ew = eb_mul(r.E, eb_mul(f, u6));
    const EB K38 = eb_mul(K, EB{0.375, 0});
    const EB D1 = eb_fma(eb_mul(t23, d23), d23, eb_mul(a1sq, eb_fma(EB{-2, 0}, a1, t23)));
    const EB t13 = eb_add(a1, a3), d13 = eb_sub(a1, a3);
    const EB D2 = eb_fma(eb_mul(t13, d13), d13, eb_mul(eb_mul(a2, a2), eb_fma(EB{-2, 0}, a2, t13)));
    const EB D3 = eb_x2(eb_add(D1, D2), -1);
    r.v[0] = eb_fma(K38, D1, Ew);
    r.v[1] = eb_fma(K38, D2, Ew);
    r.v[2] = eb_fma(K38, D3, Ew);
    return r;
}

__device__ __forceinline__ TriB eb_tri32c(const double a[3], const EdgeX X[3], double kr = 1, double ko = 1)
{
    const double u = ko * U;
    EB m[3], x[3], q[3], ah[3], F[3];
    const double S = a[0] + a[1] + a[2];
    for (int k = 0; k < 3; ++k) {
        m[k] = eb_in(X[k].m, kr * ((1 + E_MC * U) * (1 + 4 * U * U) - 1));
        x[k] = eb_in(X[k].x, kr * ((1 + E_XC * U) * (1 + 4 * U * U) - 1));
        q[k] = eb_in(X[k].q, kr * ((1 + E_QC * U) * (1 + 4 * U * U) - 1));
        ah[k] = eb_in(a[k], kr * U);
        const double Fv = S - 2 * a[k];
        F[k] = {Fv, ko * (3 * U * fabs(Fv) + 25 * U * U * S)};
    }
    const EB u6 = eb_mul(eb_mul(x[0], x[1], u), x[2], u);
    const EB f = eb_fn(1.0 / (1.0 + u6.v), u6, ko * E_FC, u6.v / (1.0 + u6.v));
    const EB M = eb_mul(eb_mul(m[0], m[1], u), m[2], u);
    const EB Q = eb_mul(eb_mul(q[0], q[1], u), q[2], u);
    const EB B = eb_mul(M, f, u);
    const EB K = eb_mul(B, Q, u);
    const EB P12 = eb_mul(F[0], F[1], u), P13 = eb_mul(F[0], F[2], u), P23 = eb_mul(F[1], F[2], u);
    TriB r;
    r.E = eb_fma(K, eb_mul(P12, F[2], u), B, u);
    const EB Ew = eb_mul(r.E, eb_mul(f, u6, u), u);
    const EB K38 = eb_mul(K, EB{0.375, 0}, u);
    const EB P[3] = {P23, P13, P12};
    const int j[3] = {1, 0, 0}, l[3] = {2, 2, 1};
    for (int k = 0; k < 3; ++k) {
        const EB D = eb_fma(eb_x2(eb_mul(ah[k], ah[k], u), 2), F[k], eb_x2(eb_mul(eb_add(ah[j[k]], ah[l[k]], u), P[k], u), -1), u);
        r.v[k] = eb_fma(K38, D, Ew, u);
    }
    return r;
}

}
