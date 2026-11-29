#pragma once
#include <cuda_runtime.h>

namespace pairp {

constexpr double U = 5.9604644775390625e-08;
constexpr float Y0 = 4.0f;
#ifndef CUDAD4_PAIR_RNEAR
#define CUDAD4_PAIR_RNEAR 20.0
#endif
constexpr double RNEAR = CUDAD4_PAIR_RNEAR;
constexpr float GB = 9.5367431640625e-07f;
constexpr int KN = 8;

constexpr double E_D = 2.0, E_R2 = 7.0;
constexpr double E_TE = 47.0, E_TG = 111.0, E_TA = 47.0, E_TS = 114.0;
constexpr double E_ERFC = 6.0, E_EX2 = 4.0;

__device__ __forceinline__ void two_sum(float a, float b, float& s, float& e)
{
    s = __fadd_rn(a, b);
    const float bb = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}

__device__ __forceinline__ void df_sub(float xh, float xl, float th, float tl, float& ah, float& al)
{
    float s, e;
    two_sum(xh, -th, s, e);
    e = __fadd_rn(e, __fsub_rn(xl, tl));
    ah = __fadd_rn(s, e);
    al = __fsub_rn(e, __fsub_rn(ah, s));
}

__device__ __forceinline__ float dcomp(float ah, float al, float xh, float xl) { return __fadd_rn(__fsub_rn(ah, xh), __fsub_rn(al, xl)); }

__device__ __forceinline__ float r2_32(float dx, float dy, float dz) { return fmaf(dz, dz, fmaf(dy, dy, dx * dx)); }

__device__ __forceinline__ void two32(float r2, float R6, float R8, float s6, float s8rr, float& e, float& gd)
{
    const float r4 = r2 * r2, r6 = r4 * r2, r8 = r4 * r4;
    const float d6 = r6 + R6, d8 = r8 + R8;
    const float q = __frcp_rn(d6 * d8);
    const float t6 = d8 * q, t8 = d6 * q;
    e = fmaf(s8rr, t8, s6 * t6);
    gd = -(s6 * (6.f * r4 * t6 * t6) + s8rr * (8.f * r6 * t8 * t8));
}

__device__ __forceinline__ float dot7f(const float* a, float4 w0, float4 w1)
{
    float s = a[0] * w0.x;
    s = fmaf(a[1], w0.y, s), s = fmaf(a[2], w0.z, s), s = fmaf(a[3], w0.w, s);
    s = fmaf(a[4], w1.x, s), s = fmaf(a[5], w1.y, s), s = fmaf(a[6], w1.z, s);
    return s;
}

struct Two {
    float E, g[3], dcn, dq, s[6];
};
__device__ __forceinline__ Two two_far(float dx, float dy, float dz, float r2, float4 pt, const float* vi, int vs, float4 w0, float4 w1)
{
    float e, gd;
    two32(r2, pt.x, pt.y, pt.w, pt.z, e, gd);
    const float c6 = dot7f(vi, w0, w1), dcn = dot7f(vi + vs, w0, w1), dq = dot7f(vi + 2 * vs, w0, w1);
    const float f = -c6 * gd;
    Two o;
    o.E = -0.5f * c6 * e;
    o.g[0] = f * dx, o.g[1] = f * dy, o.g[2] = f * dz;
    o.dcn = -dcn * e, o.dq = -dq * e;
    o.s[0] = 0.5f * o.g[0] * dx, o.s[1] = 0.5f * o.g[0] * dy, o.s[2] = 0.5f * o.g[0] * dz;
    o.s[3] = 0.5f * o.g[1] * dy, o.s[4] = 0.5f * o.g[1] * dz, o.s[5] = 0.5f * o.g[2] * dz;
    return o;
}

__device__ __forceinline__ float cn_y(float r, float kr) { return fmaf(r, kr, -7.5f); }

__device__ __forceinline__ float cn_far(float y) { return 0.5f * erfcf(y); }
__device__ __forceinline__ float cng_far(float r, float y, float4 pc, float2 Di, float2 Dj, bool q25)
{
    const float dc = -pc.z * __expf(-(y * y));
    float coef = dc * (pc.y * (Di.x + Dj.x));
    if (q25) coef = fmaf(dc, Di.y + Dj.y, coef);
    return __fdiv_rn(coef, r);
}

__host__ __device__ inline double cn_dy(double y) { return (6.5 * y + 41.25) * U; }
__host__ __device__ inline double eps_cnf(double y) { return 1.01 * (E_ERFC * U + (y + sqrt(y * y + 2.0)) * cn_dy(y)); }
__host__ __device__ inline double eps_cng(double y) { return 1.01 * (2.0 * y * cn_dy(y) + (3.0 * y * y + E_EX2 + 17.0) * U); }

}
