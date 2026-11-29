
#if CUDAD3_PREC >= 2

__device__ __forceinline__ real4 make_real4(real a, real b, real c, real d) {
    return make_double4(a, b, c, d);
}
__device__ __forceinline__ real2 make_real2(real a, real b) {
    return make_double2(a, b);
}
__device__ __forceinline__ real pack_int_real(int v) {
    return __hiloint2double(0, v);
}

#else

__device__ __forceinline__ real4 make_real4(real a, real b, real c, real d) {
    return make_float4(a, b, c, d);
}
__device__ __forceinline__ real2 make_real2(real a, real b) {
    return make_float2(a, b);
}
__device__ __forceinline__ real pack_int_real(int v) { return __int_as_float(v); }

#endif

__device__ __forceinline__ float rfma(float a, float b, float c) {
    return fmaf(a, b, c);
}
__device__ __forceinline__ double rfma(double a, double b, double c) {
    return fma(a, b, c);
}
__device__ __forceinline__ float rrsqrt(float x) {
#if CUDAD3_FASTRSQ
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return rsqrtf(x);
#endif
}
__device__ __forceinline__ double rrsqrt(double x) { return rsqrt(x); }
__device__ __forceinline__ float rrcp(float x) {
#if CUDAD3_FASTRCP == 3
    // This division fast path assumes the bounded inputs used by the kernels.
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return fmaf(y, fmaf(-x, y, 1.0f), y);
#elif CUDAD3_FASTRCP == 2
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * fmaf(-x, y, 2.0f);
#elif CUDAD3_FASTRCP
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return 1.0f / x;
#endif
}
__device__ __forceinline__ double rrcp(double x) { return 1.0 / x; }
__device__ __forceinline__ float rsqrt_(float x) { return sqrtf(x); }
__device__ __forceinline__ double rsqrt_(double x) { return sqrt(x); }
__device__ __forceinline__ float rexp(float x) { return expf(x); }
__device__ __forceinline__ double rexp(double x) { return exp(x); }
__device__ __forceinline__ int unpack_int(float w) { return __float_as_int(w); }
__device__ __forceinline__ int unpack_int(double w) { return __double2loint(w); }

template <class R, class F>
__device__ __forceinline__ void zerom_damp(R r2, R v6, R v8, R b, R s6, R s8r42, R& g,
                                           R& q, F rcp) {
    const R r_rc = rrsqrt(r2), r = r2 * r_rc;
    const R u6 = rcp(rfma(r, v6, b)), u8 = rcp(rfma(r, v8, b));
    R t6 = u6 * u6;
    t6 *= u6;
    t6 *= t6;
    t6 *= u6;
    t6 *= t6;
    R t8 = u8 * u8;
    t8 *= t8;
    t8 *= t8;
    t8 *= t8;
    const R f6 = rcp(rfma(t6, (R)6, (R)1)), f8 = rcp(rfma(t8, (R)6, (R)1));
    const R x6 = rfma(-b, u6, (R)1), x8 = rfma(-b, u8, (R)1);
    const R r2_rc = r_rc * r_rc, r6_rc = r2_rc * r2_rc * r2_rc;
    g = r6_rc * rfma((R)3 * r2_rc, s8r42 * f8, s6 * f6);
    q = (R)6 * r6_rc * r2_rc *
        rfma(r2_rc, s8r42 * f8 * rfma((R)48 * t8 * x8, f8, (R)-4),
             s6 * f6 * rfma((R)14 * t6 * x6, f6, (R)-1));
}

#if CUDAD3_PREC == 0


__device__ __forceinline__ float df_sum(float a, float b, float& e) {
    const float s = __fadd_rn(a, b), v = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
    return s;
}

__device__ __forceinline__ float df_image(int i0, int i1, int i2, float a0, float a1,
                                          float a2, float l0, float l1, float l2,
                                          float& lo) {
    const float f0 = (float)i0, f1 = (float)i1, f2 = (float)i2;
    const float p0 = __fmul_rn(f0, a0), p1 = __fmul_rn(f1, a1),
                p2 = __fmul_rn(f2, a2);
    float e0, e1;
    const float s = df_sum(df_sum(p0, p1, e0), p2, e1);
    lo = e0 + e1 + __fmaf_rn(f0, a0, -p0) + __fmaf_rn(f1, a1, -p1) +
         __fmaf_rn(f2, a2, -p2) + (f0 * l0 + f1 * l1 + f2 * l2);
    return s;
}

__device__ __forceinline__ float df_add(float xh, float th, float xl, float tl,
                                        float& lo) {
    float e;
    const float s = df_sum(xh, th, e);
    lo = e + (xl + tl);
    return s;
}

__device__ __forceinline__ float df_near(float3 h, float3 l, float rci, float rcj,
                                         float& al) {
    const float px = __fmul_rn(h.x, h.x), py = __fmul_rn(h.y, h.y),
                pz = __fmul_rn(h.z, h.z);
    float e0, e1;
    const float Rh = df_sum(df_sum(px, py, e0), pz, e1);
    const float Rl = e0 + e1 + __fmaf_rn(h.x, h.x, -px) + __fmaf_rn(h.y, h.y, -py) +
                     __fmaf_rn(h.z, h.z, -pz) +
                     2.f * (h.x * l.x + h.y * l.y + h.z * l.z);
    const float y = rsqrtf(Rh), r0 = __fmul_rn(Rh, y),
                r1 = (__fmaf_rn(-r0, r0, Rh) + Rl) * (0.5f * y);
    const float rh = __fadd_rn(r0, r1), rl = __fsub_rn(r1, __fsub_rn(rh, r0));
    float sl, nl;
    const float sh = df_sum(rci, rcj, sl), nh = df_sum(sh, -rh, nl);
    nl += sl - rl;
    const float q = __frcp_rn(rh), th = __fmul_rn(nh, q),
                tl = (__fmaf_rn(-th, rh, nh) + nl - th * rl) * q;
    al = -K1 * tl;
    return -K1 * th;
}

__device__ __forceinline__ float df_near_a(float4 xj, float4 lj, float4 xi, float4 li,
                                           float rci, float rcj, float& al) {
    float ex, ey, ez;
    const float3 h = make_float3(df_sum(xj.x, -xi.x, ex), df_sum(xj.y, -xi.y, ey),
                                 df_sum(xj.z, -xi.z, ez));
    return df_near(h,
                   make_float3(ex + (lj.x - li.x), ey + (lj.y - li.y),
                               ez + (lj.z - li.z)),
                   rci, rcj, al);
}

__device__ __forceinline__ float df_exp(float ah, float al, float& lo) {
    ah = fmaxf(ah, -80.f);
    const float k = rintf(__fmul_rn(ah, 1.44269504f));
    const float rh = __fmaf_rn(-k, 0.693145752f, ah),
                rl = __fmaf_rn(-k, 1.42860677e-6f, al);
    const float s2 = __fmul_rn(rh, rh),
                s2l = __fmaf_rn(rh, rh, -s2) + 2.f * rh * rl, r = rh + rl;
    const float c =
        r * r * r *
        (1.f / 6 +
         r * (1.f / 24 +
              r * (1.f / 120 +
                   r * (1.f / 720 +
                        r * (1.f / 5040 + r * (1.f / 40320 + r * (1.f / 362880)))))));
    float e0, e1;
    const float h1 = df_sum(df_sum(1.f, rh, e0), 0.5f * s2, e1);
    const float l1 = e0 + e1 + rl + 0.5f * s2l + c;
    const float sc = __int_as_float(((int)k + 127) << 23), eh = __fadd_rn(h1, l1);
    lo = __fsub_rn(l1, __fsub_rn(eh, h1)) * sc;
    return eh * sc;
}

__device__ __forceinline__ float df_cn(float ah, float al, float& lo) {
    float el, dl;
    const float eh = df_exp(ah, al, el), dh = df_sum(1.f, eh, dl);
    dl += el;
    const float q = __frcp_rn(dh);
    lo = (__fmaf_rn(-dh, q, 1.f) - dl * q) * q;
    return q;
}

#endif

template <class R>
__device__ __forceinline__ R fd3_steep(R rco, R r, R rcut, R& dk) {
    const R rmid = (R)0.5 * ((R)0.75 * rco + rcut);
    const R a = r > rmid ? r - rmid : (R)0, d = rcut - (r > rmid ? r : rmid),
            den = d * d + (R)1e-6;
    dk = (R)2 * a / den + (R)2 * a * a * d / (den * den);
    return (R)K1 + a * a / den;
}
template <class R>
__device__ __forceinline__ R fd3_cn(R rco, R r2, R rcut) {
    const R r_rc = rrsqrt(r2), r = r2 * r_rc;
    if (!(r < rcut)) return (R)0;
    R dk;
    const R k = fd3_steep(rco, r, rcut, dk);
    return rrcp((R)1 + rexp(-k * (rco * r_rc - (R)1)));
}
template <class R>
__device__ __forceinline__ R fd3_dcn(R rco, R r2, R r_rc, R rcut) {
    const R r = r2 * r_rc;
    if (!(r < rcut)) return (R)0;
    R dk;
    const R k = fd3_steep(rco, r, rcut, dk), u = rco * r_rc - (R)1,
            ex = rexp(-k * u);
    if (isinf(ex)) return (R)0;
    const R th = rrcp((R)1 + ex);
    return th * th * ex * (dk * u - k * rco * r_rc * r_rc);
}
