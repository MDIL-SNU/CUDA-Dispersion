
#if CPN3_PROF
__device__ unsigned long long g_cpprof[4];
#endif

__device__ __forceinline__ float cp_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return fmaf(y, fmaf(-x, y, 1.0f), y);
}
__device__ __forceinline__ void cp_flush(unsigned long long* p, float v) {
    atomicAdd(p, (unsigned long long)__float2ll_rn(v * CP_FIXF));
}

struct CPA {
    const int* nwork;
    const int4* work;
    const int4* sc;
    const unsigned long long* list;
    const float4* jr;
    const float4* ir;
    const float2* r4;
    unsigned long long* acc;
    int rank, nranks;
    const int* fbflag;
    const float* c6fb;
    float3 a0, a1, a2;
    float rthr, s6, A6;
    float p0, p1, p2, B8;
    int np, nt;
    float q8;
};

// The volatile shared load must follow the tile fill.
__device__ __forceinline__ float4 cp_lds4(unsigned a) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"(a)
                 : "memory");
    return v;
}
__device__ __forceinline__ float cp_lds1(unsigned a) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");
    return v;
}
struct CPI {
    float4 A, B, C, D;
    float2 tp;
};
template <bool ONE, bool FB, int M = 0>
__device__ __forceinline__ CPI cp_ldi(const float4* __restrict__ sI, unsigned sa,
                                      const float2* __restrict__ sR4, int si) {
    CPI I;
#if CPN3_ABL == 3
    si &= 7;
#endif
    if (M == 2) {
        const float4* p = sI + (si & ~7) * 4;
        I.A = __ldg(p);
        I.B = __ldg(p + 1);
        I.C = __ldg(p + 2);
        I.D = __ldg(p + 3);
    } else {
#if CPN3_ASM
        const unsigned ac = sa + (unsigned)((si & ~7) * 16);
        I.A = cp_lds4(ac);
        I.B = cp_lds4(ac + 64 * 16);
        I.C = cp_lds4(ac + 128 * 16);
        if (ONE) {
            I.D.x = cp_lds1(ac + 192 * 16);
            I.D.y = I.D.z = I.D.w = 0.f;
        } else
            I.D = cp_lds4(ac + 192 * 16);
#else
        I.A = sI[si];
        I.B = sI[64 + si];
        I.C = sI[128 + si];
        I.D = sI[192 + si];
#endif
    }
    if (FB)
        I.tp = sR4[si];
    else
        I.tp = make_float2(0.f, 0.f);
    return I;
}
template <int DAMP, bool ONE, bool FB, bool DIAG>
__device__ __forceinline__ void cp_math(
    const CPA& k, const CPI& I, const float* __restrict__ sfb, bool excl, float xj,
    float yj, float zj, const float (&wj)[MAXC], const float (&qj)[MAXC], float tlj,
    int fbj, float (&ai)[5], float (&aj)[5], float (&v)[6]) {
    const float4 A = I.A, B = I.B, C = I.C, D = I.D;
    float dx = xj - A.x, dy = yj - A.y, dz = zj - A.z;
    float r2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
    bool in = r2 <= k.rthr;
    if (DIAG) in = in && !excl;
#if CPN3_SKIP
    if (!__any_sync(0xffffffffu, in)) return;
#endif
    float C6 = DAMP == 2 ? (ONE ? k.p1 : D.z)
                         : fmaf(B.w, wj[4],
                                fmaf(B.z, wj[3],
                                     fmaf(B.y, wj[2], fmaf(B.x, wj[1], A.w * wj[0]))));
    float dCi =
        fmaf(D.x, wj[4],
             fmaf(C.w, wj[3], fmaf(C.z, wj[2], fmaf(C.y, wj[1], C.x * wj[0]))));
    float dCj =
        fmaf(B.w, qj[4],
             fmaf(B.z, qj[3], fmaf(B.y, qj[2], fmaf(B.x, qj[1], A.w * qj[0]))));
    if (FB) {
        bool ok = I.tp.x + tlj > (float)FALLBACK_LOG;
        float c6f = sfb[__float_as_int(I.tp.y) + fbj];
        C6 = ok ? C6 : c6f;
        dCi = ok ? dCi : 0.f;
        dCj = ok ? dCj : 0.f;
    }
    r2 = in ? r2 : 1.0f;
    const float p0 = ONE ? k.p0 : D.y, p1 = ONE ? k.p1 : D.z,
                p2 = ONE ? k.p2 : D.w, B8 = ONE ? k.B8 : 8.f * D.w;
    float g, qf;
    if (DAMP == 1) {
        float r4 = r2 * r2, r6 = r4 * r2, r8 = r4 * r4;
        float d6 = r6 + p0, d8 = r8 + p1;
        float rc = cp_rcp(d6 * d8);
        float t6 = d8 * rc, t8 = d6 * rc;
        g = fmaf(p2, t8, k.s6 * t6);
        qf = fmaf((k.A6 * r4) * t6, t6, ((B8 * r6) * t8) * t8);
    } else if (DAMP == 0) {
        const float rr = rsqrtf(r2), u6 = p0 * rr, u8 = p1 * rr;
        float t6 = u6 * u6;
        t6 *= u6;
        t6 *= t6;
        t6 *= u6;
        t6 *= t6;
        float t8 = u8 * u8;
        t8 *= t8;
        t8 *= t8;
        t8 *= t8;
        const float f6 = cp_rcp(fmaf(t6, 6.f, 1.f)), f8 = cp_rcp(fmaf(t8, 6.f, 1.f));
        const float r2i = rr * rr, r6i = r2i * r2i * r2i;
        g = r6i * fmaf(3.f * r2i, p2 * f8, k.s6 * f6);
        qf = -6.f * (r6i * r2i) *
             fmaf(r2i, p2 * f8 * fmaf(48.f * t8, f8, -4.f),
                  k.s6 * f6 * fmaf(14.f * t6, f6, -1.f));
    } else if (DAMP == 3) {
        zerom_damp(r2, p0, k.q8 * p0, p1, k.s6, p2, g, qf,
                   [](float x) { return cp_rcp(x); });
        qf = -qf;
    } else {
        const float rr = rsqrtf(r2), r = r2 * rr, e = expf(fmaf(-r, p0, p2)),
                    fd = cp_rcp(1.f + e), r2i = rr * rr;
        g = k.s6 * fd * (r2i * r2i * r2i);
        qf = g * r2i * fmaf(-p0 * r, e * fd, 6.f);
    }
    C6 = in ? C6 : 0.f;
    g = in ? g : 0.f;
    float ep = C6 * g, h = C6 * qf;
    ai[0] = fmaf(h, dx, ai[0]);
    ai[1] = fmaf(h, dy, ai[1]);
    ai[2] = fmaf(h, dz, ai[2]);
    aj[0] = fmaf(-h, dx, aj[0]);
    aj[1] = fmaf(-h, dy, aj[1]);
    aj[2] = fmaf(-h, dz, aj[2]);
    if (DAMP != 2) {
        ai[3] = fmaf(g, dCi, ai[3]);
        aj[3] = fmaf(g, dCj, aj[3]);
    }
    ai[4] += ep;
    aj[4] += ep;
#if CPN3_VIR
    float hx = h * dx, hy = h * dy, hz = h * dz;
    v[0] = fmaf(hx, dx, v[0]);
    v[1] = fmaf(hy, dy, v[1]);
    v[2] = fmaf(hz, dz, v[2]);
    v[3] = fmaf(hx, dy, v[3]);
    v[4] = fmaf(hx, dz, v[4]);
    v[5] = fmaf(hy, dz, v[5]);
#endif
#if CPN3_PROF
    if (in) atomicAdd(&g_cpprof[2], 1ull);
#endif
}
template <int DAMP, bool ONE, bool FB, bool DIAG, int M>
__device__ __forceinline__ void cp_pair(
    const CPA& k, const float4* __restrict__ sI, unsigned sa,
    const float2* __restrict__ sR4, const float* __restrict__ sfb, int si, bool excl,
    float xj, float yj, float zj, const float (&wj)[MAXC], const float (&qj)[MAXC],
    float tlj, int fbj, float (&ai)[5], float (&aj)[5], float (&v)[6]) {
    const CPI I = cp_ldi<ONE, FB, M>(sI, sa, sR4, si);
    cp_math<DAMP, ONE, FB, DIAG>(k, I, sfb, excl, xj, yj, zj, wj, qj, tlj, fbj, ai, aj,
                                 v);
}

struct CPJ {
    float x, y, z, tl;
    float w[MAXC], q[MAXC];
    int fb, sp;
};
__device__ __forceinline__ CPJ cp_ldj(const CPA& k, int js, float Tx, float Ty,
                                      float Tz) {
    const size_t np = k.np;
    const float4 q0 = k.jr[js], q1 = k.jr[np + js], q2 = k.jr[2 * np + js],
                 q3 = k.jr[3 * np + js];
    CPJ j;
    j.x = q0.x + Tx;
    j.y = q0.y + Ty;
    j.z = q0.z + Tz;
    const int pj = __float_as_int(q0.w);
    j.w[0] = q1.x;
    j.w[1] = q1.y;
    j.w[2] = q1.z;
    j.w[3] = q1.w;
    j.w[4] = q2.x;
    j.q[0] = q2.y;
    j.q[1] = q2.z;
    j.q[2] = q2.w;
    j.q[3] = q3.x;
    j.q[4] = q3.y;
    j.tl = q3.z;
    j.fb = (pj >> 4) * 25 + (pj & 15);
    j.sp = pj >> 4;
    return j;
}
__device__ __forceinline__ void cp_jflush(const CPA& k, float (&aj)[5], int il,
                                          size_t js, float Tx, float Ty, float Tz,
                                          float (&v)[6]) {
#pragma unroll
    for (int u = 0; u < 5; ++u) {
        if (CPN3_ABL == 2) continue;
        aj[u] += __shfl_xor_sync(0xffffffffu, aj[u], 4);
        aj[u] += __shfl_xor_sync(0xffffffffu, aj[u], 8);
        aj[u] += __shfl_xor_sync(0xffffffffu, aj[u], 16);
    }
#if !CPN3_VIR
    if (il == 0) {
        v[0] -= Tx * aj[0];
        v[1] -= Ty * aj[1];
        v[2] -= Tz * aj[2];
        v[3] -= Ty * aj[0];
        v[4] -= Tz * aj[0];
        v[5] -= Tz * aj[1];
    }
#endif
    if (il < 5 && (CPN3_ABL != 1 || aj[0] == 1.2345f)) {
        float t = aj[4];
        asm("{ .reg .pred p; setp.eq.u32 p, %1, 3; selp.f32 %0, %2, %0, p; }"
            : "+f"(t)
            : "r"(il), "f"(aj[3]));
        asm("{ .reg .pred p; setp.eq.u32 p, %1, 2; selp.f32 %0, %2, %0, p; }"
            : "+f"(t)
            : "r"(il), "f"(aj[2]));
        asm("{ .reg .pred p; setp.eq.u32 p, %1, 1; selp.f32 %0, %2, %0, p; }"
            : "+f"(t)
            : "r"(il), "f"(aj[1]));
        asm("{ .reg .pred p; setp.eq.u32 p, %1, 0; selp.f32 %0, %2, %0, p; }"
            : "+f"(t)
            : "r"(il), "f"(aj[0]));
        cp_flush(&k.acc[(size_t)il * k.np + js], t);
    }
}

template <int DAMP, bool ONE, bool FB, int M>
__device__ __forceinline__ void cp_run(const CPA& k, float4* sm) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, il = lane >> 2,
              jj = lane & 3;
    const int np = k.np, nt = k.nt, nt1 = nt + 1;
    const int nrec = M == 2 ? 320 : max(nt * 256, 320);
    float2* sR4 = (float2*)(sm + nrec);
    float* sfb = (float*)(sR4 + 64);
    float* svir = sfb + (FB && M == 0 ? nt1 * nt1 * 25 : 0);
    if (FB && M == 0)
        for (int q = threadIdx.x; q < nt1 * nt1 * 25; q += CPTPB) sfb[q] = k.c6fb[q];
    if (M != 0) sfb = (float*)k.c6fb;
    const int nw = *k.nwork;
    int* const next = (int*)&k.work[0].w;
    __shared__ int wk_s;
    if (threadIdx.x == 0) wk_s = nw > 0 ? k.rank + k.nranks * atomicAdd(next, 1) : 0;
    for (;;) {
        __syncthreads();
        const int wk = wk_s;
        if (wk >= nw) break;
        const int4 w = k.work[wk];
        const int4 S = k.sc[w.x];
        const int s0 = S.x * CPN, ns = S.y * CPN;
        for (int q = threadIdx.x; q < (M == 2 ? 0 : nt * 4 * ns); q += CPTPB) {
            int t = q / (4 * ns), rem = q - t * 4 * ns, rr = rem / ns,
                sl = rem - rr * ns;
            sm[(t * 4 + rr) * 64 + sl] = k.ir[(size_t)(t * 4 + rr) * np + s0 + sl];
        }
        if (FB)
            for (int q = threadIdx.x; q < ns; q += CPTPB) sR4[q] = k.r4[s0 + q];
        __syncthreads();
        float ai[CPSC][5];
#pragma unroll
        for (int c = 0; c < CPSC; ++c) {
            ai[c][0] = 0.f;
            ai[c][1] = 0.f;
            ai[c][2] = 0.f;
            ai[c][3] = 0.f;
            ai[c][4] = 0.f;
        }
        float v[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int e = w.y + warp; e < w.z; e += 4) {
            const unsigned long long en = k.list[e];
#if CPN3_HM
            const int JE = (int)(en & 0xFFFFFFull);
            const unsigned hm0 = (unsigned)((en >> 24) & 255u),
                           hm1 = (unsigned)((en >> 32) & 255u);
#else
            const int JE = (int)(en & 0xFFFFFFFull);
#endif
            const int J = CPN3_JH ? JE >> 1 : JE;
#if CPN3_HM
            const unsigned imask = hm0 | hm1;
            const int i0 = (int)((en >> 40) & 63u) - 32,
                      i1 = (int)((en >> 46) & 63u) - 32,
                      i2 = (int)((en >> 52) & 63u) - 32;
            const bool diag = (en >> 58) & 1ull;
#else
            const unsigned imask = (unsigned)((en >> 28) & 255u);
            const int i0 = (int)((en >> 36) & 255u) - 128,
                      i1 = (int)((en >> 44) & 255u) - 128,
                      i2 = (int)((en >> 52) & 255u) - 128;
            const bool diag = (en >> 60) & 1ull;
#endif
            const float Tx = i0 * k.a0.x + i1 * k.a1.x + i2 * k.a2.x;
            const float Ty = i0 * k.a0.y + i1 * k.a1.y + i2 * k.a2.y;
            const float Tz = i0 * k.a0.z + i1 * k.a1.z + i2 * k.a2.z;
            const int dc = J - S.x;
#if CPN3_JPT == 2
            {
                const int js0 = J * CPN + jj, js1 = js0 + 4;
                const CPJ j0 = cp_ldj(k, js0, Tx, Ty, Tz),
                          j1 = cp_ldj(k, js1, Tx, Ty, Tz);
                const float4* sI =
                    M == 2 ? k.ir + ((size_t)(j0.sp - 1) * np + s0 + il) * 4
                           : sm + (ONE ? 0 : (j0.sp - 1) * 256);
                const float4* sI1 =
                    M == 2 ? k.ir + ((size_t)(j1.sp - 1) * np + s0 + il) * 4
                           : sm + (ONE ? 0 : (j1.sp - 1) * 256);
                unsigned sa = 0, sa1 = 0;
                if (M != 2) {
                    sa = (unsigned)__cvta_generic_to_shared(sI + il);
                    sa1 = (unsigned)__cvta_generic_to_shared(sI1 + il);
                    asm("" : "+r"(sa));
                    asm("" : "+r"(sa1));
                }
                float aj0[5] = {0.f, 0.f, 0.f, 0.f, 0.f},
                      aj1[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
                if (!diag) {
#pragma unroll
                    for (int c = 0; c < CPSC; ++c)
                        if (imask & (1u << c)) {
#if CPN3_HM
                            if (!FB && !((hm0 & hm1) & (1u << c))) {
                                if (hm0 & (1u << c)) {
                                    const CPI I0 = cp_ldi<ONE, FB, M>(
                                        sI, sa, sR4, c * CPN + il);
                                    cp_math<DAMP, ONE, FB, false>(
                                        k, I0, sfb, false, j0.x, j0.y, j0.z, j0.w,
                                        j0.q, j0.tl, j0.fb, ai[c], aj0, v);
                                } else {
                                    const CPI I1 = cp_ldi<ONE, FB, M>(
                                        sI1, sa1, sR4, c * CPN + il);
                                    cp_math<DAMP, ONE, FB, false>(
                                        k, I1, sfb, false, j1.x, j1.y, j1.z, j1.w,
                                        j1.q, j1.tl, j1.fb, ai[c], aj1, v);
                                }
                                continue;
                            }
#endif
                            const CPI I0 =
                                cp_ldi<ONE, FB, M>(sI, sa, sR4, c * CPN + il);
                            cp_math<DAMP, ONE, FB, false>(k, I0, sfb, false, j0.x, j0.y,
                                                    j0.z, j0.w, j0.q, j0.tl, j0.fb,
                                                    ai[c], aj0, v);
                            const CPI I1 =
                                ONE ? I0
                                    : cp_ldi<ONE, FB, M>(sI1, sa1, sR4,
                                                         c * CPN + il);
                            cp_math<DAMP, ONE, FB, false>(k, I1, sfb, false, j1.x, j1.y,
                                                    j1.z, j1.w, j1.q, j1.tl, j1.fb,
                                                    ai[c], aj1, v);
                        }
                } else {
#pragma unroll
                    for (int c = 0; c < CPSC; ++c)
                        if (imask & (1u << c)) {
                            const CPI I0 =
                                cp_ldi<ONE, FB, M>(sI, sa, sR4, c * CPN + il);
                            cp_math<DAMP, ONE, FB, true>(k, I0, sfb, c == dc && jj <= il,
                                                   j0.x, j0.y, j0.z, j0.w, j0.q,
                                                   j0.tl, j0.fb, ai[c], aj0, v);
                            const CPI I1 =
                                ONE ? I0
                                    : cp_ldi<ONE, FB, M>(sI1, sa1, sR4,
                                                         c * CPN + il);
                            cp_math<DAMP, ONE, FB, true>(
                                k, I1, sfb, c == dc && jj + 4 <= il, j1.x, j1.y,
                                j1.z, j1.w, j1.q, j1.tl, j1.fb, ai[c], aj1, v);
                        }
                }
#if CPN3_PROF
                if (lane == 0) {
                    atomicAdd(&g_cpprof[0], 1ull);
                    atomicAdd(&g_cpprof[1], 64ull * __popc(imask));
                }
#endif
                cp_jflush(k, aj0, il, js0, Tx, Ty, Tz, v);
                cp_jflush(k, aj1, il, js1, Tx, Ty, Tz, v);
            }
#else
#pragma unroll 1
            for (int pass = 0; pass < (CPN3_JH ? 1 : 2); ++pass) {
                const int jl = jj + 4 * (CPN3_JH ? (JE & 1) : pass),
                          js = J * CPN + jl;
                const float4 q0 = k.jr[js], q1 = k.jr[(size_t)np + js],
                             q2 = k.jr[2 * (size_t)np + js],
                             q3 = k.jr[3 * (size_t)np + js];
                const float xj = q0.x + Tx, yj = q0.y + Ty, zj = q0.z + Tz;
                const int pj = __float_as_int(q0.w);
                const float wj[MAXC] = {q1.x, q1.y, q1.z, q1.w, q2.x};
                const float qj[MAXC] = {q2.y, q2.z, q2.w, q3.x, q3.y};
                const float tlj = q3.z;
                const int fbj = (pj >> 4) * 25 + (pj & 15);
                const float4* sI =
                    M == 2 ? k.ir + ((size_t)((pj >> 4) - 1) * np + s0 + il) * 4
                           : sm + (ONE ? 0 : ((pj >> 4) - 1) * 256);
                unsigned sa =
                    M == 2 ? 0u : (unsigned)__cvta_generic_to_shared(sI + il);
                asm("" : "+r"(sa));
                float aj[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
                if (!diag) {
#pragma unroll
                    for (int c = 0; c < CPSC; ++c)
                        if (CPN3_UBR ? __all_sync(0xffffffffu, (imask >> c) & 1u)
                                     : (imask & (1u << c)))
                            cp_pair<DAMP, ONE, FB, false, M>(
                                k, sI, sa, sR4, sfb, c * CPN + il, false, xj, yj,
                                zj, wj, qj, tlj, fbj, ai[c], aj, v);
                } else {
#pragma unroll
                    for (int c = 0; c < CPSC; ++c)
                        if (CPN3_UBR ? __all_sync(0xffffffffu, (imask >> c) & 1u)
                                     : (imask & (1u << c)))
                            cp_pair<DAMP, ONE, FB, true, M>(
                                k, sI, sa, sR4, sfb, c * CPN + il,
                                c == dc && jl <= il, xj, yj, zj, wj, qj, tlj, fbj,
                                ai[c], aj, v);
                }
#if CPN3_PROF
                if (lane == 0) {
                    atomicAdd(&g_cpprof[0], 1ull);
                    atomicAdd(&g_cpprof[1], 32ull * __popc(imask));
                }
#endif
#if CPN3_RS
                {
                    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
                    float s0 = b4 ? aj[0] : aj[4], s1 = b4 ? aj[1] : 0.f,
                          s2 = b4 ? aj[2] : 0.f, s3 = b4 ? aj[3] : 0.f;
                    float k0 =
                        (b4 ? aj[4] : aj[0]) + __shfl_xor_sync(0xffffffffu, s0, 16);
                    float k1 =
                        (b4 ? 0.f : aj[1]) + __shfl_xor_sync(0xffffffffu, s1, 16);
                    float k2 =
                        (b4 ? 0.f : aj[2]) + __shfl_xor_sync(0xffffffffu, s2, 16);
                    float k3 =
                        (b4 ? 0.f : aj[3]) + __shfl_xor_sync(0xffffffffu, s3, 16);
                    float t0 = b3 ? k0 : k2, t1 = b3 ? k1 : k3;
                    float m0 = (b3 ? k2 : k0) + __shfl_xor_sync(0xffffffffu, t0, 8);
                    float m1 = (b3 ? k3 : k1) + __shfl_xor_sync(0xffffffffu, t1, 8);
                    float t = (b2 ? m0 : m1);
                    float r = (b2 ? m1 : m0) + __shfl_xor_sync(0xffffffffu, t, 4);
#if !CPN3_VIR
                    if (il == 0) {
                        v[0] -= Tx * r;
                        v[3] -= Ty * r;
                        v[4] -= Tz * r;
                    } else if (il == 1) {
                        v[1] -= Ty * r;
                        v[5] -= Tz * r;
                    } else if (il == 2) {
                        v[2] -= Tz * r;
                    }
#endif
                    if (il < 5 && (CPN3_ABL != 1 || r == 1.2345f))
                        cp_flush(&k.acc[(size_t)il * np + js], r);
                }
#else
#pragma unroll
                for (int u = 0; u < 5; ++u) {
                    if (CPN3_ABL == 2) continue;
                    aj[u] += __shfl_xor_sync(0xffffffffu, aj[u], 4);
                    aj[u] += __shfl_xor_sync(0xffffffffu, aj[u], 8);
                    aj[u] += __shfl_xor_sync(0xffffffffu, aj[u], 16);
                }
#if !CPN3_VIR
                if (il == 0) {
                    v[0] -= Tx * aj[0];
                    v[1] -= Ty * aj[1];
                    v[2] -= Tz * aj[2];
                    v[3] -= Ty * aj[0];
                    v[4] -= Tz * aj[0];
                    v[5] -= Tz * aj[1];
                }
#endif
                if (il < 5 && (CPN3_ABL != 1 || aj[0] == 1.2345f)) {
                    float t = aj[4];
                    asm("{ .reg .pred p; setp.eq.u32 p, %1, 3; selp.f32 %0, %2, %0, "
                        "p; }"
                        : "+f"(t)
                        : "r"(il), "f"(aj[3]));
                    asm("{ .reg .pred p; setp.eq.u32 p, %1, 2; selp.f32 %0, %2, %0, "
                        "p; }"
                        : "+f"(t)
                        : "r"(il), "f"(aj[2]));
                    asm("{ .reg .pred p; setp.eq.u32 p, %1, 1; selp.f32 %0, %2, %0, "
                        "p; }"
                        : "+f"(t)
                        : "r"(il), "f"(aj[1]));
                    asm("{ .reg .pred p; setp.eq.u32 p, %1, 0; selp.f32 %0, %2, %0, "
                        "p; }"
                        : "+f"(t)
                        : "r"(il), "f"(aj[0]));
                    cp_flush(&k.acc[(size_t)il * np + js], t);
                }
#endif
            }
#endif
        }
#pragma unroll
        for (int c = 0; c < CPSC; ++c)
#pragma unroll
            for (int u = 0; u < 5; ++u) {
                ai[c][u] += __shfl_xor_sync(0xffffffffu, ai[c][u], 1);
                ai[c][u] += __shfl_xor_sync(0xffffffffu, ai[c][u], 2);
            }
#pragma unroll
        for (int u = 0; u < 6; ++u)
            for (int o = 16; o > 0; o >>= 1)
                v[u] += __shfl_xor_sync(0xffffffffu, v[u], o);
        __syncthreads();
        float* sred = (float*)sm;
        if (jj == 0) {
#pragma unroll
            for (int c = 0; c < CPSC; ++c)
#pragma unroll
                for (int u = 0; u < 5; ++u)
                    sred[(warp * 5 + u) * 64 + c * CPN + il] = ai[c][u];
        }
        if (lane == 0)
            for (int u = 0; u < 6; ++u) svir[warp * 6 + u] = v[u];
        __syncthreads();
        for (int q = threadIdx.x; q < 5 * ns; q += CPTPB) {
            int u = q / ns, sl = q - u * ns;
            float t = sred[(0 * 5 + u) * 64 + sl] + sred[(1 * 5 + u) * 64 + sl] +
                      sred[(2 * 5 + u) * 64 + sl] + sred[(3 * 5 + u) * 64 + sl];
            if (CPN3_ABL != 4 || t == 1.2345f)
                cp_flush(&k.acc[(size_t)u * np + s0 + sl], t);
        }
        if (threadIdx.x < 6) {
            double t = (double)svir[threadIdx.x] + (double)svir[6 + threadIdx.x] +
                       (double)svir[12 + threadIdx.x] +
                       (double)svir[18 + threadIdx.x];
            cp_vadd(k.acc + (size_t)5 * np, threadIdx.x, -t);
        }
#if CPN3_PROF
        if (threadIdx.x == 0) atomicAdd(&g_cpprof[3], 1ull);
#endif
        if (threadIdx.x == 0) wk_s = k.rank + k.nranks * atomicAdd(next, 1);
    }
}

template <int DAMP, bool ONE, int M>
__global__ void __launch_bounds__(CPTPB, CPN3_MINB) k_cpair(CPA k) {
    extern __shared__ float4 cpsm[];
    if (DAMP != 2 && !CUDAD3_NOFALLBACK && *k.fbflag)
        cp_run<DAMP, ONE, true, M>(k, cpsm);
    else
        cp_run<DAMP, ONE, false, M>(k, cpsm);
}
