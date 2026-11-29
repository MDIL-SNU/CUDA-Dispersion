
#if CUDAD3_PREC == 0

constexpr int N3_WPB = 4;
constexpr float N3_SCN = 1099511627776.0f;
constexpr float N3_SF = 70368744177664.0f;
constexpr float N3_SV = 1099511627776.0f;
constexpr int N3_FLUSH = 16;

#if CUDAD3_N3_PROF
__device__ unsigned long long g_n3prof[8];
#define N3P(k, v) \
    if ((threadIdx.x & 31) == 0) atomicAdd(&g_n3prof[k], (unsigned long long)(v))
#else
#define N3P(k, v)
#endif

struct N3Par {
    float R2;
    float box2;
    float sp0, sp1, sp2;
    int ortho;
    int S;
};

__device__ __forceinline__ unsigned long long n3_fix(float v, float scale) {
    return (unsigned long long)__float2ll_rn(v * scale);
}
__device__ __forceinline__ float n3_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return fmaf(y, fmaf(-x, y, 1.0f), y);
}
__device__ __forceinline__ float n3_rsq(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

struct N3Item {
    int pmin, pend;
    int a0, b0, c1, c2;
    int lo0, lo1, lo2, W0, W1;
    int kb, ke;
};

__device__ __forceinline__ void n3_wrap(int u, int n, int per, int& w, int& i) {
    if (per) {
        i = u >= 0 ? u / n : -((-u - 1) / n + 1);
        w = u - i * n;
    } else {
        i = 0;
        w = u;
    }
}

__device__ __forceinline__ void n3_item(const Geom& g, const N3Par& np, int it,
                                        const int2* __restrict__ grp,
                                        const unsigned long long* __restrict__ skey,
                                        N3Item& I) {
    int gi = it / np.S, s = it - gi * np.S;
    int2 gr = grp[gi];
    I.pmin = gr.x;
    I.pend = gr.y;
    int cA = (int)(skey[gr.x] >> 32), cB = (int)(skey[gr.y - 1] >> 32);
    I.a0 = cA % g.n0;
    I.b0 = cB % g.n0;
    I.c1 = (cA / g.n0) % g.n1;
    I.c2 = cA / (g.n0 * g.n1);
    int lo0 = I.a0 - g.m0, hi0 = I.b0 + g.m0, lo1 = I.c1 - g.m1, hi1 = I.c1 + g.m1,
        lo2 = I.c2 - g.m2, hi2 = I.c2 + g.m2;
    if (!g.p0) {
        lo0 = max(lo0, 0);
        hi0 = min(hi0, g.n0 - 1);
    }
    if (!g.p1) {
        lo1 = max(lo1, 0);
        hi1 = min(hi1, g.n1 - 1);
    }
    if (!g.p2) {
        lo2 = max(lo2, 0);
        hi2 = min(hi2, g.n2 - 1);
    }
    I.lo0 = lo0;
    I.lo1 = lo1;
    I.lo2 = lo2;
    I.W0 = hi0 - lo0 + 1;
    I.W1 = hi1 - lo1 + 1;
    int nc = I.W0 * I.W1 * (hi2 - lo2 + 1);
    I.kb = (int)((long long)nc * s / np.S);
    I.ke = (int)((long long)nc * (s + 1) / np.S);
}

struct N3Cell {
    int qs, nt;
    float tx, ty, tz, lx, ly, lz;
};

__device__ __forceinline__ bool n3_cand(const Geom& g, const N3Par& np,
                                        const N3Item& I, int k,
                                        const int* __restrict__ cstart,
                                        const int* __restrict__ cend, N3Cell& C) {
    int t = k / I.W0, u0 = I.lo0 + (k - t * I.W0), u1 = I.lo1 + t % I.W1,
        u2 = I.lo2 + t / I.W1;
    int k0 = u0 < I.a0 ? I.a0 - u0 : (u0 > I.b0 ? u0 - I.b0 : 0),
        k1 = abs(u1 - I.c1), k2 = abs(u2 - I.c2);
    float g0 = (float)max(k0 - 1, 0) * np.sp0, g1 = (float)max(k1 - 1, 0) * np.sp1,
          g2 = (float)max(k2 - 1, 0) * np.sp2;
    float dm = np.ortho ? g0 * g0 + g1 * g1 + g2 * g2
                        : fmaxf(g0 * g0, fmaxf(g1 * g1, g2 * g2));
    if (dm > np.R2) return false;
    int w0, w1, w2, i0, i1, i2;
    n3_wrap(u0, g.n0, g.p0, w0, i0);
    n3_wrap(u1, g.n1, g.p1, w1, i1);
    n3_wrap(u2, g.n2, g.p2, w2, i2);
    int cc = cell_of(g, w0, w1, w2);
    int qs = cstart[cc], qe = cend[cc];
    bool tpos = i2 > 0 || (i2 == 0 && (i1 > 0 || (i1 == 0 && i0 > 0)));
    if (qe - 1 < I.pmin || (qe - 1 == I.pmin && !tpos)) return false;
    qs = max(qs, I.pmin);
    C.qs = qs;
    C.nt = 2 * (qe - qs) + (tpos ? 1 : 0);
    C.tx = df_image(i0, i1, i2, g.a0.x, g.a1.x, g.a2.x, g.l0.x, g.l1.x, g.l2.x, C.lx);
    C.ty = df_image(i0, i1, i2, g.a0.y, g.a1.y, g.a2.y, g.l0.y, g.l1.y, g.l2.y, C.ly);
    C.tz = df_image(i0, i1, i2, g.a0.z, g.a1.z, g.a2.z, g.l0.z, g.l1.z, g.l2.z, C.lz);
    return true;
}

__device__ __forceinline__ void n3_box(float4 xi, float3& lo, float3& hi) {
    lo = make_float3(xi.x, xi.y, xi.z);
    hi = lo;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        lo.x = fminf(lo.x, __shfl_xor_sync(0xffffffffu, lo.x, o));
        hi.x = fmaxf(hi.x, __shfl_xor_sync(0xffffffffu, hi.x, o));
        lo.y = fminf(lo.y, __shfl_xor_sync(0xffffffffu, lo.y, o));
        hi.y = fmaxf(hi.y, __shfl_xor_sync(0xffffffffu, hi.y, o));
        lo.z = fminf(lo.z, __shfl_xor_sync(0xffffffffu, lo.z, o));
        hi.z = fmaxf(hi.z, __shfl_xor_sync(0xffffffffu, hi.z, o));
    }
}

__device__ __forceinline__ bool n3_inbox(float4 xj, float3 lo, float3 hi,
                                         float box2) {
    float dx = fmaxf(fmaxf(lo.x - xj.x, xj.x - hi.x), 0.f);
    float dy = fmaxf(fmaxf(lo.y - xj.y, xj.y - hi.y), 0.f);
    float dz = fmaxf(fmaxf(lo.z - xj.z, xj.z - hi.z), 0.f);
    return dx * dx + dy * dy + dz * dz <= box2;
}

__device__ __forceinline__ int n3_next(int* counter) {
    int it = 0;
    if ((threadIdx.x & 31) == 0) it = atomicAdd(counter, 1);
    return __shfl_sync(0xffffffffu, it, 0);
}

__device__ __forceinline__ float n3_expk(float t) {
#if CUDAD3_N3_EXP
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;"
        : "=f"(r)
        : "f"(t * (-K1 * 1.4426950408889634f)));
    return r;
#else
    return expf(-K1 * t);
#endif
}

__device__ __forceinline__ float n3_rs4(float a0, float a1, float a2, float a3,
                                        int lane) {
    const bool h4 = lane & 16, h3 = lane & 8;
    float k0 = h4 ? a2 : a0, k1 = h4 ? a3 : a1, s0 = h4 ? a0 : a2, s1 = h4 ? a1 : a3;
    k0 += __shfl_xor_sync(0xffffffffu, s0, 16);
    k1 += __shfl_xor_sync(0xffffffffu, s1, 16);
    float k = h3 ? k1 : k0, sd = h3 ? k0 : k1;
    k += __shfl_xor_sync(0xffffffffu, sd, 8);
    k += __shfl_xor_sync(0xffffffffu, k, 4);
    k += __shfl_xor_sync(0xffffffffu, k, 2);
    k += __shfl_xor_sync(0xffffffffu, k, 1);
    return k;
}

__device__ __forceinline__ float n3_rs4v(const float* x, const float* y,
                                         const float* z, int lane) {
    const bool h4 = lane & 16, h3 = lane & 8, h2 = lane & 4, h1 = lane & 2;
    float kx0 = h4 ? x[2] : x[0], kx1 = h4 ? x[3] : x[1], ky0 = h4 ? y[2] : y[0],
          ky1 = h4 ? y[3] : y[1], kz0 = h4 ? z[2] : z[0], kz1 = h4 ? z[3] : z[1];
    float sx0 = h4 ? x[0] : x[2], sx1 = h4 ? x[1] : x[3], sy0 = h4 ? y[0] : y[2],
          sy1 = h4 ? y[1] : y[3], sz0 = h4 ? z[0] : z[2], sz1 = h4 ? z[1] : z[3];
    kx0 += __shfl_xor_sync(0xffffffffu, sx0, 16);
    kx1 += __shfl_xor_sync(0xffffffffu, sx1, 16);
    ky0 += __shfl_xor_sync(0xffffffffu, sy0, 16);
    ky1 += __shfl_xor_sync(0xffffffffu, sy1, 16);
    kz0 += __shfl_xor_sync(0xffffffffu, sz0, 16);
    kz1 += __shfl_xor_sync(0xffffffffu, sz1, 16);
    float kx = h3 ? kx1 : kx0, ky = h3 ? ky1 : ky0, kz = h3 ? kz1 : kz0;
    kx += __shfl_xor_sync(0xffffffffu, h3 ? kx0 : kx1, 8);
    ky += __shfl_xor_sync(0xffffffffu, h3 ? ky0 : ky1, 8);
    kz += __shfl_xor_sync(0xffffffffu, h3 ? kz0 : kz1, 8);
    float u = (h2 ? ky : kx) + __shfl_xor_sync(0xffffffffu, h2 ? kx : ky, 4);
    kz += __shfl_xor_sync(0xffffffffu, kz, 4);
    float w = (h1 ? kz : u) + __shfl_xor_sync(0xffffffffu, h1 ? u : kz, 2);
    w += __shfl_xor_sync(0xffffffffu, w, 1);
    return w;
}

struct N3Slot {
    float4 x, l;
    float2 c;
    int qt;
    int pad;
};
struct N3Ws {
    N3Slot ring[64];
    N3Cell cell[32];
    int cum[33];
    unsigned char near[256];
};

template <bool GRAD, class Group>
__device__ __forceinline__ void n3_stream(
    const Geom& g, const N3Par& np, const N3Item& I, N3Ws& W, int lane, unsigned lt,
    float3 lo, float3 hi, const int* __restrict__ cstart,
    const int* __restrict__ cend, const float4* __restrict__ r1,
    const float4* __restrict__ r1l, const real2* __restrict__ rc, Group&& group) {
    int head = 0, tail = 0;
    for (int k0 = I.kb; k0 < I.ke; k0 += 32) {
        N3Cell C;
        const bool ok =
            k0 + lane < I.ke && n3_cand(g, np, I, k0 + lane, cstart, cend, C);
        const unsigned m = __ballot_sync(0xffffffffu, ok);
        const int ne = __popc(m);
        int n = ok ? C.nt >> 1 : 0, inc = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        const int total = __shfl_sync(0xffffffffu, inc, 31);
        const int cs = inc - n;
        if (ok) {
            const int r = __popc(m & lt);
            W.cell[r] = C;
            W.cum[r] = cs;
        }
        __syncwarp();
        N3P(1, ne);
        N3P(2, total);
        auto locate = [&](int base, int& q, float3& T, float3& Tl, int& tp) {
            const int e0 = __popc(__ballot_sync(0xffffffffu, ok && cs <= base)) - 1;
            const unsigned M = __reduce_or_sync(
                0xffffffffu,
                (ok && cs > base && cs < base + 32) ? 1u << (cs - base) : 0u);
            const int e = e0 + __popc(M & ((2u << lane) - 1u));
            const N3Cell& E = W.cell[e];
            q = E.qs + (base + lane - W.cum[e]);
            T = make_float3(E.tx, E.ty, E.tz);
            Tl = make_float3(E.lx, E.ly, E.lz);
            tp = E.nt & 1;
        };
        int qc = 0, tpc = 0;
        float3 Tc = make_float3(0.f, 0.f, 0.f), Tlc = Tc;
        float4 xc = make_float4(0.f, 0.f, 0.f, 0.f), lc = xc;
        real2 cc = make_real2(0, 0);
        bool vc = lane < total;
        locate(0, qc, Tc, Tlc, tpc);
        if (vc) {
            xc = r1[qc];
            lc = r1l[qc];
            cc = rc[qc];
        }
        for (int base = 0; base < total; base += 32) {
            int qn = 0, tpn = 0;
            float3 Tn = Tc, Tln = Tlc;
            float4 xn = xc, ln = lc;
            real2 cn = cc;
            const bool vn = base + 32 + lane < total;
            if (base + 32 < total) locate(base + 32, qn, Tn, Tln, tpn);
            if (vn) {
                xn = r1[qn];
                ln = r1l[qn];
                cn = rc[qn];
            }
            float4 xj, xjl;
            xj.x = df_add(xc.x, Tc.x, lc.x, Tlc.x, xjl.x);
            xj.y = df_add(xc.y, Tc.y, lc.y, Tlc.y, xjl.y);
            xj.z = df_add(xc.z, Tc.z, lc.z, Tlc.z, xjl.z);
            xj.w = __int_as_float(qc);
            xjl.w = 0.f;
            const int qt = qc + tpc;
            const bool pass = vc && qt > I.pmin && n3_inbox(xj, lo, hi, np.box2);
            const unsigned pm = __ballot_sync(0xffffffffu, pass);
            if (pass) {
                N3Slot& S = W.ring[(tail + __popc(pm & lt)) & 63];
                S.x = xj;
                S.l = xjl;
                S.c = cc;
                if (!GRAD) S.c.y = 0.f;
                S.qt = qt;
            }
            tail += __popc(pm);
            N3P(3, __popc(pm));
            __syncwarp();
            for (; tail - head >= 8; head += 8) group(head);
            qc = qn;
            tpc = tpn;
            Tc = Tn;
            Tlc = Tln;
            xc = xn;
            lc = ln;
            cc = cn;
            vc = vn;
        }
        __syncwarp();
    }
    if (tail > head) {
        if (lane < 8 && head + lane >= tail) W.ring[(head + lane) & 63].qt = -1;
        __syncwarp();
        group(head);
    }
    __syncwarp();
}

#endif
