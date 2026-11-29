
constexpr int BTPB = 128;
constexpr int BFLUSH = 256;
constexpr int BREC = 12;

struct BGeom {
    real4 a0, a1, a2;
    real4 bn1, bn2;
    real inv_h1, inv_h2;
    real a00, inv_a00;
    float4 l0, l1, l2;
    int p0, p1, p2;
    int atom_off, nat;
    long long pair_off;
};

__device__ __forceinline__ int struct_of(const long long* __restrict__ poff, int B,
                                         long long q) {
    int lo = 0, hi = B;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (poff[mid] <= q)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

__device__ __forceinline__ void pair_ij(int p, int& i, int& j) {
    int t = (int)((sqrtf(1.0f + 8.0f * (float)p) - 1.0f) * 0.5f);
    while ((long long)t * (t + 1) / 2 > p) --t;
    while ((long long)(t + 1) * (t + 2) / 2 <= p) ++t;
    i = t;
    j = p - t * (t + 1) / 2;
}

template <bool INCL, class F>
__device__ __forceinline__ void image_loop(const BGeom& g, real cx, real cy, real cz,
                                           real rc, real rc2, bool self, F&& hit) {
    real w2 = rc * g.inv_h2, s2 = cx * g.bn2.x + cy * g.bn2.y + cz * g.bn2.z;
    real w1 = rc * g.inv_h1, s1 = cx * g.bn1.x + cy * g.bn1.y + cz * g.bn1.z;
    int lo2 = g.p2 ? (int)floor(-w2 - s2) - 1 : 0,
        hi2 = g.p2 ? (int)ceil(w2 - s2) + 1 : 0;
    int lo1 = g.p1 ? (int)floor(-w1 - s1) - 1 : 0,
        hi1 = g.p1 ? (int)ceil(w1 - s1) + 1 : 0;
    for (int n2 = lo2; n2 <= hi2; ++n2) {
        real c2x = cx + n2 * g.a2.x, c2y = cy + n2 * g.a2.y, c2z = cz + n2 * g.a2.z;
        for (int n1 = lo1; n1 <= hi1; ++n1) {
            real c1x = c2x + n1 * g.a1.x, c1y = c2y + n1 * g.a1.y,
                 c1z = c2z + n1 * g.a1.z;
            int lo0 = 0, hi0 = 0;
            if (g.p0) {
                real b = c1x * g.a0.x + c1y * g.a0.y + c1z * g.a0.z;
                real cc = c1x * c1x + c1y * c1y + c1z * c1z - rc2;
                real D = b * b - g.a00 * cc;
                if (D < (real)0) continue;
                real sq = rsqrt_(D);
                lo0 = (int)floor((-b - sq) * g.inv_a00) - 1;
                hi0 = (int)ceil((-b + sq) * g.inv_a00) + 1;
            }
            for (int n0 = lo0; n0 <= hi0; ++n0) {
                real rx = c1x + n0 * g.a0.x, ry = c1y + n0 * g.a0.y,
                     rz = c1z + n0 * g.a0.z;
                real r2 = rx * rx + ry * ry + rz * rz;
                bool in = INCL ? (r2 <= rc2) : (r2 < rc2);
                if (in && !(self && n0 == 0 && n1 == 0 && n2 == 0))
                    hit(rx, ry, rz, r2, n0, n1, n2);
            }
        }
    }
}

__global__ void kb_prep(
    int N, const double* __restrict__ x_ang, const int* __restrict__ type,
    const int* __restrict__ atom2b,
    const double* __restrict__ cellinfo,
    double inv_ang, real4* __restrict__ xo, float4* __restrict__ xl) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double* L = cellinfo + 21 * atom2b[i];
    const double* binv = L + 9;
    const double* per = L + 18;
    double px = x_ang[3 * i] * inv_ang, py = x_ang[3 * i + 1] * inv_ang,
           pz = x_ang[3 * i + 2] * inv_ang;
    double c[3];
    for (int d = 0; d < 3; ++d) {
        double f = px * binv[3 * d] + py * binv[3 * d + 1] + pz * binv[3 * d + 2];
        if (per[d] != 0.0) {
            f -= floor(f);
            if (f >= 1.0) f = 0.0;
        }
        c[d] = f - 0.5;
    }
    double wx = c[0] * L[0] + c[1] * L[3] + c[2] * L[6];
    double wy = c[0] * L[1] + c[1] * L[4] + c[2] * L[7];
    double wz = c[0] * L[2] + c[1] * L[5] + c[2] * L[8];
    xo[i] = make_real4((real)wx, (real)wy, (real)wz, pack_int_real(type[i]));
    if (xl) xl[i] = lo_part(wx, wy, wz);
}

#if CUDAD3_PREC == 0
__device__ __forceinline__ float bvec(float xi, float li, float xj, float lj, int n0,
                                      int n1, int n2, float a0, float a1, float a2,
                                      float l0, float l1, float l2, float& lo) {
    float e, tl, e2;
    const float d = df_sum(xj, -xi, e),
                t = df_image(n0, n1, n2, a0, a1, a2, l0, l1, l2, tl),
                h = df_sum(d, t, e2);
    lo = e + e2 + (tl + (lj - li));
    return h;
}
__device__ __forceinline__ float3 bvec3(const BGeom& g, real4 xi, float4 li, real4 xj,
                                        float4 lj, int n0, int n1, int n2,
                                        float3& lo) {
    return make_float3(bvec(xi.x, li.x, xj.x, lj.x, n0, n1, n2, g.a0.x, g.a1.x, g.a2.x,
                            g.l0.x, g.l1.x, g.l2.x, lo.x),
                       bvec(xi.y, li.y, xj.y, lj.y, n0, n1, n2, g.a0.y, g.a1.y, g.a2.y,
                            g.l0.y, g.l1.y, g.l2.y, lo.y),
                       bvec(xi.z, li.z, xj.z, lj.z, n0, n1, n2, g.a0.z, g.a1.z, g.a2.z,
                            g.l0.z, g.l1.z, g.l2.z, lo.z));
}
#endif

__device__ __forceinline__ bool pair_setup(long long Q, const BGeom* __restrict__ G,
                                           const long long* __restrict__ poff, int B,
                                           long long& q, BGeom& g, int& i, int& j,
                                           bool& self) {
    q = (long long)blockIdx.x * BTPB + threadIdx.x;
    if (q >= Q) return false;
    g = G[struct_of(poff, B, q)];
    int il, jl;
    pair_ij((int)(q - g.pair_off), il, jl);
    i = g.atom_off + il;
    j = g.atom_off + jl;
    self = il == jl;
    return true;
}

template <bool FD>
__global__ void __launch_bounds__(BTPB)
    kb_cn(long long Q, const BGeom* __restrict__ G,
          const long long* __restrict__ poff, int B, const real4* __restrict__ x,
          const float4* __restrict__ xl, const real* __restrict__ rcov, real cnthr,
          real rcut, double* __restrict__ rec) {
    long long q;
    BGeom g;
    int i, j;
    bool self;
    if (!pair_setup(Q, G, poff, B, q, g, i, j, self)) return;
    real4 xi = x[i], xj = x[j];
    const real rci = rcov[unpack_int(xi.w)], rcj = rcov[unpack_int(xj.w)],
               rr = rci + rcj;
    real cn = 0;
    double CN = 0;
    int nh = 0;
    image_loop<true>(
        g, xj.x - xi.x, xj.y - xi.y, xj.z - xi.z, rsqrt_(cnthr), cnthr, self,
        [&](real rx, real ry, real rz, real r2, int n0, int n1, int n2) {
            (void)rx;
            (void)ry;
            (void)rz;
#if CUDAD3_PREC == 0
            if (!FD && r2 < CN_NEAR2 * rr * rr) {
                float3 lo;
                const float3 h = bvec3(g, xi, xl[i], xj, xl[j], n0, n1, n2, lo);
                float al, fl;
                const float ah = df_near(h, lo, rci, rcj, al), fh = df_cn(ah, al, fl);
                CN += (double)fh + (double)fl;
                return;
            }
#else
            (void)n0, (void)n1, (void)n2;
#endif
            if constexpr (FD)
                cn += fd3_cn(rr, r2, rcut);
            else
                cn += rrcp((real)1 + rexp((real)-K1 * (rr * rrsqrt(r2) - (real)1)));
            if (++nh == BFLUSH) {
                CN += cn;
                cn = 0;
                nh = 0;
            }
        });
    rec[q] = CN + cn;
}

__global__ void kb_reduce_cn(int N, const int* __restrict__ atom2b,
                             const BGeom* __restrict__ G,
                             const double* __restrict__ rec, double* __restrict__ cn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    BGeom g = G[atom2b[i]];
    int a = i - g.atom_off;
    long long base = g.pair_off + (long long)a * (a + 1) / 2;
    double c = 0;
    for (int jl = 0; jl <= a; ++jl) c += rec[base + jl];
    for (int il = a + 1; il < g.nat; ++il)
        c += rec[g.pair_off + (long long)il * (il + 1) / 2 + a];
    cn[i] = c;
}

template <int DAMP>
__global__ void __launch_bounds__(BTPB)
    kb_pair(long long Q, const BGeom* __restrict__ G,
            const long long* __restrict__ poff, int B, const real4* __restrict__ x,
            const real4* __restrict__ w2, const real4* __restrict__ w3,
            const real* __restrict__ dw, PairTables tb, real rthr, real s6, real s8,
            real alp6, real alp8, double* __restrict__ rec) {
    long long q;
    BGeom g;
    int i, j;
    bool self;
    if (!pair_setup(Q, G, poff, B, q, g, i, j, self)) return;
    real4 xi = x[i], xj = x[j];
    real4 wi2 = w2[i], wi3 = w3[i], wj2 = w2[j], wj3 = w3[j];
    int pi = unpack_int(wi3.w), pj = unpack_int(wj3.w);
    int ti = pi >> 4, astar_i = pi & 15, tj = pj >> 4, astar_j = pj & 15;
    real wi[MAXC] = {wi2.x, wi2.y, wi2.z, wi2.w, wi3.x},
         wj[MAXC] = {wj2.x, wj2.y, wj2.z, wj2.w, wj3.x};
    real dwi[MAXC], dwj[MAXC];
    for (int a = 0; a < MAXC; ++a) {
        dwi[a] = dw[i * (MAXC + 1) + a];
        dwj[a] = dw[j * (MAXC + 1) + a];
    }
    real sdwi = dw[i * (MAXC + 1) + MAXC], sdwj = dw[j * (MAXC + 1) + MAXC];
    real swi = wi3.y, swj = wj3.y, t_i = wi3.z, t_j = wj3.z;
    const real* c6 = tb.c6ref + ((size_t)ti * tb.nt1 + tj) * MAXC * MAXC;
    real num = 0, dni = 0, dnj = 0;
#pragma unroll
    for (int a = 0; a < MAXC; ++a) {
#pragma unroll
        for (int b = 0; b < MAXC; ++b) {
            real cab = c6[a * MAXC + b];
            num = rfma(cab * wi[a], wj[b], num);
            dni = rfma(cab * dwi[a], wj[b], dni);
            dnj = rfma(cab * wi[a], dwj[b], dnj);
        }
    }
    real C6, dC6i, dC6j;
    if (CUDAD3_NOFALLBACK || t_i + t_j > (real)FALLBACK_LOG) {
        real den_rc = rrcp(swi * swj);
        C6 = num * den_rc;
        dC6i = den_rc * rfma(C6, -sdwi * swj, dni);
        dC6j = den_rc * rfma(C6, -sdwj * swi, dnj);
    } else {
        C6 = c6[astar_i * MAXC + astar_j];
        dC6i = 0;
        dC6j = 0;
    }
    size_t tt = (size_t)ti * tb.nt1 + tj;
    real s8r42x3 = 0, R0_6 = 0, R0_8 = 0, s8r42 = 0, ua1 = 0, ua2 = 0, ub = 0;
    if (DAMP == 1) {
        s8r42x3 = s8 * tb.r42x3[tt];
        R0_6 = tb.r0_6[tt];
        R0_8 = tb.r0_8[tt];
    } else {
        s8r42 = s8 * tb.r42[tt];
        ua1 = tb.zu1[tt];
        ua2 = tb.zu2[tt];
        if (DAMP == 3) ub = tb.zb[tt];
    }
    real fx = 0, fy = 0, fz = 0, e = 0, ddi = 0, ddj = 0, v0 = 0, v1 = 0, v2 = 0,
         v3 = 0, v4 = 0, v5 = 0;
    double Fx = 0, Fy = 0, Fz = 0, E = 0, DI = 0, DJ = 0, V0 = 0, V1 = 0, V2 = 0,
           V3 = 0, V4 = 0, V5 = 0;
    int nh = 0;
    auto flush = [&]() {
        Fx += fx;
        Fy += fy;
        Fz += fz;
        E += e;
        DI += ddi;
        DJ += ddj;
        V0 += v0;
        V1 += v1;
        V2 += v2;
        V3 += v3;
        V4 += v4;
        V5 += v5;
        fx = fy = fz = e = ddi = ddj = v0 = v1 = v2 = v3 = v4 = v5 = 0;
        nh = 0;
    };
    image_loop<true>(
        g, xj.x - xi.x, xj.y - xi.y, xj.z - xi.z, rsqrt_(rthr), rthr, self,
        [&](real rx, real ry, real rz, real r2, int, int, int) {
            real px, py, pz, dc6_rest;
            if (DAMP == 1) {
#if CUDAD3_FASTDIV
                real r_rc = rrsqrt(r2);
                real r = r2 * r_rc, r5 = r2 * r2 * r, r7 = r5 * r2;
                real d6 = rfma(r5, r, R0_6), d8 = rfma(r7, r, R0_8);
                real rc68 = rrcp(d6 * d8);
                real t6 = d8 * rc68, t8 = d6 * rc68;
#else
                real r = rsqrt_(r2), r5 = r2 * r2 * r, r7 = r5 * r2;
                real t6 = (real)1 / rfma(r5, r, R0_6),
                     t8 = (real)1 / rfma(r7, r, R0_8);
                real r_rc = (real)1 / r;
#endif
                real t6s = t6 * t6, t8s = t8 * t8;
                real x1 = -C6 * rfma((real)8 * s8r42x3 * r7, t8s,
                                     (real)6 * (real)s6 * r5 * t6s);
                px = x1 * rx * r_rc;
                py = x1 * ry * r_rc;
                pz = x1 * rz * r_rc;
                dc6_rest = rfma(s8r42x3, t8, (real)s6 * t6);
            } else if (DAMP == 3) {
                real q;
                zerom_damp(r2, ua1, ua2, ub, s6, s8r42, dc6_rest, q,
                           [](real x) { return rrcp(x); });
                const real x1 = C6 * q;
                px = x1 * rx;
                py = x1 * ry;
                pz = x1 * rz;
            } else {
                real r_rc = rrsqrt(r2);
                real u1 = ua1 * r_rc;
                real t6 = u1 * u1;
                t6 *= u1;
                t6 *= t6;
                t6 *= u1;
                t6 *= t6;
                real damp6 = (real)1 / rfma(t6, (real)6, (real)1);
                real u2 = ua2 * r_rc;
                real t8 = u2 * u2;
                t8 *= t8;
                t8 *= t8;
                t8 *= t8;
                real damp8 = (real)1 / rfma(t8, (real)6, (real)1);
                real r2_rc = r_rc * r_rc, r6_rc = r2_rc * r2_rc * r2_rc,
                     r8_rc = r6_rc * r2_rc;
                real x1 =
                    (real)6 * C6 * r8_rc *
                    rfma(r2_rc,
                         s8r42 * damp8 *
                             rfma((real)3 * (real)alp8 * t8, damp8, (real)-4),
                         (real)s6 * damp6 * rfma((real)alp6 * t6, damp6, (real)-1));
                px = x1 * rx;
                py = x1 * ry;
                pz = x1 * rz;
                dc6_rest =
                    r6_rc * rfma((real)3 * r2_rc, s8r42 * damp8, (real)s6 * damp6);
            }
            v0 += px * rx;
            v1 += py * ry;
            v2 += pz * rz;
            v3 += px * ry;
            v4 += px * rz;
            v5 += py * rz;
            fx -= px;
            fy -= py;
            fz -= pz;
            e -= dc6_rest * C6;
            ddi += dc6_rest * dC6i;
            ddj += dc6_rest * dC6j;
            if (++nh == BFLUSH) flush();
        });
    flush();
    double sym = self ? 0.5 : 1.0;
    double* r = rec + (size_t)q * BREC;
    r[0] = self ? 0.0 : Fx;
    r[1] = self ? 0.0 : Fy;
    r[2] = self ? 0.0 : Fz;
    r[3] = sym * DI;
    r[4] = sym * DJ;
    r[5] = sym * E;
    r[6] = sym * V0;
    r[7] = sym * V1;
    r[8] = sym * V2;
    r[9] = sym * V3;
    r[10] = sym * V4;
    r[11] = sym * V5;
}

template <bool FD>
__global__ void __launch_bounds__(BTPB)
    kb_cngrad(long long Q, const BGeom* __restrict__ G,
              const long long* __restrict__ poff, int B, const real4* __restrict__ x,
              const float4* __restrict__ xl, const real* __restrict__ rcov,
              const real* __restrict__ dedcn, real cnthr, real rcut,
              double* __restrict__ rec) {
    long long q;
    BGeom g;
    int i, j;
    bool self;
    if (!pair_setup(Q, G, poff, B, q, g, i, j, self)) return;
    real4 xi = x[i], xj = x[j];
    real rr = rcov[unpack_int(xi.w)] + rcov[unpack_int(xj.w)];
    real dd = dedcn[i] + dedcn[j];
    real fx = 0, fy = 0, fz = 0, v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
    double Fx = 0, Fy = 0, Fz = 0, V0 = 0, V1 = 0, V2 = 0, V3 = 0, V4 = 0, V5 = 0;
    int nh = 0;
    auto flush = [&]() {
        Fx += fx;
        Fy += fy;
        Fz += fz;
        V0 += v0;
        V1 += v1;
        V2 += v2;
        V3 += v3;
        V4 += v4;
        V5 += v5;
        fx = fy = fz = v0 = v1 = v2 = v3 = v4 = v5 = 0;
        nh = 0;
    };
    image_loop<false>(
        g, xj.x - xi.x, xj.y - xi.y, xj.z - xi.z, rsqrt_(cnthr), cnthr, self,
        [&](real rx, real ry, real rz, real r2, int n0, int n1, int n2) {
#if CUDAD3_PREC == 0
            if (r2 < CN_NEAR2 * rr * rr) {
                float3 lo;
                const float3 h = bvec3(g, xi, xl[i], xj, xl[j], n0, n1, n2, lo);
                rx = h.x + lo.x;
                ry = h.y + lo.y;
                rz = h.z + lo.z;
                r2 = rx * rx + ry * ry + rz * rz;
            }
#else
            (void)n0, (void)n1, (void)n2;
#endif
            real r_rc = rrsqrt(r2);
            real x1;
            if constexpr (FD) {
                x1 = fd3_dcn(rr, r2, r_rc, rcut) * dd;
            } else {
                real ex = rexp((real)-K1 * (rr * r_rc - (real)1));
                real unit_rc = rrcp(r2 * (ex + (real)1) * (ex + (real)1));
                x1 = ((real)-K1 * rr * ex * unit_rc) * dd;
            }
            real px = x1 * rx * r_rc, py = x1 * ry * r_rc, pz = x1 * rz * r_rc;
            v0 += px * rx;
            v1 += py * ry;
            v2 += pz * rz;
            v3 += px * ry;
            v4 += px * rz;
            v5 += py * rz;
            fx -= px;
            fy -= py;
            fz -= pz;
            if (++nh == BFLUSH) flush();
        });
    flush();
    double sym = self ? 0.5 : 1.0;
    double* r = rec + (size_t)q * BREC;
    r[0] = self ? 0.0 : Fx;
    r[1] = self ? 0.0 : Fy;
    r[2] = self ? 0.0 : Fz;
    r[3] = 0.0;
    r[4] = 0.0;
    r[5] = 0.0;
    r[6] = sym * V0;
    r[7] = sym * V1;
    r[8] = sym * V2;
    r[9] = sym * V3;
    r[10] = sym * V4;
    r[11] = sym * V5;
}

__global__ void kb_reduce_atoms(int N, const int* __restrict__ atom2b,
                                const BGeom* __restrict__ G,
                                const double* __restrict__ rec,
                                double* __restrict__ F, real* __restrict__ dedcn,
                                int accumulate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    BGeom g = G[atom2b[i]];
    int a = i - g.atom_off;
    long long base = g.pair_off + (long long)a * (a + 1) / 2;
    double fx = 0, fy = 0, fz = 0, d = 0;
    for (int jl = 0; jl < a; ++jl) {
        const double* r = rec + (size_t)(base + jl) * BREC;
        fx += r[0];
        fy += r[1];
        fz += r[2];
        d += r[3];
    }
    {
        const double* r = rec + (size_t)(base + a) * BREC;
        d += r[3] + r[4];
    }
    for (int il = a + 1; il < g.nat; ++il) {
        const double* r =
            rec + (size_t)(g.pair_off + (long long)il * (il + 1) / 2 + a) * BREC;
        fx -= r[0];
        fy -= r[1];
        fz -= r[2];
        d += r[4];
    }
    if (accumulate) {
        F[3 * i] += fx;
        F[3 * i + 1] += fy;
        F[3 * i + 2] += fz;
    } else {
        F[3 * i] = fx;
        F[3 * i + 1] = fy;
        F[3 * i + 2] = fz;
    }
    if (dedcn) dedcn[i] = (real)d;
}

__global__ void kb_reduce_struct(const long long* __restrict__ poff,
                                 const double* __restrict__ rec,
                                 double* __restrict__ E,
                                 double* __restrict__ vir,
                                 int accumulate) {
    __shared__ double red[7][256];
    int b = blockIdx.x;
    long long q0 = poff[b], q1 = poff[b + 1];
    double a[7] = {0, 0, 0, 0, 0, 0, 0};
    for (long long q = q0 + threadIdx.x; q < q1; q += blockDim.x) {
        const double* r = rec + (size_t)q * BREC;
        for (int k = 0; k < 7; ++k) a[k] += r[5 + k];
    }
    for (int k = 0; k < 7; ++k) red[k][threadIdx.x] = a[k];
    __syncthreads();
    if (threadIdx.x < 7) {
        double t = 0;
        for (int w = 0; w < 256; ++w) t += red[threadIdx.x][w];
        if (threadIdx.x == 0) {
            if (accumulate)
                E[b] += t;
            else
                E[b] = t;
        } else {
            if (accumulate)
                vir[b * 6 + threadIdx.x - 1] += t;
            else
                vir[b * 6 + threadIdx.x - 1] = t;
        }
    }
}

__global__ void kb_gather_x(int N, const long long* __restrict__ src,
                            const double* __restrict__ x, double* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    for (int d = 0; d < 3; ++d) out[3 * i + d] = x[3 * src[i] + d];
}

__global__ void kb_unpack(int N, int nb, const long long* __restrict__ src,
                          const int* __restrict__ idx, const double* __restrict__ hE,
                          const double* __restrict__ hvir,
                          const double* __restrict__ hF, double fconv,
                          double* __restrict__ E, double* __restrict__ F,
                          double* __restrict__ vir) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        for (int d = 0; d < 3; ++d) F[3 * src[i] + d] = hF[3 * i + d] * fconv;
    if (i >= nb) return;
    const int b = idx[i];
    const double* v = hvir + 6 * i;
    double* o = vir + 9 * (size_t)b;
    E[b] = hE[i] * AU_TO_EV;
    o[0] = v[0] * AU_TO_EV;
    o[4] = v[1] * AU_TO_EV;
    o[8] = v[2] * AU_TO_EV;
    o[1] = o[3] = v[3] * AU_TO_EV;
    o[2] = o[6] = v[4] * AU_TO_EV;
    o[5] = o[7] = v[5] * AU_TO_EV;
}
