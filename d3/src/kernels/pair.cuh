
constexpr int C6ROW = 32;
#if CUDAD3_PREC >= 2
typedef double4 row4;
#else
typedef float4 row4;
#endif

#if CUDAD3_PROF == 3
__device__ unsigned long long
    g_prof[4];
#endif

struct PairTables {
    const real* c6ref;
    const real* r42x3;
    const real* r0_6;
    const real* r0_8;
    const real* r42;
    const real* zu1;
    const real* zu2;
    const real* d2c6;
    const real* d2r0;
    const double* cnref;
    const int* mxc;
    const float* c6tab;
    const float* dc6a;
    const float* dc6b;
    int ntab;
    int nt1;
    const int* fbflag;
    const real* zb;
};

template <bool VI, int DAMP, int VR = 0, bool W4 = false, bool LINE = false>
__global__ void __launch_bounds__(TPB, CUDAD3_MINBLOCKS)
    k_pair(Geom g, int noff, int K, int S, const int* __restrict__ nwork,
           const int* __restrict__ blk2cell, const int* __restrict__ blk2chunk,
           const int* __restrict__ ostart, const int* __restrict__ oend,
           const int* __restrict__ osorted, const float4* __restrict__ x,
           const double3* __restrict__ xd, const real4* __restrict__ w2,
           const real4* __restrict__ w3, const real* __restrict__ dw,
           const int* __restrict__ cstart, const int* __restrict__ cend,
           const float4* __restrict__ r1, const double3* __restrict__ r1d,
           const real4* __restrict__ sw2, const real4* __restrict__ sw3,
           PairTables tb, float rthr, real s6, real s8, real alp6, real alp8,
           double* __restrict__ part, double* __restrict__ part_vir, int nown,
           int nblk, double* __restrict__ gacc) {
    __shared__ TileE TL;
    __shared__ double red[6][TPB / 32];
    __shared__ CandChunk C;
#if !CUDAD3_MIRROR
    __shared__ typename ChunkScan::TempStorage tmp;
#endif
    extern __shared__ real
        vsm[];
#if CUDAD3_TABSM
    const int nn_ = tb.nt1 * tb.nt1;
    real* tabsm = vsm + (VR ? 0 : (size_t)2 * (tb.nt1 - 1) * MAXC * TPB);
    if (VI && DAMP == 1) {
        for (int p = threadIdx.x; p < nn_; p += TPB) {
            tabsm[p] = (real)s8 * tb.r42x3[p];
            tabsm[nn_ + p] = tb.r0_6[p];
            tabsm[2 * nn_ + p] = tb.r0_8[p];
        }
        __syncthreads();
    }
#endif
    int s = blockIdx.z;
    int cb, ce;
    slice_chunks(noff, K, S, s, cb, ce);
    for (int wk = blockIdx.x; wk < *nwork; wk += gridDim.x) {
        OwnerBlock ob = work_block(wk, blk2cell, blk2chunk, ostart, oend);
        int o = ob.o_begin + threadIdx.x;
        bool active = o < ob.o_end;
        int i = active ? osorted[o] : 0;
        float4 xi = x[i];
#if CUDAD3_PREC >= 1
        double3 xid = xd[i];
#endif
        real4 wi2 = w2[i], wi3 = w3[i];
        int packed = unpack_int(wi3.w);
        int ti = packed >> 4, astar_i = packed & 15;
        real wi[MAXC] = {wi2.x, wi2.y, wi2.z, wi2.w, wi3.x};
        real dwi[MAXC], sdwi;
        for (int a = 0; a < MAXC; ++a) dwi[a] = dw[i * (MAXC + 1) + a];
        sdwi = dw[i * (MAXC + 1) + MAXC];
        real swi = wi3.y, t_i = wi3.z;
        const int self_tag = CUDAD3_SELF_TAG(i, ti);
        const real swi_rc = W4 ? rrcp(swi) : (real)0;
        const bool w4fast = W4 ? (*tb.fbflag == 0) : false;
        const real* c6row = tb.c6ref + (size_t)ti * tb.nt1 * MAXC * MAXC;
        const real* c6line = (const real*)tb.c6tab + (size_t)ti * tb.nt1 * C6ROW;
        [[maybe_unused]] int tj_cur = -1;
        [[maybe_unused]] real vl[MAXC], dvl[MAXC], rowc0 = 0, rowc1 = 0, rowc2 = 0;
        const int ntv = VR ? VR : tb.nt1 - 1;
        real* dvsm = vsm + (size_t)ntv * MAXC * TPB;
        real vr[MAXC], dvr[MAXC], vr2[MAXC], dvr2[MAXC];
        if (VI && DAMP != 2) {
            for (int tj = 1; tj <= ntv; ++tj) {
                const real* c6 = c6row + (size_t)tj * MAXC * MAXC;
#pragma unroll
                for (int b = 0; b < MAXC; ++b) {
                    real v = 0, dv = 0;
#pragma unroll
                    for (int a = 0; a < MAXC; ++a) {
                        v = rfma((real)c6[a * MAXC + b], wi[a], v);
                        dv = rfma((real)c6[a * MAXC + b], dwi[a], dv);
                    }
                    if (VR == 1) {
                        vr[b] = v;
                        dvr[b] = dv;
                    } else if (VR == 2) {
                        if (tj == 1) {
                            vr[b] = v;
                            dvr[b] = dv;
                        } else {
                            vr2[b] = v;
                            dvr2[b] = dv;
                        }
                    } else {
                        vsm[((tj - 1) * MAXC + b) * TPB + threadIdx.x] = v;
                        dvsm[((tj - 1) * MAXC + b) * TPB + threadIdx.x] = dv;
                    }
                }
            }
        }
#if CUDAD3_TABSM
        const real* r42row =
            VI ? tabsm + ti * tb.nt1
               : tb.r42x3 + (size_t)ti * tb.nt1;
        const real* r06row =
            VI ? tabsm + nn_ + ti * tb.nt1 : tb.r0_6 + (size_t)ti * tb.nt1;
        const real* r08row =
            VI ? tabsm + 2 * nn_ + ti * tb.nt1 : tb.r0_8 + (size_t)ti * tb.nt1;
#else
        const real* r42row = tb.r42x3 + (size_t)ti * tb.nt1;
        const real* r06row = tb.r0_6 + (size_t)ti * tb.nt1;
        const real* r08row = tb.r0_8 + (size_t)ti * tb.nt1;
#endif
        const real* r42zrow = tb.r42 + (size_t)ti * tb.nt1;
        const real* zu1row = tb.zu1 + (size_t)ti * tb.nt1;
        const real* zu2row = tb.zu2 + (size_t)ti * tb.nt1;
        const real* zbrow = tb.zb + (size_t)ti * tb.nt1;
        const real* d2c6row = tb.d2c6 + (size_t)ti * tb.nt1;
        const real* d2r0row = tb.d2r0 + (size_t)ti * tb.nt1;
        int h2 = ob.cell / (g.n0 * g.n1), h1 = (ob.cell / g.n0) % g.n1,
            h0 = ob.cell % g.n0;

        double Fx = 0, Fy = 0, Fz = 0, E = 0, D = 0, V0 = 0, V1 = 0, V2 = 0, V3 = 0,
               V4 = 0, V5 = 0;
        real gx = 0, gy = 0, gz = 0, ge = 0, gd = 0, g0 = 0, g1 = 0, g2 = 0, g3 = 0,
             g4 = 0, g5 = 0;
        int ntile = 0;
        for (int c = cb; c < ce; ++c) {
            int qb = c * K, qe = min(noff, qb + K);
#if CUDAD3_MIRROR
            int total = build_chunk(g, h0, h1, h2, qb, qe, cstart, cend, C);
#else
            int total = build_chunk(g, h0, h1, h2, qb, qe, cstart, cend, C, tmp);
#endif
            for (int t0 = 0; t0 < total; t0 += TILE) {
                int nt = min(TILE, total - t0);
                for (int k = threadIdx.x; k < nt; k += TPB) {
                    int p, l;
                    locate(C, qe - qb, t0 + k, cstart, p, l);
#if CUDAD3_MIRROR
                    if (p < 0) CUDAD3_DUMMY_SLOT(k)
#endif
                    float3 T = C.T[l];
                    float4 r = r1[p];
                    r.x += T.x;
                    r.y += T.y;
                    r.z += T.z;
                    TL.r1[k] = r;
                    TL.w2[k] = sw2[p];
                    if (!w4fast) TL.w3[k] = sw3[p];
#if CUDAD3_PREC >= 1
                    double3 rd = r1d[p];
                    double3 Td = C.Td[l];
                    rd.x += Td.x;
                    rd.y += Td.y;
                    rd.z += Td.z;
                    TL.r1d[k] = rd;
#endif
                }
                __syncthreads();
                if (active) {
                    real fx = 0, fy = 0, fz = 0, e = 0, dd = 0, v0 = 0, v1 = 0,
                         v2 = 0, v3 = 0, v4 = 0, v5 = 0;
                    unsigned msk[TILE / 32];
#pragma unroll
                    for (int w = 0; w < TILE / 32; ++w) {
                        unsigned m = 0;
                        int base = w * 32;
#if CUDAD3_PROF == 2
                        if (base < nt) m = __float_as_int(TL.r1[base].x) & 1u;
#else
                        if (base < nt) {
#pragma unroll 8
                            for (int b = 0; b < 32; ++b) {
                                int jj = base + b;
                                float4 xj = TL.r1[jj];
                                float rxf = xj.x - xi.x, ryf = xj.y - xi.y,
                                      rzf = xj.z - xi.z;
                                float r2f = rxf * rxf + ryf * ryf + rzf * rzf;
                                bool hit = (jj < nt) && (r2f <= rthr) &&
                                           !(__float_as_int(xj.w) == self_tag &&
                                             r2f == 0.f);
                                m |= (hit ? 1u : 0u) << b;
                            }
                        }
#endif
                        msk[w] = m;
                    }
#if CUDAD3_PROF == 3
                    {
                        int nh = __popc(msk[0]) + __popc(msk[1]) + __popc(msk[2]) +
                                 __popc(msk[3]);
                        unsigned am = __activemask();
                        int sm = __reduce_add_sync(am, nh),
                            mx = __reduce_max_sync(am, nh), na = __popc(am);
                        if ((threadIdx.x & 31) == (__ffs(am) - 1)) {
                            atomicAdd(&g_prof[0], (unsigned long long)sm);
                            atomicAdd(&g_prof[1], (unsigned long long)mx * na);
                            atomicAdd(&g_prof[2], 1ull);
                            atomicAdd(&g_prof[3], (unsigned long long)nt * na);
                        }
                    }
#endif
#if CUDAD3_PROF == 1 || CUDAD3_PROF == 2
                    e += (real)(__popc(msk[0]) + __popc(msk[1]) + __popc(msk[2]) +
                                __popc(msk[3]));
                    if (false)
#endif
#if CUDAD3_UNROLL2 && CUDAD3_PREC == 0 && !CUDAD3_C6_DIRECT && !CUDAD3_ATOMICS && \
    CUDAD3_COMPACT && CUDAD3_PROF == 0
                        if (DAMP == 1 && VI) {
                            auto hit = [&](int jj, real& rx, real& ry, real& rz,
                                           real& px, real& py, real& pz,
                                           real& dc6_rest, real& C6, real& dC6i) {
                                float4 xj_ = TL.r1[jj];
                                rx = xj_.x - xi.x;
                                ry = xj_.y - xi.y;
                                rz = xj_.z - xi.z;
                                real r2 = rx * rx + ry * ry + rz * rz;
                                real4 wj2 = TL.w2[jj], wj3 = TL.w3[jj];
                                int pj = unpack_int(wj3.w);
                                int tj = pj >> 4, astar_j = pj & 15;
                                real wj[MAXC] = {wj2.x, wj2.y, wj2.z, wj2.w, wj3.x};
                                const real* c6 = c6row + (size_t)tj * MAXC * MAXC;
                                real num = 0, dnum = 0;
                                if (VR == 1) {
#pragma unroll
                                    for (int b = 0; b < MAXC; ++b) {
                                        num = rfma(vr[b], wj[b], num);
                                        dnum = rfma(dvr[b], wj[b], dnum);
                                    }
                                } else if (VR == 2) {
                                    bool s1 = tj == 1;
#pragma unroll
                                    for (int b = 0; b < MAXC; ++b) {
                                        num = rfma(s1 ? vr[b] : vr2[b], wj[b], num);
                                        dnum =
                                            rfma(s1 ? dvr[b] : dvr2[b], wj[b], dnum);
                                    }
                                } else {
                                    const real* vj = vsm +
                                                     (size_t)(tj - 1) * MAXC * TPB +
                                                     threadIdx.x;
                                    const real* dvj = dvsm +
                                                      (size_t)(tj - 1) * MAXC * TPB +
                                                      threadIdx.x;
#pragma unroll
                                    for (int b = 0; b < MAXC; ++b) {
                                        num = rfma(vj[b * TPB], wj[b], num);
                                        dnum = rfma(dvj[b * TPB], wj[b], dnum);
                                    }
                                }
                                real den = swi * wj3.y;
                                if (CUDAD3_NOFALLBACK ||
                                    t_i + wj3.z > (real)FALLBACK_LOG) {
                                    real den_rc = rrcp(den);
                                    C6 = num * den_rc;
                                    dC6i = den_rc * rfma(C6, -sdwi * wj3.y, dnum);
                                } else {
                                    C6 = (real)c6[astar_i * MAXC + astar_j];
                                    dC6i = 0;
                                }
#if CUDAD3_TABSM
                                real s8r42x3 = r42row[tj], R0_6 = r06row[tj],
                                     R0_8 = r08row[tj];
#else
                                real r42x3 = (real)r42row[tj],
                                     R0_6 = (real)r06row[tj],
                                     R0_8 = (real)r08row[tj];
                                real s8r42x3 = (real)s8 * r42x3;
#endif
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
#if CUDAD3_NOVIR && CUDAD3_PREC == 0
                                px = __fmul_rn(x1 * rx, r_rc);
                                py = __fmul_rn(x1 * ry, r_rc);
                                pz = __fmul_rn(x1 * rz,
                                               r_rc);
#else
                                px = x1 * rx * r_rc;
                                py = x1 * ry * r_rc;
                                pz = x1 * rz * r_rc;
#endif
                                dc6_rest = rfma(s8r42x3, t8, (real)s6 * t6);
                            };
                            for (int w = 0; w < TILE / 32; ++w) {
                                unsigned m = msk[w];
                                while (m) {
                                    int jj1 = w * 32 + (__ffs(m) - 1);
                                    m &= m - 1;
                                    bool two = m != 0;
                                    int jj2 = two ? w * 32 + (__ffs(m) - 1) : jj1;
                                    if (two) m &= m - 1;
                                    real rx1, ry1, rz1, px1, py1, pz1, dr1, C61, dC1,
                                        rx2, ry2, rz2, px2, py2, pz2, dr2, C62, dC2;
                                    hit(jj1, rx1, ry1, rz1, px1, py1, pz1, dr1, C61,
                                        dC1);
                                    hit(jj2, rx2, ry2, rz2, px2, py2, pz2, dr2, C62,
                                        dC2);
                                    if (!two) {
                                        px2 = 0;
                                        py2 = 0;
                                        pz2 = 0;
                                        C62 = 0;
                                        dC2 = 0;
                                    }
#if !CUDAD3_NOVIR
                                    v0 += px1 * rx1;
                                    v1 += py1 * ry1;
                                    v2 += pz1 * rz1;
                                    v3 += px1 * ry1;
                                    v4 += px1 * rz1;
                                    v5 += py1 * rz1;
#endif
                                    fx -= px1;
                                    fy -= py1;
                                    fz -= pz1;
                                    e -= dr1 * C61;
                                    dd += dr1 * dC1;
#if !CUDAD3_NOVIR
                                    v0 += px2 * rx2;
                                    v1 += py2 * ry2;
                                    v2 += pz2 * rz2;
                                    v3 += px2 * ry2;
                                    v4 += px2 * rz2;
                                    v5 += py2 * rz2;
#endif
                                    fx -= px2;
                                    fy -= py2;
                                    fz -= pz2;
                                    e -= dr2 * C62;
                                    dd += dr2 * dC2;
                                }
                            }
                        } else
#endif
#if CUDAD3_COMPACT
                            for (int w = 0; w < TILE / 32; ++w)
                                for (unsigned m = msk[w]; m; m &= m - 1) {
                                    int jj = w * 32 + (__ffs(m) - 1);
#else
                    for (int jj = 0; jj < TILE; ++jj) {
                        if (!((msk[jj >> 5] >> (jj & 31)) & 1u)) continue;
#endif
                                    HIT_DISTANCE(TL, jj)
#if CUDAD3_PROF == 4
                                    real4 wj2 = wi2, wj3 = wi3;
                                    int pj = unpack_int(wj3.w);
                                    int tj = pj >> 4, astar_j = pj & 15;
#else
                        real4 wj2 = TL.w2[jj], wj3 = make_real4(0, 0, 0, 0);
                        int tj, astar_j = 0;
#if CUDAD3_W4
                        if (W4 && w4fast)
                            tj = __float_as_int(xj_.w) >>
                                 24;
                        else
#endif
                        {
                            wj3 = TL.w3[jj];
                            int pj = unpack_int(wj3.w);
                            tj = pj >> 4;
                            astar_j = pj & 15;
                        }
#endif
#if CUDAD3_PROF == 6
                                    tj = 1;
#endif
                                    real px, py, pz, dc6_rest, C6, dC6i;
                                    if (DAMP == 2) {
                                        real c6 = d2c6row[tj], r0 = d2r0row[tj];
                                        real r_rc = rrsqrt(r2);
                                        real r = r2 * r_rc;
                                        real xx =
                                            alp6 * (r / (alp8 * r0) -
                                                    (real)1);
                                        real fd =
                                            (real)1 /
                                            ((real)1 +
                                             rexp(-xx));
                                        real dfd = (alp6 / (alp8 * r0)) * fd *
                                                   ((real)1 - fd);
                                        real r2_rc = r_rc * r_rc,
                                             r6_rc = r2_rc * r2_rc * r2_rc,
                                             r7_rc = r6_rc * r_rc;
                                        real x1 =
                                            s6 * c6 *
                                            (dfd * r6_rc - (real)6 * fd * r7_rc);
                                        px = x1 * rx * r_rc;
                                        py = x1 * ry * r_rc;
                                        pz = x1 * rz * r_rc;
                                        dc6_rest = s6 * r6_rc * fd;
                                        C6 = c6;
                                        dC6i = 0;
                                    } else {
#if CUDAD3_C6_DIRECT == 2
                                        {
                                            int jg = __float_as_int(TL.r1[jj].w);
                                            int a = min(i, jg), b = max(i, jg);
                                            size_t p = (size_t)a * tb.ntab -
                                                       (size_t)a * (a - 1) / 2 +
                                                       (size_t)(b - a);
                                            C6 = (real)tb.c6tab[p];
                                            dC6i = (real)((i <= jg) ? tb.dc6a[p]
                                                                    : tb.dc6b[p]);
                                        }
#elif CUDAD3_C6_DIRECT == 1
                            {
                                real cn_i = wi2.x, cn_j = wj2.x;
                                const real* c6 = c6row + (size_t)tj * MAXC * MAXC;
                                const double* cri = tb.cnref + (size_t)ti * MAXC;
                                const double* crj = tb.cnref + (size_t)tj * MAXC;
                                int mi = tb.mxc[ti], mj = tb.mxc[tj];
                                double num = 0, den = 0, dnum = 0, dden = 0,
                                       c6mem = -1e99;
                                float rsave = 9999.f;
                                for (int a = 0; a < mi; ++a) {
                                    for (int b = 0; b < mj; ++b) {
                                        float c6ab = (float)c6[a * MAXC + b];
                                        if (!(c6ab > 0.f)) continue;
                                        float di = (float)cri[a] - (float)cn_i,
                                              dj = (float)crj[b] - (float)cn_j;
                                        float r = di * di + dj * dj;
                                        if (r < rsave) {
                                            rsave = r;
                                            c6mem = c6ab;
                                        }
                                        double w = exp((double)K3 * (double)r);
                                        num += c6ab * w;
                                        den += w;
                                        double dwa = w * 2.0 * (double)K3 *
                                                     ((double)cn_i - (double)cri[a]);
                                        dnum += c6ab * dwa;
                                        dden += dwa;
                                    }
                                }
                                if (den > 1e-99) {
                                    double rc = 1.0 / den;
                                    double c = num * rc;
                                    C6 = (real)c;
                                    dC6i = (real)(rc * (dnum - c * dden));
                                } else {
                                    C6 = (real)c6mem;
                                    dC6i = 0;
                                }
                            }
#else
                        real wj[MAXC] = {wj2.x, wj2.y, wj2.z, wj2.w, wj3.x};
                        const real* c6 = c6row + (size_t)tj * MAXC * MAXC;
                        real num = 0, dnum = 0;
                        if (VI) {
#if CUDAD3_PROF == 5
#pragma unroll
                            for (int b = 0; b < MAXC; ++b) {
                                num = rfma(wi[b], wj[b], num);
                                dnum = rfma(dwi[b], wj[b], dnum);
                            }
#else
                            constexpr int NB =
                                W4 ? MAXC - 1
                                   : MAXC;
                            if (VR == 1) {
#pragma unroll
                                for (int b = 0; b < NB; ++b) {
                                    num = rfma(vr[b], wj[b], num);
                                    dnum = rfma(dvr[b], wj[b], dnum);
                                }
                            } else if (VR == 2) {
                                bool s1 = tj == 1;
#pragma unroll
                                for (int b = 0; b < NB; ++b) {
                                    num = rfma(s1 ? vr[b] : vr2[b], wj[b], num);
                                    dnum = rfma(s1 ? dvr[b] : dvr2[b], wj[b], dnum);
                                }
                            } else {
                                const real* vj = vsm +
                                                 (size_t)(tj - 1) * MAXC * TPB +
                                                 threadIdx.x;
                                const real* dvj = dvsm +
                                                  (size_t)(tj - 1) * MAXC * TPB +
                                                  threadIdx.x;
#pragma unroll
                                for (int b = 0; b < NB; ++b) {
                                    num = rfma(vj[b * TPB], wj[b], num);
                                    dnum = rfma(dvj[b * TPB], wj[b], dnum);
                                }
                            }
#endif
                        } else if constexpr (LINE) {
                            if (tj != tj_cur) {
                                tj_cur = tj;
                                const row4* c4 =
                                    (const row4*)(c6line + (size_t)tj * C6ROW);
                                row4 q0 = c4[0], q1 = c4[1], q2 = c4[2], q3 = c4[3],
                                     q4 = c4[4], q5 = c4[5], q6 = c4[6];
                                const real cc[28] = {
                                    q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z,
                                    q1.w, q2.x, q2.y, q2.z, q2.w, q3.x, q3.y,
                                    q3.z, q3.w, q4.x, q4.y, q4.z, q4.w, q5.x,
                                    q5.y, q5.z, q5.w, q6.x, q6.y, q6.z, q6.w};
                                rowc0 = cc[25];
                                rowc1 = cc[26];
                                rowc2 = cc[27];
#pragma unroll
                                for (int b = 0; b < MAXC; ++b) {
                                    real v = 0, dv = 0;
#pragma unroll
                                    for (int a = 0; a < MAXC; ++a) {
                                        v = rfma(cc[a * MAXC + b], wi[a], v);
                                        dv = rfma(cc[a * MAXC + b], dwi[a], dv);
                                    }
                                    vl[b] = v;
                                    dvl[b] = dv;
                                }
                            }
#pragma unroll
                            for (int b = 0; b < MAXC; ++b) {
                                num = rfma(vl[b], wj[b], num);
                                dnum = rfma(dvl[b], wj[b], dnum);
                            }
                        } else {
#pragma unroll
                            for (int a = 0; a < MAXC; ++a) {
                                real acc = 0;
#pragma unroll
                                for (int b = 0; b < MAXC; ++b)
                                    acc = rfma((real)c6[a * MAXC + b], wj[b], acc);
                                num = rfma(wi[a], acc, num);
                                dnum = rfma(dwi[a], acc, dnum);
                            }
                        }
                        if (W4) {
                            if (w4fast || CUDAD3_NOFALLBACK ||
                                t_i + wj3.z > (real)FALLBACK_LOG) {
                                C6 = num * swi_rc;
                                dC6i = swi_rc * rfma(C6, -sdwi, dnum);
                            } else {
                                C6 = (real)c6[astar_i * MAXC + astar_j];
                                dC6i = 0;
                            }
                        } else {
                            real den = swi * wj3.y;
                            if (CUDAD3_NOFALLBACK ||
                                t_i + wj3.z > (real)FALLBACK_LOG) {
                                real den_rc = rrcp(den);
                                C6 = num * den_rc;
                                dC6i = den_rc * rfma(C6, -sdwi * wj3.y, dnum);
                            } else {
                                C6 = (real)c6[astar_i * MAXC + astar_j];
                                dC6i = 0;
                            }
                        }
#endif
                                        if (DAMP == 1) {
#if CUDAD3_TABSM
                                            real s8r42x3 =
                                                VI ? r42row[tj]
                                                   : (real)s8 * r42row[tj];
                                            real R0_6 = r06row[tj],
                                                 R0_8 = r08row[tj];
#else
                                real r42x3, R0_6, R0_8;
                                if constexpr (LINE) {
                                    r42x3 = rowc0;
                                    R0_6 = rowc1;
                                    R0_8 = rowc2;
                                } else {
                                    r42x3 = (real)r42row[tj];
                                    R0_6 = (real)r06row[tj];
                                    R0_8 = (real)r08row[tj];
                                }
                                real s8r42x3 = (real)s8 * r42x3;
#endif
#if CUDAD3_FASTDIV
                                            real r_rc = rrsqrt(r2);
                                            real r = r2 * r_rc, r5 = r2 * r2 * r,
                                                 r7 = r5 * r2;
                                            real d6 = rfma(r5, r, R0_6),
                                                 d8 = rfma(r7, r, R0_8);
                                            real rc68 = rrcp(d6 * d8);
                                            real t6 = d8 * rc68, t8 = d6 * rc68;
#else
                                real r = rsqrt_(r2), r5 = r2 * r2 * r, r7 = r5 * r2;
                                real t6 = (real)1 / rfma(r5, r, R0_6),
                                     t8 = (real)1 / rfma(r7, r, R0_8);
                                real r_rc = (real)1 / r;
#endif
                                            real t6s = t6 * t6, t8s = t8 * t8;
                                            real x1 =
                                                -C6 *
                                                rfma((real)8 * s8r42x3 * r7, t8s,
                                                     (real)6 * (real)s6 * r5 * t6s);
#if CUDAD3_NOVIR && CUDAD3_PREC == 0
                                            px = __fmul_rn(x1 * rx, r_rc);
                                            py = __fmul_rn(x1 * ry, r_rc);
                                            pz = __fmul_rn(
                                                x1 * rz,
                                                r_rc);
#else
                                px = x1 * rx * r_rc;
                                py = x1 * ry * r_rc;
                                pz = x1 * rz * r_rc;
#endif
                                            dc6_rest =
                                                rfma(s8r42x3, t8, (real)s6 * t6);
                                        } else if (DAMP == 3) {
                                            real q;
                                            zerom_damp(r2, (real)zu1row[tj],
                                                       (real)zu2row[tj],
                                                       (real)zbrow[tj], (real)s6,
                                                       (real)s8 * (real)r42zrow[tj],
                                                       dc6_rest, q,
                                                       [](real x) { return rrcp(x); });
                                            real x1 = C6 * q;
                                            px = x1 * rx;
                                            py = x1 * ry;
                                            pz = x1 * rz;
                                        } else {
                                            real r42 = (real)r42zrow[tj],
                                                 ua1 = (real)zu1row[tj],
                                                 ua2 = (real)zu2row[tj];
                                            real s8r42 = (real)s8 * r42;
                                            real r_rc = rrsqrt(r2);
                                            real u1 = ua1 * r_rc;
                                            real t6 = u1 * u1;
                                            t6 *= u1;
                                            t6 *= t6;
                                            t6 *= u1;
                                            t6 *= t6;
                                            real damp6 =
                                                (real)1 / rfma(t6, (real)6, (real)1);
                                            real u2 = ua2 * r_rc;
                                            real t8 = u2 * u2;
                                            t8 *= t8;
                                            t8 *= t8;
                                            t8 *= t8;
                                            real damp8 =
                                                (real)1 / rfma(t8, (real)6, (real)1);
                                            real r2_rc = r_rc * r_rc,
                                                 r6_rc = r2_rc * r2_rc * r2_rc,
                                                 r8_rc = r6_rc * r2_rc;
                                            real x1 =
                                                (real)6 * C6 * r8_rc *
                                                rfma(r2_rc,
                                                     s8r42 * damp8 *
                                                         rfma((real)3 * (real)alp8 *
                                                                  t8,
                                                              damp8, (real)-4),
                                                     (real)s6 * damp6 *
                                                         rfma((real)alp6 * t6, damp6,
                                                              (real)-1));
                                            px = x1 * rx;
                                            py = x1 * ry;
                                            pz = x1 * rz;
                                            dc6_rest =
                                                r6_rc * rfma((real)3 * r2_rc,
                                                             s8r42 * damp8,
                                                             (real)s6 * damp6);
                                        }
                                    }
#if CUDAD3_ATOMICS == 1
                                    {
                                        atomicAdd(&gacc[0],
                                                  -0.5 * (double)(dc6_rest * C6));
                                        atomicAdd(&gacc[1], 0.5 * (double)(px * rx));
                                        atomicAdd(&gacc[2], 0.5 * (double)(py * ry));
                                        atomicAdd(&gacc[3], 0.5 * (double)(pz * rz));
                                        atomicAdd(&gacc[4], 0.5 * (double)(px * ry));
                                        atomicAdd(&gacc[5], 0.5 * (double)(px * rz));
                                        atomicAdd(&gacc[6], 0.5 * (double)(py * rz));
                                        double* pf = part + (size_t)o * 5;
                                        atomicAdd(&pf[0], -(double)px);
                                        atomicAdd(&pf[1], -(double)py);
                                        atomicAdd(&pf[2], -(double)pz);
                                        atomicAdd(&pf[4], (double)(dc6_rest * dC6i));
                                    }
#else
#if !CUDAD3_NOVIR
                        v0 += px * rx;
                        v1 += py * ry;
                        v2 += pz * rz;
                        v3 += px * ry;
                        v4 += px * rz;
                        v5 += py * rz;
#endif
                        fx -= px;
                        fy -= py;
                        fz -= pz;
                        e -= dc6_rest * C6;
                        dd += dc6_rest * dC6i;
#endif
                                }
#if CUDAD3_ATOMICS == 2
                    if (active) {
                        atomicAdd(&gacc[0], 0.5 * (double)e);
                        atomicAdd(&gacc[1], 0.5 * (double)v0);
                        atomicAdd(&gacc[2], 0.5 * (double)v1);
                        atomicAdd(&gacc[3], 0.5 * (double)v2);
                        atomicAdd(&gacc[4], 0.5 * (double)v3);
                        atomicAdd(&gacc[5], 0.5 * (double)v4);
                        atomicAdd(&gacc[6], 0.5 * (double)v5);
                        double* pf = part + (size_t)o * 5;
                        atomicAdd(&pf[0], (double)fx);
                        atomicAdd(&pf[1], (double)fy);
                        atomicAdd(&pf[2], (double)fz);
                        atomicAdd(&pf[4], (double)dd);
                    }
#else
                    gx += fx;
                    gy += fy;
                    gz += fz;
                    ge += e;
                    gd += dd;
                    g0 += v0;
                    g1 += v1;
                    g2 += v2;
                    g3 += v3;
                    g4 += v4;
                    g5 += v5;
#endif
                    if ((++ntile & (FLUSH_TILES - 1)) == 0) {
                        Fx += gx;
                        Fy += gy;
                        Fz += gz;
                        E += ge;
                        D += gd;
                        V0 += g0;
                        V1 += g1;
                        V2 += g2;
                        V3 += g3;
                        V4 += g4;
                        V5 += g5;
                        gx = gy = gz = ge = gd = g0 = g1 = g2 = g3 = g4 = g5 = 0;
                    }
                }
                __syncthreads();
            }
            if (active) {
                Fx += gx;
                Fy += gy;
                Fz += gz;
                E += ge;
                D += gd;
                V0 += g0;
                V1 += g1;
                V2 += g2;
                V3 += g3;
                V4 += g4;
                V5 += g5;
                gx = gy = gz = ge = gd = g0 = g1 = g2 = g3 = g4 = g5 = 0;
                ntile = 0;
            }
            __syncthreads();
        }
#if CUDAD3_ATOMICS
        if (active && s != 0) {
            double* pp = part + ((size_t)s * nown + o) * 5;
            pp[0] = 0;
            pp[1] = 0;
            pp[2] = 0;
            pp[3] = 0;
            pp[4] = 0;
        }
#else
        if (active) {
            double* pp = part + ((size_t)s * nown + o) * 5;
            pp[0] = Fx;
            pp[1] = Fy;
            pp[2] = Fz;
            pp[3] = 0.5 * E;
            pp[4] = D;
        }
#endif
#if CUDAD3_NOVIR
        if (threadIdx.x < 6)
            part_vir[((size_t)s * nblk + wk) * 6 + threadIdx.x] = 0.0;
#else
        double v[6] = {0.5 * V0, 0.5 * V1, 0.5 * V2, 0.5 * V3, 0.5 * V4, 0.5 * V5};
        if (!active)
            for (int k = 0; k < 6; ++k) v[k] = 0.0;
        for (int k = 0; k < 6; ++k)
            for (int off = 16; off > 0; off >>= 1)
                v[k] += __shfl_down_sync(0xffffffffu, v[k], off);
        if ((threadIdx.x & 31) == 0)
            for (int k = 0; k < 6; ++k) red[k][threadIdx.x >> 5] = v[k];
        __syncthreads();
        if (threadIdx.x < 6) {
            double a = 0;
            for (int w = 0; w < TPB / 32; ++w) a += red[threadIdx.x][w];
            part_vir[((size_t)s * nblk + wk) * 6 + threadIdx.x] = a;
        }
#endif
        __syncthreads();
    }
}
