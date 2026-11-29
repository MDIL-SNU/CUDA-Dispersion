
__global__ void k_gather_dedcn(int N, const int* __restrict__ sidx,
                               const real* __restrict__ dedcn,
                               real2* __restrict__ rc) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    rc[p].y = dedcn[sidx[p]];
}

template <bool FD>
__global__ void __launch_bounds__(TPB, CUDAD3_MINBLOCKS)
    k_cngrad(Geom g, int noff, int K, int S, const int* __restrict__ nwork,
             const int* __restrict__ blk2cell, const int* __restrict__ blk2chunk,
             const int* __restrict__ ostart, const int* __restrict__ oend,
             const int* __restrict__ osorted, const float4* __restrict__ x,
             const float4* __restrict__ xl, const double3* __restrict__ xd,
             const int* __restrict__ type, const real* __restrict__ rcov,
             const real* __restrict__ dedcn, const int* __restrict__ cstart,
             const int* __restrict__ cend, const float4* __restrict__ r1,
             const float4* __restrict__ r1l, const double3* __restrict__ r1d,
             const real2* __restrict__ rc, float cnthr, real rcut,
             double* __restrict__ part, double* __restrict__ part_vir, int nown,
             int nblk) {
    __shared__ TileCN TL;
    __shared__ double red[6][TPB / 32];
    __shared__ CandChunk C;
#if !CUDAD3_MIRROR
    __shared__ typename ChunkScan::TempStorage tmp;
#endif
#if CUDAD3_PREC == 0
    __shared__ float3 Tl[OFFCHUNK];
#else
    float3* Tl = nullptr;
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
#else
        const float4 xil = xl[i];
#endif
        real rcov_i = rcov[type[i]];
        const int self_tag = CUDAD3_SELF_TAG(i, type[i]);
        real dd_i = dedcn[i];
        int h2 = ob.cell / (g.n0 * g.n1), h1 = (ob.cell / g.n0) % g.n1,
            h0 = ob.cell % g.n0;
        double Fx = 0, Fy = 0, Fz = 0, V0 = 0, V1 = 0, V2 = 0, V3 = 0, V4 = 0,
               V5 = 0;
        real gx = 0, gy = 0, gz = 0, g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0;
        int ntile = 0;
        for (int c = cb; c < ce; ++c) {
            int qb = c * K, qe = min(noff, qb + K);
#if CUDAD3_MIRROR
            int total = build_chunk(g, h0, h1, h2, qb, qe, cstart, cend, C, Tl);
#else
            int total = build_chunk(g, h0, h1, h2, qb, qe, cstart, cend, C, tmp, Tl);
#endif
            for (int t0 = 0; t0 < total; t0 += TILE) {
                int nt = min(TILE, total - t0);
                for (int k = threadIdx.x; k < nt; k += TPB) {
                    int p, l;
                    locate(C, qe - qb, t0 + k, cstart, p, l);
#if CUDAD3_MIRROR
                    if (p < 0) CUDAD3_DUMMY_SLOT(k)
#endif
                    real2 cj = rc[p];
                    TL.r1[k] = tile_pos(r1, r1l, p, C.T[l], Tl, l, TL, k);
                    TL.rcov[k] = cj.x;
                    TL.dedcn[k] = cj.y;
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
                    real fx = 0, fy = 0, fz = 0, v0 = 0, v1 = 0, v2 = 0, v3 = 0,
                         v4 = 0, v5 = 0;
                    unsigned msk[TILE / 32];
                    for (int w = 0; w < TILE / 32; ++w) {
                        unsigned m = 0;
                        int base = w * 32;
                        if (base < nt) {
#pragma unroll 8
                            for (int b = 0; b < 32; ++b) {
                                int jj = base + b;
                                float4 xj = TL.r1[jj];
                                float rxf = xj.x - xi.x, ryf = xj.y - xi.y,
                                      rzf = xj.z - xi.z;
                                float r2f = rxf * rxf + ryf * ryf + rzf * rzf;
                                bool hit = (jj < nt) && (r2f < cnthr) &&
                                           !(__float_as_int(xj.w) == self_tag &&
                                             r2f == 0.f);
                                m |= (hit ? 1u : 0u) << b;
                            }
                        }
                        msk[w] = m;
                    }
#if CUDAD3_COMPACT
                    for (int w = 0; w < TILE / 32; ++w)
                        for (unsigned m = msk[w]; m; m &= m - 1) {
                            int jj = w * 32 + (__ffs(m) - 1);
#else
                    for (int jj = 0; jj < TILE; ++jj) {
                        if (!((msk[jj >> 5] >> (jj & 31)) & 1u)) continue;
#endif
                            HIT_DISTANCE_CN(TL, jj)
                            real rr = rcov_i + TL.rcov[jj];
                            real r_rc = rrsqrt(r2);
                            real x1;
                            if constexpr (FD) {
                                x1 = fd3_dcn(rr, r2, r_rc, rcut) *
                                     (dd_i + TL.dedcn[jj]);
                            } else {
                                real ex = rexp((real)-K1 * (rr * r_rc - (real)1));
                                real unit_rc =
                                    rrcp(r2 * (ex + (real)1) * (ex + (real)1));
                                x1 = ((real)-K1 * rr * ex * unit_rc) *
                                     (dd_i + TL.dedcn[jj]);
                            }
                            real px = x1 * rx * r_rc, py = x1 * ry * r_rc,
                                 pz = x1 * rz * r_rc;
                            v0 += px * rx;
                            v1 += py * ry;
                            v2 += pz * rz;
                            v3 += px * ry;
                            v4 += px * rz;
                            v5 += py * rz;
                            fx -= px;
                            fy -= py;
                            fz -= pz;
                        }
                    gx += fx;
                    gy += fy;
                    gz += fz;
                    g0 += v0;
                    g1 += v1;
                    g2 += v2;
                    g3 += v3;
                    g4 += v4;
                    g5 += v5;
                    if ((++ntile & (FLUSH_TILES - 1)) == 0) {
                        Fx += gx;
                        Fy += gy;
                        Fz += gz;
                        V0 += g0;
                        V1 += g1;
                        V2 += g2;
                        V3 += g3;
                        V4 += g4;
                        V5 += g5;
                        gx = gy = gz = g0 = g1 = g2 = g3 = g4 = g5 = 0;
                    }
                }
                __syncthreads();
            }
            if (active) {
                Fx += gx;
                Fy += gy;
                Fz += gz;
                V0 += g0;
                V1 += g1;
                V2 += g2;
                V3 += g3;
                V4 += g4;
                V5 += g5;
                gx = gy = gz = g0 = g1 = g2 = g3 = g4 = g5 = 0;
                ntile = 0;
            }
            __syncthreads();
        }
        if (active) {
            double* pp = part + ((size_t)s * nown + o) * 5;
            pp[0] = Fx;
            pp[1] = Fy;
            pp[2] = Fz;
            pp[3] = 0.0;
            pp[4] = 0.0;
        }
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
        __syncthreads();
    }
}

#if CUDAD3_PREC == 0

template <bool FD>
__global__ void __launch_bounds__(N3_WPB * 32, CUDAD3_N3_MINB_GR)
    k_cngrad_n3(Geom g, N3Par np, const int* __restrict__ nitems_p,
                const int2* __restrict__ grp,
                const unsigned long long* __restrict__ skey,
                const int* __restrict__ cstart, const int* __restrict__ cend,
                const float4* __restrict__ r1, const float4* __restrict__ r1l,
                const real2* __restrict__ rc, float cnthr, float rcut,
                unsigned long long* __restrict__ facc,
                unsigned long long* __restrict__ vacc, int* __restrict__ counter,
                int rank, int nranks) {
    __shared__ N3Ws ws_[N3_WPB];
    const int lane = threadIdx.x & 31;
    N3Ws& W = ws_[threadIdx.x >> 5];
    for (int k = lane; k < 64; k += 32) {
        W.ring[k].x = make_float4(0.f, 0.f, 0.f, 0.f);
        W.ring[k].l = W.ring[k].x;
        W.ring[k].c = make_float2(0.f, 0.f);
        W.ring[k].qt = -1;
    }
    __syncwarp();
    const unsigned lt = (1u << lane) - 1u;
    const int lr = lane & 7;
    const int comp = (lr & 2) ? 2 : ((lr & 4) ? 1 : 0);
    const bool leadA = lr == 0 || lr == 4 || lr == 2,
               leadB = lr == 1 || lr == 5 || lr == 3;
    const int nitems = *nitems_p;
    for (int it = rank + nranks * n3_next(counter); it < nitems;
         it = rank + nranks * n3_next(counter)) {
        N3Item I;
        n3_item(g, np, it, grp, skey, I);
        const int p = I.pmin + lane;
        const bool act = p < I.pend;
        const int pa = act ? p : 0x7fffffff;
        const float4 xi = r1[act ? p : I.pmin], xil = r1l[act ? p : I.pmin];
        const real2 ci = rc[act ? p : I.pmin];
        const float rci = ci.x, ddi = ci.y;
        float3 lo, hi;
        n3_box(xi, lo, hi);
        unsigned long long AX = 0, AY = 0, AZ = 0;
        float fx = 0.f, fy = 0.f, fz = 0.f;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f, v4 = 0.f, v5 = 0.f;
        float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f, w4 = 0.f, w5 = 0.f;
        int ngrp = 0;
        n3_stream<true>(
            g, np, I, W, lane, lt, lo, hi, cstart, cend, r1, r1l, rc, [&](int head) {
#if CUDAD3_N3_X == 13
                fx += W.ring[head & 63].c.x;
                return;
#endif
                float px[8], py[8], pz[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const N3Slot& S = W.ring[(head + t) & 63];
                    const float4 xs = S.x, ls = S.l;
                    const float2 cs = S.c;
                    const float lx = ls.x - xil.x, ly = ls.y - xil.y,
                                lz = ls.z - xil.z;
                    real rx = (xs.x - xi.x) + lx, ry = (xs.y - xi.y) + ly,
                         rz = (xs.z - xi.z) + lz;
                    real r2 = rx * rx + ry * ry + rz * rz;
                    const bool hit = r2 < cnthr && S.qt > pa;
                    real rr = rci + cs.x;
                    real r_rc, x1;
                    if constexpr (FD) {
                        r_rc = rrsqrt(r2);
                        x1 = fd3_dcn(rr, r2, r_rc, rcut) * (ddi + cs.y);
                    } else {
                        r_rc = n3_rsq(r2);
                        real ex = n3_expk(rr * r_rc - 1.f);
                        real unit_rc = n3_rcp(r2 * (ex + 1.f) * (ex + 1.f));
                        x1 = ((real)-K1 * rr * ex * unit_rc) * (ddi + cs.y);
                    }
                    const real sr = hit ? x1 * r_rc : 0.f;
                    px[t] = sr * rx;
                    py[t] = sr * ry;
                    pz[t] = sr * rz;
                    v0 += px[t] * rx;
                    v1 += py[t] * ry;
                    v2 += pz[t] * rz;
                    v3 += px[t] * ry;
                    v4 += px[t] * rz;
                    v5 += py[t] * rz;
                    fx -= px[t];
                    fy -= py[t];
                    fz -= pz[t];
                }
#if CUDAD3_N3_X != 11
                const float sA = n3_rs4v(px, py, pz, lane),
                            sB = n3_rs4v(px + 4, py + 4, pz + 4, lane);
                const bool b = !leadA;
                const float sum = b ? sB : sA;
                const int sl = head + (b ? 4 : 0) + (lane >> 3);
                if ((leadA || leadB) && sum != 0.f)
                    atomicAdd(&facc[3 * __float_as_int(W.ring[sl & 63].x.w) + comp],
                              n3_fix(sum, N3_SF));
#endif
                if (++ngrp == N3_FLUSH) {
                    AX += n3_fix(fx, N3_SF);
                    AY += n3_fix(fy, N3_SF);
                    AZ += n3_fix(fz, N3_SF);
                    fx = fy = fz = 0.f;
                    w0 += v0;
                    w1 += v1;
                    w2 += v2;
                    w3 += v3;
                    w4 += v4;
                    w5 += v5;
                    v0 = v1 = v2 = v3 = v4 = v5 = 0.f;
                    ngrp = 0;
                }
            });
        AX += n3_fix(fx, N3_SF);
        AY += n3_fix(fy, N3_SF);
        AZ += n3_fix(fz, N3_SF);
        w0 += v0;
        w1 += v1;
        w2 += v2;
        w3 += v3;
        w4 += v4;
        w5 += v5;
        if (act) {
            if (AX) atomicAdd(&facc[3 * p], AX);
            if (AY) atomicAdd(&facc[3 * p + 1], AY);
            if (AZ) atomicAdd(&facc[3 * p + 2], AZ);
        }
        float w[6] = {w0, w1, w2, w3, w4, w5};
#pragma unroll
        for (int c = 0; c < 6; ++c)
#pragma unroll
            for (int o = 16; o; o >>= 1)
                w[c] += __shfl_xor_sync(0xffffffffu, w[c], o);
        float wl = lane == 0   ? w[0]
                   : lane == 1 ? w[1]
                   : lane == 2 ? w[2]
                   : lane == 3 ? w[3]
                   : lane == 4 ? w[4]
                               : w[5];
        if (lane < 6 && wl != 0.f) atomicAdd(&vacc[lane], n3_fix(wl, N3_SV));
    }
}

#endif
