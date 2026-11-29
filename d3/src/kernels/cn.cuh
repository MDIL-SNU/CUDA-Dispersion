
template <bool FD>
__global__ void __launch_bounds__(TPB, CUDAD3_MINBLOCKS)
    k_cn(Geom g, int noff, int K, int S, const int* __restrict__ nwork,
         const int* __restrict__ blk2cell, const int* __restrict__ blk2chunk,
         const int* __restrict__ ostart, const int* __restrict__ oend,
         const int* __restrict__ osorted, const float4* __restrict__ x,
         const float4* __restrict__ xl, const double3* __restrict__ xd,
         const int* __restrict__ type, const real* __restrict__ rcov,
         const int* __restrict__ cstart, const int* __restrict__ cend,
         const float4* __restrict__ r1, const float4* __restrict__ r1l,
         const double3* __restrict__ r1d, const real2* __restrict__ rc, float cnthr,
         real rcut, double* __restrict__ part_cn, int nown) {
    __shared__ TileCN TL;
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
        int h2 = ob.cell / (g.n0 * g.n1), h1 = (ob.cell / g.n0) % g.n1,
            h0 = ob.cell % g.n0;
        double CN = 0.0;
        for (int c = cb; c < ce; ++c) {
            int qb = c * K, qe = min(noff, qb + K);
#if CUDAD3_MIRROR
            int total = build_chunk(g, h0, h1, h2, qb, qe, cstart, cend, C, Tl);
#else
            int total = build_chunk(g, h0, h1, h2, qb, qe, cstart, cend, C, tmp, Tl);
#endif
            real cn = 0;
            for (int t0 = 0; t0 < total; t0 += TILE) {
                int nt = min(TILE, total - t0);
                for (int k = threadIdx.x; k < nt; k += TPB) {
                    int p, l;
                    locate(C, qe - qb, t0 + k, cstart, p, l);
#if CUDAD3_MIRROR
                    if (p < 0) CUDAD3_DUMMY_SLOT(k)
#endif
                    TL.r1[k] = tile_pos(r1, r1l, p, C.T[l], Tl, l, TL, k);
                    TL.rcov[k] = rc[p].x;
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
                    for (int w = 0; w < TILE / 32; ++w) {
                        unsigned m = 0;
                        int base = w * 32;
                        if (base < nt) {
#pragma unroll 8
                            for (int b = 0; b < 32; ++b) {
                                int jj = base + b;
                                float4 xj = TL.r1[jj];
                                float dx = xj.x - xi.x, dy = xj.y - xi.y,
                                      dz = xj.z - xi.z;
                                float r2f = dx * dx + dy * dy + dz * dz;
                                bool hit = (jj < nt) && (r2f <= cnthr) &&
                                           !(__float_as_int(xj.w) == self_tag &&
                                             r2f == 0.f);
                                m |= (hit ? 1u : 0u) << b;
                            }
                        }
                        for (; m; m &= m - 1) {
                            int jj = base + (__ffs(m) - 1);
                            HIT_DISTANCE_CN(TL, jj)
                            real rr = rcov_i + TL.rcov[jj];
#if CUDAD3_PREC == 0
                            if (!FD && r2 < CN_NEAR2 * rr * rr) {
                                float al, fl;
                                const float ah = df_near_a(xj_, lj_, xi, xil, rcov_i,
                                                           TL.rcov[jj], al);
                                const float fh = df_cn(ah, al, fl);
                                CN += (double)fh + (double)fl;
                                continue;
                            }
#endif
                            (void)rx;
                            (void)ry;
                            (void)rz;
                            if constexpr (FD)
                                cn += fd3_cn(rr, r2, rcut);
                            else
                                cn += rrcp(
                                    (real)1 +
                                    rexp((real)-K1 * (rr * rrsqrt(r2) - (real)1)));
                        }
                    }
                }
                __syncthreads();
            }
            CN += cn;
            __syncthreads();
        }
        if (active) part_cn[(size_t)s * nown + o] = CN;
        __syncthreads();
    }
}

#if CUDAD3_PREC == 0

__device__ __forceinline__ void n3_near_cn(N3Ws& W, int head, unsigned nm, int lane,
                                           float4 xi, float4 xil, float rci, int pmin,
                                           unsigned long long* __restrict__ acc) {
    const int cnt = __popc(nm);
    int off = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, off, o);
        if (lane >= o) off += v;
    }
    const int nn = __shfl_sync(0xffffffffu, off, 31);
    if (!nn) return;
    off -= cnt;
    for (unsigned m = nm; m; m &= m - 1)
        W.near[off++] = (unsigned char)(lane << 3 | (__ffs(m) - 1));
    __syncwarp();
    for (int b = 0; b < nn; b += 32) {
        const bool v = b + lane < nn;
        const int e = v ? W.near[b + lane] : 0, L = e >> 3;
        const float4 xa = make_float4(__shfl_sync(0xffffffffu, xi.x, L),
                                      __shfl_sync(0xffffffffu, xi.y, L),
                                      __shfl_sync(0xffffffffu, xi.z, L), 0.f),
                     la = make_float4(__shfl_sync(0xffffffffu, xil.x, L),
                                      __shfl_sync(0xffffffffu, xil.y, L),
                                      __shfl_sync(0xffffffffu, xil.z, L), 0.f);
        const float ra = __shfl_sync(0xffffffffu, rci, L);
        if (v) {
            const N3Slot& S = W.ring[(head + (e & 7)) & 63];
            float al, fl;
            const float ah = df_near_a(S.x, S.l, xa, la, ra, S.c.x, al),
                        fh = df_cn(ah, al, fl);
            const unsigned long long F = (unsigned long long)(
                __float2ll_rn(fh * N3_SCN) + __float2ll_rn(fl * N3_SCN));
            atomicAdd(&acc[pmin + L], F);
            atomicAdd(&acc[__float_as_int(S.x.w)], F);
        }
    }
    __syncwarp();
}

template <bool FD>
__global__ void __launch_bounds__(N3_WPB * 32, CUDAD3_N3_MINB_CN)
    k_cn_n3(Geom g, N3Par np, const int* __restrict__ nitems_p,
            const int2* __restrict__ grp,
            const unsigned long long* __restrict__ skey,
            const int* __restrict__ cstart, const int* __restrict__ cend,
            const float4* __restrict__ r1, const float4* __restrict__ r1l,
            const real2* __restrict__ rc, float cnthr, float rcut,
            unsigned long long* __restrict__ acc, int* __restrict__ counter, int rank,
            int nranks) {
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
    const int nitems = *nitems_p;
    for (int it = rank + nranks * n3_next(counter); it < nitems;
         it = rank + nranks * n3_next(counter)) {
        N3Item I;
        n3_item(g, np, it, grp, skey, I);
        N3P(0, 1);
        const int p = I.pmin + lane;
        const bool act = p < I.pend;
        const int pa =
            act ? p : 0x7fffffff;
        const float4 xi = r1[act ? p : I.pmin], xil = r1l[act ? p : I.pmin];
        const float rci = rc[act ? p : I.pmin].x;
        float3 lo, hi;
        n3_box(xi, lo, hi);
        unsigned long long CN = 0;
        float cn = 0.f;
        int ngrp = 0;
        n3_stream<false>(
            g, np, I, W, lane, lt, lo, hi, cstart, cend, r1, r1l, rc, [&](int head) {
#if CUDAD3_N3_X == 3
                cn += W.ring[head & 63].c.x;
                return;
#endif
                float f[8];
                unsigned nm = 0;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const N3Slot& S = W.ring[(head + t) & 63];
                    const float4 xs = S.x;
                    real rx = xs.x - xi.x, ry = xs.y - xi.y, rz = xs.z - xi.z;
                    real r2 = rx * rx + ry * ry + rz * rz;
                    const bool hit = r2 <= cnthr && S.qt > pa;
                    const float rr = rci + S.c.x;
                    const bool nr = !FD && r2 < CN_NEAR2 * rr * rr;
#if CUDAD3_N3_X == 2
                    const float fv = S.c.x * r2;
#else
                    float fv;
                    if constexpr (FD)
                        fv = fd3_cn(rr, r2, rcut);
                    else
                        fv = n3_rcp(1.f + n3_expk(rr * n3_rsq(r2) - 1.f));
#endif
                    nm |= (hit && nr) ? 1u << t : 0u;
                    f[t] = hit && !nr ? fv : 0.f;
                    cn += f[t];
#if CUDAD3_N3_PROF
                    {
                        unsigned hb = __ballot_sync(0xffffffffu, hit);
                        N3P(5, __popc(hb));
                    }
#endif
                }
                N3P(4, 8);
                n3_near_cn(W, head, nm, lane, xi, xil, rci, I.pmin, acc);
#if CUDAD3_N3_X != 1
                const float sA = n3_rs4(f[0], f[1], f[2], f[3], lane),
                            sB = n3_rs4(f[4], f[5], f[6], f[7], lane);
                const float sum = (lane & 4) ? sB : sA;
                const int sl = head + (lane & 4) + (lane >> 3);
                if ((lane & 3) == 0 && sum != 0.f)
                    atomicAdd(&acc[__float_as_int(W.ring[sl & 63].x.w)],
                              n3_fix(sum, N3_SCN));
#endif
                if (++ngrp == N3_FLUSH) {
                    CN += n3_fix(cn, N3_SCN);
                    cn = 0.f;
                    ngrp = 0;
                }
            });
        CN += n3_fix(cn, N3_SCN);
        if (act && CN) atomicAdd(&acc[p], CN);
    }
}

#endif
