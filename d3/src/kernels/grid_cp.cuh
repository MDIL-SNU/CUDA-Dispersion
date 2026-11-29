
constexpr int CPN = 8;
constexpr int CPSC = 8;
constexpr int CPTPB = 128;
constexpr int CPMAXT = 10, CPMAXT_FB = 4;
constexpr float CP_FAR = 1.0e5f;
constexpr float CP_FIXF = 70368744177664.0f;
constexpr double CP_IFIX = 1.0 / 70368744177664.0;
constexpr long long CP_LMAX = CUDAD3_TEST_LIMITS ? 1LL << 20 : INT_MAX;

constexpr double CP_VFIX =
    CUDAD3_TEST_LIMITS ? (double)(1LL << CP_VSHIFT_TEST) : 70368744177664.0;
__device__ __forceinline__ void cp_vadd(unsigned long long* v, int u, double t) {
    const long long q = __double2ll_rn(t * CP_VFIX);
    atomicAdd(v + u, (unsigned long long)q & 0xffffffffull);
    atomicAdd(v + 6 + u, (unsigned long long)(q >> 32));
}
__device__ __forceinline__ double cp_vget(const unsigned long long* v, int u) {
    const long long hi = (long long)v[6 + u] + (long long)(v[u] >> 32);
    return ((double)hi * 4294967296.0 + (double)(v[u] & 0xffffffffull)) *
           (1.0 / CP_VFIX);
}

constexpr int CPKDMAX = 512;
constexpr int CPKDT = 256;

constexpr int CP_EPJ = (CPN3_JH && !CPN3_HM) ? 2 : 1;

__host__ __device__ __forceinline__ int cp_kd_left(int k) {
    int s = (k + CPSC - 1) / CPSC;
    if (s > 1) {
        int sl = (s + 1) / 2;
        return (int)((long long)k * sl / s);
    }
    return (k + 1) / 2;
}
__device__ __forceinline__ void cp_sc_range(int k, int r, int& f, int& l) {
    int off = 0;
    while (true) {
        int s = (k + CPSC - 1) / CPSC;
        if (s == 1) {
            f = off;
            l = off + k;
            return;
        }
        int sl = (s + 1) / 2, kl = (int)((long long)k * sl / s);
        if (r < sl)
            k = kl;
        else {
            off += kl;
            k -= kl;
            r -= sl;
        }
    }
}

__device__ __forceinline__ unsigned cp_ord(float f) {
    unsigned i = __float_as_uint(f);
    return (i & 0x80000000u) ? ~i : (i | 0x80000000u);
}
__global__ void __launch_bounds__(CPKDT)
    k_cp_kd2(const int* __restrict__ cstart, const int* __restrict__ cend,
             const float4* __restrict__ x, const int* __restrict__ sin,
             int* __restrict__ sidx) {
    __shared__ float4 P[2][CPKDMAX];
    __shared__ int2 G[2][CPKDMAX];
    __shared__ unsigned long long K[CPKDMAX];
    __shared__ int Q[CPKDMAX];
    __shared__ unsigned B[CPKDMAX / CPN][6];
    __shared__ int any;
    const int c = blockIdx.x, lo0 = cstart[c], n = cend[c] - lo0;
    if (n <= CPN || n > CPKDMAX) {
        for (int e = threadIdx.x; e < n; e += CPKDT) sidx[lo0 + e] = sin[lo0 + e];
        return;
    }
    for (int e = threadIdx.x; e < n; e += CPKDT) {
        int a = sin[lo0 + e];
        float4 p = x[a];
        P[0][e] = make_float4(p.x, p.y, p.z, __int_as_float(a));
        G[0][e] = make_int2(0, n);
    }
    int cur = 0;
    for (int level = 0; level < 16; ++level) {
        if (threadIdx.x == 0) any = 0;
        __syncthreads();
        for (int e = threadIdx.x; e < n; e += CPKDT)
            if (G[cur][e].x == e) {
                const int b = e / CPN;
                B[b][0] = B[b][1] = B[b][2] = 0xffffffffu;
                B[b][3] = B[b][4] = B[b][5] = 0u;
            }
        __syncthreads();
        for (int e0 = 0; e0 < n; e0 += CPKDT) {
            const int e = e0 + threadIdx.x;
            int sgx = -1;
            float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
            if (e < n) {
                const int2 sg = G[cur][e];
                if (sg.y - sg.x > CPN) {
                    sgx = sg.x;
                    q = P[cur][e];
                }
            }
            if (sgx >= 0) any = 1;
            const unsigned peers = __match_any_sync(0xffffffffu, sgx);
            unsigned o[6] = {cp_ord(q.x), cp_ord(q.y), cp_ord(q.z),
                             cp_ord(q.x), cp_ord(q.y), cp_ord(q.z)};
            if (peers == 0xffffffffu) {
                if (sgx >= 0) {
                    o[0] = __reduce_min_sync(0xffffffffu, o[0]);
                    o[1] = __reduce_min_sync(0xffffffffu, o[1]);
                    o[2] = __reduce_min_sync(0xffffffffu, o[2]);
                    o[3] = __reduce_max_sync(0xffffffffu, o[3]);
                    o[4] = __reduce_max_sync(0xffffffffu, o[4]);
                    o[5] = __reduce_max_sync(0xffffffffu, o[5]);
                    if ((threadIdx.x & 31) == 0) {
                        const int b = sgx / CPN;
                        atomicMin(&B[b][0], o[0]);
                        atomicMin(&B[b][1], o[1]);
                        atomicMin(&B[b][2], o[2]);
                        atomicMax(&B[b][3], o[3]);
                        atomicMax(&B[b][4], o[4]);
                        atomicMax(&B[b][5], o[5]);
                    }
                }
            } else if (sgx >= 0) {
                const int b = sgx / CPN;
                atomicMin(&B[b][0], o[0]);
                atomicMin(&B[b][1], o[1]);
                atomicMin(&B[b][2], o[2]);
                atomicMax(&B[b][3], o[3]);
                atomicMax(&B[b][4], o[4]);
                atomicMax(&B[b][5], o[5]);
            }
        }
        __syncthreads();
        const int go = any;
        if (!go) break;
        auto dec = [](unsigned u) {
            return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
        };
        for (int e = threadIdx.x; e < n; e += CPKDT) {
            const int2 sg = G[cur][e];
            unsigned kc = 0u;
            if (sg.y - sg.x > CPN) {
                const int b = sg.x / CPN;
                float ex = dec(B[b][3]) - dec(B[b][0]),
                      ey = dec(B[b][4]) - dec(B[b][1]),
                      ez = dec(B[b][5]) - dec(B[b][2]);
                const float4 q = P[cur][e];
                kc = cp_ord((ex >= ey && ex >= ez) ? q.x : (ey >= ez ? q.y : q.z));
            }
            K[e] = ((unsigned long long)sg.x << 48) | ((unsigned long long)kc << 16) |
                   (unsigned long long)e;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < n; e += CPKDT) {
            const unsigned long long ke = K[e];
            const int2 sg = G[cur][e];
            int r = sg.x;
            for (int f = sg.x; f < sg.y; ++f) r += K[f] < ke;
            Q[r] = e;
        }
        __syncthreads();
        const int nx = cur ^ 1;
        for (int p = threadIdx.x; p < n; p += CPKDT) {
            const int q = Q[p];
            const int2 sg = G[cur][q];
            const int sz = sg.y - sg.x;
            P[nx][p] = P[cur][q];
            if (sz <= CPN) {
                G[nx][p] = sg;
                continue;
            }
            const int rank = p - sg.x, nl = CPN * cp_kd_left((sz + CPN - 1) / CPN);
            G[nx][p] =
                rank < nl ? make_int2(sg.x, sg.x + nl) : make_int2(sg.x + nl, sg.y);
        }
        __syncthreads();
        cur = nx;
    }
    for (int e = threadIdx.x; e < n; e += CPKDT)
        sidx[lo0 + e] = __float_as_int(P[cur][e].w);
}

__global__ void k_cp_cells(int ncell, const int* __restrict__ cstart,
                           const int* __restrict__ cend,
                           unsigned long long* __restrict__ cnt) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncell) return;
    int n = cend[c] - cstart[c];
    unsigned ncl = (unsigned)((n + CPN - 1) / CPN), nsc = (ncl + CPSC - 1) / CPSC;
    cnt[c] = ((unsigned long long)ncl << 32) | nsc;
}

__device__ __forceinline__ int cp_cell_of_cluster(
    int ncell, const unsigned long long* __restrict__ off, int cl) {
    int lo = 0, hi = ncell;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if ((int)(off[mid] >> 32) <= cl)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

__global__ void k_cp_clusters(int ncell, int NCmax, const int* __restrict__ cstart,
                              const int* __restrict__ cend,
                              const unsigned long long* __restrict__ off,
                              const unsigned long long* __restrict__ cnt,
                              const int* __restrict__ sidx,
                              const float4* __restrict__ x, int* __restrict__ perm,
                              float4* __restrict__ clbb, float4* __restrict__ hbb,
                              int* __restrict__ meta) {
    int cl = blockIdx.x * blockDim.x + threadIdx.x;
    if (cl == 0) {
        meta[0] = (int)((off[ncell - 1] >> 32) + (cnt[ncell - 1] >> 32));
        meta[1] =
            (int)((off[ncell - 1] & 0xffffffffu) + (cnt[ncell - 1] & 0xffffffffu));
    }
    if (cl >= NCmax) return;
    int NC = (int)((off[ncell - 1] >> 32) + (cnt[ncell - 1] >> 32));
    if (cl >= NC) return;
    int c = cp_cell_of_cluster(ncell, off, cl);
    int k = cl - (int)(off[c] >> 32);
    int p0 = cstart[c] + CPN * k, pe = cend[c];
    float3 lo[2], hi[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        lo[h] = make_float3(3e38f, 3e38f, 3e38f);
        hi[h] = make_float3(-3e38f, -3e38f, -3e38f);
    }
#pragma unroll
    for (int u = 0; u < CPN; ++u) {
        int a = (p0 + u < pe) ? sidx[p0 + u] : -1;
        perm[cl * CPN + u] = a;
        if (a >= 0) {
            float4 r = x[a];
            const int h = u >> 2;
            lo[h].x = fminf(lo[h].x, r.x);
            lo[h].y = fminf(lo[h].y, r.y);
            lo[h].z = fminf(lo[h].z, r.z);
            hi[h].x = fmaxf(hi[h].x, r.x);
            hi[h].y = fmaxf(hi[h].y, r.y);
            hi[h].z = fmaxf(hi[h].z, r.z);
        }
    }
    if (CPN3_JH || CPN3_HM)
        for (int h = 0; h < 2; ++h) {
            hbb[4 * cl + 2 * h] = make_float4(lo[h].x, lo[h].y, lo[h].z, 0.f);
            hbb[4 * cl + 2 * h + 1] = make_float4(hi[h].x, hi[h].y, hi[h].z, 0.f);
        }
    clbb[2 * cl] = make_float4(fminf(lo[0].x, lo[1].x), fminf(lo[0].y, lo[1].y),
                               fminf(lo[0].z, lo[1].z), 0.f);
    clbb[2 * cl + 1] = make_float4(fmaxf(hi[0].x, hi[1].x), fmaxf(hi[0].y, hi[1].y),
                                   fmaxf(hi[0].z, hi[1].z), 0.f);
}

__global__ void k_cp_scs(int ncell, int NSmax,
                         const unsigned long long* __restrict__ off,
                         const unsigned long long* __restrict__ cnt,
                         const float4* __restrict__ clbb, int4* __restrict__ sc,
                         float4* __restrict__ scbb, const int* __restrict__ meta) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= NSmax || s >= meta[1]) return;
    int lo = 0, hi = ncell;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if ((int)(off[mid] & 0xffffffffu) <= s)
            lo = mid;
        else
            hi = mid;
    }
    int c = lo;
    int r = s - (int)(off[c] & 0xffffffffu);
    int ncl = (int)(cnt[c] >> 32), nsc = (int)(cnt[c] & 0xffffffffu);
    int f, l;
    cp_sc_range(ncl, r, f, l);
    (void)nsc;
    int first = (int)(off[c] >> 32) + f;
    sc[s] = make_int4(first, l - f, c, 0);
    float4 a = clbb[2 * first], b = clbb[2 * first + 1];
    for (int k = 1; k < l - f; ++k) {
        float4 p = clbb[2 * (first + k)], q = clbb[2 * (first + k) + 1];
        a.x = fminf(a.x, p.x);
        a.y = fminf(a.y, p.y);
        a.z = fminf(a.z, p.z);
        b.x = fmaxf(b.x, q.x);
        b.y = fmaxf(b.y, q.y);
        b.z = fmaxf(b.z, q.z);
    }
    scbb[2 * s] = a;
    scbb[2 * s + 1] = b;
}

__global__ void k_cp_cellbb(int ncell, const unsigned long long* __restrict__ off,
                            const unsigned long long* __restrict__ cnt,
                            const float4* __restrict__ clbb,
                            float4* __restrict__ cellbb) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncell) return;
    int first = (int)(off[c] >> 32), ncl = (int)(cnt[c] >> 32);
    float4 a = make_float4(3e38f, 3e38f, 3e38f, 0.f),
           b = make_float4(-3e38f, -3e38f, -3e38f, 0.f);
    for (int k = 0; k < ncl; ++k) {
        float4 p = clbb[2 * (first + k)], q = clbb[2 * (first + k) + 1];
        a.x = fminf(a.x, p.x);
        a.y = fminf(a.y, p.y);
        a.z = fminf(a.z, p.z);
        b.x = fmaxf(b.x, q.x);
        b.y = fmaxf(b.y, q.y);
        b.z = fmaxf(b.z, q.z);
    }
    cellbb[2 * c] = a;
    cellbb[2 * c + 1] = b;
}

__device__ __forceinline__ float cp_gap2(float4 alo, float4 ahi, float4 blo,
                                         float4 bhi, float3 T) {
    float gx = fmaxf(0.f, fmaxf(blo.x + T.x - ahi.x, alo.x - (bhi.x + T.x)));
    float gy = fmaxf(0.f, fmaxf(blo.y + T.y - ahi.y, alo.y - (bhi.y + T.y)));
    float gz = fmaxf(0.f, fmaxf(blo.z + T.z - ahi.z, alo.z - (bhi.z + T.z)));
    return gx * gx + gy * gy + gz * gz;
}
typedef cub::BlockScan<int, CPTPB> CPScan;

template <bool FILL>
__global__ void __launch_bounds__(CPTPB)
    k_cp_list(const Geom* __restrict__ gp, int noff, int nch, int NSmax,
              const int* __restrict__ meta, const int4* __restrict__ sc,
              const float4* __restrict__ scbb, const float4* __restrict__ clbb,
              const float4* __restrict__ hbb, const float4* __restrict__ cellbb,
              const unsigned long long* __restrict__ off,
              const unsigned long long* __restrict__ cnt64, float rbb2,
              int* __restrict__ cnt, const int* __restrict__ loff,
              unsigned long long* __restrict__ list, long long cap) {
    __shared__ float4 ibb[2 * CPSC];
    __shared__ int qcum[CPTPB + 1], qJ0[CPTPB], qimg[CPTPB];
    __shared__ unsigned char qmap[CPTPB * 64];
    __shared__ float4 qT[CPTPB];
    __shared__ typename CPScan::TempStorage tmp;
    const Geom& g = *gp;
    const int NS = meta[1];
    const int s = blockIdx.x / nch, ch = blockIdx.x - s * nch;
    if (s >= NSmax) return;
    if (s >= NS) {
        if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
        return;
    }
    const int4 S = sc[s];
    const float4 slo = scbb[2 * s], shi = scbb[2 * s + 1];
    if (threadIdx.x < 2 * S.y) ibb[threadIdx.x] = clbb[2 * S.x + threadIdx.x];
    {
        const int h2 = S.z / (g.n0 * g.n1), h1 = (S.z / g.n0) % g.n1,
                  h0 = S.z % g.n0;
        const int q = ch * CPTPB + threadIdx.x;
        int J0 = 0, nJ = 0;
        float3 T = make_float3(0.f, 0.f, 0.f);
        int img[3] = {0, 0, 0};
        if (q < noff) {
            int w0 = 2 * g.m0 + 1, w1 = 2 * g.m1 + 1, qq = q, cc;
            int d0 = qq % w0 - g.m0;
            qq /= w0;
            int d1 = qq % w1 - g.m1, d2 = qq / w1 - g.m2;
            if (candidate(g, h0, h1, h2, d0, d1, d2, cc, T, img) &&
                cp_gap2(slo, shi, cellbb[2 * cc], cellbb[2 * cc + 1], T) <= rbb2) {
                int a = (int)(off[cc] >> 32), b = a + (int)(cnt64[cc] >> 32);
                J0 = max(a, S.x);
                nJ = max(0, b - J0);
            }
        }
        qJ0[threadIdx.x] = J0;
        qT[threadIdx.x] = make_float4(T.x, T.y, T.z, 0.f);
        qimg[threadIdx.x] =
            (img[0] + 128) | ((img[1] + 128) << 8) | ((img[2] + 128) << 16);
        int ex, tot;
        CPScan(tmp).ExclusiveSum(nJ, ex, tot);
        qcum[threadIdx.x] = ex;
        if (threadIdx.x == 0) qcum[CPTPB] = tot;
        if (tot <= CPTPB * 64)
            for (int u = 0; u < nJ; ++u) qmap[ex + u] = (unsigned char)threadIdx.x;
    }
    __syncthreads();
    const int C = qcum[CPTPB];
    if (!FILL) {
        if (threadIdx.x == 0) cnt[blockIdx.x] = CP_EPJ * C;
        return;
    }
    if ((long long)loff[blockIdx.x] + (long long)CP_EPJ * C > cap) return;
    long long base = (long long)loff[blockIdx.x], base0 = base;
    int n = 0;
    for (int r0 = 0; r0 < C; r0 += CPTPB) {
        const int c = r0 + threadIdx.x;
        unsigned m[2] = {0u, 0u};
        bool diag = false;
        int J = 0, pk = 0;
        if (c < C) {
            int lo;
            if (C <= CPTPB * 64)
                lo = qmap[c];
            else {
                int a = 0, b = CPTPB;
                while (b - a > 1) {
                    int mid = (a + b) >> 1;
                    if (qcum[mid] <= c)
                        a = mid;
                    else
                        b = mid;
                }
                lo = a;
            }
            J = qJ0[lo] + (c - qcum[lo]);
            pk = qimg[lo];
            const float4 T4 = qT[lo];
            const float3 T = make_float3(T4.x, T4.y, T4.z);
            const int i0 = (pk & 255) - 128, i1 = ((pk >> 8) & 255) - 128,
                      i2 = ((pk >> 16) & 255) - 128;
            const bool ipos = i2 > 0 || (i2 == 0 && (i1 > 0 || (i1 == 0 && i0 > 0)));
            const bool izero = i0 == 0 && i1 == 0 && i2 == 0;
            float4 blo = clbb[2 * J], bhi = clbb[2 * J + 1];
            if (cp_gap2(slo, shi, blo, bhi, T) <= rbb2) {
                for (int hh = 0; hh < ((CPN3_JH || CPN3_HM) ? 2 : 1); ++hh) {
                    if (CPN3_JH || CPN3_HM) {
                        blo = hbb[4 * J + 2 * hh];
                        bhi = hbb[4 * J + 2 * hh + 1];
                    }
                    for (int cI = 0; cI < S.y; ++cI) {
                        int I = S.x + cI;
                        if (!(I < J || (I == J && (ipos || izero)))) continue;
                        if (cp_gap2(ibb[2 * cI], ibb[2 * cI + 1], blo, bhi, T) >
                            rbb2)
                            continue;
                        m[hh] |= 1u << cI;
                        if (I == J && izero) diag = true;
                    }
                }
            }
        }
        const int ne = CPN3_HM ? ((m[0] | m[1]) != 0u) : (m[0] != 0u) + (m[1] != 0u);
        int ex, tot;
        CPScan(tmp).ExclusiveSum(ne, ex, tot);
        long long k = base + ex;
#if CPN3_HM
        if (m[0] | m[1]) {
            list[k] = (unsigned long long)J | ((unsigned long long)m[0] << 24) |
                      ((unsigned long long)m[1] << 32) |
                      ((unsigned long long)((pk & 255) - 96) << 40) |
                      ((unsigned long long)(((pk >> 8) & 255) - 96) << 46) |
                      ((unsigned long long)(((pk >> 16) & 255) - 96) << 52) |
                      ((unsigned long long)(diag ? 1 : 0) << 58);
            ++k;
        }
        for (int hh = 0; hh < 0; ++hh) {
#else
        for (int hh = 0; hh < 2; ++hh) {
#endif
            if (!m[hh]) continue;
            const unsigned long long JE =
                CPN3_JH ? 2ull * J + hh : (unsigned long long)J;
            list[k] = JE | ((unsigned long long)m[hh] << 28) |
                      ((unsigned long long)(pk & 255) << 36) |
                      ((unsigned long long)((pk >> 8) & 255) << 44) |
                      ((unsigned long long)((pk >> 16) & 255) << 52) |
                      ((unsigned long long)(diag ? 1 : 0) << 60);
            ++k;
        }
        base += tot;
        __syncthreads();
    }
    if (threadIdx.x == 0) cnt[blockIdx.x] = (int)(base - base0);
    (void)n;
}

__global__ void __launch_bounds__(1024)
    k_cp_plan1(const int* __restrict__ cnt, int nch, int* __restrict__ loff,
               int* __restrict__ meta, long long cap) {
    typedef cub::BlockScan<long long, 1024> Scan;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ long long run;
    const int nb = meta[1] * nch;
    if (threadIdx.x == 0) run = 0;
    __syncthreads();
    for (int c0 = 0; c0 < nb; c0 += 1024) {
        int b = c0 + threadIdx.x;
        long long v = b < nb ? cnt[b] : 0, ex, tot;
        Scan(tmp).ExclusiveSum(v, ex, tot);
        if (b < nb) loff[b] = (int)min(run + ex, CP_LMAX);
        __syncthreads();
        if (threadIdx.x == 0) run += tot;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        meta[6] = (int)min(run, CP_LMAX);
        meta[3] = (run > cap || run >= CP_LMAX) ? 1 : 0;
    }
}

__global__ void __launch_bounds__(1024)
    k_cp_plan2(const int* __restrict__ cnt, int nch, const int* __restrict__ loff,
               int4* __restrict__ work, long long wcap, int* __restrict__ nwork,
               int* __restrict__ meta, int nblk) {
    typedef cub::BlockScan<long long, 1024> Scan;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ long long run;
    const int nb = meta[1] * nch;
    const bool ovf0 = meta[3] != 0;
    if (threadIdx.x == 0) run = 0;
    __syncthreads();
    for (int c0 = 0; c0 < nb; c0 += 1024) {
        int b = c0 + threadIdx.x;
        long long v = (b < nb && !ovf0) ? cnt[b] : 0, ex, tot;
        Scan(tmp).ExclusiveSum(v, ex, tot);
        __syncthreads();
        if (threadIdx.x == 0) run += tot;
        __syncthreads();
    }
    long long total = run;
    int L = (int)min(256LL, max(16LL, total / (6LL * nblk)));
    __syncthreads();
    if (threadIdx.x == 0) run = 0;
    __syncthreads();
    for (int c0 = 0; c0 < nb; c0 += 1024) {
        int b = c0 + threadIdx.x;
        int n = (b < nb && !ovf0) ? cnt[b] : 0;
        long long k = (n + L - 1) / L, ex, tot;
        Scan(tmp).ExclusiveSum(k, ex, tot);
        if (b < nb) {
            int e0 = loff[b];
            for (int j = 0; j < k; ++j)
                if (run + ex + j < wcap)
                    work[run + ex + j] = make_int4(
                        b / nch, e0 + (int)((unsigned)n * (unsigned)j / (unsigned)k),
                        e0 + (int)((unsigned)n * (unsigned)(j + 1) / (unsigned)k),
                        0);
        }
        __syncthreads();
        if (threadIdx.x == 0) run += tot;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        long long nw = run;
        bool ovf = ovf0 || nw > wcap;
        *nwork = ovf ? 0 : (int)nw;
        meta[2] = (int)min(total, (long long)INT_MAX);
        meta[3] = ovf ? 1 : 0;
        meta[4] = L;
        meta[5] = (int)min(nw, (long long)INT_MAX);
    }
}
