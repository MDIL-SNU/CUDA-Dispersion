
constexpr int OFFCHUNK = 256;

constexpr int FLUSH_TILES = CUDAD3_FLUSH_TILES;

constexpr int NCHUNK_TARGET = CUDAD3_NCHUNK;

struct Slice {
    int q0, q1;
};

__device__ __forceinline__ void decode_offset(const Geom& g, int q, int& d0, int& d1,
                                              int& d2) {
    int w0 = 2 * g.m0 + 1, w1 = 2 * g.m1 + 1;
    d0 = q % w0 - g.m0;
    q /= w0;
    d1 = q % w1 - g.m1;
    q /= w1;
    d2 = q - g.m2;
}

__device__ __forceinline__ bool candidate(const Geom& g, int h0, int h1, int h2,
                                          int d0, int d1, int d2, int& cc, float3& T,
                                          int* img_out) {
    int c[3] = {h0 + d0, h1 + d1, h2 + d2}, n[3] = {g.n0, g.n1, g.n2},
        per[3] = {g.p0, g.p1, g.p2};
    int img[3];
    for (int d = 0; d < 3; ++d) {
        if (per[d]) {
            int q = c[d] >= 0 ? c[d] / n[d] : -((-c[d] - 1) / n[d] + 1);
            img[d] = q;
            c[d] -= q * n[d];
        } else {
            if (c[d] < 0 || c[d] >= n[d]) return false;
            img[d] = 0;
        }
    }
    cc = cell_of(g, c[0], c[1], c[2]);
    img_out[0] = img[0];
    img_out[1] = img[1];
    img_out[2] = img[2];
    T.x = img[0] * g.a0.x + img[1] * g.a1.x + img[2] * g.a2.x;
    T.y = img[0] * g.a0.y + img[1] * g.a1.y + img[2] * g.a2.y;
    T.z = img[0] * g.a0.z + img[1] * g.a1.z + img[2] * g.a2.z;
    return true;
}

#if CUDAD3_PREC == 0
__device__ __forceinline__ float3 image_lo(const Geom& g, const int* img, float3 T) {
    float lx, ly, lz;
    const float hx = df_image(img[0], img[1], img[2], g.a0.x, g.a1.x, g.a2.x, g.l0.x,
                              g.l1.x, g.l2.x, lx),
                hy = df_image(img[0], img[1], img[2], g.a0.y, g.a1.y, g.a2.y, g.l0.y,
                              g.l1.y, g.l2.y, ly),
                hz = df_image(img[0], img[1], img[2], g.a0.z, g.a1.z, g.a2.z, g.l0.z,
                              g.l1.z, g.l2.z, lz);
    return make_float3((hx - T.x) + lx, (hy - T.y) + ly, (hz - T.z) + lz);
}
#endif

struct OwnerBlock {
    int cell;
    int o_begin;
    int o_end;
};

__device__ __forceinline__ OwnerBlock owner_block(int bx, int maxchunk,
                                                  const int* __restrict__ ostart,
                                                  const int* __restrict__ oend) {
    OwnerBlock ob;
    ob.cell = bx / maxchunk;
    int chunk = bx % maxchunk;
    int s = ostart[ob.cell], e = oend[ob.cell];
    ob.o_begin = s + chunk * TPB;
    ob.o_end = min(e, ob.o_begin + TPB);
    return ob;
}

__device__ __forceinline__ void slice_chunks(int noff, int K, int S, int s, int& cb,
                                             int& ce) {
    int nchunk = (noff + K - 1) / K;
    cb = (int)((long long)nchunk * s / S);
    ce = (int)((long long)nchunk * (s + 1) / S);
}

__device__ __forceinline__ OwnerBlock work_block(int wk,
                                                 const int* __restrict__ blk2cell,
                                                 const int* __restrict__ blk2chunk,
                                                 const int* __restrict__ ostart,
                                                 const int* __restrict__ oend) {
    OwnerBlock ob;
    ob.cell = blk2cell[wk];
    int chunk = blk2chunk[wk];
    ob.o_begin = ostart[ob.cell] + chunk * TPB;
    ob.o_end = min(oend[ob.cell], ob.o_begin + TPB);
    return ob;
}

#if CUDAD3_MIRROR
constexpr int NGMAX = 32;
__device__ __forceinline__ void unpack_off(int v, int& d0, int& d1, int& d2) {
    d0 = (v & 255) - 128;
    d1 = ((v >> 8) & 255) - 128;
    d2 = ((v >> 16) & 255) - 128;
}
struct CandChunk {
    int cum[NGMAX + 1];
    int gfirst[NGMAX + 1];
    float inv[NGMAX];
    int cell[OFFCHUNK];
    int len[OFFCHUNK];
    float3 T[OFFCHUNK];
#if CUDAD3_PREC >= 1
    double3 Td[OFFCHUNK];
#endif
};
typedef cub::BlockScan<int, TPB> ChunkScan;

__device__ __forceinline__ int build_chunk(const Geom& g, int h0, int h1, int h2,
                                           int qb, int qe,
                                           const int* __restrict__ cstart,
                                           const int* __restrict__ cend,
                                           CandChunk& C, float3* Tl = nullptr) {
    int ng = qe - qb;
    int e0 = g.gstart[qb], ne = g.gstart[qe] - e0;
    int t = threadIdx.x, cc = 0, ln = -1, myg = 0;
    float3 T = make_float3(0.f, 0.f, 0.f);
    int img[3] = {0, 0, 0};
    for (int e = t; e < OFFCHUNK; e += TPB) C.len[e] = -1;
    __syncthreads();
    if (t < ne) {
        int d0, d1, d2;
        unpack_off(g.offs[e0 + t], d0, d1, d2);
        if (candidate(g, h0, h1, h2, d0, d1, d2, cc, T, img))
            ln = cend[cc] - cstart[cc];
        C.len[t] = ln;
        int lo = qb, hi = qe;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (g.gstart[mid] <= e0 + t)
                lo = mid;
            else
                hi = mid;
        }
        myg = lo - qb;
    }
    __syncthreads();
    if (t < 32) {
        int nv = 0, mx = 0;
        if (t < ng)
            for (int e = g.gstart[qb + t] - e0; e < g.gstart[qb + t + 1] - e0; ++e) {
                int l = C.len[e];
                if (l >= 0) {
                    ++nv;
                    mx = max(mx, l);
                }
            }
        int slots = nv * mx, sv = nv, ss = slots;
        for (int o = 1; o < 32; o <<= 1) {
            int a = __shfl_up_sync(0xffffffffu, sv, o),
                b = __shfl_up_sync(0xffffffffu, ss, o);
            if (t >= o) {
                sv += a;
                ss += b;
            }
        }
        if (t < ng) {
            C.gfirst[t] = sv - nv;
            C.cum[t] = ss - slots;
            C.inv[t] = nv ? 1.0f / (float)nv : 0.f;
        }
        if (t == ng - 1) {
            C.gfirst[ng] = sv;
            C.cum[ng] = ss;
        }
    }
    int rank = 0;
    if (t < ne && ln >= 0)
        for (int e = g.gstart[qb + myg] - e0; e < t; ++e)
            if (C.len[e] >= 0) ++rank;
    __syncthreads();
    if (t < ne && ln >= 0) {
        int w = C.gfirst[myg] + rank;
        C.cell[w] = cc;
        C.T[w] = T;
        C.len[w] = ln;
#if CUDAD3_PREC == 0
        if (Tl) Tl[w] = image_lo(g, img, T);
#endif
#if CUDAD3_PREC >= 1
        C.Td[w] =
            make_double3(img[0] * g.a0d[0] + img[1] * g.a1d[0] + img[2] * g.a2d[0],
                         img[0] * g.a0d[1] + img[1] * g.a1d[1] + img[2] * g.a2d[1],
                         img[0] * g.a0d[2] + img[1] * g.a1d[2] + img[2] * g.a2d[2]);
#endif
    }
    __syncthreads();
    return C.cum[ng];
}

__device__ __forceinline__ void locate(const CandChunk& C, int nq, int slot,
                                       const int* __restrict__ cstart, int& p,
                                       int& l) {
    int lo = 0, hi = nq;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (C.cum[mid] <= slot)
            lo = mid;
        else
            hi = mid;
    }
    int r = slot - C.cum[lo];
    int gf = C.gfirst[lo], G = C.gfirst[lo + 1] - gf;
    int k = (int)(((float)r + 0.5f) * C.inv[lo]);
    l = gf + (r - k * G);
    p = (k < C.len[l]) ? cstart[C.cell[l]] + k : -1;
}
#define CUDAD3_DUMMY_SLOT(k)                                             \
    {                                                                    \
        TL.r1[k] = make_float4(1e30f, 1e30f, 1e30f, __int_as_float(-1)); \
        continue;                                                        \
    }
#else
struct CandChunk {
    int cum[OFFCHUNK + 1];
    int cell[OFFCHUNK];
    float3 T[OFFCHUNK];
#if CUDAD3_PREC >= 1
    double3 Td[OFFCHUNK];
#endif
};

typedef cub::BlockScan<int, TPB> ChunkScan;

__device__ __forceinline__ int build_chunk(const Geom& g, int h0, int h1, int h2,
                                           int qb, int qe,
                                           const int* __restrict__ cstart,
                                           const int* __restrict__ cend,
                                           CandChunk& C,
                                           typename ChunkScan::TempStorage& tmp,
                                           float3* Tl = nullptr) {
    int n[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int l = threadIdx.x * 2 + k;
        int q = qb + l;
        int cnt = 0, cc = 0;
        float3 T = make_float3(0.f, 0.f, 0.f);
        int img[3] = {0, 0, 0};
        if (q < qe) {
            int d0, d1, d2;
            decode_offset(g, q, d0, d1, d2);
            if (candidate(g, h0, h1, h2, d0, d1, d2, cc, T, img))
                cnt = cend[cc] - cstart[cc];
        }
        n[k] = cnt;
        if (l < OFFCHUNK) {
            C.cell[l] = cc;
            C.T[l] = T;
#if CUDAD3_PREC == 0
            if (Tl) Tl[l] = image_lo(g, img, T);
#endif
#if CUDAD3_PREC >= 1
            C.Td[l] = make_double3(
                img[0] * g.a0d[0] + img[1] * g.a1d[0] + img[2] * g.a2d[0],
                img[0] * g.a0d[1] + img[1] * g.a1d[1] + img[2] * g.a2d[1],
                img[0] * g.a0d[2] + img[1] * g.a1d[2] + img[2] * g.a2d[2]);
#endif
        }
    }
    int ex[2];
    int total;
    ChunkScan(tmp).ExclusiveSum(n, ex, total);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int l = threadIdx.x * 2 + k;
        if (l < OFFCHUNK) C.cum[l] = ex[k];
    }
    if (threadIdx.x == 0) C.cum[OFFCHUNK] = total;
    __syncthreads();
    return total;
}

__device__ __forceinline__ void locate(const CandChunk& C, int nq, int slot,
                                       const int* __restrict__ cstart, int& p,
                                       int& l) {
    int lo = 0, hi = nq;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (C.cum[mid] <= slot)
            lo = mid;
        else
            hi = mid;
    }
    p = cstart[C.cell[lo]] + (slot - C.cum[lo]);
    l = lo;
}
#endif

struct TileCN {
    float4 r1[TILE];
    real rcov[TILE];
    real dedcn[TILE];
#if CUDAD3_PREC >= 1
    double3 r1d[TILE];
#else
    float4 r1l[TILE];
#endif
};
struct TileE {
    float4 r1[TILE];
    real4 w2[TILE];
    real4 w3[TILE];
#if CUDAD3_PREC >= 1
    double3 r1d[TILE];
#endif
};

__device__ __forceinline__ float4 tile_pos(const float4* __restrict__ r1,
                                           const float4* __restrict__ r1l, int p,
                                           float3 T, const float3* Tl, int l,
                                           TileCN& TL, int k) {
    float4 r = r1[p];
#if CUDAD3_PREC == 0
    const float4 a = r1l[p];
    const float3 t = Tl[l];
    float4 lo;
    r.x = df_add(r.x, T.x, a.x, t.x, lo.x);
    r.y = df_add(r.y, T.y, a.y, t.y, lo.y);
    r.z = df_add(r.z, T.z, a.z, t.z, lo.z);
    lo.w = 0.f;
    TL.r1l[k] = lo;
#else
    (void)r1l, (void)Tl, (void)l, (void)TL, (void)k;
    r.x += T.x;
    r.y += T.y;
    r.z += T.z;
#endif
    return r;
}

#if CUDAD3_PREC >= 1
#define HIT_DISTANCE(TL, jj)                                         \
    double rxd_ = TL.r1d[jj].x - xid.x, ryd_ = TL.r1d[jj].y - xid.y, \
           rzd_ = TL.r1d[jj].z - xid.z;                              \
    real rx = (real)rxd_, ry = (real)ryd_, rz = (real)rzd_;          \
    real r2 = (real)(rxd_ * rxd_ + ryd_ * ryd_ + rzd_ * rzd_);
#define HIT_DISTANCE_CN HIT_DISTANCE
#else
#define HIT_DISTANCE(TL, jj)                                      \
    float4 xj_ = TL.r1[jj];                                       \
    real rx = xj_.x - xi.x, ry = xj_.y - xi.y, rz = xj_.z - xi.z; \
    real r2 = rx * rx + ry * ry + rz * rz;
#define HIT_DISTANCE_CN(TL, jj)                                     \
    float4 xj_ = TL.r1[jj], lj_ = TL.r1l[jj];                       \
    real rx = (xj_.x - xi.x) + (lj_.x - xil.x),                     \
         ry = (xj_.y - xi.y) + (lj_.y - xil.y),                     \
         rz = (xj_.z - xi.z) + (lj_.z - xil.z);                     \
    real r2 = rx * rx + ry * ry + rz * rz;
#endif
