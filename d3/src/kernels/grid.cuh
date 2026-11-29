
struct Geom {
    float3 a0, a1, a2;
    double a0d[3], a1d[3], a2d[3];
    float3 l0, l1, l2;
    float3 b0, b1, b2;
    int n0, n1, n2;
    int m0, m1, m2;
    int p0, p1, p2;
#if CUDAD3_MIRROR
    const int* offs;
    const int* gstart;
    int ngroup;
#endif
};

__device__ __forceinline__ int cell_of(const Geom& g, int c0, int c1, int c2) {
    return (c2 * g.n1 + c1) * g.n0 + c0;
}

__device__ __forceinline__ float4 lo_part(double x, double y, double z) {
    return make_float4((float)(x - (float)x), (float)(y - (float)y),
                       (float)(z - (float)z), 0.f);
}

__device__ __forceinline__ int checked_type(int* type, int i, int nt, int* err) {
    int t = type[i];
    if (t < 1 || t > nt) {
        type[i] = t = 1;
        atomicOr(err, 2);
    }
    return t;
}

__global__ void k_bin(int N, const double* __restrict__ x_ang,
                      int* __restrict__ type, int nt, double inv_ang,
                      const double* __restrict__ cell,
                      const double* __restrict__ binv, const Geom* __restrict__ gp,
                      const int* __restrict__ tag, float4* __restrict__ xo,
                      float4* __restrict__ xl, double3* __restrict__ xod,
                      unsigned long long* __restrict__ key, int* __restrict__ err) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int t = checked_type(type, i, nt, err);
    const Geom& g = *gp;
    double px = x_ang[3 * i] * inv_ang, py = x_ang[3 * i + 1] * inv_ang,
           pz = x_ang[3 * i + 2] * inv_ang;
    double f[3], c[3];
    for (int d = 0; d < 3; ++d)
        f[d] = px * binv[3 * d] + py * binv[3 * d + 1] + pz * binv[3 * d + 2];
    int per[3] = {g.p0, g.p1, g.p2}, n[3] = {g.n0, g.n1, g.n2};
    int ci[3];
    for (int d = 0; d < 3; ++d) {
        if (per[d]) {
            f[d] -= floor(f[d]);
            if (f[d] >= 1.0) f[d] = 0.0;
        } else if (f[d] < 0.0 || f[d] >= 1.0) {
            atomicExch(err, 1);
            f[d] = fmin(fmax(f[d], 0.0), 0.999999);
        }
        int cc = (int)floor(f[d] * n[d]);
        if (cc < 0) cc = 0;
        if (cc >= n[d]) cc = n[d] - 1;
        ci[d] = cc;
        c[d] = f[d] - 0.5;
    }
    double wx = c[0] * cell[0] + c[1] * cell[3] + c[2] * cell[6];
    double wy = c[0] * cell[1] + c[1] * cell[4] + c[2] * cell[7];
    double wz = c[0] * cell[2] + c[1] * cell[5] + c[2] * cell[8];
    xo[i] = make_float4((float)wx, (float)wy, (float)wz,
                        __int_as_float(CUDAD3_SELF_TAG(i, t)));
    if (xl) xl[i] = lo_part(wx, wy, wz);
#if CUDAD3_PREC >= 1
    xod[i] = make_double3(wx, wy, wz);
#endif
    unsigned sub = tag ? (unsigned)tag[i] : (unsigned)i;
    key[i] = ((unsigned long long)cell_of(g, ci[0], ci[1], ci[2]) << 32) | sub;
}

__global__ void k_bin_sp(int N, const double* __restrict__ x_ang,
                         int* __restrict__ type, int nt, double inv_ang,
                         const double* __restrict__ cell,
                         const double* __restrict__ binv,
                         const Geom* __restrict__ gp, const int* __restrict__ tag,
                         float4* __restrict__ xo, float4* __restrict__ xl,
                         double3* __restrict__ xod,
                         unsigned long long* __restrict__ key,
                         int* __restrict__ err) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int t = checked_type(type, i, nt, err);
    const Geom& g = *gp;
    double px = x_ang[3 * i] * inv_ang, py = x_ang[3 * i + 1] * inv_ang,
           pz = x_ang[3 * i + 2] * inv_ang;
    double f[3], c[3];
    for (int d = 0; d < 3; ++d)
        f[d] = px * binv[3 * d] + py * binv[3 * d + 1] + pz * binv[3 * d + 2];
    int per[3] = {g.p0, g.p1, g.p2}, n[3] = {g.n0, g.n1, g.n2};
    int ci[3];
    for (int d = 0; d < 3; ++d) {
        if (per[d]) {
            f[d] -= floor(f[d]);
            if (f[d] >= 1.0) f[d] = 0.0;
        } else if (f[d] < 0.0 || f[d] >= 1.0) {
            atomicExch(err, 1);
            f[d] = fmin(fmax(f[d], 0.0), 0.999999);
        }
        int cc = (int)floor(f[d] * n[d]);
        if (cc < 0) cc = 0;
        if (cc >= n[d]) cc = n[d] - 1;
        ci[d] = cc;
        c[d] = f[d] - 0.5;
    }
    double wx = c[0] * cell[0] + c[1] * cell[3] + c[2] * cell[6];
    double wy = c[0] * cell[1] + c[1] * cell[4] + c[2] * cell[7];
    double wz = c[0] * cell[2] + c[1] * cell[5] + c[2] * cell[8];
    xo[i] = make_float4((float)wx, (float)wy, (float)wz,
                        __int_as_float(CUDAD3_SELF_TAG(i, t)));
    if (xl) xl[i] = lo_part(wx, wy, wz);
#if CUDAD3_PREC >= 1
    xod[i] = make_double3(wx, wy, wz);
#endif
    unsigned sub = tag ? (unsigned)tag[i] : (unsigned)i;
    sub = ((unsigned)t << 24) | (sub & 0xFFFFFFu);
    key[i] = ((unsigned long long)cell_of(g, ci[0], ci[1], ci[2]) << 32) | sub;
}

__global__ void k_iota(int N, int* __restrict__ idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) idx[i] = i;
}

__global__ void k_bounds(int N, const unsigned long long* __restrict__ skey,
                         int* __restrict__ cstart, int* __restrict__ cend) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    int k = (int)(skey[p] >> 32);
    if (p == 0 || (int)(skey[p - 1] >> 32) != k) cstart[k] = p;
    if (p == N - 1 || (int)(skey[p + 1] >> 32) != k) cend[k] = p + 1;
}


__global__ void k_gather_pos(int N, const int* __restrict__ sidx,
                             const float4* __restrict__ x,
                             const float4* __restrict__ xl,
                             const double3* __restrict__ xd,
                             const int* __restrict__ type,
                             const real* __restrict__ rcov, float4* __restrict__ r1,
                             float4* __restrict__ r1l, double3* __restrict__ r1d,
                             real2* __restrict__ rc) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    int i = sidx[p];
    if (r1) r1[p] = x[i];
    if (r1l) r1l[p] = xl[i];
#if CUDAD3_PREC >= 1
    r1d[p] = xd[i];
#endif
    if (rc) rc[p] = make_real2(rcov[type[i]], (real)0);
}

__global__ void k_owner_keys(int nown, int own_begin,
                             const unsigned long long* __restrict__ key,
                             unsigned long long* __restrict__ okey,
                             int* __restrict__ oidx) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= nown) return;
    okey[o] = key[own_begin + o];
    oidx[o] = own_begin + o;
}

__global__ void k_chunks_per_cell(int ncell, const int* __restrict__ ostart,
                                  const int* __restrict__ oend,
                                  int* __restrict__ nchunk) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < ncell) nchunk[c] = (oend[c] - ostart[c] + TPB - 1) / TPB;
}
__global__ void k_fill_work(int ncell, const int* __restrict__ nchunk,
                            const int* __restrict__ woff, int* __restrict__ blk2cell,
                            int* __restrict__ blk2chunk, int* __restrict__ nwork) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncell) return;
    for (int k = 0; k < nchunk[c]; ++k) {
        blk2cell[woff[c] + k] = c;
        blk2chunk[woff[c] + k] = k;
    }
    if (c == ncell - 1) *nwork = woff[c] + nchunk[c];
}

#if CUDAD3_PREC == 0

__device__ __forceinline__ int n3_cellc(double f, int n, int& sub) {
    int cc = (int)floor(f * n);
    if (cc < 0) cc = 0;
    if (cc >= n) cc = n - 1;
    int s = (int)floor((f * n - cc) * 4.0);
    sub = s < 0 ? 0 : (s > 3 ? 3 : s);
    return cc;
}
__global__ void k_n3_bin2(int N, const double* __restrict__ x_ang,
                          int* __restrict__ type, int nt, double inv_ang,
                          const double* __restrict__ cell,
                          const double* __restrict__ binv,
                          const Geom* __restrict__ gpv, const Geom* __restrict__ gpc,
                          int spsort, const int* __restrict__ perm,
                          float4* __restrict__ xo, float4* __restrict__ xl,
                          unsigned long long* __restrict__ keyv,
                          unsigned long long* __restrict__ keyc,
                          int* __restrict__ idx, int* __restrict__ err) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const int i = perm ? perm[p] : p;
    const int t = checked_type(type, i, nt, err);
    const Geom& gv = *gpv;
    const Geom& gc = *gpc;
    double px = x_ang[3 * i] * inv_ang, py = x_ang[3 * i + 1] * inv_ang,
           pz = x_ang[3 * i + 2] * inv_ang;
    double f[3], c[3];
    for (int d = 0; d < 3; ++d)
        f[d] = px * binv[3 * d] + py * binv[3 * d + 1] + pz * binv[3 * d + 2];
    int per[3] = {gv.p0, gv.p1, gv.p2}, nv[3] = {gv.n0, gv.n1, gv.n2},
        nc[3] = {gc.n0, gc.n1, gc.n2};
    int cv[3], cc[3], sc[3], dummy;
    for (int d = 0; d < 3; ++d) {
        if (per[d]) {
            f[d] -= floor(f[d]);
            if (f[d] >= 1.0) f[d] = 0.0;
        } else if (f[d] < 0.0 || f[d] >= 1.0) {
            atomicExch(err, 1);
            f[d] = fmin(fmax(f[d], 0.0), 0.999999);
        }
        cv[d] = n3_cellc(f[d], nv[d], dummy);
        cc[d] = n3_cellc(f[d], nc[d], sc[d]);
        c[d] = f[d] - 0.5;
    }
    double wx = c[0] * cell[0] + c[1] * cell[3] + c[2] * cell[6];
    double wy = c[0] * cell[1] + c[1] * cell[4] + c[2] * cell[7];
    double wz = c[0] * cell[2] + c[1] * cell[5] + c[2] * cell[8];
    xo[i] = make_float4((float)wx, (float)wy, (float)wz,
                        __int_as_float(CUDAD3_SELF_TAG(i, t)));
    xl[i] = lo_part(wx, wy, wz);
    unsigned sub = spsort ? (((unsigned)t << 24) | ((unsigned)p & 0xFFFFFFu))
                          : (unsigned)p;
    keyv[p] = ((unsigned long long)cell_of(gv, cv[0], cv[1], cv[2]) << 32) | sub;
    unsigned mort = (sc[0] & 1) | ((sc[1] & 1) << 1) | ((sc[2] & 1) << 2) |
                    ((sc[0] >> 1) << 3) | ((sc[1] >> 1) << 4) | ((sc[2] >> 1) << 5);
    keyc[p] = ((unsigned long long)cell_of(gc, cc[0], cc[1], cc[2]) << 32) |
              (mort << 24) | (unsigned)p;
    idx[p] = i;
}

struct N3Zero {
    int* p[8];
    int n[8];
};
__global__ void k_n3_zero(N3Zero z) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x,
              stride = gridDim.x * blockDim.x;
#pragma unroll
    for (int r = 0; r < 8; ++r)
        for (int k = i; k < z.n[r]; k += stride) z.p[r][k] = 0;
}

__global__ void __launch_bounds__(1024)
    k_n3_work(int ncell, const int* __restrict__ cstart,
              const int* __restrict__ cend, int* __restrict__ ostart,
              int* __restrict__ oend, int* __restrict__ b2c, int* __restrict__ b2k,
              int* __restrict__ nwork) {
    typedef cub::BlockScan<int, 1024> BS;
    __shared__ typename BS::TempStorage tmp;
    __shared__ int carry;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < ncell; base += 1024) {
        int c = base + threadIdx.x;
        int s = c < ncell ? cstart[c] : 0, e = c < ncell ? cend[c] : 0;
        int nch = (e - s + TPB - 1) / TPB, off, tot;
        BS(tmp).ExclusiveSum(nch, off, tot);
        off += carry;
        if (c < ncell) {
            ostart[c] = s;
            oend[c] = e;
        }
        for (int k = 0; k < nch; ++k) {
            b2c[off + k] = c;
            b2k[off + k] = k;
        }
        __syncthreads();
        if (threadIdx.x == 0) carry += tot;
        __syncthreads();
    }
    if (threadIdx.x == 0) *nwork = carry;
}

__global__ void k_n3_rows(int N, const unsigned long long* __restrict__ skey, int n0,
                          int* __restrict__ rstart, int* __restrict__ rend) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    int r = (int)(skey[p] >> 32) / n0;
    if (p == 0 || (int)(skey[p - 1] >> 32) / n0 != r) rstart[r] = p;
    if (p == N - 1 || (int)(skey[p + 1] >> 32) / n0 != r) rend[r] = p + 1;
}

__global__ void __launch_bounds__(1024)
    k_n3_groups(int nrow, const int* __restrict__ rstart,
                const int* __restrict__ rend, int S, int2* __restrict__ grp,
                int* __restrict__ nitems) {
    typedef cub::BlockScan<int, 1024> BS;
    __shared__ typename BS::TempStorage tmp;
    __shared__ int carry;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < nrow; base += 1024) {
        int r = base + threadIdx.x;
        int s = r < nrow ? rstart[r] : 0, e = r < nrow ? rend[r] : 0;
        int ng = (e - s + 31) >> 5, off, tot;
        BS(tmp).ExclusiveSum(ng, off, tot);
        off += carry;
        for (int k = 0; k < ng; ++k)
            grp[off + k] = make_int2(s + 32 * k, min(e, s + 32 * k + 32));
        __syncthreads();
        if (threadIdx.x == 0) carry += tot;
        __syncthreads();
    }
    if (threadIdx.x == 0) *nitems = carry * S;
}

#endif

struct CallIn {
    double L[9], b[9];
    Geom gv, gc;
};
__global__ void k_call_in(CallIn in, double* __restrict__ dc, double* __restrict__ db,
                          Geom* __restrict__ dgv, Geom* __restrict__ dgc,
                          int* __restrict__ derr) {
    const int i = threadIdx.x;
    if (i < 9) {
        dc[i] = in.L[i];
        db[i] = in.b[i];
    }
    if (i == 0) {
        *dgv = in.gv;
        *dgc = in.gc;
        *derr = 0;
    }
}
