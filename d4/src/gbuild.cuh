#pragma once
#include <cub/cub.cuh>

#include <type_traits>

namespace gb {
using cpair::W;
constexpr unsigned FULL = 0xffffffffu;

struct Tmp {
    DBuf<char> b;
    template <class F>
    void run(F f)
    {
        size_t n = 0;
        CK(f((void*)nullptr, n));
        if (n > b.cap || !b.p) b.keep(std::max<size_t>(n, 256));
        CK(f((void*)b.p, n));
    }
};

struct Geo {
    double L[9], I[9], rh[3];
    int per;
};
inline Geo geo(bool per, const double* L)
{
    Geo g{};
    g.per = per;
    if (!per) return g;
    std::copy(L, L + 9, g.L);
    inv3(L, g.I);
    for (int k = 0; k < 3; ++k) g.rh[k] = std::sqrt(g.I[k] * g.I[k] + g.I[3 + k] * g.I[3 + k] + g.I[6 + k] * g.I[6 + k]);
    return g;
}
__device__ inline bool trange(const Geo& g, const double* d, double R, int* lo, int* hi)
{
    for (int k = 0; k < 3; ++k) {
        if (!g.per) {
            lo[k] = hi[k] = 0;
            continue;
        }
        const double f = d[0] * g.I[k] + d[1] * g.I[3 + k] + d[2] * g.I[6 + k], r = R * g.rh[k] * (1 + 1e-12) + 1e-9;
        lo[k] = (int)ceil(-f - r), hi[k] = (int)floor(-f + r);
        if (lo[k] < -127 || hi[k] > 127) return false;
    }
    return true;
}
__device__ __forceinline__ bool npos(int a, int b, int c) { return a > 0 || (a == 0 && (b > 0 || (b == 0 && c > 0))); }
__device__ __forceinline__ unsigned long long okey(double v)
{
    const unsigned long long u = (unsigned long long)__double_as_longlong(v + 0.0);
    return (u >> 63) ? ~u : u | 0x8000000000000000ull;
}
template <class T>
__device__ inline int upper(const T* a, int n, T v)
{
    int lo = 0, hi = n;
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (a[m] <= v) lo = m + 1;
        else hi = m;
    }
    return lo;
}
template <class T>
__device__ inline int lower(const T* a, int n, T v)
{
    int lo = 0, hi = n;
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (a[m] < v) lo = m + 1;
        else hi = m;
    }
    return lo;
}

__global__ void k_okey(int N, int d, const double* __restrict__ x, unsigned long long* key, int* val)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) key[i] = okey(x[3 * i + d]), val[i] = i;
}
__global__ void k_rank(int N, const int* __restrict__ sorted, int* rank)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < N) rank[sorted[k]] = k;
}
__global__ void k_iota(int N, int* v)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) v[i] = i;
}
__global__ void k_axis(const int4* __restrict__ seg, const int* __restrict__ perm, const double* __restrict__ x, int* axis)
{
    __shared__ double sh[6][128];
    const int4 s = seg[blockIdx.x];
    if (s.z < 2) {
        if (threadIdx.x == 0) axis[blockIdx.x] = 0;
        return;
    }
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int i = s.x + threadIdx.x; i < s.y; i += 128)
        for (int d = 0; d < 3; ++d) {
            const double v = x[3 * perm[i] + d];
            lo[d] = fmin(lo[d], v), hi[d] = fmax(hi[d], v);
        }
    for (int d = 0; d < 3; ++d) sh[d][threadIdx.x] = lo[d], sh[3 + d][threadIdx.x] = hi[d];
    __syncthreads();
    for (int o = 64; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o)
            for (int d = 0; d < 3; ++d)
                sh[d][threadIdx.x] = fmin(sh[d][threadIdx.x], sh[d][threadIdx.x + o]),
                sh[3 + d][threadIdx.x] = fmax(sh[3 + d][threadIdx.x], sh[3 + d][threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int ax = 0;
        for (int d = 1; d < 3; ++d)
            if (sh[3 + d][0] - sh[d][0] > sh[3 + ax][0] - sh[ax][0]) ax = d;
        axis[blockIdx.x] = ax;
    }
}
__global__ void k_segkey(int N, int nseg, const int* __restrict__ sb, const int* __restrict__ axis, const int* __restrict__ rank,
                         const int* __restrict__ perm, unsigned long long* key)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int s = upper(sb, nseg, i) - 1;
    key[i] = (unsigned long long)s << 32 | (unsigned)rank[axis[s] * N + perm[i]];
}
__global__ void k_leaves(int N, const int2* __restrict__ leaf, const int* __restrict__ perm, const int* __restrict__ sp, const double* __restrict__ x,
                         const int* __restrict__ rank, int* scp, int* sa2, double* lo, double* hi, double* ctr, double* hd,
                         unsigned long long* ext)
{
    __shared__ int sh[W];
    const int c = blockIdx.x, l = threadIdx.x;
    const int2 lf = leaf[c];
    const int n = lf.y - lf.x;
    int a = l < n ? perm[lf.x + l] : -1;
    {
        const int s = a >= 0 ? sp[a] : 0;
        int pos = 0;
        for (int j = 0; j < W; ++j) {
            const int aj = __shfl_sync(FULL, a, j), sj = __shfl_sync(FULL, s, j);
            pos += aj >= 0 && a >= 0 && (sj < s || (sj == s && aj < a));
        }
        scp[c * W + (a >= 0 ? pos : l)] = a;
    }
    double blo[3], bhi[3];
    for (int d = 0; d < 3; ++d) {
        double v0 = a >= 0 ? x[3 * a + d] : 1e300, v1 = a >= 0 ? x[3 * a + d] : -1e300;
        for (int o = 16; o > 0; o >>= 1) v0 = fmin(v0, __shfl_xor_sync(FULL, v0, o)), v1 = fmax(v1, __shfl_xor_sync(FULL, v1, o));
        blo[d] = v0, bhi[d] = v1;
    }
    if (l == 0) {
        double e = 0, q = 0;
        for (int d = 0; d < 3; ++d) {
            lo[3 * c + d] = blo[d], hi[3 * c + d] = bhi[d], ctr[3 * c + d] = 0.5 * (blo[d] + bhi[d]);
            e = fmax(e, 0.5 * (bhi[d] - blo[d]));
            q += (bhi[d] - blo[d]) * (bhi[d] - blo[d]);
        }
        hd[c] = 0.5 * sqrt(q);
        atomicMax(ext, (unsigned long long)__double_as_longlong(e));
    }
    int b = 0, e = n;
    for (;;) {
        const bool act = l < n && e - b >= 2;
        if (!__any_sync(FULL, act)) break;
        double q0[3] = {1e300, 1e300, 1e300}, q1[3] = {-1e300, -1e300, -1e300};
        for (int j = 0; j < W; ++j) {
            const int aj = __shfl_sync(FULL, a, j);
            if (j >= b && j < e && aj >= 0)
                for (int d = 0; d < 3; ++d) q0[d] = fmin(q0[d], x[3 * aj + d]), q1[d] = fmax(q1[d], x[3 * aj + d]);
        }
        int ax = 0;
        for (int d = 1; d < 3; ++d)
            if (q1[d] - q0[d] > q1[ax] - q0[ax]) ax = d;
        const int key = act ? rank[ax * N + a] : 0;
        int pos = b;
        for (int j = 0; j < W; ++j) {
            const int kj = __shfl_sync(FULL, key, j);
            pos += j >= b && j < e && kj < key;
        }
        __syncwarp();
        if (l < n) sh[act ? pos : l] = a;
        __syncwarp();
        if (l < n) a = sh[l];
        __syncwarp();
        if (act) {
            const int m = (b + e) / 2;
            if (l < m) e = m;
            else b = m;
        }
    }
    sa2[c * W + l] = a;
}

inline std::vector<std::vector<int4>> levels(int N)
{
    std::vector<std::vector<int4>> lev(1, {make_int4(0, N, (N + W - 1) / W, 0)});
    for (;;) {
        std::vector<int4> nx;
        bool split = false;
        for (const int4& s : lev.back()) {
            if (s.z == 1) {
                nx.push_back(s);
                continue;
            }
            split = true;
            const int k1 = s.z / 2, m = std::min(std::max((int)std::lround((double)(s.y - s.x) * k1 / s.z), s.y - s.x - W * (s.z - k1)), W * k1);
            nx.push_back(make_int4(s.x, s.x + m, k1, 0)), nx.push_back(make_int4(s.x + m, s.y, s.z - k1, 0));
        }
        if (!split) break;
        lev.push_back(nx);
    }
    return lev;
}

struct Clusters {
    int N = -1, nc = 0;
    std::vector<std::vector<int4>> lev;
    DBuf<int4> dseg;
    DBuf<int> dsb, axis, rank, perm, perm2, ival;
    DBuf<int2> leaf;
    DBuf<unsigned long long> key, key2, ext;
    DBuf<int> scp, sa2;
    DBuf<double> lo, hi, ctr, hd;
    Tmp tmp;
    double ext_h = 0;
    void tree(int n, cudaStream_t s)
    {
        N = n, nc = (N + W - 1) / W;
        lev = levels(N);
        std::vector<int4> all;
        std::vector<int> sb;
        std::vector<int2> lf;
        for (const auto& v : lev)
            for (const int4& s : v) all.push_back(s), sb.push_back(s.x);
        for (const int4& s : lev.back()) lf.push_back(make_int2(s.x, s.y));
        dseg.keep(all.size()), dsb.keep(sb.size()), leaf.keep(lf.size());
        h2d(dseg.p, all.data(), all.size() * sizeof(int4), s), h2d(dsb.p, sb.data(), sb.size() * 4, s);
        h2d(leaf.p, lf.data(), lf.size() * sizeof(int2), s);
        size_t ns = 0;
        for (const auto& v : lev) ns = std::max(ns, v.size());
        axis.keep(ns), rank.keep(3 * (size_t)N), perm.keep(N), perm2.keep(N), ival.keep(N), key.keep(N), key2.keep(N), ext.keep(1);
        scp.keep((size_t)nc * W), sa2.keep((size_t)nc * W), lo.keep(3 * (size_t)nc), hi.keep(3 * (size_t)nc), ctr.keep(3 * (size_t)nc), hd.keep(nc);
    }
    void build(int n, const double* x, const int* sp, cudaStream_t s)
    {
        if (n != N) tree(n, s);
        const unsigned g = (unsigned)((N + 127) / 128);
        for (int d = 0; d < 3; ++d) {
            k_okey<<<g, 128, 0, s>>>(N, d, x, key.p, ival.p);
            tmp.run([&](void* t, size_t& b) {
                return cub::DeviceRadixSort::SortPairs(t, b, key.p, key2.p, ival.p, perm2.p, N, 0, 64, s);
            });
            k_rank<<<g, 128, 0, s>>>(N, perm2.p, rank.p + (size_t)d * N);
        }
        k_iota<<<g, 128, 0, s>>>(N, perm.p);
        size_t off = 0;
        for (size_t l = 0; l + 1 < lev.size(); ++l) {
            const int ns = (int)lev[l].size();
            k_axis<<<ns, 128, 0, s>>>(dseg.p + off, perm.p, x, axis.p);
            k_segkey<<<g, 128, 0, s>>>(N, ns, dsb.p + off, axis.p, rank.p, perm.p, key.p);
            int bits = 32;
            while ((1ull << (bits - 32)) < (unsigned long long)ns) ++bits;
            tmp.run([&](void* t, size_t& b) {
                return cub::DeviceRadixSort::SortPairs(t, b, key.p, key2.p, perm.p, perm2.p, N, 0, bits, s);
            });
            std::swap(perm.p, perm2.p);
            off += ns;
        }
        CK(cudaMemsetAsync(ext.p, 0, 8, s));
        k_leaves<<<nc, W, 0, s>>>(N, leaf.p, perm.p, sp, x, rank.p, scp.p, sa2.p, lo.p, hi.p, ctr.p, hd.p, ext.p);
        CK(cudaGetLastError());
    }
};

struct CpIn {
    const double *lo, *hi, *ctr, *hd, *x;
    const int* slot;
    Geo g;
    int nc, k;
    long long cap;
};
__device__ __forceinline__ int cp_pair(const CpIn& in, double lim, int I, int J, const long long* eo, const long long* jo, cpair::Ent* ent,
                                       double* T, int* jent)
{
    const int lane = threadIdx.x & 31;
    double d[3];
    for (int c = 0; c < 3; ++c) d[c] = in.ctr[3 * J + c] - in.ctr[3 * I + c];
    int lo[3], hi[3];
    if (!trange(in.g, d, lim + in.hd[I] + in.hd[J], lo, hi)) return -1;
    const double lim2 = lim * lim, z[3] = {0, 0, 0}, q = ldexp(1.0, in.k);
    const int a = in.slot[J * W + lane];
    double xa[3] = {0, 0, 0};
    if (a >= 0)
        for (int c = 0; c < 3; ++c) xa[c] = in.x[3 * a + c];
    long long e = ent ? *eo : 0, je = jent ? *jo : 0;
    int n = 0;
    for (int n0 = lo[0]; n0 <= hi[0]; ++n0)
        for (int n1 = lo[1]; n1 <= hi[1]; ++n1)
            for (int n2 = lo[2]; n2 <= hi[2]; ++n2) {
                const bool zero = !n0 && !n1 && !n2;
                if (I == J && !zero && !npos(n0, n1, n2)) continue;
                double t[3];
                for (int c = 0; c < 3; ++c) t[c] = cpair::lat(n0, n1, n2, in.g.L, c);
                if (cpair::box_gap2(in.lo + 3 * I, in.hi + 3 * I, z, in.lo + 3 * J, in.hi + 3 * J, t) > lim2) continue;
                const double y[3] = {xa[0] + t[0], xa[1] + t[1], xa[2] + t[2]};
                const unsigned jm = __ballot_sync(FULL, a >= 0 && cpair::pt_gap2(in.lo + 3 * I, in.hi + 3 * I, y) <= lim2);
                if (!jm) continue;
                if (ent && lane == 0 && e + n < in.cap) {
                    cpair::Ent en{};
                    en.I = I, en.J = J, en.jm = jm;
                    en.sh = (n0 + 128) | (n1 + 128) << 8 | (n2 + 128) << 16 | ((I == J && zero) ? 1 << 24 : 0);
                    for (int c = 0; c < 3; ++c) {
                        const double v = in.ctr[3 * J + c] + t[c] - in.ctr[3 * I + c], h = rint(v * q) / q;
                        en.oh[c] = (float)h, en.ol[c] = (float)(v - h);
                        T[3 * (e + n) + c] = t[c];
                    }
                    ent[e + n] = en;
                    if (jent && je + n < in.cap) jent[je + n] = (int)(e + n);
                }
                ++n;
            }
    return n;
}
__global__ void k_cp_list(CpIn in, double lim, long long* cnt, const long long* off, const long long* joff, cpair::Ent* ent, double* T,
                          int* jent, int* err, const int* kd, const BSt* st)
{
    const long w = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= (long)in.nc * in.nc) return;
    if (ent) {
        if (st->over & OV_CP) return;
        in.k = *kd;
    }
    const int I = (int)(w / in.nc), J = (int)(w % in.nc);
    if (J < I) {
        if (!ent && lane == 0) cnt[w] = 0;
        return;
    }
    const int n = cp_pair(in, lim, I, J, off + w, joff + (long)J * in.nc + I, ent, T, jent);
    if (n < 0) {
        if (lane == 0) atomicOr(err, 1);
        return;
    }
    if (!ent && lane == 0) cnt[w] = n;
}
__global__ void k_transpose(int nc, const long long* __restrict__ cnt, long long* tc)
{
    const long w = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (w < (long)nc * nc) tc[(w % nc) * nc + w / nc] = cnt[w];
}
__global__ void k_jbeg(int nc, const long long* __restrict__ joff, int* jbeg)
{
    const int J = blockIdx.x * blockDim.x + threadIdx.x;
    if (J <= nc) jbeg[J] = (int)joff[(long)J * nc];
}
__global__ void k_tiles(long cap, const long long* __restrict__ ne_, const cpair::Ent* __restrict__ ent, long long* v)
{
    const long e = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < cap) v[e] = e < *ne_ ? (long long)__popc(ent[e].jm) * W : 0;
}
__global__ void k_toff(long ne, const long long* __restrict__ v, cpair::Ent* ent)
{
    const long e = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ne) ent[e].toff = (int)v[e];
}
__global__ void k_items_count(int nc, const int* __restrict__ kmax_, const long long* __restrict__ off, long long* ni)
{
    const int I = blockIdx.x * blockDim.x + threadIdx.x, kmax = *kmax_;
    if (I < nc) ni[I] = (off[(long)(I + 1) * nc] - off[(long)I * nc] + kmax - 1) / kmax;
}
__global__ void k_items(int nc, const int* __restrict__ kmax_, const long long* __restrict__ off, const long long* __restrict__ ioff,
                        const cpair::Ent* __restrict__ ent, cpair::Item* item, long long* cost, int* ibeg, long long cap, const BSt* st)
{
    const int I = blockIdx.x * blockDim.x + threadIdx.x, kmax = *kmax_;
    if (I > nc || (st->over & OV_CP)) return;
    if (ibeg) ibeg[I] = (int)off[(long)I * nc];
    if (I == nc) return;
    long long k = ioff[I];
    const long long e1 = off[(long)(I + 1) * nc];
    for (long long e = off[(long)I * nc]; e < e1 && k < cap; e += kmax, ++k) {
        cpair::Item it{I, (int)e, (int)std::min<long long>(e + kmax, e1), 0};
        for (int q = it.e0; q < it.e1; ++q) it.cost += __popc(ent[q].jm);
        item[k] = it, cost[k] = it.cost;
    }
}
__global__ void k_info(const long long* __restrict__ ni_, const long long* __restrict__ pre, const long long* __restrict__ tvo,
                       const long long* __restrict__ ne_, long long cne, long long cni, int r, int R, long long* out)
{
    const long long ni = min(*ni_, cni);
    const double tot = (double)pre[ni];
    out[0] = *ni_, out[3] = tvo[min(*ne_, cne)];
    for (int q = 0; q < 2; ++q) {
        const int k = r + q;
        long long c;
        if (k <= 0) c = 0;
        else if (k >= R) c = ni;
        else {
            const double t = tot * k / R;
            long long a = 0, b = ni;
            while (a < b) {
                const long long m = (a + b) / 2;
                if ((double)pre[m] < t) a = m + 1;
                else b = m;
            }
            c = a;
        }
        out[1 + q] = c;
    }
}
__global__ void k_rowcap(const long long* __restrict__ ne_, long long cap, const cpair::Ent* __restrict__ ent, const double* __restrict__ T,
                         const int* __restrict__ slot, const double* __restrict__ x, double lim, int* cnt, const BSt* st)
{
    const long e = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int i = threadIdx.x & 31;
    if (e >= min(*ne_, cap) || (st->over & OV_CP)) return;
    const cpair::Ent en = ent[e];
    const int a = slot[en.I * W + i];
    if (a < 0) return;
    const bool diag = (en.sh >> 24) & 1;
    for (int j = 0; j < W; ++j) {
        const int b = slot[en.J * W + j];
        if (!((en.jm >> j) & 1) || b < 0 || (diag && j <= i)) continue;
        double r2 = 0;
        for (int d = 0; d < 3; ++d) {
            const double v = x[3 * a + d] - x[3 * b + d] - T[3 * e + d];
            r2 += v * v;
        }
        if (r2 <= lim * lim) atomicAdd(cnt + a, 1), atomicAdd(cnt + b, 1);
    }
}
__global__ void k_aslot(int nslot, const int* __restrict__ slot, int* aslot)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < nslot && slot[g] >= 0) aslot[slot[g]] = g;
}
struct Caps {
    long long c[3];
};
__global__ void k_cp_size(int nl, const long long* __restrict__ off, long np, int nitem, const unsigned long long* __restrict__ ext, double skin,
                          double rcmax, Caps cne, int* kd, BSt* st)
{
    kd[0] = cpair::k_of(rcmax, skin, __longlong_as_double((long long)*ext));
    for (int l = 0; l < 3; ++l) {
        const long long ne = l < nl ? off[l * (np + 1) + np] : 0;
        kd[1 + l] = (int)max(1LL, ne / max(1, nitem));
        st->ne[l] = ne;
        if (ne > cne.c[l]) st->over |= OV_CP;
    }
}
struct Ents {
    cpair::Ent* e[3];
};
__global__ void k_cp_fin(int nl, int nc, const long long* __restrict__ info, Caps cni, long long ctile, const int* __restrict__ mx, int* ibeg,
                         int* jbeg, Ents ent, BSt* st)
{
    __shared__ int ov;
    if (threadIdx.x == 0) {
        for (int l = 0; l < nl; ++l)
            if (info[4 * l] > cni.c[l]) st->over |= OV_CP;
        if (nl == 3 && info[11] > ctile) st->over |= OV_CP;
        for (int k = 0; k < 12; ++k) st->cp[k] = k < 4 * nl ? info[k] : 0;
        st->rowcap = nl == 3 ? max(1, *mx) : 1;
        ov = st->over & OV_CP;
    }
    __syncthreads();
    if (!ov) return;
    if (threadIdx.x < nl) ent.e[threadIdx.x][0] = cpair::Ent{};
    if (nl == 3)
        for (int c = threadIdx.x; c <= nc; c += blockDim.x) ibeg[c] = jbeg[c] = 0;
}
__global__ void k_items_launch(long long cap, const long long* __restrict__ info, int rank, const cpair::Item* src, cpair::Item* dst, const BSt* st)
{
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= cap) return;
    const long long b = rank ? info[1] : 0, n = (rank ? info[2] : info[0]) - b;
    dst[k] = !(st->over & OV_CP) && k < n ? src[b + k] : cpair::Item{0, 0, 0, 0};
}

__device__ __forceinline__ unsigned long long pk(int a, int b, int n0, int n1, int n2)
{
    return (unsigned long long)a << 44 | (unsigned long long)b << 24 | (unsigned long long)(n0 + 128) << 16 | (unsigned long long)(n1 + 128) << 8 |
           (unsigned long long)(n2 + 128);
}
struct A2In {
    const double *lo, *hi, *ctr, *hd;
    Geo g;
    int nc;
    double lim, lin;
};
__device__ __forceinline__ int a2_img(const A2In& in, int A, int c, int4* img, long long room)
{
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = in.ctr[3 * c + k] - in.ctr[3 * A + k];
    int lo[3], hi[3];
    if (!trange(in.g, d, in.lin + in.hd[A] + in.hd[c], lo, hi)) return -1;
    const double z[3] = {0, 0, 0};
    int n = 0;
    for (int n0 = lo[0]; n0 <= hi[0]; ++n0)
        for (int n1 = lo[1]; n1 <= hi[1]; ++n1)
            for (int n2 = lo[2]; n2 <= hi[2]; ++n2) {
                if (c == A && !npos(n0, n1, n2)) continue;
                double t[3];
                for (int k = 0; k < 3; ++k) t[k] = cpair::lat(n0, n1, n2, in.g.L, k);
                if (cpair::box_gap2(in.lo + 3 * A, in.hi + 3 * A, z, in.lo + 3 * c, in.hi + 3 * c, t) > in.lim) continue;
                if (img && n < room) img[n] = make_int4(c, n0, n1, n2);
                ++n;
            }
    return n;
}
__global__ void k_a2_img(A2In in, long long* cnt, const long long* off, int4* img, int* err, long long cap, const BSt* st)
{
    const long w = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= (long)in.nc * in.nc || (img && (st->over & OV_A2))) return;
    const int A = (int)(w / in.nc), c = (int)(w % in.nc);
    const int n = c >= A ? a2_img(in, A, c, img ? img + off[w] : nullptr, img ? cap - off[w] : 0) : 0;
    if (n < 0) {
        atomicOr(err, 1);
        return;
    }
    if (!img) cnt[w] = n;
}
struct Im {
    int c, n[3];
    double t[3];
};
__device__ inline Im im_of(int4 v, const Geo& g)
{
    Im r{v.x, {v.y, v.z, v.w}, {0, 0, 0}};
    for (int k = 0; k < 3; ++k) r.t[k] = cpair::lat(v.y, v.z, v.w, g.L, k);
    return r;
}
__device__ inline double gap(const A2In& in, const Im& p, const Im& q)
{
    return cpair::box_gap2(in.lo + 3 * p.c, in.hi + 3 * p.c, p.t, in.lo + 3 * q.c, in.hi + 3 * q.c, q.t);
}
__device__ inline void a2_trip(const A2In& in, Im im0, Im im1, Im im2, unsigned long long* gk, unsigned long long* klz, unsigned long long* kyz,
                               atm2::Trip* tr)
{
    const Im im[3] = {im0, im1, im2};
    const double g[3] = {gap(in, im[1], im[2]), gap(in, im[0], im[2]), gap(in, im[0], im[1])};
    int pick = 0;
    for (int k = 1; k < 3; ++k)
        if (g[k] > g[pick]) pick = k;
    const int f0 = pick == 0 ? 1 : 0, f1 = pick == 2 ? 1 : 2;
    const Im Li = im[3 - f0 - f1], Yi = im[f0], Zi = im[f1];
    int yn[3], zn[3];
    for (int k = 0; k < 3; ++k) yn[k] = Yi.n[k] - Li.n[k], zn[k] = Zi.n[k] - Li.n[k];
    *gk = pk(Li.c, Yi.c, yn[0], yn[1], yn[2]);
    *klz = pk(Li.c, Zi.c, zn[0], zn[1], zn[2]);
    *kyz = pk(Yi.c, Zi.c, zn[0] - yn[0], zn[1] - yn[1], zn[2] - yn[2]);
    tr->Z = Zi.c, tr->mLZ = tr->mYZ = 0;
    for (int k = 0; k < 3; ++k) {
        const double v = in.ctr[3 * Zi.c + k] + cpair::lat(zn[0], zn[1], zn[2], in.g.L, k) - in.ctr[3 * Li.c + k], q = rint(v * atm2::QH) / atm2::QH;
        tr->zh[k] = (float)q, tr->zl[k] = (float)(v - q);
    }
}
__device__ __forceinline__ int a2_trips(const A2In& in, int A, int p, const int4* __restrict__ im, long long nA, long long o, unsigned long long* gk,
                                        unsigned long long* klz, unsigned long long* kyz, atm2::Trip* tr, long long cap)
{
    const Im a0{A, {0, 0, 0}, {0, 0, 0}};
    int n = 0;
    auto put = [&](const Im& u, const Im& v, const Im& w) {
        if (gk && o + n < cap) a2_trip(in, u, v, w, gk + o + n, klz + o + n, kyz + o + n, tr + o + n);
        ++n;
    };
    if (p < 0) put(a0, a0, a0);
    else {
        const Im ip = im_of(im[p], in.g);
        put(a0, a0, ip), put(a0, ip, ip);
        for (long long r = p + 1; r < nA; ++r) {
            const Im ir = im_of(im[r], in.g);
            if (gap(in, ip, ir) <= in.lim) put(a0, ip, ir);
        }
    }
    return n;
}
__global__ void k_a2_trip(A2In in, long long cimg, long long ctrip, const long long* __restrict__ ioff, const int4* __restrict__ img,
                          const long long* __restrict__ pA, long long* cnt, const long long* toff, unsigned long long* gk, unsigned long long* klz,
                          unsigned long long* kyz, atm2::Trip* tr, const BSt* st)
{
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= min(st->a2[0], cimg) + in.nc || (st->over & OV_A2)) return;
    const int A = upper(pA, in.nc, (long long)t) - 1, p = (int)(t - pA[A]) - 1;
    const long long b0 = ioff[(long)A * in.nc], nA = ioff[(long)(A + 1) * in.nc] - b0;
    const int n = a2_trips(in, A, p, img + b0, nA, toff ? toff[t] : 0, toff ? gk : nullptr, klz, kyz, tr, ctrip);
    if (!toff) cnt[t] = n;
}
__global__ void k_pA(int nc, const long long* __restrict__ ioff, long long* pA)
{
    const int A = blockIdx.x * blockDim.x + threadIdx.x;
    if (A < nc) pA[A] = ioff[(long)A * nc] + A;
}
__global__ void k_mkey(int nm, const unsigned long long* __restrict__ u, int* mkey, const long long* nmd, const BSt* st)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= nm) return;
    int* o = mkey + 5 * m;
    if (nmd && (m >= *nmd || (st->over & OV_A2))) {
        o[0] = o[1] = o[2] = o[3] = o[4] = 0;
        return;
    }
    const unsigned long long k = u[m];
    o[0] = (int)(k >> 44), o[1] = (int)((k >> 24) & 0xFFFFF), o[2] = (int)((k >> 16) & 255) - 128, o[3] = (int)((k >> 8) & 255) - 128,
    o[4] = (int)(k & 255) - 128;
}
__global__ void k_nfar(int nm, const unsigned* __restrict__ mask, int* nfar)
{
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
    if (w >= nm) return;
    int v = __popc(mask[(size_t)w * W + l]);
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    if (l == 0) nfar[w] = v;
}
__global__ void k_a2_midx(int cap, const unsigned long long* __restrict__ u, const unsigned long long* __restrict__ klz,
                          const unsigned long long* __restrict__ kyz, const int* __restrict__ nfar, atm2::Trip* tr, unsigned* skey, int* ival,
                          const BSt* st)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= cap) return;
    ival[t] = t;
    if (t >= st->a2[1] || (st->over & OV_A2)) {
        skey[t] = 2047;
        return;
    }
    const int nm = (int)st->a2[2];
    tr[t].mLZ = lower(u, nm, klz[t]), tr[t].mYZ = lower(u, nm, kyz[t]);
    skey[t] = 1024 - nfar[tr[t].mYZ];
}
__global__ void k_gather_u64(long n, const int* __restrict__ id, const unsigned long long* __restrict__ src, unsigned long long* dst)
{
    const long k = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) dst[k] = src[id[k]];
}
__global__ void k_nk(int cg, const int* __restrict__ capd, const int* __restrict__ gcnt, int* nk, const BSt* st)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x, cap = *capd;
    if (g < min((long long)cg, st->a2[3])) nk[g] = (gcnt[g] + cap - 1) / cap;
}
__global__ void k_a2_place(int cap, const int* __restrict__ gs, const int* __restrict__ gcnt, const int* __restrict__ nk, const int* __restrict__ perm,
                           const atm2::Trip* __restrict__ src, atm2::Trip* dst, const BSt* st)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x, ng = (int)st->a2[3];
    if (i >= min((long long)cap, st->a2[1]) || (st->over & OV_A2)) return;
    const int g = upper(gs, ng, i) - 1, n = gcnt[g], K = nk[g], j = i - gs[g], k = j % K;
    dst[gs[g] + k * (n / K) + min(k, n % K) + j / K] = src[perm[i]];
}
__host__ __device__ inline unsigned fmix(unsigned h)
{
    h ^= h >> 16, h *= 0x85ebca6bu, h ^= h >> 13, h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}
__device__ __forceinline__ void a2_item(int it, int ng, const unsigned long long* __restrict__ gu, const int* __restrict__ gs,
                                        const int* __restrict__ gcnt, const int* __restrict__ nk, const int* __restrict__ ioff,
                                        const atm2::Trip* __restrict__ trips, const int* __restrict__ nfar, const unsigned long long* __restrict__ u, int nm,
                                        const double* __restrict__ ctr, const double* L, atm2::Item* item, unsigned* wkey, int* ival)
{
    const int g = upper(ioff, ng, it) - 1, k = it - ioff[g], n = gcnt[g], K = nk[g];
    const unsigned long long gk = gu[g];
    atm2::Item r{};
    r.L = (int)(gk >> 44), r.Y = (int)((gk >> 24) & 0xFFFFF);
    const int yn[3] = {(int)((gk >> 16) & 255) - 128, (int)((gk >> 8) & 255) - 128, (int)(gk & 255) - 128};
    r.t0 = gs[g] + k * (n / K) + min(k, n % K), r.nt = n / K + (k < n % K);
    int w = 0;
    for (int q = 0; q < r.nt; ++q) w += nfar[trips[r.t0 + q].mYZ];
    r.w = (float)w;
    for (int d = 0; d < 3; ++d) {
        const double v = ctr[3 * r.Y + d] + cpair::lat(yn[0], yn[1], yn[2], L, d) - ctr[3 * r.L + d], q = rint(v * atm2::QH) / atm2::QH;
        r.yh[d] = (float)q, r.yl[d] = (float)(v - q);
    }
    r.mLY = lower(u, nm, gk);
    const bool l_after = r.L > r.Y || (r.L == r.Y && (0 > yn[0] || (0 == yn[0] && (0 > yn[1] || (0 == yn[1] && 0 > yn[2])))));
    const unsigned t = (fmix((unsigned)r.L) >> 31) ^ (fmix((unsigned)r.Y) >> 31);
    r.anchor = (unsigned)l_after == t ? r.L : r.Y;
    item[it] = r, wkey[it] = 0xFFFFFFFFu - (unsigned)w, ival[it] = it;
}
__global__ void k_a2_items(int cap, const unsigned long long* __restrict__ gu, const int* __restrict__ gs, const int* __restrict__ gcnt,
                           const int* __restrict__ nk, const int* __restrict__ ioff, const atm2::Trip* __restrict__ trips, const int* __restrict__ nfar,
                           const unsigned long long* __restrict__ u, A2In in, atm2::Item* item, unsigned* wkey, int* ival, const BSt* st)
{
    const int it = blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= cap) return;
    if (it >= st->a2[4] || (st->over & OV_A2)) {
        item[it] = atm2::Item{}, wkey[it] = 0xFFFFFFFFu, ival[it] = it;
        return;
    }
    a2_item(it, (int)st->a2[3], gu, gs, gcnt, nk, ioff, trips, nfar, u, (int)st->a2[2], in.ctr, in.g.L, item, wkey, ival);
}
__global__ void k_a2_wc(int nitem, const int* __restrict__ id, const atm2::Item* __restrict__ src, atm2::Item* dst, unsigned long long* wc)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nitem) return;
    const atm2::Item r = src[id[k]];
    dst[k] = r;
    if (wc) atomicAdd(wc + r.anchor, (unsigned long long)r.w);
}
__global__ void k_a2_own(int cap, int nc, int R, int r, const atm2::Item* __restrict__ item, const unsigned long long* __restrict__ pre, char* mine,
                         const BSt* st)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= cap) return;
    if (k >= st->a2[4]) {
        mine[k] = 0;
        return;
    }
    const int a = item[k].anchor;
    const double tot = (double)pre[nc], mid = 0.5 * ((double)pre[a] + (double)pre[a + 1]);
    mine[k] = min(R - 1, (int)(mid * R / fmax(tot, 1e-300))) == r;
}

__global__ void k_a2_n0(const long long* __restrict__ ioff, long np, long long cimg, BSt* st)
{
    st->a2[0] = ioff[np];
    if (ioff[np] > cimg) st->over |= OV_A2;
}
__global__ void k_a2_n1(const long long* __restrict__ toff, int nc, long long cimg, long long ctrip, int* capg, BSt* st)
{
    const long long nt = toff[min(st->a2[0], cimg) + nc];
    st->a2[1] = nt, *capg = max(2, (int)ceil((double)nt / 8192.0));
    if (nt > ctrip) st->over |= OV_A2;
}
__global__ void k_a2_n2(const int* __restrict__ nsel, long long ctrip, long long cm, BSt* st)
{
    const long long nm = *nsel - (st->a2[1] < ctrip);
    st->a2[2] = nm;
    if (nm > cm) st->over |= OV_A2;
}
__global__ void k_a2_n3(const int* __restrict__ nsel, long long ctrip, BSt* st) { st->a2[3] = *nsel - (st->a2[1] < ctrip); }
__global__ void k_a2_n4(const int* __restrict__ ioff2, long long ctrip, long long citem, BSt* st)
{
    const long long n = ioff2[max(0LL, min(st->a2[3], ctrip))];
    st->a2[4] = n;
    if (n > citem) st->over |= OV_A2;
}
__global__ void k_a2_n5(const int* __restrict__ nsel, BSt* st) { st->a2[5] = nsel ? *nsel : st->a2[4]; }
__global__ void k_fill3(long long cap, unsigned long long* gk, const unsigned long long* __restrict__ klz, const unsigned long long* __restrict__ kyz,
                        unsigned long long* k3, const BSt* st)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cap) return;
    const bool in = i < st->a2[1] && !(st->over & OV_A2);
    if (!in) gk[i] = ~0ull;
    k3[i] = gk[i], k3[cap + i] = in ? klz[i] : ~0ull, k3[2 * cap + i] = in ? kyz[i] : ~0ull;
}
__global__ void k_a2_pad(int cap, const int* __restrict__ n, atm2::Item* items)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < cap && k >= *n) items[k] = atm2::Item{};
}

struct A2Build {
    double rc3 = CUT_3;
    DBuf<long long> cnt, ioff, pA, tcnt, toff;
    DBuf<unsigned long long> gk, klz, kyz, k3, k3s, gkp, gks, gu, u, wc, wpre;
    DBuf<int4> img;
    DBuf<atm2::Trip> tr;
    DBuf<unsigned> skey, skey2, wkey, wkey2;
    DBuf<int> ival, perm1, perm, nfar, gcnt, gs, nk, ioff2, iid, iid2, nsel, capg;
    DBuf<atm2::Item> it0, it1;
    DBuf<char> flag;
    Tmp tmp;
    long long cimg = 0, ctrip = 0, cm = 0, citem = 0;
    int nm = 0, nitem = 0;
    long ntrip = 0;
    bool probed = true;
    const atm2::Item* all = nullptr;
    template <class T>
    T get(const T* d, cudaStream_t s)
    {
        T h;
        CK(cudaMemcpyAsync(&h, d, sizeof(T), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        return h;
    }
    static void grow(long long& c, long long n) { c = std::max(c, n + n / 8); }
    void build(Clusters& cl, const double* x, bool per, const double* L, double skin, int r, int R, cudaStream_t s, DBuf<atm2::Item>& items,
               DBuf<atm2::Trip>& trips, DBuf<int>& mkey, DBuf<unsigned>& mask, int& mine, bool probe, BSt* st)
    {
        probed = probe = probe || !citem;
        const int nc = cl.nc;
        const long np = (long)nc * nc;
        const double lin = rc3 + 2 * skin + 1e-6;
        const A2In in{cl.lo.p, cl.hi.p, cl.ctr.p, cl.hd.p, geo(per, L), nc, lin * lin, lin};
        cnt.keep(np + 1), ioff.keep(np + 1), nsel.keep(1), pA.keep(nc), capg.keep(1);
        CK(cudaMemsetAsync(cnt.p, 0, (np + 1) * 8, s));
        int* err = &st->ea2;
        const unsigned gp = (unsigned)((np + 127) / 128);
        k_a2_img<<<gp, 128, 0, s>>>(in, cnt.p, nullptr, nullptr, err, 0, st);
        tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, cnt.p, ioff.p, np + 1, s); });
        long long nimg = 0;
        if (probe) {
            int e1 = 0;
            CK(cudaMemcpyAsync(&nimg, ioff.p + np, 8, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(&e1, err, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            if (e1) throw std::runtime_error("atm2: cell much smaller than the ATM cutoff");
            grow(cimg, std::max<long long>(nimg, 1));
        }
        k_a2_n0<<<1, 1, 0, s>>>(ioff.p, np, cimg, st);
        img.keep(cimg);
        k_a2_img<<<gp, 128, 0, s>>>(in, nullptr, ioff.p, img.p, err, cimg, st);
        k_pA<<<(nc + 127) / 128, 128, 0, s>>>(nc, ioff.p, pA.p);
        const long cthr = (long)cimg + nc;
        tcnt.keep(cthr + 1), toff.keep(cthr + 1);
        CK(cudaMemsetAsync(tcnt.p, 0, (cthr + 1) * 8, s));
        const unsigned gt = (unsigned)((cthr + 127) / 128);
        k_a2_trip<<<gt, 128, 0, s>>>(in, cimg, 0, ioff.p, img.p, pA.p, tcnt.p, nullptr, nullptr, nullptr, nullptr, nullptr, st);
        tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, tcnt.p, toff.p, cthr + 1, s); });
        if (probe) {
            ntrip = get(toff.p + nimg + nc, s);
            grow(ctrip, std::max<long long>(ntrip, 1));
            if (3 * ctrip > INT32_MAX) throw std::runtime_error("atm2: more than 715827882 triplets of capacity (3 mask keys each in an int count)");
        }
        k_a2_n1<<<1, 1, 0, s>>>(toff.p, nc, cimg, ctrip, capg.p, st);
        const int nt = (int)ctrip;
        gk.keep(nt), klz.keep(nt), kyz.keep(nt), tr.keep(nt), k3.keep(3 * (size_t)nt), k3s.keep(3 * (size_t)nt), u.keep(3 * (size_t)nt);
        k_a2_trip<<<gt, 128, 0, s>>>(in, cimg, ctrip, ioff.p, img.p, pA.p, nullptr, toff.p, gk.p, klz.p, kyz.p, tr.p, st);
        const unsigned g1 = (unsigned)((nt + 127) / 128 + 1);
        k_fill3<<<g1, 128, 0, s>>>(nt, gk.p, klz.p, kyz.p, k3.p, st);
        tmp.run([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortKeys(t, b, k3.p, k3s.p, 3 * nt, 0, 64, s); });
        tmp.run([&](void* t, size_t& b) { return cub::DeviceSelect::Unique(t, b, k3s.p, u.p, nsel.p, 3 * nt, s); });
        if (probe) {
            nm = get(nsel.p, s) - (ntrip < ctrip);
            grow(cm, std::max(nm, 1));
            if (cm > INT32_MAX / W) throw std::runtime_error("atm2: more than 67108863 masks (32 rows each in an int index)");
        }
        k_a2_n2<<<1, 1, 0, s>>>(nsel.p, ctrip, cm, st);
        const int nmc = (int)cm;
        mkey.keep(5 * (size_t)nmc), mask.keep((size_t)nmc * W), nfar.keep(nmc);
        k_mkey<<<(nmc + 127) / 128, 128, 0, s>>>(nmc, u.p, mkey.p, st->a2 + 2, st);
        atm2::Lat lt;
        std::copy(L, L + 9, lt.L);
        atm2::k_atm2_mask<<<(unsigned)(((size_t)nmc * W + 127) / 128), 128, 0, s>>>(nmc, mkey.p, cl.sa2.p, x, lt, rc3 * rc3, mask.p);
        k_nfar<<<(unsigned)(((size_t)nmc * 32 + 127) / 128), 128, 0, s>>>(nmc, mask.p, nfar.p);
        skey.keep(nt), skey2.keep(nt), ival.keep(nt), perm1.keep(nt), perm.keep(nt), gkp.keep(nt), gks.keep(nt), gu.keep(nt);
        gcnt.keep(nt + 1), gs.keep(nt + 1), nk.keep(nt + 1), ioff2.keep(nt + 1);
        CK(cudaMemsetAsync(gcnt.p, 0, (nt + 1) * 4, s));
        CK(cudaMemsetAsync(nk.p, 0, (nt + 1) * 4, s));
        k_a2_midx<<<g1, 128, 0, s>>>(nt, u.p, klz.p, kyz.p, nfar.p, tr.p, skey.p, ival.p, st);
        tmp.run([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortPairs(t, b, skey.p, skey2.p, ival.p, perm1.p, nt, 0, 11, s); });
        k_gather_u64<<<g1, 128, 0, s>>>(nt, perm1.p, gk.p, gkp.p);
        tmp.run([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortPairs(t, b, gkp.p, gks.p, perm1.p, perm.p, nt, 0, 64, s); });
        tmp.run([&](void* t, size_t& b) { return cub::DeviceRunLengthEncode::Encode(t, b, gks.p, gu.p, gcnt.p, nsel.p, nt, s); });
        k_a2_n3<<<1, 1, 0, s>>>(nsel.p, ctrip, st);
        tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, gcnt.p, gs.p, nt + 1, s); });
        k_nk<<<g1, 128, 0, s>>>(nt, capg.p, gcnt.p, nk.p, st);
        tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, nk.p, ioff2.p, nt + 1, s); });
        if (probe) {
            const int ng = get(nsel.p, s) - (ntrip < ctrip);
            nitem = get(ioff2.p + ng, s);
            grow(citem, std::max(nitem, 1));
        }
        k_a2_n4<<<1, 1, 0, s>>>(ioff2.p, ctrip, citem, st);
        trips.keep(nt);
        k_a2_place<<<g1, 128, 0, s>>>(nt, gs.p, gcnt.p, nk.p, perm.p, tr.p, trips.p, st);
        const int ni = (int)citem;
        it0.keep(ni), it1.keep(ni), wkey.keep(ni), wkey2.keep(ni), iid.keep(ni), iid2.keep(ni);
        const unsigned gi = (unsigned)((ni + 127) / 128 + 1);
        k_a2_items<<<gi, 128, 0, s>>>(ni, gu.p, gs.p, gcnt.p, nk.p, ioff2.p, trips.p, nfar.p, u.p, in, it0.p, wkey.p, iid.p, st);
        tmp.run([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortPairs(t, b, wkey.p, wkey2.p, iid.p, iid2.p, ni, 0, 32, s); });
        if (!probe) nm = nmc, nitem = ni;
        if (R == 1) {
            items.keep(ni);
            k_a2_wc<<<gi, 128, 0, s>>>(ni, iid2.p, it0.p, items.p, nullptr);
            mine = nitem, all = items.p;
            k_a2_n5<<<1, 1, 0, s>>>(nullptr, st);
        } else {
            wc.keep(nc + 1), wpre.keep(nc + 1), flag.keep(ni), items.keep(ni);
            CK(cudaMemsetAsync(wc.p, 0, (nc + 1) * 8, s));
            k_a2_wc<<<gi, 128, 0, s>>>(ni, iid2.p, it0.p, it1.p, wc.p);
            all = it1.p;
            tmp.run([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveSum(t, b, wc.p, wpre.p, nc + 1, s); });
            k_a2_own<<<gi, 128, 0, s>>>(ni, nc, R, r, it1.p, wpre.p, flag.p, st);
            tmp.run([&](void* t, size_t& b) { return cub::DeviceSelect::Flagged(t, b, it1.p, flag.p, items.p, nsel.p, ni, s); });
            k_a2_n5<<<1, 1, 0, s>>>(nsel.p, st);
            k_a2_pad<<<gi, 128, 0, s>>>(ni, nsel.p, items.p);
            mine = probe ? get(nsel.p, s) : ni;
        }
        CK(cudaGetLastError());
    }
};

struct BIn {
    const int *aoff, *coff, *a2s, *c2s, *kk;
    const long long* poff;
    const Geo* geo;
    int B;
};
__device__ __forceinline__ int pair_of(const BIn& b, long w, int& I, int& J)
{
    const int s = upper(b.poff, b.B + 1, (long long)w) - 1, c0 = b.coff[s], nc = b.coff[s + 1] - c0;
    const long wl = w - b.poff[s];
    I = c0 + (int)(wl / nc), J = c0 + (int)(wl % nc);
    return s;
}
__global__ void kb_skey(int N, const int* __restrict__ sorted, const int* __restrict__ a2s, unsigned* key)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < N) key[k] = (unsigned)a2s[sorted[k]];
}
__global__ void kb_rank(int N, const int* __restrict__ sorted, const int* __restrict__ a2s, const int* __restrict__ aoff, int* rank)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < N) rank[sorted[k]] = k - aoff[a2s[sorted[k]]];
}
__global__ void kb_ext(int nc, const int* __restrict__ c2s, const double* __restrict__ lo, const double* __restrict__ hi, unsigned long long* ext)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    double e = 0;
    for (int d = 0; d < 3; ++d) e = fmax(e, 0.5 * (hi[3 * c + d] - lo[3 * c + d]));
    atomicMax(ext + c2s[c], (unsigned long long)__double_as_longlong(e));
}
__global__ void kb_cp_list(CpIn in, BIn b, double lim, long np, long long* cnt, const long long* off, cpair::Ent* ent, double* T, int* err,
                           const BSt* st)
{
    const long w = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= np || (ent && (st->over & OV_CP))) return;
    int I, J;
    const int s = pair_of(b, w, I, J);
    if (J < I) {
        if (!ent && lane == 0) cnt[w] = 0;
        return;
    }
    in.g = b.geo[s], in.k = ent ? b.kk[s] : 0;
    const int n = cp_pair(in, lim, I, J, off + w, nullptr, ent, T, nullptr);
    if (n < 0) {
        if (lane == 0) atomicOr(err, 1);
        return;
    }
    if (!ent && lane == 0) cnt[w] = n;
}
__device__ __forceinline__ void cl_entries(const BIn& b, const long long* __restrict__ off, int I, long long& e0, long long& e1)
{
    const int s = b.c2s[I], c0 = b.coff[s], nc = b.coff[s + 1] - c0;
    const long long p = b.poff[s] + (long long)(I - c0) * nc;
    e0 = off[p], e1 = off[p + nc];
}
__global__ void kb_items_count(int nc, BIn b, int kmax, const long long* __restrict__ off, long long* ni)
{
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= nc) return;
    long long e0, e1;
    cl_entries(b, off, I, e0, e1);
    ni[I] = (e1 - e0 + kmax - 1) / kmax;
}
__global__ void kb_items(int nc, BIn b, int kmax, const long long* __restrict__ off, const long long* __restrict__ ioff, cpair::Item* item, long long cap,
                         const BSt* st)
{
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    if (I >= nc || (st->over & OV_CP)) return;
    long long e0, e1, k = ioff[I];
    cl_entries(b, off, I, e0, e1);
    for (long long e = e0; e < e1 && k < cap; e += kmax, ++k) item[k] = cpair::Item{I, (int)e, (int)min(e + kmax, e1), 0};
}
__global__ void kb_kk(int B, const unsigned long long* __restrict__ ext, double skin, double rcmax, int* kk)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < B) kk[q] = cpair::k_of(rcmax, skin, __longlong_as_double((long long)ext[q]));
}
__global__ void kb_cp_n(int fill, const long long* __restrict__ end0, const long long* __restrict__ end1, long long c0, long long c1, BSt* st)
{
    const long long n0 = *end0, n1 = *end1;
    if (fill) st->cp[0] = n0, st->cp[4] = n1;
    else st->ne[0] = n0, st->ne[1] = n1;
    if (n0 > c0 || n1 > c1) st->over |= OV_CP;
}
__global__ void kb_pad_items(long long cap, const long long* __restrict__ n, cpair::Item* item, cpair::Ent* ent, const BSt* st)
{
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < cap && (k >= *n || (st->over & OV_CP))) item[k] = cpair::Item{0, 0, 0, 0};
    if (k == 0 && (st->over & OV_CP)) ent[0] = cpair::Ent{};
}
__global__ void kb_slots(int nslot, const int* __restrict__ c2s, const int* __restrict__ kk, const int* __restrict__ slot, const int* __restrict__ sp,
                         const double* __restrict__ xu, const double* __restrict__ ctr, float4* __restrict__ ph, float4* __restrict__ pl)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < nslot) cpair::slot_rec(g, kk[c2s[g / W]], slot, sp, xu, ctr, ph, pl);
}
__global__ void kb_a2_img(A2In in, BIn b, long np, long long* cnt, const long long* off, int4* img, int* err, long long cap, const BSt* st)
{
    const long w = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= np || (img && (st->over & OV_A2))) return;
    int A, c;
    in.g = b.geo[pair_of(b, w, A, c)];
    const int n = c >= A ? a2_img(in, A, c, img ? img + off[w] : nullptr, img ? cap - off[w] : 0) : 0;
    if (n < 0) {
        atomicOr(err, 1);
        return;
    }
    if (!img) cnt[w] = n;
}
__global__ void kb_pA(int nc, BIn b, const long long* __restrict__ ioff, long long* pA, long long* ib)
{
    const int A = blockIdx.x * blockDim.x + threadIdx.x;
    if (A > nc) return;
    long long v;
    if (A == nc) v = ioff[b.poff[b.B]];
    else {
        const int s = b.c2s[A], c0 = b.coff[s];
        v = ioff[b.poff[s] + (long long)(A - c0) * (b.coff[s + 1] - c0)];
    }
    ib[A] = v, pA[A] = v + A;
}
__global__ void kb_a2_trip(A2In in, BIn b, int nc, long t0, long nt, const long long* __restrict__ pA, const long long* __restrict__ ib,
                           const int4* __restrict__ img, long long* cnt, const long long* toff, unsigned long long* gk, unsigned long long* klz,
                           unsigned long long* kyz, atm2::Trip* tr, long long cimg, long long ctrip, const BSt* st)
{
    const long t = t0 + (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= t0 + (nt < 0 ? min(st->a2[0], cimg) + nc : nt) || (st->over & OV_A2)) return;
    const int A = upper(pA, nc, (long long)t) - 1, p = (int)(t - pA[A]) - 1;
    in.g = b.geo[b.c2s[A]];
    const int n = a2_trips(in, A, p, img + ib[A], ib[A + 1] - ib[A], toff ? toff[t] - toff[t0] : 0, toff ? gk : nullptr, klz, kyz, tr, ctrip);
    if (!toff) cnt[t] = n;
}
__global__ void kb_capg(int B, const long long* __restrict__ ts, int* cap)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < B) cap[q] = max(2, (int)ceil((double)(ts[q + 1] - ts[q]) / 8192.0));
}
__global__ void k_a2_set(long long v, int k, BSt* st) { st->a2[k] = v; }
__global__ void kb_tstart(int B, const int* __restrict__ coff, const long long* __restrict__ pA, const long long* __restrict__ toff, long long* ts,
                          const BSt* st)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s <= B) ts[s] = st->over & OV_A2 ? 0 : toff[pA[coff[s]]];
}
__global__ void kb_a2_mask(int nm, const int* __restrict__ key, const int* __restrict__ slot, const double* __restrict__ xu, BIn b,
                           double c3, unsigned* __restrict__ mask)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nm * W) return;
    const int m = id / W, i = id - m * W;
    mask[id] = atm2::mask_row(key + 5 * m, i, slot, xu, b.geo[b.c2s[key[5 * m]]].L, c3);
}
__global__ void kb_nk(int cg, BIn b, const unsigned long long* __restrict__ gu, const int* __restrict__ cap, const int* __restrict__ gcnt, int* nk,
                      const BSt* st)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= min((long long)cg, st->a2[3]) || (st->over & OV_A2)) return;
    const int c = cap[b.c2s[(int)(gu[g] >> 44)]];
    nk[g] = (gcnt[g] + c - 1) / c;
}
__global__ void kb_a2_items(int cap, const unsigned long long* __restrict__ gu, const int* __restrict__ gs, const int* __restrict__ gcnt,
                            const int* __restrict__ nk, const int* __restrict__ ioff, const atm2::Trip* __restrict__ trips,
                            const int* __restrict__ nfar, const unsigned long long* __restrict__ u, const double* __restrict__ ctr, BIn b,
                            atm2::Item* item, unsigned* wkey, int* ival, const BSt* st)
{
    const int it = blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= cap) return;
    if (it >= st->a2[4] || (st->over & OV_A2)) {
        item[it] = atm2::Item{}, wkey[it] = 0xFFFFFFFFu, ival[it] = it;
        return;
    }
    const int ng = (int)st->a2[3], nm = (int)st->a2[2];
    const int g = upper(ioff, ng, it) - 1;
    a2_item(it, ng, gu, gs, gcnt, nk, ioff, trips, nfar, u, nm, ctr, b.geo[b.c2s[(int)(gu[g] >> 44)]].L, item, wkey, ival);
}

struct BClusters {
    int N = 0, nc = 0;
    std::unordered_map<int, std::vector<std::vector<int4>>> tr;
    std::vector<int> lsz;
    DBuf<int4> dseg;
    DBuf<int> dsb, axis, rank, perm, perm2, perm3, ival, scp, sa2;
    DBuf<unsigned> sk, sk2;
    DBuf<int2> leaf;
    DBuf<unsigned long long> key, key2, ext, exts;
    DBuf<double> lo, hi, ctr, hd;
    Tmp tmp;
    void build(int B, const std::vector<int>& aoff, const int* aoff_d, const int* a2s, const int* c2s, const double* x, const int* sp, cudaStream_t s)
    {
        N = aoff[B];
        std::vector<const std::vector<std::vector<int4>>*> lv(B);
        size_t D = 1;
        for (int b = 0; b < B; ++b) {
            const int n = aoff[b + 1] - aoff[b];
            auto it = tr.find(n);
            if (it == tr.end()) it = tr.emplace(n, levels(n)).first;
            lv[b] = &it->second, D = std::max(D, it->second.size());
        }
        std::vector<int4> all;
        std::vector<int> sb;
        std::vector<int2> lf;
        lsz.assign(D, 0);
        for (size_t l = 0; l < D; ++l)
            for (int b = 0; b < B; ++b) {
                const auto& L = *lv[b];
                for (const int4& g : L[std::min(l, L.size() - 1)]) {
                    const int o = aoff[b];
                    if (l + 1 < D) all.push_back(make_int4(g.x + o, g.y + o, g.z, 0)), sb.push_back(g.x + o), ++lsz[l];
                    else lf.push_back(make_int2(g.x + o, g.y + o));
                }
            }
        nc = (int)lf.size();
        size_t mseg = 1;
        for (int v : lsz) mseg = std::max(mseg, (size_t)v);
        dseg.keep(std::max<size_t>(all.size(), 1)), dsb.keep(std::max<size_t>(sb.size(), 1)), leaf.keep(nc), axis.keep(mseg);
        h2d(dseg.p, all.data(), all.size() * sizeof(int4), s), h2d(dsb.p, sb.data(), sb.size() * 4, s);
        h2d(leaf.p, lf.data(), lf.size() * sizeof(int2), s);
        rank.keep(3 * (size_t)N), perm.keep(N), perm2.keep(N), perm3.keep(N), ival.keep(N), key.keep(N), key2.keep(N), sk.keep(N), sk2.keep(N);
        ext.keep(1), exts.keep(B);
        scp.keep((size_t)nc * W), sa2.keep((size_t)nc * W), lo.keep(3 * (size_t)nc), hi.keep(3 * (size_t)nc), ctr.keep(3 * (size_t)nc), hd.keep(nc);
        const unsigned g = (unsigned)((N + 127) / 128);
        int sbits = 1;
        while ((1 << sbits) < B) ++sbits;
        for (int d = 0; d < 3; ++d) {
            k_okey<<<g, 128, 0, s>>>(N, d, x, key.p, ival.p);
            tmp.run([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortPairs(t, b, key.p, key2.p, ival.p, perm2.p, N, 0, 64, s); });
            kb_skey<<<g, 128, 0, s>>>(N, perm2.p, a2s, sk.p);
            tmp.run([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortPairs(t, b, sk.p, sk2.p, perm2.p, perm3.p, N, 0, sbits, s); });
            kb_rank<<<g, 128, 0, s>>>(N, perm3.p, a2s, aoff_d, rank.p + (size_t)d * N);
        }
        k_iota<<<g, 128, 0, s>>>(N, perm.p);
        size_t off = 0;
        for (size_t l = 0; l + 1 < D; ++l) {
            const int ns = lsz[l];
            k_axis<<<ns, 128, 0, s>>>(dseg.p + off, perm.p, x, axis.p);
            k_segkey<<<g, 128, 0, s>>>(N, ns, dsb.p + off, axis.p, rank.p, perm.p, key.p);
            int bits = 32;
            while ((1ull << (bits - 32)) < (unsigned long long)ns) ++bits;
            tmp.run([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortPairs(t, b, key.p, key2.p, perm.p, perm2.p, N, 0, bits, s); });
            std::swap(perm.p, perm2.p);
            off += ns;
        }
        CK(cudaMemsetAsync(ext.p, 0, 8, s));
        CK(cudaMemsetAsync(exts.p, 0, (size_t)B * 8, s));
        k_leaves<<<nc, W, 0, s>>>(N, leaf.p, perm.p, sp, x, rank.p, scp.p, sa2.p, lo.p, hi.p, ctr.p, hd.p, ext.p);
        kb_ext<<<(nc + 127) / 128, 128, 0, s>>>(nc, c2s, lo.p, hi.p, exts.p);
        CK(cudaGetLastError());
    }
};

struct BCp {
    double rcn = CUT_CN, rc2 = CUT_2;
    struct DL {
        DBuf<cpair::Ent> ent;
        DBuf<cpair::Item> item;
        DBuf<double> T;
        long ne = 0, ni = 0;
    } d[2];
    DBuf<long long> cnt, off, icnt, ioff;
    DBuf<int> kk;
    DBuf<float4> ph, pl;
    Tmp tmp;
    static constexpr int kmax = 16;
    long long cne[2] = {0, 0}, cni[2] = {0, 0};
    bool probed = true;
    void build(const BClusters& cl, BIn& b, long np, const double* x, const int* sp, double skin, cudaStream_t s, bool probe, BSt* st)
    {
        probed = probe = probe || !cni[0];
        const double lims[2] = {rcn + 2 * skin, rc2 + 2 * skin};
        CpIn in{cl.lo.p, cl.hi.p, cl.ctr.p, cl.hd.p, x, cl.scp.p, Geo{}, 0, 0, 0};
        const int nc = cl.nc;
        cnt.keep(2 * (np + 1)), off.keep(2 * (np + 1)), kk.keep(b.B), icnt.keep(2 * ((size_t)nc + 1)), ioff.keep(2 * ((size_t)nc + 1));
        CK(cudaMemsetAsync(cnt.p, 0, 2 * (np + 1) * 8, s));
        int* err = &st->ecp;
        const unsigned gw = (unsigned)((np * 32 + 127) / 128);
        for (int l = 0; l < 2; ++l) {
            kb_cp_list<<<gw, 128, 0, s>>>(in, b, lims[l], np, cnt.p + l * (np + 1), nullptr, nullptr, nullptr, err, st);
            tmp.run([&](void* t, size_t& bb) { return cub::DeviceScan::ExclusiveSum(t, bb, cnt.p + l * (np + 1), off.p + l * (np + 1), np + 1, s); });
        }
        kb_kk<<<(b.B + 127) / 128, 128, 0, s>>>(b.B, cl.exts.p, skin, std::max(rcn, rc2), kk.p);
        b.kk = kk.p;
        if (probe) {
            long long h1[2];
            int e1 = 0;
            for (int l = 0; l < 2; ++l) CK(cudaMemcpyAsync(h1 + l, off.p + l * (np + 1) + np, 8, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(&e1, err, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            if (e1) throw std::runtime_error("cluster pairs: cell much smaller than the cutoff");
            for (int l = 0; l < 2; ++l) {
                if (h1[l] >= (1L << 31)) throw std::runtime_error("cluster pairs: more than 2^31 entries");
                cne[l] = std::max(cne[l], std::max(h1[l], 1LL) + h1[l] / 8), d[l].ne = h1[l];
            }
        }
        kb_cp_n<<<1, 1, 0, s>>>(0, off.p + np, off.p + (np + 1) + np, cne[0], cne[1], st);
        for (int l = 0; l < 2; ++l) {
            DL& dl = d[l];
            dl.ent.keep(cne[l]), dl.T.keep(3 * (size_t)cne[l]);
            in.cap = cne[l];
            kb_cp_list<<<gw, 128, 0, s>>>(in, b, lims[l], np, nullptr, off.p + l * (np + 1), dl.ent.p, dl.T.p, err, st);
            kb_items_count<<<(nc + 127) / 128, 128, 0, s>>>(nc, b, kmax, off.p + l * (np + 1), icnt.p + l * ((size_t)nc + 1));
            CK(cudaMemsetAsync(icnt.p + l * ((size_t)nc + 1) + nc, 0, 8, s));
            tmp.run([&](void* t, size_t& bb) {
                return cub::DeviceScan::ExclusiveSum(t, bb, icnt.p + l * ((size_t)nc + 1), ioff.p + l * ((size_t)nc + 1), nc + 1, s);
            });
        }
        long long h2[2] = {0, 0};
        if (probe) {
            for (int l = 0; l < 2; ++l) CK(cudaMemcpyAsync(h2 + l, ioff.p + l * ((size_t)nc + 1) + nc, 8, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            for (int l = 0; l < 2; ++l) cni[l] = std::max(cni[l], std::max(h2[l], 1LL) + h2[l] / 8);
        }
        kb_cp_n<<<1, 1, 0, s>>>(1, ioff.p + nc, ioff.p + ((size_t)nc + 1) + nc, cni[0], cni[1], st);
        for (int l = 0; l < 2; ++l) {
            DL& dl = d[l];
            dl.item.keep(cni[l]);
            kb_items<<<(nc + 127) / 128, 128, 0, s>>>(nc, b, kmax, off.p + l * (np + 1), ioff.p + l * ((size_t)nc + 1), dl.item.p, cni[l], st);
            if (!probe)
                kb_pad_items<<<(unsigned)((cni[l] + 127) / 128), 128, 0, s>>>(cni[l], ioff.p + l * ((size_t)nc + 1) + nc, dl.item.p, dl.ent.p, st);
            dl.ni = probe ? h2[l] : cni[l];
        }
        const int ns = nc * W;
        ph.keep(ns), pl.keep(ns);
        kb_slots<<<(ns + 127) / 128, 128, 0, s>>>(ns, b.c2s, kk.p, cl.scp.p, sp, x, cl.ctr.p, ph.p, pl.p);
        CK(cudaGetLastError());
    }
    cpair::View view(const DL& dl, const double* x, int nc, unsigned long long* acc, unsigned long long* gacc) const
    {
        cpair::View v{};
        v.ent = dl.ent.p, v.item = dl.item.p, v.ph = ph.p, v.pl = pl.p, v.x = x, v.T = dl.T.p, v.acc = acc, v.gacc = gacc;
        v.nslot = nc * W, v.nc = nc;
        return v;
    }
};

struct BA2 {
    double rc3 = CUT_3;
    DBuf<long long> cnt, ioff, pA, ib, tcnt, toff, ts;
    DBuf<unsigned long long> gk, klz, kyz, k3, k3s, gkp, gks, gu, u;
    DBuf<int4> img;
    DBuf<atm2::Trip> tr, trips;
    DBuf<unsigned> skey, skey2, wkey, wkey2, mask;
    DBuf<int> ival, perm1, perm, nfar, gcnt, gs, nk, ioff2, iid, iid2, nsel, mkey, cap, capg;
    DBuf<atm2::Item> it0, items;
    Tmp tmp;
    std::vector<long long> th;
    long long cimg = 0, ctrip = 0, cm = 0, citem = 0;
    long long n_launch = 0, n_count = 0;
    int nm = 0, nitem = 0;
    long nthr = 0;
    bool probed = true, parts = false;
    A2In in{};
    void count(const BClusters& cl, const BIn& b, long np, double skin, cudaStream_t s, bool probe, BSt* st)
    {
        probed = probe = probe || !citem || parts;
        const int nc = cl.nc;
        const double lin = rc3 + 2 * skin + 1e-6;
        in = A2In{cl.lo.p, cl.hi.p, cl.ctr.p, cl.hd.p, Geo{}, nc, lin * lin, lin};
        cnt.keep(np + 1), ioff.keep(np + 1), pA.keep(nc + 1), ib.keep(nc + 1), ts.keep(b.B + 1), cap.keep(b.B), capg.keep(1), nsel.keep(1);
        CK(cudaMemsetAsync(cnt.p, 0, (np + 1) * 8, s));
        int* err = &st->ea2;
        const unsigned gp = (unsigned)((np + 127) / 128);
        kb_a2_img<<<gp, 128, 0, s>>>(in, b, np, cnt.p, nullptr, nullptr, err, 0, st);
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceScan::ExclusiveSum(t, bb, cnt.p, ioff.p, np + 1, s); });
        long long nimg = 0;
        if (probe) {
            int e1 = 0;
            CK(cudaMemcpyAsync(&nimg, ioff.p + np, 8, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(&e1, err, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            if (e1) throw std::runtime_error("atm2: cell much smaller than the ATM cutoff");
            cimg = std::max<long long>(nimg, 1);
        }
        k_a2_n0<<<1, 1, 0, s>>>(ioff.p, np, cimg, st);
        img.keep(cimg);
        kb_a2_img<<<gp, 128, 0, s>>>(in, b, np, nullptr, ioff.p, img.p, err, cimg, st);
        kb_pA<<<(nc + 1 + 127) / 128, 128, 0, s>>>(nc, b, ioff.p, pA.p, ib.p);
        const long cthr = (long)cimg + nc;
        tcnt.keep(cthr + 1), toff.keep(cthr + 1);
        CK(cudaMemsetAsync(tcnt.p, 0, (cthr + 1) * 8, s));
        kb_a2_trip<<<(unsigned)((cthr + 127) / 128), 128, 0, s>>>(in, b, nc, 0, -1, pA.p, ib.p, img.p, tcnt.p, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                  cimg, 0, st);
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceScan::ExclusiveSum(t, bb, tcnt.p, toff.p, cthr + 1, s); });
        kb_tstart<<<(b.B + 1 + 127) / 128, 128, 0, s>>>(b.B, b.coff, pA.p, toff.p, ts.p, st);
        kb_capg<<<(b.B + 127) / 128, 128, 0, s>>>(b.B, ts.p, cap.p);
        if (probe) {
            nthr = (long)nimg + nc;
            th.resize(b.B + 1);
            CK(cudaMemcpyAsync(th.data(), ts.p, (size_t)(b.B + 1) * 8, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            parts = th[b.B] - th[0] > PASS_TRIP;
        }
    }
    void lists(const BClusters& cl, const BIn& b, const std::vector<int>& coff, int s0, int s1, const double* x, cudaStream_t s, bool probe, BSt* st)
    {
        const int nc = cl.nc;
        long t0 = 0, tn = -1;
        long long ntl = 0;
        if (probe) {
            long long pa[2];
            CK(cudaMemcpyAsync(pa, pA.p + coff[s0], 8, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(pa + 1, pA.p + coff[s1], 8, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            ntl = th[s1] - th[s0];
            t0 = pa[0], tn = pa[1] - pa[0];
            ctrip = std::max(ntl, 1LL);
            if (3 * ctrip > INT32_MAX) throw std::runtime_error("atm2: more than 715827882 triplets of capacity (3 mask keys each in an int count)");
            k_a2_set<<<1, 1, 0, s>>>(ntl, 1, st);
        } else k_a2_n1<<<1, 1, 0, s>>>(toff.p, nc, cimg, ctrip, capg.p, st);
        const int nt = (int)ctrip;
        gk.keep(nt), klz.keep(nt), kyz.keep(nt), tr.keep(nt), k3.keep(3 * (size_t)nt), k3s.keep(3 * (size_t)nt), u.keep(3 * (size_t)nt);
        const long gn = tn < 0 ? (long)cimg + nc : tn;
        if (gn)
            kb_a2_trip<<<(unsigned)((gn + 127) / 128), 128, 0, s>>>(in, b, nc, t0, tn, pA.p, ib.p, img.p, nullptr, toff.p, gk.p, klz.p, kyz.p, tr.p, cimg,
                                                                    ctrip, st);
        const unsigned g1 = (unsigned)((nt + 127) / 128 + 1);
        k_fill3<<<g1, 128, 0, s>>>(nt, gk.p, klz.p, kyz.p, k3.p, st);
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceRadixSort::SortKeys(t, bb, k3.p, k3s.p, 3 * nt, 0, 64, s); });
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceSelect::Unique(t, bb, k3s.p, u.p, nsel.p, 3 * nt, s); });
        if (probe) {
            CK(cudaMemcpyAsync(&nm, nsel.p, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            nm -= ntl < ctrip;
            cm = std::max(nm, 1);
            if (cm > INT32_MAX / W) throw std::runtime_error("atm2: more than 67108863 masks (32 rows each in an int index)");
        }
        k_a2_n2<<<1, 1, 0, s>>>(nsel.p, ctrip, cm, st);
        const int nmc = (int)cm;
        mkey.keep(5 * (size_t)nmc), mask.keep((size_t)nmc * W), nfar.keep(nmc);
        k_mkey<<<(nmc + 127) / 128, 128, 0, s>>>(nmc, u.p, mkey.p, st->a2 + 2, st);
        kb_a2_mask<<<(unsigned)(((size_t)nmc * W + 127) / 128), 128, 0, s>>>(nmc, mkey.p, cl.sa2.p, x, b, rc3 * rc3, mask.p);
        k_nfar<<<(unsigned)(((size_t)nmc * 32 + 127) / 128), 128, 0, s>>>(nmc, mask.p, nfar.p);
        skey.keep(nt), skey2.keep(nt), ival.keep(nt), perm1.keep(nt), perm.keep(nt), gkp.keep(nt), gks.keep(nt), gu.keep(nt);
        gcnt.keep(nt + 1), gs.keep(nt + 1), nk.keep(nt + 1), ioff2.keep(nt + 1);
        CK(cudaMemsetAsync(gcnt.p, 0, (nt + 1) * 4, s));
        CK(cudaMemsetAsync(nk.p, 0, (nt + 1) * 4, s));
        k_a2_midx<<<g1, 128, 0, s>>>(nt, u.p, klz.p, kyz.p, nfar.p, tr.p, skey.p, ival.p, st);
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceRadixSort::SortPairs(t, bb, skey.p, skey2.p, ival.p, perm1.p, nt, 0, 11, s); });
        k_gather_u64<<<g1, 128, 0, s>>>(nt, perm1.p, gk.p, gkp.p);
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceRadixSort::SortPairs(t, bb, gkp.p, gks.p, perm1.p, perm.p, nt, 0, 64, s); });
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceRunLengthEncode::Encode(t, bb, gks.p, gu.p, gcnt.p, nsel.p, nt, s); });
        k_a2_n3<<<1, 1, 0, s>>>(nsel.p, ctrip, st);
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceScan::ExclusiveSum(t, bb, gcnt.p, gs.p, nt + 1, s); });
        kb_nk<<<g1, 128, 0, s>>>(nt, b, gu.p, cap.p, gcnt.p, nk.p, st);
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceScan::ExclusiveSum(t, bb, nk.p, ioff2.p, nt + 1, s); });
        if (probe) {
            int ng = 0;
            CK(cudaMemcpyAsync(&ng, nsel.p, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            ng -= ntl < ctrip;
            CK(cudaMemcpyAsync(&nitem, ioff2.p + ng, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            citem = std::max(nitem, 1);
        }
        k_a2_n4<<<1, 1, 0, s>>>(ioff2.p, ctrip, citem, st);
        trips.keep(nt);
        k_a2_place<<<g1, 128, 0, s>>>(nt, gs.p, gcnt.p, nk.p, perm.p, tr.p, trips.p, st);
        const int ni = (int)citem;
        it0.keep(ni), items.keep(ni), wkey.keep(ni), wkey2.keep(ni), iid.keep(ni), iid2.keep(ni);
        const unsigned gi = (unsigned)((ni + 127) / 128 + 1);
        kb_a2_items<<<gi, 128, 0, s>>>(ni, gu.p, gs.p, gcnt.p, nk.p, ioff2.p, trips.p, nfar.p, u.p, cl.ctr.p, b, it0.p, wkey.p, iid.p, st);
        tmp.run([&](void* t, size_t& bb) { return cub::DeviceRadixSort::SortPairs(t, bb, wkey.p, wkey2.p, iid.p, iid2.p, ni, 0, 32, s); });
        k_a2_wc<<<gi, 128, 0, s>>>(ni, iid2.p, it0.p, items.p, nullptr);
        n_launch += ni, n_count += probe ? std::max(nitem, 1) : 0;
        if (!probe) nitem = ni;
        CK(cudaGetLastError());
    }
};

}
