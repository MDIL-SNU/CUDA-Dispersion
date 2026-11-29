#include "atm.h"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {
std::mutex g_atm_mu;
size_t g_atm_bytes = 0;
std::unordered_map<void*, size_t> g_atm_sizes;
cudaError_t atm_malloc(void** p, size_t n)
{
    const cudaError_t e = ::cudaMalloc(p, n);
    const std::lock_guard<std::mutex> lk(g_atm_mu);
    if (e == cudaSuccess) g_atm_sizes[*p] = n, g_atm_bytes += n;
    return e;
}
template <class T>
cudaError_t atm_malloc(T** p, size_t n)
{
    return atm_malloc((void**)p, n);
}
cudaError_t atm_free(void* p)
{
    {
        const std::lock_guard<std::mutex> lk(g_atm_mu);
        const auto it = g_atm_sizes.find(p);
        if (it != g_atm_sizes.end()) g_atm_bytes -= it->second, g_atm_sizes.erase(it);
    }
    return ::cudaFree(p);
}
}
#define cudaMalloc atm_malloc
#define cudaFree atm_free

namespace {
#include "../../d4/src/atm_prec.cuh"
#include "../../d4/src/pair_prec.cuh"
#include "../../d4/src/config.cuh"
#include "../../d4/src/host/memory.cuh"
#include "../../d4/src/kernels/common.cuh"
#include "../../d4/src/kernels/reduce.cuh"
#include "../../d4/src/kernels/cells.cuh"
#include "../../d4/src/kernels/atm.cuh"
#include "../../d4/src/host/lattice.cuh"
#include "../../d4/src/host/grid.cuh"
#include "../../d4/src/host/atm_tiles.cuh"
}

#include "../../d4/src/atm2.cuh"
#include "../../d4/src/gbuild.cuh"

namespace {

constexpr int MC = 5;
constexpr double FBL = -227.95592420641051;
constexpr int S2 = 8;
constexpr double RS9 = 4.0 / 3.0;

struct C6D3 {
    struct Tab {
        float fb[MC * S2 * MC * S2];
        int fbn;
    };
    __device__ __forceinline__ static void fix(const atm2::Args& A, const Tab& T, atm2::AV P, int p, atm2::AV O, int o, float& c6, float& dco,
                                               float& dcp)
    {
        const int r = 5 + A.S.K;
        if (P(r, p) + O(r, o) > (float)FBL) return;
        c6 = T.fb[__float_as_int(P(r + 1, p)) * T.fbn + __float_as_int(O(r + 1, o))];
        dco = dcp = 0.f;
    }
};

template <bool F32>
struct TileD3 {
    __device__ __forceinline__ static double r0(const AtmArgs& P, int tp, int to) { return P.r0t[tp * P.ns + to]; }
    __device__ __forceinline__ static void fix(const AtmArgs& P, int ap, int ao, double& c6, double& dcp, double& dco)
    {
        const double ta = P.tlog[ap], to = P.tlog[ao];
        if (F32 ? (float)ta + (float)to > (float)FBL : ta + to > FBL) return;
        c6 = P.fb[P.code[ap] * (MC * P.ns) + P.code[ao]], dcp = dco = 0.0;
    }
};

__global__ void k_in(int N, const int* __restrict__ perm, const double* __restrict__ x_ang, double inv_ang,
                     const double* __restrict__ cell, const double* __restrict__ binv, int p0, int p1, int p2,
                     const int* __restrict__ type, double* __restrict__ xc, int* __restrict__ spc)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const int i = perm ? perm[p] : p, per[3] = {p0, p1, p2};
    const double px = x_ang[3 * i] * inv_ang, py = x_ang[3 * i + 1] * inv_ang, pz = x_ang[3 * i + 2] * inv_ang;
    double c[3];
    for (int d = 0; d < 3; ++d) {
        double f = px * binv[3 * d] + py * binv[3 * d + 1] + pz * binv[3 * d + 2];
        if (per[d]) {
            f -= floor(f);
            if (f >= 1.0) f = 0.0;
        }
        c[d] = f - 0.5;
    }
    for (int d = 0; d < 3; ++d) xc[3 * p + d] = c[0] * cell[d] + c[1] * cell[3 + d] + c[2] * cell[6 + d];
    spc[p] = type[i] - 1;
}

__global__ void k_inb(int N, const double* __restrict__ x_ang, double inv_ang, const double* __restrict__ cinfo, const int* __restrict__ a2s,
                      const int* __restrict__ type, double* __restrict__ xc, int* __restrict__ spc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double* L = cinfo + 21 * (size_t)a2s[i];
    const double px = x_ang[3 * i] * inv_ang, py = x_ang[3 * i + 1] * inv_ang, pz = x_ang[3 * i + 2] * inv_ang;
    double c[3];
    for (int d = 0; d < 3; ++d) {
        double f = px * L[9 + 3 * d] + py * L[10 + 3 * d] + pz * L[11 + 3 * d];
        if (L[18 + d] != 0.0) {
            f -= floor(f);
            if (f >= 1.0) f = 0.0;
        }
        c[d] = f - 0.5;
    }
    for (int d = 0; d < 3; ++d) xc[3 * i + d] = c[0] * L[d] + c[1] * L[3 + d] + c[2] * L[6 + d];
    spc[i] = type[i] - 1;
}

__global__ void k_iota(int N, int* v)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) v[i] = i;
}

__device__ void weights(double cn, int t, const int* __restrict__ mxc, const double* __restrict__ cnref, double* w, double* dw,
                        double& tlog, int& as)
{
    const int m = mxc[t];
    double e[MC], smax = -1e300;
    float rmin = 9999.0f;
    as = 0;
    for (int b = 0; b < MC; ++b) {
        if (b < m) {
            const double d = cnref[t * MC + b] - cn;
            const float r = (float)(d * d);
            if (r < rmin) rmin = r, as = b;
            e[b] = -4.0 * (d * d);
            if (e[b] > smax) smax = e[b];
        } else
            e[b] = -1e300;
    }
    double sw = 0, sdw = 0;
    for (int b = 0; b < MC; ++b) {
        w[b] = b < m ? exp(e[b] - smax) : 0.0;
        dw[b] = w[b] * 2.0 * -4.0 * (cn - (b < m ? cnref[t * MC + b] : 0.0));
        sw += w[b], sdw += dw[b];
    }
    tlog = smax + log(sw);
    for (int b = 0; b < MC; ++b) {
        const double wh = w[b] / sw;
        dw[b] = (dw[b] - wh * sdw) / sw, w[b] = wh;
    }
}

__global__ void k_pack2(int NS, int nt1, const int* __restrict__ slot, const int* __restrict__ spc, const int* __restrict__ perm,
                        const double* __restrict__ cn, const double* __restrict__ xc, const double* __restrict__ ctr,
                        const int* __restrict__ mxc, const double* __restrict__ cnref, const double* __restrict__ c6ref, int nofb,
                        float4* __restrict__ ph, float4* __restrict__ pl, float* __restrict__ vec, const __grid_constant__ atm2::SpecF S)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= NS) return;
    const int a = slot[g], c = g / atm2::W, K = S.K, n = S.nrm, ns = S.ns;
    for (int k = 0; k < K; ++k) vec[(size_t)k * NS + g] = 0.f;
    if (a < 0) {
        ph[g] = make_float4(0.f, 0.f, 0.f, __int_as_float(-1)), pl[g] = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    float h[3], l[3];
    for (int d = 0; d < 3; ++d) {
        const double v = xc[3 * a + d] - ctr[3 * c + d], q = rint(v * atm2::QH) / atm2::QH;
        h[d] = (float)q, l[d] = (float)(v - q);
    }
    const int s = spc[a], t = s + 1, m = mxc[t];
    ph[g] = make_float4(h[0], h[1], h[2], __int_as_float(s)), pl[g] = make_float4(l[0], l[1], l[2], 0.f);
    double w[MC], dw[MC], tlog;
    int as;
    weights(cn[perm ? perm[a] : a], t, mxc, cnref, w, dw, tlog, as);
    for (int r = 0; r < m; ++r) vec[(size_t)r * NS + g] = (float)w[r], vec[(size_t)(n + r) * NS + g] = (float)dw[r];
    for (int u = 0; u < ns; ++u)
        for (int r = 0; r < mxc[u + 1]; ++r) {
            double v = 0;
            for (int k = 0; k < MC; ++k) v += c6ref[(((size_t)t * nt1 + u + 1) * MC + k) * MC + r] * w[k];
            vec[(size_t)(2 * n + S.off[u] + r) * NS + g] = (float)v;
        }
    vec[(size_t)(K - 2) * NS + g] = nofb ? 0.f : (float)tlog;
    vec[(size_t)(K - 1) * NS + g] = __int_as_float(s * MC + as);
}

__global__ void k_tile(int N, int ns, int nt1, const int* __restrict__ spc, const int* __restrict__ perm, const double* __restrict__ cn,
                       const int* __restrict__ mxc, const double* __restrict__ cnref, const double* __restrict__ c6ref, int nofb,
                       double* __restrict__ gw0, double* __restrict__ v0, double* __restrict__ vd0, double* __restrict__ tl,
                       int* __restrict__ code)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const int s = spc[p], t = s + 1;
    double w[MC], dw[MC], tlog;
    int as;
    weights(cn[perm ? perm[p] : p], t, mxc, cnref, w, dw, tlog, as);
    for (int k = 0; k < NR; ++k) gw0[(size_t)p * NR + k] = k < MC ? w[k] : 0.0;
    for (int u = 0; u < ns; ++u)
        for (int r = 0; r < NR; ++r) {
            double v = 0, vd = 0;
            if (r < mxc[u + 1])
                for (int k = 0; k < MC; ++k) {
                    const double c6 = c6ref[(((size_t)t * nt1 + u + 1) * MC + k) * MC + r];
                    v += c6 * w[k], vd += c6 * dw[k];
                }
            v0[((size_t)p * ns + u) * NR + r] = v, vd0[((size_t)p * ns + u) * NR + r] = vd;
        }
    tl[p] = nofb ? 0.0 : tlog;
    code[p] = s * MC + as;
}

template <class T>
void upk(DBuf<T>& d, const std::vector<T>& h, cudaStream_t s)
{
    d.keep(h.size());
    if (!h.empty()) CK(cudaMemcpyAsync(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, s));
}

void allow_smem(const void* kern)
{
    int dev = 0, optin = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    cudaFuncAttributes fa;
    CK(cudaFuncGetAttributes(&fa, kern));
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes));
}

using KF = void (*)(atm2::Args, C6D3::Tab);
template <bool BAT>
KF k2(int nrm)
{
    static const KF t[MC] = {atm2::k_atm2<1, false, false, false, BAT, C6D3>, atm2::k_atm2<2, false, false, false, BAT, C6D3>,
                             atm2::k_atm2<3, false, false, false, BAT, C6D3>, atm2::k_atm2<4, false, false, false, BAT, C6D3>,
                             atm2::k_atm2<5, false, false, false, BAT, C6D3>};
    return t[nrm - 1];
}

bool atm_lattice(const double* L0, const int* pbc, double rc, double* L)
{
    std::copy(L0, L0 + 9, L);
    const bool any = pbc[0] || pbc[1] || pbc[2];
    if (any)
        for (int k = 0; k < 3; ++k)
            if (!pbc[k]) {
                double x[3];
                cross(L + 3 * ((k + 1) % 3), L + 3 * ((k + 2) % 3), x);
                const double h = std::fabs(det3(L)) / std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]), f = (h + rc + 2.0) / h;
                for (int d = 0; d < 3; ++d) L[3 * k + d] *= f;
            }
    return any;
}

}

struct D3Atm {
    int nt = 0;
    std::vector<int> mxc;
    std::vector<double> r0ab, c6ref;
    std::vector<float> c6ref32;
    DBuf<int> d_mxc, perm, tkey, tkey2, iota, spc, slot, code;
    DBuf<double> d_cnref, d_c6ref, xc, gw0, v0, vd0, tlog, r0t, fbt, fbt32;
    DBuf<unsigned long long> acc;
    DBuf<BSt> bs;
    DBuf<float4> ph, pl;
    DBuf<float> vec;
    DBuf<atm2::Item> items;
    DBuf<atm2::Trip> trips;
    DBuf<int> mkey;
    DBuf<unsigned> mask;
    DBuf<AtmItem> titems;
    gb::Clusters cl;
    gb::A2Build a2b;
    gb::BClusters bcl;
    gb::BA2 ba2;
    DBuf<int> b_aoff, b_coff, b_c2s;
    DBuf<long long> b_poff;
    DBuf<gb::Geo> b_geo;
    gb::Tmp tmp;
    atm2::SpecF sf{};
    C6D3::Tab tab{};

    void species(const D3AtmSpecies& sp)
    {
        nt = sp.nt;
        const int nt1 = nt + 1;
        mxc.assign(sp.mxc, sp.mxc + nt1);
        r0ab.assign(sp.r0ab, sp.r0ab + (size_t)nt1 * nt1);
        c6ref.assign(sp.c6ref, sp.c6ref + (size_t)nt1 * nt1 * MC * MC);
        c6ref32.assign(sp.c6ref32, sp.c6ref32 + (size_t)nt1 * nt1 * MC * MC);
        d_mxc.keep(nt1), d_cnref.keep((size_t)nt1 * MC), d_c6ref.keep(c6ref.size());
        CK(cudaMemcpy(d_mxc.p, sp.mxc, nt1 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cnref.p, sp.cnref, (size_t)nt1 * MC * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_c6ref.p, c6ref.data(), c6ref.size() * 8, cudaMemcpyHostToDevice));
        {
            std::vector<double> r0((size_t)nt * nt), fb((size_t)MC * nt * MC * nt), fb32(fb.size());
            for (int a = 0; a < nt; ++a)
                for (int b = 0; b < nt; ++b) r0[(size_t)a * nt + b] = RS9 * r0ab[(size_t)(a + 1) * nt1 + b + 1];
            for (int a = 0; a < nt; ++a)
                for (int i = 0; i < MC; ++i)
                    for (int b = 0; b < nt; ++b)
                        for (int j = 0; j < MC; ++j) {
                            const size_t q = (((size_t)(a + 1) * nt1 + b + 1) * MC + i) * MC + j, o = (size_t)(a * MC + i) * MC * nt + b * MC + j;
                            fb[o] = c6ref[q], fb32[o] = c6ref32[q];
                        }
            r0t.keep(r0.size()), fbt.keep(fb.size()), fbt32.keep(fb.size());
            CK(cudaMemcpy(r0t.p, r0.data(), r0.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(fbt.p, fb.data(), fb.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(fbt32.p, fb32.data(), fb32.size() * 8, cudaMemcpyHostToDevice));
        }
        sf = atm2::SpecF{};
        sf.ns = nt;
        if (nt > S2) return;
        int R = 0;
        for (int s = 0; s < nt; ++s) sf.nrm = std::max(sf.nrm, mxc[s + 1]), sf.off[s] = R, R += mxc[s + 1];
        sf.K = 2 * sf.nrm + R + sf.nrm - mxc[nt] + 2;
        for (int s = 0; s < nt; ++s)
            for (int t = 0; t < nt; ++t) {
                const double r0 = RS9 * r0ab[(size_t)(s + 1) * nt1 + t + 1];
                sf.r0sq[s * nt + t] = (float)(r0 * r0);
            }
        tab = C6D3::Tab{};
        for (int s = 0; s < nt; ++s)
            for (int a = 0; a < MC; ++a)
                for (int t = 0; t < nt; ++t)
                    for (int b = 0; b < MC; ++b)
                        tab.fb[(size_t)(s * MC + a) * MC * nt + t * MC + b] = c6ref32[(((size_t)(s + 1) * nt1 + t + 1) * MC + a) * MC + b];
        tab.fbn = MC * nt;
    }

    void inputs(cudaStream_t s, const D3AtmCall& c, const int*& pm)
    {
        const int N = c.N;
        const unsigned g = (unsigned)((N + 127) / 128);
        pm = nullptr;
        if (c.tag) {
            tkey.keep(N), tkey2.keep(N), iota.keep(N), perm.keep(N);
            CK(cudaMemcpyAsync(tkey.p, c.tag, (size_t)N * 4, cudaMemcpyDeviceToDevice, s));
            k_iota<<<g, 128, 0, s>>>(N, iota.p);
            tmp.run([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortPairs(t, b, tkey.p, tkey2.p, iota.p, perm.p, N, 0, 32, s); });
            pm = perm.p;
        }
        xc.keep(3 * (size_t)N), spc.keep(N);
        k_in<<<g, 128, 0, s>>>(N, pm, c.x_ang, c.inv_ang, c.cell, c.binv, c.pbc[0], c.pbc[1], c.pbc[2], c.type, xc.p, spc.p);
        CK(cudaGetLastError());
    }

    void run(cudaStream_t s, const D3AtmCall& c, D3AtmOut& out)
    {
        const int N = c.N, nt1 = nt + 1;
        acc.keep(4 * (size_t)N + 11);
        CK(cudaMemsetAsync(acc.p, 0, (4 * (size_t)N + 11) * 8, s));
        out.acc = acc.p, out.perm = nullptr;
        if (N == 0) return;
        const int* pm;
        inputs(s, c, pm);
        out.perm = pm;
        double L[9];
        const double rc = std::sqrt(c.rc2);
        const bool per = atm_lattice(c.L, c.pbc, rc, L);
        const unsigned g = (unsigned)((N + 127) / 128);
        if (c.fp64 || nt > S2) {
            std::vector<double> xh(3 * (size_t)N);
            CK(cudaMemcpyAsync(xh.data(), xc.p, xh.size() * 8, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            std::vector<int> sl;
            std::vector<AtmItem> mine;
            atm_tiles(xh, N, per, L, rc, c.rank, c.nranks, sl, mine);
            upk(slot, sl, s), upk(titems, mine, s);
            gw0.keep((size_t)N * NR), v0.keep((size_t)N * nt * NR), vd0.keep((size_t)N * nt * NR), tlog.keep(N), code.keep(N);
            k_tile<<<g, 128, 0, s>>>(N, nt, nt1, spc.p, pm, c.cn, d_mxc.p, d_cnref.p, d_c6ref.p, c.nofallback, gw0.p, v0.p, vd0.p, tlog.p, code.p);
            const Damp D{0.0, 0.0, c.s9, 0.0, 0.0};
            AtmArgs P{xc.p, spc.p, slot.p, gw0.p, v0.p, vd0.p, nullptr, nt, D, titems.p, acc.p, acc.p + 3 * (size_t)N,
                      acc.p + 4 * (size_t)N, acc.p + 4 * (size_t)N + 10, c.rc2, r0t.p, tlog.p, c.fp64 ? fbt.p : fbt32.p, code.p};
            if (!mine.empty()) {
                auto kern = c.fp64 ? k_atm<0, TileD3<false>> : k_atm<1, TileD3<true>>;
                CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, ATM_SMEM));
                kern<<<(unsigned)mine.size(), 32, ATM_SMEM, s>>>(P);
            }
            CK(cudaGetLastError());
            return;
        }
        cl.build(N, xc.p, spc.p, s);
        bs.keep(1);
        CK(cudaMemsetAsync(bs.p, 0, sizeof(BSt), s));
        int nitems = 0;
        a2b.rc3 = rc;
        a2b.build(cl, xc.p, per, L, 0.0, c.rank, c.nranks, s, items, trips, mkey, mask, nitems, true, bs.p);
        sf.s9 = (float)c.s9;
        const int NS = cl.nc * atm2::W;
        ph.keep(NS), pl.keep(NS), vec.keep((size_t)sf.K * NS);
        k_pack2<<<(NS + 127) / 128, 128, 0, s>>>(NS, nt1, cl.sa2.p, spc.p, pm, c.cn, xc.p, cl.ctr.p, d_mxc.p, d_cnref.p, d_c6ref.p,
                                                c.nofallback, ph.p, pl.p, vec.p, sf);
        atm2::Args A{items.p, trips.p, mask.p, ph.p, pl.p, vec.p, cl.sa2.p, NS, acc.p, acc.p + 3 * (size_t)N,
                     acc.p + 4 * (size_t)N, acc.p + 4 * (size_t)N + 10, nullptr, sf};
        const KF kern = k2<false>(sf.nrm);
        const size_t shb = atm2::sh_bytes(sf.K);
        allow_smem((const void*)kern);
        if (nitems) kern<<<nitems, atm2::W * atm2::NW, shb, s>>>(A, tab);
        CK(cudaGetLastError());
    }

    void run_batch(cudaStream_t s, const D3AtmBatch& b, D3AtmOut& out)
    {
        const int N = b.N, B = b.B, nt1 = nt + 1;
        acc.keep(4 * (size_t)N + 10 * (size_t)B + 1);
        CK(cudaMemsetAsync(acc.p, 0, (4 * (size_t)N + 10 * (size_t)B + 1) * 8, s));
        out.acc = acc.p, out.perm = nullptr;
        if (N == 0) return;
        const double rc = std::sqrt(b.rc2);
        std::vector<int> aoff(B + 1, 0), coff(B + 1, 0), c2s;
        std::vector<long long> poff(B + 1, 0);
        std::vector<gb::Geo> geo(B);
        for (int q = 0; q < B; ++q) {
            const int nc = (b.nat[q] + atm2::W - 1) / atm2::W;
            aoff[q + 1] = aoff[q] + b.nat[q], coff[q + 1] = coff[q] + nc, poff[q + 1] = poff[q] + (long long)nc * nc;
            c2s.insert(c2s.end(), nc, q);
            const double* ci = b.cinfo + 21 * (size_t)q;
            const int pbc[3] = {ci[18] != 0.0, ci[19] != 0.0, ci[20] != 0.0};
            double L[9];
            const bool per = atm_lattice(ci, pbc, rc, L);
            geo[q] = gb::geo(per, L);
        }
        upk(b_aoff, aoff, s), upk(b_coff, coff, s), upk(b_c2s, c2s, s), upk(b_poff, poff, s), upk(b_geo, geo, s);
        xc.keep(3 * (size_t)N), spc.keep(N);
        k_inb<<<(N + 127) / 128, 128, 0, s>>>(N, b.x_ang, b.inv_ang, b.cinfo_d, b.a2s, b.type, xc.p, spc.p);
        bcl.build(B, aoff, b_aoff.p, b.a2s, b_c2s.p, xc.p, spc.p, s);
        const gb::BIn bin{b_aoff.p, b_coff.p, b.a2s, b_c2s.p, nullptr, b_poff.p, b_geo.p, B};
        bs.keep(1);
        CK(cudaMemsetAsync(bs.p, 0, sizeof(BSt), s));
        ba2.rc3 = rc;
        ba2.count(bcl, bin, (long)poff[B], 0.0, s, true, bs.p);
        sf.s9 = (float)b.s9;
        const int NS = bcl.nc * atm2::W;
        ph.keep(NS), pl.keep(NS), vec.keep((size_t)sf.K * NS);
        k_pack2<<<(NS + 127) / 128, 128, 0, s>>>(NS, nt1, bcl.sa2.p, spc.p, nullptr, b.cn, xc.p, bcl.ctr.p, d_mxc.p, d_cnref.p, d_c6ref.p,
                                                b.nofallback, ph.p, pl.p, vec.p, sf);
        const KF kern = k2<true>(sf.nrm);
        const size_t shb = atm2::sh_bytes(sf.K);
        allow_smem((const void*)kern);
        for (int s0 = 0, s1; s0 < B; s0 = s1) {
            for (s1 = s0 + 1; s1 < B && ba2.th[s1 + 1] - ba2.th[s0] <= PASS_TRIP; ++s1) {}
            ba2.lists(bcl, bin, coff, s0, s1, xc.p, s, true, bs.p);
            const atm2::Args A{ba2.items.p, ba2.trips.p, ba2.mask.p, ph.p, pl.p, vec.p, bcl.sa2.p, NS, acc.p, acc.p + 3 * (size_t)N,
                               acc.p + 4 * (size_t)N, acc.p + 4 * (size_t)N + 10 * (size_t)B, b_c2s.p, sf};
            if (ba2.nitem) kern<<<ba2.nitem, atm2::W * atm2::NW, shb, s>>>(A, tab);
            CK(cudaGetLastError());
        }
    }
};

D3Atm* d3atm_create() { return new D3Atm(); }
size_t d3atm_bytes()
{
    const std::lock_guard<std::mutex> lk(g_atm_mu);
    return g_atm_bytes;
}
void d3atm_destroy(D3Atm* a) { delete a; }

int d3atm_species(D3Atm* a, const D3AtmSpecies& sp, std::string& err)
{
    try {
        a->species(sp);
    } catch (std::exception& e) {
        err = std::string("cuda-d3 ATM: ") + e.what();
        return -1;
    }
    return 0;
}

int d3atm_run_batch(D3Atm* a, cudaStream_t s, const D3AtmBatch& b, D3AtmOut& out, std::string& err)
{
    try {
        a->run_batch(s, b, out);
    } catch (std::exception& e) {
        err = std::string("cuda-d3 ATM: ") + e.what();
        return -1;
    }
    return 0;
}

int d3atm_run(D3Atm* a, cudaStream_t s, const D3AtmCall& c, D3AtmOut& out, std::string& err)
{
    try {
        a->run(s, c, out);
    } catch (std::exception& e) {
        err = std::string("cuda-d3 ATM: ") + e.what();
        return -1;
    }
    return 0;
}
