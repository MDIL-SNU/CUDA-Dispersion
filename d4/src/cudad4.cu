#include "cudad4.h"

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <cusolverDn.h>
#ifdef CUDAD4_NCCL
#include <nccl.h>
#endif

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <memory>
#include <numeric>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {
#include "d4_tables.inc"
#include "d4_functionals.inc"
#include "atm_prec.cuh"
#include "pair_prec.cuh"
#include "config.cuh"
#include "host/memory.cuh"
#include "kernels/common.cuh"
#include "kernels/reduce.cuh"
#include "kernels/cells.cuh"
#include "kernels/cn.cuh"
#include "kernels/weights.cuh"
#include "kernels/atm.cuh"
#include "kernels/eeq.cuh"
#include "kernels/spme.cuh"
#include "kernels/krylov.cuh"
#include "kernels/two.cuh"
#include "kernels/eeq_force.cuh"
#include "kernels/cngrad.cuh"
#include "kernels/diag.cuh"
#include "kernels/batch.cuh"
#include "host/lattice.cuh"
#include "host/spme.cuh"
#include "host/grid.cuh"
#include "host/atm_tiles.cuh"
}

#include "atm2.cuh"
#include "cp_d4.cuh"
#include "host/comm.cuh"
#include "gbuild_sai.cuh"
#include "host/handle.cuh"

namespace {
#include "kernels/outputs.cuh"
#include "host/call.cuh"
}

#include "host/atoms.cuh"
#include "host/pairs.cuh"
#include "host/ewald.cuh"
#include "host/atm.cuh"
#include "host/eeq.cuh"
#include "host/krylov.cuh"
#include "host/results.cuh"
#include "host/batch.cuh"

void CudaD4::compute(int N, const int* Z, const double* xin, const double* cell, const int* pbc, const int* tag, const Comm& cm, double* Eo,
                     double* Fo, double* vir, double* qo, cudaStream_t ds, bool dout, const DevIn* di)
{
    if (N < 1) throw std::runtime_error("N < 1");
    check_cutoffs();
    const auto zp = z_prev, tp = t_prev;
    const auto rs = sai.save();
    const int hc = hist.cur, hn = hist.n;
    const auto ho = hist.ord;
    const auto ck = cpl.key;
    const auto cx = cpl.x0;
    const int cb = cpl.builds, ab = a2.builds;
    const auto ak = a2.key, ax = a2.x0;
    const auto az = a2.z;
    bool host_loop = false, probe = false;
    std::vector<double> xh, xt;
    std::vector<int> zt, tt;
    for (int k = 0;; ++k) {
        bool rd = false;
        if (di) {
            const bool per = pbc && pbc[0] && pbc[1] && pbc[2];
            rd = probe || inread || zh.size() != (size_t)N || th.size() != (di->tag ? (size_t)N : 0);
            if (rd) {
                const size_t bx = probe ? 24 * (size_t)N : 0, bc = per ? 72 : 0, bt = di->tag ? 4 * (size_t)N : 0;
                unsigned char* p = stage(bx + bc + 4 * (size_t)N + bt);
                if (bx) CK(cudaMemcpyAsync(p, di->x, bx, cudaMemcpyDeviceToHost, ds));
                if (bc) CK(cudaMemcpyAsync(p + bx, di->cell, bc, cudaMemcpyDeviceToHost, ds));
                CK(cudaMemcpyAsync(p + bx + bc, di->Z, 4 * (size_t)N, cudaMemcpyDeviceToHost, ds));
                if (bt) CK(cudaMemcpyAsync(p + bx + bc + 4 * (size_t)N, di->tag, bt, cudaMemcpyDeviceToHost, ds));
                CK(cudaStreamSynchronize(ds));
                std::vector<int> z(N), t(bt / 4);
                std::vector<double> c(9, 0.0);
                xh.resize(bx / 8);
                std::memcpy(xh.data(), p, bx), std::memcpy(c.data(), p + bx, bc), std::memcpy(z.data(), p + bx + bc, 4 * (size_t)N);
                std::memcpy(t.data(), p + bx + bc + 4 * (size_t)N, bt);
                inread = !zh.empty() && (z != zh || t != th || std::memcmp(c.data(), ch.data(), 72));
                zh = z, ch = c, th = t;
                zc.keepa(zh, sB), cc.keepa(ch, sB);
                if (bt) tc.keepa(th, sB);
            }
            Z = zh.data(), cell = ch.data(), xin = probe ? xh.data() : nullptr, tag = di->tag ? th.data() : nullptr;
        }
        tag_order(N, tag);
        const int *Zk = Z, *tk = tag;
        const double* xk = xin;
        if (!ord.empty()) {
            zt.resize(N), tt.resize(N);
            for (int i = 0; i < N; ++i) zt[i] = Z[ord[i]], tt[i] = tag[ord[i]];
            Zk = zt.data(), tk = tt.data();
            if (xin) {
                xt.resize(3 * (size_t)N);
                for (int i = 0; i < N; ++i) std::copy(xin + 3 * (size_t)ord[i], xin + 3 * (size_t)ord[i] + 3, xt.begin() + 3 * (size_t)i);
                xk = xt.data();
            }
        }
        int r;
        try {
            DevIn d{};
            if (di) d = *di, d.chk = !rd;
            r = attempt(N, Zk, xk, cell, pbc, tk, cm, Eo, Fo, vir, qo, ds, dout, host_loop, probe, di ? &d : nullptr);
        } catch (const Call::CgBreakdown&) {
            CK(cudaDeviceSynchronize());
            r = 3;
        } catch (const CollectiveGraphError&) {
            throw;
        } catch (const std::exception&) {
            if (probe) throw;
            BSt b;
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&b, bst(), sizeof b, cudaMemcpyDeviceToHost));
            if (!b.over) throw;
            r = 2;
        }
        if (!r) {
            if (debug) std::fprintf(stderr, "cudad4: %s, repeats %d\n", dline.c_str(), k);
            return;
        }
        if (k == 3) throw std::runtime_error("a call repeated 3 times");
        z_prev = zp, t_prev = tp, hist.cur = hc, hist.n = hn, hist.ord = ho;
        sai.load(rs);
        cpl.unsettle(sB), a2.unsettle(N, sB);
        cpl.key = ck, cpl.x0 = cx, cpl.builds = cb, a2.builds = ab, a2.key = ak, a2.x0 = ax, a2.z = az;
        if (r == 1) kg_levels = std::min(KMAX, 2 * kg_levels), host_loop = true;
        else if (r == 2) probe = true, ++repeats;
    }
}

int CudaD4::attempt(int N, const int* Z, const double* xin, const double* cell, const int* pbc, const int* tag, const Comm& cm, double* Eo,
                    double* Fo, double* vir, double* qo, cudaStream_t ds, bool dout, bool host_loop, bool probe, const DevIn* di)
{
    ArenaScope scope(arena);
    Call c(*this, N, Z, xin, cell, pbc, tag, cm);
#if defined(CUDAD4_PAIR_DIAG) || defined(CUDAD4_ATM_DIAG)
    c.dv = false;
#else
    c.dv = (cm.size == 1 || cm.dev) && solver == 2;
#endif
    c.host_loop = host_loop;
    c.probe = probe || !c.dv;
    c.bs = bst();
    CK(cudaMemsetAsync(c.bs, 0, sizeof(BSt), sB));
    if (!xin) {
        CK(cudaEventRecord(evI, ds));
        CK(cudaStreamWaitEvent(sB, evI, 0));
        c.dxin = di->x;
    }
    if (di && di->chk) {
        const bool per = pbc && pbc[0] && pbc[1] && pbc[2];
        k_in_chk<<<(std::max(N, 9) + 127) / 128, 128, 0, sB>>>(N, di->Z, zc.p, di->tag, tc.p, per ? di->cell : nullptr, cc.p, c.bs);
        CK(cudaGetLastError());
        if (!c.dv) {
            BSt b;
            CK(cudaMemcpyAsync(&b, c.bs, sizeof b, cudaMemcpyDeviceToHost, sB));
            CK(cudaStreamSynchronize(sB));
            if (b.over & OV_IN) return 2;
        }
    }
    c.atoms();
    c.species();
    c.geometry();
    c.pair_lists();
    c.ewald_setup();
    c.cn_pass();
    if (atm_stream != 2) c.atm_pass();
    c.eeq_setup();
    c.charges();
    c.two_body();
    c.adjoint();
    c.eeq_forces();
    if (atm_stream == 2) c.atm_pass();
    c.cn_gradient();
    c.diagnostics();
    if (debug) {
        const char* atmk = !atm || D.s9 == 0.0 ? "off" : (atm_kernel == 1 && c.ns <= 8 ? "atm2" : "tile");
        const char* solve = solver != 2 ? "dense" : (c.kg[0] || c.kg[1] ? "graphs" : "host loop");
        const char* lists = !c.cp ? "cell lists" : (c.cpc ? "skin test on the device" : (cpl.last == 2 ? "built" : "kept"));
        const char* ex = cm.size == 1 ? "one rank" : (cm.dev == 2 ? "nccl" : (cm.dev == 1 ? "device, callbacks" : "callbacks"));
        dline = "N " + std::to_string(N) + ", pairs " + (c.cp ? "cluster pairs fp32" : (pair_prec ? "rows fp32" : "rows fp64")) + ", ATM " + atmk +
                ", EEQ " + solve + ", lists " + lists + (c.probe ? " with count reads" : "") + ", exchange " + ex;
    }
    if (c.dv) return c.outputs_dev(Eo, Fo, vir, qo, ds, dout);
    if (!dout) {
        c.outputs(Eo, Fo, vir, qo);
        return 0;
    }
    std::vector<double> e(1), f(3 * (size_t)N), v(9), q(N);
    c.outputs(e.data(), f.data(), v.data(), q.data());
    for (auto [d, h, n] : {std::make_tuple(Eo, &e, (size_t)1), std::make_tuple(Fo, &f, 3 * (size_t)(cm.e - cm.b)), std::make_tuple(vir, &v, (size_t)9),
                           std::make_tuple(qo, &q, (size_t)N)})
        if (d) h2d(d, h->data(), n * 8, ds);
    CK(cudaStreamSynchronize(ds));
    return 0;
}

namespace {
// Device arrays must be on the current GPU, which must match the handle.
template <class F>
int entry(CudaD4* h, bool arrays, F&& f)
{
    int cur = h->dev, rc = 0;
    try {
        CK(cudaGetDevice(&cur));
        if (cur != h->dev && arrays)
            throw std::runtime_error("device arrays on device " + std::to_string(cur) + ", the handle's device is " + std::to_string(h->dev));
        if (cur != h->dev) CK(cudaSetDevice(h->dev));
        f();
        h->err.clear();
    } catch (const std::exception& e) {
        h->err = e.what(), rc = 1;
        h->forget();
    }
    if (cur != h->dev) cudaSetDevice(cur);
    return rc;
}
}

extern "C" {

CudaD4* cudad4_create(const char* functional)
{
    try {
        std::string f = functional ? functional : "pbe";
        f = f.substr(0, f.find('/'));
        for (char& c : f) c = (char)std::tolower((unsigned char)c);
        const D4Func* p = nullptr;
        for (const D4Func& e : D4_FUNC)
            if (f == e.spelling) p = &e;
        if (!p) return nullptr;
        CudaD4* h = new CudaD4();
        h->D = Damp{p->s6, p->s8, p->s9, p->a1, p->a2};
        if (const char* e = std::getenv("CUDAD4_BATCH_NMAX")) h->batch_nmax = std::atoi(e) > 0 ? std::atoi(e) : INT32_MAX;
        if (const char* e = std::getenv("CUDAD4_ATM_STREAM"); e && std::strcmp(e, "off") == 0) {
            h->atm_stream = 2;
        }
        h->debug = std::getenv("CUDAD4_DEBUG") != nullptr;
        return h;
    } catch (...) {
        return nullptr;
    }
}

void cudad4_destroy(CudaD4* h)
{
    if (!h) return;
    int cur = h->dev;
    cudaGetDevice(&cur);
    cudaSetDevice(h->dev);
    delete h;
    cudaSetDevice(cur);
}

const char* cudad4_functionals(void) { return D4_FUNC_NAMES; }

const char* cudad4_last_error(CudaD4* h) { return h ? h->err.c_str() : "null handle"; }

int cudad4_set_option(CudaD4* h, const char* key, const char* value)
{
    const std::string k = key, v = value;
    try {
        if (k == "ewald") {
            if (v != "dftd4" && v != "converged") throw std::runtime_error("ewald: dftd4 | converged");
            h->ewald = v == "dftd4" ? 1 : 2;
        } else if (k == "charge") h->charge = std::stod(v);
        else if (k == "disp2_cutoff" || k == "disp3_cutoff" || k == "cn_cutoff" || k == "eeq_cn_cutoff") {
            const double c = std::stod(v);
            double& r = k == "disp2_cutoff" ? h->rc_2 : k == "disp3_cutoff" ? h->rc_3 : k == "cn_cutoff" ? h->rc_cn : h->rc_cnq;
            const double d = k == "disp2_cutoff" ? CUT_2 : k == "disp3_cutoff" ? CUT_3 : k == "cn_cutoff" ? CUT_CN : CUT_CNQ;
            if (!(c > 0.0 && c <= d)) throw std::runtime_error(k + ": above 0 Bohr and at most dftd4's " + std::to_string((int)d) + " Bohr");
            r = c;
        } else if (k == "reuse") {
            if (v != "0" && v != "1") throw std::runtime_error("reuse: 0 | 1");
            h->reuse = v == "1";
        } else if (k == "extrap") h->extrap = std::min(3, std::max(0, std::stoi(v)));
        else if (k == "cp_skin") h->cpl.skin = std::max(0.0, std::stod(v));
        else if (k == "atm_skin") h->atm_skin = std::max(0.0, std::stod(v));
        else throw std::runtime_error("unknown option " + k);
        h->err.clear();
        return 0;
    } catch (const std::exception& e) {
        h->err = e.what();
        return 1;
    }
}

int cudad4_set_test_option(CudaD4* h, const char* key, const char* value)
{
    const std::string k = key, v = value;
    try {
        if (k == "solver") {
            if (v != "dense" && v != "cg") throw std::runtime_error("solver: cg | dense");
            h->solver = v == "dense" ? 0 : 2;
        } else if (k == "tol") h->tol = std::stod(v);
        else if (k == "warm") h->warm = std::stoi(v);
        else if (k == "lagrangian") h->lagrangian = std::stoi(v);
        else if (k == "eeq_op") {
            if (v != "split" && v != "direct") throw std::runtime_error("eeq_op: split | direct");
            h->eeq_op = v == "split";
        } else if (k == "eeq_fp32") h->eeq_fp32 = std::stoi(v);
        else if (k == "split_alpha") h->split_alpha = std::stod(v);
        else if (k == "split_krc") h->split_krc = std::stod(v);
        else if (k == "pme_ah") h->pme_ah = std::stod(v);
        else if (k == "pme_order") {
            const int p = std::stoi(v);
            if (p < 4 || p > PMAX || p % 2) throw std::runtime_error("pme_order: 4, 6 or 8");
            h->pme_order = p;
        } else if (k == "atm") h->atm = std::stoi(v);
        else if (k == "atm_kernel") {
            if (v != "tile" && v != "atm2") throw std::runtime_error("atm_kernel: tile | atm2");
            h->atm_kernel = v == "atm2";
        } else if (k == "pair_prec") {
            if (v != "fp64" && v != "fp32") throw std::runtime_error("pair_prec: fp64 | fp32");
            h->pair_prec = v == "fp32";
        } else if (k == "atm_prec") {
            if (v != "fp64" && v != "fp32" && v != "fp32c") throw std::runtime_error("atm_prec: fp64 | fp32 | fp32c");
            h->atm_prec = v == "fp64" ? 0 : (v == "fp32" ? 1 : 2);
        } else if (k == "batch_chol") {
            if (v != "batched" && v != "single") throw std::runtime_error("batch_chol: batched | single");
            h->batch_chol = v == "single";
        } else if (k == "kgraph") {
            if (v != "0" && v != "1" && v != "2") throw std::runtime_error("kgraph: 0 | 1 | 2");
            h->kgraph = std::stoi(v);
        } else if (k == "kg_levels") h->kg_levels = std::max(1, std::stoi(v));
        else if (k == "alloc_fail") g_alloc_fail = std::stoll(v);
        else if (k == "cg_break") h->cg_break = std::stoi(v);
        else if (k == "exchange") {
            if (v != "auto" && v != "host" && v != "device" && v != "nccl") throw std::runtime_error("exchange: auto | host | device | nccl");
            if (v == "nccl" && !h->nccl) throw std::runtime_error("exchange nccl: no NCCL communicator (cudad4_exchange_setup)");
            h->exchange = v == "auto" ? -1 : v == "host" ? 0 : (v == "device" ? 1 : 2);
        } else if (k == "atm_stream") {
            if (v != "parallel" && v != "first" && v != "last") throw std::runtime_error("atm_stream: parallel | first | last");
            h->atm_stream = v == "parallel" ? 0 : (v == "first" ? 1 : 2);
        } else throw std::runtime_error("unknown test option " + k);
        h->err.clear();
        return 0;
    } catch (const std::exception& e) {
        h->err = e.what();
        return 1;
    }
}

namespace {
Comm comm_of(CudaD4* h, int N, int rank, int nranks, int own_begin, int own_end, cudad4_allgather_fn ag, cudad4_allreduce_fn ar, void* ctx)
{
    if (nranks < 1 || rank < 0 || rank >= nranks || own_begin < 0 || own_end < own_begin || own_end > N)
        throw std::runtime_error("bad rank or owner range");
    if (nranks > 1 && (!ag || !ar)) throw std::runtime_error("several ranks need both callbacks");
    if (nranks == 1 && (own_begin != 0 || own_end != N)) throw std::runtime_error("one rank owns every atom");
    Comm cm;
    cm.ag = ag, cm.ar = ar, cm.ctx = ctx, cm.rank = rank, cm.size = nranks, cm.b = own_begin, cm.e = own_end, cm.N = N;
    const bool fit = h->nccl && rank == h->nccl_rank && nranks == h->nccl_size && own_begin == (int)((long)N * rank / nranks) &&
                     own_end == (int)((long)N * (rank + 1) / nranks);
    cm.dev = nranks == 1 ? 0 : h->exchange < 0 ? (fit ? 2 : 0) : h->exchange, cm.nccl = h->nccl;
    if (cm.dev == 2 && !fit)
        throw std::runtime_error("exchange nccl: the rank and size of the communicator, owner rows [N r / size, N (r + 1) / size)");
    return cm;
}
}

int cudad4_compute_mpi(CudaD4* h, int N, const int* Z, const double* x, const double* cell, const int* pbc, const int* tag, int rank,
                       int nranks, int own_begin, int own_end, cudad4_allgather_fn ag, cudad4_allreduce_fn ar, void* ctx, double* E,
                       double* F, double* virial, double* q)
{
    return entry(h, false, [&] { h->compute(N, Z, x, cell, pbc, tag, comm_of(h, N, rank, nranks, own_begin, own_end, ag, ar, ctx), E, F, virial, q); });
}

int cudad4_compute_mpi_device(CudaD4* h, int N, const int* Z, const double* x, const double* cell, const int* pbc, const int* tag, int rank,
                              int nranks, int own_begin, int own_end, cudad4_allgather_fn ag, cudad4_allreduce_fn ar, void* ctx, void* stream,
                              double* E, double* F, double* virial, double* q)
{
    return entry(h, true, [&] {
        if (N < 1) throw std::runtime_error("N < 1");
        const CudaD4::DevIn di{Z, tag, x, cell, false};
        h->compute(N, nullptr, nullptr, nullptr, pbc, nullptr, comm_of(h, N, rank, nranks, own_begin, own_end, ag, ar, ctx), E, F, virial, q,
                   (cudaStream_t)stream, true, &di);
    });
}

int cudad4_compute(CudaD4* h, int N, const int* Z, const double* x, const double* cell, const int* pbc, const int* tag, double* E,
                   double* F, double* virial, double* q)
{
    return cudad4_compute_mpi(h, N, Z, x, cell, pbc, tag, 0, 1, 0, N, nullptr, nullptr, nullptr, E, F, virial, q);
}

int cudad4_compute_device(CudaD4* h, int N, const int* Z, const double* x, const double* cell, const int* pbc, const int* tag, void* stream,
                          double* E, double* F, double* virial, double* q)
{
    return entry(h, true, [&] {
        if (N < 1) throw std::runtime_error("N < 1");
        Comm cm;
        cm.b = 0, cm.e = N, cm.N = N;
        const CudaD4::DevIn di{Z, tag, x, cell, false};
        h->compute(N, nullptr, nullptr, nullptr, pbc, nullptr, cm, E, F, virial, q, (cudaStream_t)stream, true, &di);
    });
}

int cudad4_compute_batch_device(CudaD4* h, int B, const int* nat, const int* Z, const double* x, const double* cell, const int* pbc,
                                const double* charge, void* stream, double* E, double* F, double* virial, double* q)
{
    return entry(h, true, [&] {
        const cudaStream_t ds = (cudaStream_t)stream;
        size_t n = 0;
        for (int b = 0; b < B; ++b) {
            if (nat[b] < 0) throw std::runtime_error("negative atom count");
            n += nat[b];
        }
        std::vector<double> xh(3 * n), ch(9 * (size_t)B);
        std::vector<int> zh(n);
        const size_t bx = 24 * n, bc = 72 * (size_t)B;
        unsigned char* p = h->stage(bx + bc + 4 * n);
        if (n) CK(cudaMemcpyAsync(p, x, bx, cudaMemcpyDeviceToHost, ds));
        if (B) CK(cudaMemcpyAsync(p + bx, cell, bc, cudaMemcpyDeviceToHost, ds));
        if (n) CK(cudaMemcpyAsync(p + bx + bc, Z, 4 * n, cudaMemcpyDeviceToHost, ds));
        CK(cudaStreamSynchronize(ds));
        std::memcpy(xh.data(), p, bx), std::memcpy(ch.data(), p + bx, bc), std::memcpy(zh.data(), p + bx + bc, 4 * n);
        h->compute_batch(B, nat, zh.data(), xh.data(), ch.data(), pbc, charge, E, F, virial, q, ds, true);
        CK(cudaEventRecord(h->evO, h->sB));
        CK(cudaStreamWaitEvent(ds, h->evO, 0));
    });
}

int cudad4_compute_batch(CudaD4* h, int B, const int* nat, const int* Z, const double* x, const double* cell, const int* pbc,
                         const double* charge, double* E, double* F, double* virial, double* q)
{
    return entry(h, false, [&] { h->compute_batch(B, nat, Z, x, cell, pbc, charge, E, F, virial, q); });
}

int cudad4_exchange_setup(CudaD4* h, cudad4_bytes_allgather_fn ag, void* ctx, int rank, int nranks)
{
    return entry(h, false, [&] {
        if (!ag || nranks < 1 || rank < 0 || rank >= nranks) throw std::runtime_error("cudad4_exchange_setup: callback, rank or nranks");
        // Captured solve graphs are tied to their NCCL communicator.
        for (auto& g : h->kg) g.reset();
        h->kg_off = {};
#ifdef CUDAD4_NCCL
        if (h->nccl) ncclCommDestroy((ncclComm_t)h->nccl), h->nccl = nullptr;
#endif
        h->nccl = nranks > 1 ? nccl_setup(ag, ctx, rank, nranks, h->xinfo) : nullptr;
        if (nranks == 1) h->xinfo = "one rank";
        h->nccl_rank = rank, h->nccl_size = nranks;
        if (rank == 0 && std::getenv("CUDAD4_DEBUG")) std::fprintf(stderr, "cudad4: %d ranks, exchange %s\n", nranks, h->xinfo.c_str());
    });
}

const char* cudad4_exchange_info(CudaD4* h) { return h->xinfo.c_str(); }

int cudad4_work(CudaD4* h, double* out)
{
    std::copy(h->work, h->work + 8, out);
    return 0;
}

int cudad4_lists(CudaD4* h, double* out)
{
    const double v[12] = {(double)h->cpl.builds, 0.0, h->cpl.build_ms, (double)h->cpl.last, (double)h->a2.builds, 0.0, h->a2.prep_ms,
                          h->cpl.disp, (double)h->sai.builds, h->sai.ms, (double)h->saib.n64, (double)h->repeats};
    std::copy(v, v + 12, out);
    return 0;
}

#ifdef CUDAD4_ATM_DIAG
int cudad4_atm_diag(CudaD4* h, double* out, int n)
{
    if (out) std::copy(h->diag.begin(), h->diag.begin() + std::min((size_t)n, h->diag.size()), out);
    return (int)h->diag.size();
}
#endif

#ifdef CUDAD4_PAIR_DIAG
int cudad4_pair_diag(CudaD4* h, double* out, int n)
{
    if (out) std::copy(h->pdiag.begin(), h->pdiag.begin() + std::min((size_t)n, h->pdiag.size()), out);
    return (int)h->pdiag.size();
}
#endif

int cudad4_stats(CudaD4* h, int* iq, int* il, double* ntri)
{
    if (iq) *iq = h->it_q;
    if (il) *il = h->it_l;
    if (ntri && h->ntri < 0) {
        const int rc = entry(h, false, [&] {
            auto& a = h->a2;
            a.cnt.keep(1);
            CK(cudaMemsetAsync(a.cnt.p, 0, 8, h->sA));
            if (a.nall) atm2::k_atm2_count<<<(unsigned)(((size_t)a.nall * 32 + 127) / 128), 128, 0, h->sA>>>(a.nall, a.all, a.trips.p, a.mask.p, a.cnt.p);
            unsigned long long c = 0;
            CK(cudaMemcpyAsync(&c, a.cnt.p, 8, cudaMemcpyDeviceToHost, h->sA));
            CK(cudaStreamSynchronize(h->sA));
            h->ntri = (double)c;
        });
        if (rc) return 1;
    }
    if (ntri) *ntri = h->ntri;
    return 0;
}
}
