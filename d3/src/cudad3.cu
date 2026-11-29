// D3 pair arithmetic derives from SevenNet and SwarmD3. See LICENSE.
#include "cudad3.h"
#include "atm.h"
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#ifdef CUDAD3_NCCL
#include <nccl.h>
#endif
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
#include "config.cuh"
#include "kernels/math.cuh"
#include "kernels/grid.cuh"
#include "kernels/tiles.cuh"
#include "kernels/n3.cuh"
#include "kernels/grid_cp.cuh"
#include "kernels/cn.cuh"
#include "kernels/weights.cuh"
#include "kernels/pair.cuh"
#include "kernels/pair_cp.cuh"
#include "kernels/cngrad.cuh"
#include "kernels/reduce.cuh"
#include "kernels/batch.cuh"
#include "kernels/atm.cuh"
}

#include "host/handle.cuh"

namespace {
#include "d3_funcpar.inc"
#include "d3_elements.inc"
#include "d2_elements.inc"
#include "d3_params.h"
#include "host/options.cuh"
#include "host/tables.cuh"
#include "host/geometry.cuh"
#include "host/grids.cuh"
#include "host/graph.cuh"
#include "host/results.cuh"
#include "host/comm.cuh"
#include "host/atm.cuh"
#include "host/classic.cuh"
#include "host/n3.cuh"
#include "host/cp.cuh"
#include "host/batch.cuh"
}

extern "C" {

CudaD3* cudad3_create(const char* damping, const char* functional, double rthr_au2,
                      double cnthr_au2) {
    CudaD3* h = new CudaD3();
    if (set_model(h, damping, functional)) return h;
    if (!(rthr_au2 > 0 && cnthr_au2 > 0 && std::isfinite(rthr_au2) &&
          std::isfinite(cnthr_au2))) {
        h->err = "cuda-d3: the squared cutoffs must be finite and positive";
        return h;
    }
    h->rthr_au2 = rthr_au2;
    h->cnthr_au2 = h->cnthr_d3 = cnthr_au2;
    if (const char* e = getenv("CUDAD3_BATCH_NMAX"))
        h->batch_nmax = std::min(atoi(e) > 0 ? atoi(e) : INT_MAX, BATCH_NMAX_MAX);
    cudaGetDevice(&h->dev);
    cudaStreamCreateWithFlags(&h->st, cudaStreamNonBlocking);
    for (int k = 0; k < 8; ++k) cudaEventCreate(&h->ev[k]);
    for (auto& e : h->evj) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    if (cudaHostAlloc((void**)&h->flags, 64, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        h->flags = nullptr;
    }
    request_kernels(h);
    return h;
}

void cudad3_destroy(CudaD3* h) {
    if (!h) return;
#ifdef CUDAD3_NCCL
    if (h->nccl) ncclCommDestroy((ncclComm_t)h->nccl);
#endif
    if (h->mail) cudaFreeHost(h->mail);
    if (h->xbuf) cudaFreeHost(h->xbuf);
    if (h->flags) cudaFreeHost(h->flags);
    if (h->stage) cudaFreeHost(h->stage);
    if (h->atm) {
        cudaStreamSynchronize(h->st_atm);
        d3atm_destroy(h->atm);
        cudaStreamDestroy(h->st_atm);
        for (auto e : h->ev_atm) cudaEventDestroy(e);
    }
    if (h->setup_exec) cudaGraphExecDestroy(h->setup_exec);
    if (h->st) cudaStreamDestroy(h->st);
    for (int k = 0; k < 8; ++k)
        if (h->ev[k]) cudaEventDestroy(h->ev[k]);
    for (auto e : h->evj)
        if (e) cudaEventDestroy(e);
    delete h;
}

const char* cudad3_last_error(CudaD3* h) {
    return h ? h->err.c_str() : "null handle";
}

int cudad3_set_cn_function(CudaD3* h, const char* cn_func, double cn_rcut) {
    h->err.clear();
    return set_cn_function(h, cn_func, cn_rcut);
}

int cudad3_set_s9(CudaD3* h, double s9) {
    h->err.clear();
    return set_s9(h, s9);
}

int cudad3_set_test_option(CudaD3* h, const char* key, const char* value) {
    h->err.clear();
    if (std::string(key) != "alloc_cap")
        return fail(h, "cuda-d3: unknown test option");
    g_alloc_cap = strtoull(value, nullptr, 10);
    return 0;
}

int cudad3_set_species(CudaD3* h, const int* Z, int ntypes) try {
    if (!h->err.empty() && h->nt == 0 && h->st == nullptr) return -1;
    h->err.clear();
    if (ntypes < 1) return fail(h, "cuda-d3: ntypes must be at least 1");
    const OnDevice od(h);
    if (build_tables(h, Z, ntypes) || upload_tables(h)) {
        h->nt = 0;
        return -1;
    }
    return 0;
} catch (const std::exception& e) {
    h->nt = 0;
    return fail(h, e.what());
}

static int begin_impl(CudaD3* h, int N, const double* x, const int* type,
                      const double* cell, const int* pbc, int own_begin, int own_end,
                      const int* tag, bool device_inputs) try {
    if (h->nt == 0) return fail(h, "cuda-d3: species not set");
    const OnDevice od(h);
    if (own_begin < 0 || own_end > N || own_begin > own_end)
        return fail(h, "cuda-d3: bad owner range");
    if (N > INT_MAX / 6)
        return fail(h, "cuda-d3: more than " + std::to_string(INT_MAX / 6) +
                           " atoms (int indices)");
#if CUDAD3_W4
    if (N >= (1 << 24)) return fail(h, "cuda-d3: CUDAD3_W4 needs N < 2^24");
    h->w4 =
        (h->mxc_max <= MAXC - 1 && h->nt <= MAXT_VI && h->P.damping == 1) ? 1 : 0;
#endif
    h->err.clear();
#if CUDAD3_MALLOC_EACH
    drop_call_buffers(h);
#endif
    h->N = N;
    h->tagged = tag != nullptr;
    h->ntim = 0;
    if (!h->atm_keep) {
        h->atm_stage = 0;
        h->atm_dedcn = false;
    }
    cudaEventRecord(h->ev[0], h->st);
    double L[9], b[9];
    if (set_lattice(h, N, cell, L, b)) return -1;
    make_geom(L, pbc, std::sqrt(h->rthr_au2), h->cell_edge, h->gv, h->noff_v);
    make_geom(L, pbc, std::sqrt(h->cnthr_au2), h->cell_edge, h->gc, h->noff_c);
    const bool n3c = CUDAD3_PREC == 0 && h->cn_n3 && N > 0 && N < (1 << 24);
    const bool cpc = h->cp_req && CUDAD3_PREC == 0 && N > 0 &&
                     (long long)h->gv.n0 * h->gv.n1 * h->gv.n2 * 512 < (1LL << 31) &&
                     h->gv.m0 <= 30 && h->gv.m1 <= 30 && h->gv.m2 <= 30;
    h->mr = h->mr_req && n3c && cpc;
    h->out_begin = own_begin;
    h->out_end = own_end;
    if (h->mr) {
        own_begin = 0;
        own_end = N;
    } else {
        h->rank = 0;
        h->nranks = 1;
    }
    const bool all = own_begin == 0 && own_end == N;
    h->n3 = n3c && all;
    h->cp_on = cpc && all;
    h->nown = own_end - own_begin;
    h->own_begin = own_begin;
#if CUDAD3_PREC == 0
    if (h->n3) n3_prepare(h, L, N);
#endif
#if CUDAD3_MIRROR
    if (mirror_groups(h, L)) return -1;
#endif
    const int spsort = (h->nt > h->line_min && !CUDAD3_C6_DIRECT) ? 1 : 0;
    h->omode_v = h->cp_on ? 2 : (h->n3 ? 1 : 0);
    h->omode_c = h->n3 ? 2 : 0;
    h->nblk_v = work_blocks(h->gv, h->nown, h->omode_v);
    h->nblk_c = work_blocks(h->gc, h->nown, h->omode_c);
    h->K_v = chunk_size(h->noff_v, NCHUNK_TARGET);
    h->K_c = chunk_size(h->noff_c, 32);
    h->S_v = choose_slices(h->noff_v, h->K_v);
    h->S_c = choose_slices(h->noff_c, h->K_c);
    size_call_buffers(h, tag != nullptr);
    if (upload_inputs(h, x, type, tag, L, b, device_inputs)) return -1;
    cudaEventRecord(h->ev[7], h->st);
    const std::string keystr = setup_key(h, N, own_begin, own_end, tag, spsort);
    auto setup = [&]() -> int {
#if CUDAD3_PREC == 0
        if (h->n3) {
            if (n3_setup(h, spsort, tag != nullptr)) return -1;
        } else
#endif
        {
            if (classic_setup(h, spsort, tag != nullptr)) return -1;
        }
        if (h->cp_on && cp_build(h)) return -1;
        return 0;
    };
    if (run_setup(h, keystr, setup)) return -1;
    if ((!h->n3 || h->cp_on) && !h->defer) {
        if (end_flags(h)) return -1;
        CK(cudaStreamSynchronize(h->st));
        if (h->flags[0] & 2)
            return fail(h, "cuda-d3: an atom type outside 1..ntypes");
        if (h->flags[0])
            return fail(h,
                        "cuda-d3: an atom lies outside the box along a non-periodic "
                        "direction");
        if (h->cp_on) memcpy(h->cp_meta_h, h->flags + 8, 8 * 4);
    }
    if (!h->defer && h->cp_on && h->cp_meta_h[3] && cp_grow_list(h)) return -1;
    if (h->mr) h->cp_np = CPN * h->cp_meta_h[0];
    if (getenv("CUDAD3_DEBUG") && h->cp_on) cp_print_list(h);
    if (!h->n3 || h->P.damping == 4) {
        CK(cudaMemsetAsync(h->d_cn.p, 0, (size_t)N * 8, h->st));
        CK(cudaMemsetAsync(h->d_dedcn.p, 0, (size_t)N * sizeof(real), h->st));
    }
    cudaEventRecord(h->ev[1], h->st);
    h->began = true;
    return 0;
} ENTRY_CATCH

int cudad3_elem_bytes(void) { return (int)sizeof(real); }

int cudad3_begin(CudaD3* h, int N, const double* x, const int* type,
                 const double* cell, const int* pbc, int own_begin, int own_end,
                 const int* tag) {
    return begin_impl(h, N, x, type, cell, pbc, own_begin, own_end, tag, false);
}

int cudad3_begin_device(CudaD3* h, int N, const double* x_dev, const int* type_dev,
                        const double* cell, const int* pbc, int own_begin,
                        int own_end, const int* tag_dev) {
    return begin_impl(h, N, x_dev, type_dev, cell, pbc, own_begin, own_end, tag_dev,
                      true);
}

int cudad3_run_cn_kernel(CudaD3* h, void* cn_own) try {
    const OnDevice od(h);
    if (!h->began) return fail(h, "cuda-d3: begin first");
    int nown = h->nown;
#if CUDAD3_PREC == 0
    if (h->n3) {
        if (h->P.damping != 4 && n3_run_cn(h)) return -1;
        if (cn_own) {
            CK(cudaMemcpyAsync(cn_own, h->d_cn.p, (size_t)nown * 8,
                               cudaMemcpyDeviceToHost, h->st));
            CK(cudaStreamSynchronize(h->st));
        }
        cudaEventRecord(h->ev[2], h->st);
        CK(cudaGetLastError());
        return 0;
    }
#endif
    if (nown > 0 && h->P.damping != 4) {
        classic_cn(h);
        if (cn_own) {
            CK(cudaMemcpyAsync(cn_own, (const double*)h->d_cn.p + h->own_begin,
                               (size_t)nown * 8, cudaMemcpyDeviceToHost, h->st));
            CK(cudaStreamSynchronize(h->st));
        }
    }
    cudaEventRecord(h->ev[2], h->st);
    CK(cudaGetLastError());
    return 0;
} ENTRY_CATCH

int cudad3_set_cn(CudaD3* h, const void* cn_all) try {
    const OnDevice od(h);
    if (!h->began) return fail(h, "cuda-d3: begin first");
    int N = h->N;
    if (cn_all)
        CK(cudaMemcpyAsync(h->d_cn.p, cn_all, (size_t)N * 8,
                           cudaMemcpyHostToDevice, h->st));
    if (h->cp_on) {
        if (cp_prep(h)) return -1;
    } else {
        if (classic_weights(h)) return -1;
    }
    if (h->s9 != 0.0 && !h->atm_stage) {
        if (atm_init(h)) return -1;
        CK(cudaEventRecord(h->ev_atm[0], h->st));
    }
    cudaEventRecord(h->ev[3], h->st);
    CK(cudaGetLastError());
    return 0;
} ENTRY_CATCH

int cudad3_run_pair_kernel(CudaD3* h, void* dedcn_own) try {
    const OnDevice od(h);
    if (!h->began) return fail(h, "cuda-d3: begin first");
    int nown = h->nown;
    if (h->cp_on) {
        if (cp_pair(h)) return -1;
    } else {
        CK(cudaMemsetAsync(h->d_vir.p, 0, 6 * 8, h->st));
        CK(cudaMemsetAsync(h->d_F.p, 0, (size_t)std::max(nown, 1) * 24, h->st));
        CK(cudaMemsetAsync(h->d_Eat.p, 0, (size_t)std::max(nown, 1) * 8, h->st));
        if (nown > 0 && classic_pair(h)) return -1;
        if (atm_launch(h)) return -1;
    }
    if (nown > 0 && dedcn_own) {
        CK(cudaMemcpyAsync(dedcn_own, (const real*)h->d_dedcn.p + h->own_begin,
                           (size_t)nown * sizeof(real), cudaMemcpyDeviceToHost,
                           h->st));
        CK(cudaStreamSynchronize(h->st));
    }
    cudaEventRecord(h->ev[4], h->st);
    CK(cudaGetLastError());
    return 0;
} ENTRY_CATCH

int cudad3_set_dedcn(CudaD3* h, const void* dedcn_all) try {
    const OnDevice od(h);
    if (!h->began) return fail(h, "cuda-d3: begin first");
    int N = h->N;
    if (dedcn_all)
        CK(cudaMemcpyAsync(h->d_dedcn.p, dedcn_all, (size_t)N * sizeof(real),
                           cudaMemcpyHostToDevice, h->st));
    if (atm_dedcn(h)) return -1;
    int nb = (N + 255) / 256;
    k_gather_dedcn<<<nb, 256, 0, h->st>>>(N, (const int*)h->d_sidx_c.p,
                                          (const real*)h->d_dedcn.p,
                                          (real2*)h->d_rc_c.p);
    CK(cudaGetLastError());
    return 0;
} ENTRY_CATCH

int cudad3_run_cngrad_kernel(CudaD3* h) try {
    const OnDevice od(h);
    if (!h->began) return fail(h, "cuda-d3: begin first");
    int nown = h->nown;
#if CUDAD3_PREC == 0
    if (h->n3) {
        if (h->P.damping != 4 && n3_run_cngrad(h)) return -1;
        cudaEventRecord(h->ev[5], h->st);
        CK(cudaGetLastError());
        return 0;
    }
#endif
    if (nown > 0 && h->P.damping != 4) {
        classic_cngrad(h);
    }
    cudaEventRecord(h->ev[5], h->st);
    CK(cudaGetLastError());
    return 0;
} ENTRY_CATCH

int cudad3_end(CudaD3* h, double* E, double* F, double* virial, double* eatom) try {
    const OnDevice od(h);
    if (!h->began) return fail(h, "cuda-d3: begin first");
    if (atm_end(h, eatom)) return -1;
#if CUDAD3_PREC == 0
    if (h->n3 && h->nown > 0) return n3_end(h, E, F, virial, eatom);
#endif
    int nown = h->nown;
    double vir6[6] = {0};
    double Esum = 0;
    if (nown > 0) {
        k_sum_double<<<1, 256, 0, h->st>>>(nown, (const double*)h->d_Eat.p,
                                           (double*)h->d_Esum.p);
        CK(cudaMemcpyAsync(&Esum, h->d_Esum.p, 8, cudaMemcpyDeviceToHost, h->st));
        CK(cudaMemcpyAsync(vir6, h->d_vir.p, 6 * 8, cudaMemcpyDeviceToHost, h->st));
        if (F)
            CK(cudaMemcpyAsync(F, h->d_F.p, (size_t)nown * 24,
                               cudaMemcpyDeviceToHost, h->st));
        if (eatom)
            CK(cudaMemcpyAsync(eatom, h->d_Eat.p, (size_t)nown * 8,
                               cudaMemcpyDeviceToHost, h->st));
    }
    if (h->defer && end_flags(h)) return -1;
    cudaEventRecord(h->ev[6], h->st);
    CK(cudaStreamSynchronize(h->st));
    CK(cudaGetLastError());
    if (h->defer && check_flags(h)) return -1;
    if (h->redo) return 0;
    const double fconv = AU_TO_EV / AU_TO_ANG;
    if (E) *E = Esum * AU_TO_EV;
    if (F)
        for (int k = 0; k < 3 * nown; ++k) F[k] *= fconv;
    if (eatom)
        for (int k = 0; k < nown; ++k) eatom[k] *= AU_TO_EV;
    if (virial) virial9(vir6, virial);
    store_timings(h);
    h->began = false;
    return 0;
} ENTRY_CATCH

int cudad3_end_device(CudaD3* h, void* stream, double* E, double* F, double* virial,
                      double* eatom) try {
    const OnDevice od(h);
    if (!h->began) return fail(h, "cuda-d3: begin first");
    if (atm_end(h, eatom)) return -1;
    const int nown = h->nown;
    const double fconv = AU_TO_EV / AU_TO_ANG;
    h->began = false;
    h->ntim = 0;
#if CUDAD3_PREC == 0
    if (h->n3 && nown > 0) {
        double* part = (double*)h->d_n3out.p;
        unsigned* done = (unsigned*)(part + N3_OUTB);
        double* mail = (double*)h->d_mail.get(8 * 8);
        if (!h->n3_out_init) {
            CK(cudaMemsetAsync(done, 0, 4, h->st));
            h->n3_out_init = 1;
        }
        k_n3_out<<<N3_OUTB, 256, 0, h->st>>>(
            h->N, h->out_begin, h->out_end - h->out_begin, (const double*)h->d_F.p,
            fconv, F, (const double*)h->d_Eat.p, AU_TO_EV, eatom, n3_perm(h), part,
            done, (const double*)h->d_vir.p, (const int*)h->d_err.p, mail);
        k_mail_out<<<1, 1, 0, h->st>>>(mail, E, virial);
    } else
#endif
    {
        if (nown > 0)
            k_sum_double<<<1, 256, 0, h->st>>>(nown, (const double*)h->d_Eat.p,
                                               (double*)h->d_Esum.p);
        k_end_out<<<std::max(1, std::min((3 * nown + 255) / 256, 2 * h->sms)), 256, 0,
                    h->st>>>(nown, (const double*)h->d_Esum.p,
                             (const double*)h->d_vir.p, (const double*)h->d_F.p,
                             (const double*)h->d_Eat.p, fconv, E, F, virial, eatom);
    }
    CK(cudaGetLastError());
    cudaEventRecord(h->evj[1], h->st);
    CK(cudaStreamWaitEvent((cudaStream_t)stream, h->evj[1], 0));
    if (h->n3 && !h->cp_on) {
        if (end_flags(h)) return -1;
        CK(cudaStreamSynchronize(h->st));
        if (h->flags[0] & 2)
            return fail(h, "cuda-d3: an atom type outside 1..ntypes");
        if (h->flags[0])
            return fail(h,
                        "cuda-d3: an atom lies outside the box along a non-periodic "
                        "direction");
    }
    return 0;
} ENTRY_CATCH

int cudad3_wait_stream(CudaD3* h, void* stream) try {
    const OnDevice od(h);
    CK(cudaEventRecord(h->evj[0], (cudaStream_t)stream));
    CK(cudaStreamWaitEvent(h->st, h->evj[0], 0));
    return 0;
} ENTRY_CATCH

static int compute_impl(CudaD3* h, void* stream, bool dev, int N, const double* x,
                        const int* type, const double* cell, const int* pbc,
                        int own_begin, int own_end, const int* tag, int rank,
                        int nranks, cudad3_allgather_fn ag, cudad3_allreduce_fn ar,
                        void* ctx, double* E, double* F, double* virial,
                        double* eatom) try {
    const OnDevice od(h);
    if (nranks < 1 || rank < 0 || rank >= nranks)
        return fail(h, "cuda-d3: bad rank or rank count");
    if (nranks > 1 && (!ag || !ar))
        return fail(h, "cuda-d3: several ranks need both callbacks");
    auto begin = [&](int b, int e) {
        return dev ? cudad3_begin_device(h, N, x, type, cell, pbc, b, e, tag)
                   : cudad3_begin(h, N, x, type, cell, pbc, b, e, tag);
    };
    auto end = [&]() -> int {
        if (!dev) return cudad3_end(h, E, F, virial, eatom);
        if (h->rank == 0) return cudad3_end_device(h, stream, E, F, virial, eatom);
        if (E) CK(cudaMemsetAsync(E, 0, 8, h->st));
        if (virial) CK(cudaMemsetAsync(virial, 0, 72, h->st));
        return cudad3_end_device(h, stream, nullptr, F, nullptr, eatom);
    };
    if (dev && cudad3_wait_stream(h, stream)) return -1;
    int nown = own_end - own_begin;
    struct Reset {
        CudaD3* h;
        ~Reset() {
            h->defer = h->redo = h->atm_keep = false;
            h->mr_req = h->atm_rank = 0;
            h->atm_nranks = 1;
        }
    } rs{h};
    if (eatom && h->s9 != 0.0)
        return fail(h,
                    "cuda-d3: per-atom energies (eatom) are not computed with the "
                    "three-body term (s9 != 0)");
    h->atm_rank = nranks > 1 ? rank : 0;
    h->atm_nranks = nranks;
    h->ag = ag;
    h->ar = ar;
    h->ctx = ctx;
    h->rank = rank;
    h->nranks = nranks;
    h->mr_req = nranks > 1 && ar != nullptr;
    h->xn = nranks > 1 && h->nccl && rank == h->nccl_rank &&
            nranks == h->nccl_size;
    if (h->P.damping == 4) {
        if (begin(own_begin, own_end)) return -1;
        cudaEventRecord(h->ev[2], h->st);
        if (cudad3_set_cn(h, nullptr))
            return -1;
        if (cudad3_run_pair_kernel(h, nullptr)) return -1;
        cudaEventRecord(h->ev[5], h->st);
        return end();
    }
    if (ag == nullptr && nown != N) {
        if (begin(0, N)) return -1;
        if (cudad3_run_cn_kernel(h, nullptr)) return -1;
        if (cudad3_set_cn(h, nullptr)) return -1;
        if (cudad3_run_pair_kernel(h, nullptr)) return -1;
        if (atm_dedcn(h)) return -1;
        std::vector<real> dedcn(N);
        CK(cudaMemcpyAsync(dedcn.data(), h->d_dedcn.p, (size_t)N * sizeof(real),
                           cudaMemcpyDeviceToHost, h->st));
        std::vector<double> cn(N);
        CK(cudaMemcpyAsync(cn.data(), h->d_cn.p, (size_t)N * 8,
                           cudaMemcpyDeviceToHost, h->st));
        CK(cudaStreamSynchronize(h->st));
        double cn_ms = ms_between(h->ev[1], h->ev[2]);
        h->began = false;
        h->atm_keep = true;
        if (begin(own_begin, own_end)) return -1;
        if (cudad3_set_cn(h, cn.data())) return -1;
        if (cudad3_run_pair_kernel(h, nullptr)) return -1;
        if (cudad3_set_dedcn(h, dedcn.data())) return -1;
        if (cudad3_run_cngrad_kernel(h)) return -1;
        int rc = end();
        h->timings[1] = cn_ms;
        h->timings[2] = 0.0;
        return rc;
    }
    h->defer = !dev && ag == nullptr;
    if (begin(own_begin, own_end)) return -1;
    if (ag && !h->mr && !h->xn) {
        std::vector<double> cl(std::max(nown, 1)), cg(N);
        std::vector<real> loc(std::max(nown, 1)), glob(N);
        if (cudad3_run_cn_kernel(h, cl.data()) ||
            comm_gather(h, cl.data(), cg.data(), 8) || cudad3_set_cn(h, cg.data()) ||
            cudad3_run_pair_kernel(h, loc.data()) ||
            comm_gather(h, loc.data(), glob.data(), sizeof(real)) ||
            cudad3_set_dedcn(h, glob.data()))
            return -1;
    } else if (cudad3_run_cn_kernel(h, nullptr) || comm_gather_dev(h, h->d_cn.p, 8) ||
               cudad3_set_cn(h, nullptr) || cudad3_run_pair_kernel(h, nullptr) ||
               comm_gather_dev(h, h->d_dedcn.p, sizeof(real)) ||
               cudad3_set_dedcn(h, nullptr))
        return -1;
    if (cudad3_run_cngrad_kernel(h)) return -1;
    if (end()) return -1;
    if (!h->redo) return 0;
    h->redo = h->defer = false;
    h->atm_dedcn = false;
    if (cp_grow_list(h)) return -1;
#if CUDAD3_PREC == 0
    if (h->n3) {
        unsigned long long* acc = (unsigned long long*)h->d_n3acc.p;
        CK(cudaMemsetAsync(acc + N, 0, (3 * (size_t)N + 6) * 8, h->st));
        CK(cudaMemsetAsync((int*)(acc + 4 * (size_t)N + 6) + 1, 0, 4, h->st));
        CK(cudaMemsetAsync(h->cp_fb.p, 0, 4, h->st));
    }
#endif
    h->began = true;
    if (cudad3_set_cn(h, nullptr) || cudad3_run_pair_kernel(h, nullptr) ||
        cudad3_set_dedcn(h, nullptr) || cudad3_run_cngrad_kernel(h))
        return -1;
    return end();
} ENTRY_CATCH

int cudad3_compute(CudaD3* h, int N, const double* x, const int* type,
                   const double* cell, const int* pbc, int own_begin, int own_end,
                   const int* tag, cudad3_allgather_fn cb, void* ctx, double* E,
                   double* F, double* virial, double* eatom) {
    return compute_impl(h, nullptr, false, N, x, type, cell, pbc, own_begin, own_end,
                        tag, 0, 1, cb, nullptr, ctx, E, F, virial, eatom);
}

int cudad3_compute_mpi(CudaD3* h, int N, const double* x, const int* type,
                       const double* cell, const int* pbc, int own_begin,
                       int own_end, const int* tag, int rank, int nranks,
                       cudad3_allgather_fn allgather, cudad3_allreduce_fn allreduce,
                       void* ctx, double* E, double* F, double* virial,
                       double* eatom) {
    return compute_impl(h, nullptr, false, N, x, type, cell, pbc, own_begin, own_end,
                        tag, rank, nranks, allgather, allreduce, ctx, E, F, virial,
                        eatom);
}

int cudad3_compute_mpi_device(CudaD3* h, void* stream, int N, const double* x,
                              const int* type, const double* cell, const int* pbc,
                              int own_begin, int own_end, const int* tag, int rank,
                              int nranks, cudad3_allgather_fn allgather,
                              cudad3_allreduce_fn allreduce, void* ctx, double* E,
                              double* F, double* virial, double* eatom) {
    return compute_impl(h, stream, true, N, x, type, cell, pbc, own_begin, own_end,
                        tag, rank, nranks, allgather, allreduce, ctx, E, F, virial,
                        eatom);
}

int cudad3_exchange_setup(CudaD3* h, cudad3_bytes_allgather_fn allgather, void* ctx,
                          int rank, int nranks) try {
    if (!allgather || nranks < 1 || rank < 0 || rank >= nranks)
        return fail(h, "cuda-d3: exchange setup callback, rank or rank count");
    h->err.clear();
    const OnDevice od(h);
#ifdef CUDAD3_NCCL
    if (h->nccl) ncclCommDestroy((ncclComm_t)h->nccl);
#endif
    h->nccl = nullptr;
    h->nccl_rank = rank;
    h->nccl_size = nranks;
    h->xinfo = "one rank";
    if (nranks > 1 && nccl_setup(h, allgather, ctx, rank, nranks)) return -1;
    if (rank == 0 && getenv("CUDAD3_DEBUG"))
        fprintf(stderr, "cudad3: %d ranks, exchange %s\n", nranks, h->xinfo.c_str());
    return 0;
} ENTRY_CATCH

const char* cudad3_exchange_info(CudaD3* h) { return h->xinfo.c_str(); }

int cudad3_compute_batch(CudaD3* h, int B, const int* nat, const double* x,
                         const int* type, const double* cell, const int* pbc,
                         double* E, double* F, double* virial) try {
    if (h->nt == 0) return fail(h, "cuda-d3: species not set");
    h->err.clear();
    std::vector<long long> aoff;
    const OnDevice od(h);
    if (batch_sizes(h, B, nat, type, aoff)) return -1;
    for (int k = 0; k < 8; ++k) h->timings[k] = 0;
    h->ntim = 8;
    std::vector<int> small;
    for (int b = 0; b < B; ++b) {
        if (nat[b] > h->batch_nmax || h->P.damping == 4 ||
            (h->s9 != 0.0 && !atm_batch(h)) || nat[b] == 0) {
            double tm[8];
            memcpy(tm, h->timings, sizeof tm);
            if (nat[b] > 0 &&
                cudad3_compute(h, nat[b], x + 3 * aoff[b], type + aoff[b],
                               cell + 9 * b, pbc + 3 * b, 0, nat[b], nullptr,
                               nullptr, nullptr, E + b, F + 3 * aoff[b],
                               virial + 9 * b, nullptr))
                return -1;
            if (nat[b] == 0) {
                E[b] = 0;
                for (int k = 0; k < 9; ++k) virial[9 * b + k] = 0;
            }
            for (int k = 0; k < 7; ++k) tm[k] += h->timings[k];
            memcpy(h->timings, tm, sizeof tm);
            h->ntim = 8;
        } else
            small.push_back(b);
    }
    for (size_t c0 = 0; c0 < small.size();) {
        size_t c1 = c0;
        long long Q = 0;
        while (c1 < small.size()) {
            long long q = (long long)nat[small[c1]] * (nat[small[c1]] + 1) / 2;
            if (c1 > c0 && Q + q > h->batch_qmax) break;
            Q += q;
            ++c1;
        }
        if (batch_pass(h, (int)(c1 - c0), small.data() + c0, nat, aoff.data(), x,
                       type, cell, pbc, E, F, virial))
            return -1;
        c0 = c1;
    }
    return 0;
} ENTRY_CATCH

int cudad3_compute_batch_device(CudaD3* h, void* stream, int B, const int* nat,
                                const double* x, const int* type, const double* cell,
                                const int* pbc, double* E, double* F,
                                double* virial) try {
    if (h->nt == 0) return fail(h, "cuda-d3: species not set");
    h->err.clear();
    std::vector<long long> aoff;
    const OnDevice od(h);
    if (batch_sizes(h, B, nat, type, aoff) || cudad3_wait_stream(h, stream))
        return -1;
    int* dt = (int*)h->dbd_type.get((size_t)std::max<long long>(aoff[B], 1) * 4);
    if (aoff[B])
        CK(cudaMemcpyAsync(dt, type, (size_t)aoff[B] * 4, cudaMemcpyHostToDevice,
                           h->st));
    std::vector<int> small;
    for (int b = 0; b < B; ++b) {
        if (nat[b] == 0) {
            CK(cudaMemsetAsync(E + b, 0, 8, h->st));
            CK(cudaMemsetAsync(virial + 9 * b, 0, 72, h->st));
        } else if (nat[b] > h->batch_nmax || h->P.damping == 4 ||
                   (h->s9 != 0.0 && !atm_batch(h))) {
            if (cudad3_begin_device(h, nat[b], x + 3 * aoff[b], dt + aoff[b],
                                    cell + 9 * b, pbc + 3 * b, 0, nat[b], nullptr))
                return -1;
            if (h->P.damping != 4 && cudad3_run_cn_kernel(h, nullptr)) return -1;
            if (cudad3_set_cn(h, nullptr) || cudad3_run_pair_kernel(h, nullptr))
                return -1;
            if (h->P.damping != 4 &&
                (cudad3_set_dedcn(h, nullptr) || cudad3_run_cngrad_kernel(h)))
                return -1;
            if (cudad3_end_device(h, stream, E + b, F + 3 * aoff[b], virial + 9 * b,
                                  nullptr))
                return -1;
        } else
            small.push_back(b);
    }
    for (size_t c0 = 0; c0 < small.size();) {
        size_t c1 = c0;
        long long Q = 0;
        while (c1 < small.size()) {
            long long q = (long long)nat[small[c1]] * (nat[small[c1]] + 1) / 2;
            if (c1 > c0 && Q + q > h->batch_qmax) break;
            Q += q;
            ++c1;
        }
        if (batch_pass_device(h, (int)(c1 - c0), small.data() + c0, nat, aoff.data(),
                              x, type, cell, pbc, E, F, virial))
            return -1;
        c0 = c1;
    }
    h->ntim = 0;
    CK(cudaEventRecord(h->evj[1], h->st));
    CK(cudaStreamWaitEvent((cudaStream_t)stream, h->evj[1], 0));
    return 0;
} ENTRY_CATCH

unsigned long long cudad3_mem_bytes(void) {
    return (unsigned long long)(g_alloc_bytes.load() + d3atm_bytes());
}

int cudad3_timings(CudaD3* h, double* ms) {
    for (int k = 0; k < h->ntim; ++k) ms[k] = h->timings[k];
    return h->ntim;
}

#if CUDAD3_N3_PROF && CUDAD3_PREC == 0
int cudad3_n3_prof(unsigned long long* out8) {
    cudaDeviceSynchronize();
    cudaMemcpyFromSymbol(out8, g_n3prof, 8 * sizeof(unsigned long long));
    unsigned long long z[8] = {0};
    cudaMemcpyToSymbol(g_n3prof, z, sizeof z);
    return 0;
}
#endif
#if CPN3_PROF
int cudad3_cpn3_prof(unsigned long long* out4) {
    cudaDeviceSynchronize();
    cudaMemcpyFromSymbol(out4, g_cpprof, 4 * sizeof(unsigned long long));
    unsigned long long z[4] = {0, 0, 0, 0};
    cudaMemcpyToSymbol(g_cpprof, z, sizeof z);
    return 0;
}
#endif
#if CUDAD3_PROF == 3
int cudad3_prof(unsigned long long* out4) {
    cudaDeviceSynchronize();
    cudaMemcpyFromSymbol(out4, g_prof, 4 * sizeof(unsigned long long));
    unsigned long long z[4] = {0, 0, 0, 0};
    cudaMemcpyToSymbol(g_prof, z, sizeof z);
    return 0;
}
#endif

}
