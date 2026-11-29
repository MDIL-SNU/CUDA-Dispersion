
#ifdef CUDAD3_NCCL
#define CKN(x)                                                                   \
    do {                                                                         \
        ncclResult_t e_ = (x);                                                   \
        if (e_ != ncclSuccess) {                                                 \
            h->err = std::string("NCCL: ") + ncclGetErrorString(e_) + " at " #x; \
            return -1;                                                           \
        }                                                                        \
    } while (0)
#endif

int nccl_setup(CudaD3* h, cudad3_bytes_allgather_fn ag, void* ctx, int rank,
               int nranks) {
#ifdef CUDAD3_NCCL
    std::vector<unsigned char> all;
    auto gather = [&](const void* mine, int n) {
        all.assign((size_t)n * nranks, 0);
        if (ag(ctx, mine, n, all.data()))
            return fail(h, "cuda-d3: exchange setup allgather failed");
        return 0;
    };
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    if (gather(p.uuid.bytes, 16)) return -1;
    for (int a = 0; a < nranks; ++a)
        for (int b = a + 1; b < nranks; ++b)
            if (!memcmp(&all[16 * a], &all[16 * b], 16)) {
                h->xinfo = "callbacks (two ranks on one GPU)";
                return 0;
            }
    struct {
        ncclUniqueId id;
        int ok;
    } m{};
    if (rank == 0) m.ok = ncclGetUniqueId(&m.id) == ncclSuccess;
    if (gather(&m, sizeof m)) return -1;
    memcpy(&m, all.data(), sizeof m);
    ncclComm_t c = nullptr;
    int ok = m.ok && ncclCommInitRank(&c, nranks, m.id, rank) == ncclSuccess;
    if (gather(&ok, sizeof ok)) return -1;
    for (int r = 0; r < nranks; ++r)
        if (!all[sizeof ok * r]) {
            if (c) ncclCommDestroy(c);
            h->xinfo = "callbacks (NCCL communicator setup failed)";
            return 0;
        }
    h->nccl = c;
    h->xinfo = "nccl";
#else
    (void)ag, (void)ctx, (void)rank, (void)nranks;
    h->xinfo = "callbacks (library built without NCCL)";
#endif
    return 0;
}

int comm_gather(CudaD3* h, const void* local, void* global, int eb) {
    if (h->ag(h->ctx, local, h->nown, eb, global))
        return fail(h, "cuda-d3: allgather failed");
    return 0;
}

int comm_gather_dev(CudaD3* h, void* d, int eb) {
#ifdef CUDAD3_NCCL
    if (h->xn && !h->mr)
        CKN(ncclAllReduce(d, d, (size_t)h->N, eb == 8 ? ncclUint64 : ncclUint32,
                          ncclSum, (ncclComm_t)h->nccl, h->st));
#else
    (void)h, (void)d, (void)eb;
#endif
    return 0;
}

int comm_sum(CudaD3* h, unsigned long long* d, size_t n, bool any = false) {
    if (!(h->mr || any) || n == 0) return 0;
#ifdef CUDAD3_NCCL
    if (h->xn) {
        CKN(ncclAllReduce(d, d, n, ncclInt64, ncclSum, (ncclComm_t)h->nccl, h->st));
        return 0;
    }
#endif
    if (n > h->xbuf_cap) {
        CK(cudaStreamSynchronize(h->st));
        if (h->xbuf) cudaFreeHost(h->xbuf);
        if (cudaHostAlloc((void**)&h->xbuf, n * 8, cudaHostAllocDefault) !=
            cudaSuccess) {
            cudaGetLastError();
            h->xbuf = nullptr;
            h->xbuf_cap = 0;
            return fail(h, "cuda-d3: pinned exchange buffer");
        }
        h->xbuf_cap = n;
    }
    CK(cudaMemcpyAsync(h->xbuf, d, n * 8, cudaMemcpyDeviceToHost, h->st));
    CK(cudaStreamSynchronize(h->st));
    if (h->ar(h->ctx, h->xbuf, (int)n)) return fail(h, "cuda-d3: allreduce failed");
    CK(cudaMemcpyAsync(d, h->xbuf, n * 8, cudaMemcpyHostToDevice, h->st));
    return 0;
}
