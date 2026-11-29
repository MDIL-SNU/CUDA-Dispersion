
#ifdef CUDAD4_NCCL
#define CKN(call)                                                                                                   \
    do {                                                                                                            \
        const ncclResult_t e_ = (call);                                                                             \
        if (e_ != ncclSuccess) throw std::runtime_error(std::string(#call) + ": " + ncclGetErrorString(e_));        \
    } while (0)
#endif

inline void* nccl_setup(int (*ag)(void*, const void*, int, void*), void* ctx, int rank, int nranks, std::string& why)
{
#ifdef CUDAD4_NCCL
    auto gather = [&](const void* mine, int n) {
        std::vector<unsigned char> all((size_t)n * nranks);
        if (ag(ctx, mine, n, all.data())) throw std::runtime_error("exchange setup: the allgather callback failed");
        return all;
    };
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    const auto u = gather(p.uuid.bytes, 16);
    for (int a = 0; a < nranks; ++a)
        for (int b = a + 1; b < nranks; ++b)
            if (!std::memcmp(&u[16 * a], &u[16 * b], 16)) {
                why = "callbacks (two ranks on one GPU)";
                return nullptr;
            }
    struct {
        ncclUniqueId id;
        int ok;
    } m{};
    if (rank == 0) m.ok = ncclGetUniqueId(&m.id) == ncclSuccess;
    std::memcpy(&m, gather(&m, sizeof m).data(), sizeof m);
    ncclComm_t c = nullptr;
    int ok = m.ok && ncclCommInitRank(&c, nranks, m.id, rank) == ncclSuccess;
    const auto oks = gather(&ok, sizeof ok);
    for (int r = 0; r < nranks; ++r)
        if (!oks[sizeof ok * r]) {
            if (c) ncclCommDestroy(c);
            why = "callbacks (NCCL communicator setup failed)";
            return nullptr;
        }
    why = "nccl";
    return c;
#else
    (void)ag, (void)ctx, (void)rank, (void)nranks;
    why = "callbacks (library built without NCCL)";
    return nullptr;
#endif
}

struct Comm {
    cudad4_allgather_fn ag = nullptr;
    cudad4_allreduce_fn ar = nullptr;
    void* ctx = nullptr;
    int rank = 0, size = 1, b = 0, e = 0, N = 0, dev = 0;
    void* nccl = nullptr;
    std::vector<double> gather(const double* own, int w) const
    {
        std::vector<double> full((size_t)N * w);
        if (size == 1) std::copy(own, own + (size_t)(e - b) * w, full.begin() + (size_t)b * w);
        else if (ag(ctx, own, w, full.data())) throw std::runtime_error("allgather callback failed");
        return full;
    }
    void sum(long long* v, int n) const
    {
        if (size > 1 && ar(ctx, v, n)) throw std::runtime_error("allreduce callback failed");
    }
    void gather_dev(double* d, int w, cudaStream_t s) const
    {
        if (size == 1) return;
#ifdef CUDAD4_NCCL
        if (dev == 2) {
            CKN(ncclGroupStart());
            for (int r = 0; r < size; ++r) {
                const size_t b0 = (size_t)N * r / size, e0 = (size_t)N * (r + 1) / size;
                CKN(ncclBroadcast(d + b0 * w, d + b0 * w, (e0 - b0) * w, ncclDouble, r, (ncclComm_t)nccl, s));
            }
            CKN(ncclGroupEnd());
            return;
        }
#endif
        std::vector<double> own((size_t)(e - b) * w);
        if (!own.empty()) CK(cudaMemcpyAsync(own.data(), d + (size_t)b * w, own.size() * 8, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        const auto full = gather(own.data(), w);
        h2d(d, full.data(), full.size() * 8, s);
        CK(cudaStreamSynchronize(s));
    }
    void sum_dev(unsigned long long* d, size_t n, cudaStream_t s) const
    {
        if (size == 1 || !n) return;
#ifdef CUDAD4_NCCL
        if (dev == 2) {
            CKN(ncclAllReduce(d, d, n, ncclInt64, ncclSum, (ncclComm_t)nccl, s));
            return;
        }
#endif
        std::vector<long long> hv(n);
        CK(cudaMemcpyAsync(hv.data(), d, n * 8, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        sum(hv.data(), (int)n);
        h2d(d, hv.data(), n * 8, s);
    }
    void max_dev(int* d, cudaStream_t s) const
    {
#ifdef CUDAD4_NCCL
        if (dev == 2 && size > 1) CKN(ncclAllReduce(d, d, 1, ncclInt32, ncclMax, (ncclComm_t)nccl, s));
#endif
    }
};
