
static long long g_alloc_fail = -1;

static void* dmalloc(size_t b)
{
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, g_alloc_fail == 0 ? (size_t)1 << 62 : b);
    if (g_alloc_fail >= 0) --g_alloc_fail;
    if (e != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error("device memory: " + std::to_string(b) + " bytes, " + cudaGetErrorString(e));
    }
    return p;
}

struct Arena {
    std::vector<std::pair<void*, size_t>> s;
    std::vector<std::pair<char*, size_t>> hs;
    size_t k = 0, hk = 0, hu = 0;
    ~Arena()
    {
        for (auto& e : s) cudaFree(e.first);
        for (auto& e : hs) cudaFreeHost(e.first);
    }
    void* get(size_t b)
    {
        if (k == s.size()) s.push_back({nullptr, 0});
        auto& e = s[k++];
        if (e.second < b) {
            cudaFree(e.first);
            e = {nullptr, 0};
            e = {dmalloc(b + b / 4), b + b / 4};
        }
        return e.first;
    }
    const void* stage(const void* src, size_t b)
    {
        while (hk < hs.size() && hu + b > hs[hk].second) ++hk, hu = 0;
        if (hk == hs.size()) {
            const size_t c = std::max(b, hs.empty() ? (size_t)1 << 20 : 2 * hs.back().second);
            char* p;
            CK(cudaMallocHost(&p, c));
            hs.push_back({p, c});
        }
        char* p = hs[hk].first + hu;
        std::memcpy(p, src, b);
        hu += (b + 63) & ~(size_t)63;
        return p;
    }
};
thread_local Arena* g_arena = nullptr;

struct ArenaScope {
    explicit ArenaScope(Arena& a) { a.k = a.hk = a.hu = 0, g_arena = &a; }
    ~ArenaScope() { g_arena = nullptr; }
};

static void h2d(void* d, const void* h, size_t b, cudaStream_t s)
{
    if (b) CK(cudaMemcpyAsync(d, g_arena ? g_arena->stage(h, b) : h, b, cudaMemcpyHostToDevice, s));
}

template <class T>
struct DBuf {
    T* p = nullptr;
    size_t n = 0, cap = 0;
    bool own = false;
    DBuf() = default;
    explicit DBuf(size_t n_) { alloc(n_); }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    ~DBuf() { if (own) cudaFree(p); }
    void alloc(size_t n_) {
        if (own) cudaFree(p);
        p = nullptr, own = false, cap = 0, n = 0;
        if (!n_) return;
        if (g_arena) p = (T*)g_arena->get(n_ * sizeof(T));
        else p = (T*)dmalloc(n_ * sizeof(T)), own = true;
        n = n_;
    }
    void keep(size_t n_) {
        if (!own || n_ > cap) {
            alloc(0);
            if (n_) p = (T*)dmalloc((n_ + n_ / 4) * sizeof(T));
            own = true, cap = n_ + n_ / 4;
        }
        n = n_;
    }
    void up(const std::vector<T>& h, cudaStream_t s = 0) {
        alloc(h.size());
        if (!n) return;
        CK(cudaMemcpyAsync(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));
    }
    void upa(const std::vector<T>& h, cudaStream_t s)
    {
        alloc(h.size());
        h2d(p, h.data(), n * sizeof(T), s);
    }
    void keepa(const std::vector<T>& h, cudaStream_t s)
    {
        keep(h.size());
        h2d(p, h.data(), n * sizeof(T), s);
    }
    void alias(const DBuf& o)
    {
        if (own) cudaFree(p);
        p = o.p, n = o.n, cap = 0, own = false;
    }
    void zero(cudaStream_t s = 0) { if (n) CK(cudaMemsetAsync(p, 0, n * sizeof(T), s)); }
    std::vector<T> down(cudaStream_t s = 0) const {
        std::vector<T> h(n);
        if (n) CK(cudaMemcpyAsync(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        return h;
    }
};

#if CUDART_VERSION >= 12040
static std::vector<cudaGraphNode_t> kg_capture(cudaStream_t s, cudaGraph_t g, const std::vector<cudaGraphNode_t>& dep,
                                               const std::function<void()>& fn)
{
    CK(cudaStreamBeginCaptureToGraph(s, g, dep.data(), nullptr, dep.size(), cudaStreamCaptureModeThreadLocal));
    const cudaGraphNode_t* d = nullptr;
    size_t n = 0;
    cudaStreamCaptureStatus st;
    try {
        fn();
#if CUDART_VERSION >= 13000
        CK(cudaStreamGetCaptureInfo(s, &st, nullptr, nullptr, &d, nullptr, &n));
#else
        CK(cudaStreamGetCaptureInfo(s, &st, nullptr, nullptr, &d, &n));
#endif
    } catch (...) {
        cudaStreamEndCapture(s, &g);
        throw;
    }
    std::vector<cudaGraphNode_t> out(d, d + n);
    CK(cudaStreamEndCapture(s, &g));
    return out;
}

static cudaGraph_t kg_cond(cudaGraph_t g, const std::vector<cudaGraphNode_t>& dep, cudaGraphConditionalHandle c, cudaGraphConditionalNodeType t,
                           cudaGraphNode_t& node)
{
    cudaGraphNodeParams p{};
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = c, p.conditional.type = t, p.conditional.size = 1;
#if CUDART_VERSION >= 13000
    CK(cudaGraphAddNode(&node, g, dep.data(), nullptr, dep.size(), &p));
#else
    CK(cudaGraphAddNode(&node, g, dep.data(), dep.size(), &p));
#endif
    return p.conditional.phGraph_out[0];
}

struct CondGraph {
    std::vector<unsigned char> key;
    cudaGraphExec_t x = nullptr;
    CondGraph() = default;
    CondGraph(const CondGraph&) = delete;
    ~CondGraph()
    {
        if (x) cudaGraphExecDestroy(x);
    }
    void run(const std::vector<unsigned char>& k, cudaStream_t s, const std::function<void(cudaGraphConditionalHandle)>& pre,
             const std::function<void()>& body)
    {
        if (k != key || !x) {
            if (x) cudaGraphExecDestroy(x), x = nullptr;
            key.clear();
            cudaGraph_t g;
            CK(cudaGraphCreate(&g, 0));
            struct G {
                cudaGraph_t g;
                ~G() { cudaGraphDestroy(g); }
            } gd{g};
            cudaGraphConditionalHandle h;
            CK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
            const auto d = kg_capture(s, g, {}, [&] { pre(h); });
            cudaGraphNode_t nd;
            kg_capture(s, kg_cond(g, d, h, cudaGraphCondTypeIf, nd), {}, body);
            CK(cudaGraphInstantiate(&x, g, 0));
            key = k;
        }
        CK(cudaGraphLaunch(x, s));
    }
};
template <class T>
void key_add(std::vector<unsigned char>& k, const T& v)
{
    const unsigned char* p = (const unsigned char*)&v;
    k.insert(k.end(), p, p + sizeof v);
}
__global__ void k_skin(const unsigned long long* __restrict__ m2, double skin, const int* over, double* disp, cudaGraphConditionalHandle h)
{
    const double d = sqrt(__longlong_as_double((long long)*m2));
    *disp = d;
    cudaGraphSetConditional(h, d > skin && !(*over & OV_IN) ? 1u : 0u);
}
#endif
__global__ void k_built(int* built, int bit) { *built |= bit; }
