
struct CudaD4 {
    std::string err;
    Damp D{1.0, 0.95948085, 1.0, 0.38574991, 4.80688534};
    int ewald = 2, solver = 2, atm = 1, warm = 1, extrap = 3, lagrangian = 1, atm_prec = 1;
    int pair_prec = 1;
    cpd4::Lists cpl;
    double tol = 0.0, charge = 0.0;
    double rc_cn = CUT_CN, rc_cnq = CUT_CNQ, rc_2 = CUT_2, rc_3 = CUT_3;
    void check_cutoffs() const
    {
        if (rc_cnq > rc_cn) throw std::runtime_error("eeq_cn_cutoff above cn_cutoff");
        if (rc_cn > rc_3) throw std::runtime_error("cn_cutoff above disp3_cutoff (dftd4 takes the CN gradient over the disp3 lattice points)");
    }
    int eeq_op = 1, eeq_fp32 = 1, pme_order = 8;
    double split_alpha = 0.22, split_krc = 5.0, pme_ah = 0.2;
    int it_q = 0, it_l = 0;
    double ntri = 0;
    std::vector<double> diag;
    std::vector<double> pdiag;
    double work[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    Arena arena;
    SplitOp sop;
    struct Sai {
        std::vector<double> key;
        std::vector<int> z;
        int kept = 0, best = 1 << 30, last = 0, age = 0, builds = 0, nJmax = 0;
        double ms = 0;
        DBuf<int> J;
        DBuf<double> M;
        struct St {
            std::vector<double> key;
            std::vector<int> z;
            int kept, best, last, age, builds, nJmax;
            double ms;
        };
        St save() const { return St{key, z, kept, best, last, age, builds, nJmax, ms}; }
        void load(const St& t)
        {
            key = t.key, z = t.z, kept = t.kept, best = t.best, last = t.last, age = t.age, builds = t.builds, nJmax = t.nJmax;
            ms = t.ms;
        }
    } sai;
    gb::SaiBuild saib;
    int cg_off = -1, cg_break = 0;
    int atm_kernel = 1;
    double atm_skin = 0.5;
    struct Atm2 {
        std::vector<double> key, x0;
        std::vector<int> z;
        DBuf<atm2::Item> items;
        DBuf<atm2::Trip> trips;
        DBuf<int> mkey, slot;
        DBuf<double> ctr;
        DBuf<unsigned> mask;
        const atm2::Item* all = nullptr;
        DBuf<unsigned long long> cnt;
        atm2::SpecF sf{};
        int nitems = 0, builds = 0, nc = 0, nm = 0, nall = 0;
        double ntrip = 0, prep_ms = 0;
        DBuf<double> x0d, x0s, xud;
        DBuf<unsigned long long> m2;
#if CUDART_VERSION >= 12040
        CondGraph cg;
#endif
        bool cond = false;
        int sv[4] = {0, 0, 0, 0};
        double svt = 0;
        void settle(const BSt& b)
        {
            cond = false;
            if (b.built & 2) nitems = (int)b.a2[5], nm = (int)b.a2[2], nall = (int)b.a2[4], ntrip = (double)b.a2[1], ++builds, x0.clear();
            else nitems = sv[0], nm = sv[1], nall = sv[2], ntrip = svt;
        }
        void unsettle(int N, cudaStream_t s)
        {
            if (!cond) return;
            nitems = sv[0], nm = sv[1], nall = sv[2], ntrip = svt, cond = false;
            CK(cudaMemcpyAsync(x0d.p, x0s.p, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, s));
        }
    } a2;
    gb::Clusters cl;
    gb::A2Build a2b;
    int batch_nmax = 128, batch_chol = 0;
    bool debug = false;
    std::string dline;
    gb::BClusters bcl;
    gb::BCp bcp;
    gb::BA2 ba2;
    int reuse = 0;
    std::vector<int> z_prev, t_prev;
    struct Hist {
        DBuf<double> q[2], l[2];
        int cur = 0, n = 0;
        std::vector<int> ord;
        double* qs(int k) const { return q[cur].p + (size_t)ord[k] * n; }
        double* ls(int k) const { return l[cur].p + (size_t)ord[k] * n; }
        int free_slot() const
        {
            for (int k = 0;; ++k)
                if (std::find(ord.begin(), ord.end(), k) == ord.end()) return k;
        }
    } hist;
    cudaStream_t sA = nullptr, sB = nullptr;
    cusolverDnHandle_t sol = nullptr;
    cublasHandle_t blas = nullptr;
    struct KGraph {
        std::vector<unsigned char> key, seen;
        cudaGraphExec_t x = nullptr;
        void reset()
        {
            if (x) cudaGraphExecDestroy(x), x = nullptr;
            key.clear(), seen.clear();
        }
        ~KGraph() { reset(); }
    } kg[2];
    int kgraph = 2, kg_levels = 16;
    std::array<bool, 2> kg_off{};
    int ecap = 0;
    int atm_stream = 0;
    DBuf<double> kd;
    DBuf<unsigned char> ws;
    struct Tab {
        std::vector<int> zs, z;
        std::vector<double> pkey, ekey;
        int nid = -1, nws = 0, nd = 0, ng = 0;
        double alpha = 0, rcut2 = 0;
        DBuf<int> nref, ngw, sp;
        DBuf<double> refcn, refq, zeff, eta, r4r2, rcov, en, chi, eeta, rad, kcnchi, c6, ws, dt, G, gf, id;
        DBuf<float4> pc, pt;
    } tab;
    DBuf<int> cst;
    int repeats = 0;
    int exchange = -1, nccl_rank = 0, nccl_size = 0;
    void* nccl = nullptr;
    std::string xinfo = "callbacks (no cudad4_exchange_setup)";
    BSt* bst() const { return (BSt*)(cst.p + 16); }
    unsigned char *pin = nullptr, *xpin = nullptr;
    size_t npin = 0, nxpin = 0;
    cudaEvent_t evA = nullptr, evB = nullptr, evI = nullptr, evO = nullptr, evX = nullptr, evP = nullptr;
    static unsigned char* grow_pinned(unsigned char*& p, size_t& n, size_t b)
    {
        if (b > n) {
            if (p) cudaFreeHost(p);
            p = nullptr, n = 0;
            CK(cudaMallocHost(&p, b + b / 4));
            n = b + b / 4;
        }
        return p;
    }
    unsigned char* stage(size_t b) { return grow_pinned(pin, npin, b); }
    unsigned char* xstage(size_t b) { return grow_pinned(xpin, nxpin, b); }
    std::vector<int> zh, th;
    std::vector<double> ch;
    DBuf<int> zc, tc;
    DBuf<double> cc;
    bool inread = true;
    std::vector<int> okey, ord, inv;
    DBuf<int> ordd, invd;
    void tag_order(int N, const int* tag)
    {
        if (tag && okey.size() == (size_t)N && std::equal(tag, tag + N, okey.begin())) return;
        okey.clear(), ord.clear(), inv.clear();
        if (!tag || std::adjacent_find(tag, tag + N, std::greater_equal<int>()) == tag + N) return;
        okey.assign(tag, tag + N), ord.resize(N), inv.resize(N);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return tag[a] < tag[b]; });
        for (int k = 0; k < N; ++k) inv[ord[k]] = k;
        ordd.keepa(ord, sB), invd.keepa(inv, sB);
    }

    int dev = 0;
    void forget()
    {
        cudaStreamSynchronize(sA), cudaStreamSynchronize(sB);
        cudaGetLastError();
        z_prev.clear(), t_prev.clear(), hist.ord.clear(), okey.clear(), inread = true;
        cpl.key.clear(), a2.key.clear(), sai.kept = 0, cl.N = -1, sop.key.clear();
        tab.zs.clear(), tab.z.clear(), tab.pkey.clear(), tab.ekey.clear(), tab.nid = -1;
    }

    CudaD4()
    {
        CK(cudaGetDevice(&dev));
        int lo, hi;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&sA, cudaStreamNonBlocking, lo));
        CK(cudaStreamCreateWithPriority(&sB, cudaStreamNonBlocking, hi));
        CKS(cusolverDnCreate(&sol));
        CKS(cusolverDnSetStream(sol, sB));
        CKS(cublasCreate(&blas));
        CKS(cublasSetStream(blas, sB));
        ws.keep(32 << 20);
        CKS(cublasSetWorkspace(blas, ws.p, ws.n));
        for (cudaEvent_t* e : {&evA, &evB, &evI, &evO, &evX, &evP}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        cst.keep(16 + sizeof(BSt) / 4);
        CK(cudaFuncSetAttribute(k_atm<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, ATM_SMEM));
        CK(cudaFuncSetAttribute(k_atm<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, ATM_SMEM));
        CK(cudaFuncSetAttribute(k_atm<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, ATM_SMEM));
    }
    ~CudaD4()
    {
#ifdef CUDAD4_NCCL
        if (nccl) ncclCommDestroy((ncclComm_t)nccl);
#endif
        if (pin) cudaFreeHost(pin);
        if (xpin) cudaFreeHost(xpin);
        for (cudaEvent_t e : {evA, evB, evI, evO, evX, evP})
            if (e) cudaEventDestroy(e);
        if (blas) cublasDestroy(blas);
        if (sol) cusolverDnDestroy(sol);
        if (sA) cudaStreamDestroy(sA);
        if (sB) cudaStreamDestroy(sB);
    }
    struct DevIn {
        const int *Z, *tag;
        const double *x, *cell;
        bool chk;
    };
    void compute(int N, const int* Z, const double* x, const double* cell, const int* pbc, const int* tag, const Comm& cm, double* E,
                 double* F, double* vir, double* qo, cudaStream_t dev = nullptr, bool dout = false, const DevIn* di = nullptr);
    int attempt(int N, const int* Z, const double* x, const double* cell, const int* pbc, const int* tag, const Comm& cm, double* E,
                double* F, double* vir, double* qo, cudaStream_t dev, bool dout, bool host_loop, bool probe, const DevIn* di);
    void compute_batch(int B, const int* nat, const int* Z, const double* x, const double* cell, const int* pbc, const double* charge, double* E,
                       double* F, double* vir, double* q, cudaStream_t ds = nullptr, bool dout = false);
};
