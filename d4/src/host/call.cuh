struct Call {
    CudaD4& h;
    const Comm& cm;
    const int N;
    const int *Z, *pbc, *tag;
    const double *xin, *cell;
    const double* dxin = nullptr;
    const Damp D;
    const cudaStream_t sA, sB;
    const cusolverDnHandle_t sol;
    const cublasHandle_t blas;
    const Pme& P;

    bool per = false, same = false;
    int ob = 0, oe = 0, no = 0, ns = 0;
    std::vector<int> zs, zvec, tvec, sp;
    std::vector<int> h_nref, h_ngw;
    std::vector<double> h_refcn, h_refq, h_zeff, h_eta, h_r4r2, h_rcov, h_en, h_chi, h_eeta, h_rad, h_kcnchi, h_c6;
    DBuf<int> d_nref, d_ngw, d_sp;
    DBuf<double> d_refcn, d_refq, d_zeff, d_eta, d_r4r2, d_rcov, d_en, d_chi, d_eeta, d_rad, d_kcnchi, d_c6;
    Spec S{};
    Cut cut{};
    double L[9] = {0}, vol = 0;
    std::vector<double> x;
    DBuf<double> d_x;
    bool cp = false, cl_built = false;
    HGrid h30, h60;
    std::unique_ptr<DGrid> G30, G60;
    double cp_rce = 0, cpE = 0, cpS[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    DBuf<unsigned long long> cpacc;
    int cpn = 0, cpnc = 0;
    bool split = false;
    DBuf<double> d_ws, d_dt, d_G, d_gf;
    Ew Ewp{};
    DBuf<double> cnbuf, cn, xr, dxdcn;
    DBuf<float4> px_h, px_l, p_pc, p_pt;
    DBuf<float> p_t30, p_t60, gw32;
    PairX P30{}, P60{};
    bool atm_on = false, atm2_on = false, atm_pre = false;
    DBuf<double> gw0, v0, vd0;
    DBuf<unsigned long long> atm_acc;
    DBuf<int> d_slot;
    DBuf<AtmItem> d_items;
#ifdef CUDAD4_ATM_DIAG
    DBuf<DiagG> dgG;
    DBuf<double> dgfb, dgcb;
#endif
    DBuf<double> Cs, Sn;
    std::vector<double> q, lam, t_vec;
    double st = 0, sigM1 = 0, elag = 0, s_alpha = 0, gtol = 0;
    DBuf<double> A;
    DBuf<int> info;
    const int maxit = 300;
    DBuf<double> V, zb, wb, hb, rp, M1, ones;
    int e_cap = 1, napp[2] = {0, 0};
    bool cpe = false;
    std::unique_ptr<DGrid> Grc;
    DBuf<int> e_cnt, e_max, e_j, s_kb;
    DBuf<double> e_v, e_w, e_d, s_w, s_dw, s_dg, s_sc, s_gr, s_rec;
    DBuf<float> e_v32, s_gr32, s_rec32;
    DBuf<double2> s_sp;
    DBuf<float2> s_sp32;
    DBuf<double> t_phi, t_w;
    DBuf<float> t_phi32;
    DBuf<double> rres, dxb, d_q, d_lam, resq, d_b;
    bool dv = false, host_loop = false, kg[2] = {false, false}, sig = false, probe = true, cpb = false, a2b = false, cpc = false, a2c = false;
    BSt* bs = nullptr;
    DBuf<double> d_sc;
    DBuf<double> gw, v, vd, vq, two;
    std::vector<double> h_two, qd, dEdq;
    DBuf<double> eqf, rsum, rgrad, rsig;
    std::vector<long long> acc;
    std::vector<double> dedcn, cq, h_eqf, h_cng, h_rs, h_rg;
    DBuf<double> d_dedcn, d_cq, cng;
    DBuf<float2> dc32;

    Call(CudaD4& h_, int N_, const int* Z_, const double* xin_, const double* cell_, const int* pbc_, const int* tag_,
         const Comm& cm_)
        : h(h_), cm(cm_), N(N_), Z(Z_), pbc(pbc_), tag(tag_), xin(xin_), cell(cell_), D(h_.D), sA(h_.atm_stream ? h_.sB : h_.sA), sB(h_.sB),
          sol(h_.sol), blas(h_.blas), P(h_.sop.P)
    {
        cut = cut_of(h.rc_cn, h.rc_cnq, h.rc_2, h.rc_3);
    }

    bool xcopy = false;
    const std::vector<double>& hostx()
    {
        if (x.empty()) {
            if (!xcopy) xcopy_start();
            const cudaError_t e = cudaEventQuery(h.evX);
            if (e == cudaErrorNotReady) CK(cudaEventSynchronize(h.evX));
            else CK(e);
            x.assign((const double*)h.xpin, (const double*)h.xpin + 3 * (size_t)N);
        }
        return x;
    }
    void xcopy_start()
    {
        unsigned char* p = h.xstage(24 * (size_t)N);
        CK(cudaMemcpyAsync(p, d_x.p, 24 * (size_t)N, cudaMemcpyDeviceToHost, sB));
        CK(cudaEventRecord(h.evX, sB));
        xcopy = true;
    }
    bool sai_keep(bool split, std::vector<double>& key) const;
    void atoms();
    void species();
    void geometry();
    void pair_lists();
    void ewald_setup();
    void cn_pass();
    void atm_pass();
    void eeq_setup();
    void charges();
    void two_body();
    void adjoint();
    void eeq_forces();
    void cn_gradient();
    void diagnostics();
    void outputs(double* Eo, double* Fo, double* vir, double* qo);
    int outputs_dev(double* Eo, double* Fo, double* vir, double* qo, cudaStream_t ds, bool dout);
    void hist_push();
    void hist_keep();
    int hcur0 = 0, hset = 0, hslot = 0;
    bool fresh = false;

    template <class B>
    void cp_run(const B& body, const cpd4::Lists::DL& d, int g = -1);
    void cp_out(int na, int os, int off, double* out);
    void cp_glob();
    void start(DBuf<double>& x, bool adj);
    double dot(const double* a, const double* c);
    void axpy(double a, const double* xx, double* yy);
    void proj(double* v);
    double nrm2(const double* v);
    void pme_fwd(const double* p, bool f32, double* gr, double2* sp);
    void applyA(const double* p, double* y, bool f32 = false);
    void applyM(const double* r, double* z);
    void applyB(const double* r, double* z);
    void krylov(const double* rhs, double* xk, int& iters, bool f32 = false, bool x0 = false, double rtol = 0);
    bool pcg(const double* rhs, double* xk, int& iters, bool f32, bool x0, double rtol);
    void gmres(const double* rhs, double* xk, int& iters, bool f32, bool x0, double rtol);
    struct CgBreakdown : std::runtime_error {
        CgBreakdown() : std::runtime_error("EEQ CG: breakdown") {}
    };
    void sai_build();
    bool use_cg = false;
    double e_rc = 0;
    bool solve(const double* rhs, double* xk, int& iters, bool res);
    bool solve_any(int w, const double* rhs, double* xk, int& iters, bool res);
#if CUDART_VERSION >= 12040
    bool solve_graph(int w, const double* rhs, double* xk);
    bool capt = false;
#endif
    double fl(size_t k) const { return (double)acc[k] / (k < 4 * (size_t)N ? FX : FXE); }
    double fe(int k) const
    {
        __int128 t = acc[4 * (size_t)N + k];
        for (size_t c = 4 * (size_t)N + 11 + k; c < acc.size(); c += 10) t += acc[c];
        return (double)t / FXE;
    }
};
