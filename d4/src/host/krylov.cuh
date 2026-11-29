
void Call::start(DBuf<double>& x, bool adj)
{
    const auto& hs = h.hist;
    const int n = std::min((int)hs.ord.size(), h.extrap + 1), nb = (N + 127) / 128;
    if (!n) k_fill<<<nb, 128, 0, sB>>>(N, adj ? 0.0 : h.charge / N, x.p);
    else {
        HistP hp{};
        for (int k = 0; k < n; ++k) hp.s[k] = adj ? hs.ls((int)hs.ord.size() - 1 - k) : hs.qs((int)hs.ord.size() - 1 - k);
        k_predict<<<nb, 128, 0, sB>>>(N, n, hp, x.p);
        k_shift_sum<<<1, 1, 0, sB>>>(N, adj, h.charge, x.p, d_sc.p + 1);
        k_shift<<<nb, 128, 0, sB>>>(N, adj, d_sc.p + 1, x.p);
    }
    CK(cudaGetLastError());
}

double Call::dot(const double* a, const double* c)
{
    double s;
    CKS(cublasDdot(blas, N, a, 1, c, 1, &s));
    return s;
}

void Call::axpy(double a, const double* xx, double* yy) { CKS(cublasDaxpy(blas, N, &a, xx, 1, yy, 1)); }

void Call::proj(double* v)
{
    if (split) k_proj<<<1, 1024, 0, sB>>>(N, v);
    else axpy(-dot(ones.p, v) / N, ones.p, v);
}

double Call::nrm2(const double* v)
{
    double s;
    if (split) return std::sqrt(dot(v, v));
    CKS(cublasDnrm2(blas, N, v, 1, &s));
    return s;
}

void Call::applyM(const double* r, double* z)
{
    k_sai_apply<<<(unsigned)(((size_t)N * 32 + 127) / 128), 128, 0, sB>>>(N, h.sai.nJmax, h.sai.J.p, h.sai.M.p, r, z);
    CK(cudaGetLastError());
}

void Call::applyB(const double* r, double* z)
{
    applyM(r, z);
    axpy(-dot(ones.p, z) / sigM1, M1.p, z);
}

void Call::krylov(const double* rhs, double* xk, int& iters, bool f32, bool x0, double rtol)
{
    if (!use_cg) return gmres(rhs, xk, iters, f32, x0, rtol);
    if (pcg(rhs, xk, iters, f32, x0, rtol)) return;
    h.cg_off = h.sai.builds;
    throw CgBreakdown();
}

void Call::gmres(const double* rhs, double* xk, int& iters, bool f32, bool x0, double rtol)
{
    if (rtol <= 0) rtol = gtol;
    CK(cudaMemcpyAsync(V.p, rhs, N * 8, cudaMemcpyDeviceToDevice, sB));
    if (!x0) {
        applyA(xk, wb.p, f32);
        axpy(-1.0, wb.p, V.p);
    }
    proj(V.p);
    CK(cudaMemcpyAsync(wb.p, rhs, N * 8, cudaMemcpyDeviceToDevice, sB));
    const double fl = x0 ? 0.0 : 1e-12 * nrm2(wb.p);
    proj(wb.p);
    const double bn = nrm2(wb.p), beta = nrm2(V.p), rb = std::max(rtol * bn, fl);
    std::vector<std::vector<double>> H;
    std::vector<double> cs, sn, g(1, beta);
    iters = 0;
    if (beta > 0) {
        const double ib = 1.0 / beta;
        CKS(cublasDscal(blas, N, &ib, V.p, 1));
    }
    const double one = 1, mone = -1, zero = 0;
    int k = 0;
    for (; k < maxit; ++k) {
        if (std::fabs(g[k]) <= rb || !std::isfinite(g[k])) break;
        double* w = V.p + (size_t)(k + 1) * N;
        applyB(V.p + (size_t)k * N, zb.p);
        applyA(zb.p, w, f32);
        proj(w);
        std::vector<double> hk(k + 2, 0.0), hh(k + 1);
        for (int pass = 0; pass < 2; ++pass) {
            CKS(cublasDgemv(blas, CUBLAS_OP_T, N, k + 1, &one, V.p, N, w, 1, &zero, hb.p, 1));
            CK(cudaMemcpyAsync(hh.data(), hb.p, (k + 1) * 8, cudaMemcpyDeviceToHost, sB));
            CK(cudaStreamSynchronize(sB));
            CKS(cublasDgemv(blas, CUBLAS_OP_N, N, k + 1, &mone, V.p, N, hb.p, 1, &one, w, 1));
            for (int j = 0; j <= k; ++j) hk[j] += hh[j];
        }
        hk[k + 1] = nrm2(w);
        if (hk[k + 1] > 0) {
            const double ih = 1.0 / hk[k + 1];
            CKS(cublasDscal(blas, N, &ih, w, 1));
        }
        for (int j = 0; j < k; ++j) {
            const double t = std::fma(cs[j], hk[j], sn[j] * hk[j + 1]);
            hk[j + 1] = std::fma(-sn[j], hk[j], cs[j] * hk[j + 1]);
            hk[j] = t;
        }
        const double den = hypot_glibc(hk[k], hk[k + 1]);
        cs.push_back(hk[k] / den), sn.push_back(hk[k + 1] / den);
        hk[k] = den, hk[k + 1] = 0.0;
        g.push_back(-sn[k] * g[k]);
        g[k] = cs[k] * g[k];
        H.push_back(hk);
        iters = k + 1;
    }
    if (!std::isfinite(g[k])) throw std::runtime_error("EEQ GMRES: non-finite residual");
    if (std::fabs(g[k]) > rb) throw std::runtime_error("EEQ GMRES: no convergence in 300 iterations");
    if (!k) return;
    std::vector<double> y(k, 0.0);
    for (int i = k - 1; i >= 0; --i) {
        double s = g[i];
        for (int j = i + 1; j < k; ++j) s = std::fma(-H[j][i], y[j], s);
        y[i] = s / H[i][i];
    }
    h2d(hb.p, y.data(), k * 8, sB);
    CKS(cublasDgemv(blas, CUBLAS_OP_N, N, k, &one, V.p, N, hb.p, 1, &zero, wb.p, 1));
    applyB(wb.p, zb.p);
    axpy(1.0, zb.p, xk);
    CK(cudaStreamSynchronize(sB));
}

bool Call::pcg(const double* rhs, double* xk, int& iters, bool f32, bool x0, double rtol)
{
    if (rtol <= 0) rtol = gtol;
    double *r = V.p, *z = V.p + N, *p = V.p + 2 * (size_t)N, *w = V.p + 3 * (size_t)N;
    CK(cudaMemcpyAsync(r, rhs, N * 8, cudaMemcpyDeviceToDevice, sB));
    if (!x0) {
        applyA(xk, wb.p, f32);
        axpy(-1.0, wb.p, r);
    }
    proj(r);
    CK(cudaMemcpyAsync(wb.p, rhs, N * 8, cudaMemcpyDeviceToDevice, sB));
    const double fl = x0 ? 0.0 : 1e-12 * nrm2(wb.p);
    proj(wb.p);
    const double bn = nrm2(wb.p), rb = std::max(rtol * bn, fl);
    double rn = nrm2(r), rz = 0;
    iters = 0;
    if (!std::isfinite(rn)) throw std::runtime_error("EEQ CG: non-finite residual");
    CK(cudaMemsetAsync(p, 0, N * 8, sB));
    for (int k = 0; !(rn <= rb); ++k) {
        if (k == maxit) throw std::runtime_error("EEQ CG: no convergence in 300 iterations");
        applyB(r, z);
        const double rz2 = dot(r, z), be = k ? rz2 / rz : 0.0;
        rz = rz2;
        CKS(cublasDscal(blas, N, &be, p, 1));
        axpy(1.0, z, p);
        applyA(p, w, f32);
        proj(w);
        const double pw = dot(p, w);
        if (!std::isfinite(pw) || !std::isfinite(rz)) throw std::runtime_error("EEQ CG: non-finite residual");
        if (h.cg_break || pw <= 0 || rz <= 0) return false;
        const double al = rz / pw;
        axpy(al, p, xk);
        axpy(-al, w, r);
        iters = k + 1;
        rn = nrm2(r);
        if (!std::isfinite(rn)) throw std::runtime_error("EEQ CG: non-finite residual");
    }
    CK(cudaStreamSynchronize(sB));
    return true;
}

bool Call::solve(const double* rhs, double* xk, int& iters, bool res)
{
    if (!(split && h.eeq_fp32)) {
        krylov(rhs, xk, iters);
        return false;
    }
    CK(cudaMemcpyAsync(wb.p, rhs, N * 8, cudaMemcpyDeviceToDevice, sB));
    const double fl = 1e-12 * nrm2(wb.p);
    proj(wb.p);
    const double bn = nrm2(wb.p);
    iters = 0;
    for (int o = 0;; ++o) {
        applyA(xk, wb.p);
        CK(cudaMemcpyAsync(rres.p, rhs, N * 8, cudaMemcpyDeviceToDevice, sB));
        axpy(-1.0, wb.p, rres.p);
        proj(rres.p);
        const double nr = nrm2(rres.p);
        if (nr <= std::max(gtol * bn, fl)) break;
        if (o == 30) throw std::runtime_error("EEQ refinement: no convergence in 30 steps");
        CK(cudaMemsetAsync(dxb.p, 0, N * 8, sB));
        int it;
        krylov(rres.p, dxb.p, it, true, true, std::max(0.3 * gtol * bn / nr, 1e-4));
        iters += it;
        axpy(1.0, dxb.p, xk);
    }
    return res;
}

namespace {
struct CollectiveGraphError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
}

#if CUDART_VERSION >= 12040
bool Call::solve_graph(int w, const double* rhs, double* xk)
{
    const bool collective = cm.size > 1;
    const bool ref = split && h.eeq_fp32, sq = split, f32 = ref;
    const int nl = std::min(maxit, h.kg_levels);
    h.kd.keep((sizeof(KS) + 7) / 8);
    KS* s = (KS*)h.kd.p;
    std::vector<unsigned char> key;
    auto add = [&](const auto& v) {
        const unsigned char* p = (const unsigned char*)&v;
        key.insert(key.end(), p, p + sizeof v);
    };
    for (const void* p : {(const void*)rhs, (const void*)xk, (const void*)V.p, (const void*)zb.p, (const void*)wb.p, (const void*)hb.p,
                          (const void*)rres.p, (const void*)dxb.p, (const void*)M1.p, (const void*)ones.p, (const void*)rp.p, (const void*)s,
                          (const void*)h.sai.J.p, (const void*)h.sai.M.p,
                          (const void*)e_cnt.p, (const void*)e_j.p, (const void*)e_v.p, (const void*)e_v32.p, (const void*)s_kb.p, (const void*)s_w.p,
                          (const void*)s_dg.p, (const void*)s_sc.p, (const void*)s_gr.p, (const void*)s_sp.p, (const void*)s_rec.p, (const void*)s_gr32.p,
                          (const void*)s_sp32.p, (const void*)s_rec32.p, (const void*)h.sop.acc.p, (const void*)h.sop.infl.p,
                          (const void*)h.sop.infl32.p, (const void*)Cs.p, (const void*)Sn.p, (const void*)d_x.p, (const void*)d_sp.p})
        add(p);
    for (const void* p : {(const void*)S.nref, (const void*)S.ngw, (const void*)S.refcn, (const void*)S.refq, (const void*)S.zeff, (const void*)S.eta,
                          (const void*)S.r4r2, (const void*)S.rcov, (const void*)S.en, (const void*)S.chi, (const void*)S.eeta, (const void*)S.rad,
                          (const void*)S.kcnchi, (const void*)S.refc6, (const void*)Ewp.ws, (const void*)Ewp.dt, (const void*)Ewp.G, (const void*)Ewp.gfac})
        add(p);
    for (int v : {N, ob, oe, cm.size, S.ns, h.sai.nJmax, (int)use_cg, h.cg_break, e_cap, (int)split, h.eeq_fp32, nl, Ewp.mode, Ewp.nws,
                  Ewp.nd, Ewp.ng, (int)h.sop.d2z, (int)h.sop.z2d, (int)h.sop.r2c, (int)h.sop.c2r})
        add(v);
    for (double v : {gtol, Ewp.alpha, Ewp.rcut2}) add(v);
    add(P), add(h.sop.nr), add(h.sop.nc), add(h.sop.gen);
    for (double v : h.sop.key) add(v);
    auto& G = h.kg[w];
    const bool changed = G.key != key;
    long long readiness[] = {h.kgraph == 2 && changed && G.seen != key, changed || !G.x};
    // All NCCL ranks must capture or replay together.
    if (collective) cm.sum(readiness, 2);
    if (readiness[0]) {
        G.seen = key;
        return false;
    }
    if (readiness[1]) {
        if (G.x) cudaGraphExecDestroy(G.x), G.x = nullptr;
        G.key.clear();
        cudaGraph_t g;
        CK(cudaGraphCreate(&g, 0));
        struct Scope {
            Call& c;
            cudaGraph_t g;
            cudaGraphExec_t x = nullptr;
            ~Scope()
            {
                if (x) cudaGraphExecDestroy(x);
                cudaGraphDestroy(g), cublasSetPointerMode(c.blas, CUBLAS_POINTER_MODE_HOST), c.capt = false;
            }
        } scope{*this, g};
        CKS(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_DEVICE));
        capt = true;
        std::vector<cudaGraphConditionalHandle> hg(nl), hf(nl + 1);
        for (int j = 0; j <= nl; ++j) {
            if (j < nl) CK(cudaGraphConditionalHandleCreate(&hg[j], g, 0, 0));
            if (j > 0 && !use_cg) CK(cudaGraphConditionalHandleCreate(&hf[j], g, 0, 0));
        }
        auto dnrm = [&](const double* v, double* r) {
            if (sq) CKS(cublasDdot(blas, N, v, 1, v, 1, r));
            else CKS(cublasDnrm2(blas, N, v, 1, r));
        };
        auto dproj = [&](double* v) {
            if (split) k_proj<<<1, 1024, 0, sB>>>(N, v);
            else {
                CKS(cublasDdot(blas, N, ones.p, 1, v, 1, &s->dP));
                k_kproj<<<1, 1, 0, sB>>>(s, N);
                CKS(cublasDaxpy(blas, N, &s->ap, ones.p, 1, v, 1));
            }
        };
        auto dapplyB = [&](const double* r, double* z) {
            applyM(r, z);
            CKS(cublasDdot(blas, N, ones.p, 1, z, 1, &s->dB));
            k_kb<<<1, 1, 0, sB>>>(s);
            CKS(cublasDaxpy(blas, N, &s->a, M1.p, 1, z, 1));
        };
        auto gm = [&](cudaGraph_t gr, const std::vector<cudaGraphNode_t>& dep, const double* b, double* x, bool x0) {
            auto d = kg_capture(sB, gr, dep, [&] {
                CK(cudaMemcpyAsync(V.p, b, N * 8, cudaMemcpyDeviceToDevice, sB));
                if (!x0) {
                    applyA(x, wb.p, f32);
                    CKS(cublasDaxpy(blas, N, &s->mone, wb.p, 1, V.p, 1));
                }
                dproj(V.p);
                CK(cudaMemcpyAsync(wb.p, b, N * 8, cudaMemcpyDeviceToDevice, sB));
                if (!x0) dnrm(wb.p, &s->nb);
                dproj(wb.p);
                dnrm(wb.p, &s->d0);
                dnrm(V.p, &s->d1);
                k_kinit<<<1, 1, 0, sB>>>(s, sq, x0, x0 ? 0.0 : gtol, hg[0]);
                CKS(cublasDscal(blas, N, &s->ib, V.p, 1));
            });
            std::function<std::vector<cudaGraphNode_t>(cudaGraph_t, const std::vector<cudaGraphNode_t>&, int)> level =
                [&](cudaGraph_t lg, const std::vector<cudaGraphNode_t>& ld, int j) {
                    std::vector<cudaGraphNode_t> out;
                    cudaGraphNode_t nd;
                    if (j > 0) {
                        kg_capture(sB, kg_cond(lg, ld, hf[j], cudaGraphCondTypeIf, nd), {}, [&] {
                            k_kback<<<1, 1, 0, sB>>>(s, j, hb.p);
                            CKS(cublasDgemv(blas, CUBLAS_OP_N, N, j, &s->one, V.p, N, hb.p, 1, &s->zero, wb.p, 1));
                            dapplyB(wb.p, zb.p);
                            CKS(cublasDaxpy(blas, N, &s->one, zb.p, 1, x, 1));
                        });
                        out.push_back(nd);
                    }
                    if (j < nl) {
                        const cudaGraph_t bg = kg_cond(lg, ld, hg[j], cudaGraphCondTypeIf, nd);
                        auto bd = kg_capture(sB, bg, {}, [&] {
                            double* wv = V.p + (size_t)(j + 1) * N;
                            dapplyB(V.p + (size_t)j * N, zb.p);
                            applyA(zb.p, wv, f32);
                            dproj(wv);
                            for (int pass = 0; pass < 2; ++pass) {
                                double* hp = hb.p + (size_t)pass * (maxit + 1);
                                CKS(cublasDgemv(blas, CUBLAS_OP_T, N, j + 1, &s->one, V.p, N, wv, 1, &s->zero, hp, 1));
                                CKS(cublasDgemv(blas, CUBLAS_OP_N, N, j + 1, &s->mone, V.p, N, hp, 1, &s->one, wv, 1));
                            }
                            dnrm(wv, &s->d1);
                            k_kstep<<<1, 1, 0, sB>>>(s, j, sq, f32, nl, hb.p, hb.p + maxit + 1, hf[j + 1], hg[std::min(j + 1, nl - 1)]);
                            CKS(cublasDscal(blas, N, &s->ib, wv, 1));
                        });
                        level(bg, bd, j + 1);
                        out.push_back(nd);
                    }
                    return out;
                };
            return level(gr, d, 0);
        };
        auto cgg = [&](cudaGraph_t gr, const std::vector<cudaGraphNode_t>& dep, const double* b, double* x, bool x0) {
            double *r = V.p, *z = V.p + N, *p = V.p + 2 * (size_t)N, *wv = V.p + 3 * (size_t)N;
            auto d = kg_capture(sB, gr, dep, [&] {
                CK(cudaMemcpyAsync(r, b, N * 8, cudaMemcpyDeviceToDevice, sB));
                if (!x0) {
                    applyA(x, wb.p, f32);
                    CKS(cublasDaxpy(blas, N, &s->mone, wb.p, 1, r, 1));
                }
                dproj(r);
                CK(cudaMemcpyAsync(wb.p, b, N * 8, cudaMemcpyDeviceToDevice, sB));
                if (!x0) dnrm(wb.p, &s->nb);
                dproj(wb.p);
                dnrm(wb.p, &s->d0);
                dnrm(r, &s->d1);
                CK(cudaMemsetAsync(p, 0, N * 8, sB));
                k_cinit<<<1, 1, 0, sB>>>(s, sq, x0, x0 ? 0.0 : gtol, hg[0]);
            });
            std::function<std::vector<cudaGraphNode_t>(cudaGraph_t, const std::vector<cudaGraphNode_t>&, int)> level =
                [&](cudaGraph_t lg, const std::vector<cudaGraphNode_t>& ld, int j) {
                    std::vector<cudaGraphNode_t> out;
                    cudaGraphNode_t nd;
                    if (j < nl) {
                        const cudaGraph_t bg = kg_cond(lg, ld, hg[j], cudaGraphCondTypeIf, nd);
                        auto bd = kg_capture(sB, bg, {}, [&] {
                            dapplyB(r, z);
                            CKS(cublasDdot(blas, N, r, 1, z, 1, &s->rz2));
                            k_cb<<<1, 1, 0, sB>>>(s, j);
                            CKS(cublasDscal(blas, N, &s->be, p, 1));
                            CKS(cublasDaxpy(blas, N, &s->one, z, 1, p, 1));
                            applyA(p, wv, f32);
                            dproj(wv);
                            CKS(cublasDdot(blas, N, p, 1, wv, 1, &s->pw));
                            k_ca<<<1, 1, 0, sB>>>(s, h.cg_break);
                            CKS(cublasDaxpy(blas, N, &s->al, p, 1, x, 1));
                            CKS(cublasDaxpy(blas, N, &s->mal, wv, 1, r, 1));
                            dnrm(r, &s->d1);
                            k_ct<<<1, 1, 0, sB>>>(s, j, sq, f32, nl, hg[std::min(j + 1, nl - 1)]);
                        });
                        level(bg, bd, j + 1);
                        out.push_back(nd);
                    }
                    return out;
                };
            return level(gr, d, 0);
        };
        auto run = [&](cudaGraph_t gr, const std::vector<cudaGraphNode_t>& dep, const double* b, double* x, bool x0) {
            return use_cg ? cgg(gr, dep, b, x, x0) : gm(gr, dep, b, x, x0);
        };
        if (ref) {
            auto d = kg_capture(sB, g, {}, [&] {
                CK(cudaMemcpyAsync(wb.p, rhs, N * 8, cudaMemcpyDeviceToDevice, sB));
                dnrm(wb.p, &s->nb);
                dproj(wb.p);
                dnrm(wb.p, &s->d0);
                k_kpre<<<1, 1, 0, sB>>>(s, 1);
            });
            cudaGraphConditionalHandle ho, hi;
            CK(cudaGraphConditionalHandleCreate(&ho, g, 1, cudaGraphCondAssignDefault));
            CK(cudaGraphConditionalHandleCreate(&hi, g, 0, 0));
            cudaGraphNode_t nw, ni;
            const cudaGraph_t bw = kg_cond(g, d, ho, cudaGraphCondTypeWhile, nw);
            auto dw = kg_capture(sB, bw, {}, [&] {
                applyA(xk, wb.p);
                CK(cudaMemcpyAsync(rres.p, rhs, N * 8, cudaMemcpyDeviceToDevice, sB));
                CKS(cublasDaxpy(blas, N, &s->mone, wb.p, 1, rres.p, 1));
                dproj(rres.p);
                dnrm(rres.p, &s->d0);
                k_kref<<<1, 1, 0, sB>>>(s, gtol, ho, hi);
            });
            const cudaGraph_t bi = kg_cond(bw, dw, hi, cudaGraphCondTypeIf, ni);
            auto di = kg_capture(sB, bi, {}, [&] { CK(cudaMemsetAsync(dxb.p, 0, N * 8, sB)); });
            kg_capture(sB, bi, run(bi, di, rres.p, dxb.p, true), [&] {
                k_kiter<<<1, 1, 0, sB>>>(s);
                CKS(cublasDaxpy(blas, N, &s->one, dxb.p, 1, xk, 1));
            });
        } else {
            auto d = kg_capture(sB, g, {}, [&] { k_kpre<<<1, 1, 0, sB>>>(s, 0); });
            kg_capture(sB, g, run(g, d, rhs, xk, false), [&] { k_kiter<<<1, 1, 0, sB>>>(s); });
        }
        const cudaError_t status = cudaGraphInstantiate(&scope.x, g, 0);
        const bool rejected = status == cudaErrorInvalidValue;
        const bool failed = status != cudaSuccess && !rejected;
        if (rejected) cudaGetLastError();
        long long outcomes[] = {rejected, failed};
        if (collective) cm.sum(outcomes, 2);
        if (outcomes[1]) {
            const char* reason = failed ? cudaGetErrorString(status) : "failed on another rank";
            const auto message = std::string("cudaGraphInstantiate: ") + reason;
            if (collective) throw CollectiveGraphError(message);
            throw std::runtime_error(message);
        }
        if (outcomes[0]) {
            h.kg_off[collective] = true;
            if (h.debug) {
                const char* reason = rejected ? cudaGetErrorString(status) : "rejected on another rank";
                std::fprintf(stderr, "cudad4: solve graph not instantiated (%s), host loop\n", reason);
            }
            return false;
        }
        G.key = std::move(key);
        G.x = scope.x;
        scope.x = nullptr;
    }
    CKS(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_DEVICE));
    const cublasStatus_t e = cublasDdot(blas, N, ones.p, 1, M1.p, 1, &s->sigM1);
    CKS(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST));
    CKS(e);
    CK(cudaGraphLaunch(G.x, sB));
    CK(cudaMemcpyAsync(h.cst.p + 6 * w, &s->o, 6 * sizeof(int), cudaMemcpyDeviceToDevice, sB));
    return true;
}
#endif

bool Call::solve_any(int w, const double* rhs, double* xk, int& iters, bool res)
{
#if CUDART_VERSION >= 12040
    if (dv && (cm.size == 1 || cm.dev == 2) && h.kgraph && !h.kg_off[cm.size > 1] && !host_loop && solve_graph(w, rhs, xk)) {
        kg[w] = true;
        return res && split && h.eeq_fp32;
    }
#endif
    if (!sig) sigM1 = dot(ones.p, M1.p), sig = true;
    return solve(rhs, xk, iters, res);
}

bool Call::sai_keep(bool sp, std::vector<double>& key) const
{
    const auto& sai = h.sai;
    key.assign(L, L + 9);
    key.insert(key.end(), {(double)N, (double)sp});
    return same && sp && sai.kept && sai.key == key && sai.z == zvec && sai.age < 100 && sai.last <= sai.best + 2;
}

void Call::charges()
{
    d_q.alloc(N), d_lam.alloc(N), d_sc.alloc(2);
    d_sc.zero(sB);
    if (h.solver != 2) {
        A.alloc((size_t)N * N);
        const long ntri_l = (long)N * (N + 1) / 2;
        k_amat<<<(unsigned)((ntri_l + 127) / 128), 128, 0, sB>>>(N, d_x.p, d_sp.p, S, Ewp, A.p);
        if (Ewp.ng) k_amat_rec<<<(unsigned)((ntri_l + 127) / 128), 128, 0, sB>>>(N, Ewp, Cs.p, Sn.p, A.p);
        CK(cudaGetLastError());
        std::vector<double> h_x = xr.down(sB), s_vec;
        {
            int lw = 0;
            DBuf<double> work;
            CKS(cusolverDnDpotrf_bufferSize(sol, CUBLAS_FILL_MODE_LOWER, N, A.p, N, &lw));
            work.alloc(std::max(lw, 1));
            CKS(cusolverDnDpotrf(sol, CUBLAS_FILL_MODE_LOWER, N, A.p, N, work.p, lw, info.p));
            if (info.down(sB)[0] != 0) throw std::runtime_error("EEQ matrix not positive definite");
            std::vector<double> rhs(2 * N);
            std::copy(h_x.begin(), h_x.end(), rhs.begin());
            std::fill(rhs.begin() + N, rhs.end(), 1.0);
            DBuf<double> B;
            B.up(rhs, sB);
            CKS(cusolverDnDpotrs(sol, CUBLAS_FILL_MODE_LOWER, N, 2, A.p, N, B.p, N, info.p));
            auto hv = B.down(sB);
            s_vec.assign(hv.begin(), hv.begin() + N);
            t_vec.assign(hv.begin() + N, hv.end());
            h.it_q = 0;
        }
        double ss = 0;
        for (int i = 0; i < N; ++i) ss += s_vec[i], st += t_vec[i];
        const double c = (ss - h.charge) / st;
        for (int i = 0; i < N; ++i) q[i] = std::fma(-t_vec[i], c, s_vec[i]);
        d_q.up(q, sB);
    } else {
        auto& sai = h.sai;
        std::vector<double> key;
        if (!sai_keep(split, key)) {
            const auto tr0 = std::chrono::steady_clock::now();
            sai.kept = split, sai.key = key, sai.z = zvec, sai.best = 1 << 30, sai.age = 0, ++sai.builds;
            sai_build();
            sai.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        }
        ++sai.age;
        use_cg = sai.builds != h.cg_off;
        h.work[3] = !use_cg, h.work[4] = sai.nJmax;
        V.alloc((size_t)N * (use_cg ? 4 : maxit + 1)), zb.alloc(N), wb.alloc(N), hb.alloc(2 * (maxit + 1)), rp.alloc(2 * (size_t)std::max(Ewp.ng, 1));
        M1.alloc(N);
        if (split && h.eeq_fp32) rres.alloc(N), dxb.alloc(N);
        ones.alloc(N);
        k_fill<<<(N + 127) / 128, 128, 0, sB>>>(N, 1.0, ones.p);
        applyM(ones.p, M1.p);
        start(d_q, false);
        if (solve_any(0, xr.p, d_q.p, h.it_q, true)) {
            resq.alloc(N);
            CK(cudaMemcpyAsync(resq.p, rres.p, N * 8, cudaMemcpyDeviceToDevice, sB));
        }
        if (!dv) q = d_q.down(sB);
    }
}

void Call::adjoint()
{
    if (h.solver != 2) {
        DBuf<double> B;
        B.up(dEdq, sB);
        CKS(cusolverDnDpotrs(sol, CUBLAS_FILL_MODE_LOWER, N, 1, A.p, N, B.p, N, info.p));
        const std::vector<double> mu = B.down(sB);
        h.it_l = 0;
        double sm = 0;
        for (int i = 0; i < N; ++i) sm += mu[i];
        const double c = sm / st;
        for (int i = 0; i < N; ++i) lam[i] = std::fma(-t_vec[i], c, mu[i]);
        d_lam.up(lam, sB);
    } else {
        start(d_lam, true);
        if (dv) {
            d_b.alloc(N);
            k_col<<<(N + 127) / 128, 128, 0, sB>>>(N, two.p, 5, d_b.p);
        } else d_b.up(dEdq, sB);
        solve_any(1, d_b.p, d_lam.p, h.it_l, false);
        if (!dv) lam = d_lam.down(sB);
        auto lterm = [&](const double* r) {
            if (!dv) {
                elag = dot(d_lam.p, r);
                return;
            }
            CKS(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_DEVICE));
            const cublasStatus_t e = cublasDdot(blas, N, d_lam.p, 1, r, 1, d_sc.p);
            CKS(cublasSetPointerMode(blas, CUBLAS_POINTER_MODE_HOST));
            CKS(e);
        };
        if (h.lagrangian && resq.n) lterm(resq.p);
        else if (h.lagrangian) {
            applyA(d_q.p, wb.p);
            CK(cudaMemcpyAsync(zb.p, xr.p, N * 8, cudaMemcpyDeviceToDevice, sB));
            axpy(-1.0, wb.p, zb.p);
            proj(zb.p);
            lterm(zb.p);
        }
    }
}

void Call::sai_build()
{
    const double rr = gb::SAI_RR / BOHR;
    const int* cnt = e_cnt.p;
    const int* ej = e_j.p;
    const double* ed = e_d.p;
    int cap = e_cap;
    DBuf<int> rcnt, rmax, rj;
    DBuf<double> rd;
    if (!split || e_rc < rr) {
        const DGrid G(make_grid(hostx().data(), N, per, L, rr));
        rcnt.alloc(std::max(no, 1)), rmax.alloc(1);
        rmax.zero(sB);
        if (no) gb::k_sai_rows<false><<<no, BT, G.smem(), sB>>>(ob, d_x.p, G.dev, rr * rr, 0, rcnt.p, rmax.p, nullptr, nullptr);
        CK(cudaGetLastError());
        cap = std::max(1, rmax.down(sB)[0]);
        rj.alloc((size_t)std::max(no, 1) * cap), rd.alloc(3 * (size_t)std::max(no, 1) * cap);
        if (no) gb::k_sai_rows<true><<<no, BT, G.smem(), sB>>>(ob, d_x.p, G.dev, rr * rr, cap, rcnt.p, rmax.p, rj.p, rd.p);
        CK(cudaGetLastError());
        cnt = rcnt.p, ej = rj.p, ed = rd.p;
    }
    h.saib.build(cm, N, no, cap, cnt, ej, ed, d_sp.p, S, sol, blas, sB, h.sai.J, h.sai.M);
    h.sai.nJmax = h.saib.nJmax;
}
