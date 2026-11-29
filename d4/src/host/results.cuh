
void Call::diagnostics()
{
#ifdef CUDAD4_PAIR_DIAG
    if (cm.size == 1) {
        DBuf<double> o2(13 * (size_t)N), oc(3 * (size_t)N), og(9 * (size_t)N), bd;
        k_two_diag<<<N, BT, G60->smem(), sB>>>(0, d_x.p, d_sp.p, S, D, G60->dev, gw.p, v.p, vd.p, vq.p, o2.p);
        k_cn_diag<<<N, BT, G30->smem(), sB>>>(0, d_x.p, d_sp.p, G30->dev, S, oc.p);
        const auto h2 = o2.down(sB), hc = oc.down(sB);
        std::vector<double> b(N);
        for (int i = 0; i < N; ++i) b[i] = h2[13 * i + 4];
        bd.up(b, sB);
        k_cng_diag<<<N, BT, G30->smem(), sB>>>(0, d_x.p, d_sp.p, S, G30->dev, d_dedcn.p, d_cq.p, bd.p, og.p);
        CK(cudaGetLastError());
        const auto hg = og.down(sB);
        h.pdiag.assign(20 + 3 * (size_t)N, 0.0);
        double* o = h.pdiag.data();
        const int sym[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
        for (int i = 0; i < N; ++i) {
            const double* t = h2.data() + 13 * i;
            const double ecn = std::fabs(dedcn[i]) * hc[3 * i] + std::fabs(cq[i]) * hc[3 * i + 1];
            o[0] += t[0] + ecn, o[1] += t[0], o[2] += ecn;
            for (int k = 0; k < 9; ++k) o[3 + k] += t[6 + sym[k]] + hg[9 * i + 3 + sym[k]];
            o[12] = std::max(o[12], t[5]), o[13] = std::max(o[13], hc[3 * i]), o[14] = std::max(o[14], hc[3 * i + 1]);
            o[15] = std::max(o[15], t[4]);
            o[16] += std::floor(t[12]), o[17] += std::round((t[12] - std::floor(t[12])) * 1e6);
            o[18] += std::floor(hc[3 * i + 2]), o[19] += std::round((hc[3 * i + 2] - std::floor(hc[3 * i + 2])) * 1e6);
            for (int k = 0; k < 3; ++k) o[20 + 3 * i + k] = t[1 + k] + hg[9 * i + k];
        }
    }
#endif
#ifdef CUDAD4_ATM_DIAG
    if (cm.size == 1) {
        DBuf<double> cnb(2 * (size_t)N);
        std::vector<double> cnh[2];
        for (int md = 0; md < 2; ++md) {
            k_cngrad_abs<<<N, BT, G30->smem(), sB>>>(0, d_x.p, d_sp.p, S, G30->dev, dgcb.p + md * (size_t)N, cnb.p);
            CK(cudaGetLastError());
            cnh[md] = cnb.down(sB);
        }
        DiagG g;
        CK(cudaMemcpy(&g, dgG.p, sizeof g, cudaMemcpyDeviceToHost));
        const auto fbh = dgfb.down(), cbh = dgcb.down();
        auto ub = [](unsigned long long b) { double d; std::memcpy(&d, &b, 8); return d; };
        h.diag.assign(dg::NSCAL + 6 * (size_t)N, 0.0);
        double* o = h.diag.data();
        o[0] = (double)g.n, o[1] = g.sS, o[2] = g.sA, o[3] = g.sE, o[4] = h.work[2];
        for (int v = 0; v < dg::NV; ++v) {
            for (int k = 0; k < 3; ++k) o[dg::O_V + 3 * v + k] = g.ve[v][k];
            o[dg::O_VMAX + v] = ub(g.vmax[v]);
        }
        for (int md = 0; md < 2; ++md) {
            double* m = o + dg::O_MODE + 8 * md;
            double cv = 0;
            for (int i = 0; i < N; ++i) cv += cnh[md][2 * i + 1];
            m[0] = g.bE[md], m[1] = ub(g.bEmax[md]), m[2] = (double)g.viol[md][0], m[3] = (double)g.viol[md][1];
            m[4] = g.virb[md], m[5] = g.accE[md], m[6] = ub(g.eGmax[md]), m[7] = cv;
        }
        for (int hh = 0; hh < 4; ++hh) {
            o[dg::O_HZ + hh] = (double)g.hz[hh];
            for (int sg = 0; sg < 2; ++sg)
                for (int b = 0; b < dg::HB; ++b) o[dg::O_H + (2 * hh + sg) * dg::HB + b] = (double)g.h[hh][sg][b];
        }
        for (int b = 0; b < dg::NRHO; ++b) {
            o[dg::O_RHO + b] = (double)g.rn[b], o[dg::O_RHO + dg::NRHO + b] = g.rS[b];
            for (int hh = 0; hh < 4; ++hh)
                o[dg::O_RHO + (2 + hh) * dg::NRHO + b] = g.re[hh][b], o[dg::O_RHO + (6 + hh) * dg::NRHO + b] = ub(g.rmax[hh][b]);
        }
        o[dg::O_SPLIT] = g.bsp[0], o[dg::O_SPLIT + 1] = g.bsp[1];
        double* pa = o + dg::NSCAL;
        for (int md = 0; md < 2; ++md)
            for (int i = 0; i < N; ++i) {
                pa[md * (size_t)N + i] = fbh[md * (size_t)N + i];
                pa[(2 + md) * (size_t)N + i] = cnh[md][2 * i];
                pa[(4 + md) * (size_t)N + i] = cbh[md * (size_t)N + i];
            }
    }
#endif
}

void Call::outputs(double* Eo, double* Fo, double* vir, double* qo)
{
    std::vector<double> own10(10 * (size_t)no);
    for (int i = ob; i < oe; ++i) {
        double* o = own10.data() + 10 * (size_t)(i - ob);
        o[0] = h_two[15 * i];
        for (int k = 0; k < 9; ++k) o[1 + k] = h_two[15 * i + 6 + k] + h_eqf[12 * i + 3 + k] + h_cng[12 * i + 3 + k];
    }
    const auto all10 = cm.gather(own10.data(), 10);
    if (cp) cp_glob();
    double E = fe(0) + elag + cpE, sig[9];
    for (int k = 0; k < 9; ++k) sig[k] = fe(1 + k) + h_rs[k] + cpS[k];
    for (int i = 0; i < N; ++i) {
        E += all10[10 * (size_t)i];
        for (int k = 0; k < 9; ++k) sig[k] += all10[10 * (size_t)i + 1 + k];
    }
    if (!std::isfinite(std::accumulate(sig, sig + 9, E))) throw std::runtime_error("energy or virial not finite");
    if (Eo) *Eo = E * HARTREE;
    const auto& inv = h.inv;
    std::vector<double> f3(3 * (size_t)no);
    if (Fo || !inv.empty())
        for (int i = ob; i < oe; ++i)
            for (int d = 0; d < 3; ++d) {
                const double g = h_two[15 * i + 1 + d] + h_eqf[12 * i + d] + h_rg[3 * i + d] + h_cng[12 * i + d] + fl(3 * (size_t)i + d);
                f3[3 * (i - ob) + d] = -g * HARTREE / BOHR;
            }
    if (!inv.empty()) {
        const auto fa = cm.gather(f3.data(), 3);
        for (int i = ob; i < oe; ++i)
            for (int d = 0; d < 3; ++d) f3[3 * (i - ob) + d] = fa[3 * (size_t)inv[i] + d];
    }
    if (Fo) std::copy(f3.begin(), f3.end(), Fo);
    if (vir)
        for (int k = 0; k < 9; ++k) vir[k] = -sig[k] * HARTREE;
    if (qo)
        for (int i = 0; i < N; ++i) qo[i] = q[inv.empty() ? i : inv[i]];
    if (h.solver == 2) {
        hist_push();
        h.sai.last = h.it_q + h.it_l, h.sai.best = std::min(h.sai.best, h.sai.last);
    }
    h.work[5] = napp[0], h.work[6] = napp[1], h.work[7] = h.sai.builds;
}

void Call::hist_push()
{
    auto& hs = h.hist;
    fresh = !same || hs.ord.empty();
    hset = fresh ? 1 - hcur0 : hs.cur, hslot = fresh ? 0 : hs.free_slot();
    hs.q[hset].keep(5 * (size_t)N), hs.l[hset].keep(5 * (size_t)N);
    CK(cudaMemcpyAsync(hs.q[hset].p + (size_t)hslot * N, d_q.p, N * 8, cudaMemcpyDeviceToDevice, sB));
    CK(cudaMemcpyAsync(hs.l[hset].p + (size_t)hslot * N, d_lam.p, N * 8, cudaMemcpyDeviceToDevice, sB));
    if (!dv) hist_keep();
}

void Call::hist_keep()
{
    auto& hs = h.hist;
    if (fresh) hs.ord.clear(), hs.cur = hset, hs.n = N;
    hs.ord.push_back(hslot);
    if (hs.ord.size() > 4) hs.ord.erase(hs.ord.begin());
}

int Call::outputs_dev(double* Eo, double* Fo, double* vir, double* qo, cudaStream_t ds, bool dout)
{
    DBuf<double> o;
    if (!dout) o.alloc(10 + 4 * (size_t)N);
    const int* inv = h.inv.empty() ? nullptr : h.invd.p;
    if (cm.size > 1) {
        cm.gather_dev(eqf.p, 12, sB);
        if (!cp) cm.gather_dev(cng.p, 12, sB);
        if (inv) cm.gather_dev(rgrad.p, 3, sB);
    }
    double *E = dout ? Eo : o.p, *V = dout ? vir : o.p + 1, *F = dout ? Fo : o.p + 10, *Q = dout ? qo : o.p + 10 + 3 * (size_t)N;
    if (E || V)
        k_out_sum<<<1, KO_T, 0, sB>>>(N, cpnc, cp ? cpacc.p + 5 * (size_t)cpn : nullptr, atm_acc.p, (int)((atm_acc.n - 4 * (size_t)N - 11) / 10),
                                      d_sc.p, rsig.p, two.p, eqf.p, cng.p, E, V, &bs->nf);
    if (F) {
        const int fb = dout ? ob : 0, fn = dout ? no : N;
        k_out_f<<<(unsigned)((3 * (size_t)fn + 127) / 128), 128, 0, sB>>>(fb, fn, inv, two.p, eqf.p, rgrad.p, cng.p, atm_acc.p, F);
    }
    if (Q && inv) k_remap<<<(N + 127) / 128, 128, 0, sB>>>(N, inv, d_q.p, Q);
    else if (Q) CK(cudaMemcpyAsync(Q, d_q.p, N * 8, cudaMemcpyDeviceToDevice, sB));
    CK(cudaGetLastError());
    hist_push();
    cm.max_dev(&bs->over, sB);
    const size_t no = dout ? 0 : (10 + 4 * (size_t)N) * 8, ns = 64 + sizeof(BSt);
    unsigned char* pin = h.stage(ns + no);
    CK(cudaMemcpyAsync(pin, h.cst.p, ns, cudaMemcpyDeviceToHost, sB));
    if (no) CK(cudaMemcpyAsync(pin + ns, o.p, no, cudaMemcpyDeviceToHost, sB));
    if (dout) {
        CK(cudaEventRecord(h.evO, sB));
        CK(cudaStreamWaitEvent(ds, h.evO, 0));
    }
    CK(cudaStreamSynchronize(sB));
    const int* st = (const int*)pin;
    BSt b;
    std::memcpy(&b, pin + 64, sizeof b);
    if (b.over) return 2;
    if (b.ecp) throw std::runtime_error("cluster pairs: cell much smaller than the cutoff");
    if (b.ea2) throw std::runtime_error("atm2: cell much smaller than the ATM cutoff");
    for (int w = 0; w < 2; ++w)
        if (kg[w] && st[6 * w + 3] == 5) {
            h.cg_off = h.sai.builds;
            return 3;
        }
    for (int w = 0; w < 2; ++w)
        if (kg[w] && st[6 * w + 3] == 3) return 1;
    for (int w = 0; w < 2; ++w)
        if (kg[w]) {
            const std::string ks = use_cg ? "EEQ CG" : "EEQ GMRES";
            if (st[6 * w + 3] == 1) throw std::runtime_error(ks + ": no convergence in 300 iterations");
            if (st[6 * w + 3] == 2) throw std::runtime_error("EEQ refinement: no convergence in 30 steps");
            if (st[6 * w + 3] == 4) throw std::runtime_error(ks + ": non-finite residual");
            (w ? h.it_l : h.it_q) = st[6 * w + 2], napp[0] += st[6 * w + 4], napp[1] += st[6 * w + 5];
        }
    if (b.nf) throw std::runtime_error("energy or virial not finite");
    unsigned long long nt;
    std::memcpy(&nt, st + 12, 8);
    h.ntri = atm2_on ? -1.0 : (double)nt;
    if (no) {
        const double* r = (const double*)(pin + ns);
        if (Eo) *Eo = r[0];
        if (vir) std::copy(r + 1, r + 10, vir);
        if (Fo) std::copy(r + 10 + 3 * (size_t)ob, r + 10 + 3 * (size_t)oe, Fo);
        if (qo) std::copy(r + 10 + 3 * (size_t)N, r + 10 + 4 * (size_t)N, qo);
    }
    if (cpc) h.cpl.settle(b);
    else if (cpb) h.cpl.counts(b);
    if (cpc || cpb) h.work[0] = (double)h.cpl.d30.ntile / N, h.work[1] = (double)h.cpl.d60.ntile / N;
    auto& a2 = h.a2;
    if (a2c) a2.settle(b);
    else if (a2b) a2.nitems = (int)b.a2[5], a2.nm = (int)b.a2[2], a2.nall = (int)b.a2[4], a2.ntrip = (double)b.a2[1];
    if (a2c || a2b) h.a2b.ntrip = (long)a2.ntrip, h.work[2] = a2.ntrip;
    hist_keep();
    h.sai.last = h.it_q + h.it_l, h.sai.best = std::min(h.sai.best, h.sai.last);
    h.work[5] = napp[0], h.work[6] = napp[1], h.work[7] = h.sai.builds;
    return 0;
}
