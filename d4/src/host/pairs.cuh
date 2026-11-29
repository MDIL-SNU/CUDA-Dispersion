
void Call::pair_lists()
{
#if defined(CUDAD4_PAIR_DIAG) || defined(CUDAD4_ATM_DIAG)
    cp = false;
#else
    cp = h.pair_prec == 1;
#endif
    h30 = cp ? HGrid{} : make_grid(hostx().data(), N, per, L, cut.cn), h60 = cp ? HGrid{} : make_grid(hostx().data(), N, per, L, cut.d2);
    G30.reset(new DGrid(h30)), G60.reset(new DGrid(h60));
    for (double& w : h.work) w = 0;
    h.work[0] = G30->cand, h.work[1] = G60->cand;
    if (cp && per && h.ewald == 2 && h.solver == 2 && h.eeq_op == 1) {
        double rmax = 0;
        for (int s = 0; s < ns; ++s) rmax = std::max(rmax, h_rad[s]);
        cp_rce = h.split_krc / std::min(h.split_alpha, 1.0 / std::sqrt(2.0 * rmax * rmax));
    }
    if (cp) {
        auto& cpl = h.cpl;
#if CUDART_VERSION >= 12040
        const double* xh = x.empty() && !probe ? nullptr : hostx().data();
#else
        const double* xh = hostx().data();
#endif
        cpl.rcn = cut.cn, cpl.rc2 = cut.d2;
        cpl.update(N, xh, d_x.p, sp.data(), d_sp.p, per, L, cp_rce, cm.rank, cm.size, h.reuse, !same, h.cl, cl_built, sB, probe, bs);
        cpb = cpl.last == 2 && !cpl.cap, cpc = cpl.cond;
        cpn = cpl.nslot(), cpnc = cpl.nc;
        cpacc.alloc(5 * (size_t)cpn + 24 * (size_t)cpnc);
        CK(cudaMemsetAsync(cpacc.p + 5 * (size_t)cpn, 0, 24 * (size_t)cpnc * 8, sB));
        h.work[0] = (double)cpl.d30.ntile / N, h.work[1] = (double)cpl.d60.ntile / N;
    }
}

template <class B>
void Call::cp_run(const B& body, const cpd4::Lists::DL& d, int g)
{
    CK(cudaMemsetAsync(cpacc.p, 0, 5 * (size_t)cpn * 8, sB));
    unsigned long long* gp = cpacc.p + 5 * (size_t)cpn + 8 * (size_t)cpnc * std::max(g, 0);
    cpair::launch(body, h.cpl.view(d, cpacc.p, gp), d.lb, d.le, sB);
    CK(cudaGetLastError());
    cm.sum_dev(cpacc.p, 5 * (size_t)cpn, sB);
    if (g >= 0) cm.sum_dev(gp, 8 * (size_t)cpnc, sB);
}

void Call::cp_out(int na, int os, int off, double* out)
{
    cpd4::k_out<<<(cpn + 127) / 128, 128, 0, sB>>>(cpn, na, h.cpl.slot.p, cpacc.p, cpd4::S56, os, off, out);
}

void Call::cp_glob()
{
    std::vector<unsigned long long> hv(24 * (size_t)cpnc);
    CK(cudaMemcpyAsync(hv.data(), cpacc.p + 5 * (size_t)cpn, hv.size() * 8, cudaMemcpyDeviceToHost, sB));
    CK(cudaStreamSynchronize(sB));
    auto ch = [&](int g, int c) {
        __int128 t = 0;
        for (int k = 0; k < cpnc; ++k) t += (long long)hv[((size_t)g * 8 + c) * cpnc + k];
        return (double)t / cpd4::S56;
    };
    const int m[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
    cpE = ch(0, 0) + ch(0, 1);
    for (int k = 0; k < 9; ++k) cpS[k] = ch(0, 2 + m[k]) + ch(1, m[k]) + ch(2, m[k]);
}

void Call::cn_pass()
{
    cnbuf.alloc(2 * N), cn.alloc(N), xr.alloc(N), dxdcn.alloc(N);
    if (h.pair_prec) {
        auto shifts = [&](const HGrid& h, DBuf<float>& t) {
            int sm = 0;
            if (per)
                for (size_t k = 0; k < h.off.size(); ++k) sm = std::max(sm, (std::abs(h.off[k]) + h.g.nb[k % 3] - 1) / h.g.nb[k % 3]);
            const int n = 2 * sm + 1;
            std::vector<float> ts(6 * (size_t)n * n * n);
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < n; ++b)
                    for (int c = 0; c < n; ++c) {
                        const int sv[3] = {a - sm, b - sm, c - sm};
                        float* o = ts.data() + 6 * ((a * n + b) * n + c);
                        for (int d = 0; d < 3; ++d) {
                            const double T = sv[0] * L[d] + sv[1] * L[3 + d] + sv[2] * L[6 + d];
                            o[d] = (float)T, o[3 + d] = (float)(T - (double)o[d]);
                        }
                    }
            t.upa(ts, sB);
            return sm;
        };
        std::vector<float4> pc((size_t)ns * ns), pt((size_t)ns * ns);
        for (int s = 0; s < ns; ++s)
            for (int t = 0; t < ns; ++t) {
                const double rc = h_rcov[s] + h_rcov[t], de = std::fabs(h_en[s] - h_en[t]) + K5;
                pc[s * ns + t] = make_float4((float)(KCN / rc), (float)(K4 * std::exp(-de * de / K6)), (float)(KCN / (SQRTPI * rc)), 0.f);
                const double rrij = 3 * h_r4r2[s] * h_r4r2[t], r0 = D.a1 * std::sqrt(rrij) + D.a2, r02 = r0 * r0, r04 = r02 * r02;
                pt[s * ns + t] = make_float4((float)(r04 * r02), (float)(r04 * r04), (float)(D.s8 * rrij), (float)D.s6);
            }
        std::vector<double> key(zs.begin(), zs.end());
        key.insert(key.end(), {D.s6, D.s8, D.a1, D.a2});
        if (h.tab.pkey != key) h.tab.pkey = key, h.tab.pc.keepa(pc, sB), h.tab.pt.keepa(pt, sB);
        p_pc.alias(h.tab.pc), p_pt.alias(h.tab.pt);
        if (!cp) {
            px_h.alloc(N), px_l.alloc(N);
            k_px<<<(N + 127) / 128, 128, 0, sB>>>(N, d_x.p, d_sp.p, px_h.p, px_l.p);
            P30 = PairX{px_h.p, px_l.p, nullptr, shifts(h30, p_t30), p_pc.p, p_pt.p};
            P60 = PairX{px_h.p, px_l.p, nullptr, shifts(h60, p_t60), p_pc.p, p_pt.p};
            P30.ts = p_t30.p, P60.ts = p_t60.p;
        }
    }
    if (cp) {
        cp_run(cpd4::CN{S, p_pc.p, ns, d_sp.p, cut}, h.cpl.d30);
        cp_out(2, 2, 0, cnbuf.p);
    } else if (no && h.pair_prec) launch32(k_cn32<true>, k_cn32<false>, *G30, P30.smax, 0, sB, no, ob, d_x.p, d_sp.p, G30->dev, S, cut, P30, cnbuf.p);
    else if (no) k_cn<<<no, BT, G30->smem(), sB>>>(ob, d_x.p, d_sp.p, G30->dev, S, cut, cnbuf.p);
    CK(cudaGetLastError());
    if (!cp) cm.gather_dev(cnbuf.p, 2, sB);
    k_cn_post<<<(N + 127) / 128, 128, 0, sB>>>(N, d_sp.p, S, cnbuf.p, cn.p, xr.p, dxdcn.p);
    CK(cudaGetLastError());
    CK(cudaEventRecord(h.evB, sB));
}

void Call::two_body()
{
    gw.alloc(N * NR), v.alloc((size_t)N * ns * NR), vd.alloc((size_t)N * ns * NR), vq.alloc((size_t)N * ns * NR), two.alloc(15 * (size_t)N);
    k_weights<<<(N + 127) / 128, 128, 0, sB>>>(N, d_sp.p, S, cn.p, d_q.p, gw.p, v.p, vd.p, vq.p);
    if (cp) {
        DBuf<float> w32(8 * (size_t)N), vv32(24 * (size_t)N * ns);
        cpd4::k_two_pack<<<(N + 127) / 128, 128, 0, sB>>>(N, ns, gw.p, v.p, vd.p, vq.p, w32.p, vv32.p);
        cp_run(cpd4::Two{S, D, ns, d_sp.p, p_pt.p, (const float4*)vv32.p, (const float4*)w32.p, gw.p, v.p, vd.p, vq.p, cut}, h.cpl.d60, 0);
        two.zero(sB);
        cp_out(5, 15, 1, two.p);
    } else if (no && h.pair_prec) {
        gw32.alloc(8 * (size_t)N);
        k_w32<<<(8 * N + 127) / 128, 128, 0, sB>>>(N, gw.p, gw32.p);
        launch32(k_two32<true>, k_two32<false>, *G60, P60.smax, 3 * ns * NR, sB, no, ob, d_x.p, d_sp.p, S, cut, D, G60->dev, P60, gw.p, v.p, vd.p, vq.p,
                 (const float4*)gw32.p, two.p);
    } else if (no) k_two<<<no, BT, G60->smem(), sB>>>(ob, d_x.p, d_sp.p, S, cut, D, G60->dev, gw.p, v.p, vd.p, vq.p, two.p);
    CK(cudaGetLastError());
    if (dv) {
        if (!cp) cm.gather_dev(two.p, 15, sB);
        return;
    }
    h_two = two.down(sB);
    std::vector<double> own2(2 * (size_t)no);
    for (int i = ob; i < oe; ++i) own2[2 * (i - ob)] = h_two[15 * i + 5], own2[2 * (i - ob) + 1] = h_two[15 * i + 4];
    qd = cm.gather(own2.data(), 2);
    dEdq.resize(N);
    for (int i = 0; i < N; ++i) dEdq[i] = qd[2 * i];
}

void Call::cn_gradient()
{
    if (dv) {
        CK(cudaEventRecord(h.evA, sA));
        CK(cudaStreamWaitEvent(sB, h.evA, 0));
        cm.sum_dev(atm_acc.p, atm_acc.n, sB);
        CK(cudaMemcpyAsync(h.cst.p + 12, atm_acc.p + 4 * (size_t)N + 10, 8, cudaMemcpyDeviceToDevice, sB));
        cng.alloc(12 * (size_t)N), d_dedcn.alloc(N), d_cq.alloc(N), dc32.alloc(N);
        k_dedcn<<<(N + 127) / 128, 128, 0, sB>>>(N, two.p, atm_acc.p, d_lam.p, dxdcn.p, d_dedcn.p, d_cq.p, dc32.p);
        if (cp) {
            cp_run(cpd4::CNGrad{S, ns, d_sp.p, p_pc.p, (const float2*)dc32.p, d_dedcn.p, d_cq.p, cut}, h.cpl.d30, 2);
            cng.zero(sB);
            cp_out(3, 12, 0, cng.p);
        } else if (h.pair_prec)
            launch32(k_cngrad32<true>, k_cngrad32<false>, *G30, P30.smax, 0, sB, no, ob, d_x.p, d_sp.p, S, cut, G30->dev, P30, d_dedcn.p, d_cq.p,
                     (const float2*)dc32.p, cng.p);
        else k_cngrad<<<no, BT, G30->smem(), sB>>>(ob, d_x.p, d_sp.p, S, cut, G30->dev, d_dedcn.p, d_cq.p, cng.p);
        CK(cudaGetLastError());
        return;
    }
    CK(cudaDeviceSynchronize());
    auto acc_u = atm_acc.down();
    acc.assign(acc_u.begin(), acc_u.end());
    cm.sum(acc.data(), (int)acc.size());
    const auto h_dxdcn = dxdcn.down();
    dedcn.resize(N), cq.resize(N);
    for (int i = 0; i < N; ++i) dedcn[i] = qd[2 * i + 1] + fl(3 * (size_t)N + i), cq[i] = lam[i] * h_dxdcn[i];
    cng.alloc(12 * (size_t)N);
    d_dedcn.up(dedcn), d_cq.up(cq);
    if (cp) {
        std::vector<float2> hv(N);
        for (int i = 0; i < N; ++i) hv[i] = make_float2((float)dedcn[i], (float)cq[i]);
        dc32.up(hv, sB);
        cp_run(cpd4::CNGrad{S, ns, d_sp.p, p_pc.p, (const float2*)dc32.p, d_dedcn.p, d_cq.p, cut}, h.cpl.d30, 2);
        cng.zero(sB);
        cp_out(3, 12, 0, cng.p);
    } else if (no && h.pair_prec) {
        std::vector<float2> hv(N);
        for (int i = 0; i < N; ++i) hv[i] = make_float2((float)dedcn[i], (float)cq[i]);
        dc32.up(hv, sB);
        launch32(k_cngrad32<true>, k_cngrad32<false>, *G30, P30.smax, 0, sB, no, ob, d_x.p, d_sp.p, S, cut, G30->dev, P30, d_dedcn.p, d_cq.p,
                 (const float2*)dc32.p, cng.p);
    } else if (no) k_cngrad<<<no, BT, G30->smem(), sB>>>(ob, d_x.p, d_sp.p, S, cut, G30->dev, d_dedcn.p, d_cq.p, cng.p);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    h_eqf = eqf.down(), h_cng = cng.down(), h_rs = rsig.down(), h_rg = rgrad.down();
    h.ntri = atm2_on ? -1.0 : (double)acc[4 * (size_t)N + 10];
}
