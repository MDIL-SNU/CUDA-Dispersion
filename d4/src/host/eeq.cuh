
void Call::eeq_setup()
{
    if (atm_pre) CK(cudaStreamWaitEvent(sB, h.evP, 0));
    if (Ewp.ng) {
        Cs.alloc((size_t)N * Ewp.ng), Sn.alloc((size_t)N * Ewp.ng);
        k_sf<<<(unsigned)(((long)N * Ewp.ng + 127) / 128), 128, 0, sB>>>(N, d_x.p, Ewp, Cs.p, Sn.p);
    }
    q.resize(N), lam.resize(N);
    info.alloc(1);
    s_alpha = h.split_alpha;
    cpe = cp && split;
    if (split) {
        auto& cpl = h.cpl;
        double rmax = 0;
        for (int s = 0; s < ns; ++s) rmax = std::max(rmax, h_rad[s]);
        const double rc = h.split_krc / std::min(s_alpha, 1.0 / std::sqrt(2.0 * rmax * rmax));
        e_rc = rc;
        if (cpe) {
            const size_t nt = std::max<long>(1, cpl.drc.ntile);
            t_phi.alloc(nt), t_w.alloc(nt), t_phi32.alloc(nt);
            t_phi.zero(sB), t_w.zero(sB), t_phi32.zero(sB);
            const float hi = (float)(rc * rc) * (1.f + cpair::GB);
            cpair::launch(cpd4::EeqSetup{S, d_sp.p, s_alpha, rc * rc, hi, t_phi.p, t_w.p, t_phi32.p}, cpl.view(cpl.drc, nullptr, nullptr),
                          cpl.drc.lb, cpl.drc.le, sB);
            if (cpl.cap > h.ecap) h.ecap = cpl.cap + cpl.cap / 4;
            e_cap = std::max(h.ecap, 1);
            if (!cpl.cap) cpd4::k_row_chk<<<1, 1, 0, sB>>>(e_cap, bs);
            const size_t ne = (size_t)std::max(no, 1) * e_cap;
            e_cnt.alloc(std::max(no, 1)), e_j.alloc(ne), e_v.alloc(ne), e_w.alloc(ne), e_d.alloc(3 * ne), e_v32.alloc(ne);
            if (no)
                cpd4::k_rows<<<(unsigned)((no * 32 + 127) / 128), 128, 0, sB>>>(ob, oe, e_cap, cpl.aslot.p, cpl.slot.p, cpl.drc.ent.p, cpl.drc.T.p,
                                                                          cpl.ibeg.p, cpl.jbeg.p, cpl.jent.p, t_phi.p, t_phi32.p, t_w.p, cpl.x.p, e_cnt.p, e_j.p,
                                                                          e_v.p, e_w.p, e_d.p, e_v32.p);
            CK(cudaGetLastError());
        } else {
        Grc.reset(new DGrid(make_grid(hostx().data(), N, per, L, rc)));
        e_cnt.alloc(std::max(no, 1)), e_max.alloc(1);
        e_max.zero(sB);
        if (no) k_ell<false><<<no, BT, Grc->smem(), sB>>>(ob, d_x.p, d_sp.p, S, Grc->dev, s_alpha, rc * rc, 0, e_cnt.p, e_max.p, nullptr, nullptr,
                                                          nullptr, nullptr, nullptr);
        CK(cudaGetLastError());
        e_cap = std::max(1, e_max.down(sB)[0]);
        const size_t ne = (size_t)std::max(no, 1) * e_cap;
        e_j.alloc(ne), e_v.alloc(ne), e_w.alloc(ne), e_d.alloc(3 * ne), e_v32.alloc(ne);
        if (no) k_ell<true><<<no, BT, Grc->smem(), sB>>>(ob, d_x.p, d_sp.p, S, Grc->dev, s_alpha, rc * rc, e_cap, e_cnt.p, e_max.p, e_j.p, e_v.p,
                                                         e_w.p, e_d.p, e_v32.p);
        }
        h.sop.setup(L, s_alpha, h.pme_ah, h.pme_order, sB);
        s_kb.alloc(3 * (size_t)N), s_w.alloc(3 * (size_t)N * P.p), s_dw.alloc(3 * (size_t)N * P.p), s_dg.alloc(N), s_sc.alloc(1);
        s_gr.alloc(h.sop.nr), s_sp.alloc(h.sop.nc), s_rec.alloc(N);
        if (h.eeq_fp32) s_gr32.alloc(h.sop.nr), s_sp32.alloc(h.sop.nc), s_rec32.alloc(N);
        k_pme_spl<<<(3 * N + 127) / 128, 128, 0, sB>>>(N, d_x.p, P, s_kb.p, s_w.p, s_dw.p);
        k_split_diag<<<(N + 127) / 128, 128, 0, sB>>>(N, d_sp.p, S, s_alpha, s_dg.p);
        CK(cudaGetLastError());
    }
    gtol = h.tol > 0 ? h.tol : 1e-6;
}

void Call::pme_fwd(const double* p, bool f32, double* gr, double2* sp)
{
    auto& sop = h.sop;
    k_pme_scale<<<1, BT, 0, sB>>>(N, p, s_sc.p);
    k_pme_spread<<<(unsigned)((N * P.p * P.p + 127) / 128), 128, 0, sB>>>(N, P, s_kb.p, s_w.p, p, s_sc.p, sop.acc.p);
    const unsigned gb = (unsigned)((sop.nr + 255) / 256);
    if (f32) {
        k_pme_fix<float><<<gb, 256, 0, sB>>>(sop.nr, sop.acc.p, s_sc.p, s_gr32.p);
        CKS(cufftExecR2C(sop.r2c, s_gr32.p, (cufftComplex*)s_sp32.p));
    } else {
        k_pme_fix<double><<<gb, 256, 0, sB>>>(sop.nr, sop.acc.p, s_sc.p, gr);
        CKS(cufftExecD2Z(sop.d2z, gr, (cufftDoubleComplex*)sp));
    }
}

void Call::applyA(const double* p, double* y, bool f32)
{
    auto& sop = h.sop;
    if (split) {
#if CUDART_VERSION >= 12040
        if (!capt)
#endif
            ++napp[f32];
        pme_fwd(p, f32, s_gr.p, s_sp.p);
        const unsigned cb = (unsigned)((sop.nc + 255) / 256), wb_ = (unsigned)((no * 32 + 127) / 128);
        if (f32) {
            k_pme_mul<<<cb, 256, 0, sB>>>(sop.nc, s_sp32.p, sop.infl32.p);
            CKS(cufftExecC2R(sop.c2r, (cufftComplex*)s_sp32.p, s_gr32.p));
            if (no) k_pme_gather<float><<<wb_, 128, 0, sB>>>(ob, oe, P, s_kb.p, s_w.p, s_gr32.p, s_rec32.p);
            if (no) k_ell_mv<float><<<wb_, 128, 0, sB>>>(ob, no, e_cap, e_cnt.p, e_j.p, e_v32.p, s_dg.p, s_rec32.p, p, y);
        } else {
            k_pme_mul<<<cb, 256, 0, sB>>>(sop.nc, s_sp.p, sop.infl.p);
            CKS(cufftExecZ2D(sop.z2d, (cufftDoubleComplex*)s_sp.p, s_gr.p));
            if (no) k_pme_gather<double><<<wb_, 128, 0, sB>>>(ob, oe, P, s_kb.p, s_w.p, s_gr.p, s_rec.p);
            if (no) k_ell_mv<double><<<wb_, 128, 0, sB>>>(ob, no, e_cap, e_cnt.p, e_j.p, e_v.p, s_dg.p, s_rec.p, p, y);
        }
    } else {
#if CUDART_VERSION >= 12040
        if (!capt)
#endif
            ++napp[0];
        if (Ewp.ng) k_rec_p<<<Ewp.ng, BT, 0, sB>>>(N, Ewp, Cs.p, Sn.p, p, rp.p);
        if (no) k_aop<<<no, BT, 0, sB>>>(ob, N, d_x.p, d_sp.p, S, Ewp, Cs.p, Sn.p, rp.p, p, y);
    }
    CK(cudaGetLastError());
    cm.gather_dev(y, 1, sB);
}

void Call::eeq_forces()
{
    eqf.alloc(12 * (size_t)N), rgrad.alloc(3 * (size_t)N), rsig.alloc(9);
    rgrad.zero(sB), rsig.zero(sB);
    if (split) {
        auto& sop = h.sop;
        const unsigned wb_ = (unsigned)((no * 32 + 127) / 128), cb = (unsigned)((sop.nc + 255) / 256);
        if (no) k_ell_force<<<wb_, 128, 0, sB>>>(ob, no, e_cap, e_cnt.p, e_j.p, e_w.p, e_d.p, d_q.p, d_lam.p, eqf.p);
        DBuf<double> gl(sop.nr), vpart(9 * VIR_BLOCKS);
        DBuf<double2> fl(sop.nc);
        pme_fwd(d_q.p, false, s_gr.p, s_sp.p);
        pme_fwd(d_lam.p, false, gl.p, fl.p);
        k_pme_vir<<<VIR_BLOCKS, BT, 0, sB>>>(P, s_alpha, s_sp.p, fl.p, sop.infl.p, vpart.p);
        k_sum9<<<1, 32, 0, sB>>>(VIR_BLOCKS, vpart.p, rsig.p);
        k_pme_mul<<<cb, 256, 0, sB>>>(sop.nc, s_sp.p, sop.infl.p);
        k_pme_mul<<<cb, 256, 0, sB>>>(sop.nc, fl.p, sop.infl.p);
        CKS(cufftExecZ2D(sop.z2d, (cufftDoubleComplex*)s_sp.p, s_gr.p));
        CKS(cufftExecZ2D(sop.z2d, (cufftDoubleComplex*)fl.p, gl.p));
        if (no) k_pme_grad<<<wb_, 128, 0, sB>>>(ob, oe, P, s_kb.p, s_w.p, s_dw.p, s_gr.p, gl.p, d_q.p, d_lam.p, rgrad.p);
    } else if (no) k_eeq_force<<<no, BT, 0, sB>>>(ob, N, d_x.p, d_sp.p, S, Ewp, d_q.p, d_lam.p, eqf.p);
    if (Ewp.ng) {
        rsum.alloc(4 * (size_t)Ewp.ng);
        k_rec_sums<<<Ewp.ng, BT, 0, sB>>>(N, Ewp, Cs.p, Sn.p, d_q.p, d_lam.p, rsum.p);
        if (no) k_rec_grad<<<(no + 127) / 128, 128, 0, sB>>>(ob, oe, Ewp, Cs.p, Sn.p, d_q.p, d_lam.p, rsum.p, rgrad.p);
        k_rec_sigma<<<1, BT, 0, sB>>>(Ewp, rsum.p, rsig.p);
    }
    CK(cudaGetLastError());
}
