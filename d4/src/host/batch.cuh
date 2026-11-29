
namespace {
constexpr long long PASS_ATOMS = 1LL << 17;
constexpr long long PASS_A = 1LL << 26;
constexpr long long PASS_SF = 1LL << 26;
}

struct Batch {
    CudaD4& h;
    const Damp D;
    const cudaStream_t sA, sB;
    const std::vector<int>& idx;
    const int B;
    int N = 0, NC = 0, ns = 0;
    long np = 0;
    std::vector<int> aoff, coff, a2s, c2s, Zp, bad;
    std::vector<long long> poff, eoff, moff, foff, goff;
    std::vector<double> L, vol, chg, x;
    std::vector<char> per;
    Comm cm;
    std::unique_ptr<Call> c;
    Spec S{};
    const int* d_sp = nullptr;
    DBuf<int> d_aoff, d_coff, d_a2s, d_c2s, info;
    DBuf<long long> d_poff, d_eoff, d_moff, d_foff, d_goff;
    DBuf<gb::Geo> d_geo;
    DBuf<Ew> d_E;
    DBuf<double> d_ws, d_dt, d_G, d_gf, d_x;
    gb::BIn bin{};
    BEw bew{};
    DBuf<double> cnbuf, cn, xr, dxdcn, Cs, Sn, A, sv, tv, mu, d_q, d_lam;
    DBuf<double*> pa, ps, pt, pm;
    std::vector<int> order, gs;
    DBuf<float4> p_pc, p_pt;
    DBuf<unsigned long long> cpacc, atm_acc;
    DBuf<double> gw0, v0, gw, v, vd, vq, two, eqf, rgrad, rsig, rsum, cng, d_dedcn, d_cq;
    DBuf<float2> dc32;
    bool atm_on = false;
    const Cut cut = cut_of(h.rc_cn, h.rc_cnq, h.rc_2, h.rc_3);
    bool probe = false;
    BSt* st = nullptr;

    Batch(CudaD4& h_, const std::vector<int>& idx_, const int* nat, const std::vector<long long>& ao, const int* Z, const double* xin,
          const double* cell, const int* pbc, const double* charge, const std::vector<EwTab>& tabs)
        : h(h_), D(h_.D), sA(h_.atm_stream ? h_.sB : h_.sA), sB(h_.sB), idx(idx_),
          B((int)idx_.size())
    {
        aoff.assign(B + 1, 0), coff.assign(B + 1, 0), poff.assign(B + 1, 0), eoff.assign(B + 1, 0), moff.assign(B + 1, 0);
        foff.assign(B + 1, 0), goff.assign(B + 1, 0);
        L.assign(9 * (size_t)B, 0.0), vol.assign(B, 0.0), chg.assign(B, h.charge), per.assign(B, 0);
        for (int s = 0; s < B; ++s) {
            const int b = idx[s], n = nat[b], nc = (n + cpair::W - 1) / cpair::W;
            const long long ng = (long long)tabs[b].G.size() / 3;
            aoff[s + 1] = aoff[s] + n, coff[s + 1] = coff[s] + nc, poff[s + 1] = poff[s] + (long long)nc * nc;
            eoff[s + 1] = eoff[s] + (long long)n * (n + 1) / 2, moff[s + 1] = moff[s] + (long long)n * n;
            foff[s + 1] = foff[s] + n * ng, goff[s + 1] = goff[s] + ng;
            per[s] = pbc && pbc[3 * b] && pbc[3 * b + 1] && pbc[3 * b + 2];
            if (charge) chg[s] = charge[b];
        }
        N = aoff[B], NC = coff[B], np = (long)poff[B];
        Zp.resize(N), a2s.resize(N), c2s.resize(NC), x.resize(3 * (size_t)N);
        for (int s = 0; s < B; ++s) {
            const int b = idx[s], n = aoff[s + 1] - aoff[s];
            std::copy(Z + ao[b], Z + ao[b] + n, Zp.begin() + aoff[s]);
            std::fill(a2s.begin() + aoff[s], a2s.begin() + aoff[s + 1], s);
            std::fill(c2s.begin() + coff[s], c2s.begin() + coff[s + 1], s);
            double* xs = x.data() + 3 * (size_t)aoff[s];
            double* Ls = L.data() + 9 * (size_t)s;
            double I[9]{};
            if (per[s]) {
                for (int k = 0; k < 9; ++k) Ls[k] = cell[9 * (size_t)b + k] / BOHR;
                inv3(Ls, I);
                vol[s] = std::fabs(det3(Ls));
            }
            for (int i = 0; i < n; ++i)
                wrap_atom(xin + 3 * (ao[b] + i), per[s], Ls, I, xs + 3 * (size_t)i);
        }
        cm.b = 0, cm.e = N, cm.N = N;
        c.reset(new Call(h, N, Zp.data(), nullptr, nullptr, nullptr, nullptr, cm));
        c->atoms();
        c->species();
        S = c->S, d_sp = c->d_sp.p, ns = c->ns;
        d_x.upa(x, sB);
        d_aoff.upa(aoff, sB), d_coff.upa(coff, sB), d_a2s.upa(a2s, sB), d_c2s.upa(c2s, sB);
        d_poff.upa(poff, sB), d_eoff.upa(eoff, sB), d_moff.upa(moff, sB), d_foff.upa(foff, sB), d_goff.upa(goff, sB);
        std::vector<gb::Geo> geo(B);
        std::vector<double> ws, dt, G, gf;
        std::vector<size_t> o4(4 * (size_t)B + 4, 0);
        for (int s = 0; s < B; ++s) {
            geo[s] = gb::geo(per[s], L.data() + 9 * (size_t)s);
            const EwTab& t = tabs[idx[s]];
            o4[4 * s] = ws.size(), o4[4 * s + 1] = dt.size(), o4[4 * s + 2] = G.size(), o4[4 * s + 3] = gf.size();
            ws.insert(ws.end(), t.ws.begin(), t.ws.end()), dt.insert(dt.end(), t.dt.begin(), t.dt.end());
            G.insert(G.end(), t.G.begin(), t.G.end()), gf.insert(gf.end(), t.gf.begin(), t.gf.end());
        }
        d_geo.upa(geo, sB);
        d_ws.upa(ws, sB), d_dt.upa(dt, sB), d_G.upa(G, sB), d_gf.upa(gf, sB);
        std::vector<Ew> E(B);
        for (int s = 0; s < B; ++s) {
            const EwTab& t = tabs[idx[s]];
            E[s] = Ew{per[s] ? h.ewald : 0, (int)t.ws.size() / 3, (int)t.dt.size() / 3, (int)t.G.size() / 3, d_ws.p + o4[4 * s], d_dt.p + o4[4 * s + 1],
                      d_G.p + o4[4 * s + 2], d_gf.p + o4[4 * s + 3], t.alpha, t.rcut2};
        }
        d_E.upa(E, sB);
        bin = gb::BIn{d_aoff.p, d_coff.p, d_a2s.p, d_c2s.p, nullptr, d_poff.p, d_geo.p, B};
        bew = BEw{d_E.p, d_aoff.p, d_a2s.p, d_eoff.p, d_moff.p, d_foff.p, d_goff.p, B};
    }

    bool run(double* Eo, double* Fo, double* vir, double* qo, const std::vector<long long>& ao, bool dout)
    {
        st = h.bst();
        CK(cudaMemsetAsync(st, 0, sizeof(BSt), sB));
        lists();
        cn_pass();
        eeq_setup();
        if (h.atm_stream != 2) atm_pass();
        charges();
        two_body();
        adjoint();
        eeq_forces();
        if (h.atm_stream == 2) atm_pass();
        cn_gradient();
        return outputs(Eo, Fo, vir, qo, ao, dout);
    }

    void lists()
    {
        h.bcl.build(B, aoff, d_aoff.p, d_a2s.p, d_c2s.p, d_x.p, d_sp, sB);
        if (h.bcl.nc != NC) throw std::runtime_error("batch: cluster count");
        h.bcp.rcn = cut.cn, h.bcp.rc2 = cut.d2;
        h.bcp.build(h.bcl, bin, np, d_x.p, d_sp, h.cpl.skin, sB, probe, st);
        cpacc.alloc(5 * (size_t)NC * cpair::W + 24 * (size_t)NC);
        CK(cudaMemsetAsync(cpacc.p + 5 * (size_t)NC * cpair::W, 0, 24 * (size_t)NC * 8, sB));
    }
    template <class Bd>
    void cp_run(const Bd& body, const gb::BCp::DL& d, int g)
    {
        const size_t nslot = (size_t)NC * cpair::W;
        CK(cudaMemsetAsync(cpacc.p, 0, 5 * nslot * 8, sB));
        unsigned long long* gp = cpacc.p + 5 * nslot + 8 * (size_t)NC * std::max(g, 0);
        cpair::launch(body, h.bcp.view(d, d_x.p, NC, cpacc.p, gp), 0, (int)d.ni, sB);
        CK(cudaGetLastError());
    }
    void cp_out(int na, int os, int off, double* out)
    {
        const int nslot = NC * cpair::W;
        cpd4::k_out<<<(nslot + 127) / 128, 128, 0, sB>>>(nslot, na, h.bcl.scp.p, cpacc.p, cpd4::S56, os, off, out);
    }

    void cn_pass()
    {
        cnbuf.alloc(2 * (size_t)N), cn.alloc(N), xr.alloc(N), dxdcn.alloc(N);
        std::vector<float4> pc((size_t)ns * ns), ptb((size_t)ns * ns);
        for (int s = 0; s < ns; ++s)
            for (int t = 0; t < ns; ++t) {
                const double rc = c->h_rcov[s] + c->h_rcov[t], de = std::fabs(c->h_en[s] - c->h_en[t]) + K5;
                pc[s * ns + t] = make_float4((float)(KCN / rc), (float)(K4 * std::exp(-de * de / K6)), (float)(KCN / (SQRTPI * rc)), 0.f);
                const double rrij = 3 * c->h_r4r2[s] * c->h_r4r2[t], r0 = D.a1 * std::sqrt(rrij) + D.a2, r02 = r0 * r0, r04 = r02 * r02;
                ptb[s * ns + t] = make_float4((float)(r04 * r02), (float)(r04 * r04), (float)(D.s8 * rrij), (float)D.s6);
            }
        p_pc.upa(pc, sB), p_pt.upa(ptb, sB);
        cp_run(cpd4::CN{S, p_pc.p, ns, d_sp, cut}, h.bcp.d[0], -1);
        cp_out(2, 2, 0, cnbuf.p);
        k_cn_post<<<(N + 127) / 128, 128, 0, sB>>>(N, d_sp, S, cnbuf.p, cn.p, xr.p, dxdcn.p);
        CK(cudaGetLastError());
        CK(cudaEventRecord(h.evB, sB));
    }

    void eeq_setup()
    {
        if (foff[B]) {
            Cs.alloc(foff[B]), Sn.alloc(foff[B]);
            kb_sf<<<(unsigned)((foff[B] + 127) / 128), 128, 0, sB>>>(bew, d_x.p, Cs.p, Sn.p);
        }
        A.alloc(moff[B]);
        kb_amat<<<(unsigned)((eoff[B] + 127) / 128), 128, 0, sB>>>(bew, d_x.p, d_sp, S, Cs.p, Sn.p, A.p);
        CK(cudaGetLastError());
        order.resize(B);
        for (int s = 0; s < B; ++s) order[s] = s;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return aoff[a + 1] - aoff[a] < aoff[b + 1] - aoff[b]; });
        gs.assign(1, 0);
        for (int k = 1; k <= B; ++k)
            if (k == B || aoff[order[k] + 1] - aoff[order[k]] != aoff[order[k - 1] + 1] - aoff[order[k - 1]]) gs.push_back(k);
        sv.alloc(N), tv.alloc(N), mu.alloc(N), info.alloc(B + 1);
        std::vector<double*> ha(B), hs(B), ht(B), hm(B);
        for (int k = 0; k < B; ++k) {
            const int s = order[k];
            ha[k] = A.p + moff[s], hs[k] = sv.p + aoff[s], ht[k] = tv.p + aoff[s], hm[k] = mu.p + aoff[s];
        }
        pa.upa(ha, sB), ps.upa(hs, sB), pt.upa(ht, sB), pm.upa(hm, sB);
        if (h.batch_chol) {
            for (int s = 0; s < B; ++s) {
                const int n = aoff[s + 1] - aoff[s];
                int lw = 0;
                CKS(cusolverDnDpotrf_bufferSize(h.sol, CUBLAS_FILL_MODE_LOWER, n, A.p + moff[s], n, &lw));
                DBuf<double> work(std::max(lw, 1));
                CKS(cusolverDnDpotrf(h.sol, CUBLAS_FILL_MODE_LOWER, n, A.p + moff[s], n, work.p, lw, info.p + pos(s)));
            }
            return;
        }
        for (size_t g = 0; g + 1 < gs.size(); ++g) {
            const int n = aoff[order[gs[g]] + 1] - aoff[order[gs[g]]];
            CKS(cusolverDnDpotrfBatched(h.sol, CUBLAS_FILL_MODE_LOWER, n, pa.p + gs[g], n, info.p + gs[g], gs[g + 1] - gs[g]));
        }
    }
    int pos(int s) const { return (int)(std::find(order.begin(), order.end(), s) - order.begin()); }
    void solve(DBuf<double*>& rhs)
    {
        DBuf<int> e(1);
        for (size_t g = 0; g + 1 < gs.size(); ++g) {
            const int n = aoff[order[gs[g]] + 1] - aoff[order[gs[g]]];
            CKS(cusolverDnDpotrsBatched(h.sol, CUBLAS_FILL_MODE_LOWER, n, 1, pa.p + gs[g], n, rhs.p + gs[g], n, e.p, gs[g + 1] - gs[g]));
        }
    }

    void atm_pass()
    {
        atm_on = h.atm && D.s9 != 0.0;
        CK(cudaStreamWaitEvent(sA, h.evB, 0));
        atm_acc.alloc(4 * (size_t)N + 10 * (size_t)B + 1);
        atm_acc.zero(sA);
        if (!atm_on) return;
        gw0.alloc((size_t)N * NR), v0.alloc((size_t)N * ns * NR);
        k_weights<<<(N + 127) / 128, 128, 0, sA>>>(N, d_sp, S, cn.p, nullptr, gw0.p, v0.p, nullptr, nullptr);
        atm2::SpecF sf{};
        sf.ns = ns;
        for (int s = 0; s < ns; ++s) sf.nrm = std::max(sf.nrm, c->h_nref[s]);
        int R = 0;
        for (int s = 0; s < ns; ++s) sf.off[s] = R, R += c->h_nref[s];
        sf.K = 2 * sf.nrm + R + sf.nrm - c->h_nref[ns - 1];
        for (int s = 0; s < ns; ++s)
            for (int t = 0; t < ns; ++t) {
                const double r0 = D.a1 * std::sqrt(3.0 * c->h_r4r2[s] * c->h_r4r2[t]) + D.a2;
                sf.r0sq[s * ns + t] = (float)(r0 * r0);
            }
        sf.s9 = (float)D.s9;
        std::vector<double> h_id((size_t)ns * ns * NR * NR, 0.0);
        for (int s = 0; s < ns; ++s)
            for (int t = 0; t < ns; ++t)
                for (int a = 0; a < NR; ++a) h_id[(((size_t)s * ns + t) * NR + a) * NR + a] = 1.0;
        DBuf<double> d_id, vdI((size_t)N * ns * NR);
        d_id.upa(h_id, sA);
        Spec SI = S;
        SI.refc6 = d_id.p;
        k_weights<<<(N + 127) / 128, 128, 0, sA>>>(N, d_sp, SI, cn.p, nullptr, nullptr, nullptr, vdI.p, nullptr);
        const int NS = NC * cpair::W;
        DBuf<float4> ph(NS), pl(NS);
        DBuf<float> vec((size_t)sf.K * NS);
        atm2::k_atm2_pack<<<(NS + 127) / 128, 128, 0, sA>>>(NS, ns, h.bcl.sa2.p, d_sp, c->d_nref.p, d_x.p, h.bcl.ctr.p, gw0.p, vdI.p, v0.p, ph.p, pl.p,
                                                           vec.p, sf);
        auto& a2 = h.ba2;
        a2.rc3 = cut.d3;
        a2.count(h.bcl, bin, np, h.atm_skin, sA, probe, st);
        const atm2::KFn kern = h.atm_prec == 2 ? atm2::kfn<true, false, false, true>(sf.nrm) : atm2::kfn<false, false, false, true>(sf.nrm);
        const size_t shb = atm2::sh_bytes(sf.K);
        CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shb));
        for (int s0 = 0, s1; s0 < B; s0 = s1) {
            for (s1 = s0 + 1; s1 < B && (!a2.probed || a2.th[s1 + 1] - a2.th[s0] <= PASS_TRIP); ++s1) {}
            a2.lists(h.bcl, bin, coff, s0, s1, d_x.p, sA, a2.probed, st);
            atm2::Args Ar{a2.items.p, a2.trips.p, a2.mask.p, ph.p, pl.p, vec.p, h.bcl.sa2.p, NS, atm_acc.p, atm_acc.p + 3 * (size_t)N,
                          atm_acc.p + 4 * (size_t)N, atm_acc.p + 4 * (size_t)N + 10 * (size_t)B, d_c2s.p, sf};
            if (a2.nitem) kern<<<a2.nitem, atm2::W * atm2::NW, shb, sA>>>(Ar, {});
            CK(cudaGetLastError());
        }
    }

    void charges()
    {
        CK(cudaMemcpyAsync(sv.p, xr.p, (size_t)N * 8, cudaMemcpyDeviceToDevice, sB));
        const std::vector<double> ones(N, 1.0);
        h2d(tv.p, ones.data(), (size_t)N * 8, sB);
        if (h.batch_chol) {
            const auto h_x = xr.down(sB);
            std::vector<double> rhs(2 * (size_t)N);
            for (int s = 0; s < B; ++s) {
                const int n = aoff[s + 1] - aoff[s];
                std::copy(h_x.begin() + aoff[s], h_x.begin() + aoff[s + 1], rhs.begin() + 2 * (size_t)aoff[s]);
                std::fill(rhs.begin() + 2 * (size_t)aoff[s] + n, rhs.begin() + 2 * (size_t)aoff[s + 1], 1.0);
            }
            DBuf<double> Bv;
            Bv.up(rhs, sB);
            for (int s = 0; s < B; ++s) {
                const int n = aoff[s + 1] - aoff[s];
                CKS(cusolverDnDpotrs(h.sol, CUBLAS_FILL_MODE_LOWER, n, 2, A.p + moff[s], n, Bv.p + 2 * (size_t)aoff[s], n, info.p + B));
            }
            const auto hv = Bv.down(sB);
            std::vector<double> s1(N), t1(N);
            for (int s = 0; s < B; ++s) {
                const int n = aoff[s + 1] - aoff[s];
                std::copy(hv.begin() + 2 * (size_t)aoff[s], hv.begin() + 2 * (size_t)aoff[s] + n, s1.begin() + aoff[s]);
                std::copy(hv.begin() + 2 * (size_t)aoff[s] + n, hv.begin() + 2 * (size_t)aoff[s + 1], t1.begin() + aoff[s]);
            }
            h2d(sv.p, s1.data(), (size_t)N * 8, sB), h2d(tv.p, t1.data(), (size_t)N * 8, sB);
        } else solve(ps), solve(pt);
        std::vector<int> ip(B);
        for (int k = 0; k < B; ++k) ip[order[k]] = k;
        d_ip.upa(ip, sB), d_chg.upa(chg, sB);
        d_st.alloc(B), d_bad.alloc(B), d_q.alloc(N);
        kb_q<<<(B + 127) / 128, 128, 0, sB>>>(B, d_aoff.p, d_ip.p, info.p, d_chg.p, sv.p, tv.p, d_q.p, d_st.p, d_bad.p);
        CK(cudaGetLastError());
    }
    DBuf<int> d_ip, d_bad;
    DBuf<double> d_chg, d_st, o;

    void two_body()
    {
        gw.alloc((size_t)N * NR), v.alloc((size_t)N * ns * NR), vd.alloc((size_t)N * ns * NR), vq.alloc((size_t)N * ns * NR), two.alloc(15 * (size_t)N);
        k_weights<<<(N + 127) / 128, 128, 0, sB>>>(N, d_sp, S, cn.p, d_q.p, gw.p, v.p, vd.p, vq.p);
        DBuf<float> w32(8 * (size_t)N), vv32(24 * (size_t)N * ns);
        cpd4::k_two_pack<<<(N + 127) / 128, 128, 0, sB>>>(N, ns, gw.p, v.p, vd.p, vq.p, w32.p, vv32.p);
        cp_run(cpd4::Two{S, D, ns, d_sp, p_pt.p, (const float4*)vv32.p, (const float4*)w32.p, gw.p, v.p, vd.p, vq.p, cut}, h.bcp.d[1], 0);
        two.zero(sB);
        cp_out(5, 15, 1, two.p);
        CK(cudaGetLastError());
    }

    void adjoint()
    {
        k_col<<<(N + 127) / 128, 128, 0, sB>>>(N, two.p, 5, mu.p);
        if (h.batch_chol)
            for (int s = 0; s < B; ++s) {
                const int n = aoff[s + 1] - aoff[s];
                CKS(cusolverDnDpotrs(h.sol, CUBLAS_FILL_MODE_LOWER, n, 1, A.p + moff[s], n, mu.p + aoff[s], n, info.p + B));
            }
        else solve(pm);
        d_lam.alloc(N);
        kb_lam<<<(B + 127) / 128, 128, 0, sB>>>(B, d_aoff.p, d_st.p, mu.p, tv.p, d_lam.p);
        CK(cudaGetLastError());
    }

    void eeq_forces()
    {
        eqf.alloc(12 * (size_t)N), rgrad.alloc(3 * (size_t)N), rsig.alloc(9 * (size_t)B);
        rgrad.zero(sB), rsig.zero(sB);
        kb_eeq_force<<<N, BT, 0, sB>>>(bew, d_x.p, d_sp, S, d_q.p, d_lam.p, eqf.p);
        if (goff[B]) {
            rsum.alloc(4 * (size_t)goff[B]);
            kb_rec_sums<<<(unsigned)goff[B], BT, 0, sB>>>(bew, Cs.p, Sn.p, d_q.p, d_lam.p, rsum.p);
            kb_rec_grad<<<(N + 127) / 128, 128, 0, sB>>>(N, bew, Cs.p, Sn.p, d_q.p, d_lam.p, rsum.p, rgrad.p);
            kb_rec_sigma<<<B, BT, 0, sB>>>(bew, rsum.p, rsig.p);
        }
        CK(cudaGetLastError());
    }

    void cn_gradient()
    {
        CK(cudaEventRecord(h.evA, sA));
        CK(cudaStreamWaitEvent(sB, h.evA, 0));
        cng.alloc(12 * (size_t)N), d_dedcn.alloc(N), d_cq.alloc(N), dc32.alloc(N);
        k_dedcn<<<(N + 127) / 128, 128, 0, sB>>>(N, two.p, atm_acc.p, d_lam.p, dxdcn.p, d_dedcn.p, d_cq.p, dc32.p);
        cp_run(cpd4::CNGrad{S, ns, d_sp, p_pc.p, (const float2*)dc32.p, d_dedcn.p, d_cq.p, cut}, h.bcp.d[0], 2);
        cng.zero(sB);
        cp_out(3, 12, 0, cng.p);
        CK(cudaGetLastError());
    }

    bool outputs(double* Eo, double* Fo, double* vir, double* qo, const std::vector<long long>& ao, bool dout)
    {
        o.alloc(10 * (size_t)B + 4 * (size_t)N);
        kb_out_sum<<<B, 32, 0, sB>>>(N, NC, d_aoff.p, d_coff.p, cpacc.p + 5 * (size_t)NC * cpair::W, atm_acc.p, rsig.p, two.p, eqf.p, cng.p, o.p,
                                     o.p + B, &st->nf);
        k_out_f<<<(unsigned)((3 * (size_t)N + 127) / 128), 128, 0, sB>>>(0, N, nullptr, two.p, eqf.p, rgrad.p, cng.p, atm_acc.p, o.p + 10 * (size_t)B);
        CK(cudaMemcpyAsync(o.p + 10 * (size_t)B + 3 * (size_t)N, d_q.p, N * 8, cudaMemcpyDeviceToDevice, sB));
        CK(cudaGetLastError());
        if (dout) {
            std::vector<long long> dst(N);
            for (int s = 0; s < B; ++s)
                for (int i = aoff[s]; i < aoff[s + 1]; ++i) dst[i] = ao[idx[s]] + i - aoff[s];
            DBuf<long long> d_dst;
            DBuf<int> d_idx;
            d_dst.upa(dst, sB), d_idx.upa(idx, sB);
            kb_scatter<<<(unsigned)((std::max(N, B) + 127) / 128), 128, 0, sB>>>(N, B, d_dst.p, d_a2s.p, d_idx.p, d_bad.p, o.p, Eo, Fo, vir, qo);
            CK(cudaGetLastError());
        }
        const size_t nr = dout ? 0 : o.n * 8, nb = 4 * (size_t)B;
        unsigned char* pin = h.stage(sizeof(BSt) + nb + nr);
        CK(cudaMemcpyAsync(pin, st, sizeof(BSt), cudaMemcpyDeviceToHost, sB));
        CK(cudaMemcpyAsync(pin + sizeof(BSt), d_bad.p, nb, cudaMemcpyDeviceToHost, sB));
        if (nr) CK(cudaMemcpyAsync(pin + sizeof(BSt) + nb, o.p, nr, cudaMemcpyDeviceToHost, sB));
        CK(cudaStreamSynchronize(sB));
        BSt bs;
        std::memcpy(&bs, pin, sizeof bs);
        if (bs.over) return false;
        if (bs.ecp) throw std::runtime_error("cluster pairs: cell much smaller than the cutoff");
        if (bs.ea2) throw std::runtime_error("atm2: cell much smaller than the ATM cutoff");
        if (bs.nf) throw std::runtime_error("energy or virial not finite");
        std::vector<int> hb(B);
        std::memcpy(hb.data(), pin + sizeof(BSt), nb);
        if (!dout) {
            const double* r = (const double*)(pin + sizeof(BSt) + nb);
            for (int s = 0; s < B; ++s) {
                const int b = idx[s];
                if (hb[s]) continue;
                if (Eo) Eo[b] = r[s];
                if (vir) std::copy(r + B + 9 * (size_t)s, r + B + 9 * (size_t)s + 9, vir + 9 * (size_t)b);
                if (Fo) std::copy(r + 10 * (size_t)B + 3 * (size_t)aoff[s], r + 10 * (size_t)B + 3 * (size_t)aoff[s + 1], Fo + 3 * ao[b]);
                if (qo) std::copy(r + 10 * (size_t)B + 3 * (size_t)N + aoff[s], r + 10 * (size_t)B + 3 * (size_t)N + aoff[s + 1], qo + ao[b]);
            }
        }
        for (int s = 0; s < B; ++s)
            if (hb[s]) bad.push_back(idx[s]);
        return true;
    }
};

void CudaD4::compute_batch(int B, const int* nat, const int* Z, const double* x, const double* cell, const int* pbc, const double* charge, double* E,
                           double* F, double* vir, double* qo, cudaStream_t ds, bool dout)
{
    std::vector<long long> ao(B + 1, 0);
    for (int b = 0; b < B; ++b) {
        if (nat[b] < 0) throw std::runtime_error("negative atom count");
        ao[b + 1] = ao[b] + nat[b];
    }
    const bool atm2_on = atm && D.s9 != 0.0;
    if (atm2_on && atm_kernel == 1 && atm_prec == 0)
        throw std::runtime_error("atm_kernel atm2 runs in FP32 (atm_prec fp32 or fp32c), atm_prec fp64 needs atm_kernel tile");
    const bool fits = pair_prec == 1 && (!atm2_on || atm_kernel == 1);
    struct Bin {
        std::bitset<104> z;
        long long n = 0, n2 = 0, nf = 0;
        std::vector<int> idx;
    };
    std::vector<Bin> bins;
    std::vector<int> one;
    std::vector<EwTab> tabs(B);
    for (int b = 0; b < B; ++b) {
        const int n = nat[b], *p = pbc ? pbc + 3 * b : nullptr;
        const bool per = p && p[0] && p[1] && p[2];
        if (p && !per && (p[0] || p[1] || p[2])) throw std::runtime_error("only 3D periodic cells or molecules");
        if (n == 0) {
            if (dout) {
                if (E) CK(cudaMemsetAsync(E + b, 0, 8, ds));
                if (vir) CK(cudaMemsetAsync(vir + 9 * (size_t)b, 0, 72, ds));
            } else {
                if (E) E[b] = 0.0;
                if (vir) std::fill(vir + 9 * (size_t)b, vir + 9 * (size_t)b + 9, 0.0);
            }
            continue;
        }
        std::bitset<104> z;
        double rmax = 0;
        for (long long i = ao[b]; i < ao[b + 1]; ++i) {
            if (Z[i] < 1 || Z[i] > 103) throw std::runtime_error("atomic number outside 1..103");
            z.set(Z[i]), rmax = std::max(rmax, EEQ_RAD[Z[i] - 1]);
        }
        if (n > batch_nmax || !fits || (atm2_on && z.count() > 8)) {
            one.push_back(b);
            continue;
        }
        long long ng = 0;
        if (per) {
            double Lb[9];
            for (int k = 0; k < 9; ++k) Lb[k] = cell[9 * (size_t)b + k] / BOHR;
            tabs[b] = ewald_tables(Lb, std::fabs(det3(Lb)), ewald, false, rmax);
            ng = (long long)tabs[b].G.size() / 3;
        }
        Bin* bn = nullptr;
        for (Bin& c : bins)
            if ((!atm2_on || (c.z | z).count() <= 8) && c.n + n <= PASS_ATOMS && c.n2 + (long long)n * n <= PASS_A && c.nf + n * ng <= PASS_SF) {
                bn = &c;
                break;
            }
        if (!bn) bins.emplace_back(), bn = &bins.back();
        bn->z |= z, bn->n += n, bn->n2 += (long long)n * n, bn->nf += n * ng, bn->idx.push_back(b);
    }
    struct Keep {
        CudaD4& h;
        const int r;
        const double c;
        ~Keep() { h.reuse = r, h.charge = c; }
    } keep{*this, reuse, this->charge};
    reuse = 0;
    const long long l0 = ba2.n_launch, c0 = ba2.n_count;
    for (const Bin& bn : bins) {
        ArenaScope scope(arena);
        Batch p(*this, bn.idx, nat, ao, Z, x, cell, pbc, charge, tabs);
        p.probe = true;
        if (!p.run(E, F, vir, qo, ao, dout)) throw std::runtime_error("batch: lists outgrew the capacities of a pass with count reads");
        one.insert(one.end(), p.bad.begin(), p.bad.end());
    }
    if (debug)
        std::fprintf(stderr, "cudad4: batch of %d structures, %zu passes, %zu structures on the single path, atm2 items launched %lld, counted %lld\n", B,
                     bins.size(), one.size(), ba2.n_launch - l0, ba2.n_count - c0);
    for (int b : one) {
        Comm cm;
        cm.b = 0, cm.e = nat[b], cm.N = nat[b];
        this->charge = charge ? charge[b] : keep.c;
        compute(nat[b], Z + ao[b], x + 3 * ao[b], cell ? cell + 9 * (size_t)b : nullptr, pbc ? pbc + 3 * b : nullptr, nullptr, cm, E ? E + b : nullptr,
                F ? F + 3 * ao[b] : nullptr, vir ? vir + 9 * (size_t)b : nullptr, qo ? qo + ao[b] : nullptr, ds, dout);
    }
}
