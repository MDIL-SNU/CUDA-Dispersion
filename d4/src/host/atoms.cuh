
void Call::atoms()
{
    per = pbc && pbc[0] && pbc[1] && pbc[2];
    if (pbc && !per && (pbc[0] || pbc[1] || pbc[2])) throw std::runtime_error("only 3D periodic cells or molecules");
    if (cm.size > 1 && h.solver != 2) throw std::runtime_error("several ranks need solver cg");
    ob = cm.b, oe = cm.e, no = oe - ob;
    for (int i = 0; i < N; ++i) {
        if (Z[i] < 1 || Z[i] > 103) throw std::runtime_error("atomic number outside 1..103");
        if (std::find(zs.begin(), zs.end(), Z[i]) == zs.end()) zs.push_back(Z[i]);
    }
    std::sort(zs.begin(), zs.end());
    ns = (int)zs.size();
    zvec.assign(Z, Z + N);
    tvec = tag ? std::vector<int>(tag, tag + N) : std::vector<int>();
    same = h.reuse && zvec == h.z_prev && tvec == h.t_prev;
    if (!same && tag) {
        std::vector<int> t(tvec);
        std::sort(t.begin(), t.end());
        if (std::adjacent_find(t.begin(), t.end()) != t.end()) throw std::runtime_error("tags not unique");
    }
    auto& hs = h.hist;
    hcur0 = hs.cur;
    if (!h.reuse || !h.warm || h.solver != 2) hs.ord.clear();
    else if (!same && (tvec.empty() || h.t_prev.empty())) hs.ord.clear();
    else if (!same && !hs.ord.empty()) {
        std::unordered_map<int, int> old;
        for (size_t k = 0; k < h.t_prev.size(); ++k) old[h.t_prev[k]] = (int)k;
        std::vector<int> map(N, -1);
        for (int i = 0; i < N; ++i)
            if (const auto f = old.find(tvec[i]); f != old.end() && h.z_prev[f->second] == Z[i]) map[i] = f->second;
        DBuf<int> d_map;
        d_map.upa(map, sB);
        const int nx = 1 - hs.cur;
        hs.q[nx].keep(5 * (size_t)N), hs.l[nx].keep(5 * (size_t)N);
        for (int k = 0; k < (int)hs.ord.size(); ++k) {
            k_remap<<<(N + 127) / 128, 128, 0, sB>>>(N, d_map.p, hs.qs(k), hs.q[nx].p + (size_t)hs.ord[k] * N);
            k_remap<<<(N + 127) / 128, 128, 0, sB>>>(N, d_map.p, hs.ls(k), hs.l[nx].p + (size_t)hs.ord[k] * N);
        }
        CK(cudaGetLastError());
        hs.cur = nx, hs.n = N;
    }
    h.z_prev = zvec, h.t_prev = tvec;
    sp.resize(N);
    for (int i = 0; i < N; ++i) sp[i] = (int)(std::lower_bound(zs.begin(), zs.end(), Z[i]) - zs.begin());
}

void Call::species()
{
    h_nref.resize(ns), h_ngw.resize(ns * NR);
    h_refcn.resize(ns * NR), h_refq.resize(ns * NR), h_zeff.resize(ns), h_eta.resize(ns), h_r4r2.resize(ns), h_rcov.resize(ns);
    h_en.resize(ns), h_chi.resize(ns), h_eeta.resize(ns), h_rad.resize(ns), h_kcnchi.resize(ns), h_c6.assign((size_t)ns * ns * NR * NR, 0.0);
    const double freq[NF] = {0.000001, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0};
    double wt[NF];
    wt[0] = 0.5 * (freq[1] - freq[0]);
    for (int k = 1; k < NF - 1; ++k) wt[k] = 0.5 * ((freq[k] - freq[k - 1]) + (freq[k + 1] - freq[k]));
    wt[NF - 1] = 0.5 * (freq[NF - 1] - freq[NF - 2]);
    for (int s = 0; s < ns; ++s) {
        const int z = zs[s] - 1;
        h_nref[s] = D4_NREF[z];
        for (int r = 0; r < NR; ++r) {
            h_ngw[s * NR + r] = D4_NGW[z * NR + r];
            h_refcn[s * NR + r] = D4_REFCN[z * NR + r];
            h_refq[s * NR + r] = D4_REFQ[z * NR + r];
        }
        h_zeff[s] = D4_ZEFF[z], h_eta[s] = D4_ETA[z], h_r4r2[s] = D4_R4R2[z], h_rcov[s] = D4_RCOV[z], h_en[s] = D4_EN[z];
        h_chi[s] = EEQ_CHI[z], h_eeta[s] = EEQ_ETA[z], h_rad[s] = EEQ_RAD[z], h_kcnchi[s] = EEQ_KCNCHI[z];
    }
    for (int s = 0; s < ns; ++s)
        for (int t = 0; t < ns; ++t)
            for (int a = 0; a < h_nref[s]; ++a)
                for (int b = 0; b < h_nref[t]; ++b) {
                    double sum = 0;
                    for (int k = 0; k < NF; ++k)
                        sum += D4_AIW[((zs[s] - 1) * NR + a) * NF + k] * D4_AIW[((zs[t] - 1) * NR + b) * NF + k] * wt[k];
                    h_c6[(((size_t)s * ns + t) * NR + a) * NR + b] = 3.0 / PI * sum;
                }
    auto& T = h.tab;
    if (T.zs != zs) {
        T.zs = zs;
        T.nref.keepa(h_nref, sB), T.ngw.keepa(h_ngw, sB), T.refcn.keepa(h_refcn, sB), T.refq.keepa(h_refq, sB), T.zeff.keepa(h_zeff, sB);
        T.eta.keepa(h_eta, sB), T.r4r2.keepa(h_r4r2, sB), T.rcov.keepa(h_rcov, sB), T.en.keepa(h_en, sB), T.chi.keepa(h_chi, sB);
        T.eeta.keepa(h_eeta, sB), T.rad.keepa(h_rad, sB), T.kcnchi.keepa(h_kcnchi, sB), T.c6.keepa(h_c6, sB);
    }
    if (T.z != zvec) T.z = zvec, T.sp.keepa(sp, sB);
    d_nref.alias(T.nref), d_ngw.alias(T.ngw), d_sp.alias(T.sp), d_refcn.alias(T.refcn), d_refq.alias(T.refq), d_zeff.alias(T.zeff);
    d_eta.alias(T.eta), d_r4r2.alias(T.r4r2), d_rcov.alias(T.rcov), d_en.alias(T.en), d_chi.alias(T.chi), d_eeta.alias(T.eeta);
    d_rad.alias(T.rad), d_kcnchi.alias(T.kcnchi), d_c6.alias(T.c6);
    S = Spec{ns, d_nref.p, d_ngw.p, d_refcn.p, d_refq.p, d_zeff.p, d_eta.p, d_r4r2.p, d_rcov.p, d_en.p, d_chi.p, d_eeta.p, d_rad.p, d_kcnchi.p, d_c6.p};
}

void Call::geometry()
{
    double I[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (per) {
        for (int k = 0; k < 9; ++k) L[k] = cell[k] / BOHR;
        inv3(L, I);
    }
    vol = per ? std::fabs(det3(L)) : 0.0;
    if (!xin) {
        M9 Lm, Im;
        std::copy(L, L + 9, Lm.v), std::copy(I, I + 9, Im.v);
        d_x.alloc(3 * (size_t)N);
        k_wrap<<<(N + 127) / 128, 128, 0, sB>>>(N, dxin, h.ord.empty() ? nullptr : h.ordd.p, per, Lm, Im, d_x.p);
        CK(cudaGetLastError());
        const bool sp = per && h.ewald == 2 && h.solver == 2 && h.eeq_op == 1;
        const bool dflt = h.pair_prec == 1 && (!h.atm || D.s9 == 0.0 || (h.atm_kernel == 1 && ns <= 8));
        if (!dflt || (h.solver == 2 && !sp)) xcopy_start();
        return;
    }
    x.resize(3 * N);
    for (int i = 0; i < N; ++i) wrap_atom(xin + 3 * (size_t)i, per, L, I, x.data() + 3 * (size_t)i);
    d_x.upa(x, sB);
}
