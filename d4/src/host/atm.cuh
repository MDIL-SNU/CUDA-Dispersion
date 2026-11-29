
void Call::atm_pass()
{
    atm_on = h.atm && D.s9 != 0.0, atm2_on = atm_on && h.atm_kernel == 1 && ns <= 8;
    gw0.alloc(atm_on ? N * NR : 0), v0.alloc(atm_on ? (size_t)N * ns * NR : 0), vd0.alloc(atm_on && !atm2_on ? (size_t)N * ns * NR : 0);
    CK(cudaStreamWaitEvent(sA, h.evB, 0));
    atm_acc.alloc(4 * (size_t)N + 11 + (atm2_on ? 10 * (size_t)((N + atm2::W - 1) / atm2::W) : 0));
    atm_acc.zero(sA);
    if (atm_on) k_weights<<<(N + 127) / 128, 128, 0, sA>>>(N, d_sp.p, S, cn.p, nullptr, gw0.p, v0.p, vd0.p, nullptr);
#ifdef CUDAD4_ATM_DIAG
    dgG.alloc(1);
    dgfb.alloc(2 * (size_t)N), dgcb.alloc(2 * (size_t)N);
    dgG.zero(sA), dgfb.zero(sA), dgcb.zero(sA);
#endif
    if (h.atm && D.s9 != 0.0 && h.atm_kernel == 1 && h.atm_prec == 0)
        throw std::runtime_error("atm_kernel atm2 runs in FP32 (atm_prec fp32 or fp32c), atm_prec fp64 needs atm_kernel tile");
    if (atm2_on) {
        auto& a2 = h.a2;
        std::vector<double> key(L, L + 9), xu;
        key.insert(key.end(), {(double)N, (double)cm.rank, (double)cm.size, h.atm_skin, D.a1, D.a2, D.s9, cut.d3});
        bool build = !h.reuse || !same || !(a2.key == key && a2.z == zvec);
        a2.cond = false;
        if (!build && (x.empty() || a2.x0.size() != 3 * (size_t)N)) {
#if CUDART_VERSION >= 12040
            a2.cond = !probe;
#endif
            if (!a2.cond) a2.x0 = a2.x0d.down(sA);
        }
        if (!build && !a2.cond) build = cpair::unwrap(N, a2.x0.data(), per, L, hostx().data(), xu) > h.atm_skin;
        a2.key = key, a2.z = zvec;
        if (build) {
            const auto t0 = std::chrono::steady_clock::now();
            auto& cl = h.cl;
            if (!cl_built) cl.build(N, d_x.p, d_sp.p, sA), cl_built = true;
            h.a2b.rc3 = cut.d3;
            h.a2b.build(cl, d_x.p, per, L, h.atm_skin, cm.rank, cm.size, sA, a2.items, a2.trips, a2.mkey, a2.mask, a2.nitems, probe, bs);
            a2.nc = cl.nc, a2.nm = h.a2b.nm, a2.ntrip = (double)h.a2b.ntrip, a2.all = h.a2b.all, a2.nall = h.a2b.nitem;
            a2b = !h.a2b.probed;
            a2.slot.keep((size_t)cl.nc * atm2::W), a2.ctr.keep(3 * (size_t)cl.nc);
            CK(cudaMemcpyAsync(a2.slot.p, cl.sa2.p, (size_t)cl.nc * atm2::W * 4, cudaMemcpyDeviceToDevice, sA));
            CK(cudaMemcpyAsync(a2.ctr.p, cl.ctr.p, 3 * (size_t)cl.nc * 8, cudaMemcpyDeviceToDevice, sA));
            ++a2.builds;
            if (h.reuse) {
                a2.x0 = x;
                a2.x0d.keep(3 * (size_t)N);
                CK(cudaMemcpyAsync(a2.x0d.p, d_x.p, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, sA));
            }
            a2.prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            atm2::SpecF& sf = a2.sf;
            sf = atm2::SpecF{};
            sf.ns = ns;
            for (int s = 0; s < ns; ++s) sf.nrm = std::max(sf.nrm, h_nref[s]);
            int R = 0;
            for (int s = 0; s < ns; ++s) sf.off[s] = R, R += h_nref[s];
            sf.K = 2 * sf.nrm + R + sf.nrm - h_nref[ns - 1];
            for (int s = 0; s < ns; ++s)
                for (int t = 0; t < ns; ++t) {
                    const double r0 = D.a1 * std::sqrt(3.0 * h_r4r2[s] * h_r4r2[t]) + D.a2;
                    sf.r0sq[s * ns + t] = (float)(r0 * r0);
                }
            sf.s9 = (float)D.s9;
        }
        auto& T = h.tab;
        if (T.nid != ns) {
            std::vector<double> h_id((size_t)ns * ns * NR * NR, 0.0);
            for (int s = 0; s < ns; ++s)
                for (int t = 0; t < ns; ++t)
                    for (int a = 0; a < NR; ++a) h_id[(((size_t)s * ns + t) * NR + a) * NR + a] = 1.0;
            T.id.keepa(h_id, sA), T.nid = ns;
        }
        DBuf<double> d_id, d_xu, vdI((size_t)N * ns * NR);
        d_id.alias(T.id);
        if (build || a2.cond) d_xu.alloc(3 * (size_t)N);
        else d_xu.upa(xu, sA);
        const double* xu_d = build ? d_x.p : d_xu.p;
#if CUDART_VERSION >= 12040
        if (a2.cond) {
            auto& cl = h.cl;
            auto& b = h.a2b;
            a2.sv[0] = a2.nitems, a2.sv[1] = a2.nm, a2.sv[2] = a2.nall, a2.svt = a2.ntrip;
            if (cl.N != N) cl.tree(N, sA);
            a2.x0s.keep(3 * (size_t)N), a2.xud.keep(3 * (size_t)N), a2.m2.keep(1);
            CK(cudaMemcpyAsync(a2.x0s.p, a2.x0d.p, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, sA));
            double I[9] = {0};
            if (per) cpair::unwrap_inv(L, I);
            cpair::Mat9 Lm, Im;
            std::copy(L, L + 9, Lm.v), std::copy(I, I + 9, Im.v);
            std::vector<unsigned char> k;
            for (long long v : {(long long)N, (long long)cm.rank, (long long)cm.size, (long long)per, b.cimg, b.ctrip, b.cm, b.citem}) key_add(k, v);
            key_add(k, h.atm_skin), key_add(k, cut.d3), key_add(k, Lm), key_add(k, Im);
            for (const void* p : {(const void*)d_x.p, (const void*)d_sp.p, (const void*)a2.x0d.p, (const void*)a2.xud.p, (const void*)a2.m2.p,
                                  (const void*)bs, (const void*)cl.key.p, (const void*)cl.key2.p, (const void*)cl.ival.p, (const void*)std::min(cl.perm.p, cl.perm2.p),
                                  (const void*)std::max(cl.perm.p, cl.perm2.p), (const void*)cl.rank.p, (const void*)cl.axis.p, (const void*)cl.ext.p, (const void*)cl.scp.p,
                                  (const void*)cl.sa2.p, (const void*)cl.lo.p, (const void*)cl.hi.p, (const void*)cl.ctr.p, (const void*)cl.hd.p,
                                  (const void*)cl.tmp.b.p, (const void*)b.cnt.p, (const void*)b.ioff.p, (const void*)b.pA.p, (const void*)b.tcnt.p,
                                  (const void*)b.toff.p, (const void*)b.gk.p, (const void*)b.klz.p, (const void*)b.kyz.p, (const void*)b.k3.p,
                                  (const void*)b.k3s.p, (const void*)b.gkp.p, (const void*)b.gks.p, (const void*)b.gu.p, (const void*)b.u.p,
                                  (const void*)b.wc.p, (const void*)b.wpre.p, (const void*)b.img.p, (const void*)b.tr.p, (const void*)b.skey.p,
                                  (const void*)b.skey2.p, (const void*)b.wkey.p, (const void*)b.wkey2.p, (const void*)b.ival.p, (const void*)b.perm1.p,
                                  (const void*)b.perm.p, (const void*)b.nfar.p, (const void*)b.gcnt.p, (const void*)b.gs.p, (const void*)b.nk.p,
                                  (const void*)b.ioff2.p, (const void*)b.iid.p, (const void*)b.iid2.p, (const void*)b.nsel.p, (const void*)b.capg.p,
                                  (const void*)b.it0.p, (const void*)b.it1.p, (const void*)b.flag.p, (const void*)b.tmp.b.p, (const void*)a2.items.p,
                                  (const void*)a2.trips.p, (const void*)a2.mkey.p, (const void*)a2.mask.p, (const void*)a2.slot.p, (const void*)a2.ctr.p})
                key_add(k, p);
            int mine = 0;
            a2.cg.run(
                k, sA,
                [&](cudaGraphConditionalHandle hc) {
                    CK(cudaMemsetAsync(a2.m2.p, 0, 8, sA));
                    cpair::k_unwrap<<<(N + 127) / 128, 128, 0, sA>>>(N, per, Lm, Im, d_x.p, a2.x0d.p, a2.xud.p, a2.m2.p);
                    k_skin<<<1, 1, 0, sA>>>(a2.m2.p, h.atm_skin, &bs->over, bs->disp + 1, hc);
                },
                [&] {
                    cl.build(N, d_x.p, d_sp.p, sA);
                    b.build(cl, d_x.p, per, L, h.atm_skin, cm.rank, cm.size, sA, a2.items, a2.trips, a2.mkey, a2.mask, mine, false, bs);
                    CK(cudaMemcpyAsync(a2.slot.p, cl.sa2.p, (size_t)cl.nc * atm2::W * 4, cudaMemcpyDeviceToDevice, sA));
                    CK(cudaMemcpyAsync(a2.ctr.p, cl.ctr.p, 3 * (size_t)cl.nc * 8, cudaMemcpyDeviceToDevice, sA));
                    CK(cudaMemcpyAsync(a2.x0d.p, d_x.p, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, sA));
                    CK(cudaMemcpyAsync(a2.xud.p, d_x.p, 3 * (size_t)N * 8, cudaMemcpyDeviceToDevice, sA));
                    k_built<<<1, 1, 0, sA>>>(&bs->built, 2);
                });
            a2.nitems = (int)b.citem, a2.nm = (int)b.cm, a2.nall = (int)b.citem, a2.all = cm.size == 1 ? a2.items.p : b.it1.p;
            xu_d = a2.xud.p;
            a2c = true;
        }
#endif
        Spec SI = S;
        SI.refc6 = d_id.p;
        k_weights<<<(N + 127) / 128, 128, 0, sA>>>(N, d_sp.p, SI, cn.p, nullptr, nullptr, nullptr, vdI.p, nullptr);
        const int NS = a2.nc * atm2::W, nm = a2.nm;
        DBuf<float4> ph(NS), pl(NS);
        DBuf<float> vec((size_t)a2.sf.K * NS);
        atm2::k_atm2_pack<<<(NS + 127) / 128, 128, 0, sA>>>(NS, ns, a2.slot.p, d_sp.p, d_nref.p, xu_d, a2.ctr.p, gw0.p, vdI.p, v0.p, ph.p, pl.p, vec.p,
                                                           a2.sf);
        CK(cudaEventRecord(h.evP, sA));
        atm_pre = true;
        atm2::Lat lt;
        std::copy(L, L + 9, lt.L);
        if (nm) atm2::k_atm2_mask<<<(nm * atm2::W + 127) / 128, 128, 0, sA>>>(nm, a2.mkey.p, a2.slot.p, xu_d, lt, cut.d3 * cut.d3, a2.mask.p);
        atm2::Args A{a2.items.p, a2.trips.p, a2.mask.p, ph.p, pl.p, vec.p, a2.slot.p, NS, atm_acc.p, atm_acc.p + 3 * (size_t)N,
                     atm_acc.p + 4 * (size_t)N + 11, atm_acc.p + 4 * (size_t)N + 10, nullptr, a2.sf, 10};
        const atm2::KFn kern = h.atm_prec == 2 ? atm2::kfn<true, false, false>(a2.sf.nrm) : atm2::kfn<false, false, false>(a2.sf.nrm);
        const size_t shb = atm2::sh_bytes(a2.sf.K);
        CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shb));
        if (a2.nitems) kern<<<a2.nitems, atm2::W * atm2::NW, shb, sA>>>(A, {});
        CK(cudaGetLastError());
        h.work[2] = a2.ntrip;
    } else if (atm_on) {
        hostx();
        std::vector<int> slot;
        std::vector<AtmItem> mine;
        h.work[2] = (double)atm_tiles(x, N, per, L, cut.d3, cm.rank, cm.size, slot, mine);
        d_slot.upa(slot, sA);
        d_items.upa(mine, sA);
        AtmArgs P{d_x.p, d_sp.p, d_slot.p, gw0.p, v0.p, vd0.p, d_r4r2.p, ns, D, d_items.p, atm_acc.p, atm_acc.p + 3 * (size_t)N,
                  atm_acc.p + 4 * (size_t)N, atm_acc.p + 4 * (size_t)N + 10, cut.d3 * cut.d3};
        if (!mine.empty()) {
            if (h.atm_prec == 0) k_atm<0><<<(unsigned)mine.size(), 32, ATM_SMEM, sA>>>(P);
            else if (h.atm_prec == 1) k_atm<1><<<(unsigned)mine.size(), 32, ATM_SMEM, sA>>>(P);
            else k_atm<2><<<(unsigned)mine.size(), 32, ATM_SMEM, sA>>>(P);
        }
#ifdef CUDAD4_ATM_DIAG
        if (cm.size == 1 && !mine.empty()) k_atm_diag<<<(unsigned)mine.size(), 128, 0, sA>>>(P, dgG.p, dgfb.p, dgcb.p, N);
#endif
        CK(cudaGetLastError());
    }
}
