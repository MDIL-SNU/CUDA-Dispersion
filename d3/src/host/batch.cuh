
static int make_bgeom(const double* cell_ang, const int* pbc, BGeom& g,
                      double* cellinfo) {
    double L[9];
    for (int k = 0; k < 9; ++k) L[k] = cell_ang[k] / AU_TO_ANG;
    double det = L[0] * (L[4] * L[8] - L[5] * L[7]) -
                 L[1] * (L[3] * L[8] - L[5] * L[6]) +
                 L[2] * (L[3] * L[7] - L[4] * L[6]);
    if (std::fabs(det) < 1e-12) return -1;
    double b[9] = {
        (L[4] * L[8] - L[5] * L[7]) / det, (L[5] * L[6] - L[3] * L[8]) / det,
        (L[3] * L[7] - L[4] * L[6]) / det, (L[7] * L[2] - L[8] * L[1]) / det,
        (L[8] * L[0] - L[6] * L[2]) / det, (L[6] * L[1] - L[7] * L[0]) / det,
        (L[1] * L[5] - L[2] * L[4]) / det, (L[2] * L[3] - L[0] * L[5]) / det,
        (L[0] * L[4] - L[1] * L[3]) / det};
    for (int k = 0; k < 9; ++k) {
        cellinfo[k] = L[k];
        cellinfo[9 + k] = b[k];
    }
    for (int d = 0; d < 3; ++d) cellinfo[18 + d] = pbc[d] ? 1.0 : 0.0;
    auto cross = [](const double* u, const double* v, double* w) {
        w[0] = u[1] * v[2] - u[2] * v[1];
        w[1] = u[2] * v[0] - u[0] * v[2];
        w[2] = u[0] * v[1] - u[1] * v[0];
    };
    auto dot = [](const double* u, const double* v) {
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    };
    double h[3];
    for (int d = 0; d < 3; ++d) {
        double c[3];
        cross(L + 3 * ((d + 1) % 3), L + 3 * ((d + 2) % 3), c);
        h[d] = std::fabs(det) / std::sqrt(dot(c, c));
    }
    int d0 = -1;
    for (int d = 0; d < 3; ++d)
        if (pbc[d] && (d0 < 0 || h[d] < h[d0])) d0 = d;
    if (d0 < 0) d0 = 0;
    int d1 = (d0 + 1) % 3, d2 = (d0 + 2) % 3;
    const double *a0 = L + 3 * d0, *a1 = L + 3 * d1, *a2 = L + 3 * d2;
    double n1[3], n2[3];
    cross(a2, a0, n1);
    cross(a0, a1, n2);
    double s1 = dot(n1, a1), s2 = dot(n2, a2);
    for (int k = 0; k < 3; ++k) {
        n1[k] /= s1;
        n2[k] /= s2;
    }
    auto set4 = [](real4& r, const double* v) {
        r.x = (real)v[0];
        r.y = (real)v[1];
        r.z = (real)v[2];
        r.w = 0;
    };
    set4(g.a0, a0);
    set4(g.a1, a1);
    set4(g.a2, a2);
    set4(g.bn1, n1);
    set4(g.bn2, n2);
    auto setl = [](float4& l, const real4& r, const double* v) {
        l = make_float4((float)(v[0] - r.x), (float)(v[1] - r.y), (float)(v[2] - r.z), 0.f);
    };
    setl(g.l0, g.a0, a0);
    setl(g.l1, g.a1, a1);
    setl(g.l2, g.a2, a2);
    g.inv_h1 = (real)std::sqrt(dot(n1, n1));
    g.inv_h2 = (real)std::sqrt(dot(n2, n2));
    double a00 = dot(a0, a0);
    g.a00 = (real)a00;
    g.inv_a00 = (real)(1.0 / a00);
    g.p0 = pbc[d0] ? 1 : 0;
    g.p1 = pbc[d1] ? 1 : 0;
    g.p2 = pbc[d2] ? 1 : 0;
    return 0;
}

static int batch_sizes(CudaD3* h, int B, const int* nat, const int* type,
                       std::vector<long long>& aoff) {
    if (B < 0) return fail(h, "cuda-d3: negative structure count");
    aoff.assign(B + 1, 0);
    for (int b = 0; b < B; ++b) {
        if (nat[b] < 0) return fail(h, "cuda-d3: negative atom count in the batch");
        aoff[b + 1] = aoff[b] + nat[b];
    }
    for (long long k = 0; k < aoff[B]; ++k)
        if (type[k] < 1 || type[k] > h->nt)
            return fail(h, "cuda-d3: an atom type outside 1..ntypes");
    return 0;
}

struct BatchIn {
    std::vector<BGeom> geom;
    std::vector<double> cinfo;
    std::vector<long long> poff;
    std::vector<double> hx;
    std::vector<int> htype, a2b;
    int Nc = 0;
};

static int pack_batch(int nb, const int* idx, const int* nat, const long long* aoff,
                      const double* x, const int* type, const double* cell,
                      const int* pbc, BatchIn& in) {
    in.geom.resize(nb);
    in.cinfo.resize((size_t)nb * 21);
    in.poff.assign(nb + 1, 0);
    int Nc = 0;
    for (int k = 0; k < nb; ++k) Nc += nat[idx[k]];
    in.Nc = Nc;
    in.hx.resize(x ? (size_t)Nc * 3 : 0);
    in.htype.resize(Nc);
    in.a2b.resize(Nc);
    int at = 0;
    for (int k = 0; k < nb; ++k) {
        int b = idx[k], n = nat[b];
        if (make_bgeom(cell + 9 * b, pbc + 3 * b, in.geom[k],
                       in.cinfo.data() + 21 * k))
            return -1;
        in.geom[k].atom_off = at;
        in.geom[k].nat = n;
        in.geom[k].pair_off = in.poff[k];
        in.poff[k + 1] = in.poff[k] + (long long)n * (n + 1) / 2;
        if (x) memcpy(in.hx.data() + 3 * at, x + 3 * aoff[b], (size_t)n * 24);
        memcpy(in.htype.data() + at, type + aoff[b], (size_t)n * 4);
        for (int a = 0; a < n; ++a) in.a2b[at + a] = k;
        at += n;
    }
    return 0;
}

static void unpack_batch(int nb, const int* idx, const int* nat,
                         const long long* aoff, const double* hE, const double* hvir,
                         const double* hF, double* E, double* F, double* virial) {
    const double fconv = AU_TO_EV / AU_TO_ANG;
    int at = 0;
    for (int k = 0; k < nb; ++k) {
        int b = idx[k], n = nat[b];
        E[b] = hE[k] * AU_TO_EV;
        for (int a = 0; a < 3 * n; ++a) F[3 * aoff[b] + a] = hF[3 * at + a] * fconv;
        virial9(hvir + 6 * k, virial + 9 * b);
        at += n;
    }
}

static int batch_kernels(CudaD3* h, int nb, int Nc, long long Q, const BatchIn& in) {
    const double* dx = (const double*)h->db_x.p;
    const int* dtype = (const int*)h->db_type.p;
    const int* da2b = (const int*)h->db_a2b.p;
    const double* dcell = (const double*)h->db_cell.p;
    const BGeom* dgeom = (const BGeom*)h->db_geom.p;
    const long long* dpoff = (const long long*)h->db_poff.p;
    real4* xf = (real4*)h->db_xf.get((size_t)Nc * sizeof(real4));
    float4* xl = CUDAD3_PREC == 0 ? (float4*)h->db_xl.get((size_t)Nc * 16) : nullptr;
    double* rec = (double*)h->db_rec.get((size_t)Q * BREC * 8);
    double* cn = (double*)h->db_cn.get((size_t)Nc * 8);
    real4* w2 = (real4*)h->db_w2.get((size_t)Nc * sizeof(real4));
    real4* w3 = (real4*)h->db_w3.get((size_t)Nc * sizeof(real4));
    real* dw = (real*)h->db_dw.get((size_t)Nc * (MAXC + 1) * sizeof(real));
    real* dedcn = (real*)h->db_dedcn.get((size_t)Nc * sizeof(real));
    double* dF = (double*)h->db_F.get((size_t)Nc * 24);
    double* dE = (double*)h->db_E.get((size_t)nb * 8);
    double* dvir = (double*)h->db_vir.get((size_t)nb * 48);
    int nba = (Nc + 255) / 256;
    unsigned nbq = (unsigned)((Q + BTPB - 1) / BTPB);
    kb_prep<<<nba, 256, 0, h->st>>>(Nc, dx, dtype, da2b, dcell, 1.0 / AU_TO_ANG, xf,
                                    xl);
    cudaEventRecord(h->ev[1], h->st);
    (h->cn_fd3 ? kb_cn<true> : kb_cn<false>)<<<nbq, BTPB, 0, h->st>>>(
        Q, dgeom, dpoff, nb, xf, xl, (const real*)h->d_rcov.p, (real)h->cnthr_au2,
        (real)h->cn_rcut, rec);
    kb_reduce_cn<<<nba, 256, 0, h->st>>>(Nc, da2b, dgeom, rec, cn);
    cudaEventRecord(h->ev[2], h->st);
    k_weights<<<nba, 256, 0, h->st>>>(Nc, cn, dtype, (const double*)h->d_cnref.p,
                                      (const int*)h->d_mxc.p, w2, w3, dw, 0, nullptr,
                                      nullptr);
    const bool atm = atm_batch(h);
    if (atm) {
        std::vector<int> nat(nb);
        for (int k = 0; k < nb; ++k) nat[k] = in.geom[k].nat;
        if (atm_launch_batch(h, nb, Nc, nat.data(), in.cinfo.data(), cn)) return -1;
    }
    cudaEventRecord(h->ev[3], h->st);
    PairTables tb = pair_tables(h, nullptr, 0, Nc, nullptr);
    if (h->P.damping == 1)
        kb_pair<1><<<nbq, BTPB, 0, h->st>>>(
            Q, dgeom, dpoff, nb, xf, w2, w3, dw, tb, (real)h->rthr_au2,
            (real)h->P.s6, (real)h->P.s8, (real)h->P.alp6, (real)h->P.alp8, rec);
    else if (h->P.damping == 3)
        kb_pair<3><<<nbq, BTPB, 0, h->st>>>(
            Q, dgeom, dpoff, nb, xf, w2, w3, dw, tb, (real)h->rthr_au2,
            (real)h->P.s6, (real)h->P.s8, (real)h->P.alp6, (real)h->P.alp8, rec);
    else
        kb_pair<0><<<nbq, BTPB, 0, h->st>>>(
            Q, dgeom, dpoff, nb, xf, w2, w3, dw, tb, (real)h->rthr_au2,
            (real)h->P.s6, (real)h->P.s8, (real)h->P.alp6, (real)h->P.alp8, rec);
    kb_reduce_atoms<<<nba, 256, 0, h->st>>>(Nc, da2b, dgeom, rec, dF, dedcn, 0);
    kb_reduce_struct<<<nb, 256, 0, h->st>>>(dpoff, rec, dE, dvir, 0);
    if (atm) {
        CK(cudaStreamWaitEvent(h->st, h->ev_atm[1], 0));
        k_atm_dedcn<<<nba, 256, 0, h->st>>>(Nc, nullptr, h->atm_out.acc + 3 * (size_t)Nc,
                                            dedcn);
    }
    cudaEventRecord(h->ev[4], h->st);
    (h->cn_fd3 ? kb_cngrad<true> : kb_cngrad<false>)<<<nbq, BTPB, 0, h->st>>>(
        Q, dgeom, dpoff, nb, xf, xl, (const real*)h->d_rcov.p, dedcn,
        (real)h->cnthr_au2, (real)h->cn_rcut, rec);
    kb_reduce_atoms<<<nba, 256, 0, h->st>>>(Nc, da2b, dgeom, rec, dF, nullptr, 1);
    kb_reduce_struct<<<nb, 256, 0, h->st>>>(dpoff, rec, dE, dvir, 1);
    if (atm)
        k_atm_bout<<<(std::max(Nc, nb) + 255) / 256, 256, 0, h->st>>>(
            Nc, nb, h->atm_out.acc, dF, dE, dvir);
    cudaEventRecord(h->ev[5], h->st);
    CK(cudaGetLastError());
    return 0;
}

static int batch_pass(CudaD3* h, int nb, const int* idx, const int* nat,
                      const long long* aoff, const double* x, const int* type,
                      const double* cell, const int* pbc, double* E, double* F,
                      double* virial) {
    BatchIn in;
    if (pack_batch(nb, idx, nat, aoff, x, type, cell, pbc, in))
        return fail(h, "cuda-d3: singular cell in the batch");
    const int Nc = in.Nc;
    long long Q = in.poff[nb];
    cudaEventRecord(h->ev[0], h->st);
    double* dx = (double*)h->db_x.get((size_t)Nc * 24);
    int* dtype = (int*)h->db_type.get((size_t)Nc * 4);
    int* da2b = (int*)h->db_a2b.get((size_t)Nc * 4);
    double* dcell = (double*)h->db_cell.get((size_t)nb * 21 * 8);
    BGeom* dgeom = (BGeom*)h->db_geom.get((size_t)nb * sizeof(BGeom));
    long long* dpoff = (long long*)h->db_poff.get((size_t)(nb + 1) * 8);
    CK(cudaMemcpyAsync(dx, in.hx.data(), (size_t)Nc * 24, cudaMemcpyHostToDevice,
                       h->st));
    CK(cudaMemcpyAsync(dtype, in.htype.data(), (size_t)Nc * 4,
                       cudaMemcpyHostToDevice, h->st));
    CK(cudaMemcpyAsync(da2b, in.a2b.data(), (size_t)Nc * 4, cudaMemcpyHostToDevice,
                       h->st));
    CK(cudaMemcpyAsync(dcell, in.cinfo.data(), (size_t)nb * 21 * 8,
                       cudaMemcpyHostToDevice, h->st));
    CK(cudaMemcpyAsync(dgeom, in.geom.data(), (size_t)nb * sizeof(BGeom),
                       cudaMemcpyHostToDevice, h->st));
    CK(cudaMemcpyAsync(dpoff, in.poff.data(), (size_t)(nb + 1) * 8,
                       cudaMemcpyHostToDevice, h->st));
    cudaEventRecord(h->ev[7], h->st);
    if (batch_kernels(h, nb, Nc, Q, in)) return -1;
    std::vector<double> hE(nb), hvir((size_t)nb * 6), hF((size_t)Nc * 3);
    CK(cudaMemcpyAsync(hE.data(), h->db_E.p, (size_t)nb * 8, cudaMemcpyDeviceToHost,
                       h->st));
    CK(cudaMemcpyAsync(hvir.data(), h->db_vir.p, (size_t)nb * 48,
                       cudaMemcpyDeviceToHost, h->st));
    CK(cudaMemcpyAsync(hF.data(), h->db_F.p, (size_t)Nc * 24, cudaMemcpyDeviceToHost,
                       h->st));
    cudaEventRecord(h->ev[6], h->st);
    CK(cudaStreamSynchronize(h->st));
    CK(cudaGetLastError());
    unpack_batch(nb, idx, nat, aoff, hE.data(), hvir.data(), hF.data(), E, F,
                 virial);
    add_timings(h);
    return 0;
}

static int batch_pass_device(CudaD3* h, int nb, const int* idx, const int* nat,
                             const long long* aoff, const double* x, const int* type,
                             const double* cell, const int* pbc, double* E, double* F,
                             double* virial) {
    BatchIn in;
    if (pack_batch(nb, idx, nat, aoff, nullptr, type, cell, pbc, in))
        return fail(h, "cuda-d3: singular cell in the batch");
    const int Nc = in.Nc;
    long long Q = in.poff[nb];
    std::vector<long long> src(Nc);
    for (int k = 0, at = 0; k < nb; ++k)
        for (int a = 0; a < nat[idx[k]]; ++a) src[at++] = aoff[idx[k]] + a;
    cudaEventRecord(h->ev[0], h->st);
    double* dx = (double*)h->db_x.get((size_t)Nc * 24);
    int* dtype = (int*)h->db_type.get((size_t)Nc * 4);
    int* da2b = (int*)h->db_a2b.get((size_t)Nc * 4);
    double* dcell = (double*)h->db_cell.get((size_t)nb * 21 * 8);
    BGeom* dgeom = (BGeom*)h->db_geom.get((size_t)nb * sizeof(BGeom));
    long long* dpoff = (long long*)h->db_poff.get((size_t)(nb + 1) * 8);
    long long* dsrc = (long long*)h->dbd_src.get((size_t)Nc * 8);
    int* didx = (int*)h->dbd_idx.get((size_t)nb * 4);
    CK(cudaMemcpyAsync(dsrc, src.data(), (size_t)Nc * 8, cudaMemcpyHostToDevice,
                       h->st));
    CK(cudaMemcpyAsync(didx, idx, (size_t)nb * 4, cudaMemcpyHostToDevice, h->st));
    CK(cudaMemcpyAsync(dtype, in.htype.data(), (size_t)Nc * 4,
                       cudaMemcpyHostToDevice, h->st));
    CK(cudaMemcpyAsync(da2b, in.a2b.data(), (size_t)Nc * 4, cudaMemcpyHostToDevice,
                       h->st));
    CK(cudaMemcpyAsync(dcell, in.cinfo.data(), (size_t)nb * 21 * 8,
                       cudaMemcpyHostToDevice, h->st));
    CK(cudaMemcpyAsync(dgeom, in.geom.data(), (size_t)nb * sizeof(BGeom),
                       cudaMemcpyHostToDevice, h->st));
    CK(cudaMemcpyAsync(dpoff, in.poff.data(), (size_t)(nb + 1) * 8,
                       cudaMemcpyHostToDevice, h->st));
    kb_gather_x<<<(Nc + 255) / 256, 256, 0, h->st>>>(Nc, dsrc, x, dx);
    cudaEventRecord(h->ev[7], h->st);
    if (batch_kernels(h, nb, Nc, Q, in)) return -1;
    kb_unpack<<<(std::max(Nc, nb) + 255) / 256, 256, 0, h->st>>>(
        Nc, nb, dsrc, didx, (const double*)h->db_E.p, (const double*)h->db_vir.p,
        (const double*)h->db_F.p, AU_TO_EV / AU_TO_ANG, E, F, virial);
    cudaEventRecord(h->ev[6], h->st);
    CK(cudaGetLastError());
    return 0;
}
