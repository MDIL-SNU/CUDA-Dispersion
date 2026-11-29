
int set_s9(CudaD3* h, double s9) {
    if (!std::isfinite(s9)) return fail(h, "cuda-d3: s9 must be a finite number");
    if (s9 != 0.0 && h->P.damping == 4)
        return fail(h,
                    "cuda-d3: the three-body term (s9 != 0) needs D3 damping (damp_zero, "
                    "damp_bj, damp_zerom or damp_bjm), DFT-D2 has none");
    h->s9 = s9;
    return 0;
}

int atm_init(CudaD3* h) {
    if (!h->atm) {
        h->atm = d3atm_create();
        CK(cudaStreamCreateWithFlags(&h->st_atm, cudaStreamNonBlocking));
        for (auto& e : h->ev_atm) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    if (!h->atm_tab) {
        CK(cudaStreamSynchronize(h->st_atm));
        const D3AtmSpecies sp{h->nt, h->h_mxc.data(), h->hd_cnref.data(), h->hd_c6ref.data(),
                              h->h_c6ref.data(), h->hd_r0ab.data()};
        if (d3atm_species(h->atm, sp, h->err)) return -1;
        CK(cudaStreamSynchronize(cudaStreamLegacy));
        h->atm_tab = true;
    }
    return 0;
}

int atm_launch(CudaD3* h) {
    if (h->s9 == 0.0 || h->atm_stage) return 0;
    D3AtmCall c{};
    c.N = h->N;
    c.x_ang = (const double*)h->d_x_in.p;
    c.inv_ang = 1.0 / AU_TO_ANG;
    c.cell = (const double*)h->d_cell.p;
    c.binv = (const double*)h->d_binv.p;
    c.type = (const int*)h->d_type.p;
    c.tag = h->tagged ? (const int*)h->d_tag.p : nullptr;
    c.cn = (const double*)h->d_cn.p;
    memcpy(c.L, h->h_cell, sizeof c.L);
    c.pbc[0] = h->gv.p0, c.pbc[1] = h->gv.p1, c.pbc[2] = h->gv.p2;
    c.rc2 = h->cnthr_d3;
    c.s9 = h->s9;
    c.rank = h->atm_rank, c.nranks = h->atm_nranks;
    c.fp64 = CUDAD3_PREC >= 2;
    c.nofallback = CUDAD3_NOFALLBACK;
    CK(cudaStreamWaitEvent(h->st_atm, h->ev_atm[0], 0));
    if (d3atm_run(h->atm, h->st_atm, c, h->atm_out, h->err)) return -1;
    CK(cudaEventRecord(h->ev_atm[1], h->st_atm));
    h->atm_stage = 1;
    return 0;
}

int atm_dedcn(CudaD3* h) {
    if (!h->atm_stage) return 0;
    const int N = h->N;
    if (h->atm_stage == 1) {
        CK(cudaStreamWaitEvent(h->st, h->ev_atm[1], 0));
        if (h->atm_nranks > 1 && comm_sum(h, h->atm_out.acc, 4 * (size_t)N + 11, true))
            return -1;
        h->atm_stage = 2;
    }
    if (!h->atm_dedcn && N > 0)
        k_atm_dedcn<<<(N + 255) / 256, 256, 0, h->st>>>(
            N, h->atm_out.perm, h->atm_out.acc + 3 * (size_t)N, (real*)h->d_dedcn.p);
    h->atm_dedcn = true;
    CK(cudaGetLastError());
    return 0;
}

bool atm_batch(const CudaD3* h) { return h->s9 != 0.0 && CUDAD3_PREC < 2 && h->nt <= 8; }

int atm_launch_batch(CudaD3* h, int nb, int Nc, const int* nat, const double* cinfo,
                     const double* cn) {
    if (atm_init(h)) return -1;
    D3AtmBatch b{};
    b.B = nb, b.N = Nc, b.nat = nat;
    b.x_ang = (const double*)h->db_x.p;
    b.inv_ang = 1.0 / AU_TO_ANG;
    b.cinfo = cinfo, b.cinfo_d = (const double*)h->db_cell.p;
    b.type = (const int*)h->db_type.p, b.a2s = (const int*)h->db_a2b.p, b.cn = cn;
    b.rc2 = h->cnthr_d3, b.s9 = h->s9, b.nofallback = CUDAD3_NOFALLBACK;
    CK(cudaEventRecord(h->ev_atm[0], h->st));
    CK(cudaStreamWaitEvent(h->st_atm, h->ev_atm[0], 0));
    if (d3atm_run_batch(h->atm, h->st_atm, b, h->atm_out, h->err)) return -1;
    CK(cudaEventRecord(h->ev_atm[1], h->st_atm));
    return 0;
}

int atm_end(CudaD3* h, const double* eatom) {
    if (!h->atm_stage) return 0;
    if (eatom)
        return fail(h,
                    "cuda-d3: per-atom energies (eatom) are not computed with the "
                    "three-body term (s9 != 0)");
    if (atm_dedcn(h)) return -1;
    const int N = h->N;
    if (N > 0 && h->nown > 0)
        k_atm_out<<<(N + 255) / 256, 256, 0, h->st>>>(
            N, h->own_begin, h->nown, h->atm_out.perm, h->atm_out.acc, (double*)h->d_F.p,
            (double*)h->d_Eat.p, (double*)h->d_vir.p);
    CK(cudaGetLastError());
    return 0;
}
