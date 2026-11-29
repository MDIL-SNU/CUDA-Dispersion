
#if CUDAD3_PREC == 0
static void n3_prepare(CudaD3* h, const double* L, int N) {
    const Geom& g = h->gc;
    double a[3][3];
    for (int d = 0; d < 3; ++d)
        for (int k = 0; k < 3; ++k) a[d][k] = L[3 * d + k];
    auto dot = [&](int i, int j) {
        return a[i][0] * a[j][0] + a[i][1] * a[j][1] + a[i][2] * a[j][2];
    };
    auto cross = [](const double* u, const double* v, double* w) {
        w[0] = u[1] * v[2] - u[2] * v[1];
        w[1] = u[2] * v[0] - u[0] * v[2];
        w[2] = u[0] * v[1] - u[1] * v[0];
    };
    double c12[3], c20[3], c01[3];
    cross(a[1], a[2], c12);
    cross(a[2], a[0], c20);
    cross(a[0], a[1], c01);
    double V = std::fabs(a[0][0] * c12[0] + a[0][1] * c12[1] + a[0][2] * c12[2]);
    auto nrm = [](const double* w) {
        return std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    };
    N3Par& P = h->n3p;
    P.sp0 = (float)(V / nrm(c12) / g.n0);
    P.sp1 = (float)(V / nrm(c20) / g.n1);
    P.sp2 = (float)(V / nrm(c01) / g.n2);
    P.ortho = (std::fabs(dot(0, 1)) < 1e-9 * std::sqrt(dot(0, 0) * dot(1, 1)) &&
               std::fabs(dot(1, 2)) < 1e-9 * std::sqrt(dot(1, 1) * dot(2, 2)) &&
               std::fabs(dot(0, 2)) < 1e-9 * std::sqrt(dot(0, 0) * dot(2, 2)))
                  ? 1
                  : 0;
    double R = std::sqrt(h->cnthr_au2) + 1e-3;
    P.R2 = (float)(R * R);
    P.box2 = (float)(h->cnthr_au2 * (1.0 + 1e-5));
    if (!h->n3_bpsm) {
        int a1 = 0, a2 = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &a1, h->cn_fd3 ? k_cn_n3<true> : k_cn_n3<false>, N3_WPB * 32, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &a2, h->cn_fd3 ? k_cngrad_n3<true> : k_cngrad_n3<false>, N3_WPB * 32, 0);
        h->n3_bpsm = std::max(1, std::min(a1, a2));
    }
    long long ngest = (long long)N / 32 + (long long)g.n1 * g.n2 + 1;
    long long ncand = (2LL * g.m0 + 2) * (2LL * g.m1 + 1) * (2LL * g.m2 + 1);
    const double ipw = N < 4000 ? 3.0 : 6.0;
    const long long S = (long long)std::ceil(ipw * N3_ITEM_WARPS / (double)ngest);
    P.S = (int)std::max(1LL, std::min(S, ncand));
    h->n3_S = P.S;
    const long long wr = (long long)N3_WPB * h->nranks;
    h->n3_grid = (int)std::max(1LL, std::min((long long)h->sms * h->n3_bpsm,
                                             (ngest * P.S + wr - 1) / wr));
}

int n3_setup(CudaD3* h, int spsort, bool tagged) {
    const int N = h->N, nb = (N + 255) / 256;
    double* dx = (double*)h->d_x_in.p;
    int* dt = (int*)h->d_type.p;
    double* dc = (double*)h->d_cell.p;
    double* db = (double*)h->d_binv.p;
    int* derr = (int*)h->d_err.p;
    Geom* dgv = (Geom*)h->d_geom_v.p;
    Geom* dgc = (Geom*)h->d_geom_c.p;
    float4* xf = (float4*)h->d_x.p;
    unsigned long long* key = (unsigned long long*)h->d_key.p;
    int* idx = (int*)h->d_idx.p;
    const int ncv = h->gv.n0 * h->gv.n1 * h->gv.n2,
              ncc = h->gc.n0 * h->gc.n1 * h->gc.n2;
    int nrow = h->gc.n1 * h->gc.n2, ngmax = N / 32 + nrow + 1;
    int* rows = (int*)h->d_n3row.p;
    int2* grp = (int2*)h->d_n3grp.p;
    N3Zero z = {{(int*)h->d_cstart_v.p, (int*)h->d_cend_v.p, (int*)h->d_cstart_c.p,
                 (int*)h->d_cend_c.p, rows, (int*)h->d_n3acc.p,
                 h->cp_on ? (int*)h->cp_fb.p : nullptr, nullptr},
                {ncv, ncv, ncc, ncc, 2 * nrow, (4 * N + 6) * 2 + 4, h->cp_on, 0}};
    k_n3_zero<<<std::max(1, std::min((8 * N + 255) / 256, 2 * h->sms)), 256, 0,
                h->st>>>(z);
    unsigned long long* key2 = (unsigned long long*)h->d_key2.p;
    int* perm = nullptr;
    if (tagged) {
        perm = (int*)h->d_cperm.p;
        k_iota<<<nb, 256, 0, h->st>>>(N, (int*)key2);
        const unsigned* tag = (const unsigned*)h->d_tag.p;
        unsigned* stag = (unsigned*)h->d_skey.p;
        size_t bytes = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, tag, stag,
                                           (const int*)key2, perm, N, 0, 32, h->st));
        void* t = h->d_tmp.get(bytes + 256);
        CK(cub::DeviceRadixSort::SortPairs(t, bytes, tag, stag, (const int*)key2, perm,
                                           N, 0, 32, h->st));
    }
    k_n3_bin2<<<nb, 256, 0, h->st>>>(N, dx, dt, h->nt, 1.0 / AU_TO_ANG, dc, db, dgv,
                                     dgc, spsort, perm, xf, (float4*)h->d_xl.p, key,
                                     key2, idx, derr);
    if (build_grid(h, h->gv, grid_bufs_v(h), h->nblk_v, h->grid_v, h->omode_v,
                   spsort ? 24 : 32))
        return -1;
    if (build_grid(h, h->gc, grid_bufs_c(h), h->nblk_c, h->grid_c, h->omode_c, 24,
                   key2))
        return -1;
    k_n3_rows<<<nb, 256, 0, h->st>>>(N, (const unsigned long long*)h->d_skey.p,
                                     h->gc.n0, rows, rows + nrow);
    k_n3_groups<<<1, 1024, 0, h->st>>>(nrow, rows, rows + nrow, h->n3_S, grp,
                                       (int*)(grp + ngmax));
    return 0;
}

static int n3_run_cn(CudaD3* h) {
    int N = h->N, nrow = h->gc.n1 * h->gc.n2, ngmax = N / 32 + nrow + 1;
    unsigned long long* acc = (unsigned long long*)h->d_n3acc.p;
    int* counter = (int*)(acc + 4 * N + 6);
    const int2* grp = (const int2*)h->d_n3grp.p;
    auto kern = h->cn_fd3 ? k_cn_n3<true> : k_cn_n3<false>;
    kern<<<h->n3_grid, N3_WPB * 32, 0, h->st>>>(
        h->gc, h->n3p, (const int*)(grp + ngmax), grp,
        (const unsigned long long*)h->d_skey.p, (const int*)h->d_cstart_c.p,
        (const int*)h->d_cend_c.p, (const float4*)h->d_r1_c.p,
        (const float4*)h->d_r1l_c.p, (const real2*)h->d_rc_c.p, (float)h->cnthr_au2, (float)h->cn_rcut, acc,
        counter, h->rank, h->nranks);
    if (comm_sum(h, acc, N)) return -1;
    k_n3_cn_fin<<<(N + 255) / 256, 256, 0, h->st>>>(N, (const int*)h->d_sidx_c.p,
                                                    acc, (double*)h->d_cn.p);
    return 0;
}

static int n3_run_cngrad(CudaD3* h) {
    int N = h->N, nrow = h->gc.n1 * h->gc.n2, ngmax = N / 32 + nrow + 1;
    unsigned long long* acc = (unsigned long long*)h->d_n3acc.p;
    int* counter = (int*)(acc + 4 * N + 6);
    const int2* grp = (const int2*)h->d_n3grp.p;
    auto kern = h->cn_fd3 ? k_cngrad_n3<true> : k_cngrad_n3<false>;
    kern<<<h->n3_grid, N3_WPB * 32, 0, h->st>>>(
        h->gc, h->n3p, (const int*)(grp + ngmax), grp,
        (const unsigned long long*)h->d_skey.p, (const int*)h->d_cstart_c.p,
        (const int*)h->d_cend_c.p, (const float4*)h->d_r1_c.p,
        (const float4*)h->d_r1l_c.p, (const real2*)h->d_rc_c.p, (float)h->cnthr_au2, (float)h->cn_rcut, acc + N,
        acc + 4 * N, counter + 1, h->rank, h->nranks);
    if (comm_sum(h, acc + N, 3 * (size_t)N + 6)) return -1;
    const unsigned long long* cpvir =
        h->cp_on ? (const unsigned long long*)h->cp_acc.p + 5 * (size_t)h->cp_np
                 : nullptr;
    k_n3_f_fin<<<(N + 255) / 256, 256, 0, h->st>>>(
        N, (const int*)h->d_sidx_c.p, acc + N, (double*)h->d_F.p, acc + 4 * N,
        (double*)h->d_vir.p, cpvir);
    return 0;
}

const int* n3_perm(CudaD3* h) {
    return h->tagged ? (const int*)h->d_cperm.p : nullptr;
}

int n3_stage(CudaD3* h, double* F, double* eatom, double*& Fo, double*& eo) {
    const int nown = h->out_end - h->out_begin;
    size_t need = (size_t)nown * 32;
    if (need > h->stage_cap) {
        if (h->stage) cudaFreeHost(h->stage);
        if (cudaHostAlloc((void**)&h->stage, need, cudaHostAllocMapped) !=
            cudaSuccess) {
            h->stage = nullptr;
            h->stage_cap = 0;
            return fail(h, "cuda-d3: pinned staging");
        }
        h->stage_cap = need;
    }
    double* sd = nullptr;
    CK(cudaHostGetDevicePointer((void**)&sd, h->stage, 0));
    Fo = F ? sd : nullptr;
    eo = eatom ? sd + 3 * (size_t)nown : nullptr;
    return 0;
}

static int n3_end(CudaD3* h, double* E, double* F, double* virial, double* eatom) {
    const int nown = h->out_end - h->out_begin;
    const double fconv = AU_TO_EV / AU_TO_ANG;
    double* Fo = F;
    double* eo = eatom;
    if ((F || eatom) && n3_stage(h, F, eatom, Fo, eo)) return -1;
    double* part = (double*)h->d_n3out.p;
    unsigned* done = (unsigned*)(part + N3_OUTB);
    if (!h->n3_out_init) {
        CK(cudaMemsetAsync(done, 0, 4, h->st));
        h->n3_out_init = 1;
    }
    k_n3_out<<<N3_OUTB, 256, 0, h->st>>>(
        h->N, h->out_begin, nown, (const double*)h->d_F.p, fconv, Fo,
        (const double*)h->d_Eat.p, AU_TO_EV, eo, n3_perm(h), part, done,
        (const double*)h->d_vir.p, (const int*)h->d_err.p, h->mail_d);
    if (h->defer && end_flags(h)) return -1;
    cudaEventRecord(h->ev[6], h->st);
    CK(cudaStreamSynchronize(h->st));
    CK(cudaGetLastError());
    if (h->defer && check_flags(h)) return -1;
    if (h->redo) return 0;
    if (F) memcpy(F, h->stage, (size_t)nown * 24);
    if (eatom) memcpy(eatom, h->stage + 3 * (size_t)nown, (size_t)nown * 8);
    const volatile double* m = h->mail;
    if (m[7] != 0.0) {
        h->began = false;
        if ((int)m[7] & 2) return fail(h, "cuda-d3: an atom type outside 1..ntypes");
        return fail(
            h,
            "cuda-d3: an atom lies outside the box along a non-periodic direction");
    }
    const double zero[7] = {0, 0, 0, 0, 0, 0, 0};
    const volatile double* ev = h->rank == 0 ? m : zero;
    if (E) *E = ev[0] * AU_TO_EV;
    if (virial) virial9(ev + 1, virial);
    store_timings(h);
    h->began = false;
    return 0;
}
#endif
