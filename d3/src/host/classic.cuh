
int classic_setup(CudaD3* h, int spsort, bool tagged) {
    const int N = h->N, nb = (N + 255) / 256;
    double* dx = (double*)h->d_x_in.p;
    int* dt = (int*)h->d_type.p;
    double* dc = (double*)h->d_cell.p;
    double* db = (double*)h->d_binv.p;
    int* derr = (int*)h->d_err.p;
    int* dtag = tagged ? (int*)h->d_tag.p : nullptr;
    Geom* dgv = (Geom*)h->d_geom_v.p;
    Geom* dgc = (Geom*)h->d_geom_c.p;
    float4* xf = (float4*)h->d_x.p;
    float4* xl = CUDAD3_PREC == 0 ? (float4*)h->d_xl.p : nullptr;
    double3* xfd = (double3*)h->d_xd.p;
    unsigned long long* key = (unsigned long long*)h->d_key.p;
    int* idx = (int*)h->d_idx.p;
    if (spsort)
        k_bin_sp<<<nb, 256, 0, h->st>>>(N, dx, dt, h->nt, 1.0 / AU_TO_ANG, dc, db,
                                        dgv, dtag, xf, xl, xfd, key, derr);
    else
        k_bin<<<nb, 256, 0, h->st>>>(N, dx, dt, h->nt, 1.0 / AU_TO_ANG, dc, db, dgv,
                                     dtag, xf, xl, xfd, key, derr);
    k_iota<<<nb, 256, 0, h->st>>>(N, idx);
    if (build_grid(h, h->gv, grid_bufs_v(h), h->nblk_v, h->grid_v, h->omode_v))
        return -1;
    if (spsort)
        k_bin_sp<<<nb, 256, 0, h->st>>>(N, dx, dt, h->nt, 1.0 / AU_TO_ANG, dc, db,
                                        dgc, dtag, xf, xl, xfd, key, derr);
    else
        k_bin<<<nb, 256, 0, h->st>>>(N, dx, dt, h->nt, 1.0 / AU_TO_ANG, dc, db, dgc,
                                     dtag, xf, xl, xfd, key, derr);
    if (build_grid(h, h->gc, grid_bufs_c(h), h->nblk_c, h->grid_c, h->omode_c))
        return -1;
    return 0;
}

void classic_cn(CudaD3* h) {
    const int nown = h->nown;
    double* part_cn = (double*)h->d_part_cn.p;
    dim3 grid(h->grid_c, 1, h->S_c);
    auto kern = h->cn_fd3 ? k_cn<true> : k_cn<false>;
    kern<<<grid, TPB, 0, h->st>>>(
        h->gc, h->noff_c, h->K_c, h->S_c, (const int*)h->d_nwork_c.p,
        (const int*)h->d_b2c_c.p, (const int*)h->d_b2k_c.p,
        (const int*)h->d_ostart_c.p, (const int*)h->d_oend_c.p,
        (const int*)h->d_osorted_c.p, (const float4*)h->d_x.p,
        (const float4*)h->d_xl.p, (const double3*)h->d_xd.p, (const int*)h->d_type.p,
        (const real*)h->d_rcov.p, (const int*)h->d_cstart_c.p,
        (const int*)h->d_cend_c.p, (const float4*)h->d_r1_c.p,
        (const float4*)h->d_r1l_c.p, (const double3*)h->d_r1d_c.p,
        (const real2*)h->d_rc_c.p, (float)h->cnthr_au2, (real)h->cn_rcut, part_cn,
        nown);
    k_reduce_owner<<<(nown + 255) / 256, 256, 0, h->st>>>(
        nown, h->S_c, (const int*)h->d_osorted_c.p, h->own_begin, nullptr, nullptr,
        nullptr, nullptr, (double*)h->d_cn.p, part_cn, 0);
}

int classic_weights(CudaD3* h) {
    const int N = h->N;
    real4* w2 = (real4*)h->d_w2.p;
    real4* w3 = (real4*)h->d_w3.p;
    real* dw = (real*)h->d_dw.p;
    int nb = (N + 255) / 256;
    int* fbflag = (int*)h->d_fbflag.p;
    real4* w2n = (real4*)h->d_w2n.p;
#if CUDAD3_W4
    CK(cudaMemsetAsync(fbflag, 0, 4, h->st));
#endif
    const int wtpb = h->n3 ? 64 : 256;
    k_weights<<<(N + wtpb - 1) / wtpb, wtpb, 0, h->st>>>(
        N, (const double*)h->d_cn.p, (const int*)h->d_type.p,
        (const double*)h->d_cnref.p, (const int*)h->d_mxc.p, w2, w3, dw, h->w4, w2n,
        fbflag);
    real4* sw2 = (real4*)h->d_sw2.p;
    real4* sw3 = (real4*)h->d_sw3.p;
    k_gather_w<<<nb, 256, 0, h->st>>>(N, (const int*)h->d_sidx_v.p, h->w4 ? w2n : w2,
                                      w3, sw2, sw3);
    return 0;
}

using PairKernel = decltype(&k_pair<false, 2>);

PairKernel pair_kernel(CudaD3* h, size_t& dyn) {
    bool vi = CUDAD3_VI && (h->nt <= MAXT_VI) && (h->P.damping != 4);
    int vr =
        (CUDAD3_VREG && vi && h->P.damping == 1 && h->nt <= CUDAD3_VREG) ? h->nt : 0;
    dyn = (vi && !vr) ? (size_t)2 * h->nt * MAXC * TPB * sizeof(real) : 0;
    if (vi && CUDAD3_TABSM) dyn += (size_t)3 * h->nt1 * h->nt1 * sizeof(real);
    if (vi) {
        cudaFuncAttributes fa;
        cudaFuncGetAttributes(&fa, (h->P.damping == 1)   ? (const void*)k_pair<true, 1>
                                   : (h->P.damping == 3) ? (const void*)k_pair<true, 3>
                                                         : (const void*)k_pair<true, 0>);
        int dev = 0;
        cudaGetDevice(&dev);
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (fa.sharedSizeBytes + dyn > (size_t)optin) {
            vi = false;
            vr = 0;
            dyn = 0;
        }
    }
    const bool bj = h->P.damping == 1, zm = h->P.damping == 3;
    auto kern = k_pair<false, 2>;
    if (h->P.damping != 4) {
#if CUDAD3_W4
        if (h->w4) {
            if (!vi) kern = k_pair<false, 1, 0, true>;
#if CUDAD3_VREG >= 2
            else if (vr == 2)
                kern = k_pair<true, 1, 2, true>;
#endif
#if CUDAD3_VREG
            else if (vr == 1)
                kern = k_pair<true, 1, 1, true>;
#endif
            else
                kern = k_pair<true, 1, 0, true>;
        } else
#endif
        {
#if CUDAD3_C6_DIRECT
            if (!vi) kern = bj ? k_pair<false, 1> : zm ? k_pair<false, 3> : k_pair<false, 0>;
#else
            if (!vi)
                kern = (h->nt > h->line_min)
                           ? (bj   ? k_pair<false, 1, 0, false, true>
                              : zm ? k_pair<false, 3, 0, false, true>
                                   : k_pair<false, 0, 0, false, true>)
                           : (bj ? k_pair<false, 1> : zm ? k_pair<false, 3> : k_pair<false, 0>);
#endif
#if CUDAD3_VREG >= 2
            else if (vr == 2)
                kern = k_pair<true, 1, 2>;
#endif
#if CUDAD3_VREG
            else if (vr == 1)
                kern = k_pair<true, 1, 1>;
#endif
            else
                kern = bj ? k_pair<true, 1> : zm ? k_pair<true, 3> : k_pair<true, 0>;
        }
    }
    if (vi) {
        cudaFuncAttributes fa;
        cudaFuncGetAttributes(&fa, (const void*)kern);
        if (fa.sharedSizeBytes + dyn > 48 * 1024) allow_smem((const void*)kern);
    }
    return kern;
}

PairTables pair_tables(CudaD3* h, const float* c6tab, size_t P2, int ntab,
                       const int* fbflag) {
    return {(const real*)h->d_c6ref.p,
            (const real*)h->d_r42x3.p,
            (const real*)h->d_r06.p,
            (const real*)h->d_r08.p,
            (const real*)h->d_r42.p,
            (const real*)h->d_zu1.p,
            (const real*)h->d_zu2.p,
            (const real*)h->d_d2c6.p,
            (const real*)h->d_d2r0.p,
            (const double*)h->d_cnref.p,
            (const int*)h->d_mxc.p,
            c6tab,
            c6tab ? c6tab + P2 : nullptr,
            c6tab ? c6tab + 2 * P2 : nullptr,
            ntab,
            h->nt1,
            fbflag,
            (const real*)h->d_zb.p};
}

int classic_pair(CudaD3* h) {
    const int nown = h->nown;
    double* part = (double*)h->d_part.p;
    double* part_vir = (double*)h->d_part_vir.p;
    double* gacc = (double*)h->d_acc.p;
    float* c6tab = nullptr;
    size_t P2 = (size_t)h->N * (h->N + 1) / 2;
#if CUDAD3_C6_DIRECT == 2
    c6tab = (float*)h->d_c6tab.p;
    k_c6table<<<(unsigned)((P2 + 255) / 256), 256, 0, h->st>>>(
        h->N, (const double*)h->d_cn.p, (const int*)h->d_type.p,
        (const double*)h->d_cnref.p, (const int*)h->d_mxc.p, (const real*)h->d_c6ref.p,
        h->nt1, c6tab, c6tab + P2, c6tab + 2 * P2);
#endif
#if CUDAD3_ATOMICS
    CK(cudaMemsetAsync(gacc, 0, 7 * 8, h->st));
    CK(cudaMemsetAsync(part, 0, (size_t)nown * 5 * 8, h->st));
#endif
    PairTables tb = pair_tables(h, c6tab, P2, h->N, (const int*)h->d_fbflag.p);
#if !CUDAD3_C6_DIRECT
    tb.c6tab = (const float*)h->d_c6line.p;
#endif
    dim3 grid(h->grid_v, 1, h->S_v);
    size_t dyn = 0;
    const PairKernel kern = pair_kernel(h, dyn);
    kern<<<grid, TPB, dyn, h->st>>>(
        h->gv, h->noff_v, h->K_v, h->S_v, (const int*)h->d_nwork_v.p,
        (const int*)h->d_b2c_v.p, (const int*)h->d_b2k_v.p,
        (const int*)h->d_ostart_v.p, (const int*)h->d_oend_v.p,
        (const int*)h->d_osorted_v.p, (const float4*)h->d_x.p,
        (const double3*)h->d_xd.p, (const real4*)h->d_w2.p, (const real4*)h->d_w3.p,
        (const real*)h->d_dw.p, (const int*)h->d_cstart_v.p,
        (const int*)h->d_cend_v.p, (const float4*)h->d_r1_v.p,
        (const double3*)h->d_r1d_v.p, (const real4*)h->d_sw2.p,
        (const real4*)h->d_sw3.p, tb, (float)h->rthr_au2, (real)h->P.s6,
        (real)h->P.s8, (real)(h->P.damping == 4 ? h->P.d2_d : h->P.alp6),
        (real)(h->P.damping == 4 ? h->P.d2_sr : h->P.alp8), part, part_vir, nown,
        h->nblk_v, gacc);
    k_reduce_owner<<<(nown + 255) / 256, 256, 0, h->st>>>(
        nown, h->S_v, (const int*)h->d_osorted_v.p, h->own_begin, part,
        (double*)h->d_F.p, (double*)h->d_Eat.p, (real*)h->d_dedcn.p, nullptr,
        nullptr, 0);
    k_reduce_vir<<<1, 256, 0, h->st>>>(h->S_v, h->nblk_v, (const int*)h->d_nwork_v.p,
                                       part_vir, (double*)h->d_vir.p, 0);
#if CUDAD3_ATOMICS
    k_fold_acc<<<1, 32, 0, h->st>>>(gacc, (double*)h->d_Eat.p, (double*)h->d_vir.p);
#endif
    return 0;
}

void classic_cngrad(CudaD3* h) {
    const int nown = h->nown;
    double* part = (double*)h->d_part.p;
    double* part_vir = (double*)h->d_part_vir.p;
    dim3 grid(h->grid_c, 1, h->S_c);
    auto kern = h->cn_fd3 ? k_cngrad<true> : k_cngrad<false>;
    kern<<<grid, TPB, 0, h->st>>>(
        h->gc, h->noff_c, h->K_c, h->S_c, (const int*)h->d_nwork_c.p,
        (const int*)h->d_b2c_c.p, (const int*)h->d_b2k_c.p,
        (const int*)h->d_ostart_c.p, (const int*)h->d_oend_c.p,
        (const int*)h->d_osorted_c.p, (const float4*)h->d_x.p,
        (const float4*)h->d_xl.p, (const double3*)h->d_xd.p, (const int*)h->d_type.p,
        (const real*)h->d_rcov.p, (const real*)h->d_dedcn.p,
        (const int*)h->d_cstart_c.p, (const int*)h->d_cend_c.p,
        (const float4*)h->d_r1_c.p, (const float4*)h->d_r1l_c.p,
        (const double3*)h->d_r1d_c.p, (const real2*)h->d_rc_c.p, (float)h->cnthr_au2,
        (real)h->cn_rcut, part, part_vir, nown, h->nblk_c);
    k_reduce_owner<<<(nown + 255) / 256, 256, 0, h->st>>>(
        nown, h->S_c, (const int*)h->d_osorted_c.p, h->own_begin, part,
        (double*)h->d_F.p, (double*)h->d_Eat.p, (real*)h->d_dedcn.p, nullptr,
        nullptr, 1);
    k_reduce_vir<<<1, 256, 0, h->st>>>(h->S_c, h->nblk_c, (const int*)h->d_nwork_c.p,
                                       part_vir, (double*)h->d_vir.p, 1);
}
