
int sort_pairs(CudaD3* h, int n, const unsigned long long* key, const int* idx,
               unsigned long long* skey, int* sidx, DevBuf& tmp, int maxkey,
               int begin_bit = 0) {
    int bits = 1;
    while ((1 << bits) <= maxkey) ++bits;
    bits += 32;
    size_t bytes = 0;
    CK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, key, skey, idx, sidx, n,
                                       begin_bit, bits, h->st));
    void* t = tmp.get(bytes + 256);
    CK(cub::DeviceRadixSort::SortPairs(t, bytes, key, skey, idx, sidx, n, begin_bit,
                                       bits, h->st));
    return 0;
}

struct GridBufs {
    int *cstart, *cend, *sidx;
    float4 *r1, *r1l;
    double3* r1d;
    real2* rc;
    int *osorted, *ostart, *oend, *nchunk, *woff, *b2c, *b2k, *nwork;
};

GridBufs grid_bufs_v(CudaD3* h) {
    float4* r1 = h->omode_v != 2 ? (float4*)h->d_r1_v.p : nullptr;
    return {(int*)h->d_cstart_v.p,  (int*)h->d_cend_v.p,
            (int*)h->d_sidx_v.p,    r1,
            nullptr,                (double3*)h->d_r1d_v.p,
            nullptr,
            (int*)h->d_osorted_v.p, (int*)h->d_ostart_v.p,
            (int*)h->d_oend_v.p,    (int*)h->d_nchunk_v.p,
            (int*)h->d_woff_v.p,    (int*)h->d_b2c_v.p,
            (int*)h->d_b2k_v.p,     (int*)h->d_nwork_v.p};
}

GridBufs grid_bufs_c(CudaD3* h) {
    return {(int*)h->d_cstart_c.p,  (int*)h->d_cend_c.p,    (int*)h->d_sidx_c.p,
            (float4*)h->d_r1_c.p,   (float4*)h->d_r1l_c.p,  (double3*)h->d_r1d_c.p,
            (real2*)h->d_rc_c.p,
            (int*)h->d_osorted_c.p, (int*)h->d_ostart_c.p,  (int*)h->d_oend_c.p,
            (int*)h->d_nchunk_c.p,  (int*)h->d_woff_c.p,    (int*)h->d_b2c_c.p,
            (int*)h->d_b2k_c.p,     (int*)h->d_nwork_c.p};
}

int work_blocks(const Geom& g, int nown, int omode) {
    return omode == 2 ? 1 : g.n0 * g.n1 * g.n2 + nown / TPB + 1;
}

int build_grid(CudaD3* h, const Geom& g, const GridBufs& b, int nblk, int& gridx,
               int omode, int begin_bit = 0, unsigned long long* key = nullptr) {
    int N = h->N, nown = h->nown;
    int ncell = g.n0 * g.n1 * g.n2;
    if (!key) key = (unsigned long long*)h->d_key.p;
    unsigned long long* skey = (unsigned long long*)h->d_skey.p;
    if (!h->n3) {
        CK(cudaMemsetAsync(b.cstart, 0, (size_t)ncell * 4, h->st));
        CK(cudaMemsetAsync(b.cend, 0, (size_t)ncell * 4, h->st));
    }
    if (sort_pairs(h, N, key, (const int*)h->d_idx.p, skey, b.sidx, h->d_tmp, ncell,
                   begin_bit))
        return -1;
    int nb = (N + 255) / 256;
    k_bounds<<<nb, 256, 0, h->st>>>(N, skey, b.cstart, b.cend);
    k_gather_pos<<<nb, 256, 0, h->st>>>(
        N, b.sidx, (const float4*)h->d_x.p, (const float4*)h->d_xl.p,
        (const double3*)h->d_xd.p, (const int*)h->d_type.p,
        (const real*)h->d_rcov.p, b.r1, b.r1l, b.r1d, b.rc);
    gridx = 1;
    if (omode == 2) return 0;
#if CUDAD3_PREC == 0
    if (omode == 1) {
        CK(cudaMemcpyAsync(b.osorted, b.sidx, (size_t)N * 4,
                           cudaMemcpyDeviceToDevice, h->st));
        k_n3_work<<<1, 1024, 0, h->st>>>(ncell, b.cstart, b.cend, b.ostart, b.oend,
                                         b.b2c, b.b2k, b.nwork);
        gridx = std::max(1, std::min(nblk, 8 * h->sms));
        return 0;
    }
#endif
    CK(cudaMemsetAsync(b.ostart, 0, (size_t)ncell * 4, h->st));
    CK(cudaMemsetAsync(b.oend, 0, (size_t)ncell * 4, h->st));
    CK(cudaMemsetAsync(b.nwork, 0, 4, h->st));
    if (nown == 0) return 0;
    gridx = std::max(1, std::min(nblk, 8 * h->sms));
    unsigned long long* okey = (unsigned long long*)h->d_okey.p;
    unsigned long long* okey_s = (unsigned long long*)h->d_okey_s.p;
    int* oidx = (int*)h->d_oidx.p;
    int nbo = (nown + 255) / 256;
    k_owner_keys<<<nbo, 256, 0, h->st>>>(nown, h->own_begin, key, okey, oidx);
    if (sort_pairs(h, nown, okey, oidx, okey_s, b.osorted, h->d_tmp, ncell))
        return -1;
    k_bounds<<<nbo, 256, 0, h->st>>>(nown, okey_s, b.ostart, b.oend);
    int nbc = (ncell + 255) / 256;
    k_chunks_per_cell<<<nbc, 256, 0, h->st>>>(ncell, b.ostart, b.oend, b.nchunk);
    size_t bytes = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, b.nchunk, b.woff, ncell,
                                     h->st));
    void* tmp = h->d_tmp.get(bytes + 256);
    CK(cub::DeviceScan::ExclusiveSum(tmp, bytes, b.nchunk, b.woff, ncell, h->st));
    k_fill_work<<<nbc, 256, 0, h->st>>>(ncell, b.nchunk, b.woff, b.b2c, b.b2k,
                                        b.nwork);
    return 0;
}

int chunk_size(int noff, int target = 32) {
#if !CUDAD3_PACKED
    return 1;
#endif
    int K = (noff + target - 1) / target;
#if CUDAD3_MIRROR
    return std::max(1, std::min(K, NGMAX));
#else
    return std::max(1, std::min(K, OFFCHUNK));
#endif
}

int choose_slices(int noff, int K) { return (noff + K - 1) / K; }

void cp_set_wcap(CudaD3* h) {
    h->cp_wcap = h->cp_cap / 256 + 7LL * CP_ITEM_BLOCKS +
                 (long long)h->cp_NSmax * h->cp_nch + 16;
}

void cp_size(CudaD3* h) {
    const Geom& g = h->gv;
    int N = h->N, ncell = g.n0 * g.n1 * g.n2;
    h->cp_ncell = ncell;
    h->cp_NCmax = N / CPN + ncell + 1;
    h->cp_NSmax = h->cp_NCmax / CPSC + ncell + 1;
    h->cp_np = CPN * h->cp_NCmax;
    h->cp_noff = (2 * g.m0 + 1) * (2 * g.m1 + 1) * (2 * g.m2 + 1);
    h->cp_nch = (h->cp_noff + CPTPB - 1) / CPTPB;
    if (h->cp_cap == 0) {
        double V = std::fabs(h->h_cell[0] * (h->h_cell[4] * h->h_cell[8] -
                                             h->h_cell[5] * h->h_cell[7]) -
                             h->h_cell[1] * (h->h_cell[3] * h->h_cell[8] -
                                             h->h_cell[5] * h->h_cell[6]) +
                             h->h_cell[2] * (h->h_cell[3] * h->h_cell[7] -
                                             h->h_cell[4] * h->h_cell[6]));
        double rr = std::sqrt(h->rthr_au2) + 8.0,
               nb = 4.18879 * rr * rr * rr * (double)N / std::max(V, 1.0) / CPN;
        h->cp_cap = (long long)((CPN3_JH ? 1.5 : 0.375) * nb *
                                (N / (double)(CPN * CPSC) + ncell)) +
                    4096;
    }
    cp_set_wcap(h);
    size_t np = h->cp_np, nblocks = (size_t)h->cp_NSmax * h->cp_nch;
    h->cp_sidx.get((size_t)N * 4);
    h->cp_cstart.get((size_t)ncell * 4);
    h->cp_cend.get((size_t)ncell * 4);
    h->cp_cnt64.get((size_t)ncell * 8);
    h->cp_off64.get((size_t)ncell * 8);
    h->cp_perm.get(np * 4);
    h->cp_clbb.get((size_t)h->cp_NCmax * 32);
#if CPN3_JH || CPN3_HM
    h->cp_hbb.get((size_t)h->cp_NCmax * 64);
#endif
    h->cp_sc.get((size_t)h->cp_NSmax * 16);
    h->cp_scbb.get((size_t)h->cp_NSmax * 32);
    h->cp_cnt.get(nblocks * 4);
    h->cp_loff.get(nblocks * 4);
    h->cp_cellbb.get((size_t)ncell * 32);
    h->cp_list.get((size_t)h->cp_cap * 8);
    h->cp_work.get((size_t)h->cp_wcap * 16);
    h->cp_nwork.get(4);
    h->cp_meta.get(8 * 4);
    h->cp_jr.get(np * 4 * 16);
    h->cp_ir.get(np * 4 * 16 * (size_t)h->nt);
    h->cp_r4.get(np * 8);
    h->cp_acc.get(np * 5 * 8 + 12 * 8);
    h->cp_fb.get(4);
}

int cp_list_caps(CudaD3* h) {
    k_cp_list<false><<<h->cp_NSmax * h->cp_nch, CPTPB, 0, h->st>>>(
        (const Geom*)h->d_geom_v.p, h->cp_noff, h->cp_nch, h->cp_NSmax,
        (const int*)h->cp_meta.p, (const int4*)h->cp_sc.p,
        (const float4*)h->cp_scbb.p, (const float4*)h->cp_clbb.p,
        (const float4*)h->cp_hbb.p, (const float4*)h->cp_cellbb.p,
        (const unsigned long long*)h->cp_off64.p,
        (const unsigned long long*)h->cp_cnt64.p,
        (float)(h->rthr_au2 * 1.0001 + 1.0), (int*)h->cp_cnt.p, nullptr, nullptr, 0);
    return 0;
}

int cp_plan_fill(CudaD3* h) {
    int* meta = (int*)h->cp_meta.p;
    k_cp_plan1<<<1, 1024, 0, h->st>>>((const int*)h->cp_cnt.p, h->cp_nch,
                                      (int*)h->cp_loff.p, meta, h->cp_cap);
    float rbb2 = (float)(h->rthr_au2 * 1.0001 + 1.0);
    k_cp_list<true><<<h->cp_NSmax * h->cp_nch, CPTPB, 0, h->st>>>(
        (const Geom*)h->d_geom_v.p, h->cp_noff, h->cp_nch, h->cp_NSmax, meta,
        (const int4*)h->cp_sc.p, (const float4*)h->cp_scbb.p,
        (const float4*)h->cp_clbb.p, (const float4*)h->cp_hbb.p,
        (const float4*)h->cp_cellbb.p, (const unsigned long long*)h->cp_off64.p,
        (const unsigned long long*)h->cp_cnt64.p, rbb2, (int*)h->cp_cnt.p,
        (const int*)h->cp_loff.p, (unsigned long long*)h->cp_list.p, h->cp_cap);
    k_cp_plan2<<<1, 1024, 0, h->st>>>((const int*)h->cp_cnt.p, h->cp_nch,
                                      (const int*)h->cp_loff.p, (int4*)h->cp_work.p,
                                      h->cp_wcap, (int*)h->cp_nwork.p, meta,
                                      CP_ITEM_BLOCKS);
    return 0;
}

int cp_build(CudaD3* h) {
    int ncell = h->cp_ncell;
    int* sidx = (int*)h->cp_sidx.p;
    CK(cudaMemcpyAsync(h->cp_cstart.p, h->d_cstart_v.p, (size_t)ncell * 4,
                       cudaMemcpyDeviceToDevice, h->st));
    CK(cudaMemcpyAsync(h->cp_cend.p, h->d_cend_v.p, (size_t)ncell * 4,
                       cudaMemcpyDeviceToDevice, h->st));
    k_cp_kd2<<<ncell, CPKDT, 0, h->st>>>(
        (const int*)h->d_cstart_v.p, (const int*)h->d_cend_v.p,
        (const float4*)h->d_x.p, (const int*)h->d_sidx_v.p, sidx);
    int nbc = (ncell + 255) / 256;
    k_cp_cells<<<nbc, 256, 0, h->st>>>(ncell, (const int*)h->cp_cstart.p,
                                       (const int*)h->cp_cend.p,
                                       (unsigned long long*)h->cp_cnt64.p);
    size_t bytes = 0;
    CK(cub::DeviceScan::ExclusiveSum(
        nullptr, bytes, (const unsigned long long*)h->cp_cnt64.p,
        (unsigned long long*)h->cp_off64.p, ncell, h->st));
    void* t = h->d_tmp.get(bytes + 256);
    CK(cub::DeviceScan::ExclusiveSum(
        t, bytes, (const unsigned long long*)h->cp_cnt64.p,
        (unsigned long long*)h->cp_off64.p, ncell, h->st));
    k_cp_clusters<<<(h->cp_NCmax + 255) / 256, 256, 0, h->st>>>(
        ncell, h->cp_NCmax, (const int*)h->cp_cstart.p, (const int*)h->cp_cend.p,
        (const unsigned long long*)h->cp_off64.p,
        (const unsigned long long*)h->cp_cnt64.p, sidx, (const float4*)h->d_x.p,
        (int*)h->cp_perm.p, (float4*)h->cp_clbb.p, (float4*)h->cp_hbb.p,
        (int*)h->cp_meta.p);
    k_cp_scs<<<(h->cp_NSmax + 255) / 256, 256, 0, h->st>>>(
        ncell, h->cp_NSmax, (const unsigned long long*)h->cp_off64.p,
        (const unsigned long long*)h->cp_cnt64.p, (const float4*)h->cp_clbb.p,
        (int4*)h->cp_sc.p, (float4*)h->cp_scbb.p, (const int*)h->cp_meta.p);
    k_cp_cellbb<<<nbc, 256, 0, h->st>>>(
        ncell, (const unsigned long long*)h->cp_off64.p,
        (const unsigned long long*)h->cp_cnt64.p, (const float4*)h->cp_clbb.p,
        (float4*)h->cp_cellbb.p);
    if (cp_list_caps(h)) return -1;
    return cp_plan_fill(h);
}

int cp_grow_list(CudaD3* h) {
    if (h->cp_meta_h[6] >= CP_LMAX)
        return fail(h, "cuda-d3: the cluster-pair list needs " +
                           std::to_string(CP_LMAX) +
                           " entries or more (int offsets), the structure is too large");
    h->cp_cap = std::max(
        h->cp_cap,
        (long long)(std::max(h->cp_meta_h[6], h->cp_meta_h[2]) * 1.1) + 4096);
    cp_set_wcap(h);
    h->cp_list.get((size_t)h->cp_cap * 8);
    h->cp_work.get((size_t)h->cp_wcap * 16);
    if (cp_list_caps(h) || cp_plan_fill(h)) return -1;
    CK(cudaMemcpyAsync(h->cp_meta_h, h->cp_meta.p, 8 * 4, cudaMemcpyDeviceToHost,
                       h->st));
    CK(cudaStreamSynchronize(h->st));
    if (h->cp_meta_h[3])
        return fail(h, "cuda-d3: cpn3 pair-list overflow after growth");
    return 0;
}

void size_call_buffers(CudaD3* h, bool tag) {
    const size_t N = h->N, no = std::max(h->nown, 1), R = sizeof(real);
    const size_t cv = (size_t)h->gv.n0 * h->gv.n1 * h->gv.n2,
                 cc = (size_t)h->gc.n0 * h->gc.n1 * h->gc.n2;
    const bool cn_classic = !h->n3 && h->P.damping != 4;
    h->d_x_in.get(N * 24);
    h->d_type.get(N * 4);
    if (tag) h->d_tag.get(N * 4);
    h->d_cell.get(9 * 8);
    h->d_binv.get(9 * 8);
    h->d_err.get(4);
    h->d_geom_v.get(sizeof(Geom));
    h->d_geom_c.get(sizeof(Geom));
    h->d_x.get(N * 16);
    h->d_key.get(N * 8);
    h->d_idx.get(N * 4);
    h->d_skey.get(N * 8);
#if CUDAD3_PREC >= 1
    h->d_xd.get(N * 24);
    h->d_r1d_v.get(N * 24);
    h->d_r1d_c.get(N * 24);
#else
    h->d_xl.get(N * 16);
    h->d_r1l_c.get(N * 16);
#endif
    h->d_cstart_v.get(cv * 4);
    h->d_cend_v.get(cv * 4);
    h->d_sidx_v.get(N * 4);
    h->d_cstart_c.get(cc * 4);
    h->d_cend_c.get(cc * 4);
    h->d_sidx_c.get(N * 4);
    h->d_r1_c.get(N * 16);
    h->d_rc_c.get(N * sizeof(real2));
    if (h->omode_v != 2) {
        h->d_r1_v.get(N * 16);
        h->d_osorted_v.get(no * 4);
        h->d_ostart_v.get(cv * 4);
        h->d_oend_v.get(cv * 4);
        h->d_b2c_v.get((size_t)h->nblk_v * 4);
        h->d_b2k_v.get((size_t)h->nblk_v * 4);
        h->d_nwork_v.get(4);
    }
    if (h->omode_c != 2) {
        h->d_osorted_c.get(no * 4);
        h->d_ostart_c.get(cc * 4);
        h->d_oend_c.get(cc * 4);
        h->d_b2c_c.get((size_t)h->nblk_c * 4);
        h->d_b2k_c.get((size_t)h->nblk_c * 4);
        h->d_nwork_c.get(4);
    }
    if (h->omode_v == 0) {
        h->d_nchunk_v.get(cv * 4);
        h->d_woff_v.get(cv * 4);
    }
    if (h->omode_c == 0) {
        h->d_nchunk_c.get(cc * 4);
        h->d_woff_c.get(cc * 4);
    }
    if (h->omode_v == 0 || h->omode_c == 0) {
        h->d_okey.get(no * 8);
        h->d_oidx.get(no * 4);
        h->d_okey_s.get(no * 8);
    }
#if CUDAD3_PREC == 0
    if (h->n3) {
        const size_t nrow = (size_t)h->gc.n1 * h->gc.n2, ngmax = N / 32 + nrow + 1;
        h->d_key2.get(N * 8);
        if (tag) h->d_cperm.get(N * 4);
        h->d_n3row.get(2 * nrow * 4);
        h->d_n3grp.get(ngmax * 8 + 8);
        h->d_n3acc.get((4 * N + 6) * 8 + 16);
        h->d_n3out.get(N3_OUTB * 8 + 64);
    }
#endif
    h->d_cn.get(N * 8);
    h->d_dedcn.get(N * R);
    if (!h->cp_on) {
        h->d_w2.get(N * sizeof(real4));
        h->d_w3.get(N * sizeof(real4));
        h->d_dw.get(N * (MAXC + 1) * R);
        h->d_sw2.get(N * sizeof(real4));
        h->d_sw3.get(N * sizeof(real4));
#if CUDAD3_W4
        h->d_fbflag.get(4);
        h->d_w2n.get((h->w4 ? N : 1) * sizeof(real4));
#endif
    }
    h->d_F.get(no * 24);
    h->d_Eat.get(no * 8);
    h->d_vir.get(6 * 8);
    if (!h->n3) h->d_Esum.get(8);
    size_t S = 0, Sb = 0;
    if (!h->cp_on) {
        S = h->S_v;
        Sb = (size_t)h->S_v * h->nblk_v;
    }
    if (cn_classic) {
        S = std::max(S, (size_t)h->S_c);
        Sb = std::max(Sb, (size_t)h->S_c * h->nblk_c);
        h->d_part_cn.get((size_t)h->S_c * no * 8);
    }
    if (S) {
        h->d_part.get(S * no * 5 * 8);
        h->d_part_vir.get(Sb * 6 * 8);
    }
#if CUDAD3_ATOMICS
    h->d_acc.get(7 * 8);
#endif
#if CUDAD3_C6_DIRECT == 2
    if (!h->cp_on) h->d_c6tab.get(3 * (N * (N + 1) / 2) * 4);
#endif
    if (h->cp_on) cp_size(h);
}

#if CUDAD3_MALLOC_EACH
void drop_call_buffers(CudaD3* h) {
    DevBuf* bufs[] = {
        &h->d_x_in,      &h->d_type,     &h->d_cell,     &h->d_binv,
        &h->d_err,       &h->d_tag,      &h->d_x,        &h->d_xd,
        &h->d_r1d_v,     &h->d_r1d_c,    &h->d_key,      &h->d_skey,
        &h->d_xl,        &h->d_r1l_c,
        &h->d_idx,       &h->d_tmp,      &h->d_geom_v,   &h->d_geom_c,
        &h->d_acc,       &h->d_c6tab,    &h->d_cn,       &h->d_w2,
        &h->d_w3,        &h->d_dw,       &h->d_sw2,      &h->d_sw3,
        &h->d_dedcn,     &h->d_part,     &h->d_part_vir, &h->d_part_cn,
        &h->d_F,         &h->d_Eat,      &h->d_vir,      &h->d_Esum,
        &h->d_okey,      &h->d_oidx,     &h->d_okey_s,   &h->d_cstart_v,
        &h->d_cend_v,    &h->d_r1_v,     &h->d_sidx_v,   &h->d_osorted_v,
        &h->d_ostart_v,  &h->d_oend_v,   &h->d_nchunk_v, &h->d_woff_v,
        &h->d_b2c_v,     &h->d_b2k_v,    &h->d_nwork_v,  &h->d_cstart_c,
        &h->d_cend_c,    &h->d_r1_c,     &h->d_rc_c,     &h->d_sidx_c,
        &h->d_osorted_c, &h->d_ostart_c, &h->d_oend_c,   &h->d_nchunk_c,
        &h->d_woff_c,    &h->d_b2c_c,    &h->d_b2k_c,    &h->d_nwork_c};
    for (DevBuf* b : bufs) b->drop();
}
#endif

void cp_print_list(CudaD3* h) {
    fprintf(stderr,
            "cpn3: clusters %d super-clusters %d entries %d L %d work %d cap %lld "
            "reserved %d wcap %lld\n",
            h->cp_meta_h[0], h->cp_meta_h[1], h->cp_meta_h[2], h->cp_meta_h[4],
            h->cp_meta_h[5], h->cp_cap, h->cp_meta_h[6], h->cp_wcap);
}

int upload_inputs(CudaD3* h, const double* x, const int* type, const int* tag,
                  const double* L, const double* b, bool device_inputs) {
    const size_t N = h->N;
    const cudaMemcpyKind kind =
        device_inputs ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    if (tag) CK(cudaMemcpyAsync(h->d_tag.p, tag, N * 4, kind, h->st));
    CK(cudaMemcpyAsync(h->d_x_in.p, x, N * 24, kind, h->st));
    CK(cudaMemcpyAsync(h->d_type.p, type, N * 4, kind, h->st));
    CallIn in;
    memcpy(in.L, L, sizeof in.L);
    memcpy(in.b, b, sizeof in.b);
    in.gv = h->gv;
    in.gc = h->gc;
    k_call_in<<<1, 32, 0, h->st>>>(in, (double*)h->d_cell.p, (double*)h->d_binv.p,
                                   (Geom*)h->d_geom_v.p, (Geom*)h->d_geom_c.p,
                                   (int*)h->d_err.p);
    return 0;
}
