
int cpair_mode(const CudaD3* h) {
    return h->nt <= CPMAXT_FB ? 0 : (h->nt <= CPMAXT ? 1 : 2);
}

int cp_prep(CudaD3* h) {
    if (!h->n3) CK(cudaMemsetAsync(h->cp_fb.p, 0, 4, h->st));
    k_cp_prep<<<(h->cp_np + 127) / 128, 128, 0, h->st>>>(
        (const int*)h->cp_meta.p, h->cp_np, (const int*)h->cp_perm.p,
        (const float4*)h->d_x.p, (const double*)h->d_cn.p, (const int*)h->d_type.p,
        (const double*)h->d_cnref.p, (const int*)h->d_mxc.p,
        (const double*)h->cp_c6d.p, (const float4*)h->cp_pc.p, h->nt,
        cpair_mode(h) == 2, (float4*)h->cp_jr.p, (float4*)h->cp_ir.p,
        (float2*)h->cp_r4.p, (unsigned long long*)h->cp_acc.p, (int*)h->cp_fb.p);
    return 0;
}

size_t cpair_smem(CudaD3* h) {
    const int m = cpair_mode(h), nt1 = h->nt + 1;
    return (size_t)(m == 2 ? 320 : std::max(h->nt * 256, 320)) * 16 + 64 * 8 +
           (m == 0 ? (size_t)nt1 * nt1 * 25 * 4 : 0) + 24 * 4;
}

void cpair_grid(CudaD3* h, void (*kern)(CPA), size_t dyn) {
    if (h->cp_grid == 0 || dyn != h->cp_dyn) {
        h->cp_dyn = dyn;
        if (dyn > 48 * 1024) allow_smem((const void*)kern);
        int nbs = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbs, kern, CPTPB, dyn);
        h->cp_grid = h->sms * std::max(nbs, 1);
        if (getenv("CUDAD3_DEBUG"))
            fprintf(stderr, "cpn3: %d blocks per SM, dyn %zu B\n", nbs, dyn);
    }
}

CPA cpair_args(CudaD3* h) {
    int nt1 = h->nt + 1;
    CPA k = {};
    k.nwork = (const int*)h->cp_nwork.p;
    k.work = (const int4*)h->cp_work.p;
    k.sc = (const int4*)h->cp_sc.p;
    k.list = (const unsigned long long*)h->cp_list.p;
    k.jr = (const float4*)h->cp_jr.p;
    k.ir = (const float4*)h->cp_ir.p;
    k.r4 = (const float2*)h->cp_r4.p;
    k.acc = (unsigned long long*)h->cp_acc.p;
    k.rank = h->rank;
    k.nranks = h->nranks;
    k.fbflag = (const int*)h->cp_fb.p;
    k.c6fb = (const float*)h->cp_c6fb.p;
    k.a0 = h->gv.a0;
    k.a1 = h->gv.a1;
    k.a2 = h->gv.a2;
    k.rthr = (float)h->rthr_au2;
    k.s6 = (float)h->P.s6;
    k.A6 = 6.f * (float)h->P.s6;
    const float* pc = h->h_pc.data() + 4 * (1 * nt1 + 1);
    k.p0 = pc[0];
    k.p1 = pc[1];
    k.p2 = pc[2];
    k.B8 = 8.f * k.p2;
    k.np = h->cp_np;
    k.nt = h->nt;
    if (h->P.damping == 3) k.q8 = (float)(h->P.a1 / h->P.a2);
    return k;
}

template <int DAMP>
auto cpair_kernel(const CudaD3* h) {
    const int m = cpair_mode(h);
    return h->nt == 1 ? k_cpair<DAMP, true, 0>
           : m == 0   ? k_cpair<DAMP, false, 0>
           : m == 1   ? k_cpair<DAMP, false, 1>
                      : k_cpair<DAMP, false, 2>;
}

int cp_pair(CudaD3* h) {
    const size_t dyn = cpair_smem(h);
    const int d = h->P.damping;
    void (*kern)(CPA) = d == 1   ? cpair_kernel<1>(h)
                        : d == 0 ? cpair_kernel<0>(h)
                        : d == 3 ? cpair_kernel<3>(h)
                                 : cpair_kernel<2>(h);
    cpair_grid(h, kern, dyn);
    kern<<<h->cp_grid, CPTPB, dyn, h->st>>>(cpair_args(h));
    if (atm_launch(h)) return -1;
    unsigned long long* acc = (unsigned long long*)h->cp_acc.p;
    if (comm_sum(h, acc, 5 * (size_t)h->cp_np + 12)) return -1;
    k_cp_final<<<(h->cp_np + 255) / 256, 256, 0, h->st>>>(
        (const int*)h->cp_meta.p, h->cp_np, (const int*)h->cp_perm.p, acc,
        (const float4*)h->d_x.p, (double*)h->d_F.p, (double*)h->d_Eat.p,
        (real*)h->d_dedcn.p);
    if (!h->n3 || h->P.damping == 4)
        k_cp_vfin<<<1, 32, 0, h->st>>>(h->cp_np, acc, (double*)h->d_vir.p);
    return 0;
}
