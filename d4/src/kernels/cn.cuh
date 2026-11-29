
__global__ void k_cn(int b, const double* __restrict__ x, const int* __restrict__ sp, Grid G, Spec S, Cut cut, double* __restrict__ out)
{
    extern __shared__ int pre[];
    const int i = b + blockIdx.x, si = sp[i];
    double acc[2] = {0.0, 0.0};
    for_pairs(G, i, x, pre, [&](int j, double dx, double dy, double dz) {
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > cut.cn * cut.cn || r2 < 1e-12) return;
        const int sj = sp[j];
        const double r = sqrt(r2), rc = S.rcov[si] + S.rcov[sj];
        const double f = 0.5 * erfc(KCN * (r - rc) / rc);
        acc[0] += en_factor(S, si, sj) * f;
        if (r2 <= cut.cnq * cut.cnq) acc[1] += f;
    });
    block_store<2>(acc, out + 2 * i);
}

__global__ void k_cn_post(int N, const int* __restrict__ sp, Spec S, const double* __restrict__ buf, double* cn, double* xr,
                          double* dxdcn)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int s = sp[i];
    cn[i] = buf[2 * i];
    const double cr = buf[2 * i + 1];
    const double cq = log(1.0 + exp(CN_MAX)) - log(1.0 + exp(CN_MAX - cr));
    const double dlog = exp(CN_MAX) / (exp(CN_MAX) + exp(cr));
    const double tmp = S.kcnchi[s] / sqrt(cq + 1e-14);
    xr[i] = -S.chi[s] + tmp * cq;
    dxdcn[i] = 0.5 * tmp * dlog;
}

template <bool TAB>
__global__ void __launch_bounds__(BT) k_cn32(int b, const double* __restrict__ x, const int* __restrict__ sp, Grid G, Spec S,
                                            Cut cut, PairX P, double* __restrict__ out)
{
    const int i = b + blockIdx.x, si = sp[i], ns = S.ns;
    double acc[2] = {0.0, 0.0};
    float a0 = 0.f, a1 = 0.f;
    float* ex;
    int* pre;
    loop32<TAB>(G, P, i, ex, pre,
        [&](int j, int sj, float dx, float dy, float dz, float r2) -> bool {
            if (r2 > cut.cn_hi) return false;
            if (r2 >= cut.cn_lo || r2 < 1.f) return true;
            const float4 pc = __ldg(P.pc + si * ns + sj);
            const float y = pairp::cn_y(sqrtf(r2), pc.x);
            if (y < pairp::Y0 || (r2 >= cut.cnq_lo && r2 <= cut.cnq_hi)) return true;
            const float f = pairp::cn_far(y);
            a0 = fmaf(pc.y, f, a0);
            if (r2 < cut.cnq_lo) a1 += f;
            return false;
        },
        [&](int c) {
            double d[3];
            const int j = pair_at(G, i, x, pre, c, d);
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (r2 > cut.cn * cut.cn || r2 < 1e-12) return;
            const int sj = sp[j];
            const double r = sqrt(r2), rc = S.rcov[si] + S.rcov[sj];
            const double f = 0.5 * erfc(KCN * (r - rc) / rc);
            acc[0] += en_factor(S, si, sj) * f;
            if (r2 <= cut.cnq * cut.cnq) acc[1] += f;
        },
        [] {});
    acc[0] += (double)a0, acc[1] += (double)a1;
    block_store<2>(acc, out + 2 * i);
}
