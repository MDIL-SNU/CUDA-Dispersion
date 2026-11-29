
__global__ void k_cngrad(int b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Cut cut, Grid G,
                         const double* __restrict__ dedcn, const double* __restrict__ cq, double* __restrict__ out)
{
    extern __shared__ int pre[];
    const int i = b + blockIdx.x, si = sp[i];
    double acc[12];
    for (int k = 0; k < 12; ++k) acc[k] = 0.0;
    for_pairs(G, i, x, pre, [&](int j, double dx, double dy, double dz) {
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > cut.cn * cut.cn || r2 < 1e-12) return;
        const int sj = sp[j];
        const double r = sqrt(r2), rc = S.rcov[si] + S.rcov[sj], y = KCN * (r - rc) / rc;
        const double dc = -(KCN * exp(-y * y)) / (SQRTPI * rc);
        double coef = en_factor(S, si, sj) * dc * (dedcn[i] + dedcn[j]);
        if (r2 <= cut.cnq * cut.cnq) coef += dc * (cq[i] + cq[j]);
        const double f = coef / r, gx = f * dx, gy = f * dy, gz = f * dz;
        acc[0] += gx, acc[1] += gy, acc[2] += gz;
        acc[3] += 0.5 * gx * dx, acc[4] += 0.5 * gx * dy, acc[5] += 0.5 * gx * dz;
        acc[6] += 0.5 * gy * dx, acc[7] += 0.5 * gy * dy, acc[8] += 0.5 * gy * dz;
        acc[9] += 0.5 * gz * dx, acc[10] += 0.5 * gz * dy, acc[11] += 0.5 * gz * dz;
    });
    block_store<12>(acc, out + 12 * i);
}

template <bool TAB>
__global__ void __launch_bounds__(BT) k_cngrad32(int b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Cut cut, Grid G,
                                                PairX P, const double* __restrict__ dedcn, const double* __restrict__ cq,
                                                const float2* __restrict__ dc32, double* __restrict__ out)
{
    const int i = b + blockIdx.x, si = sp[i], ns = S.ns;
    double acc[12];
    for (int k = 0; k < 12; ++k) acc[k] = 0.0;
    float g[3] = {0.f, 0.f, 0.f}, sg[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const float2 Di = dc32[i];
    float* ex;
    int* pre;
    loop32<TAB>(G, P, i, ex, pre,
        [&](int j, int sj, float dx, float dy, float dz, float r2) -> bool {
            if (r2 > cut.cn_hi) return false;
            if (r2 >= cut.cn_lo || r2 < 1.f) return true;
            const float4 pc = __ldg(P.pc + si * ns + sj);
            const float r = sqrtf(r2), y = pairp::cn_y(r, pc.x);
            if (y < pairp::Y0 || (r2 >= cut.cnq_lo && r2 <= cut.cnq_hi)) return true;
            const float f = pairp::cng_far(r, y, pc, Di, dc32[j], r2 < cut.cnq_lo), gx = f * dx, gy = f * dy, gz = f * dz;
            g[0] += gx, g[1] += gy, g[2] += gz;
            sg[0] += 0.5f * gx * dx, sg[1] += 0.5f * gx * dy, sg[2] += 0.5f * gx * dz;
            sg[3] += 0.5f * gy * dy, sg[4] += 0.5f * gy * dz, sg[5] += 0.5f * gz * dz;
            return false;
        },
        [&](int c) {
            double d[3];
            const int j = pair_at(G, i, x, pre, c, d);
            const double dx = d[0], dy = d[1], dz = d[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > cut.cn * cut.cn || r2 < 1e-12) return;
            const int sj = sp[j];
            const double r = sqrt(r2), rc = S.rcov[si] + S.rcov[sj], y = KCN * (r - rc) / rc;
            const double dc = -(KCN * exp(-y * y)) / (SQRTPI * rc);
            double coef = en_factor(S, si, sj) * dc * (dedcn[i] + dedcn[j]);
            if (r2 <= cut.cnq * cut.cnq) coef += dc * (cq[i] + cq[j]);
            const double f = coef / r, gx = f * dx, gy = f * dy, gz = f * dz;
            acc[0] += gx, acc[1] += gy, acc[2] += gz;
            acc[3] += 0.5 * gx * dx, acc[4] += 0.5 * gx * dy, acc[5] += 0.5 * gx * dz;
            acc[6] += 0.5 * gy * dx, acc[7] += 0.5 * gy * dy, acc[8] += 0.5 * gy * dz;
            acc[9] += 0.5 * gz * dx, acc[10] += 0.5 * gz * dy, acc[11] += 0.5 * gz * dz;
        },
        [] {});
    acc[0] += (double)g[0], acc[1] += (double)g[1], acc[2] += (double)g[2];
    acc[3] += (double)sg[0], acc[4] += (double)sg[1], acc[5] += (double)sg[2];
    acc[6] += (double)sg[1], acc[7] += (double)sg[3], acc[8] += (double)sg[4];
    acc[9] += (double)sg[2], acc[10] += (double)sg[4], acc[11] += (double)sg[5];
    block_store<12>(acc, out + 12 * i);
}
