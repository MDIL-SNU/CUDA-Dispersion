
__global__ void k_two(int b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Cut cut, Damp D, Grid G,
                      const double* __restrict__ gw, const double* __restrict__ v, const double* __restrict__ vd,
                      const double* __restrict__ vq, double* __restrict__ out)
{
    extern __shared__ int pre[];
    const int i = b + blockIdx.x, si = sp[i], ns = S.ns;
    double acc[15];
    for (int k = 0; k < 15; ++k) acc[k] = 0.0;
    for_pairs(G, i, x, pre, [&](int j, double dx, double dy, double dz) {
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > cut.d2 * cut.d2 || r2 < DEPS) return;
        const int sj = sp[j];
        const double rrij = 3 * S.r4r2[si] * S.r4r2[sj];
        const double r0 = D.a1 * sqrt(rrij) + D.a2, r02 = r0 * r0, r04 = r02 * r02;
        const double r4 = r2 * r2, r6 = r4 * r2, r8 = r4 * r4;
        const double t6 = 1.0 / (r6 + r04 * r02), t8 = 1.0 / (r8 + r04 * r04);
        const double d6 = -6 * r4 * t6 * t6, d8 = -8 * r6 * t8 * t8;
        const double e = D.s6 * t6 + D.s8 * rrij * t8, gd = D.s6 * d6 + D.s8 * rrij * d8;
        const double* wj = gw + (size_t)j * NR;
        const size_t o = ((size_t)i * ns + sj) * NR;
        const double c6 = dot7(v + o, wj), dcn = dot7(vd + o, wj), dq = dot7(vq + o, wj);
        const double f = -c6 * gd, gx = f * dx, gy = f * dy, gz = f * dz;
        acc[0] += -0.5 * c6 * e;
        acc[1] += gx, acc[2] += gy, acc[3] += gz;
        acc[4] += -dcn * e;
        acc[5] += -dq * e;
        acc[6] += 0.5 * gx * dx, acc[7] += 0.5 * gx * dy, acc[8] += 0.5 * gx * dz;
        acc[9] += 0.5 * gy * dx, acc[10] += 0.5 * gy * dy, acc[11] += 0.5 * gy * dz;
        acc[12] += 0.5 * gz * dx, acc[13] += 0.5 * gz * dy, acc[14] += 0.5 * gz * dz;
    });
    block_store<15>(acc, out + 15 * i);
}

template <bool TAB>
__global__ void __launch_bounds__(BT) k_two32(int b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Cut cut, Damp D, Grid G,
                                             PairX P, const double* __restrict__ gw, const double* __restrict__ v,
                                             const double* __restrict__ vd, const double* __restrict__ vq,
                                             const float4* __restrict__ gw32, double* __restrict__ out)
{
    const int i = b + blockIdx.x, si = sp[i], ns = S.ns;
    double acc[15];
    for (int k = 0; k < 15; ++k) acc[k] = 0.0;
    float eh = 0.f, el = 0.f, g[3] = {0.f, 0.f, 0.f}, ac = 0.f, aq = 0.f, sg[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float* vs;
    int* pre;
    loop32<TAB>(G, P, i, vs, pre,
        [&](int j, int sj, float dx, float dy, float dz, float r2) -> bool {
            if (r2 > cut.d2_hi) return false;
            if (r2 >= cut.d2_lo || r2 < RN2F) return true;
            const pairp::Two o = pairp::two_far(dx, dy, dz, r2, __ldg(P.pt + si * ns + sj), vs + 7 * sj, 7 * ns, gw32[2 * j],
                                                gw32[2 * j + 1]);
            float s, er;
            pairp::two_sum(eh, o.E, s, er);
            eh = s, el += er;
            for (int k = 0; k < 3; ++k) g[k] += o.g[k];
            ac += o.dcn, aq += o.dq;
            for (int k = 0; k < 6; ++k) sg[k] += o.s[k];
            return false;
        },
        [&](int c) {
            double d[3];
            const int j = pair_at(G, i, x, pre, c, d);
            const double dx = d[0], dy = d[1], dz = d[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > cut.d2 * cut.d2 || r2 < DEPS) return;
            const int sj = sp[j];
            const double rrij = 3 * S.r4r2[si] * S.r4r2[sj];
            const double r0 = D.a1 * sqrt(rrij) + D.a2, r02 = r0 * r0, r04 = r02 * r02;
            const double r4 = r2 * r2, r6 = r4 * r2, r8 = r4 * r4;
            const double t6 = 1.0 / (r6 + r04 * r02), t8 = 1.0 / (r8 + r04 * r04);
            const double d6 = -6 * r4 * t6 * t6, d8 = -8 * r6 * t8 * t8;
            const double e = D.s6 * t6 + D.s8 * rrij * t8, gd = D.s6 * d6 + D.s8 * rrij * d8;
            const double* wj = gw + (size_t)j * NR;
            const size_t o = ((size_t)i * ns + sj) * NR;
            const double c6 = dot7(v + o, wj), dcn = dot7(vd + o, wj), dq = dot7(vq + o, wj);
            const double f = -c6 * gd, gx = f * dx, gy = f * dy, gz = f * dz;
            acc[0] += -0.5 * c6 * e;
            acc[1] += gx, acc[2] += gy, acc[3] += gz;
            acc[4] += -dcn * e;
            acc[5] += -dq * e;
            acc[6] += 0.5 * gx * dx, acc[7] += 0.5 * gx * dy, acc[8] += 0.5 * gx * dz;
            acc[9] += 0.5 * gy * dx, acc[10] += 0.5 * gy * dy, acc[11] += 0.5 * gy * dz;
            acc[12] += 0.5 * gz * dx, acc[13] += 0.5 * gz * dy, acc[14] += 0.5 * gz * dz;
        },
        [&] {
            for (int k = threadIdx.x; k < 3 * ns * NR; k += BT) {
                const int a = k / (ns * NR), r = k % (ns * NR);
                const double* src = a == 0 ? v : (a == 1 ? vd : vq);
                vs[k] = (float)src[(size_t)i * ns * NR + r];
            }
        });
    acc[0] += (double)eh + (double)el;
    acc[1] += (double)g[0], acc[2] += (double)g[1], acc[3] += (double)g[2];
    acc[4] += (double)ac, acc[5] += (double)aq;
    acc[6] += (double)sg[0], acc[7] += (double)sg[1], acc[8] += (double)sg[2];
    acc[9] += (double)sg[1], acc[10] += (double)sg[3], acc[11] += (double)sg[4];
    acc[12] += (double)sg[2], acc[13] += (double)sg[4], acc[14] += (double)sg[5];
    block_store<15>(acc, out + 15 * i);
}

__global__ void k_w32(int N, const double* __restrict__ gw, float* __restrict__ w)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < 8 * N) w[k] = (k & 7) == 7 ? 0.f : (float)gw[(size_t)(k >> 3) * NR + (k & 7)];
}
