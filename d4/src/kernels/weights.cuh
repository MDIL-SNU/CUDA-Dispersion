
// Weighting follows dftd4 4.3.0 (LGPL-3.0-or-later).
__device__ __forceinline__ double zeta(double a, double c, double qref, double qmod)
{
    return qmod < 0.0 ? exp(a) : exp(a * (1.0 - exp(c * (1.0 - qref / qmod))));
}
__device__ __forceinline__ double dzeta(double a, double c, double qref, double qmod)
{
    return qmod < 0.0 ? 0.0 : -a * c * exp(c * (1.0 - qref / qmod)) * zeta(a, c, qref, qmod) * qref / (qmod * qmod);
}

__global__ void k_weights(int N, const int* __restrict__ sp, Spec S, const double* __restrict__ cn, const double* __restrict__ q,
                          double* gw, double* v, double* vd, double* vq)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int s = sp[i], nref = S.nref[s];
    const double zi = S.zeff[s], gi = S.eta[s] * D4_GC, c = cn[i], qi = q ? q[i] : 0.0;
    double norm = 0.0, dnorm = 0.0;
    for (int r = 0; r < nref; ++r)
        for (int ig = 1; ig <= S.ngw[s * NR + r]; ++ig) {
            const double wf = ig * D4_WF, d = c - S.refcn[s * NR + r], g = exp(-wf * d * d);
            norm += g;
            dnorm += 2 * wf * (S.refcn[s * NR + r] - c) * g;
        }
    norm = fabs(norm) > EPS_NORM ? 1.0 / norm : 0.0;
    double maxcn = -1e300;
    for (int r = 0; r < nref; ++r) maxcn = fmax(maxcn, S.refcn[s * NR + r]);
    double w[NR], wd[NR], wq[NR];
    for (int r = 0; r < NR; ++r) {
        w[r] = wd[r] = wq[r] = 0.0;
        if (r >= nref) continue;
        double expw = 0.0, expd = 0.0;
        for (int ig = 1; ig <= S.ngw[s * NR + r]; ++ig) {
            const double wf = ig * D4_WF, d = c - S.refcn[s * NR + r], g = exp(-wf * d * d);
            expw += g;
            expd += 2 * wf * (S.refcn[s * NR + r] - c) * g;
        }
        double gwk = expw * norm;
        if (!isfinite(gwk) || norm == 0.0) gwk = fabs(maxcn - S.refcn[s * NR + r]) < 1e-12 ? 1.0 : 0.0;
        const double qr = S.refq[s * NR + r] + zi;
        const double z = zeta(D4_GA, gi, qr, qi + zi);
        double dgwk = norm * (expd - expw * dnorm * norm);
        if (!isfinite(dgwk) || norm == 0.0) dgwk = 0.0;
        w[r] = gwk * z;
        wq[r] = gwk * dzeta(D4_GA, gi, qr, qi + zi);
        wd[r] = dgwk * z;
    }
    if (gw)
        for (int r = 0; r < NR; ++r) gw[i * NR + r] = w[r];
    for (int t = 0; t < S.ns; ++t) {
        const double* R6 = S.refc6 + (size_t)(s * S.ns + t) * NR * NR;
        for (int b = 0; b < NR; ++b) {
            double a0 = 0, a1 = 0, a2 = 0;
            for (int a = 0; a < nref; ++a) {
                a0 += w[a] * R6[a * NR + b];
                a1 += wd[a] * R6[a * NR + b];
                a2 += wq[a] * R6[a * NR + b];
            }
            const size_t o = ((size_t)i * S.ns + t) * NR + b;
            if (v) v[o] = a0;
            if (vd) vd[o] = a1;
            if (vq) vq[o] = a2;
        }
    }
}
