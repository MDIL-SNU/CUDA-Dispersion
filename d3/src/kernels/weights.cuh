
__global__ void k_weights(int N, const double* __restrict__ cn,
                          const int* __restrict__ type,
                          const double* __restrict__ cnref,
                          const int* __restrict__ mxc, real4* __restrict__ w2,
                          real4* __restrict__ w3,
                          real* __restrict__ dw, int w4,
                          real4* __restrict__ w2n, int* __restrict__ fbflag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int t = type[i];
    double cni = cn[i];
    int m = mxc[t];
    float r[MAXC];
    double e[MAXC];
    double smax = -1e300;
    int astar = 0;
    float rmin = 9999.0f;
    for (int a = 0; a < MAXC; ++a) {
        if (a < m) {
            double d = cnref[t * MAXC + a] - cni;
            r[a] = (float)(d * d);
            if (r[a] < rmin) {
                rmin = r[a];
                astar = a;
            }
            e[a] = (double)K3 * (d * d);
            if (e[a] > smax) smax = e[a];
        } else {
            r[a] = 0.f;
            e[a] = -1e300;
        }
    }
    real w[MAXC], dwv[MAXC];
    double sw = 0, sdw = 0, wd[MAXC], dd[MAXC];
    for (int a = 0; a < MAXC; ++a) {
        wd[a] = (a < m) ? exp(e[a] - smax) : 0.0;
        dd[a] = wd[a] * 2.0 * (double)K3 * (cni - (a < m ? cnref[t * MAXC + a] : 0.0));
        sw += wd[a];
        sdw += dd[a];
    }
    for (int a = 0; a < MAXC; ++a) {
        w[a] = (real)(wd[a] / sw);
        dwv[a] = (real)((dd[a] - wd[a] / sw * sdw) / sw);
    }
#if CUDAD3_C6_DIRECT
    w2[i] = make_real4((real)cni, 0, 0, 0);
    w3[i] = make_real4(0, 0, 0, pack_int_real((t << 4) | astar));
#else
    real tj = (real)(smax + log(sw));
    w2[i] = make_real4(w[0], w[1], w[2], w[3]);
    w3[i] = make_real4(w[4], (real)1, tj, pack_int_real((t << 4) | astar));
#if CUDAD3_W4
    if (w4) {
        w2n[i] = make_real4(w[0], w[1], w[2], w[3]);
        if (tj < (real)(FALLBACK_LOG * 0.5)) atomicOr(fbflag, 1);
    }
#else
    (void)w4;
    (void)w2n;
    (void)fbflag;
#endif
#endif
    for (int a = 0; a < MAXC; ++a) dw[i * (MAXC + 1) + a] = dwv[a];
    dw[i * (MAXC + 1) + MAXC] = 0;
}

__global__ void k_gather_w(int N, const int* __restrict__ sidx,
                           const real4* __restrict__ w2,
                           const real4* __restrict__ w3, real4* __restrict__ sw2,
                           real4* __restrict__ sw3) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    int i = sidx[p];
    sw2[p] = w2[i];
    sw3[p] = w3[i];
}

__global__ void k_c6table(int N, const double* __restrict__ cn,
                          const int* __restrict__ type,
                          const double* __restrict__ cnref,
                          const int* __restrict__ mxc,
                          const real* __restrict__ c6ref, int nt1,
                          float* __restrict__ c6t, float* __restrict__ dc6a,
                          float* __restrict__ dc6b) {
    size_t P = (size_t)N * (N + 1) / 2;
    size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    double nn = N;
    int i = (int)((2.0 * nn + 1.0 -
                   sqrt((2.0 * nn + 1.0) * (2.0 * nn + 1.0) - 8.0 * (double)p)) /
                  2.0);
    if (i < 0) i = 0;
    if (i >= N) i = N - 1;
    while (i > 0 && (size_t)i * N - (size_t)i * (i - 1) / 2 > p) --i;
    while (i + 1 < N && (size_t)(i + 1) * N - (size_t)(i + 1) * i / 2 <= p) ++i;
    int j = (int)(p - ((size_t)i * N - (size_t)i * (i - 1) / 2)) + i;
    int ti = type[i], tj = type[j];
    float cni = (float)cn[i], cnj = (float)cn[j];
    const real* c6 = c6ref + ((size_t)ti * nt1 + tj) * MAXC * MAXC;
    const double* cri = cnref + (size_t)ti * MAXC;
    const double* crj = cnref + (size_t)tj * MAXC;
    int mi = mxc[ti], mj = mxc[tj];
    double num = 0, den = 0, dni = 0, dnj = 0, ddi = 0, ddj = 0, c6mem = -1e99;
    float rsave = 9999.f;
    for (int a = 0; a < mi; ++a) {
        for (int b = 0; b < mj; ++b) {
            float c6ab = (float)c6[a * MAXC + b];
            if (!(c6ab > 0.f)) continue;
            float di = (float)cri[a] - cni, dj = (float)crj[b] - cnj;
            float r = di * di + dj * dj;
            if (r < rsave) {
                rsave = r;
                c6mem = c6ab;
            }
            double w = exp((double)K3 * (double)r);
            num += c6ab * w;
            den += w;
            double wi = w * 2.0 * (double)K3 * ((double)cni - (double)cri[a]);
            double wj = w * 2.0 * (double)K3 * ((double)cnj - (double)crj[b]);
            dni += c6ab * wi;
            ddi += wi;
            dnj += c6ab * wj;
            ddj += wj;
        }
    }
    if (den > 1e-99) {
        double rc = 1.0 / den, c = num * rc;
        c6t[p] = (float)c;
        dc6a[p] = (float)(rc * (dni - c * ddi));
        dc6b[p] = (float)(rc * (dnj - c * ddj));
    } else {
        c6t[p] = (float)c6mem;
        dc6a[p] = 0.f;
        dc6b[p] = 0.f;
    }
}

__global__ void k_cp_prep(
    const int* __restrict__ meta, int np, const int* __restrict__ perm,
    const float4* __restrict__ x, const double* __restrict__ cn,
    const int* __restrict__ type, const double* __restrict__ cnref,
    const int* __restrict__ mxc, const double* __restrict__ c6d,
    const float4* __restrict__ pc, int nt, int il4, float4* __restrict__ jr,
    float4* __restrict__ ir, float2* __restrict__ r4,
    unsigned long long* __restrict__ acc, int* __restrict__ fbflag) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < 12) acc[(size_t)5 * np + s] = 0ull;
    if (s >= np || s >= meta[0] * CPN) return;
    for (int k = 0; k < 5; ++k) acc[(size_t)k * np + s] = 0ull;
    int a = perm[s];
    const int nt1 = nt + 1;
    const size_t rs = il4 ? 1 : (size_t)np, ss = il4 ? 4 : 1;
    if (a < 0) {
        jr[s] = make_float4(-CP_FAR, -CP_FAR, -CP_FAR, __int_as_float(1 << 4));
        jr[(size_t)np + s] = make_float4(0.f, 0.f, 0.f, 0.f);
        jr[2 * (size_t)np + s] = make_float4(0.f, 0.f, 0.f, 0.f);
        jr[3 * (size_t)np + s] = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int t = 0; t < nt; ++t) {
            float4* q = ir + (size_t)t * 4 * np + s * ss;
            q[0] = make_float4(CP_FAR, CP_FAR, CP_FAR, 0.f);
            q[rs] = make_float4(0.f, 0.f, 0.f, 0.f);
            q[2 * rs] = make_float4(0.f, 0.f, 0.f, 0.f);
            q[3 * rs] = make_float4(0.f, 1.f, 1.f, 0.f);
        }
        r4[s] = make_float2(0.f, __int_as_float(1 * nt1 * 25));
        return;
    }
    int t = type[a];
    double cni = cn[a];
    int m = mxc[t];
    float r[MAXC];
    double e[MAXC], w[MAXC], dw[MAXC];
    double smax = -1e300;
    int astar = 0;
    float rmin = 9999.0f;
    for (int b = 0; b < MAXC; ++b) {
        if (b < m) {
            double d = cnref[t * MAXC + b] - cni;
            r[b] = (float)(d * d);
            if (r[b] < rmin) {
                rmin = r[b];
                astar = b;
            }
            e[b] = (double)K3 * (d * d);
            if (e[b] > smax) smax = e[b];
        } else
            e[b] = -1e300;
    }
    double sw = 0, sdw = 0;
    for (int b = 0; b < MAXC; ++b) {
        w[b] = (b < m) ? exp(e[b] - smax) : 0.0;
        dw[b] = w[b] * 2.0 * (double)K3 * (cni - (b < m ? cnref[t * MAXC + b] : 0.0));
        sw += w[b];
        sdw += dw[b];
    }
    float tlog = (float)(smax + log(sw));
    double wh[MAXC], dl[MAXC];
    for (int b = 0; b < MAXC; ++b) {
        wh[b] = w[b] / sw;
        dl[b] = (dw[b] - wh[b] * sdw) / sw;
    }
    float4 p = x[a];
    int packed = (t << 4) | astar;
    jr[s] = make_float4(p.x, p.y, p.z, __int_as_float(packed));
    jr[(size_t)np + s] =
        make_float4((float)wh[0], (float)wh[1], (float)wh[2], (float)wh[3]);
    jr[2 * (size_t)np + s] =
        make_float4((float)wh[4], (float)dl[0], (float)dl[1], (float)dl[2]);
    jr[3 * (size_t)np + s] = make_float4((float)dl[3], (float)dl[4], tlog, 0.f);
    for (int tt = 1; tt <= nt; ++tt) {
        const double* c6 = c6d + ((size_t)t * nt1 + tt) * MAXC * MAXC;
        double v[MAXC], dv[MAXC];
        for (int b = 0; b < MAXC; ++b) {
            double s1 = 0, s2 = 0;
            for (int a2 = 0; a2 < MAXC; ++a2) {
                s1 += c6[a2 * MAXC + b] * wh[a2];
                s2 += c6[a2 * MAXC + b] * dl[a2];
            }
            v[b] = s1;
            dv[b] = s2;
        }
        float4 k4 = pc[t * nt1 + tt];
        float4* q = ir + (size_t)(tt - 1) * 4 * np + s * ss;
        q[0] = make_float4(p.x, p.y, p.z, (float)v[0]);
        q[rs] = make_float4((float)v[1], (float)v[2], (float)v[3], (float)v[4]);
        q[2 * rs] =
            make_float4((float)dv[0], (float)dv[1], (float)dv[2], (float)dv[3]);
        q[3 * rs] = make_float4((float)dv[4], k4.x, k4.y, k4.z);
    }
    r4[s] = make_float2(tlog, __int_as_float(t * nt1 * 25 + astar * 5));
    if (tlog <= (float)(FALLBACK_LOG * 0.5) + 1.0f) atomicOr(fbflag, 1);
}
