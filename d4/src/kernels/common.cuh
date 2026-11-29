
struct Spec {
    int ns;
    const int *nref, *ngw;
    const double *refcn, *refq;
    const double *zeff, *eta, *r4r2, *rcov, *en;
    const double *chi, *eeta, *rad, *kcnchi;
    const double* refc6;
};

struct Damp {
    double s6, s8, s9, a1, a2;
};

struct Ew {
    int mode;
    int nws, nd, ng;
    const double *ws, *dt, *G, *gfac;
    double alpha, rcut2;
};

__device__ __forceinline__ double en_factor(const Spec& S, int a, int b)
{
    const double d = fabs(S.en[a] - S.en[b]) + K5;
    return K4 * exp(-d * d / K6);
}

__device__ __forceinline__ double dot7(const double* a, const double* b)
{
    double s = 0;
#pragma unroll
    for (int k = 0; k < NR; ++k) s += a[k] * b[k];
    return s;
}
