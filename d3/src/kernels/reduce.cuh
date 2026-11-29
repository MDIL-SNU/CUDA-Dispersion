
__global__ void k_fold_acc(const double* __restrict__ acc, double* __restrict__ Eat,
                           double* __restrict__ vir) {
    if (threadIdx.x == 0)
        Eat[0] += acc[0];
    else if (threadIdx.x < 7)
        vir[threadIdx.x - 1] += acc[threadIdx.x];
}

__global__ void k_reduce_owner(int nown, int S, const int* __restrict__ osorted,
                               int own_begin, const double* __restrict__ part,
                               double* __restrict__ F,
                               double* __restrict__ Eat,
                               real* __restrict__ dedcn,
                               double* __restrict__ cn_out,
                               const double* __restrict__ part_cn, int accumulate) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= nown) return;
    int i = osorted[o];
    int k = i - own_begin;
    if (part) {
        double fx = 0, fy = 0, fz = 0, e = 0, d = 0;
        for (int s = 0; s < S; ++s) {
            const double* p = part + ((size_t)s * nown + o) * 5;
            fx += p[0];
            fy += p[1];
            fz += p[2];
            e += p[3];
            d += p[4];
        }
        if (accumulate) {
            F[3 * k] += fx;
            F[3 * k + 1] += fy;
            F[3 * k + 2] += fz;
        } else {
            F[3 * k] = fx;
            F[3 * k + 1] = fy;
            F[3 * k + 2] = fz;
            Eat[k] = e;
            dedcn[i] = (real)d;
        }
    }
    if (part_cn) {
        double c = 0;
        for (int s = 0; s < S; ++s) c += part_cn[(size_t)s * nown + o];
        cn_out[i] = c;
    }
}

__global__ void k_reduce_vir(int S, int nblk, const int* __restrict__ nwork,
                             const double* __restrict__ part_vir,
                             double* __restrict__ vir, int accumulate) {
    __shared__ double red[6][256];
    int nw = *nwork;
    for (int k = 0; k < 6; ++k) {
        double a = 0;
        for (int b = threadIdx.x; b < S * nw; b += blockDim.x) {
            int s = b / nw, w = b - s * nw;
            a += part_vir[((size_t)s * nblk + w) * 6 + k];
        }
        red[k][threadIdx.x] = a;
    }
    __syncthreads();
    if (threadIdx.x < 6) {
        double a = 0;
        for (int t = 0; t < 256; ++t) a += red[threadIdx.x][t];
        if (accumulate)
            vir[threadIdx.x] += a;
        else
            vir[threadIdx.x] = a;
    }
}

__global__ void k_sum_double(int n, const double* __restrict__ v,
                             double* __restrict__ out) {
    __shared__ double red[256];
    double a = 0;
    for (int b = threadIdx.x; b < n; b += blockDim.x) a += v[b];
    red[threadIdx.x] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0;
        for (int k = 0; k < 256; ++k) t += red[k];
        *out = t;
    }
}

#if CUDAD3_PREC == 0

__global__ void k_n3_cn_fin(int N, const int* __restrict__ sidx,
                            const unsigned long long* __restrict__ acc,
                            double* __restrict__ cn) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < N) cn[sidx[p]] = (double)(long long)acc[p] * (1.0 / 1099511627776.0);
}

__global__ void k_n3_f_fin(int N, const int* __restrict__ sidx,
                           const unsigned long long* __restrict__ facc,
                           double* __restrict__ F,
                           const unsigned long long* __restrict__ vacc,
                           double* __restrict__ vir,
                           const unsigned long long* __restrict__ cpvir) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < N) {
        int i = sidx[p];
        for (int c = 0; c < 3; ++c)
            F[3 * i + c] +=
                (double)(long long)facc[3 * p + c] * (1.0 / 70368744177664.0);
    }
    if (p < 6) {
        double v = cpvir ? cp_vget(cpvir, p) : vir[p];
        vir[p] = v + (double)(long long)vacc[p] * (1.0 / 1099511627776.0);
    }
}

constexpr int N3_OUTB = 32;
__global__ void __launch_bounds__(256)
    k_n3_out(int n, int ob, int no, const double* __restrict__ F, double fconv,
             double* __restrict__ Fout, const double* __restrict__ Eat, double ev,
             double* __restrict__ eout, const int* __restrict__ perm,
             double* __restrict__ part, unsigned* __restrict__ done,
             const double* __restrict__ vir, const int* __restrict__ err,
             double* __restrict__ mail) {
    const int t = threadIdx.x, b = blockIdx.x, stride = gridDim.x * blockDim.x;
    if (Fout)
        for (int k = b * blockDim.x + t; k < 3 * no; k += stride)
            Fout[k] = F[3 * (size_t)ob + k] * fconv;
    if (eout)
        for (int k = b * blockDim.x + t; k < no; k += stride)
            eout[k] = Eat[ob + k] * ev;
    __shared__ double red[256];
    __shared__ bool last;
    const int c = (n + gridDim.x - 1) / gridDim.x, e0 = b * c, e1 = min(n, e0 + c);
    double a = 0.0;
    for (int k = e0 + t; k < e1; k += 256) a += Eat[perm ? perm[k] : k];
    red[t] = a;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (t < o) red[t] += red[t + o];
        __syncthreads();
    }
    if (t == 0) {
        part[b] = red[0];
        __threadfence();
        last = atomicAdd(done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (last && t == 0) {
        __threadfence();
        double s = 0.0;
        for (int k = 0; k < (int)gridDim.x; ++k) s += ((volatile double*)part)[k];
        mail[0] = s;
        for (int k = 0; k < 6; ++k) mail[1 + k] = vir[k];
        mail[7] = (double)*err;
        *done = 0u;
    }
}

#endif

__global__ void __launch_bounds__(256)
    k_cp_final(const int* __restrict__ meta, int np, const int* __restrict__ perm,
               unsigned long long* __restrict__ acc, const float4* __restrict__ x,
               double* __restrict__ F, double* __restrict__ Eat,
               real* __restrict__ dedcn) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int a = (s < np && s < meta[0] * CPN) ? perm[s] : -1;
    double f[5] = {0, 0, 0, 0, 0};
    if (a >= 0) {
        for (int u = 0; u < 5; ++u)
            f[u] = (double)(long long)acc[(size_t)u * np + s] * CP_IFIX;
        F[3 * a] = f[0];
        F[3 * a + 1] = f[1];
        F[3 * a + 2] = f[2];
        dedcn[a] = (real)f[3];
        Eat[a] = -0.5 * f[4];
    }
#if !CPN3_VIR
    __shared__ double red[6][8];
    double v[6] = {0, 0, 0, 0, 0, 0};
    if (a >= 0) {
        float4 p = x[a];
        v[0] = f[0] * p.x;
        v[1] = f[1] * p.y;
        v[2] = f[2] * p.z;
        v[3] = f[0] * p.y;
        v[4] = f[0] * p.z;
        v[5] = f[1] * p.z;
    }
    for (int u = 0; u < 6; ++u)
        for (int o = 16; o > 0; o >>= 1)
            v[u] += __shfl_xor_sync(0xffffffffu, v[u], o);
    if ((threadIdx.x & 31) == 0)
        for (int u = 0; u < 6; ++u) red[u][threadIdx.x >> 5] = v[u];
    __syncthreads();
    if (threadIdx.x < 6) {
        double t = 0;
        for (int w = 0; w < 8; ++w) t += red[threadIdx.x][w];
        cp_vadd(acc + (size_t)5 * np, threadIdx.x, t);
    }
#else
    (void)x;
#endif
}

__global__ void k_cp_vfin(int np, const unsigned long long* __restrict__ acc,
                          double* __restrict__ vir) {
    if (threadIdx.x < 6)
        vir[threadIdx.x] = cp_vget(acc + (size_t)5 * np, threadIdx.x);
}

__global__ void k_mail_out(const double* __restrict__ mail, double* __restrict__ E,
                           double* __restrict__ vir) {
    if (E) *E = mail[0] * AU_TO_EV;
    if (vir) {
        vir[0] = mail[1] * AU_TO_EV;
        vir[4] = mail[2] * AU_TO_EV;
        vir[8] = mail[3] * AU_TO_EV;
        vir[1] = vir[3] = mail[4] * AU_TO_EV;
        vir[2] = vir[6] = mail[5] * AU_TO_EV;
        vir[5] = vir[7] = mail[6] * AU_TO_EV;
    }
}

__global__ void k_end_out(int nown, const double* __restrict__ Esum,
                          const double* __restrict__ v6,
                          const double* __restrict__ F, const double* __restrict__ Eat,
                          double fconv, double* __restrict__ E, double* __restrict__ Fo,
                          double* __restrict__ vir, double* __restrict__ eo) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x,
              stride = gridDim.x * blockDim.x;
    if (Fo)
        for (int k = t; k < 3 * nown; k += stride) Fo[k] = F[k] * fconv;
    if (eo)
        for (int k = t; k < nown; k += stride) eo[k] = Eat[k] * AU_TO_EV;
    if (t) return;
    if (E) *E = nown > 0 ? *Esum * AU_TO_EV : 0.0;
    if (vir) {
        const double z[6] = {0, 0, 0, 0, 0, 0};
        const double* v = nown > 0 ? v6 : z;
        vir[0] = v[0] * AU_TO_EV;
        vir[4] = v[1] * AU_TO_EV;
        vir[8] = v[2] * AU_TO_EV;
        vir[1] = vir[3] = v[3] * AU_TO_EV;
        vir[2] = vir[6] = v[4] * AU_TO_EV;
        vir[5] = vir[7] = v[5] * AU_TO_EV;
    }
}
