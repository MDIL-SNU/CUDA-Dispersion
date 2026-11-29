
constexpr double ATM_IFX = 1.0 / 1152921504606846976.0;
constexpr double ATM_IFXE = 1.0 / 1125899906842624.0;

__global__ void k_atm_dedcn(int N, const int* __restrict__ perm,
                            const unsigned long long* __restrict__ w,
                            real* __restrict__ dedcn) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < N) dedcn[perm ? perm[p] : p] -= (real)((double)(long long)w[p] * ATM_IFX);
}

__global__ void k_atm_bout(int N, int B, const unsigned long long* __restrict__ acc,
                           double* __restrict__ F, double* __restrict__ E,
                           double* __restrict__ vir) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < N)
        for (int c = 0; c < 3; ++c)
            F[3 * (size_t)t + c] -= (double)(long long)acc[3 * (size_t)t + c] * ATM_IFX;
    if (t < B) {
        const unsigned long long* e = acc + 4 * (size_t)N + 10 * (size_t)t;
        const int m[6] = {1, 5, 9, 2, 3, 6};
        E[t] += (double)(long long)e[0] * ATM_IFXE;
        for (int k = 0; k < 6; ++k) vir[6 * t + k] -= (double)(long long)e[m[k]] * ATM_IFXE;
    }
}

__global__ void k_atm_out(int N, int ob, int no, const int* __restrict__ perm,
                          const unsigned long long* __restrict__ acc,
                          double* __restrict__ F, double* __restrict__ Eat,
                          double* __restrict__ vir) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < N) {
        const int i = perm ? perm[p] : p;
        if (i >= ob && i < ob + no)
            for (int c = 0; c < 3; ++c)
                F[3 * (size_t)(i - ob) + c] -=
                    (double)(long long)acc[3 * (size_t)p + c] * ATM_IFX;
    }
    if (p == 0 && ob == 0 && no > 0) {
        const unsigned long long* e = acc + 4 * (size_t)N;
        const int m[6] = {1, 5, 9, 2, 3, 6};
        Eat[0] += (double)(long long)e[0] * ATM_IFXE;
        for (int k = 0; k < 6; ++k) vir[k] -= (double)(long long)e[m[k]] * ATM_IFXE;
    }
}
