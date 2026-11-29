#pragma once

namespace gb {

constexpr double SAI_RS = 5.0, SAI_RR = 8.0;
constexpr int SAI_CHUNK = 512;

template <class T>
__global__ void k_ptrs(int n, T* base, size_t stride, T** out)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < n) out[b] = base + stride * b;
}

__device__ __forceinline__ double sai_q(const double* d)
{
    return __dadd_rn(__dadd_rn(__dmul_rn(d[0], d[0]), __dmul_rn(d[1], d[1])), __dmul_rn(d[2], d[2]));
}

template <bool FILL>
__global__ void k_sai_rows(int b, const double* __restrict__ x, Grid G, double rc2, int cap, int* __restrict__ cnt, int* __restrict__ cmax,
                           int* __restrict__ ej, double* __restrict__ ed)
{
    extern __shared__ int pre[];
    __shared__ int wc[BT / 32];
    const int row = blockIdx.x, i = b + row;
    const int tot = pairs_prefix(G, i, pre);
    int n = 0;
    for (int base = 0; base < tot; base += BT) {
        const int c = base + threadIdx.x;
        double d[3] = {0, 0, 0}, r2 = 1e300;
        int j = 0;
        if (c < tot) j = pair_at(G, i, x, pre, c, d), r2 = sai_q(d);
        const bool in = r2 <= rc2 && r2 >= SQEPS * SQEPS;
        int t;
        const int k = n + block_compact(in, wc, t);
        if (FILL && in && k < cap) {
            const size_t e = (size_t)row * cap + k;
            ej[e] = j, ed[3 * e] = d[0], ed[3 * e + 1] = d[1], ed[3 * e + 2] = d[2];
        }
        n += t;
    }
    if (threadIdx.x == 0) {
        cnt[row] = n;
        if (!FILL) atomicMax(cmax, n);
    }
}

__global__ void k_sai_cnt(int b, int no, int cap, const int* __restrict__ cnt, const double* __restrict__ ed, double rs2, double rr2, double* c2)
{
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (r >= no) return;
    int nj = 0, nr = 0;
    for (int k = lane; k < cnt[r]; k += 32) {
        const double q = sai_q(ed + 3 * ((size_t)r * cap + k));
        nj += q <= rs2, nr += q <= rr2;
    }
    for (int o = 16; o > 0; o >>= 1) nj += __shfl_xor_sync(FULL, nj, o), nr += __shfl_xor_sync(FULL, nr, o);
    if (lane == 0) c2[2 * (b + r)] = nj + 1, c2[2 * (b + r) + 1] = nr + 1;
}

template <class T>
__device__ __forceinline__ T sai_entry(int a, int c, const T* dx, const T* rad, const int* at, const int* __restrict__ sp, const Spec& S)
{
    if (a == c) return (T)(S.eeta[sp[at[a]]] + SQRT2PI / S.rad[sp[at[a]]]);
    const T u = dx[3 * c] - dx[3 * a], v = dx[3 * c + 1] - dx[3 * a + 1], w = dx[3 * c + 2] - dx[3 * a + 2];
    const T d = sqrt(u * u + v * v + w * w);
    return erf(d / sqrt(rad[a] * rad[a] + rad[c] * rad[c])) / d;
}

template <class T>
__global__ void __launch_bounds__(BT) k_sai_gather(int c0, const int* __restrict__ cl, int no, int b, int cap, const int* __restrict__ cnt,
                                                   const int* __restrict__ ej, const double* __restrict__ ed, const int* __restrict__ sp, Spec S,
                                                   double rs2, double rr2, int nRmax, int nJmax, T* __restrict__ A, T* __restrict__ X,
                                                   int* __restrict__ Jl, int* __restrict__ nj)
{
    extern __shared__ double shd[];
    T* dx = (T*)shd;
    T* rad = dx + 3 * nRmax;
    int* at = (int*)(rad + nRmax);
    __shared__ int wc[BT / 32];
    const int col = cl ? cl[blockIdx.x] : c0 + blockIdx.x;
    const int nc = col >= 0 && col < no ? cnt[col] + 1 : 0;
    int nJ = 0, nR = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int base = 0; base < nc; base += BT) {
            const int k = base + threadIdx.x;
            double d[3] = {0.0, 0.0, 0.0};
            int a = b + col;
            if (k > 0 && k < nc) {
                const size_t e = (size_t)col * cap + k - 1;
                a = ej[e], d[0] = ed[3 * e], d[1] = ed[3 * e + 1], d[2] = ed[3 * e + 2];
            }
            const double q = sai_q(d);
            const bool in = k < nc && (pass ? q > rs2 && q <= rr2 : q <= rs2);
            int t;
            const int p = nR + block_compact(in, wc, t);
            if (in && p < nRmax) {
                at[p] = a, rad[p] = (T)S.rad[sp[a]];
                for (int c = 0; c < 3; ++c) dx[3 * p + c] = (T)d[c];
            }
            nR += t;
        }
        if (!pass) nJ = nR;
    }
    __syncthreads();
    nJ = min(nJ, nJmax), nR = min(nR, nRmax);
    const size_t o = (size_t)blockIdx.x * nRmax * nJmax;
    for (int e = threadIdx.x; e < nRmax * nJmax; e += BT) {
        const int c = e / nRmax, r = e - c * nRmax;
        A[o + e] = r < nR && c < nJ ? sai_entry(r, c, dx, rad, at, sp, S) : (T)0;
    }
    for (int c = threadIdx.x; c < nJmax; c += BT) {
        X[(size_t)blockIdx.x * nJmax + c] = c < nJ ? sai_entry(0, c, dx, rad, at, sp, S) : (T)0;
        Jl[(size_t)blockIdx.x * nJmax + c] = c < nJ ? at[c] : -1;
    }
    if (threadIdx.x == 0) nj[blockIdx.x] = nJ;
}

template <class T>
__global__ void k_sai_pad(int nJmax, const int* __restrict__ nj, T* G)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nJmax && c >= nj[blockIdx.y]) G[(size_t)blockIdx.y * nJmax * nJmax + (size_t)c * (nJmax + 1)] = (T)1;
}

template <class T>
__global__ void __launch_bounds__(BT) k_sai_out(int c0, const int* __restrict__ cl, int no, int b, int nJmax, const int* __restrict__ Jl,
                                                const int* __restrict__ nj, const T* __restrict__ X, const int* __restrict__ info, int* fail, int* nfail,
                                                double* __restrict__ out)
{
    __shared__ int wc[BT / 32];
    const int col = cl ? cl[blockIdx.x] : c0 + blockIdx.x;
    if (col < 0 || col >= no) return;
    if (info[blockIdx.x]) {
        if (threadIdx.x == 0) fail[col] = 1, atomicAdd(nfail, 1);
        return;
    }
    const int nJ = nj[blockIdx.x];
    const int* J = Jl + (size_t)blockIdx.x * nJmax;
    const T* m = X + (size_t)blockIdx.x * nJmax;
    double* o = out + (size_t)(b + col) * 2 * nJmax;
    int n = 0;
    for (int base = 0; base < nJmax; base += BT) {
        const int c = base + threadIdx.x;
        bool first = c < nJ;
        double s = 0;
        for (int k = 0; first && k < c; ++k) first = J[k] != J[c];
        if (first)
            for (int k = c; k < nJ; ++k)
                if (J[k] == J[c]) s += (double)m[k];
        int t;
        const int p = n + block_compact(first, wc, t);
        if (first) o[p] = J[c], o[nJmax + p] = s;
        n += t;
    }
    for (int p = n + threadIdx.x; p < nJmax; p += BT) o[p] = -1.0, o[nJmax + p] = 0.0;
}

__global__ void k_sai_sym(int N, int nJmax, const double* __restrict__ all, int* __restrict__ J, double* __restrict__ M)
{
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= N) return;
    const double* ri = all + (size_t)i * 2 * nJmax;
    for (int k = lane; k < nJmax; k += 32) {
        const int j = (int)ri[k];
        J[(size_t)i * nJmax + k] = j;
        double mji = 0.0;
        if (j >= 0) {
            const double* rj = all + (size_t)j * 2 * nJmax;
            for (int kk = 0; kk < nJmax && rj[kk] >= 0; ++kk)
                if ((int)rj[kk] == i) {
                    mji = rj[nJmax + kk];
                    break;
                }
        }
        M[(size_t)i * nJmax + k] = j < 0 ? 0.0 : 0.5 * (ri[nJmax + k] + mji);
    }
}

struct SaiBuild {
    DBuf<double> c2, cols;
    DBuf<float> A32, G32, X32;
    DBuf<double> A64, G64, X64;
    DBuf<float*> pg32, px32;
    DBuf<double*> pg64, px64;
    DBuf<int> Jl, nj, info, inf1, fail, nfail, cl;
    int nJmax = 0, nRmax = 0, n64 = 0;
    void build(const Comm& cm, int N, int no, int cap, const int* cnt, const int* ej, const double* ed, const int* sp, Spec S,
               cusolverDnHandle_t sol, cublasHandle_t blas, cudaStream_t s, DBuf<int>& J, DBuf<double>& M)
    {
        const int b = cm.b, C = SAI_CHUNK;
        const double rs = SAI_RS / BOHR, rr = SAI_RR / BOHR, rs2 = rs * rs, rr2 = rr * rr;
        c2.keep(2 * (size_t)N);
        if (no) k_sai_cnt<<<(unsigned)(((size_t)no * 32 + 127) / 128), 128, 0, s>>>(b, no, cap, cnt, ed, rs2, rr2, c2.p);
        CK(cudaGetLastError());
        cm.gather_dev(c2.p, 2, s);
        const auto hc = c2.down(s);
        nJmax = nRmax = 1;
        for (int i = 0; i < N; ++i) nJmax = std::max(nJmax, (int)hc[2 * i]), nRmax = std::max(nRmax, (int)hc[2 * i + 1]);
        cols.keep((size_t)N * 2 * nJmax);
        n64 = 0;
        const size_t na = (size_t)nRmax * nJmax, ng = (size_t)nJmax * nJmax;
        Jl.keep((size_t)C * nJmax), nj.keep(C), info.keep(C), inf1.keep(1), fail.keep(std::max(no, 1)), nfail.keep(1);
        fail.zero(s), nfail.zero(s);
        auto run = [&](auto* A, auto* G, auto* X, auto** pg, auto** px, const int* clist, int c0) {
            using T = std::remove_pointer_t<decltype(A)>;
            constexpr bool d = std::is_same_v<T, double>;
            const size_t sm = (size_t)nRmax * (4 * sizeof(T) + 4);
            if (sm > 48 * 1024) CK(cudaFuncSetAttribute(k_sai_gather<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
            k_sai_gather<T><<<C, BT, sm, s>>>(c0, clist, no, b, cap, cnt, ej, ed, sp, S, rs2, rr2, nRmax, nJmax, A, X, Jl.p, nj.p);
            const T one = 1, zero = 0;
            if constexpr (d)
                CKS(cublasDgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, nJmax, nJmax, nRmax, &one, A, nRmax, (long long)na, A, nRmax,
                                              (long long)na, &zero, G, nJmax, (long long)ng, C));
            else
                CKS(cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, nJmax, nJmax, nRmax, &one, A, nRmax, (long long)na, A, nRmax,
                                              (long long)na, &zero, G, nJmax, (long long)ng, C));
            k_sai_pad<T><<<dim3((unsigned)((nJmax + 127) / 128), C), 128, 0, s>>>(nJmax, nj.p, G);
            CK(cudaGetLastError());
            if constexpr (d) {
                CKS(cusolverDnDpotrfBatched(sol, CUBLAS_FILL_MODE_LOWER, nJmax, pg, nJmax, info.p, C));
                CKS(cusolverDnDpotrsBatched(sol, CUBLAS_FILL_MODE_LOWER, nJmax, 1, pg, nJmax, px, nJmax, inf1.p, C));
            } else {
                CKS(cusolverDnSpotrfBatched(sol, CUBLAS_FILL_MODE_LOWER, nJmax, pg, nJmax, info.p, C));
                CKS(cusolverDnSpotrsBatched(sol, CUBLAS_FILL_MODE_LOWER, nJmax, 1, pg, nJmax, px, nJmax, inf1.p, C));
            }
            k_sai_out<T><<<C, BT, 0, s>>>(c0, clist, no, b, nJmax, Jl.p, nj.p, X, info.p, fail.p, nfail.p, cols.p);
            CK(cudaGetLastError());
        };
        A32.keep(C * na), G32.keep(C * ng), X32.keep((size_t)C * nJmax), pg32.keep(C), px32.keep(C);
        k_ptrs<float><<<(C + 127) / 128, 128, 0, s>>>(C, G32.p, ng, pg32.p);
        k_ptrs<float><<<(C + 127) / 128, 128, 0, s>>>(C, X32.p, nJmax, px32.p);
        for (int c0 = 0; c0 < no; c0 += C) run(A32.p, G32.p, X32.p, pg32.p, px32.p, nullptr, c0);
        if (nfail.down(s)[0]) {
            const auto hf = fail.down(s);
            std::vector<int> fl;
            for (int c = 0; c < no; ++c)
                if (hf[c]) fl.push_back(c);
            n64 = (int)fl.size();
            nfail.zero(s);
            A64.keep(C * na), G64.keep(C * ng), X64.keep((size_t)C * nJmax), pg64.keep(C), px64.keep(C);
            k_ptrs<double><<<(C + 127) / 128, 128, 0, s>>>(C, G64.p, ng, pg64.p);
            k_ptrs<double><<<(C + 127) / 128, 128, 0, s>>>(C, X64.p, nJmax, px64.p);
            for (size_t k = 0; k < fl.size(); k += C) {
                std::vector<int> part(C, -1);
                std::copy(fl.begin() + k, fl.begin() + std::min(fl.size(), k + C), part.begin());
                cl.keepa(part, s);
                run(A64.p, G64.p, X64.p, pg64.p, px64.p, cl.p, 0);
            }
            if (nfail.down(s)[0]) throw std::runtime_error("SAI normal equations not positive definite (FP64)");
        }
        cm.gather_dev(cols.p, 2 * nJmax, s);
        J.keep((size_t)N * nJmax), M.keep((size_t)N * nJmax);
        k_sai_sym<<<(unsigned)(((size_t)N * 32 + 127) / 128), 128, 0, s>>>(N, nJmax, cols.p, J.p, M.p);
        CK(cudaGetLastError());
    }
};

}
