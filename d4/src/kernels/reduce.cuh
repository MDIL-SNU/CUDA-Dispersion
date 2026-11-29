
template <int K>
__device__ void block_store(double (&v)[K], double* out)
{
    __shared__ double sh[K][BT / 32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        double s = v[k];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) sh[k][w] = s;
    }
    __syncthreads();
    if (threadIdx.x < K) {
        double s = 0;
        for (int i = 0; i < BT / 32; ++i) s += sh[threadIdx.x][i];
        out[threadIdx.x] = s;
    }
}

__device__ int block_prefix(int* pre, int n)
{
    __shared__ int ws[BT / 32];
    const int per = (n + BT - 1) / BT, lo = min(n, (int)threadIdx.x * per), hi = min(n, lo + per);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int s = 0;
    for (int k = lo; k < hi; ++k) s += pre[k + 1];
    int v = s;
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += t;
    }
    if (lane == 31) ws[w] = v;
    __syncthreads();
    int run = v - s;
    for (int k = 0; k < w; ++k) run += ws[k];
    for (int k = lo; k < hi; ++k) {
        const int c = pre[k + 1];
        pre[k + 1] = run + c;
        run += c;
    }
    if (threadIdx.x == 0) pre[0] = 0;
    __syncthreads();
    return pre[n];
}

__device__ int block_compact(bool flag, int* wc, int& tot)
{
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const unsigned bal = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) wc[w] = __popc(bal);
    __syncthreads();
    int off = 0;
    tot = 0;
    for (int k = 0; k < BT / 32; ++k) off += k < w ? wc[k] : 0, tot += wc[k];
    __syncthreads();
    return off + __popc(bal & ((1u << lane) - 1u));
}

__global__ void k_sum9(int nb, const double* __restrict__ part, double* __restrict__ out)
{
    if (threadIdx.x >= 9) return;
    double s = 0;
    for (int b = 0; b < nb; ++b) s += part[9 * b + threadIdx.x];
    out[threadIdx.x] = s;
}
