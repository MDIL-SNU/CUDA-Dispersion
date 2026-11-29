
void virial9(const volatile double* v, double* out) {
    out[0] = v[0] * AU_TO_EV;
    out[4] = v[1] * AU_TO_EV;
    out[8] = v[2] * AU_TO_EV;
    out[1] = out[3] = v[3] * AU_TO_EV;
    out[2] = out[6] = v[4] * AU_TO_EV;
    out[5] = out[7] = v[5] * AU_TO_EV;
}

float ms_between(cudaEvent_t a, cudaEvent_t b) {
    float f = 0;
    if (cudaEventElapsedTime(&f, a, b) != cudaSuccess) {
        cudaGetLastError();
        return 0.f;
    }
    return f;
}

void store_timings(CudaD3* h) {
    h->timings[0] = ms_between(h->ev[0], h->ev[7]);
    h->timings[6] = ms_between(h->ev[7], h->ev[1]);
    h->timings[1] = ms_between(h->ev[1], h->ev[2]);
    h->timings[2] = ms_between(h->ev[2], h->ev[3]);
    h->timings[3] = ms_between(h->ev[3], h->ev[4]);
    h->timings[4] = ms_between(h->ev[4], h->ev[5]);
    h->timings[5] = ms_between(h->ev[5], h->ev[6]);
    h->timings[7] = (double)h->graph_hits;
    h->ntim = 8;
}

void add_timings(CudaD3* h) {
    h->timings[0] += ms_between(h->ev[0], h->ev[7]);
    h->timings[6] += ms_between(h->ev[7], h->ev[1]);
    h->timings[1] += ms_between(h->ev[1], h->ev[2]);
    h->timings[2] += ms_between(h->ev[2], h->ev[3]);
    h->timings[3] += ms_between(h->ev[3], h->ev[4]);
    h->timings[4] += ms_between(h->ev[4], h->ev[5]);
    h->timings[5] += ms_between(h->ev[5], h->ev[6]);
    h->timings[7] += 1;
}

int end_flags(CudaD3* h) {
    if (!h->flags) return fail(h, "cuda-d3: pinned flags");
    CK(cudaMemcpyAsync(h->flags, h->d_err.p, 4, cudaMemcpyDeviceToHost, h->st));
    if (h->cp_on)
        CK(cudaMemcpyAsync(h->flags + 8, h->cp_meta.p, 8 * 4, cudaMemcpyDeviceToHost,
                           h->st));
    return 0;
}

int check_flags(CudaD3* h) {
    h->began = false;
    if (h->flags[0] & 2) return fail(h, "cuda-d3: an atom type outside 1..ntypes");
    if (h->flags[0])
        return fail(h,
                    "cuda-d3: an atom lies outside the box along a non-periodic "
                    "direction");
    if (h->cp_on && h->flags[8 + 3]) {
        memcpy(h->cp_meta_h, h->flags + 8, 8 * 4);
        h->redo = true;
    }
    return 0;
}
