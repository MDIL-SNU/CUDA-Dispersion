
std::string setup_key(CudaD3* h, int N, int own_begin, int own_end, const int* tag,
                      int spsort) {
    char kb[512];
    snprintf(kb, sizeof kb,
             "%d %d %d %d | %d %d %d %d %d %d %d %d %d | %d %d %d %d %d %d %d %d %d "
             "| %llu %d %d %d %lld %lld",
             N, own_begin, own_end, tag ? 1 : 0, h->gv.n0, h->gv.n1, h->gv.n2,
             h->gv.m0, h->gv.m1, h->gv.m2, h->gv.p0, h->gv.p1, h->gv.p2, h->gc.n0,
             h->gc.n1, h->gc.n2, h->gc.m0, h->gc.m1, h->gc.m2, h->gc.p0, h->gc.p1,
             h->gc.p2, g_alloc_epoch.load(), h->nt, spsort, h->cp_on, h->cp_cap,
             h->cp_wcap);
    std::string keystr(kb);
    if (h->n3) keystr += " n3 " + std::to_string(h->n3_S);
    if (getenv("CUDAD3_DEBUG"))
        fprintf(stderr,
                "cuda-d3 key: [%s] exec=%d same_as_setup=%d same_as_last=%d "
                "use_graph=%d cn=%s r_cut=%.6f Bohr\n",
                kb, h->setup_exec != nullptr, (int)(keystr == h->setup_key),
                (int)(keystr == h->last_key), (int)h->use_graph,
                h->cn_fd3 ? "fourierd3" : "d3", std::sqrt(h->cnthr_au2));
    return keystr;
}

template <class F>
int run_setup(CudaD3* h, const std::string& keystr, F&& setup) {
    if (h->use_graph && h->setup_exec && keystr == h->setup_key) {
        CK(cudaGraphLaunch(h->setup_exec, h->st));
        ++h->graph_hits;
    } else if (h->use_graph && keystr == h->last_key) {
        if (h->setup_exec) {
            cudaGraphExecDestroy(h->setup_exec);
            h->setup_exec = nullptr;
        }
        cudaGraph_t graph = nullptr;
        CK(cudaStreamBeginCapture(h->st, cudaStreamCaptureModeThreadLocal));
        int rc = setup();
        cudaError_t ce = cudaStreamEndCapture(h->st, &graph);
        if (rc || ce != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            cudaGetLastError();
            fprintf(stderr,
                    "cuda-d3: CUDA-graph capture of the setup failed (rc %d, %s); "
                    "plain launches from now on\n",
                    rc, cudaGetErrorString(ce));
            h->use_graph = false;
            if (setup()) return -1;
        } else {
            CK(cudaGraphInstantiate(&h->setup_exec, graph, 0));
            cudaGraphDestroy(graph);
            h->setup_key = keystr;
            CK(cudaGraphLaunch(h->setup_exec, h->st));
        }
    } else {
        if (setup()) return -1;
    }
    h->last_key = keystr;
    return 0;
}
