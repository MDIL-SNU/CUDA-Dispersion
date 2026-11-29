
int set_model(CudaD3* h, const char* damping, const char* functional) {
    std::string d = damping ? damping : "damp_bj";
    std::string f = functional ? functional : "pbe";
    for (auto& ch : d) ch = (char)tolower(ch);
    for (auto& ch : f) ch = (char)tolower(ch);
    std::map<std::string, int> dm = {{"damp_zero", 0},  {"damp_bj", 1},
                                     {"damp_zerom", 3}, {"damp_bjm", 1},
                                     {"d2", 4},         {"damp_d2", 4}};
    try {
        if (dm.find(d) == dm.end())
            throw std::runtime_error("cuda-d3: damping must be damp_zero, damp_bj, "
                                     "damp_zerom, damp_bjm or d2");
        h->P.damping = dm[d];
        if (d == "damp_bjm")
            setfuncpar_d3m(h->P, f, true);
        else if (h->P.damping == 1)
            setfuncpar_bj(h->P, f);
        else if (h->P.damping == 0)
            setfuncpar_zero(h->P, f);
        else if (h->P.damping == 3)
            setfuncpar_d3m(h->P, f, false);
        else {
            std::string key;
            for (char c : f)
                if (c != '-' && c != '_' && c != ' ') key += c;
            bool found = false;
            for (auto& e : d2_s6_table)
                if (key == e.name) {
                    h->P.s6 = e.s6;
                    h->P.d2_d = e.d;
                    found = true;
                }
            if (!found)
                throw std::runtime_error("cuda-d3: no D2 s6 for functional " + f);
            h->P.s8 = 0;
            h->P.a1 = 0;
            h->P.a2 = 0;
            h->P.alp6 = 0;
            h->P.alp8 = 0;
        }
        if (h->P.damping != 4) {
            h->P.rs8 = h->P.rs18;
            h->P.alp6 = h->P.alp;
            h->P.alp8 = h->P.alp + 2.0;
            h->P.a1 = h->P.rs6;
            h->P.a2 = h->P.rs8;
            h->P.s8 = h->P.s18;
        }
    } catch (std::exception& e) {
        h->err = e.what();
        return -1;
    }
    return 0;
}

int set_cn_function(CudaD3* h, const char* cn_func, double rcut) {
    const std::string f = cn_func ? cn_func : "d3";
    if (f == "d3") {
        h->cn_fd3 = 0;
        h->cn_rcut = 0;
        h->cnthr_au2 = h->cnthr_d3;
    } else if (f == "fourierd3") {
        if (!(rcut > 0)) {
            h->err = "cuda-d3: the FourierD3 cutoff must be a positive length in "
                     "Angstrom";
            return -1;
        }
        h->cn_fd3 = 1;
        h->cn_rcut = rcut / AU_TO_ANG;
        h->cnthr_au2 = h->cn_rcut * h->cn_rcut;
    } else {
        h->err = "cuda-d3: the counting function must be d3 or fourierd3";
        return -1;
    }
    h->n3_bpsm = 0;
    return 0;
}

void allow_smem(const void* kern) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         optin - (int)fa.sharedSizeBytes);
}

void request_kernels(CudaD3* h) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&h->sms, cudaDevAttrMultiProcessorCount, dev);
    h->cn_n3 = !CUDAD3_CLASSIC;
    if (h->cn_n3) {
        if (cudaHostAlloc((void**)&h->mail, 64, cudaHostAllocMapped) !=
                cudaSuccess ||
            cudaHostGetDevicePointer((void**)&h->mail_d, h->mail, 0) !=
                cudaSuccess) {
            cudaGetLastError();
            h->mail = nullptr;
            h->cn_n3 = 0;
        }
    }
    h->cp_req = !CUDAD3_CLASSIC;
}
