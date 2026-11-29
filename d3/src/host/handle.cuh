
namespace {

struct CudaD3Params {
    int damping = 1;
    double d2_d = 20.0, d2_sr = 1.0;
    double s6 = 0, s8 = 0, a1 = 0, a2 = 0, rs6 = 0, rs8 = 0, s18 = 0, rs18 = 0,
           alp = 0, alp6 = 0, alp8 = 0, bet = 0;
};

static std::atomic<unsigned long long> g_alloc_epoch{0};
static std::atomic<size_t> g_alloc_bytes{0};
static std::atomic<size_t> g_alloc_cap{0};
struct DevBuf {
    void* p = nullptr;
    size_t cap = 0;
    void* get(size_t bytes) {
        if (bytes > cap) {
            drop();
            if ((g_alloc_cap && g_alloc_bytes + bytes > g_alloc_cap) ||
                cudaMalloc(&p, bytes) != cudaSuccess) {
                cudaGetLastError();
                p = nullptr;
                throw std::runtime_error("cuda-d3: global memory, cudaMalloc of " +
                                         std::to_string(bytes) + " bytes failed");
            }
            g_alloc_bytes += bytes;
            cap = bytes;
        }
        return p;
    }
    void drop() {
        if (p) cudaFree(p);
        g_alloc_bytes -= cap;
        p = nullptr;
        cap = 0;
        ++g_alloc_epoch;
    }
    ~DevBuf() {
        if (p) {
            cudaFree(p);
            g_alloc_bytes -= cap;
        }
    }
};

}

struct CudaD3 {
    CudaD3Params P;
    double rthr_au2, cnthr_au2;
    double cnthr_d3 = 0;
    int cn_fd3 = 0;
    double cn_rcut = 0;
    std::string err;
    double cell_edge = 0;
    int nt = 0, nt1 = 0, mxc_max = 0, w4 = 0;
    std::vector<float> h_rcov, h_r2r4, h_cnref, h_c6ref, h_c6line, h_r42x3, h_r06,
        h_r08, h_r42, h_zu1, h_zu2, h_zb;
    std::vector<double> hd_c6ref, hd_c6line, hd_r42x3, hd_r06, hd_r08, hd_r42,
        hd_zu1, hd_zu2, hd_zb, hd_rcov, hd_cnref;
    std::vector<float> h_d2c6, h_d2r0;
    std::vector<double> hd_d2c6, hd_d2r0;
    std::vector<int> h_mxc;
    std::vector<double> hd_r0ab;
    std::vector<float> h_pc;
    int N = 0, nown = 0, own_begin = 0;
    Geom gv, gc;
    int noff_v = 0, noff_c = 0, S_v = 1, S_c = 1, K_v = 1, K_c = 1, nblk_v = 0,
        nblk_c = 0, grid_v = 1, grid_c = 1, sms = 48;
    int omode_v = 0, omode_c = 0;
    double h_cell[9], h_binv[9];
    std::vector<int> h_offs_v, h_gstart_v, h_offs_c, h_gstart_c;
    std::vector<int> m_offs_v, m_gstart_v;
    int mir_up = 0;
    const int* mir_ov = nullptr;
    int dev = 0;
    cudaStream_t st = nullptr;
    bool use_graph = true;
    cudaGraphExec_t setup_exec = nullptr;
    std::string setup_key, last_key;
    int graph_hits = 0;
    cudaEvent_t ev[8];
    double timings[8] = {0};
    int ntim = 0;
    bool began = false;
    int line_min = 8;
    int batch_nmax = 700;
    long long batch_qmax = 2000000;
    int cn_n3 = 0, n3 = 0, n3_S = 1, n3_grid = 1, n3_bpsm = 0;
    double* mail = nullptr;
    double* mail_d = nullptr;
    int n3_out_init = 0;
    double* stage = nullptr;
    size_t stage_cap = 0;
    cudaEvent_t evj[2] = {nullptr, nullptr};
    bool defer = false, redo = false;
    int* flags = nullptr;
    cudad3_allgather_fn ag = nullptr;
    cudad3_allreduce_fn ar = nullptr;
    void* ctx = nullptr;
    int rank = 0, nranks = 1, mr_req = 0, mr = 0, out_begin = 0, out_end = 0;
    bool tagged = false;
    long long* xbuf = nullptr;
    size_t xbuf_cap = 0;
    void* nccl = nullptr;
    int nccl_rank = 0, nccl_size = 0, xn = 0;
    std::string xinfo = "callbacks (no cudad3_exchange_setup)";
#if CUDAD3_PREC == 0
    N3Par n3p;
#endif
    int cp_req = 0, cp_on = 0, cp_ncell = 0, cp_NCmax = 0, cp_NSmax = 0, cp_np = 0,
        cp_noff = 0, cp_nch = 1, cp_grid = 0;
    long long cp_cap = 0, cp_wcap = 0;
    size_t cp_dyn = 0;
    int cp_meta_h[8] = {0};


    DevBuf d_rcov;
    DevBuf d_mxc;
    DevBuf d_cnref;
    DevBuf d_c6ref;
    DevBuf d_c6line;
    DevBuf d_r42x3, d_r06, d_r08;
    DevBuf d_r42, d_zu1, d_zu2;
    DevBuf d_zb;
    DevBuf d_d2c6, d_d2r0;
    DevBuf cp_c6d;
    DevBuf cp_pc;
    DevBuf cp_c6fb;

    DevBuf d_x_in;
    DevBuf d_type;
    DevBuf d_tag;
    DevBuf d_cell, d_binv;
    DevBuf d_err;
    DevBuf d_geom_v, d_geom_c;

    DevBuf d_x;
    DevBuf d_xl;
    DevBuf d_xd;
    DevBuf d_key;
    DevBuf d_key2;
    DevBuf d_idx;
    DevBuf d_skey;
    DevBuf d_tmp;

    DevBuf d_cstart_v, d_cend_v;
    DevBuf d_sidx_v;
    DevBuf d_r1_v;
    DevBuf d_r1d_v;
    DevBuf d_osorted_v;
    DevBuf d_ostart_v, d_oend_v;
    DevBuf d_b2c_v, d_b2k_v;
    DevBuf d_nwork_v;
    DevBuf d_nchunk_v, d_woff_v;

    DevBuf d_cstart_c, d_cend_c, d_sidx_c, d_r1_c, d_r1d_c;
    DevBuf d_r1l_c;
    DevBuf d_rc_c;
    DevBuf d_osorted_c, d_ostart_c, d_oend_c, d_b2c_c, d_b2k_c, d_nwork_c;
    DevBuf d_nchunk_c, d_woff_c;
    DevBuf d_okey, d_okey_s;
    DevBuf d_oidx;

    DevBuf d_n3row;
    DevBuf d_n3grp;
    DevBuf d_n3acc;
    DevBuf d_n3out;
    DevBuf d_cperm;

    DevBuf d_cn;
    DevBuf d_dedcn;
    DevBuf d_w2, d_w3;
    DevBuf d_dw;
    DevBuf d_sw2, d_sw3;
    DevBuf d_fbflag;
    DevBuf d_w2n;

    DevBuf d_F;
    DevBuf d_Eat;
    DevBuf d_vir;
    DevBuf d_Esum;
    DevBuf d_mail;

    DevBuf d_part;
    DevBuf d_part_vir;
    DevBuf d_part_cn;
    DevBuf d_acc;
    DevBuf d_c6tab;
    DevBuf d_offs_v, d_gstart_v, d_offs_c, d_gstart_c;

    DevBuf cp_sidx;
    DevBuf cp_cstart, cp_cend;
    DevBuf cp_cnt64, cp_off64;
    DevBuf cp_perm;
    DevBuf cp_clbb;
    DevBuf cp_hbb;
    DevBuf cp_sc, cp_scbb;
    DevBuf cp_cellbb;
    DevBuf cp_cnt, cp_loff;
    DevBuf cp_list;
    DevBuf cp_work;
    DevBuf cp_nwork, cp_meta;
    DevBuf cp_jr;
    DevBuf cp_ir;
    DevBuf cp_r4;
    DevBuf cp_acc;
    DevBuf cp_fb;

    DevBuf db_x, db_type, db_a2b, db_cell, db_geom, db_poff, db_xf, db_xl, db_rec, db_cn,
        db_w2, db_w3, db_dw, db_dedcn, db_F, db_E, db_vir;
    DevBuf dbd_type, dbd_src, dbd_idx;

    double s9 = 0.0;
    D3Atm* atm = nullptr;
    cudaStream_t st_atm = nullptr;
    cudaEvent_t ev_atm[2] = {nullptr, nullptr};
    int atm_stage = 0, atm_rank = 0, atm_nranks = 1;
    bool atm_dedcn = false, atm_keep = false, atm_tab = false;
    D3AtmOut atm_out{};
};

namespace {

std::string cuda_error(cudaError_t e) {
    std::string m = cudaGetErrorString(e);
    switch (e) {
        case cudaErrorIllegalAddress:
        case cudaErrorAssert:
        case cudaErrorHardwareStackError:
        case cudaErrorIllegalInstruction:
        case cudaErrorMisalignedAddress:
        case cudaErrorInvalidAddressSpace:
        case cudaErrorInvalidPc:
        case cudaErrorLaunchFailure:
            return m + " (the CUDA context of this process is unusable)";
        default:
            return m;
    }
}

#define CK(x)                                                                 \
    do {                                                                      \
        cudaError_t e_ = (x);                                                 \
        if (e_ != cudaSuccess) {                                              \
            h->err = std::string("CUDA: ") + cuda_error(e_) + " at " #x;      \
            return -1;                                                        \
        }                                                                     \
    } while (0)

int fail(CudaD3* h, const std::string& m) {
    h->err = m;
    return -1;
}

struct OnDevice {
    int prev = 0, dev;
    explicit OnDevice(const CudaD3* h) : dev(h->dev) {
        cudaGetDevice(&prev);
        if (prev != dev && cudaSetDevice(dev) != cudaSuccess) {
            cudaGetLastError();
            prev = dev;
            throw std::runtime_error("cuda-d3: cudaSetDevice(" + std::to_string(dev) +
                                     ") failed");
        }
    }
    ~OnDevice() {
        if (prev != dev) cudaSetDevice(prev);
    }
};

#define ENTRY_CATCH                       \
    catch (const std::exception& e) {     \
        return fail(h, e.what());         \
    }

}
