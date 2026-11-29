
constexpr double BOHR = 0.529177210903;
constexpr double HARTREE = 27.211386245988;
constexpr int NR = 7, NF = 23, CS = 32, BT = 128;
constexpr double KCN = 7.5, K4 = 4.10451, K5 = 19.08857, K6 = 2 * 11.28174 * 11.28174;
constexpr double CUT_CN = 30.0, CUT_CNQ = 25.0, CUT_2 = 60.0, CUT_3 = 40.0, CN_MAX = 8.0;
struct Cut {
    double cn, cnq, d2, d3;
    float cn_lo, cn_hi, cnq_lo, cnq_hi, d2_lo, d2_hi;
};
constexpr double DEPS = 2.220446049250313e-16;
constexpr double SQEPS = 1.4901161193847656e-08;
constexpr double EPS_NORM = 1.4916681462400413e-154;
#ifndef CUDAD4_FXE
#define CUDAD4_FXE 1125899906842624.0
#endif
constexpr double PI = 3.14159265358979323846, SQRTPI = 1.7724538509055160273, SQRT2PI = 0.79788456080286535588;

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t e_ = (call);                                                                     \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(e_)); \
    } while (0)
#define CKS(call)                                                                          \
    do {                                                                                   \
        int e_ = (int)(call);                                                              \
        if (e_ != 0) throw std::runtime_error(std::string(#call) + " failed, status " + std::to_string(e_)); \
    } while (0)

struct BSt {
    int over;
    int ecp, ea2;
    int built;
    int rowcap;
    int nf;
    long long cp[12];
    long long ne[3];
    long long a2[6];
    double disp[2];
};
constexpr int OV_CP = 1, OV_A2 = 2, OV_IN = 16, OV_ROW = 32;
constexpr long long PASS_TRIP = 1LL << 24;
