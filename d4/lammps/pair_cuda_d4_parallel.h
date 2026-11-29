
#ifdef PAIR_CLASS
// clang-format off
PairStyle(cuda-d4/parallel, PairCudaD4Parallel);
PairStyle(cuda-d4, PairCudaD4);
// clang-format on
#else

#ifndef LMP_PAIR_CUDA_D4_PARALLEL_H
#define LMP_PAIR_CUDA_D4_PARALLEL_H

#include "pair.h"
#include <string>
#include <utility>
#include <vector>

struct CudaD4;

namespace LAMMPS_NS {

class PairCudaD4Parallel : public Pair {
  public:
    PairCudaD4Parallel(class LAMMPS*);
    ~PairCudaD4Parallel() override;
    void compute(int, int) override;
    void settings(int, char**) override;
    void coeff(int, char**) override;
    void init_style() override;
    void setup() override;
    double init_one(int, int) override;

  protected:
    void allocate();
    virtual void select_gpu();
    void check_ids();
    void run(int nlocal, const double* xl, const int* zl, const int* gl, double* fl, double& E, double* vir);
    void tally(double E, const double* vir);
    static int allgather_cb(void* ctx, const double* local, int width, double* global);
    static int allreduce_cb(void* ctx, long long* buf, int n);
    static int bytes_allgather_cb(void* ctx, const void* mine, int n, void* all);

    std::string style = "cuda-d4/parallel";
    bool single = false;
    CudaD4* engine = nullptr;
    std::vector<std::pair<std::string, std::string>> options;
    std::vector<int> type_Z;
    std::vector<int> own_begin;
    std::vector<int> cnt, dsp;
};

class PairCudaD4 : public PairCudaD4Parallel {
  public:
    PairCudaD4(class LAMMPS* lmp) : PairCudaD4Parallel(lmp)
    {
        style = "cuda-d4";
        single = true;
    }
};

}

#endif
#endif
