// GPL-2.0-or-later. Derived from SevenNet pair_d3. See LICENSE.

#ifdef PAIR_CLASS
// clang-format off
PairStyle(cuda-d3/parallel, PairCudaD3Parallel);
PairStyle(cuda-d3, PairCudaD3);
// clang-format on
#else

#ifndef LMP_PAIR_CUDA_D3_PARALLEL_H
#define LMP_PAIR_CUDA_D3_PARALLEL_H

#include "pair.h"
#include <string>
#include <vector>

struct CudaD3;

namespace LAMMPS_NS {

class PairCudaD3Parallel : public Pair {
  public:
    PairCudaD3Parallel(class LAMMPS*);
    ~PairCudaD3Parallel() override;
    void compute(int, int) override;
    void settings(int, char**) override;
    void coeff(int, char**) override;
    void init_style() override;
    void setup() override;
    double init_one(int, int) override;

  protected:
    void allocate();
    virtual void select_gpu();
    int gather_counts();
    void box(double* cell, int* pbc);
    void fit_box(double* x, int N, double* cell, const int* pbc);
    void tally(double E, const double* vir9);
    void report();
    static int allgather_cb(void* ctx, const void* local, int n_local,
                            int elem_bytes, void* global);
    static int allreduce_cb(void* ctx, long long* buf, int n);
    static int bytes_allgather_cb(void* ctx, const void* mine, int n, void* all);

    std::string style = "cuda-d3/parallel";
    bool single = false;
    CudaD3* engine = nullptr;
    double rthr = 9000.0, cnthr = 1600.0;
    std::string damping = "damp_bj", functional = "pbe";
    std::vector<int> type_Z;
    std::vector<int> counts, displs;
    std::vector<double> x_all, f_own, eat_own;
    std::vector<int> t_all, tag_all;
    double t_gather = 0, t_compute = 0;
    long ncalls = 0;
};

class PairCudaD3 : public PairCudaD3Parallel {
  public:
    PairCudaD3(class LAMMPS* lmp) : PairCudaD3Parallel(lmp) {
        style = "cuda-d3";
        single = true;
    }
};

}

#endif
#endif
