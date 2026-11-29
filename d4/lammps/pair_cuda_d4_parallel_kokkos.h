
#ifdef PAIR_CLASS
// clang-format off
PairStyle(cuda-d4/parallel/kk, PairCudaD4ParallelKokkos);
PairStyle(cuda-d4/kk, PairCudaD4Kokkos);
// clang-format on
#else

#ifndef LMP_PAIR_CUDA_D4_PARALLEL_KOKKOS_H
#define LMP_PAIR_CUDA_D4_PARALLEL_KOKKOS_H

#include "kokkos_type.h"
#include "pair_cuda_d4_parallel.h"

namespace LAMMPS_NS {

class PairCudaD4ParallelKokkos : public PairCudaD4Parallel {
  public:
    PairCudaD4ParallelKokkos(class LAMMPS*);
    void compute(int, int) override;
    void coeff(int, char**) override;

  protected:
    void select_gpu() override {}
    Kokkos::View<double*, LMPDeviceType> d_xg, d_x, d_f, d_out;
    Kokkos::View<int*, LMPDeviceType> d_zg, d_gg, d_z, d_tag, d_pos, d_key, d_ord, d_typez;
    std::vector<double> hx, hf;
    std::vector<int> hz, hg;
    bigint natoms_seen = -1;
    bool tags_1n = false;
};

class PairCudaD4Kokkos : public PairCudaD4ParallelKokkos {
  public:
    PairCudaD4Kokkos(class LAMMPS* lmp) : PairCudaD4ParallelKokkos(lmp)
    {
        style = "cuda-d4/kk";
        single = true;
    }
};

}

#endif
#endif
