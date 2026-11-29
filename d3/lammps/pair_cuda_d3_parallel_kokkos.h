// GPL-2.0-or-later. Derived from SevenNet pair_d3. See LICENSE.

#ifdef PAIR_CLASS
// clang-format off
PairStyle(cuda-d3/parallel/kk, PairCudaD3ParallelKokkos);
PairStyle(cuda-d3/kk, PairCudaD3Kokkos);
// clang-format on
#else

#ifndef LMP_PAIR_CUDA_D3_PARALLEL_KOKKOS_H
#define LMP_PAIR_CUDA_D3_PARALLEL_KOKKOS_H

#include "kokkos_type.h"
#include "pair_cuda_d3_parallel.h"

namespace LAMMPS_NS {

class PairCudaD3ParallelKokkos : public PairCudaD3Parallel {
  public:
    PairCudaD3ParallelKokkos(class LAMMPS*);
    void compute(int, int) override;

  protected:
    void select_gpu() override {}
    Kokkos::View<double*, LMPDeviceType> d_x, d_out;
    Kokkos::View<int*, LMPDeviceType> d_t, d_tag;
};

class PairCudaD3Kokkos : public PairCudaD3ParallelKokkos {
  public:
    PairCudaD3Kokkos(class LAMMPS* lmp) : PairCudaD3ParallelKokkos(lmp) {
        style = "cuda-d3/kk";
        single = true;
    }
};

}

#endif
#endif
