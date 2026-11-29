#include "pair_cuda_d3_parallel_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "kokkos.h"
#include "neighbor.h"

#include <mpi.h>
#include <chrono>
#include <type_traits>
#include <utility>

#include "cudad3.h"

using namespace LAMMPS_NS;

namespace {
template <class T>
using HostView = Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

double now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}

template <class T>
void allgather_rows(Kokkos::View<T*, LMPDeviceType> d, std::vector<T>& h, int width,
                    const std::vector<int>& counts, const std::vector<int>& displs,
                    int me, bool gpu_aware, MPI_Comm world) {
    const int np = (int)counts.size();
    std::vector<int> c(np), s(np);
    for (int r = 0; r < np; ++r) {
        c[r] = width * counts[r];
        s[r] = width * displs[r];
    }
    const size_t n = (size_t)s[np - 1] + c[np - 1];
    const MPI_Datatype t = std::is_same<T, double>::value ? MPI_DOUBLE : MPI_INT;
    if (gpu_aware) {
        Kokkos::fence();
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, d.data(), c.data(),
                       s.data(), t, world);
        return;
    }
    h.resize(n);
    HostView<T> hv(h.data(), n);
    const auto own = std::make_pair((size_t)s[me], (size_t)s[me] + c[me]);
    Kokkos::deep_copy(Kokkos::subview(hv, own), Kokkos::subview(d, own));
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, h.data(), c.data(), s.data(), t,
                   world);
    Kokkos::deep_copy(Kokkos::subview(d, std::make_pair((size_t)0, n)), hv);
}

PairCudaD3ParallelKokkos::PairCudaD3ParallelKokkos(LAMMPS* lmp)
    : PairCudaD3Parallel(lmp) {
    style = "cuda-d3/parallel/kk";
    kokkosable = 1;
    atomKK = (AtomKokkos*)atom;
    execution_space = Device;
    datamask_read = X_MASK | F_MASK | TYPE_MASK | TAG_MASK;
    datamask_modify = F_MASK;
}

void PairCudaD3ParallelKokkos::compute(int eflag, int vflag) {
    ev_init(eflag, vflag, 0);
    if (eflag_atom || vflag_atom)
        error->all(FLERR, "pair {}: no per-atom energy or virial", style);
    double t0 = now_s();
    atomKK->sync(execution_space, datamask_read);
    auto x = atomKK->k_x.view<LMPDeviceType>();
    auto type = atomKK->k_type.view<LMPDeviceType>();
    auto tag = atomKK->k_tag.view<LMPDeviceType>();
    if (!std::is_same<typename std::remove_reference_t<decltype(x)>::value_type,
                      double>::value)
        error->all(FLERR, "pair {} needs a KOKKOS_PREC double build", style);

    const int np = comm->nprocs, me = comm->me, nlocal = atom->nlocal;
    const int N = gather_counts(), off = displs[me];
    if (sizeof(tagint) > sizeof(int) && neighbor->ago == 0) {
        atomKK->sync(Host, TAG_MASK);
        for (int i = 0; i < nlocal; ++i)
            if (atom->tag[i] > MAXSMALLINT)
                error->one(FLERR, "pair {}: atom IDs above 2^31 - 1", style);
    }
    if ((int)d_t.extent(0) < N) {
        const auto wi = Kokkos::WithoutInitializing;
        d_x = decltype(d_x)(Kokkos::view_alloc(wi, "cuda-d3:x"), 3 * (size_t)N);
        d_t = decltype(d_t)(Kokkos::view_alloc(wi, "cuda-d3:type"), N);
        d_tag = decltype(d_tag)(Kokkos::view_alloc(wi, "cuda-d3:tag"), N);
    }
    if ((int)d_out.extent(0) < 10 + 3 * nlocal)
        d_out = decltype(d_out)(Kokkos::view_alloc(Kokkos::WithoutInitializing, "cuda-d3:out"),
                                10 + 3 * (size_t)nlocal);
    auto dx = d_x;
    auto dt = d_t;
    auto dg = d_tag;
    const double lo0 = domain->boxlo[0], lo1 = domain->boxlo[1], lo2 = domain->boxlo[2];
    Kokkos::parallel_for(
        Kokkos::RangePolicy<LMPDeviceType::execution_space>(0, nlocal),
        KOKKOS_LAMBDA(int i) {
            const int k = off + i;
            dx(3 * k) = x(i, 0) - lo0;
            dx(3 * k + 1) = x(i, 1) - lo1;
            dx(3 * k + 2) = x(i, 2) - lo2;
            dt(k) = type(i);
            dg(k) = (int)tag(i);
        });
    if (np > 1) {
        const bool aware = lmp->kokkos->gpu_aware_flag;
        allgather_rows(d_x, x_all, 3, counts, displs, me, aware, world);
        allgather_rows(d_t, t_all, 1, counts, displs, me, aware, world);
        allgather_rows(d_tag, tag_all, 1, counts, displs, me, aware, world);
    }
    double cell[9];
    int pbc[3];
    box(cell, pbc);
    if (!(pbc[0] && pbc[1] && pbc[2])) {
        x_all.resize(3 * (size_t)N);
        HostView<double> hx(x_all.data(), 3 * (size_t)N);
        auto all = Kokkos::subview(d_x, std::make_pair((size_t)0, 3 * (size_t)N));
        Kokkos::deep_copy(hx, all);
        fit_box(x_all.data(), N, cell, pbc);
        Kokkos::deep_copy(all, hx);
    }
    double t1 = now_s();

#ifdef KOKKOS_ENABLE_CUDA
    void* stream = LMPDeviceType::execution_space().cuda_stream();
#else
    void* stream = nullptr;
    error->all(FLERR, "pair {} needs Kokkos with CUDA", style);
#endif
    double* o = d_out.data();
    if (cudad3_compute_mpi_device(engine, stream, N, d_x.data(), d_t.data(), cell, pbc,
                                  off, off + nlocal, d_tag.data(), me, np,
                                  np > 1 ? &allgather_cb : nullptr,
                                  np > 1 ? &allreduce_cb : nullptr, this, o, o + 10,
                                  o + 1, nullptr))
        error->one(FLERR, "pair {}: {}", style, cudad3_last_error(engine));
    auto f = atomKK->k_f.view<LMPDeviceType>();
    auto out = d_out;
    Kokkos::parallel_for(
        Kokkos::RangePolicy<LMPDeviceType::execution_space>(0, nlocal),
        KOKKOS_LAMBDA(int i) {
            f(i, 0) += out(10 + 3 * i);
            f(i, 1) += out(10 + 3 * i + 1);
            f(i, 2) += out(10 + 3 * i + 2);
        });
    if (eflag_global || vflag_global) {
        double h[10];
        Kokkos::deep_copy(HostView<double>(h, 10),
                          Kokkos::subview(d_out, std::make_pair(0, 10)));
        tally(h[0], h + 1);
    }
    atomKK->modified(execution_space, datamask_modify);
    double t2 = now_s();
    t_gather += t1 - t0;
    t_compute += t2 - t1;
    ++ncalls;
}
