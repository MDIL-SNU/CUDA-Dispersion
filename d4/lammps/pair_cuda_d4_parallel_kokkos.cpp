#include "pair_cuda_d4_parallel_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "kokkos.h"
#include "neighbor.h"

#include <Kokkos_Sort.hpp>
#include <mpi.h>
#include <string>
#include <type_traits>
#include <utility>

#include "cudad4.h"

using namespace LAMMPS_NS;

namespace {
template <class T>
using HostView = Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

template <class T>
void grow(Kokkos::View<T*, LMPDeviceType>& v, size_t n, const char* name)
{
    if (v.extent(0) < n) v = Kokkos::View<T*, LMPDeviceType>(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(name)), n);
}

template <class T>
void allgather_rows(Kokkos::View<T*, LMPDeviceType> d, std::vector<T>& h, int width, const std::vector<int>& counts,
                    const std::vector<int>& displs, int me, bool gpu_aware, MPI_Comm world)
{
    const int np = (int)counts.size();
    std::vector<int> c(np), s(np);
    for (int r = 0; r < np; ++r) c[r] = width * counts[r], s[r] = width * displs[r];
    const size_t n = (size_t)s[np - 1] + c[np - 1];
    const MPI_Datatype t = std::is_same<T, double>::value ? MPI_DOUBLE : MPI_INT;
    if (gpu_aware) {
        Kokkos::fence();
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, d.data(), c.data(), s.data(), t, world);
        return;
    }
    h.resize(n);
    HostView<T> hv(h.data(), n);
    const auto own = std::make_pair((size_t)s[me], (size_t)s[me] + c[me]);
    Kokkos::deep_copy(Kokkos::subview(hv, own), Kokkos::subview(d, own));
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, h.data(), c.data(), s.data(), t, world);
    Kokkos::deep_copy(Kokkos::subview(d, std::make_pair((size_t)0, n)), hv);
}
}

PairCudaD4ParallelKokkos::PairCudaD4ParallelKokkos(LAMMPS* lmp) : PairCudaD4Parallel(lmp)
{
    style = "cuda-d4/parallel/kk";
    kokkosable = 1;
    atomKK = (AtomKokkos*)atom;
    execution_space = Device;
    datamask_read = X_MASK | F_MASK | TYPE_MASK | TAG_MASK;
    datamask_modify = F_MASK;
}

void PairCudaD4ParallelKokkos::coeff(int narg, char** arg)
{
    PairCudaD4Parallel::coeff(narg, arg);
    d_typez = decltype(d_typez)("cuda-d4:typez", type_Z.size());
    Kokkos::deep_copy(d_typez, HostView<int>(type_Z.data(), type_Z.size()));
}

void PairCudaD4ParallelKokkos::compute(int eflag, int vflag)
{
    ev_init(eflag, vflag, 0);
    if (eflag_atom || vflag_atom) error->all(FLERR, "pair {}: no per-atom energy or virial", style);
    atomKK->sync(execution_space, datamask_read);
    auto x = atomKK->k_x.view<LMPDeviceType>();
    auto type = atomKK->k_type.view<LMPDeviceType>();
    auto tag = atomKK->k_tag.view<LMPDeviceType>();
    if (!std::is_same<typename std::remove_reference_t<decltype(x)>::value_type, double>::value)
        error->all(FLERR, "pair {} needs a KOKKOS_PREC double build", style);
    if (neighbor->ago == 0 || atom->natoms != natoms_seen) {
        atomKK->sync(Host, TAG_MASK);
        check_ids();
        tags_1n = atom->tag_consecutive();
        natoms_seen = atom->natoms;
    }
    const int np = comm->nprocs, me = comm->me, nlocal = atom->nlocal;
    std::vector<int> n_of(np, nlocal), d_of(np, 0);
    if (np > 1) MPI_Allgather(&nlocal, 1, MPI_INT, n_of.data(), 1, MPI_INT, world);
    for (int r = 1; r < np; ++r) d_of[r] = d_of[r - 1] + n_of[r - 1];
    const int N = d_of[np - 1] + n_of[np - 1], off = d_of[me];
    grow(d_xg, 3 * (size_t)N, "cuda-d4:xg");
    grow(d_zg, N, "cuda-d4:zg");
    grow(d_gg, N, "cuda-d4:gg");
    grow(d_x, 3 * (size_t)N + 9, "cuda-d4:x");
    grow(d_z, N, "cuda-d4:z");
    grow(d_tag, N, "cuda-d4:tag");
    grow(d_pos, N, "cuda-d4:pos");
    grow(d_f, 3 * (size_t)N, "cuda-d4:f");
    grow(d_out, 10, "cuda-d4:out");
    auto xg = d_xg;
    auto zg = d_zg;
    auto gg = d_gg;
    auto tz = d_typez;
    const double lo0 = domain->boxlo[0], lo1 = domain->boxlo[1], lo2 = domain->boxlo[2];
    Kokkos::parallel_for(
        Kokkos::RangePolicy<LMPDeviceType::execution_space>(0, nlocal), KOKKOS_LAMBDA(int i) {
            const int k = off + i;
            xg(3 * k) = x(i, 0) - lo0;
            xg(3 * k + 1) = x(i, 1) - lo1;
            xg(3 * k + 2) = x(i, 2) - lo2;
            zg(k) = tz(type(i));
            gg(k) = (int)tag(i);
        });
    const bool aware = lmp->kokkos->gpu_aware_flag;
    if (np > 1) {
        allgather_rows(d_xg, hx, 3, n_of, d_of, me, aware, world);
        allgather_rows(d_zg, hz, 1, n_of, d_of, me, aware, world);
        allgather_rows(d_gg, hg, 1, n_of, d_of, me, aware, world);
    }
    auto pos = d_pos;
    if (tags_1n) {
        Kokkos::parallel_for(
            Kokkos::RangePolicy<LMPDeviceType::execution_space>(0, N), KOKKOS_LAMBDA(int k) { pos(k) = gg(k) - 1; });
    } else {
        grow(d_key, N, "cuda-d4:key");
        grow(d_ord, N, "cuda-d4:ord");
        auto key = Kokkos::subview(d_key, std::make_pair(0, N));
        auto ord = Kokkos::subview(d_ord, std::make_pair(0, N));
        Kokkos::parallel_for(
            Kokkos::RangePolicy<LMPDeviceType::execution_space>(0, N), KOKKOS_LAMBDA(int k) {
                key(k) = gg(k);
                ord(k) = k;
            });
        Kokkos::Experimental::sort_by_key(LMPDeviceType::execution_space(), key, ord);
        Kokkos::parallel_for(
            Kokkos::RangePolicy<LMPDeviceType::execution_space>(0, N), KOKKOS_LAMBDA(int j) { pos(ord(j)) = j; });
    }
    auto xs = d_x;
    auto zs = d_z;
    auto ts = d_tag;
    const Kokkos::Array<double, 9> c = {domain->xprd, 0.0, 0.0, domain->xy, domain->yprd, 0.0, domain->xz, domain->yz, domain->zprd};
    Kokkos::parallel_for(
        Kokkos::RangePolicy<LMPDeviceType::execution_space>(0, N), KOKKOS_LAMBDA(int k) {
            const int j = pos(k);
            if (k == 0)
                for (int m = 0; m < 9; ++m) xs(3 * N + m) = c[m];
            if (j < 0 || j >= N) return;
            xs(3 * j) = xg(3 * k);
            xs(3 * j + 1) = xg(3 * k + 1);
            xs(3 * j + 2) = xg(3 * k + 2);
            zs(j) = zg(k);
            ts(j) = gg(k);
        });
    const int pbc[3] = {domain->xperiodic, domain->yperiodic, domain->zperiodic};
    own_begin.resize(np + 1);
    for (int r = 0; r <= np; ++r) own_begin[r] = (int)((long)N * r / np);
    cnt.resize(np), dsp.resize(np);
    const int ob = own_begin[me], oe = own_begin[me + 1];
#ifdef KOKKOS_ENABLE_CUDA
    void* stream = LMPDeviceType::execution_space().cuda_stream();
#else
    void* stream = nullptr;
    error->all(FLERR, "pair {} needs Kokkos with CUDA", style);
#endif
    double* o = d_out.data();
    if (cudad4_compute_mpi_device(engine, N, d_z.data(), d_x.data(), d_x.data() + 3 * N, pbc, d_tag.data(), me, np, ob, oe,
                                  &allgather_cb, &allreduce_cb, this, stream, o, d_f.data() + 3 * (size_t)ob, o + 1, nullptr))
        error->one(FLERR, "pair {}: {}", style, cudad4_last_error(engine));
    if (np > 1) {
        std::vector<int> nf(np), df(np);
        for (int r = 0; r < np; ++r) nf[r] = own_begin[r + 1] - own_begin[r], df[r] = own_begin[r];
        allgather_rows(d_f, hf, 3, nf, df, me, aware, world);
    }
    if (eflag_global || vflag_global) {
        double h[10];
        Kokkos::deep_copy(HostView<double>(h, 10), Kokkos::subview(d_out, std::make_pair(0, 10)));
        tally(h[0], h + 1);
    }
    auto f = atomKK->k_f.view<LMPDeviceType>();
    auto fa = d_f;
    Kokkos::parallel_for(
        Kokkos::RangePolicy<LMPDeviceType::execution_space>(0, nlocal), KOKKOS_LAMBDA(int i) {
            const int j = pos(off + i);
            if (j < 0 || j >= N) return;
            f(i, 0) += fa(3 * j);
            f(i, 1) += fa(3 * j + 1);
            f(i, 2) += fa(3 * j + 2);
        });
    atomKK->modified(execution_space, datamask_modify);
}
