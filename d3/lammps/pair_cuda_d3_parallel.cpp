#include "pair_cuda_d3_parallel.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neighbor.h"
#include "pair_hybrid.h"
#include "update.h"

#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>

#include "cudad3.h"

using namespace LAMMPS_NS;

namespace {
const char* const ELEMENTS[94] = {
    "h",  "he", "li", "be", "b",  "c",  "n",  "o",  "f",  "ne", "na", "mg",
    "al", "si", "p",  "s",  "cl", "ar", "k",  "ca", "sc", "ti", "v",  "cr",
    "mn", "fe", "co", "ni", "cu", "zn", "ga", "ge", "as", "se", "br", "kr",
    "rb", "sr", "y",  "zr", "nb", "mo", "tc", "ru", "rh", "pd", "ag", "cd",
    "in", "sn", "sb", "te", "i",  "xe", "cs", "ba", "la", "ce", "pr", "nd",
    "pm", "sm", "eu", "gd", "tb", "dy", "ho", "er", "tm", "yb", "lu", "hf",
    "ta", "w",  "re", "os", "ir", "pt", "au", "hg", "tl", "pb", "bi", "po",
    "at", "rn", "fr", "ra", "ac", "th", "pa", "u",  "np", "pu"};

int symbol_to_Z(const std::string& sym) {
    std::string s = sym;
    for (auto& c : s) c = (char)tolower(c);
    for (int z = 1; z <= 94; ++z)
        if (s == ELEMENTS[z - 1]) return z;
    return -1;
}
double now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}

static int node_local_rank(MPI_Comm world) {
    MPI_Comm node;
    MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int r = 0;
    MPI_Comm_rank(node, &r);
    MPI_Comm_free(&node);
    return r;
}

PairCudaD3Parallel::PairCudaD3Parallel(LAMMPS* lmp) : Pair(lmp) {
    single_enable = 0;
    restartinfo = 0;
    one_coeff = 1;
    manybody_flag = 1;
    no_virial_fdotr_compute = 1;
}

PairCudaD3Parallel::~PairCudaD3Parallel() {
    report();
    if (engine) cudad3_destroy(engine);
    if (allocated) {
        memory->destroy(setflag);
        memory->destroy(cutsq);
    }
}

void PairCudaD3Parallel::allocate() {
    allocated = 1;
    int np1 = atom->ntypes + 1;
    memory->create(setflag, np1, np1, "pair:setflag");
    memory->create(cutsq, np1, np1, "pair:cutsq");
    for (int i = 1; i < np1; i++)
        for (int j = i; j < np1; j++) {
            setflag[i][j] = 0;
            cutsq[i][j] = 0.0;
        }
}

void PairCudaD3Parallel::settings(int narg, char** arg) {
    if (narg % 2 == 0)
        error->all(FLERR,
                   "pair_style {} functional "
                   "[damping damp_bj|damp_zero|damp_bjm|damp_zerom|d2] "
                   "[vdw_cutoff 9000] [cn_cutoff 1600] [cn d3|fourierd3 [rcut 6.0]] "
                   "[s9 0]",
                   style);
    if (single && comm->nprocs > 1)
        error->all(FLERR, "pair {} runs on one rank, its /parallel style on several",
                   style);
    functional = arg[0];
    damping = "damp_bj";
    rthr = 9000.0;
    cnthr = 1600.0;
    std::string cn = "d3";
    double rcut = -1.0, s9 = 0.0;
    for (int k = 1; k < narg; k += 2) {
        const std::string key = arg[k];
        if (key == "damping")
            damping = arg[k + 1];
        else if (key == "vdw_cutoff")
            rthr = utils::numeric(FLERR, arg[k + 1], false, lmp);
        else if (key == "cn_cutoff")
            cnthr = utils::numeric(FLERR, arg[k + 1], false, lmp);
        else if (key == "cn")
            cn = arg[k + 1];
        else if (key == "rcut")
            rcut = utils::numeric(FLERR, arg[k + 1], false, lmp);
        else if (key == "s9")
            s9 = utils::numeric(FLERR, arg[k + 1], false, lmp);
        else
            error->all(FLERR, "pair {}: unknown keyword {}", style, key);
    }
    if (rcut >= 0.0 && cn != "fourierd3")
        error->all(FLERR, "pair {}: rcut belongs to cn fourierd3", style);
    if (engine) cudad3_destroy(engine);
    select_gpu();
    engine = cudad3_create(damping.c_str(), functional.c_str(), rthr, cnthr);
    const char* err = cudad3_last_error(engine);
    if (err && err[0]) error->one(FLERR, "pair {}: {}", style, err);
    if (cudad3_set_cn_function(engine, cn.c_str(), rcut >= 0.0 ? rcut : 6.0) ||
        cudad3_set_s9(engine, s9))
        error->one(FLERR, "pair {}: {}", style, cudad3_last_error(engine));
    if (comm->nprocs > 1) {
        if (cudad3_exchange_setup(engine, &bytes_allgather_cb, this, comm->me,
                                  comm->nprocs))
            error->one(FLERR, "pair {}: {}", style, cudad3_last_error(engine));
        if (comm->me == 0)
            utils::logmesg(lmp, "pair {}: exchange {}\n", style,
                           cudad3_exchange_info(engine));
    }
}

void PairCudaD3Parallel::select_gpu() {
    if (lmp->kokkos) return;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0)
        error->one(FLERR, "pair {}: no CUDA device", style);
    if (cudaSetDevice(node_local_rank(world) % ndev) != cudaSuccess)
        error->one(FLERR, "pair {}: cudaSetDevice failed", style);
}

void PairCudaD3Parallel::coeff(int narg, char** arg) {
    if (!allocated) allocate();
    int ntypes = atom->ntypes;
    if (narg != 2 + ntypes)
        error->all(FLERR, "pair_coeff * * needs one element symbol per atom type");
    if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
        error->all(FLERR, "pair_coeff for {} must be * *", style);
    type_Z.assign(ntypes + 1, 0);
    std::vector<int> Z(ntypes);
    for (int t = 1; t <= ntypes; ++t) {
        int z = symbol_to_Z(arg[1 + t]);
        if (z < 0)
            error->all(FLERR, "pair {}: unknown element {}", style, arg[1 + t]);
        type_Z[t] = z;
        Z[t - 1] = z;
    }
    if (cudad3_set_species(engine, Z.data(), ntypes))
        error->one(FLERR, "pair {}: {}", style, cudad3_last_error(engine));
    for (int i = 1; i <= ntypes; i++)
        for (int j = i; j <= ntypes; j++) setflag[i][j] = 1;
}

void PairCudaD3Parallel::init_style() {
    report();
    ncalls = 0;
    t_gather = t_compute = 0.0;
    select_gpu();

    struct HybridAccess : public PairHybrid {
        static int PairHybrid::* nstyles_ptr() { return &HybridAccess::nstyles; }
        static Pair** PairHybrid::* styles_ptr() { return &HybridAccess::styles; }
    };
    auto* hyb = dynamic_cast<PairHybrid*>(force->pair);
    if (hyb) {
        int ns = hyb->*HybridAccess::nstyles_ptr();
        Pair** st = hyb->*HybridAccess::styles_ptr();
        for (int m = 0; m < ns; ++m) {
            if (!st[m]) continue;
            hyb->comm_forward = std::max(hyb->comm_forward, st[m]->comm_forward);
            hyb->comm_reverse = std::max(hyb->comm_reverse, st[m]->comm_reverse);
            hyb->comm_reverse_off =
                std::max(hyb->comm_reverse_off, st[m]->comm_reverse_off);
        }
        if (comm->me == 0)
            utils::logmesg(lmp,
                           "pair {}: hybrid comm_forward set to {}, comm_reverse {}\n",
                           style, hyb->comm_forward, hyb->comm_reverse);
    }
}

void PairCudaD3Parallel::setup() {
    if (neighbor->exclude)
        error->all(FLERR, "pair {} does not apply neigh_modify exclude", style);
}

double PairCudaD3Parallel::init_one(int, int) {
    return 0.0;
}

int PairCudaD3Parallel::allgather_cb(void* ctx, const void* local, int n_local,
                                     int elem_bytes, void* global) {
    auto* self = static_cast<PairCudaD3Parallel*>(ctx);
    MPI_Datatype t = (elem_bytes == 8) ? MPI_DOUBLE : MPI_FLOAT;
    return MPI_Allgatherv(local, n_local, t, global, self->counts.data(),
                          self->displs.data(), t, self->world) == MPI_SUCCESS
               ? 0
               : 1;
}

int PairCudaD3Parallel::bytes_allgather_cb(void* ctx, const void* mine, int n,
                                           void* all) {
    auto* self = static_cast<PairCudaD3Parallel*>(ctx);
    return MPI_Allgather(mine, n, MPI_BYTE, all, n, MPI_BYTE, self->world) ==
                   MPI_SUCCESS
               ? 0
               : 1;
}

int PairCudaD3Parallel::allreduce_cb(void* ctx, long long* buf, int n) {
    auto* self = static_cast<PairCudaD3Parallel*>(ctx);
    return MPI_Allreduce(MPI_IN_PLACE, buf, n, MPI_LONG_LONG, MPI_SUM,
                         self->world) == MPI_SUCCESS
               ? 0
               : 1;
}

void PairCudaD3Parallel::report() {
    if (comm->me != 0 || ncalls == 0) return;
    utils::logmesg(lmp,
                   "pair {}: {} calls, gather {:.3f} ms/call, compute {:.3f} ms/call, "
                   "buffers {:.1f} MiB\n",
                   style, ncalls, 1e3 * t_gather / ncalls, 1e3 * t_compute / ncalls,
                   cudad3_mem_bytes() / 1048576.0);
}

int PairCudaD3Parallel::gather_counts() {
    if (atom->natoms > MAXSMALLINT)
        error->all(FLERR, "pair {}: more than 2^31 - 1 atoms", style);
    const int np = comm->nprocs, nlocal = atom->nlocal;
    counts.assign(np, nlocal);
    displs.assign(np, 0);
    if (np > 1) MPI_Allgather(&nlocal, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
    for (int r = 1; r < np; ++r) displs[r] = displs[r - 1] + counts[r - 1];
    return displs[np - 1] + counts[np - 1];
}

void PairCudaD3Parallel::box(double* cell, int* pbc) {
    const double c[9] = {domain->xprd, 0.0,          0.0,
                         domain->xy,   domain->yprd, 0.0,
                         domain->xz,   domain->yz,   domain->zprd};
    std::copy(c, c + 9, cell);
    pbc[0] = domain->xperiodic;
    pbc[1] = domain->yperiodic;
    pbc[2] = domain->zperiodic;
}

void PairCudaD3Parallel::fit_box(double* x, int N, double* cell, const int* pbc) {
    for (int d = 0; d < 3; ++d) {
        if (pbc[d]) continue;
        double fmin = 1e300, fmax = -1e300;
        for (int i = 0; i < N; ++i) {
            double f;
            if (d == 2)
                f = x[3 * i + 2] / cell[8];
            else if (d == 1)
                f = (x[3 * i + 1] - x[3 * i + 2] / cell[8] * cell[7]) / cell[4];
            else {
                double fz = x[3 * i + 2] / cell[8];
                double fy = (x[3 * i + 1] - fz * cell[7]) / cell[4];
                f = (x[3 * i] - fy * cell[3] - fz * cell[6]) / cell[0];
            }
            fmin = std::min(fmin, f);
            fmax = std::max(fmax, f);
        }
        if (fmin < 0.01 || fmax > 0.99) {
            double shift = (fmin - 0.01);
            for (int i = 0; i < N; ++i)
                for (int k = 0; k < 3; ++k) x[3 * i + k] -= shift * cell[3 * d + k];
            double s = std::max(1.0, fmax - fmin + 0.02);
            for (int k = 0; k < 3; ++k) cell[3 * d + k] *= s;
        }
    }
}

void PairCudaD3Parallel::tally(double E, const double* vir9) {
    if (eflag_global) eng_vdwl += E;
    if (vflag_global) {
        virial[0] += vir9[0];
        virial[1] += vir9[4];
        virial[2] += vir9[8];
        virial[3] += vir9[1];
        virial[4] += vir9[2];
        virial[5] += vir9[5];
    }
}

void PairCudaD3Parallel::compute(int eflag, int vflag) {
    ev_init(eflag, vflag);
    if (vflag_atom)
        error->all(FLERR, "pair {} does not support per-atom virial", style);
    double t0 = now_s();

    const int np = comm->nprocs, me = comm->me, nlocal = atom->nlocal;
    const int N = gather_counts(), off = displs[me];
    x_all.resize((size_t)N * 3);
    t_all.resize(N);
    tag_all.resize(N);
    double** x = atom->x;
    const double* lo = domain->boxlo;
    for (int i = 0; i < nlocal; ++i) {
        for (int d = 0; d < 3; ++d) x_all[3 * (off + i) + d] = x[i][d] - lo[d];
        t_all[off + i] = atom->type[i];
        if (atom->tag[i] > MAXSMALLINT)
            error->one(FLERR, "pair {}: atom IDs above 2^31 - 1", style);
        tag_all[off + i] = (int)atom->tag[i];
    }
    if (np > 1) {
        std::vector<int> c3(np), d3(np);
        for (int r = 0; r < np; ++r) {
            c3[r] = 3 * counts[r];
            d3[r] = 3 * displs[r];
        }
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, x_all.data(), c3.data(),
                       d3.data(), MPI_DOUBLE, world);
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, t_all.data(),
                       counts.data(), displs.data(), MPI_INT, world);
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, tag_all.data(),
                       counts.data(), displs.data(), MPI_INT, world);
    }
    double cell[9];
    int pbc[3];
    box(cell, pbc);
    fit_box(x_all.data(), N, cell, pbc);
    double t1 = now_s();

    f_own.assign((size_t)std::max(nlocal, 1) * 3, 0.0);
    eat_own.assign(std::max(nlocal, 1), 0.0);
    double E = 0.0, vir9[9] = {0};
    if (cudad3_compute_mpi(engine, N, x_all.data(), t_all.data(), cell, pbc, off,
                           off + nlocal, tag_all.data(), me, np,
                           np > 1 ? &allgather_cb : nullptr,
                           np > 1 ? &allreduce_cb : nullptr, this, &E, f_own.data(),
                           vir9, eflag_atom ? eat_own.data() : nullptr))
        error->one(FLERR, "pair {}: {}", style, cudad3_last_error(engine));
    double t2 = now_s();

    double** f = atom->f;
    for (int i = 0; i < nlocal; ++i)
        for (int d = 0; d < 3; ++d) f[i][d] += f_own[3 * i + d];
    if (eflag_atom)
        for (int i = 0; i < nlocal; ++i) eatom[i] += eat_own[i];
    tally(E, vir9);
    t_gather += t1 - t0;
    t_compute += t2 - t1;
    ++ncalls;
}
