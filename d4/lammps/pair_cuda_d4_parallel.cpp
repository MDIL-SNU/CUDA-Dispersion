#include "pair_cuda_d4_parallel.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "memory.h"
#include "neighbor.h"

#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <cstring>
#include <numeric>

#include "cudad4.h"

using namespace LAMMPS_NS;

namespace {
const char* const ELEMENTS[103] = {
    "h",  "he", "li", "be", "b",  "c",  "n",  "o",  "f",  "ne", "na", "mg", "al", "si", "p",
    "s",  "cl", "ar", "k",  "ca", "sc", "ti", "v",  "cr", "mn", "fe", "co", "ni", "cu", "zn",
    "ga", "ge", "as", "se", "br", "kr", "rb", "sr", "y",  "zr", "nb", "mo", "tc", "ru", "rh",
    "pd", "ag", "cd", "in", "sn", "sb", "te", "i",  "xe", "cs", "ba", "la", "ce", "pr", "nd",
    "pm", "sm", "eu", "gd", "tb", "dy", "ho", "er", "tm", "yb", "lu", "hf", "ta", "w",  "re",
    "os", "ir", "pt", "au", "hg", "tl", "pb", "bi", "po", "at", "rn", "fr", "ra", "ac", "th",
    "pa", "u",  "np", "pu", "am", "cm", "bk", "cf", "es", "fm", "md", "no", "lr"};

int symbol_to_Z(std::string s)
{
    for (auto& c : s) c = (char)tolower(c);
    for (int z = 1; z <= 103; ++z)
        if (s == ELEMENTS[z - 1]) return z;
    return -1;
}

int node_local_rank(MPI_Comm world)
{
    MPI_Comm node;
    MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int r = 0;
    MPI_Comm_rank(node, &r);
    MPI_Comm_free(&node);
    return r;
}
}

PairCudaD4Parallel::PairCudaD4Parallel(LAMMPS* lmp) : Pair(lmp)
{
    single_enable = 0;
    restartinfo = 0;
    one_coeff = 1;
    manybody_flag = 1;
    no_virial_fdotr_compute = 1;
}

PairCudaD4Parallel::~PairCudaD4Parallel()
{
    if (engine) cudad4_destroy(engine);
    if (allocated) {
        memory->destroy(setflag);
        memory->destroy(cutsq);
    }
}

void PairCudaD4Parallel::allocate()
{
    allocated = 1;
    const int np1 = atom->ntypes + 1;
    memory->create(setflag, np1, np1, "pair:setflag");
    memory->create(cutsq, np1, np1, "pair:cutsq");
    for (int i = 1; i < np1; i++)
        for (int j = i; j < np1; j++) setflag[i][j] = 0, cutsq[i][j] = 0.0;
}

static const char* const KEYWORDS[][2] = {{"ewald", "ewald"},
                                          {"charge", "charge"},
                                          {"disp2_cutoff", "disp2_cutoff"},
                                          {"disp3_cutoff", "disp3_cutoff"},
                                          {"cn_cutoff", "cn_cutoff"},
                                          {"eeq_cn_cutoff", "eeq_cn_cutoff"}};

void PairCudaD4Parallel::settings(int narg, char** arg)
{
    if (single && comm->nprocs > 1) error->all(FLERR, "pair {} runs on one rank, its /parallel style on several", style);
    const int k0 = narg % 2;
    const std::string func = k0 ? arg[0] : "pbe";
    options.clear();
    for (int k = k0; k < narg; k += 2) {
        const char* key = nullptr;
        for (auto& kw : KEYWORDS)
            if (strcmp(arg[k], kw[0]) == 0) key = kw[1];
        if (!key)
            error->all(FLERR, "pair {}: unknown keyword {}. pair_style {} [functional] [ewald converged|dftd4] [disp2_cutoff 60] "
                       "[disp3_cutoff 40] [cn_cutoff 30] [eeq_cn_cutoff 25] [charge 0]", style, arg[k], style);
        options.emplace_back(key, arg[k + 1]);
    }
    if (engine) cudad4_destroy(engine);
    select_gpu();
    engine = cudad4_create(func.c_str());
    if (!engine)
        error->one(FLERR, "pair {}: cudad4_create({}) failed, an unknown functional or no CUDA device. Functionals: {}", style, func,
                   cudad4_functionals());
    if (cudad4_set_option(engine, "reuse", "1")) error->one(FLERR, "pair {}: {}", style, cudad4_last_error(engine));
    for (auto& o : options)
        if (cudad4_set_option(engine, o.first.c_str(), o.second.c_str())) error->one(FLERR, "pair {}: {}", style, cudad4_last_error(engine));
    if (comm->nprocs > 1) {
        if (cudad4_exchange_setup(engine, &bytes_allgather_cb, this, comm->me, comm->nprocs))
            error->one(FLERR, "pair {}: {}", style, cudad4_last_error(engine));
        if (comm->me == 0) utils::logmesg(lmp, "pair {}: exchange {}\n", style, cudad4_exchange_info(engine));
    }
}

void PairCudaD4Parallel::select_gpu()
{
    if (lmp->kokkos) return;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) error->one(FLERR, "pair {}: no CUDA device", style);
    if (cudaSetDevice(node_local_rank(world) % ndev) != cudaSuccess) error->one(FLERR, "pair {}: cudaSetDevice failed", style);
}

void PairCudaD4Parallel::setup()
{
    if (neighbor->exclude) error->all(FLERR, "pair {} does not apply neigh_modify exclude (fix gcmc full_energy)", style);
}

void PairCudaD4Parallel::check_ids()
{
    if (atom->natoms > MAXSMALLINT) error->all(FLERR, "pair {}: too many atoms", style);
    for (int i = 0; i < atom->nlocal; ++i)
        if (atom->tag[i] > MAXSMALLINT) error->one(FLERR, "pair {}: atom ID {} above 2^31 - 1", style, atom->tag[i]);
}

void PairCudaD4Parallel::coeff(int narg, char** arg)
{
    if (!allocated) allocate();
    const int ntypes = atom->ntypes;
    if (narg != 2 + ntypes) error->all(FLERR, "pair_coeff * * needs one element symbol per atom type");
    if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0) error->all(FLERR, "pair_coeff for {} must be * *", style);
    type_Z.assign(ntypes + 1, 0);
    for (int t = 1; t <= ntypes; ++t) {
        type_Z[t] = symbol_to_Z(arg[1 + t]);
        if (type_Z[t] < 0) error->all(FLERR, "pair {}: unknown element {}", style, arg[1 + t]);
    }
    for (int i = 1; i <= ntypes; i++)
        for (int j = i; j <= ntypes; j++) setflag[i][j] = 1;
}

void PairCudaD4Parallel::init_style()
{
    if (domain->dimension != 3) error->all(FLERR, "pair {} needs a 3D system", style);
    const int np = domain->xperiodic + domain->yperiodic + domain->zperiodic;
    if (np != 0 && np != 3) error->all(FLERR, "pair {}: boundaries all periodic or all non-periodic", style);
    if (atom->natoms > MAXSMALLINT) error->all(FLERR, "pair {}: too many atoms", style);
}

double PairCudaD4Parallel::init_one(int, int)
{
    return 0.0;
}

int PairCudaD4Parallel::allgather_cb(void* ctx, const double* local, int width, double* global)
{
    auto* s = static_cast<PairCudaD4Parallel*>(ctx);
    const int np = s->comm->nprocs;
    for (int r = 0; r < np; ++r)
        s->cnt[r] = width * (s->own_begin[r + 1] - s->own_begin[r]), s->dsp[r] = width * s->own_begin[r];
    return MPI_Allgatherv(local, s->cnt[s->comm->me], MPI_DOUBLE, global, s->cnt.data(), s->dsp.data(), MPI_DOUBLE, s->world) ==
                   MPI_SUCCESS
               ? 0
               : 1;
}

int PairCudaD4Parallel::bytes_allgather_cb(void* ctx, const void* mine, int n, void* all)
{
    auto* s = static_cast<PairCudaD4Parallel*>(ctx);
    return MPI_Allgather(mine, n, MPI_BYTE, all, n, MPI_BYTE, s->world) == MPI_SUCCESS ? 0 : 1;
}

int PairCudaD4Parallel::allreduce_cb(void* ctx, long long* buf, int n)
{
    auto* s = static_cast<PairCudaD4Parallel*>(ctx);
    return MPI_Allreduce(MPI_IN_PLACE, buf, n, MPI_LONG_LONG, MPI_SUM, s->world) == MPI_SUCCESS ? 0 : 1;
}

void PairCudaD4Parallel::compute(int eflag, int vflag)
{
    ev_init(eflag, vflag);
    if (eflag_atom || vflag_atom) error->all(FLERR, "pair {}: no per-atom energy or virial", style);
    check_ids();
    const int nlocal = atom->nlocal;
    std::vector<double> xl(3 * (size_t)nlocal), fl(3 * (size_t)nlocal);
    std::vector<int> zl(nlocal), gl(nlocal);
    for (int i = 0; i < nlocal; ++i) {
        for (int d = 0; d < 3; ++d) xl[3 * i + d] = atom->x[i][d] - domain->boxlo[d];
        zl[i] = type_Z[atom->type[i]];
        gl[i] = (int)atom->tag[i];
    }
    double E = 0.0, vir[9];
    run(nlocal, xl.data(), zl.data(), gl.data(), fl.data(), E, vir);
    double** f = atom->f;
    for (int i = 0; i < nlocal; ++i)
        for (int d = 0; d < 3; ++d) f[i][d] += fl[3 * i + d];
    tally(E, vir);
}

void PairCudaD4Parallel::run(int nlocal, const double* xl, const int* zl, const int* gl, double* fl, double& E, double* vir)
{
    const int np = comm->nprocs, me = comm->me;
    std::vector<int> n_of(np, nlocal), d_of(np, 0);
    if (np > 1) MPI_Allgather(&nlocal, 1, MPI_INT, n_of.data(), 1, MPI_INT, world);
    for (int r = 1; r < np; ++r) d_of[r] = d_of[r - 1] + n_of[r - 1];
    const int N = d_of[np - 1] + n_of[np - 1];
    const double* xg = xl;
    const int *tg = zl, *gg = gl;
    std::vector<double> xb;
    std::vector<int> tb, gb;
    if (np > 1) {
        xb.resize(3 * (size_t)N), tb.resize(N), gb.resize(N);
        std::vector<int> n3(np), d3(np);
        for (int r = 0; r < np; ++r) n3[r] = 3 * n_of[r], d3[r] = 3 * d_of[r];
        MPI_Allgatherv(xl, 3 * nlocal, MPI_DOUBLE, xb.data(), n3.data(), d3.data(), MPI_DOUBLE, world);
        MPI_Allgatherv(zl, nlocal, MPI_INT, tb.data(), n_of.data(), d_of.data(), MPI_INT, world);
        MPI_Allgatherv(gl, nlocal, MPI_INT, gb.data(), n_of.data(), d_of.data(), MPI_INT, world);
        xg = xb.data(), tg = tb.data(), gg = gb.data();
    }
    std::vector<int> order(N), pos(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return gg[a] < gg[b]; });
    std::vector<double> xs(3 * (size_t)N);
    std::vector<int> zs(N), ts(N);
    for (int k = 0; k < N; ++k) {
        pos[order[k]] = k;
        zs[k] = tg[order[k]], ts[k] = gg[order[k]];
        for (int d = 0; d < 3; ++d) xs[3 * k + d] = xg[3 * order[k] + d];
    }
    const double cell[9] = {domain->xprd, 0.0, 0.0, domain->xy, domain->yprd, 0.0, domain->xz, domain->yz, domain->zprd};
    const int pbc[3] = {domain->xperiodic, domain->yperiodic, domain->zperiodic};

    own_begin.resize(np + 1);
    for (int r = 0; r <= np; ++r) own_begin[r] = (int)((long)N * r / np);
    cnt.resize(np), dsp.resize(np);
    const int ob = own_begin[me], oe = own_begin[me + 1];
    std::vector<double> fo(3 * (size_t)std::max(oe - ob, 1)), fall;
    if (cudad4_compute_mpi(engine, N, zs.data(), xs.data(), cell, pbc, ts.data(), me, np, ob, oe, &allgather_cb, &allreduce_cb, this,
                           &E, fo.data(), vir, nullptr))
        error->one(FLERR, "pair {}: {}", style, cudad4_last_error(engine));
    const double* fa = fo.data();
    if (np > 1) {
        fall.resize(3 * (size_t)N);
        if (allgather_cb(this, fo.data(), 3, fall.data())) error->one(FLERR, "pair {}: force gather failed", style);
        fa = fall.data();
    }
    for (int i = 0; i < nlocal; ++i)
        for (int d = 0; d < 3; ++d) fl[3 * i + d] = fa[3 * (size_t)pos[d_of[me] + i] + d];
}

void PairCudaD4Parallel::tally(double E, const double* vir)
{
    if (comm->me != 0) return;
    if (eflag_global) eng_vdwl += E;
    if (vflag_global) {
        virial[0] += vir[0];
        virial[1] += vir[4];
        virial[2] += vir[8];
        virial[3] += vir[1];
        virial[4] += vir[2];
        virial[5] += vir[5];
    }
}
