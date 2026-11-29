/* GPL-2.0-or-later. D3 data and pair arithmetic derive from SevenNet and Grimme dftd3. See LICENSE. */
#ifndef CUDAD3_H
#define CUDAD3_H

#ifdef __cplusplus
extern "C" {
#endif

/* Each engine is bound to its creation GPU and used by one host thread at a time.
 * Integer status calls return -1 on failure. See cudad3_last_error. */
typedef struct CudaD3 CudaD3;

/* Gather owner rows in rank order. Callbacks return 0 on success. */
typedef int (*cudad3_allgather_fn)(void* ctx, const void* local, int n_local,
                                   int elem_bytes, void* global);
typedef int (*cudad3_allreduce_fn)(void* ctx, long long* buf, int n);
/* CN exchange always uses doubles. Use this size for dE/dCN. */
int cudad3_elem_bytes(void);

/* Cutoffs are squared Bohr distances. D2 supports atomic numbers up to 54. */
CudaD3* cudad3_create(const char* damping, const char* functional, double rthr_au2,
                      double cnthr_au2);
/* The FourierD3 cutoff is in Å. Set the CN function before cudad3_begin. */
int cudad3_set_cn_function(CudaD3*, const char* cn_func, double cn_rcut);
/* Set s9 before cudad3_begin. ATM uses the CN cutoff and excludes D2 and per-atom energy. */
int cudad3_set_s9(CudaD3*, double s9);
/* alloc_cap limits non-ATM device buffers process-wide in bytes. Zero disables the limit. */
int cudad3_set_test_option(CudaD3*, const char* key, const char* value);
void cudad3_destroy(CudaD3*);
const char* cudad3_last_error(CudaD3*);

/* Species types start at 1. Z[t-1] is the atomic number of type t. */
int cudad3_set_species(CudaD3*, const int* Z, int ntypes);

/* Positions and cell rows are in Å. Nonperiodic axes must contain all atoms.
 * Keep pinned host inputs unchanged until cudad3_end. Tags, when supplied, must be unique. */
int cudad3_begin(CudaD3*, int N, const double* x, const int* type,
                 const double* cell, const int* pbc, int own_begin, int own_end,
                 const int* tag);
int cudad3_begin_device(CudaD3*, int N, const double* x_dev, const int* type_dev,
                        const double* cell, const int* pbc, int own_begin,
                        int own_end, const int* tag_dev);
/* CN buffers are host doubles. */
int cudad3_run_cn_kernel(CudaD3*, void* cn_own);
int cudad3_set_cn(CudaD3*, const void* cn_all);
/* dedcn_own holds one cudad3_elem_bytes() value for each owner atom. */
int cudad3_run_pair_kernel(CudaD3*, void* dedcn_own);
int cudad3_set_dedcn(CudaD3*, const void* dedcn_all);
int cudad3_run_cngrad_kernel(CudaD3*);
/* Energy, row-major virial and atomic energies are in eV. Owner forces are in eV/Å. */
int cudad3_end(CudaD3*, double* E, double* F, double* virial, double* eatom);

/* Device calls use the creation GPU. Wait for inputs and outputs on the supplied CUDA stream. */
int cudad3_wait_stream(CudaD3*, void* stream);
int cudad3_end_device(CudaD3*, void* stream, double* E, double* F, double* virial,
                      double* eatom);

/* A null allgather callback computes CN and dE/dCN locally. */
int cudad3_compute(CudaD3*, int N, const double* x, const int* type,
                   const double* cell, const int* pbc, int own_begin, int own_end,
                   const int* tag, cudad3_allgather_fn cb, void* ctx, double* E,
                   double* F, double* virial, double* eatom);
/* Collective with replicated inputs and owner forces. BJ returns E and virial on rank 0. Classic paths return rank shares.
 * Abort the MPI job on any rank failure because peers may be blocked in a collective. */
int cudad3_compute_mpi(CudaD3*, int N, const double* x, const int* type,
                       const double* cell, const int* pbc, int own_begin,
                       int own_end, const int* tag, int rank, int nranks,
                       cudad3_allgather_fn allgather, cudad3_allreduce_fn allreduce,
                       void* ctx, double* E, double* F, double* virial,
                       double* eatom);
int cudad3_compute_mpi_device(CudaD3*, void* stream, int N, const double* x_dev,
                              const int* type_dev, const double* cell,
                              const int* pbc, int own_begin, int own_end,
                              const int* tag_dev, int rank, int nranks,
                              cudad3_allgather_fn allgather,
                              cudad3_allreduce_fn allreduce, void* ctx, double* E,
                              double* F, double* virial, double* eatom);

/* All ranks call exchange_setup once. NCCL needs one GPU per rank, otherwise the callbacks carry the exchanges. */
typedef int (*cudad3_bytes_allgather_fn)(void* ctx, const void* mine, int n,
                                         void* all);
int cudad3_exchange_setup(CudaD3*, cudad3_bytes_allgather_fn allgather, void* ctx,
                          int rank, int nranks);
const char* cudad3_exchange_info(CudaD3*);

/* Pack atom arrays consecutively by structure. Distances are in Å, E and virial in eV, and F in eV/Å. */
int cudad3_compute_batch(CudaD3*, int B, const int* nat, const double* x,
                         const int* type, const double* cell, const int* pbc,
                         double* E, double* F, double* virial);
/* Positions and outputs are device arrays. Counts, types, cells and PBC stay on the host. */
int cudad3_compute_batch_device(CudaD3*, void* stream, int B, const int* nat,
                                const double* x, const int* type, const double* cell,
                                const int* pbc, double* E, double* F, double* virial);
/* Entries are upload, CN, weights, pair, CN gradient, download, grids in ms, then the graph launch count. */
int cudad3_timings(CudaD3*, double* ms);
unsigned long long cudad3_mem_bytes(void);

#ifdef __cplusplus
}
#endif
#endif
