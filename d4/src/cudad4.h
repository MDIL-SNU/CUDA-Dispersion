/* D4 reference data and functionals come from dftd4 4.3.0. See LICENSE. */
#ifndef CUDAD4_H
#define CUDAD4_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CudaD4 CudaD4;

/* Functionals are case-insensitive. NULL selects PBE, and /basis suffixes are ignored. */
CudaD4* cudad4_create(const char* functional);
const char* cudad4_functionals(void);
void cudad4_destroy(CudaD4*);
const char* cudad4_last_error(CudaD4*);

/* Cutoffs are in Bohr and satisfy eeq_cn_cutoff <= cn_cutoff <= disp3_cutoff.
 * The default converges periodic EEQ. LAMMPS enables reuse of charges and adjoints. */
int cudad4_set_option(CudaD4*, const char* key, const char* value);

int cudad4_set_test_option(CudaD4*, const char* key, const char* value);

/* Positions and row-major cells are in Å. All PBC flags must agree. Tags are optional and unique.
 * Outputs may be NULL. E and virial are in eV, F in eV/Å, and q in e. */
int cudad4_compute(CudaD4*, int N, const int* Z, const double* x, const double* cell, const int* pbc, const int* tag,
                   double* E, double* F, double* virial, double* q);

/* Every rank supplies the same structure. Callbacks gather owner rows or sum int64 values, and return 0 on success.
 * E and virial are global on every rank. Forces are owner rows and q covers all atoms. */
typedef int (*cudad4_allgather_fn)(void* ctx, const double* local, int width, double* global);
typedef int (*cudad4_allreduce_fn)(void* ctx, long long* buf, int n);
int cudad4_compute_mpi(CudaD4*, int N, const int* Z, const double* x, const double* cell, const int* pbc,
                       const int* tag, int rank, int nranks, int own_begin, int own_end,
                       cudad4_allgather_fn allgather, cudad4_allreduce_fn allreduce, void* ctx, double* E, double* F,
                       double* virial, double* q);

/* Z, positions, cell, tags and outputs are device arrays on the current GPU. PBC flags are host values.
 * Inputs and outputs are ordered on stream. NULL denotes the legacy default stream. */
int cudad4_compute_device(CudaD4*, int N, const int* Z, const double* x, const double* cell, const int* pbc, const int* tag, void* stream,
                          double* E, double* F, double* virial, double* q);
/* The MPI device call orders owner forces and other outputs on the supplied CUDA stream. */
int cudad4_compute_mpi_device(CudaD4*, int N, const int* Z, const double* x, const double* cell, const int* pbc, const int* tag, int rank,
                              int nranks, int own_begin, int own_end, cudad4_allgather_fn allgather, cudad4_allreduce_fn allreduce, void* ctx,
                              void* stream, double* E, double* F, double* virial, double* q);

/* Pack atom arrays consecutively by structure. NULL charge uses the handle total charge.
 * Default batching uses dense EEQ up to CUDAD4_BATCH_NMAX atoms, with single-call fallback. */
int cudad4_compute_batch(CudaD4*, int B, const int* nat, const int* Z, const double* x, const double* cell, const int* pbc,
                         const double* charge, double* E, double* F, double* virial, double* q);
/* Z, positions, cells and outputs are device arrays. Counts, PBC and charge stay on the host. */
int cudad4_compute_batch_device(CudaD4*, int B, const int* nat, const int* Z, const double* x, const double* cell, const int* pbc,
                                const double* charge, void* stream, double* E, double* F, double* virial, double* q);

/* Call exchange_setup on every rank. NCCL needs one GPU per rank and owner bounds N*r/nranks. */
typedef int (*cudad4_bytes_allgather_fn)(void* ctx, const void* mine, int n, void* all);
int cudad4_exchange_setup(CudaD4*, cudad4_bytes_allgather_fn allgather, void* ctx, int rank, int nranks);
const char* cudad4_exchange_info(CudaD4*);

/* Dense solves report zero iterations. ATM2 triangles are counted from the current lists. */
int cudad4_stats(CudaD4*, int* iters_charge, int* iters_adjoint, double* atm_triangles);
/* out[0..7]: CN and pair candidates/atom, ATM items, GMRES fallback, longest SAI row, FP64/FP32 EEQ calls, SAI builds. */
int cudad4_work(CudaD4*, double* out);
/* out[0..11]: pair builds, 0, pair build ms, list state, ATM builds, 0, ATM build ms, displacement (Bohr),
 * SAI builds, SAI build ms, FP64 SAI columns, capacity retries. */
int cudad4_lists(CudaD4*, double* out);

#ifdef __cplusplus
}
#endif
#endif
