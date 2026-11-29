#pragma once
#include <cuda_runtime.h>

#include <string>

struct D3Atm;

struct D3AtmSpecies {
    int nt;
    const int* mxc;
    const double* cnref;
    const double* c6ref;
    const float* c6ref32;
    const double* r0ab;
};

struct D3AtmCall {
    int N;
    const double* x_ang;
    double inv_ang;
    const double* cell;
    const double* binv;
    const int* type;
    const int* tag;
    const double* cn;
    double L[9];
    int pbc[3];
    double rc2;
    double s9;
    int rank, nranks;
    int fp64;
    int nofallback;
};

struct D3AtmOut {
    unsigned long long* acc;
    const int* perm;
};

struct D3AtmBatch {
    int B, N;
    const int* nat;
    const double* x_ang;
    double inv_ang;
    const double* cinfo;
    const double* cinfo_d;
    const int* type;
    const int* a2s;
    const double* cn;
    double rc2, s9;
    int nofallback;
};

D3Atm* d3atm_create();
void d3atm_destroy(D3Atm*);
size_t d3atm_bytes();
int d3atm_species(D3Atm*, const D3AtmSpecies&, std::string& err);
int d3atm_run(D3Atm*, cudaStream_t s, const D3AtmCall&, D3AtmOut& out, std::string& err);
int d3atm_run_batch(D3Atm*, cudaStream_t s, const D3AtmBatch&, D3AtmOut& out, std::string& err);
