# D4 in LAMMPS

## Build

From the repository root, run `CUDA_ARCHS=sm_80 bash build.sh` with the target
GPU architecture. Copy `pair_cuda_d4_parallel.{cpp,h}` from this directory to
`<lammps>/src/`. For Kokkos, also copy `pair_cuda_d4_parallel_kokkos.{cpp,h}` to
`<lammps>/src/KOKKOS/` and configure Kokkos with CUDA and `KOKKOS_PREC=double`.

Add the following to `<lammps>/cmake/CMakeLists.txt` before building.

```cmake
target_include_directories(lammps PUBLIC <repository>/d4/src)
target_link_libraries(lammps PUBLIC <repository>/d4/python/cuda_d4/libcudad4.so)
```

Replace `<repository>` with the absolute CUDA-Dispersion path.

## Input

```lammps
pair_style cuda-d4 pbe
pair_coeff * * O H
```

Give one element symbol per atom type. For MPI, use `cuda-d4/parallel` with
one GPU per rank. With Kokkos, append `/kk` to either style or select it with
`-sf kk`. All styles reuse the previous EEQ charges to start the next MD step.

| Keyword | Default | Meaning |
| --- | --- | --- |
| `ewald` | `converged` | Use `dftd4` for the truncated Ewald sum used by dftd4 4.3.0 |
| `disp2_cutoff` | `60` | Two-body cutoff in Bohr |
| `disp3_cutoff` | `40` | ATM cutoff in Bohr |
| `cn_cutoff` | `30` | D4 coordination cutoff in Bohr |
| `eeq_cn_cutoff` | `25` | EEQ coordination cutoff in Bohr |
| `charge` | `0` | Total charge in e |

Cutoffs must be positive and at most their defaults.
Use `eeq_cn_cutoff ≤ cn_cutoff ≤ disp3_cutoff`.
Use all periodic or all nonperiodic boundaries. Per-atom energy, per-atom
virial, and `neigh_modify exclude` are unsupported.
