# D2 and D3 in LAMMPS

## Build

From the repository root, run `CUDA_ARCHS=sm_80 bash build.sh` with the target
GPU architecture. Copy `pair_cuda_d3_parallel.{cpp,h}` from this directory to
`<lammps>/src/`. For Kokkos, also copy `pair_cuda_d3_parallel_kokkos.{cpp,h}` to
`<lammps>/src/KOKKOS/` and configure Kokkos with CUDA and `KOKKOS_PREC=double`.

Add the following to `<lammps>/cmake/CMakeLists.txt` before building.

```cmake
target_include_directories(lammps PUBLIC <repository>/d3/src)
target_link_libraries(lammps PUBLIC <repository>/d3/python/cuda_d3/libcudad3.so)
```

Replace `<repository>` with the absolute CUDA-Dispersion path.

## Input

```lammps
pair_style cuda-d3 pbe damping damp_bj
pair_coeff * * Si
```

Give one element symbol per atom type. For MPI, use `cuda-d3/parallel` with
one GPU per rank. With Kokkos, append `/kk` to either style or select it with
`-sf kk`. The Kokkos variants use the device arrays directly.

| Keyword | Default | Meaning |
| --- | --- | --- |
| `damping` | `damp_bj` | `damp_bj`, `damp_zero`, `damp_bjm`, `damp_zerom`, or `d2` |
| `vdw_cutoff` | `9000` | Squared pair cutoff in Bohr² |
| `cn_cutoff` | `1600` | Squared coordination cutoff in Bohr² |
| `cn` | `d3` | `d3` or `fourierd3` |
| `rcut` | `6.0` | Coordination cutoff in Å for `cn fourierd3` |
| `s9` | `0` | Set `s9 1` to enable D3 ATM |

For an ML-IAP model, add D3 through `hybrid/overlay`.

```lammps
pair_style hybrid/overlay mliap unified model.pt 0 cuda-d3/parallel pbe damping damp_bj
pair_coeff * * mliap Si
pair_coeff * * cuda-d3/parallel Si
```

Per-atom energy is available in the plain styles with ATM off.
Per-atom virial and `neigh_modify exclude` are unsupported.
