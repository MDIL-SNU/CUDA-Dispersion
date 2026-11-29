# CUDA-Dispersion

Grimme D2, D3, and D4 dispersion corrections for molecules and periodic systems
on NVIDIA GPUs. Run one structure on one GPU, batch independent structures,
or split one calculation across GPUs with MPI.

## Requirements

- Linux with a compatible NVIDIA driver
- NVIDIA GPU with compute capability 8.0 or later (`sm_80`)
- CUDA Toolkit with `nvcc` and a compatible C++17 host compiler
- cuBLAS, cuSOLVER, and cuFFT for D4
- Python 3.10+ and NumPy for the Python interface

Optional Python extras are `ase` for ASE, `torch` for CUDA tensors, and `mpi`
for Python MPI runs. NCCL is optional for multi-GPU communication.

## Install

From a source checkout, set `CUDA_ARCHS` for your GPU. The default is `sm_121`
(GB10), which requires CUDA Toolkit 12.9 or later. On an A100, install with:

```bash
CUDA_ARCHS=sm_80 python -m pip install '.[ase]'
```

For the C API or LAMMPS, run `CUDA_ARCHS=sm_80 bash build.sh` on an A100. Both
install methods compile the D3 and D4 libraries in parallel.

## Quick start

```python
from ase.build import bulk

from cuda_d3 import CudaD3
from cuda_d4 import CudaD4

atoms = bulk('Si', 'diamond', a=5.431)
d3 = CudaD3('pbe', 'damp_bj', s9=1.0)
d4 = CudaD4('pbe')

result = d3.compute(atoms)
batch = d4.compute_batch([atoms, atoms.repeat((2, 1, 1))])
```

- Python examples and options for [D2/D3](d3/README.md) and [D4](d4/README.md)
- LAMMPS build and input examples for [D2/D3](d3/lammps/README.md) and [D4](d4/lammps/README.md)

## How to cite

If you use CUDA-Dispersion in your work, please cite the
[project DOI](https://doi.org/10.5281/zenodo.24645997), which covers all releases.

```bibtex
@software{you_cuda_disp_2026,
  author  = {You, Jinmu},
  title   = {{CUDA-Dispersion}: {CUDA}-accelerated {Grimme D2, D3, and D4} dispersion corrections},
  year    = {2026},
  doi     = {10.5281/zenodo.24645997},
  url     = {https://github.com/MDIL-SNU/CUDA-Dispersion}
}
```

## License

[GPL-3.0-or-later and third-party notices](LICENSE)
