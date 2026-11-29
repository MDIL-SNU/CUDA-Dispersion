# CUDA D2 and D3

D3 uses local coordination numbers to interpolate pair coefficients. CUDA
evaluates nearby atom groups together and adds the three-body ATM correction
when requested. D2 uses fixed pair coefficients.

See the [install instructions](../README.md#install) and [LAMMPS guide](lammps/README.md).

## Python

```python
from ase.build import bulk

from cuda_d3 import CudaD3, CudaD3Calculator

atoms = bulk('Si', 'diamond', a=5.431)
d3 = CudaD3('pbe', 'damp_bj', s9=1.0)
result = d3.compute(atoms)
batch = d3.compute_batch([atoms, atoms.repeat((2, 1, 1))])

atoms.calc = CudaD3Calculator(functional='pbe', s9=1.0)
energy = atoms.get_potential_energy()
```

Each result contains `energy` in eV, `forces` in eV/Å and `stress` in eV/Å³.
Stress uses Voigt order `xx yy zz yz xz xy` and is NaN without full periodicity.
With ATM off, `compute(atoms, eatom=True)` also returns per-atom `energies`.

| Option | Default | Meaning |
| --- | --- | --- |
| `damping` | `damp_bj` | `damp_bj`, `damp_zero`, `damp_bjm`, `damp_zerom`, or `d2` |
| `vdw_cutoff` | `9000.0` | Squared pair cutoff in Bohr² |
| `cn_cutoff` | `1600.0` | Squared coordination cutoff in Bohr² |
| `cn_func` | `d3` | Use `fourierd3` for FourierD3 coordination numbers |
| `cn_rcut` | `6.0` | Coordination cutoff in Å when using `fourierd3` |
| `s9` | `0.0` | Set to `1.0` to enable D3 ATM, with the active coordination cutoff |

### Coordination numbers and reference weights

`cn_func='d3'` uses the standard D3 coordination function.
`cn_func='fourierd3'` uses FourierD3's smooth coordination function and its
shorter default cutoff of 6 Å. This changes the interpolated pair coefficients.
In both modes, CUDA-Dispersion evaluates pair dispersion in real space up to
`vdw_cutoff`.

When the interpolation weights are very small, CUDA-Dispersion follows
`dftd3` and uses the nearest reference pair for the C6 coefficient. Engines
that retain the weighted average can give different energies and forces.

### PyTorch

```python
import torch

from cuda_d3.torch_api import CudaD3Torch

d3t = CudaD3Torch('pbe')
pos = torch.as_tensor(atoms.positions, device=d3t.device)
inputs = (pos, atoms.numbers, atoms.cell.array, atoms.pbc)
result = d3t.compute(*inputs)
batch = d3t.compute_batch([inputs, inputs])
```

Positions have shape `(N, 3)` in Å. Results are CUDA tensors on `pos.device`.

For integrations, `compute_raw` returns the full virial and accepts
`atomic_energies=True` when ATM is off. `compute_batch_packed` takes a flat
CUDA position tensor and returns batched energy, force and virial tensors.
These two methods build the PyTorch C++ bindings on first use. Install the
`torch` extra and use a CUDA-enabled PyTorch installation.

### MPI

Run with `mpirun -np R python script.py` and bind one GPU to each rank before
creating `d3`. Each rank supplies the same ASE structure.

```python
from cuda_d3.mpi import compute_mpi

result, info = compute_mpi(d3, atoms)
```

Use the ASE engine from the first example. The full result is returned on rank 0.
