# CUDA D4

D4 uses charge-dependent dispersion coefficients. The GPU solves for
electronegativity equilibration (EEQ) charges, then evaluates BJ-damped
pair interactions and the three-body ATM term. For periodic systems, the
default uses a converged Ewald sum for the charges.

See the [install instructions](../README.md#install) and [LAMMPS guide](lammps/README.md).

## Python

```python
from ase.build import bulk

from cuda_d4 import CudaD4, CudaD4Calculator

atoms = bulk('Si', 'diamond', a=5.431)
d4 = CudaD4('pbe')
result = d4.compute(atoms, charge=0.0)
batch = d4.compute_batch([atoms, atoms.repeat((2, 1, 1))], charges=[0.0, 0.0])

atoms.calc = CudaD4Calculator(functional='pbe')
energy = atoms.get_potential_energy()
```

Each result contains `energy` (eV), `forces` (eV/Å), `virial` (eV),
`stress` (eV/Å³ in Voigt order `xx yy zz yz xz xy`) and EEQ `charges` (e).
Use full periodicity or a molecule. Stress is NaN for molecules.

Install the `ase` extra to use `CudaD4Calculator`. It accepts the options below
and uses the sum of `atoms.get_initial_charges()` as the total charge by default.
Pass `charge=` to override it.

With SevenNet installed, use ASE `SumCalculator` to add the D4 correction:

```python
from ase.calculators.mixing import SumCalculator
from sevenn.calculator import SevenNetCalculator

atoms.calc = SumCalculator([
    SevenNetCalculator(model='7net-0', device='cuda'),
    CudaD4Calculator(functional='pbe'),
])
forces = atoms.get_forces()
```

| Option | Default | Meaning |
| --- | --- | --- |
| `functional` | `pbe` | See `cuda_d4.functionals()` |
| `ewald` | `converged` | Use `dftd4` for the truncated Ewald sum used by dftd4 4.3.0 |
| `disp2_cutoff` | `60.0` | Two-body cutoff in Bohr |
| `disp3_cutoff` | `40.0` | ATM cutoff in Bohr |
| `cn_cutoff` | `30.0` | D4 coordination cutoff in Bohr |
| `eeq_cn_cutoff` | `25.0` | EEQ coordination cutoff in Bohr |

Cutoffs must be positive and at most their defaults.
Use `eeq_cn_cutoff ≤ cn_cutoff ≤ disp3_cutoff`.

### Periodic charge equilibration

`ewald='converged'` targets the converged periodic EEQ sum.
`ewald='dftd4'` uses the finite set of real-space images and reciprocal vectors
from dftd4 4.3.0. Differences in the EEQ charges can change the pair dispersion
energy, forces, and stress. Both modes compute the charge-independent ATM term
with the same cutoff.

### ATM stream

Set `CUDAD4_ATM_STREAM=off` before creating the engine to run ATM after the
charge calculation on the same CUDA stream. The default, `on`, lets them
overlap. The setting applies to both single and batched calls. In LAMMPS,
set it before launching the job and use the same value on every rank.

### PyTorch

```python
import torch

from cuda_d4.torch_api import CudaD4Torch

d4t = CudaD4Torch('pbe')
pos = torch.as_tensor(atoms.positions, device='cuda')
result = d4t.compute(pos, atoms.numbers, atoms.cell.array)

cells = atoms.cell.array[None, ...]
batch = d4t.compute_batch(pos, atoms.numbers, cells, nat=[len(atoms)])
```

Pack positions and atomic numbers for all structures in input order.
Pass one cell and one atom count per structure. Results are CUDA tensors
on `pos.device`.

For a model that combines virials on the GPU, use `compute_raw` or
`compute_batch_packed` with the `torch` extra. These methods return energy,
forces, virial, and EEQ atomic charges. Pass `charge` for a single structure
or `charges` for a batch. The first call builds the PyTorch operators.
The batch engine uses host buffers to prepare the input structures.

### MPI

Run with `mpirun -np R python script.py` and bind one GPU to each rank before
creating `d4`. Each rank supplies the same ASE structure and gets the full result.

```python
from cuda_d4.mpi import compute_mpi

result = compute_mpi(d4, atoms, charge=0.0)
```
