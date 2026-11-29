"""DFT-D4 on CUDA tensors, ordered on the caller's current stream."""

import ctypes
from functools import cached_property

import numpy as np
import torch

from . import _AG, _AR, CudaD4, _batch_charges, _callbacks, _d, _i

_vp = ctypes.c_void_p
_RESULT_KEYS = ('energy', 'forces', 'virial', 'charges')


def _ptr(t):
    return None if t is None else t.data_ptr()


def _positions(pos):
    if not (isinstance(pos, torch.Tensor) and pos.is_cuda):
        raise TypeError(
            'pos must be a CUDA tensor; use CudaD4.compute for ASE Atoms'
        )
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError('pos must have shape (N, 3)')
    return pos.shape[0]


def _atom_numbers(numbers, count, device):
    values = torch.as_tensor(numbers, device=device)
    if values.shape != (count,):
        raise ValueError('numbers must contain one atomic number per position')
    return values.to(torch.int32).contiguous()


def _host(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value


def _pbc(pbc, n):
    """(n, 3) int32 flags from one flag, (3,), (n,) or (n, 3)"""
    p = np.asarray(_host(pbc), dtype=bool)
    if p.ndim == 1 and p.shape[0] == n and n != 3:
        p = p[:, None]
    return np.ascontiguousarray(np.broadcast_to(p, (n, 3)).astype(np.int32))


def _stress(v, cell, pbc):
    """(..., 6) Voigt stress in eV/A^3 of the virial, NaN without full pbc."""
    vol = (
        (cell[..., 0, :] * torch.linalg.cross(cell[..., 1, :], cell[..., 2, :]))
        .sum(-1)
        .abs()
    )
    s = -torch.stack(
        [
            v[..., 0, 0],
            v[..., 1, 1],
            v[..., 2, 2],
            v[..., 1, 2],
            v[..., 0, 2],
            v[..., 0, 1],
        ],
        -1,
    ) / vol.unsqueeze(-1)
    per = np.asarray(pbc, dtype=bool).all(-1)
    if per.ndim == 0:
        return s if per else torch.full_like(s, float('nan'))
    for b in np.flatnonzero(~per):
        s[int(b)].fill_(float('nan'))
    return s


class CudaD4Torch(CudaD4):
    """CudaD4 for CUDA tensors, with the same options as CudaD4."""

    def __init__(
        self,
        functional='pbe',
        ewald='converged',
        disp2_cutoff=60.0,
        disp3_cutoff=40.0,
        cn_cutoff=30.0,
        eeq_cn_cutoff=25.0,
    ):
        super().__init__(
            functional, ewald, disp2_cutoff, disp3_cutoff, cn_cutoff, eeq_cn_cutoff
        )
        L = self._lib
        L.cudad4_compute_device.argtypes = [
            _vp,
            ctypes.c_int,
            _vp,
            _vp,
            _vp,
            _i,
            _vp,
            _vp,
            _vp,
            _vp,
            _vp,
            _vp,
        ]
        if hasattr(L, 'cudad4_compute_mpi_device'):
            L.cudad4_compute_mpi_device.argtypes = [
                _vp,
                ctypes.c_int,
                _vp,
                _vp,
                _vp,
                _i,
                _vp,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                _AG,
                _AR,
                _vp,
                _vp,
                _vp,
                _vp,
                _vp,
                _vp,
            ]
        L.cudad4_compute_batch_device.argtypes = [
            _vp,
            ctypes.c_int,
            _i,
            _vp,
            _vp,
            _vp,
            _i,
            _d,
            _vp,
            _vp,
            _vp,
            _vp,
            _vp,
        ]

    @cached_property
    def _extension(self):
        from ._torch_extension import load_extension

        return load_extension()

    def _native_args(self, call):
        return (
            self.h,
            ctypes.cast(call, _vp).value,
            ctypes.cast(self._lib.cudad4_last_error, _vp).value,
        )

    @cached_property
    def _single_args(self):
        return self._native_args(self._lib.cudad4_compute_device)

    @cached_property
    def _batch_args(self):
        return self._native_args(self._lib.cudad4_compute_batch_device)

    def compute(self, pos, numbers, cell=None, pbc=None, charge=0.0):
        """Compute D4 on CUDA positions (N, 3) and atomic numbers (N,).

        Positions and lattice vectors are in Angstrom, total charge in e.
        The default is periodic when a cell is supplied. Results are tensors
        on the position device. Stress is NaN for a molecule.
        """
        result, lattice, periodic = self._single(
            pos, numbers, cell, pbc, charge, native=False
        )
        result['stress'] = (
            _stress(result['virial'], lattice, periodic)
            if lattice is not None
            else result['energy'].new_full((6,), float('nan'))
        )
        return result

    def compute_raw(self, pos, numbers, cell=None, pbc=None, *, charge=0.0):
        """Return energy, forces, virial and EEQ charges on the position device.

        Coordinates and cell are in Å. Energy and virial are in eV, forces in
        eV/Å, and total and atomic charges are in e.
        """
        result, _, _ = self._single(pos, numbers, cell, pbc, charge, native=True)
        return result

    def _single(self, pos, numbers, cell, pbc, charge, *, native):
        atom_count = _positions(pos)
        device = pos.device
        atomic_numbers = _atom_numbers(numbers, atom_count, device)
        positions = pos.detach().to(torch.float64).contiguous()
        periodic = _pbc(cell is not None if pbc is None else pbc, 1)[0]
        if cell is None and periodic.any():
            raise ValueError('a periodic structure requires a cell')
        lattice = (
            None
            if cell is None
            else torch.as_tensor(cell, device=device)
            .detach()
            .to(torch.float64)
            .reshape(3, 3)
            .contiguous()
        )
        with torch.cuda.device(device):
            self._set_option('charge', float(charge))
            if native:
                outputs = self._extension._compute(
                    *self._single_args,
                    positions,
                    atomic_numbers,
                    lattice,
                    torch.from_numpy(periodic),
                )
            else:
                outputs = self._single_ctypes(
                    positions, atomic_numbers, lattice, periodic
                )
        return dict(zip(_RESULT_KEYS, outputs, strict=True)), lattice, periodic

    def _single_ctypes(self, positions, atomic_numbers, lattice, periodic):
        atom_count = positions.shape[0]
        energy = positions.new_empty(())
        forces = positions.new_empty((atom_count, 3))
        virial = positions.new_empty((3, 3))
        eeq_charges = positions.new_empty(atom_count)

        status = self._lib.cudad4_compute_device(
            self.h,
            atom_count,
            atomic_numbers.data_ptr(),
            positions.data_ptr(),
            _ptr(lattice),
            periodic.ctypes.data_as(_i),
            None,
            torch.cuda.current_stream(positions.device).cuda_stream,
            energy.data_ptr(),
            forces.data_ptr(),
            virial.data_ptr(),
            eeq_charges.data_ptr(),
        )
        self._check(status)
        return energy, forces, virial, eeq_charges

    def _compute_mpi(
        self,
        pos,
        numbers,
        cell,
        pbc,
        own,
        rank,
        nranks,
        allgather,
        allreduce,
        tags=None,
        charge=0.0,
    ):
        """CudaD4._compute on device tensors (cudad4_compute_mpi_device)."""
        atom_count = _positions(pos)
        device = pos.device
        torch.cuda.set_device(device)
        atomic_numbers = _atom_numbers(numbers, atom_count, device)
        tag_tensor = (
            None
            if tags is None
            else torch.as_tensor(tags, device=device).to(torch.int32).contiguous()
        )
        if tag_tensor is not None and tag_tensor.shape != (atom_count,):
            raise ValueError('tags must contain one tag per position')
        self._set_option('charge', charge)
        positions = pos.detach().to(torch.float64).contiguous()
        periodic = _pbc(pbc, 1)
        lattice = (
            torch.as_tensor(cell, device=device)
            .detach()
            .to(torch.float64)
            .reshape(3, 3)
            .contiguous()
        )
        ag, ar = _callbacks(atom_count, own, nranks, allgather, allreduce)

        energy = torch.empty(1, dtype=torch.float64, device=device)
        forces = torch.empty(
            (max(own[1] - own[0], 1), 3), dtype=torch.float64, device=device
        )
        virial = torch.empty((3, 3), dtype=torch.float64, device=device)
        eeq_charges = torch.empty(atom_count, dtype=torch.float64, device=device)

        status = self._lib.cudad4_compute_mpi_device(
            self.h,
            atom_count,
            atomic_numbers.data_ptr(),
            positions.data_ptr(),
            lattice.data_ptr(),
            periodic.ctypes.data_as(_i),
            _ptr(tag_tensor),
            rank,
            nranks,
            own[0],
            own[1],
            ag,
            ar,
            None,
            torch.cuda.current_stream(device).cuda_stream,
            energy.data_ptr(),
            forces.data_ptr(),
            virial.data_ptr(),
            eeq_charges.data_ptr(),
        )
        self._check(status)
        return {
            'energy': energy[0],
            'forces': forces[: own[1] - own[0]],
            'virial': virial,
            'charges': eeq_charges,
        }

    def compute_batch(self, pos, numbers, cell, nat, pbc=True, charges=None):
        """Compute D4 for structures packed in input order.

        Pass CUDA positions (sum(nat), 3) and atomic numbers (sum(nat),),
        cells (B, 3, 3), and host atom counts nat (B,). Optional host charges
        (B,) give each structure's total charge in e. Results stay on CUDA.
        """
        result, lattice, periodic = self._batch(
            pos, numbers, nat, cell, pbc, charges, native=False
        )
        result['stress'] = _stress(result['virial'], lattice, periodic)
        return result

    def compute_batch_packed(self, pos, numbers, nat, cells, pbc, *, charges=None):
        """Evaluate a variable-size batch with CUDA outputs and no stress conversion.

        Pack atoms of each structure consecutively in pos (N, 3) and numbers (N,).
        Pass atom counts (B,), cells (B, 3, 3) in Å, full-periodic or molecular
        flags, and optional total charges (B,) in e. Each molecule can use a zero
        cell. The outputs are energy (B,), forces (N, 3), virial (B, 3, 3), and
        EEQ charges (N,).
        """
        result, _, _ = self._batch(
            pos, numbers, nat, cells, pbc, charges, native=True
        )
        return result

    def _batch(self, pos, numbers, nat, cells, pbc, charges, *, native):
        atom_count = _positions(pos)
        nat = np.asarray(_host(nat))
        if (
            nat.ndim != 1
            or not (0 <= nat).all()
            or (nat > np.iinfo(np.int32).max).any()
            or (nat != np.floor(nat)).any()
        ):
            raise ValueError('nat must be a vector of nonnegative atom counts')
        nat = np.ascontiguousarray(nat, dtype=np.int32)
        if int(nat.sum(dtype=np.int64)) != atom_count:
            raise ValueError(
                'nat must sum to the number of positions'
            )
        batch_size = len(nat)
        total_charges = _batch_charges(_host(charges), batch_size)
        if total_charges is not None:
            total_charges = total_charges.reshape(batch_size)
        device = pos.device
        atomic_numbers = _atom_numbers(numbers, atom_count, device)
        positions = pos.detach().to(torch.float64).contiguous()
        lattice = (
            torch.as_tensor(cells, device=device)
            .detach()
            .to(torch.float64)
            .reshape(batch_size, 3, 3)
            .contiguous()
        )
        periodic = _pbc(pbc, batch_size)
        with torch.cuda.device(device):
            self._set_option('charge', 0.0)
            if not native:
                outputs = self._batch_ctypes(
                    positions, atomic_numbers, nat, lattice, periodic, total_charges
                )
            elif atom_count == 0:
                if (periodic.any(axis=1) != periodic.all(axis=1)).any():
                    raise RuntimeError('only 3D periodic cells or molecules')
                outputs = (
                    positions.new_zeros(batch_size),
                    positions,
                    positions.new_zeros((batch_size, 3, 3)),
                    positions.new_empty(0),
                )
            else:
                charge_tensor = (
                    None
                    if total_charges is None
                    else torch.from_numpy(total_charges)
                )
                outputs = self._extension._compute_batch(
                    *self._batch_args,
                    positions,
                    atomic_numbers,
                    torch.from_numpy(nat),
                    lattice,
                    torch.from_numpy(periodic),
                    charge_tensor,
                )
        return dict(zip(_RESULT_KEYS, outputs, strict=True)), lattice, periodic

    def _batch_ctypes(
        self, positions, atomic_numbers, nat, lattice, periodic, charges
    ):
        atom_count = positions.shape[0]
        batch_size = len(nat)
        energy = positions.new_empty(batch_size)
        forces = positions.new_empty((max(atom_count, 1), 3))
        virial = positions.new_empty((batch_size, 3, 3))
        eeq_charges = positions.new_empty(max(atom_count, 1))

        status = self._lib.cudad4_compute_batch_device(
            self.h,
            batch_size,
            nat.ctypes.data_as(_i),
            atomic_numbers.data_ptr(),
            positions.data_ptr(),
            lattice.data_ptr(),
            periodic.ctypes.data_as(_i),
            None if charges is None else charges.ctypes.data_as(_d),
            torch.cuda.current_stream(positions.device).cuda_stream,
            energy.data_ptr(),
            forces.data_ptr(),
            virial.data_ptr(),
            eeq_charges.data_ptr(),
        )
        self._check(status)
        return energy, forces[:atom_count], virial, eeq_charges[:atom_count]
