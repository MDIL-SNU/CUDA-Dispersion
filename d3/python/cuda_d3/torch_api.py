"""cuda-d3 on torch CUDA tensors, results on the caller's current stream."""

import ctypes
from functools import cached_property

import numpy as np
import torch

from . import _AR, _CB, CudaD3, _allgather_cb, _allreduce_cb, _c_d_p, _c_i_p


def _host(a, dtype):
    """numpy copy of a tensor (one read for a CUDA tensor) or array."""
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(a, dtype=dtype))


def _voigt(v):
    """(..., 6) xx yy zz yz xz xy of the (..., 9) virial, negated"""
    return -torch.stack(
        [v[..., 0], v[..., 4], v[..., 8], v[..., 5], v[..., 2], v[..., 1]], -1
    )


def _stress(v, cell, pbc):
    """(6,) Voigt stress (eV/A^3) of the (9,) virial v, NaN unless fully periodic."""
    vol = abs(np.linalg.det(np.asarray(cell, dtype=np.float64).reshape(3, 3)))
    if not (np.all(pbc) and vol > 0):
        return torch.full(
            v.shape[:-1] + (6,), float('nan'), dtype=v.dtype, device=v.device
        )
    return torch.div(_voigt(v), torch.full((), vol, dtype=v.dtype, device=v.device))


def _host_metadata(values, device):
    values = list(values)
    indices = [
        i for i, value in enumerate(values)
        if isinstance(value, torch.Tensor) and value.is_cuda
    ]
    if indices:
        tensors = [
            values[i].detach().reshape(-1).to(device=device, dtype=torch.float64)
            for i in indices
        ]
        parts = torch.cat(tensors).cpu().split([t.numel() for t in tensors])
        for i, part in zip(indices, parts):
            values[i] = part.numpy().reshape(values[i].shape)
    return values


def _batch_metadata(structures, device):
    metadata = _host_metadata(
        [
            torch.as_tensor(structure[k]).reshape(-1).to(torch.float64)
            for structure in structures
            for k in (1, 2, 3)
        ],
        device,
    )
    metadata = [_host(m, np.float64).reshape(-1) for m in metadata]
    numbers = np.concatenate(metadata[0::3]).astype(np.int64)
    cells = np.ascontiguousarray(np.concatenate(metadata[1::3]), dtype=np.float64)
    pbcs = np.ascontiguousarray(
        np.concatenate(
            [np.broadcast_to(p.astype(bool), 3) for p in metadata[2::3]]
        ).astype(np.int32)
    )
    return numbers, cells, pbcs


def _complete_cell(cell, periodic):
    if np.linalg.matrix_rank(cell) == 3:
        return cell
    basis = list(cell[periodic])
    if basis and np.linalg.matrix_rank(basis) != len(basis):
        raise ValueError('periodic cell vectors must be linearly independent')
    for dim in np.flatnonzero(~periodic):
        if np.linalg.matrix_rank([*basis, cell[dim]]) <= len(basis):
            cell[dim] = (
                np.linalg.svd(basis, full_matrices=True)[2][len(basis)]
                if basis
                else [1, 0, 0]
            )
        basis.append(cell[dim])
    return cell


def _fit_cells(positions, sizes, cells, pbc):
    selected = np.flatnonzero((sizes > 0) & ~pbc.all(axis=1))
    if not selected.size:
        return positions, cells

    cells = cells.copy()
    offsets = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
    bounds = []
    for b in selected:
        periodic = pbc[b].astype(bool)
        _complete_cell(cells[b], periodic)
        inv = torch.as_tensor(np.linalg.inv(cells[b]), device=positions.device)
        frac = positions[offsets[b] : offsets[b + 1]] @ inv
        bounds.append(torch.stack((frac.amin(0), frac.amax(0))))
    limits = torch.stack(bounds).cpu().numpy()

    fitted = positions
    for b, (lo, hi) in zip(selected, limits):
        extend = (~pbc[b].astype(bool)) & ((lo < 0.01) | (hi > 0.99))
        if extend.any():
            shift = (lo[extend] - 0.01) @ cells[b, extend]
            if fitted is positions:
                fitted = positions.clone()
            fitted[offsets[b] : offsets[b + 1]].sub_(
                torch.as_tensor(shift, device=positions.device)
            )
            scale = np.maximum(1.0, hi[extend] - lo[extend] + 0.02)
            cells[b, extend] *= scale[:, None]
    return fitted, cells


class CudaD3Torch(CudaD3):
    """CudaD3 that takes CUDA tensors on the GPU current at its creation (device) and
    returns tensors there. compute and compute_batch queue the work on the caller's
    current stream of that GPU."""

    def __init__(
        self,
        functional='pbe',
        damping='damp_bj',
        vdw_cutoff=9000.0,
        cn_cutoff=1600.0,
        cn_func='d3',
        cn_rcut=6.0,
        s9=0.0,
    ):
        super().__init__(
            functional, damping, vdw_cutoff, cn_cutoff, cn_func, cn_rcut, s9
        )
        self.device = torch.device('cuda', torch.cuda.current_device())
        lib = self._lib
        vp = ctypes.c_void_p
        lib.cudad3_begin_device.argtypes = [
            vp,
            ctypes.c_int,
            vp,
            vp,
            _c_d_p,
            _c_i_p,
            ctypes.c_int,
            ctypes.c_int,
            vp,
        ]
        lib.cudad3_wait_stream.argtypes = [vp, vp]
        lib.cudad3_end_device.argtypes = [vp, vp, vp, vp, vp, vp]
        lib.cudad3_compute_batch_device.argtypes = [
            vp,
            vp,
            ctypes.c_int,
            _c_i_p,
            vp,
            _c_i_p,
            _c_d_p,
            _c_i_p,
            vp,
            vp,
            vp,
        ]
        if hasattr(lib, 'cudad3_compute_mpi_device'):
            lib.cudad3_compute_mpi_device.argtypes = [
                vp,
                vp,
                ctypes.c_int,
                vp,
                vp,
                _c_d_p,
                _c_i_p,
                ctypes.c_int,
                ctypes.c_int,
                vp,
                ctypes.c_int,
                ctypes.c_int,
                _CB,
                _AR,
                vp,
                vp,
                vp,
                vp,
                vp,
            ]

        self._dt = None
        self._lut = None

    def set_species(self, Z):
        previous = self._species
        super().set_species(Z)
        if self._species != previous:
            self._lut = None
            self._dt = None
            self._packed_types = None

    def _types(self, numbers, dev=None):
        """int32 types 1..ntypes of numbers: numpy, or a tensor on dev when given."""
        if dev is None:
            return super()._types(numbers)

        if isinstance(numbers, torch.Tensor) and numbers.is_cuda:
            if self._species is None:
                super()._types(_host(numbers, np.int64))
            if self._lut is None or self._lut[0] != self._species:
                lut = np.zeros(96, dtype=np.int32)
                lut[self._species] = np.arange(1, len(self._species) + 1)
                self._lut = (self._species, torch.as_tensor(lut, device=dev))
            return self._lut[1][numbers.long().clamp(0, 95)].contiguous()

        z = _host(numbers, np.int64)
        if (
            self._dt is None
            or not np.array_equal(self._dt[0], z)
            or self._dt[1].device != dev
        ):
            t = super()._types(z)
            self._dt = (z.copy(), torch.as_tensor(t, dtype=torch.int32, device=dev))
        return self._dt[1]

    def _on_device(self, pos):
        if pos.device != self.device:
            raise ValueError(f'pos is on {pos.device}, the engine on {self.device}')
        return pos.device

    def compute(self, pos, numbers, cell, pbc):
        """Compute energy (eV), forces (eV/A), and Voigt stress (eV/A^3).

        Pass CUDA positions (N, 3), atomic numbers (N,), a cell (3, 3), and
        periodic flags (3,). Results stay on the position device.
        """
        return self._compute(pos, numbers, cell, pbc)

    @cached_property
    def _extension(self):
        from ._torch_extension import load_extension

        return load_extension()

    @cached_property
    def _single_args(self):
        return self._native_args(self._lib.cudad3_compute_mpi_device)

    @cached_property
    def _batch_args(self):
        return self._native_args(self._lib.cudad3_compute_batch_device)

    def _native_args(self, call):
        # Use the symbols of this engine's library, including when CUDAD3_SO is set.
        return (
            self.h,
            ctypes.cast(call, ctypes.c_void_p).value,
            ctypes.cast(self._lib.cudad3_last_error, ctypes.c_void_p).value,
        )

    def _positions(self, pos):
        if not (isinstance(pos, torch.Tensor) and pos.is_cuda):
            raise TypeError('pos must be a CUDA tensor')
        self._on_device(pos)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError('pos must have shape (N, 3)')
        return pos.detach().to(torch.float64).contiguous()

    def _packed_host_types(self, numbers):
        version = None
        if isinstance(numbers, torch.Tensor) and not numbers.is_inference():
            version = numbers._version
            last = getattr(self, '_packed_types', None)
            if (
                last is not None
                and last[0] is numbers
                and last[1] == version
                and last[2] == self._species
            ):
                return last[3]
        types = torch.from_numpy(CudaD3._types(self, _host(numbers, np.int64)))
        if version is not None:
            self._packed_types = (numbers, version, self._species, types)
        return types

    def compute_raw(self, pos, numbers, cell, pbc, *, atomic_energies=False):
        """Return CUDA energy, forces and (3, 3) virial, optionally atomic energies.

        Coordinates and cell are in Å. Energy and virial are in eV, forces in eV/Å.
        """
        pos = self._positions(pos)
        count = pos.shape[0]
        if not isinstance(numbers, torch.Tensor):
            numbers = np.asarray(numbers)
        if numbers.shape != (count,):
            raise ValueError('numbers must have shape (N,)')
        if count == 0:
            result = {
                'energy': pos.new_zeros(()),
                'forces': pos,
                'virial': pos.new_zeros((3, 3)),
            }
            if atomic_energies:
                result['energies'] = pos.new_empty(0)
            return result

        cells = _host(cell, np.float64).reshape(1, 3, 3)
        flags = np.ascontiguousarray(
            np.broadcast_to(_host(pbc, bool), (1, 3)), dtype=np.int32
        )
        pos, cells = _fit_cells(pos, np.array([count]), cells, flags)
        cell_tensor = torch.from_numpy(cells[0])
        pbc_tensor = torch.from_numpy(flags[0])
        types = self._types(numbers, pos.device)
        try:
            energy, forces, virial, energies = self._extension._compute(
                *self._single_args,
                pos,
                types,
                cell_tensor,
                pbc_tensor,
                atomic_energies,
            )
        except RuntimeError as exc:
            if 'type outside' not in str(exc) or not (
                isinstance(numbers, torch.Tensor) and numbers.is_cuda
            ):
                raise
            CudaD3._types(self, _host(numbers, np.int64))
            types = self._types(numbers, pos.device)
            energy, forces, virial, energies = self._extension._compute(
                *self._single_args,
                pos,
                types,
                cell_tensor,
                pbc_tensor,
                atomic_energies,
            )
        result = {'energy': energy, 'forces': forces, 'virial': virial}
        if atomic_energies:
            result['energies'] = energies
        return result

    def compute_batch_packed(self, pos, numbers, nat, cells, pbc):
        """Evaluate a variable-size batch in one call.

        The atoms of each structure are consecutive in the CUDA positions (N, 3)
        and atomic numbers (N,). Pass the counts (B,), row-vector cells (B, 3, 3)
        in Å, and periodic flags (3,) or (B, 3). Returns CUDA energy (B,), forces
        (N, 3), and virial (B, 3, 3) in eV and Å.
        """
        pos = self._positions(pos)
        nat, cells, pbc = _host_metadata((nat, cells, pbc), pos.device)
        sizes = np.asarray(nat)
        if (
            sizes.ndim != 1
            or not np.all(sizes >= 0)
            or np.any(sizes > np.iinfo(np.int32).max)
            or np.any(sizes != np.floor(sizes))
        ):
            raise ValueError('nat must be a vector of nonnegative atom counts')
        sizes = sizes.astype(np.int32)
        if sizes.sum(dtype=np.int64) != pos.shape[0]:
            raise ValueError('nat must sum to the number of positions')
        if not isinstance(numbers, torch.Tensor):
            numbers = np.asarray(numbers)
        if numbers.shape != (pos.shape[0],):
            raise ValueError('numbers must have shape (N,)')
        batch_size = sizes.size
        if pos.shape[0] == 0:
            return {
                'energy': pos.new_zeros(batch_size),
                'forces': pos,
                'virial': pos.new_zeros((batch_size, 3, 3)),
            }

        cell_array = _host(cells, np.float64).reshape(batch_size, 3, 3)
        flags = np.ascontiguousarray(
            np.broadcast_to(_host(pbc, bool), (batch_size, 3)), dtype=np.int32
        )
        pos, cell_array = _fit_cells(pos, sizes, cell_array, flags)
        types = self._packed_host_types(numbers)
        energy, forces, virial = self._extension._compute_batch(
            *self._batch_args,
            pos,
            torch.from_numpy(sizes),
            types,
            torch.from_numpy(cell_array),
            torch.from_numpy(flags),
        )
        return {'energy': energy, 'forces': forces, 'virial': virial}

    def _compute(
        self,
        pos,
        numbers,
        cell,
        pbc,
        own=None,
        allgather=None,
        tag=None,
        rank=0,
        nranks=1,
        allreduce=None,
    ):
        """compute with the multi-rank arguments of CudaD3._compute."""
        if not (isinstance(pos, torch.Tensor) and pos.is_cuda):
            raise TypeError(
                'pos must be a CUDA tensor; use CudaD3.compute for ASE Atoms'
            )
        atom_count = pos.shape[0]
        own = (0, atom_count) if own is None else own
        owned_count = own[1] - own[0]
        device = self._on_device(pos)
        pos64 = pos.detach().to(torch.float64).contiguous()
        cell_np = _host(cell, np.float64).reshape(9)
        pbc_np = _host(pbc, bool).astype(np.int32)

        # Fit the cell along non-periodic axes without changing periodic images.
        cell3 = cell_np.reshape(3, 3).copy()
        if not pbc_np.all():
            f = pos64 @ torch.as_tensor(np.linalg.inv(cell3), device=device)
            ext = torch.stack([f.min(0).values, f.max(0).values]).cpu().numpy()
            shift = np.zeros(3)
            for d in range(3):
                lo, hi = ext[0, d], ext[1, d]
                if not pbc_np[d] and (lo < 0.01 or hi > 0.99):
                    shift += (lo - 0.01) * cell3[d]
                    cell3[d] *= max(1.0, hi - lo + 0.02)
            if shift.any():
                pos64 = (pos64 - torch.as_tensor(shift, device=device)).contiguous()
            cell_np = np.ascontiguousarray(cell3.reshape(9))

        tag_ptr = None
        if tag is not None:
            tag_tensor = torch.as_tensor(
                tag, dtype=torch.int32, device=device
            ).contiguous()
            tag_ptr = tag_tensor.data_ptr()
        stream = torch.cuda.current_stream(device)
        lib = self._lib
        if allgather is None and owned_count != atom_count:
            raise ValueError(
                'own != all needs an allgather callback '
                '(device path has no comm-free mode)'
            )
        if allreduce is None:
            rank, nranks = 0, 1

        for attempt in range(2):
            types = self._types(numbers, device)
            energy = torch.empty(1, dtype=torch.float64, device=device)
            forces = torch.empty(
                (max(owned_count, 1), 3), dtype=torch.float64, device=device
            )
            virial = torch.empty(9, dtype=torch.float64, device=device)

            if allgather is not None:
                ag, ar = (
                    _allgather_cb(allgather, atom_count),
                    _allreduce_cb(allreduce),
                )
                rc = lib.cudad3_compute_mpi_device(
                    self.h,
                    stream.cuda_stream,
                    atom_count,
                    pos64.data_ptr(),
                    types.data_ptr(),
                    cell_np.ctypes.data_as(_c_d_p),
                    pbc_np.ctypes.data_as(_c_i_p),
                    int(own[0]),
                    int(own[1]),
                    tag_ptr,
                    int(rank),
                    int(nranks),
                    ag,
                    ar,
                    None,
                    energy.data_ptr(),
                    forces.data_ptr(),
                    virial.data_ptr(),
                    None,
                )
            else:
                self._check(lib.cudad3_wait_stream(self.h, stream.cuda_stream))
                rc = lib.cudad3_begin_device(
                    self.h,
                    atom_count,
                    pos64.data_ptr(),
                    types.data_ptr(),
                    cell_np.ctypes.data_as(_c_d_p),
                    pbc_np.ctypes.data_as(_c_i_p),
                    int(own[0]),
                    int(own[1]),
                    tag_ptr,
                )
                if rc == 0:
                    self._check(lib.cudad3_run_cn_kernel(self.h, None))
                    self._check(lib.cudad3_set_cn(self.h, None))
                    self._check(lib.cudad3_run_pair_kernel(self.h, None))
                    self._check(lib.cudad3_set_dedcn(self.h, None))
                    self._check(lib.cudad3_run_cngrad_kernel(self.h))
                    rc = lib.cudad3_end_device(
                        self.h,
                        stream.cuda_stream,
                        energy.data_ptr(),
                        forces.data_ptr(),
                        virial.data_ptr(),
                        None,
                    )

            msg = lib.cudad3_last_error(self.h).decode() if rc else ''
            if (
                'type outside' in msg
                and attempt == 0
                and isinstance(numbers, torch.Tensor)
                and numbers.is_cuda
            ):
                CudaD3._types(self, _host(numbers, np.int64))
                continue
            self._check(rc)
            break

        return {
            'energy': energy[0],
            'forces': forces[:owned_count],
            'stress': _stress(virial, cell_np, pbc_np),
        }

    def compute_batch(self, structures):
        """List of dicts (keys of compute) on the device of the first structure from
        one library call for an iterable of (pos, numbers, cell, pbc), pos CUDA
        (N, 3), the rest on the host or the GPU. Structures above 700 atoms take the
        single-structure path."""
        structures = list(structures)
        if not structures:
            return []
        device = self._on_device(structures[0][0])
        nat = np.array([s[0].shape[0] for s in structures], dtype=np.int32)
        pos = torch.cat(
            [
                s[0].detach().to(device=device, dtype=torch.float64).reshape(-1, 3)
                for s in structures
            ]
        ).contiguous()
        numbers, cells, pbcs = _batch_metadata(structures, device)

        offsets = np.concatenate([[0], np.cumsum(nat)])
        if not pbcs.all():
            ext = []
            for b in range(len(structures)):
                c3 = cells[9 * b : 9 * b + 9].reshape(3, 3)
                f = pos[offsets[b] : offsets[b + 1]] @ torch.as_tensor(
                    np.linalg.inv(c3), device=device
                )
                ext.append(torch.stack([f.min(0).values, f.max(0).values]))

            ext = torch.stack(ext).cpu().numpy()
            shifts = np.zeros((len(structures), 3))
            for b in range(len(structures)):
                c3 = cells[9 * b : 9 * b + 9].reshape(3, 3)
                for d in range(3):
                    lo, hi = ext[b, 0, d], ext[b, 1, d]
                    if not pbcs[3 * b + d] and (lo < 0.01 or hi > 0.99):
                        shifts[b] += (lo - 0.01) * c3[d]
                        c3[d] *= max(1.0, hi - lo + 0.02)
            if shifts.any():
                pos = (
                    pos
                    - torch.as_tensor(np.repeat(shifts, nat, axis=0), device=device)
                ).contiguous()

        types = np.ascontiguousarray(CudaD3._types(self, numbers), dtype=np.int32)
        batch_size = len(structures)
        energy = torch.empty(batch_size, dtype=torch.float64, device=device)
        forces = torch.empty(
            (max(int(nat.sum()), 1), 3), dtype=torch.float64, device=device
        )
        virial = torch.empty((batch_size, 9), dtype=torch.float64, device=device)

        stream = torch.cuda.current_stream(device)
        self._check(
            self._lib.cudad3_compute_batch_device(
                self.h,
                stream.cuda_stream,
                batch_size,
                nat.ctypes.data_as(_c_i_p),
                pos.data_ptr(),
                types.ctypes.data_as(_c_i_p),
                cells.ctypes.data_as(_c_d_p),
                pbcs.ctypes.data_as(_c_i_p),
                energy.data_ptr(),
                forces.data_ptr(),
                virial.data_ptr(),
            )
        )

        vol = np.array(
            [
                abs(np.linalg.det(cells[9 * b : 9 * b + 9].reshape(3, 3)))
                for b in range(batch_size)
            ]
        )
        per = pbcs.reshape(batch_size, 3).all(1) & (vol > 0)
        d = (
            torch.from_numpy(np.where(per, vol, 1.0))
            .pin_memory()
            .to(device, non_blocking=True)
        )
        stress = torch.div(_voigt(virial), d.unsqueeze(-1))
        for b in np.flatnonzero(~per):
            stress[int(b)].fill_(float('nan'))
        return [
            {
                'energy': energy[b],
                'forces': forces[offsets[b] : offsets[b + 1]],
                'stress': stress[b],
            }
            for b in range(batch_size)
        ]


__all__ = ['CudaD3Torch', '_CB']
