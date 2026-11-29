"""cuda-d3: rank-parallel Grimme D3 on CUDA, ctypes wrapper of libcudad3.so."""

import ctypes
import os

import numpy as np

_SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libcudad3.so')
_c_d_p = ctypes.POINTER(ctypes.c_double)
_c_f_p = ctypes.POINTER(ctypes.c_float)
_c_i_p = ctypes.POINTER(ctypes.c_int)
_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
)
_AR = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong), ctypes.c_int
)
_BAG = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
)


def _allgather_cb(allgather, N):
    """Allgather callback from allgather(local) -> global (N,), NULL for None. The
    library passes the bytes per value: 8 for the CN, its elem_bytes for dE/dCN."""
    if allgather is None:
        return _CB(0)

    def cb(ctx, loc, nloc, eb, glob):
        try:
            dt = np.float64 if eb == 8 else np.float32
            ct = ctypes.c_double if eb == 8 else ctypes.c_float
            lp = ctypes.cast(loc, ctypes.POINTER(ct))
            gp = ctypes.cast(glob, ctypes.POINTER(ct))
            local = (
                np.ctypeslib.as_array(lp, shape=(nloc,))
                if nloc > 0
                else np.zeros(0, dt)
            )
            out = np.asarray(allgather(np.array(local, dtype=dt)), dtype=dt)
            np.ctypeslib.as_array(gp, shape=(N,))[:] = out
            return 0
        except Exception as e:  # noqa
            print('cuda-d3 allgather callback failed:', e)
            return 1

    return _CB(cb)


def _allreduce_cb(allreduce):
    """Allreduce callback from allreduce(int64 array) -> its sum, NULL for None."""
    if allreduce is None:
        return _AR(0)

    def cb(ctx, buf, n):
        try:
            a = np.ctypeslib.as_array(buf, shape=(n,))
            a[:] = allreduce(a.copy())
            return 0
        except Exception as e:  # noqa
            print('cuda-d3 allreduce callback failed:', e)
            return 1

    return _AR(cb)


def results(energy, forces, virial, cell, pbc, energies=None):
    """ASE results: energy (eV), forces (n, 3) eV/A, stress (6,) eV/A^3 in Voigt
    order xx yy zz yz xz xy (NaN unless periodic along all three axes), energies (n,)
    eV when given."""
    vol = abs(np.linalg.det(np.asarray(cell, dtype=np.float64).reshape(3, 3)))
    stress = np.full(6, np.nan)
    if np.all(pbc) and vol > 0:
        v = np.asarray(virial, dtype=np.float64).reshape(3, 3)
        stress = (
            -np.array([v[0, 0], v[1, 1], v[2, 2], v[1, 2], v[0, 2], v[0, 1]]) / vol
        )
    out = {'energy': float(energy), 'forces': forces, 'stress': stress}
    if energies is not None:
        out['energies'] = energies
    return out


def cast(a, tp):
    return a.ctypes.data_as(ctypes.POINTER(tp))


class CudaD3:
    """One libcudad3 engine: functional, damping ('damp_bj', 'damp_zero', 'damp_bjm',
    'damp_zerom', 'd2'). The pair and coordination cutoffs are in Bohr^2.
    With cn_func='fourierd3', cn_rcut in Angstrom replaces cn_cutoff.
    For D3, s9=1 enables the three-body term and s9=0 disables it.
    """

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
        self._lib = L = ctypes.CDLL(os.environ.get('CUDAD3_SO') or _SO)
        L.cudad3_create.restype = ctypes.c_void_p
        L.cudad3_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_double,
            ctypes.c_double,
        ]
        L.cudad3_destroy.argtypes = [ctypes.c_void_p]
        L.cudad3_last_error.restype = ctypes.c_char_p
        L.cudad3_last_error.argtypes = [ctypes.c_void_p]
        L.cudad3_set_species.argtypes = [ctypes.c_void_p, _c_i_p, ctypes.c_int]
        L.cudad3_begin.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            _c_d_p,
            _c_i_p,
            _c_d_p,
            _c_i_p,
            ctypes.c_int,
            ctypes.c_int,
            _c_i_p,
        ]
        L.cudad3_run_cn_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.cudad3_set_cn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.cudad3_run_pair_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.cudad3_set_dedcn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.cudad3_elem_bytes.restype = ctypes.c_int
        L.cudad3_elem_bytes.argtypes = []
        L.cudad3_run_cngrad_kernel.argtypes = [ctypes.c_void_p]
        L.cudad3_end.argtypes = [ctypes.c_void_p, _c_d_p, _c_d_p, _c_d_p, _c_d_p]
        L.cudad3_compute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            _c_d_p,
            _c_i_p,
            _c_d_p,
            _c_i_p,
            ctypes.c_int,
            ctypes.c_int,
            _c_i_p,
            _CB,
            ctypes.c_void_p,
            _c_d_p,
            _c_d_p,
            _c_d_p,
            _c_d_p,
        ]
        if hasattr(L, 'cudad3_compute_mpi'):
            L.cudad3_compute_mpi.argtypes = (
                L.cudad3_compute.argtypes[:9]
                + [ctypes.c_int, ctypes.c_int, _CB, _AR]
                + L.cudad3_compute.argtypes[10:]
            )
        if hasattr(L, 'cudad3_exchange_setup'):
            L.cudad3_exchange_setup.argtypes = [
                ctypes.c_void_p,
                _BAG,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
            ]
            L.cudad3_exchange_info.argtypes = [ctypes.c_void_p]
            L.cudad3_exchange_info.restype = ctypes.c_char_p
        L.cudad3_timings.argtypes = [ctypes.c_void_p, _c_d_p]
        self.h = L.cudad3_create(
            damping.encode(),
            functional.encode(),
            float(vdw_cutoff),
            float(cn_cutoff),
        )
        err = L.cudad3_last_error(self.h).decode()
        if err:
            raise RuntimeError(err)
        if hasattr(L, 'cudad3_set_cn_function'):
            L.cudad3_set_cn_function.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_double,
            ]
            self._check(
                L.cudad3_set_cn_function(self.h, cn_func.encode(), float(cn_rcut))
            )
        elif cn_func != 'd3':
            raise RuntimeError('this build has the D3 counting function only')
        if hasattr(L, 'cudad3_set_s9'):
            L.cudad3_set_s9.argtypes = [ctypes.c_void_p, ctypes.c_double]
            self._check(L.cudad3_set_s9(self.h, float(s9)))
        elif s9 != 0.0:
            raise RuntimeError('this build has no three-body term')
        nmax = os.environ.get('CUDAD3_BATCH_NMAX')
        if nmax is not None and hasattr(L, 'cudad3_set_batch_nmax'):
            L.cudad3_set_batch_nmax.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.cudad3_set_batch_nmax(self.h, int(nmax) or 2**31 - 1)
        self._species = None
        self.elem_bytes = int(L.cudad3_elem_bytes())
        self.exchange_dtype = np.float64 if self.elem_bytes == 8 else np.float32

    def _check(self, rc):
        if rc != 0:
            raise RuntimeError(self._lib.cudad3_last_error(self.h).decode())

    def set_species(self, Z):
        Z = [int(z) for z in Z]
        if self._species != Z:
            arr = (ctypes.c_int * len(Z))(*Z)
            self._check(self._lib.cudad3_set_species(self.h, arr, len(Z)))
            self._species = Z

    def _types(self, numbers):
        z = np.asarray(numbers)
        last = getattr(self, '_tcache', None)
        if (
            last is not None
            and self._species == last[2]
            and last[0].shape == z.shape
            and np.array_equal(last[0], z)
        ):
            return last[1]
        if z.size and (z.min() < 1 or z.max() > 94):
            raise ValueError('atomic number out of range 1..94')
        uniq = np.flatnonzero(np.bincount(z, minlength=95))
        self.set_species([int(u) for u in uniq])
        lut = np.zeros(95, dtype=np.int32)
        lut[uniq] = np.arange(1, len(uniq) + 1, dtype=np.int32)
        t = np.ascontiguousarray(lut[z])
        self._tcache = (z.copy(), t, self._species)
        return t

    def _exchange_setup(self, comm):
        """Sets up NCCL or the callbacks over comm (collective), returns which."""
        L = self._lib
        if not hasattr(L, 'cudad3_exchange_setup'):
            return 'callbacks (library without cudad3_exchange_setup)'

        def ag(ctx, mine, n, out):
            try:
                b = b''.join(comm.allgather(ctypes.string_at(mine, n)))
                ctypes.memmove(out, b, len(b))
                return 0
            except Exception:
                return 1

        cb = _BAG(ag)
        self._check(L.cudad3_exchange_setup(self.h, cb, None, comm.rank, comm.size))
        return L.cudad3_exchange_info(self.h).decode()

    def compute(self, atoms, eatom=False):
        """ASE results dict of an ASE Atoms (`results`): energy, forces, stress, and
        energies with eatom."""
        return self._compute(atoms, eatom=eatom)

    def _compute(
        self,
        atoms,
        own=None,
        allgather=None,
        eatom=False,
        tag=None,
        rank=0,
        nranks=1,
        allreduce=None,
    ):
        """compute on rank of nranks: own = (begin, end) slice of the atom order,
        allgather(local) -> global per-atom values, allreduce(int64 array) -> its
        sum, tag = unique int per atom. Returns this rank's share of the results."""
        N = len(atoms)
        own = (0, N) if own is None else own
        n_own = own[1] - own[0]
        pos = np.ascontiguousarray(atoms.positions, dtype=np.float64)
        cell3 = np.array(atoms.get_cell(), dtype=np.float64)
        pbc3 = np.array(atoms.get_pbc(), dtype=bool)

        if not pbc3.all():
            pos = pos.copy()
        # Fit the cell along non-periodic axes without changing periodic images.
        for d in range(3):
            if pbc3[d]:
                continue
            f = (pos @ np.linalg.inv(cell3))[:, d]
            lo, hi = f.min(), f.max()
            if lo < 0.01 or hi > 0.99:
                pos = pos - (lo - 0.01) * cell3[d]
                s = max(1.0, hi - lo + 0.02)
                cell3[d] = cell3[d] * s

        x = np.ascontiguousarray(pos.ravel(), dtype=np.float64)
        t = self._types(atoms.get_atomic_numbers())
        cell = np.ascontiguousarray(cell3.ravel(), dtype=np.float64)
        pbc = np.ascontiguousarray(pbc3.astype(np.int32))

        E = ctypes.c_double(0.0)
        F = (
            np.empty((n_own, 3), dtype=np.float64)
            if n_own > 0
            else np.zeros((1, 3), dtype=np.float64)
        )
        V = np.zeros(9, dtype=np.float64)
        Ea = np.zeros(max(n_own, 1), dtype=np.float64) if eatom else None
        cb = _allgather_cb(allgather, N)
        args = [
            self.h,
            N,
            cast(x, ctypes.c_double),
            cast(t, ctypes.c_int),
            cast(cell, ctypes.c_double),
            cast(pbc, ctypes.c_int),
            int(own[0]),
            int(own[1]),
            cast(np.ascontiguousarray(tag, dtype=np.int32), ctypes.c_int)
            if tag is not None
            else None,
        ]
        outs = [
            ctypes.byref(E),
            cast(F, ctypes.c_double),
            cast(V, ctypes.c_double),
            cast(Ea, ctypes.c_double) if eatom else None,
        ]
        if allreduce is None:
            self._check(self._lib.cudad3_compute(*args, cb, None, *outs))
        else:
            ar = _allreduce_cb(allreduce)
            self._check(
                self._lib.cudad3_compute_mpi(
                    *args, int(rank), int(nranks), cb, ar, None, *outs
                )
            )
        return results(
            E.value,
            F[:n_own],
            V,
            atoms.get_cell(),
            atoms.get_pbc(),
            Ea[:n_own] if eatom else None,
        )

    def compute_batch(self, atoms_list):
        """ASE results dicts (`results`), one per structure, from one library call on
        one rank. Structures above 700 atoms take the single-structure path."""
        L = self._lib
        if not hasattr(L, '_batch_ready'):
            L.cudad3_compute_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                _c_i_p,
                _c_d_p,
                _c_i_p,
                _c_d_p,
                _c_i_p,
                _c_d_p,
                _c_d_p,
                _c_d_p,
            ]
            L._batch_ready = True

        B = len(atoms_list)
        nat = np.ascontiguousarray([len(a) for a in atoms_list], dtype=np.int32)
        pos, cells, pbcs = [], [], []
        for atoms in atoms_list:
            p = atoms.positions
            c3 = atoms.cell.array
            pb = atoms.pbc
            if not pb.all():
                p = np.array(p, dtype=np.float64)
                c3 = np.array(c3, dtype=np.float64)
                for d in range(3):
                    if pb[d]:
                        continue
                    f = (p @ np.linalg.inv(c3))[:, d]
                    lo, hi = f.min(), f.max()
                    if lo < 0.01 or hi > 0.99:
                        p = p - (lo - 0.01) * c3[d]
                        c3[d] = c3[d] * max(1.0, hi - lo + 0.02)
            pos.append(p)
            cells.append(c3.ravel())
            pbcs.append(pb.astype(np.int32))

        x = np.ascontiguousarray(np.concatenate(pos).ravel(), dtype=np.float64)
        t = self._types(np.concatenate([a.numbers for a in atoms_list]))
        cell = np.ascontiguousarray(np.concatenate(cells), dtype=np.float64)
        pbc = np.ascontiguousarray(np.concatenate(pbcs), dtype=np.int32)

        E = np.zeros(B, dtype=np.float64)
        F = np.zeros((int(nat.sum()), 3), dtype=np.float64)
        V = np.zeros((B, 9), dtype=np.float64)

        self._check(
            L.cudad3_compute_batch(
                self.h,
                B,
                cast(nat, ctypes.c_int),
                cast(x, ctypes.c_double),
                cast(t, ctypes.c_int),
                cast(cell, ctypes.c_double),
                cast(pbc, ctypes.c_int),
                cast(E, ctypes.c_double),
                cast(F, ctypes.c_double),
                cast(V, ctypes.c_double),
            )
        )

        off = np.concatenate([[0], np.cumsum(nat)])
        return [
            results(E[b], F[off[b] : off[b + 1]], V[b], a.get_cell(), a.get_pbc())
            for b, a in enumerate(atoms_list)
        ]

    def mem_bytes(self):
        """Device memory held by the library's buffers in this process (bytes)."""
        L = self._lib
        if not hasattr(L, '_mem_ready'):
            L.cudad3_mem_bytes.restype = ctypes.c_ulonglong
            L.cudad3_mem_bytes.argtypes = []
            L._mem_ready = True
        return int(L.cudad3_mem_bytes())

    def timings(self):
        ms = np.zeros(8, dtype=np.float64)
        n = self._lib.cudad3_timings(self.h, ms.ctypes.data_as(_c_d_p))
        names = [
            'upload',
            'cn',
            'weights',
            'pair',
            'cngrad',
            'download',
            'grids',
            'graph_hits',
        ]
        return {names[k]: float(ms[k]) for k in range(min(n, len(names)))}

    def __del__(self):
        try:
            if getattr(self, 'h', None):
                self._lib.cudad3_destroy(self.h)
                self.h = None
        except Exception:
            pass


try:
    from ase.calculators.calculator import Calculator, all_changes

    class CudaD3Calculator(Calculator):
        """ASE calculator around CudaD3, with the keyword arguments of CudaD3."""

        implemented_properties = [
            'energy',
            'free_energy',
            'energies',
            'forces',
            'stress',
        ]

        def __init__(
            self,
            functional='pbe',
            damping='damp_bj',
            vdw_cutoff=9000.0,
            cn_cutoff=1600.0,
            cn_func='d3',
            cn_rcut=6.0,
            s9=0.0,
            **kw,
        ):
            super().__init__(**kw)
            self.engine = CudaD3(
                functional, damping, vdw_cutoff, cn_cutoff, cn_func, cn_rcut, s9
            )

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            Calculator.calculate(self, atoms, properties, system_changes)
            self.results = self.engine.compute(
                self.atoms, eatom='energies' in (properties or ())
            )
            self.results['free_energy'] = self.results['energy']
except ImportError:
    CudaD3Calculator = None
