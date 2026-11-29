"""DFT-D4 (BJ, EEQ, and ATM) on one GPU or across MPI ranks."""

import ctypes
import os

import numpy as np

_SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libcudad4.so')
_d = ctypes.POINTER(ctypes.c_double)
_i = ctypes.POINTER(ctypes.c_int)
_AG = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, _d, ctypes.c_int, _d)
_AR = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong), ctypes.c_int
)
_BAG = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
)


def _p(a, tp):
    return None if a is None else a.ctypes.data_as(ctypes.POINTER(tp))


def _batch_charges(charges, count):
    if charges is None:
        return None
    array = np.ascontiguousarray(charges, dtype=np.float64)
    if array.size != count:
        raise ValueError('charges must contain one value per structure')
    return array


def _load():
    return ctypes.CDLL(os.environ.get('CUDAD4_SO') or _SO)


def functionals():
    """List the supported functional names in sorted order."""
    L = _load()
    L.cudad4_functionals.restype = ctypes.c_char_p
    return sorted(L.cudad4_functionals().decode().split(', '))


def _callbacks(N, own, nranks, allgather, allreduce):
    """C callbacks of one rank around allgather and allreduce, null for one rank."""
    if nranks == 1:
        return _AG(0), _AR(0)

    def _ag(ctx, loc, w, glob):
        try:
            n = (own[1] - own[0]) * w
            local = (
                np.ctypeslib.as_array(loc, shape=(n,)).copy() if n else np.zeros(0)
            )
            np.ctypeslib.as_array(glob, shape=(N * w,))[:] = np.asarray(
                allgather(local.reshape(-1, w)), dtype=np.float64
            ).ravel()
            return 0
        except Exception as e:  # noqa: BLE001
            print('cuda-d4 allgather callback failed:', e, flush=True)
            return 1

    def _ar(ctx, buf, n):
        try:
            a = np.ctypeslib.as_array(buf, shape=(n,))
            a[:] = allreduce(a.copy())
            return 0
        except Exception as e:  # noqa: BLE001
            print('cuda-d4 allreduce callback failed:', e, flush=True)
            return 1

    return _AG(_ag), _AR(_ar)


class CudaD4:
    """DFT-D4 with dftd4 4.3.0 parameters and case-insensitive functional names.

    Use ewald='dftd4' to select the reference's truncated Ewald sum.
    Cutoffs are in Bohr and cannot exceed their defaults.
    """

    def __init__(
        self,
        functional='pbe',
        ewald='converged',
        disp2_cutoff=60.0,
        disp3_cutoff=40.0,
        cn_cutoff=30.0,
        eeq_cn_cutoff=25.0,
    ):
        self._lib = L = _load()
        L.cudad4_create.restype = ctypes.c_void_p
        L.cudad4_create.argtypes = [ctypes.c_char_p]
        L.cudad4_destroy.argtypes = [ctypes.c_void_p]
        L.cudad4_last_error.restype = ctypes.c_char_p
        L.cudad4_last_error.argtypes = [ctypes.c_void_p]
        L.cudad4_set_option.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        if hasattr(L, 'cudad4_set_test_option'):
            L.cudad4_set_test_option.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
        L.cudad4_compute_mpi.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            _i,
            _d,
            _d,
            _i,
            _i,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            _AG,
            _AR,
            ctypes.c_void_p,
            _d,
            _d,
            _d,
            _d,
        ]
        L.cudad4_stats.argtypes = [ctypes.c_void_p, _i, _i, _d]
        L.cudad4_work.argtypes = [ctypes.c_void_p, _d]
        if hasattr(L, 'cudad4_lists'):
            L.cudad4_lists.argtypes = [ctypes.c_void_p, _d]
        if hasattr(L, 'cudad4_exchange_setup'):
            L.cudad4_exchange_setup.argtypes = [
                ctypes.c_void_p,
                _BAG,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
            ]
            L.cudad4_exchange_info.argtypes = [ctypes.c_void_p]
            L.cudad4_exchange_info.restype = ctypes.c_char_p
        if hasattr(L, 'cudad4_compute_batch'):
            L.cudad4_compute_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                _i,
                _i,
                _d,
                _d,
                _i,
                _d,
                _d,
                _d,
                _d,
                _d,
            ]

        self.h = L.cudad4_create(functional.encode())
        if not self.h:
            raise RuntimeError(
                f'cudad4_create({functional!r}) failed: an unknown functional '
                '(cuda_d4.functionals() lists the names) '
                'or no CUDA device'
            )
        self._set_option('ewald', ewald)
        for k, v, d in (
            ('disp2_cutoff', disp2_cutoff, 60.0),
            ('disp3_cutoff', disp3_cutoff, 40.0),
            ('cn_cutoff', cn_cutoff, 30.0),
            ('eeq_cn_cutoff', eeq_cn_cutoff, 25.0),
        ):
            if float(v) != d:
                self._set_option(k, repr(float(v)))

    def __del__(self):
        if getattr(self, 'h', None):
            self._lib.cudad4_destroy(self.h)
            self.h = None

    def _check(self, rc):
        if rc != 0:
            raise RuntimeError(self._lib.cudad4_last_error(self.h).decode())

    def _set_option(self, key, value):
        """Set an option accepted by cudad4_set_option."""
        self._check(
            self._lib.cudad4_set_option(
                self.h, str(key).encode(), str(value).encode()
            )
        )

    def _set_test(self, key, value):
        """Set a native testing option."""
        f = getattr(self._lib, 'cudad4_set_test_option', self._lib.cudad4_set_option)
        self._check(f(self.h, str(key).encode(), str(value).encode()))

    def _exchange_setup(self, comm):
        """Collective: NCCL or callback exchanges over the mpi4py comm."""

        def ag(ctx, mine, n, out):
            try:
                b = b''.join(comm.allgather(ctypes.string_at(mine, n)))
                ctypes.memmove(out, b, len(b))
                return 0
            except Exception:
                return 1

        self._check(
            self._lib.cudad4_exchange_setup(
                self.h, _BAG(ag), None, comm.rank, comm.size
            )
        )
        return self._lib.cudad4_exchange_info(self.h).decode()

    def stats(self):
        """Return charge iterations, adjoint iterations, and unique ATM triangles."""
        a, b, t = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_double(0)
        self._lib.cudad4_stats(
            self.h, ctypes.byref(a), ctypes.byref(b), ctypes.byref(t)
        )
        return a.value, b.value, t.value

    def work(self):
        """Work counts of the last call (src/cudad4.h, cudad4_work)."""
        w = np.zeros(8)
        self._lib.cudad4_work(self.h, _p(w, ctypes.c_double))
        return dict(
            zip(
                (
                    'cand30',
                    'cand60',
                    'atm_triplets',
                    'eeq_gmres',
                    'sai_row_max',
                    'eeq_app_fp64',
                    'eeq_app_fp32',
                    'precond_builds',
                ),
                w.tolist(),
            )
        )

    def lists(self):
        """Return list and preconditioner build statistics since engine creation."""
        w = np.zeros(12)
        self._lib.cudad4_lists(self.h, _p(w, ctypes.c_double))
        return dict(
            zip(
                (
                    'cp_builds',
                    'cp_swaps',
                    'cp_build_ms',
                    'cp_last',
                    'atm2_builds',
                    'atm2_swaps',
                    'atm2_build_ms',
                    'cp_disp',
                    'sai_builds',
                    'sai_build_ms',
                    'sai_fp64_columns',
                    'repeats',
                ),
                w.tolist(),
            )
        )

    def compute(self, atoms, charge=0.0):
        """Return energy, forces, virial, Voigt stress, and EEQ charges for atoms.

        Pass the total charge in e. Stress is NaN for molecules.
        """
        return self._compute(atoms, charge)

    def _compute(
        self,
        atoms,
        charge=0.0,
        own=None,
        rank=0,
        nranks=1,
        allgather=None,
        allreduce=None,
        tags=None,
    ):
        """compute of one rank: forces of the owner rows own = (begin, end) only."""
        self._set_option('charge', charge)
        N = len(atoms)
        own = (0, N) if own is None else own
        ag, ar = _callbacks(N, own, nranks, allgather, allreduce)

        Z = np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int32)
        x = np.ascontiguousarray(atoms.positions, dtype=np.float64)
        cell = np.ascontiguousarray(np.array(atoms.get_cell()), dtype=np.float64)
        pbc = np.ascontiguousarray(np.array(atoms.get_pbc(), dtype=np.int32))
        tg = None if tags is None else np.ascontiguousarray(tags, dtype=np.int32)
        if tg is not None and tg.shape != (N,):
            raise ValueError('tags must contain one tag per position')

        E = ctypes.c_double(0.0)
        F = np.zeros((max(own[1] - own[0], 1), 3))
        V = np.zeros(9)
        q = np.zeros(N)

        self._check(
            self._lib.cudad4_compute_mpi(
                self.h,
                N,
                _p(Z, ctypes.c_int),
                _p(x, ctypes.c_double),
                _p(cell, ctypes.c_double),
                _p(pbc, ctypes.c_int),
                _p(tg, ctypes.c_int),
                rank,
                nranks,
                own[0],
                own[1],
                ag,
                ar,
                None,
                ctypes.byref(E),
                _p(F, ctypes.c_double),
                _p(V, ctypes.c_double),
                _p(q, ctypes.c_double),
            )
        )

        v = V.reshape(3, 3)
        stress = np.full(6, np.nan)
        if pbc.all():
            vol = abs(np.linalg.det(cell))
            stress = (
                -np.array([v[0, 0], v[1, 1], v[2, 2], v[1, 2], v[0, 2], v[0, 1]])
                / vol
            )
        return {
            'energy': E.value,
            'forces': F[: own[1] - own[0]],
            'virial': v,
            'stress': stress,
            'charges': q,
        }

    def compute_batch(self, atoms_list, charges=None):
        """Return one result per structure in input order.

        Pass one total charge in e per structure, or omit charges for neutral
        structures. Entries above 128 atoms or 8 species run individually.
        """
        L = self._lib
        B = len(atoms_list)
        chg = _batch_charges(charges, B)
        self._set_option('charge', 0.0)
        if B == 0:
            return []

        nat = np.ascontiguousarray([len(a) for a in atoms_list], dtype=np.int32)
        Z = np.ascontiguousarray(
            np.concatenate([a.get_atomic_numbers() for a in atoms_list]),
            dtype=np.int32,
        )
        x = np.ascontiguousarray(
            np.concatenate([a.positions for a in atoms_list]), dtype=np.float64
        )
        cell = np.ascontiguousarray(
            [np.array(a.get_cell()) for a in atoms_list], dtype=np.float64
        )
        pbc = np.ascontiguousarray([a.get_pbc() for a in atoms_list], dtype=np.int32)

        E = np.zeros(B)
        F = np.zeros((max(int(nat.sum()), 1), 3))
        V = np.zeros((B, 9))
        q = np.zeros(max(int(nat.sum()), 1))

        self._check(
            L.cudad4_compute_batch(
                self.h,
                B,
                _p(nat, ctypes.c_int),
                _p(Z, ctypes.c_int),
                _p(x, ctypes.c_double),
                _p(cell, ctypes.c_double),
                _p(pbc, ctypes.c_int),
                _p(chg, ctypes.c_double),
                _p(E, ctypes.c_double),
                _p(F, ctypes.c_double),
                _p(V, ctypes.c_double),
                _p(q, ctypes.c_double),
            )
        )

        off = np.concatenate([[0], np.cumsum(nat)])
        out = []
        for b, _ in enumerate(atoms_list):
            v = V[b].reshape(3, 3)
            stress = np.full(6, np.nan)
            if pbc[b].all():
                stress = -np.array(
                    [v[0, 0], v[1, 1], v[2, 2], v[1, 2], v[0, 2], v[0, 1]]
                ) / abs(np.linalg.det(cell[b]))
            out.append(
                {
                    'energy': E[b],
                    'forces': F[off[b] : off[b + 1]],
                    'virial': v,
                    'stress': stress,
                    'charges': q[off[b] : off[b + 1]],
                }
            )
        return out


try:
    from ase.calculators.calculator import Calculator, all_changes

    class CudaD4Calculator(Calculator):
        """ASE calculator for CudaD4. Charge defaults to the sum of initial charges."""

        implemented_properties = ['energy', 'free_energy', 'forces', 'stress', 'charges']
        default_parameters = {'charge': None}
        discard_results_on_any_change = True

        def __init__(self, functional='pbe', **kwargs):
            self._engine = None
            super().__init__(functional=functional, **kwargs)

        def set(self, **kwargs):
            changed = super().set(**kwargs)
            if changed.keys() - {'charge'}:
                self._engine = None
            return changed

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if self._engine is None:
                options = self.parameters.copy()
                options.pop('charge')
                self._engine = CudaD4(**options)

            charge = self.parameters.charge
            if charge is None:
                charge = self.atoms.get_initial_charges().sum()
            self.results = self._engine.compute(self.atoms, charge=float(charge))
            self.results['free_energy'] = self.results['energy']

except ImportError:
    CudaD4Calculator = None
