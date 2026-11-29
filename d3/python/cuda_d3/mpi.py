"""mpi4py callbacks for the MPI-free libcudad3, and compute_mpi on several ranks."""

import sys
import time

import numpy as np
from mpi4py import MPI


def owner_ranges(N, size):
    """Equal-count contiguous ranges [(begin, end)] of N atoms over size ranks."""
    b = np.linspace(0, N, size + 1).astype(int)
    return [(int(b[r]), int(b[r + 1])) for r in range(size)]


def mpi_allgather_factory(comm, counts):
    """Callback for CudaD3._compute(allgather=...): Allgatherv of the owner values in
    the dtype of each call (float64 CN, float32 or float64 dE/dCN), cb.times records
    the wall time of every call in s."""
    counts = [int(c) for c in counts]

    def cb(local):
        t0 = time.perf_counter()
        local = np.ascontiguousarray(local)
        glob = np.empty(sum(counts), dtype=local.dtype)
        mpit = MPI.DOUBLE if local.dtype == np.float64 else MPI.FLOAT
        comm.Allgatherv([local, mpit], [glob, (counts, None), mpit])
        cb.times.append(time.perf_counter() - t0)
        return glob

    cb.times = []
    return cb


def mpi_allreduce_factory(comm):
    """Callback for CudaD3._compute(allreduce=...): in-place int64 Allreduce sum,
    cb.times and cb.sizes record the wall time (s) and int64 count of every call."""

    def cb(a):
        t0 = time.perf_counter()
        comm.Allreduce(MPI.IN_PLACE, [a, MPI.INT64_T], op=MPI.SUM)
        cb.times.append(time.perf_counter() - t0)
        cb.sizes.append(int(a.size))
        return a

    cb.times = []
    cb.sizes = []
    return cb


def exchange_setup(engine, comm):
    """Sets up and returns engine.exchange on comm (collective, once per comm): NCCL
    when the library has it and every rank its own GPU, else the callbacks."""
    if comm.size == 1:
        return 'one rank'
    if getattr(engine, '_xcomm', None) is not comm:
        engine.exchange = engine._exchange_setup(comm)
        engine._xcomm = comm
    return engine.exchange


def compute_mpi(engine, atoms, comm=MPI.COMM_WORLD, exchange='auto'):
    """(ASE results dict of the whole structure on rank 0 and None elsewhere, info),
    info = own, timings, allgather_s, allreduce_s, allreduce_n, compute_s, exchange.
    exchange 'auto' runs exchange_setup, 'callbacks' keeps an engine never set up on
    the callbacks. A rank whose call fails ends the job (comm.Abort), as LAMMPS's
    error->one does: the other ranks would wait in the call's next collective."""
    xinfo = (
        exchange_setup(engine, comm)
        if exchange == 'auto'
        else getattr(engine, 'exchange', 'callbacks (no cudad3_exchange_setup)')
    )
    N = len(atoms)
    ranges = owner_ranges(N, comm.size)
    own = ranges[comm.rank]
    cb = mpi_allgather_factory(comm, [e - b for b, e in ranges])
    ar = mpi_allreduce_factory(comm)
    comm.Barrier()
    t0 = time.perf_counter()
    try:
        part = engine._compute(
            atoms,
            own=own,
            allgather=cb,
            rank=comm.rank,
            nranks=comm.size,
            allreduce=ar,
        )
    except Exception as e:
        print(f'cuda-d3 rank {comm.rank}: {e}', file=sys.stderr, flush=True)
        comm.Abort(1)
    compute_s = time.perf_counter() - t0
    info = {
        'own': own,
        'timings': engine.timings(),
        'allgather_s': list(cb.times),
        'allreduce_s': list(ar.times),
        'allreduce_n': list(ar.sizes),
        'compute_s': compute_s,
        'exchange': xinfo,
    }
    energy = comm.reduce(part['energy'], op=MPI.SUM, root=0)
    stress = comm.reduce(part['stress'], op=MPI.SUM, root=0)
    forces = comm.gather(part['forces'], root=0)
    if comm.rank != 0:
        return None, info
    return {
        'energy': energy,
        'forces': np.concatenate(forces),
        'stress': stress,
    }, info
