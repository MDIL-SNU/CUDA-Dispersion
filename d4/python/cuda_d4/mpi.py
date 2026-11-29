"""MPI collectives and NCCL setup for the D4 Python interface."""

import numpy as np
from mpi4py import MPI


def owner_ranges(N, size):
    """Split N atoms into contiguous ranges as in the LAMMPS pair style."""
    return [(N * r // size, N * (r + 1) // size) for r in range(size)]


def compute_mpi(engine, atoms, comm=MPI.COMM_WORLD, charge=0.0):
    """Compute D4 for an ASE structure and return the full result on every rank.

    Supply the same atoms and total charge in e on each rank. The selected
    transport is available as engine.exchange for multi-rank calls.
    """
    N = len(atoms)
    ranges = owner_ranges(N, comm.size)
    if comm.size > 1 and getattr(engine, '_xcomm', None) is not comm:
        engine.exchange = engine._exchange_setup(comm)
        engine._xcomm = comm

    def allgather(local):
        w = local.shape[1]
        out = np.empty(N * w)
        comm.Allgatherv(
            [np.ascontiguousarray(local, dtype=np.float64).ravel(), MPI.DOUBLE],
            [out, ([(e - b) * w for b, e in ranges], None), MPI.DOUBLE],
        )
        return out

    def allreduce(a):
        out = np.empty_like(a)
        comm.Allreduce([a, MPI.INT64_T], [out, MPI.INT64_T], op=MPI.SUM)
        return out

    r = engine._compute(
        atoms,
        charge,
        own=ranges[comm.rank],
        rank=comm.rank,
        nranks=comm.size,
        allgather=allgather,
        allreduce=allreduce,
    )
    r['forces'] = allgather(r['forces']).reshape(N, 3)
    return r
