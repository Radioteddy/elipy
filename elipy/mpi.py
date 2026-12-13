"""Clean MPI context wrapper with optional mpi4py support and serial fallback."""

from __future__ import annotations

import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

try:
    from mpi4py import MPI as _MPI
except ImportError:
    _MPI = None


class SerialComm:
    """Minimal communicator stub used when mpi4py is unavailable or serial mode is forced."""

    def Get_size(self) -> int:
        return 1

    def Get_rank(self) -> int:
        return 0

    def Barrier(self) -> None:
        return None

    def bcast(self, obj: Any, root: int = 0) -> Any:
        return obj


class MPIContext:
    """Injectable MPI runtime wrapper without import-time global side effects."""

    def __init__(self, comm: Any | None = None) -> None:
        if comm is None:
            if _MPI is not None:
                self.comm = _MPI.COMM_WORLD
                self.is_mpi = True
            else:
                self.comm = SerialComm()
                self.is_mpi = False
        else:
            self.comm = comm
            self.is_mpi = _MPI is not None and not isinstance(comm, SerialComm)

        self.size: int = int(self.comm.Get_size())
        self.rank: int = int(self.comm.Get_rank())
        self.is_master: bool = self.rank == 0

    @classmethod
    def serial(cls) -> MPIContext:
        """Create an explicitly single-rank serial context."""
        return cls(comm=SerialComm())

    def barrier(self) -> None:
        if self.size > 1:
            self.comm.Barrier()

    @contextmanager
    def abort_on_error(self) -> Iterator[None]:
        """Abort every rank when this rank raises, so its peers cannot hang in a collective.

        Only active for real multi-rank communicators. In serial runs (including pytest)
        exceptions propagate normally.
        """
        if self.size == 1 or not self.is_mpi or not hasattr(self.comm, "Abort"):
            yield
            return
        try:
            yield
        except Exception:
            sys.stderr.write(f"elipy: unhandled exception on MPI rank {self.rank}; aborting.\n")
            traceback.print_exc()
            sys.stderr.flush()
            self.comm.Abort(1)
            raise

    def split_round_robin(self, total: int) -> np.ndarray:
        """Return 0-based indices assigned to this rank via round-robin partitioning."""
        if total < 0:
            raise ValueError(f"total must be >= 0, got {total}")
        return np.arange(self.rank, total, self.size, dtype=np.int64)

    def reduce_sum_inplace(self, arr: np.ndarray, root: int = 0) -> np.ndarray | None:
        """Sum a float64 array onto root in place (avoiding duplicate root buffers)."""
        buf = np.ascontiguousarray(arr, dtype=np.float64)
        if self.size == 1:
            return buf if self.rank == root else None

        if _MPI is None or not hasattr(self.comm, "Reduce"):
            raise RuntimeError("MPI communicator with Reduce is required when size > 1")

        if self.rank == root:
            self.comm.Reduce(_MPI.IN_PLACE, [buf, _MPI.DOUBLE], op=_MPI.SUM, root=root)
            return buf

        self.comm.Reduce([buf, _MPI.DOUBLE], None, op=_MPI.SUM, root=root)
        return None

    def reduce_scalar_sum(self, value: float, root: int = 0) -> float:
        """Sum a scalar float64 value across ranks onto root."""
        if self.size == 1:
            return float(value)

        if _MPI is None or not hasattr(self.comm, "Reduce"):
            raise RuntimeError("MPI communicator with Reduce is required when size > 1")

        sendbuf = np.array([value], dtype=np.float64)
        if self.rank == root:
            self.comm.Reduce(_MPI.IN_PLACE, [sendbuf, _MPI.DOUBLE], op=_MPI.SUM, root=root)
            return float(sendbuf[0])

        self.comm.Reduce([sendbuf, _MPI.DOUBLE], None, op=_MPI.SUM, root=root)
        return 0.0
