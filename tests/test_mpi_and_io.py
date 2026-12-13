"""Tests for MPI round-robin invariance, size > nq, chunked I/O, and NetCDF4 output."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest

from elipy import Eliashberg, EliashbergConfig, GridConfig, IntegrationConfig, IOConfig
from elipy.mpi import MPIContext


def test_chunk_size_and_serial_netcdf_roundtrip(small_gstore_path: Path, tmp_path: Path) -> None:
    cfg_1 = EliashbergConfig(
        integration=IntegrationConfig(mode="ew", e_intmeth="tetra_opt", normalization="eps"),
        egrid=GridConfig(-0.15, 0.15, 11, unit="Ha"),
        phgrid=GridConfig(0.0, 0.002, 25, unit="Ha", smear=5e-5),
        io=IOConfig(q_chunk_size=1),
    )
    cfg_100 = EliashbergConfig(
        integration=IntegrationConfig(mode="ew", e_intmeth="tetra_opt", normalization="eps"),
        egrid=GridConfig(-0.15, 0.15, 11, unit="Ha"),
        phgrid=GridConfig(0.0, 0.002, 25, unit="Ha", smear=5e-5),
        io=IOConfig(q_chunk_size=100),
    )
    out_nc = tmp_path / "out_ew.nc"
    res_1 = Eliashberg(small_gstore_path, config=cfg_1, out_file=out_nc).compute()
    res_100 = Eliashberg(small_gstore_path, config=cfg_100).compute()
    assert res_1 is not None and res_100 is not None
    assert np.allclose(res_1.a2f, res_100.a2f, rtol=1e-13, atol=1e-14)

    with nc.Dataset(out_nc, "r") as ds:
        assert ds.mode == "ew"
        assert ds.dos_convention == "per_spin"
        assert ds.normalization == "eps"
        assert np.allclose(ds.variables["a2f"][:], res_1.a2f)
        assert np.allclose(ds.variables["dos_per_spin"][:], res_1.dos_per_spin)
        assert np.isclose(float(ds.variables["dos_ef_per_spin"][...]), res_1.dos_ef_per_spin)


def test_numba_threads_invariance(small_gstore_path: Path) -> None:
    egrid = GridConfig(-0.1, 0.1, 7, unit="Ha")
    phgrid = GridConfig(0.0, 0.002, 15, unit="Ha", smear=5e-5)

    res_seq = Eliashberg(
        small_gstore_path,
        config=EliashbergConfig(
            integration=IntegrationConfig(mode="eew", e_intmeth="tetra_opt", num_threads=1),
            egrid=egrid,
            phgrid=phgrid,
        ),
    ).compute()
    res_par = Eliashberg(
        small_gstore_path,
        config=EliashbergConfig(
            integration=IntegrationConfig(mode="eew", e_intmeth="tetra_opt", num_threads=2),
            egrid=egrid,
            phgrid=phgrid,
        ),
    ).compute()
    assert res_seq is not None and res_par is not None
    assert np.allclose(res_seq.a2f, res_par.a2f, rtol=1e-12, atol=1e-13)


def test_num_threads_above_numba_limit_is_clamped(small_gstore_path: Path) -> None:
    import numba

    cfg = EliashbergConfig(
        integration=IntegrationConfig(
            mode="fs", num_threads=int(numba.config.NUMBA_NUM_THREADS) + 7
        ),
        phgrid=GridConfig(0.0, 0.002, 15, unit="Ha", smear=5e-5),
    )
    with pytest.warns(RuntimeWarning, match="exceeds"):
        res = Eliashberg(small_gstore_path, config=cfg).compute()
    ref = Eliashberg(
        small_gstore_path,
        config=EliashbergConfig(
            integration=IntegrationConfig(mode="fs"),
            phgrid=GridConfig(0.0, 0.002, 15, unit="Ha", smear=5e-5),
        ),
    ).compute()
    assert res is not None and ref is not None
    assert np.allclose(res.a2f, ref.a2f, rtol=1e-12, atol=1e-13)


def test_serial_exceptions_propagate(tmp_path: Path) -> None:
    # The MPI abort guard must stay inactive in serial runs so errors reach the caller.
    with pytest.raises(FileNotFoundError):
        Eliashberg(tmp_path / "missing_GSTORE.nc").compute()


def test_mpi_rank_failure_aborts_instead_of_hanging(
    small_gstore_path: Path, tmp_path: Path
) -> None:
    mpiexec = shutil.which("mpiexec")
    if mpiexec is None:
        pytest.skip("mpiexec not found on PATH")
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        pytest.skip("mpi4py not installed")

    script = tmp_path / "run_fail.py"
    script.write_text(
        f"""
import elipy.io.gstore as gstore
from elipy import Eliashberg, EliashbergConfig, GridConfig
from elipy.mpi import MPIContext

_orig = gstore.GStoreReader.iter_q_chunks

def _failing(self, q_indices, chunk_size=4):
    if MPIContext().rank == 1:
        raise OSError("simulated read failure on rank 1")
    yield from _orig(self, q_indices, chunk_size)

gstore.GStoreReader.iter_q_chunks = _failing
cfg = EliashbergConfig(phgrid=GridConfig(0.0, 0.002, 10, unit="Ha", smear=5e-5))
Eliashberg({str(small_gstore_path)!r}, config=cfg).compute()
""".strip(),
        encoding="utf-8",
    )
    try:
        proc = subprocess.run(
            [mpiexec, "-n", "2", sys.executable, str(script)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("MPI job hung after a single-rank exception instead of aborting")
    assert proc.returncode != 0
    assert "simulated read failure on rank 1" in proc.stderr


def test_mpi_split_round_robin_size_gt_nq() -> None:
    class MockComm:
        def __init__(self, rank: int, size: int) -> None:
            self._rank = rank
            self._size = size

        def Get_rank(self) -> int:
            return self._rank

        def Get_size(self) -> int:
            return self._size

    nq = 8
    assigned = []
    for r in range(10):
        ctx = MPIContext(comm=MockComm(r, 10))
        idx = ctx.split_round_robin(nq)
        if r < 8:
            assert idx.tolist() == [r]
        else:
            assert idx.size == 0
        assigned.extend(idx.tolist())
    assert sorted(assigned) == list(range(nq))


@pytest.mark.parametrize("e_intmeth", ["gaussian", "tetra_opt"])
@pytest.mark.parametrize("mode", ["fs", "ew", "eew"])
def test_mpi_subprocess_invariance(
    small_gstore_path: Path, tmp_path: Path, e_intmeth: str, mode: str
) -> None:
    mpiexec = shutil.which("mpiexec")
    if mpiexec is None:
        pytest.skip("mpiexec not found on PATH")
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        pytest.skip("mpi4py not installed")

    egrid = GridConfig(-0.15, 0.15, 9, unit="Ha", smear=0.015) if mode in ("ew", "eew") else None
    cfg = EliashbergConfig(
        integration=IntegrationConfig(
            mode=mode,  # type: ignore[arg-type]
            e_intmeth=e_intmeth,  # type: ignore[arg-type]
            fs_smear=0.015 if (mode == "fs" and e_intmeth == "gaussian") else None,
        ),
        egrid=egrid,
        phgrid=GridConfig(0.0, 0.002, 20, unit="Ha", smear=5e-5),
        io=IOConfig(q_chunk_size=3),
    )
    serial_res = Eliashberg(small_gstore_path, config=cfg).compute()
    assert serial_res is not None

    script = tmp_path / "run_mpi.py"
    out_nc = tmp_path / "mpi_out.nc"
    params = json.dumps(
        {
            "gstore": str(small_gstore_path),
            "out": str(out_nc),
            "mode": mode,
            "e_intmeth": e_intmeth,
        }
    )
    script.write_text(
        f"""
import json
from elipy import Eliashberg, EliashbergConfig, GridConfig, IntegrationConfig, IOConfig

p = json.loads({params!r})
egrid = GridConfig(-0.15, 0.15, 9, unit="Ha", smear=0.015) if p["mode"] in ("ew", "eew") else None
cfg = EliashbergConfig(
    integration=IntegrationConfig(
        mode=p["mode"],
        e_intmeth=p["e_intmeth"],
        fs_smear=0.015 if (p["mode"] == "fs" and p["e_intmeth"] == "gaussian") else None,
    ),
    egrid=egrid,
    phgrid=GridConfig(0.0, 0.002, 20, unit="Ha", smear=5e-5),
    io=IOConfig(q_chunk_size=3),
)
Eliashberg(p["gstore"], config=cfg, out_file=p["out"]).compute()
""".strip(),
        encoding="utf-8",
    )

    for nprocs in (1, 2, 4):
        proc = subprocess.run(
            [mpiexec, "-n", str(nprocs), sys.executable, str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"mpiexec -n {nprocs} failed:\n{proc.stderr}\n{proc.stdout}"
        with nc.Dataset(out_nc, "r") as ds:
            got_a2f = np.asarray(ds.variables["a2f"][:], dtype=np.float64)
            assert np.allclose(got_a2f, serial_res.a2f, rtol=1e-12, atol=1e-13)
            if mode == "fs":
                assert np.isclose(
                    float(ds.variables["lambda_iso"][...]),
                    serial_res.lambda_iso,  # type: ignore[arg-type]
                    rtol=1e-12,
                )
