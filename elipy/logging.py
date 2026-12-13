"""Rank-0 progress and configuration logging helpers."""

from __future__ import annotations

from datetime import datetime, timedelta
from importlib import metadata
from pathlib import Path

from .config import EliashbergConfig, GridConfig
from .mpi import MPIContext


def get_version() -> str:
    """Return installed elipy version, falling back gracefully when run from source."""
    try:
        return metadata.version("elipy")
    except metadata.PackageNotFoundError:
        return "unknown (not installed)"


def log_header(mpi: MPIContext) -> None:
    if not mpi.is_master:
        return
    print(
        f"\nelipy v{get_version()} -- post-processing tool for ABINIT EPH\n"
        f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        flush=True,
    )


def log_mpi_and_data(
    mpi: MPIContext,
    gstore_path: Path,
    nk: int,
    nq: int,
    nbranch: int,
    nb_k: int,
    nb_kq: int,
) -> None:
    if not mpi.is_master:
        return
    print(
        f"\nInput GSTORE file: {gstore_path}\n"
        f"Dimensions: nk={nk}, nq={nq}, nbranch={nbranch}, nb_k={nb_k}, nb_kq={nb_kq}\n"
        f"MPI ranks: {mpi.size} (round-robin q-point parallelization)",
        flush=True,
    )


def _format_grid(name: str, grid: GridConfig) -> str:
    smear_str = f"{grid.smear_ha:.3e} Ha" if grid.smear_ha is not None else "none"
    return (
        f"  {name}:\n"
        f"    window    [{grid.emin_ha:.3e}, {grid.emax_ha:.3e}] Ha\n"
        f"    smear     {smear_str}\n"
        f"    npoints   {grid.npoints}"
    )


def log_config(mpi: MPIContext, config: EliashbergConfig, phgrid: GridConfig) -> None:
    if not mpi.is_master:
        return
    ic = config.integration
    lines = [
        "-" * 72,
        "Calculation parameters (internal atomic units: Hartree)",
        f"  mode           {ic.mode}",
        f"  e_intmeth      {ic.e_intmeth}"
        + (f" (backend={ic.tetra_backend})" if ic.is_tetra else ""),
        f"  ph_intmeth     {ic.ph_intmeth}",
        f"  normalization  {ic.effective_normalization} (per-spin DOS)",
    ]
    if ic.is_tetra:
        lines.append(f"  q0_strategy    {ic.q0_strategy}")
    if ic.e_intmeth == "gaussian_adaptive":
        lines.append(
            f"  adaptive       factor={ic.adaptive_factor:g}, "
            f"min_smear={ic.adaptive_min_smear_ha:.3e} Ha"
        )
    if config.egrid is not None:
        lines.append(_format_grid("e_grid", config.egrid))
    if config.effective_e1grid is not None:
        lines.append(_format_grid("e1_grid", config.effective_e1grid))
    lines.append(_format_grid("ph_grid", phgrid))
    lines.append("-" * 72)
    print("\n".join(lines), flush=True)


def log_complete(mpi: MPIContext, out_file: Path | None, elapsed: float) -> None:
    if not mpi.is_master:
        return
    if out_file is not None:
        print(f"Wrote NetCDF4 output to: {out_file}", flush=True)
    print(f"Calculation completed in {timedelta(seconds=elapsed)}", flush=True)
