"""Standardized NetCDF4 writer for Eliashberg v0.2 results."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import netCDF4 as nc

from ..config import EliashbergConfig
from ..logging import get_version
from .gstore import GStoreMetadata

if TYPE_CHECKING:
    from ..eliashberg import EliashbergResult


def write_eliashberg_netcdf(
    out_path: str | Path,
    result: EliashbergResult,
    config: EliashbergConfig,
    meta: GStoreMetadata,
) -> Path:
    """Write standardized Eliashberg spectral function and diagnostics to NetCDF4."""
    path = Path(out_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    ic = config.integration
    mode = ic.mode

    with nc.Dataset(path, "w") as ds:
        ds.elipy_version = get_version()
        ds.mode = mode
        ds.e_intmeth = ic.e_intmeth
        ds.ph_intmeth = ic.ph_intmeth
        ds.tetra_backend = ic.tetra_backend if ic.is_tetra else "none"
        ds.normalization = result.normalization
        ds.dos_convention = "per_spin"
        ds.q0_strategy = ic.q0_strategy if ic.is_tetra else "none"
        if ic.e_intmeth == "gaussian_adaptive":
            ds.adaptive_factor = float(ic.adaptive_factor)
            ds.adaptive_min_smear = float(ic.adaptive_min_smear_ha)
        ds.omega_cutoff = float(ic.omega_cutoff)
        ds.source_file = str(meta.path)

        v_ef = ds.createVariable("fermi_energy", "f8", ())
        v_ef.units = "Ha"
        v_ef[...] = result.fermi_energy

        v_dos_ef = ds.createVariable("dos_ef_per_spin", "f8", ())
        v_dos_ef.units = "states / Ha / spin / cell"
        v_dos_ef[...] = result.dos_ef_per_spin

        ds.createDimension("n_omega", int(result.frequency.size))
        v_freq = ds.createVariable("frequency", "f8", ("n_omega",))
        v_freq.units = "Ha"
        v_freq[:] = result.frequency

        a2f_units = "dimensionless" if result.normalization != "none" else "Ha^-1"

        if mode == "fs":
            v_a2f = ds.createVariable("a2f", "f8", ("n_omega",))
            v_a2f.units = a2f_units
            v_a2f[:] = result.a2f

            v_lam = ds.createVariable("lambda_iso", "f8", ())
            v_lam.units = "dimensionless"
            v_lam[...] = 0.0 if result.lambda_iso is None else result.lambda_iso

            v_wlog = ds.createVariable("omega_log", "f8", ())
            v_wlog.units = "Ha"
            v_wlog[...] = 0.0 if result.omega_log is None else result.omega_log

        elif mode == "ew":
            assert result.energy is not None and result.dos_per_spin is not None
            ds.createDimension("n_eps", int(result.energy.size))

            v_e = ds.createVariable("energy", "f8", ("n_eps",))
            v_e.units = "Ha"
            v_e[:] = result.energy

            v_dos = ds.createVariable("dos_per_spin", "f8", ("n_eps",))
            v_dos.units = "states / Ha / spin / cell"
            v_dos[:] = result.dos_per_spin

            v_a2f = ds.createVariable("a2f", "f8", ("n_eps", "n_omega"))
            v_a2f.units = a2f_units
            v_a2f[:, :] = result.a2f

        elif mode == "eew":
            assert (
                result.energy is not None
                and result.energy_pr is not None
                and result.dos_per_spin is not None
            )
            ds.createDimension("n_eps", int(result.energy.size))
            ds.createDimension("n_eps_pr", int(result.energy_pr.size))

            v_e = ds.createVariable("energy", "f8", ("n_eps",))
            v_e.units = "Ha"
            v_e[:] = result.energy

            v_e1 = ds.createVariable("energy_pr", "f8", ("n_eps_pr",))
            v_e1.units = "Ha"
            v_e1[:] = result.energy_pr

            v_dos = ds.createVariable("dos_per_spin", "f8", ("n_eps",))
            v_dos.units = "states / Ha / spin / cell"
            v_dos[:] = result.dos_per_spin

            v_a2f = ds.createVariable("a2f", "f8", ("n_eps", "n_eps_pr", "n_omega"))
            v_a2f.units = a2f_units
            v_a2f[:, :, :] = result.a2f

        else:
            raise ValueError(f"Unsupported mode {mode!r}")

    return path
