"""Main v0.2 Eliashberg spectral function calculator and result container."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .bz.mesh import BZMesh
from .config import EliashbergConfig, GridConfig
from .constants import PH_DELTA, UNIT_TO_HA
from .integration.adaptive import adaptive_sigma
from .integration.gaussian import (
    GaussianWeights,
    compute_dos_gaussian,
    compute_phonon_weights_gaussian,
    integrate_q_chunk_gaussian,
)
from .integration.tetra_libtetrabz import integrate_q_chunk_libtetrabz
from .integration.tetra_numba import (
    compute_dos_tetra,
    compute_single_delta_weights,
    integrate_q_chunk_tetra_numba,
    level_eigenvalues,
)
from .io.gstore import GStoreMetadata, GStoreReader
from .io.output import write_eliashberg_netcdf
from .logging import log_complete, log_config, log_header, log_mpi_and_data
from .mpi import MPIContext


@dataclass(frozen=True)
class EliashbergResult:
    """Computed Eliashberg spectral function and diagnostic quantities (in Hartree)."""

    mode: str
    a2f: np.ndarray
    frequency: np.ndarray
    energy: np.ndarray | None
    energy_pr: np.ndarray | None
    fermi_energy: float
    dos_per_spin: np.ndarray | None
    dos_ef_per_spin: float
    lambda_iso: float | None
    omega_log: float | None
    normalization: str


def _resolve_phgrid(config: EliashbergConfig, ph_eigvals: np.ndarray) -> GridConfig:
    if config.phgrid is not None:
        return config.phgrid.to_ha()
    phmin_raw = float(np.min(ph_eigvals))
    phmin = 0.0 if phmin_raw >= 0.0 else phmin_raw - PH_DELTA
    phmax = float(np.max(ph_eigvals)) + PH_DELTA
    return GridConfig(
        emin=phmin,
        emax=phmax,
        npoints=config.ph_npoints,
        unit="Ha",
        smear=config.ph_smear * UNIT_TO_HA[config.ph_unit],
    )


class Eliashberg:
    """Calculate Fermi-surface or energy-resolved Eliashberg spectral function a2F."""

    def __init__(
        self,
        gstore_file: str | Path,
        config: EliashbergConfig | None = None,
        out_file: str | Path | None = None,
        comm: Any | None = None,
    ) -> None:
        self.gstore_file = Path(gstore_file)
        self.config = config if config is not None else EliashbergConfig()
        self.out_file = Path(out_file) if out_file is not None else None
        self.mpi = MPIContext(comm=comm)

    def compute(self) -> EliashbergResult | None:
        """Execute the calculation across MPI ranks.

        With more than one rank, an exception on any rank aborts the whole job
        (``MPI_Abort``) instead of leaving the other ranks blocked in the final reduction.

        Returns
        -------
        EliashbergResult or None
            Populated result on rank 0; ``None`` on non-root ranks.
        """
        with self.mpi.abort_on_error():
            return self._compute()

    def _compute(self) -> EliashbergResult | None:
        t0 = perf_counter()
        cfg = self.config
        ic = cfg.integration
        mode = ic.mode

        log_header(self.mpi)

        reader = GStoreReader(self.gstore_file)
        meta: GStoreMetadata = reader.meta
        log_mpi_and_data(
            self.mpi, meta.path, meta.nk, meta.nq, meta.nbranch, meta.nb_k, meta.nb_kq
        )

        mesh = BZMesh.from_gstore(
            meta.kbz, meta.qbz, meta.bvec, meta.kptrlatt, meta.shiftk
        )
        phgrid = _resolve_phgrid(cfg, meta.ph_eigvals)
        ph_freq = phgrid.grid

        egrid_ha = cfg.egrid.to_ha() if cfg.egrid is not None else None
        e1grid_ha = cfg.effective_e1grid.to_ha() if cfg.effective_e1grid is not None else None
        e_arr = egrid_ha.grid if egrid_ha is not None else None
        e1_arr = e1grid_ha.grid if e1grid_ha is not None else None

        log_config(self.mpi, cfg, phgrid)

        is_gaussian = ic.e_intmeth in ("gaussian", "gaussian_adaptive")

        # Per-state adaptive widths from finite differences on the regular k-mesh
        sig_full = sig_k = sig_kq = None
        if ic.e_intmeth == "gaussian_adaptive":
            if not mesh.is_regular_tetra_kmesh or mesh.ngk is None:
                raise ValueError(
                    "e_intmeth='gaussian_adaptive' requires a diagonal kptrlatt with nshiftk == 1"
                )
            assert mesh.k_grid_to_gstore is not None

            def _adaptive(eig: np.ndarray) -> np.ndarray:
                return adaptive_sigma(
                    eig,
                    mesh.ngk,
                    mesh.k_grid_to_gstore,
                    factor=ic.adaptive_factor,
                    min_smear=ic.adaptive_min_smear_ha,
                )

            sig_full = _adaptive(meta.e_eigvals_full)
            sig_k = _adaptive(meta.e_eigvals_k)
            sig_kq = _adaptive(meta.e_eigvals_kq)

        # 1. Precompute per-spin electron DOS N_spin(E_F) and N_spin(e)
        if ic.e_intmeth == "gaussian_adaptive":
            assert sig_full is not None
            dos_ef_per_spin = float(
                compute_dos_gaussian(meta.e_eigvals_full, np.array([0.0]), sig_full)[0]
            )
            dos_per_spin = (
                compute_dos_gaussian(meta.e_eigvals_full, e_arr, sig_full)
                if e_arr is not None
                else None
            )
        elif ic.e_intmeth == "gaussian":
            sigma_dos = (
                cfg.effective_fs_smear_ha if mode == "fs" else egrid_ha.smear_ha  # type: ignore[union-attr]
            )
            assert sigma_dos is not None
            dos_ef_per_spin = float(
                compute_dos_gaussian(meta.e_eigvals_full, np.array([0.0]), sigma_dos)[0]
            )
            dos_per_spin = (
                compute_dos_gaussian(meta.e_eigvals_full, e_arr, sigma_dos)
                if e_arr is not None
                else None
            )
        else:
            k_ik20 = mesh.get_k_tetrahedra()
            dos_ef_per_spin = float(
                compute_dos_tetra(
                    meta.e_eigvals_full, np.array([0.0]), k_ik20, ic.e_intmeth
                )[0]
            )
            dos_per_spin = (
                compute_dos_tetra(meta.e_eigvals_full, e_arr, k_ik20, ic.e_intmeth)
                if e_arr is not None
                else None
            )

        # 2. Precompute phonon weights w_ph(q, nu, w) including 1 / Nq
        if ic.ph_intmeth == "gaussian":
            w_ph = compute_phonon_weights_gaussian(
                meta.ph_eigvals, ph_freq, cfg.effective_ph_smear_ha
            )
        else:
            q_ik20 = mesh.get_q_tetrahedra()
            w_ph = compute_single_delta_weights(
                meta.ph_eigvals, ph_freq, q_ik20, ic.ph_intmeth
            )

        # 3. Allocate local accumulator and precompute Gaussian matrices if needed
        if mode == "fs":
            a2f_local = np.zeros(ph_freq.shape[0], dtype=np.float64)
        elif mode == "ew":
            assert e_arr is not None
            a2f_local = np.zeros((e_arr.shape[0], ph_freq.shape[0]), dtype=np.float64)
        else:
            assert e_arr is not None and e1_arr is not None
            a2f_local = np.zeros(
                (e_arr.shape[0], e1_arr.shape[0], ph_freq.shape[0]), dtype=np.float64
            )

        cache_mb = ic.gaussian_cache_mb

        def _weights(
            eig: np.ndarray, grid: np.ndarray, sigma: float | np.ndarray
        ) -> GaussianWeights:
            return GaussianWeights(eig, grid, sigma, cache_mb=cache_mb)

        same_bands = meta.bstart_k == meta.bstart_kq and meta.nb_k == meta.nb_kq
        L_k = L_kq = None
        L_k_q0 = L_kq_q0 = None
        if ic.e_intmeth == "gaussian_adaptive":
            assert sig_k is not None and sig_kq is not None
            e_k_grid = np.array([0.0]) if mode == "fs" else e_arr
            e_kq_grid = np.array([0.0]) if mode == "fs" else (e1_arr if mode == "eew" else e_arr)
            assert e_k_grid is not None and e_kq_grid is not None
            L_k = _weights(meta.e_eigvals_k, e_k_grid, sig_k)
            L_kq = (
                L_k
                if same_bands and mode != "eew"
                else _weights(meta.e_eigvals_kq, e_kq_grid, sig_kq)
            )
        elif ic.e_intmeth == "gaussian":
            if mode == "fs":
                esm = cfg.effective_fs_smear_ha
                assert esm is not None
                L_k = _weights(meta.e_eigvals_k, np.array([0.0]), esm)
                L_kq = L_k if same_bands else _weights(meta.e_eigvals_kq, np.array([0.0]), esm)
            elif mode == "ew":
                assert egrid_ha is not None and egrid_ha.smear_ha is not None and e_arr is not None
                L_k = _weights(meta.e_eigvals_k, e_arr, egrid_ha.smear_ha)
                L_kq = (
                    L_k if same_bands else _weights(meta.e_eigvals_kq, e_arr, egrid_ha.smear_ha)
                )
            else:
                assert (
                    egrid_ha is not None
                    and e1grid_ha is not None
                    and egrid_ha.smear_ha is not None
                    and e1grid_ha.smear_ha is not None
                    and e_arr is not None
                    and e1_arr is not None
                )
                L_k = _weights(meta.e_eigvals_k, e_arr, egrid_ha.smear_ha)
                L_kq = _weights(meta.e_eigvals_kq, e1_arr, e1grid_ha.smear_ha)
        elif ic.q0_strategy == "gaussian_fallback":
            q0_smear = cfg.effective_q0_smear_ha
            if mode == "fs":
                L_k_q0 = _weights(meta.e_eigvals_k, np.array([0.0]), q0_smear)
                L_kq_q0 = _weights(meta.e_eigvals_kq, np.array([0.0]), q0_smear)
            elif mode == "ew":
                assert e_arr is not None
                L_k_q0 = _weights(meta.e_eigvals_k, e_arr, q0_smear)
                L_kq_q0 = _weights(meta.e_eigvals_kq, e_arr, q0_smear)
            else:
                assert e_arr is not None and e1_arr is not None
                L_k_q0 = _weights(meta.e_eigvals_k, e_arr, q0_smear)
                L_kq_q0 = _weights(meta.e_eigvals_kq, e1_arr, q0_smear)

        # q-independent tetrahedron corner energies at k, computed once for all chunks
        ei1 = None
        if ic.is_tetra and ic.tetra_backend == "numba":
            ei1 = level_eigenvalues(meta.e_eigvals_k, mesh.get_k_tetrahedra(), ic.e_intmeth)

        # 4. Round-robin q-point integration across MPI ranks
        q_indices = self.mpi.split_round_robin(meta.nq)
        lambda_sum_local = 0.0
        wlog_sum_local = 0.0

        for batch_q, g2_chunk in reader.iter_q_chunks(q_indices, chunk_size=cfg.io.q_chunk_size):
            if is_gaussian:
                assert L_k is not None and L_kq is not None
                lam, wlog = integrate_q_chunk_gaussian(
                    mode=mode,
                    g2_chunk=g2_chunk,
                    q_indices=batch_q,
                    ikq_map=mesh.ikq_map,
                    L_k=L_k,
                    L_kq=L_kq,
                    w_ph=w_ph,
                    ph_eigvals=meta.ph_eigvals,
                    omega_cutoff=ic.omega_cutoff,
                    a2f_acc=a2f_local,
                )
            elif ic.tetra_backend == "numba":
                lam, wlog = integrate_q_chunk_tetra_numba(
                    mode=mode,
                    intmeth=ic.e_intmeth,
                    g2_chunk=g2_chunk,
                    q_indices=batch_q,
                    ikq_map=mesh.ikq_map,
                    q0_mask=mesh.q0_mask,
                    e_eigvals_k=meta.e_eigvals_k,
                    e_eigvals_kq=meta.e_eigvals_kq,
                    ik_20=mesh.get_k_tetrahedra(),
                    e_grid=e_arr,
                    e1_grid=e1_arr,
                    w_ph=w_ph,
                    ph_eigvals=meta.ph_eigvals,
                    omega_cutoff=ic.omega_cutoff,
                    a2f_acc=a2f_local,
                    q0_strategy=ic.q0_strategy,
                    L_k_q0=L_k_q0,
                    L_kq_q0=L_kq_q0,
                    num_threads=ic.num_threads,
                    ei1=ei1,
                )
            else:
                assert mesh.ngk is not None and mesh.k_grid_to_gstore is not None
                lam, wlog = integrate_q_chunk_libtetrabz(
                    g2_chunk=g2_chunk,
                    q_indices=batch_q,
                    ikq_map=mesh.ikq_map,
                    q0_mask=mesh.q0_mask,
                    e_eigvals_k=meta.e_eigvals_k,
                    e_eigvals_kq=meta.e_eigvals_kq,
                    bvec=mesh.bvec,
                    ngk=mesh.ngk,
                    k_grid_to_gstore=mesh.k_grid_to_gstore,
                    w_ph=w_ph,
                    ph_eigvals=meta.ph_eigvals,
                    omega_cutoff=ic.omega_cutoff,
                    a2f_acc=a2f_local,
                    q0_strategy=ic.q0_strategy,
                    L_k_q0=L_k_q0,
                    L_kq_q0=L_kq_q0,
                )
            lambda_sum_local += lam
            wlog_sum_local += wlog

        # 5. Reduce onto root in place
        a2f_root = self.mpi.reduce_sum_inplace(a2f_local, root=0)
        lambda_sum_root = self.mpi.reduce_scalar_sum(lambda_sum_local, root=0)
        wlog_sum_root = self.mpi.reduce_scalar_sum(wlog_sum_local, root=0)

        if not self.mpi.is_master:
            return None

        assert a2f_root is not None
        norm_mode = ic.effective_normalization

        if norm_mode == "ef":
            if dos_ef_per_spin <= 0.0:
                raise ValueError(
                    f"Cannot normalize by N_spin(E_F): computed value is {dos_ef_per_spin}"
                )
            a2f_root /= dos_ef_per_spin
        elif norm_mode == "eps":
            assert dos_per_spin is not None
            scale = np.where(dos_per_spin > 0.0, 1.0 / dos_per_spin, 0.0)
            if mode == "ew":
                a2f_root *= scale[:, None]
            elif mode == "eew":
                a2f_root *= scale[:, None, None]

        lambda_iso: float | None = None
        omega_log: float | None = None
        if mode == "fs":
            if dos_ef_per_spin > 0.0:
                lambda_iso = lambda_sum_root / (dos_ef_per_spin * float(meta.nq))
                omega_log = (
                    math.exp(wlog_sum_root / lambda_sum_root)
                    if lambda_sum_root > 0.0
                    else 0.0
                )
            else:
                lambda_iso = 0.0
                omega_log = 0.0

        result = EliashbergResult(
            mode=mode,
            a2f=a2f_root,
            frequency=ph_freq,
            energy=e_arr,
            energy_pr=e1_arr,
            fermi_energy=meta.fermi_energy,
            dos_per_spin=dos_per_spin,
            dos_ef_per_spin=dos_ef_per_spin,
            lambda_iso=lambda_iso,
            omega_log=omega_log,
            normalization=norm_mode,
        )

        if self.out_file is not None:
            write_eliashberg_netcdf(self.out_file, result, cfg, meta)

        log_complete(self.mpi, self.out_file, perf_counter() - t0)
        return result
