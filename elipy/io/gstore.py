"""Streamed, read-only reader for ABINIT GSTORE.nc electron-phonon files."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import netCDF4 as nc
import numpy as np


def _decode_nc_str(var: nc.Variable) -> str:
    """Decode a NetCDF4 scalar or 1D character array into a stripped Python str."""
    arr = np.asarray(var[:])
    if arr.dtype.kind == "S":
        return nc.chartostring(arr).item().strip()
    return str(arr.item()).strip()


def _extract_band_range(
    ds: nc.Dataset,
    grp: nc.Group,
    nb_k_gvals: int,
    nb_kq_gvals: int,
    mband: int,
) -> tuple[int, int]:
    """Extract 0-based band start offsets (bstart_k, bstart_kq) into eigenvalues."""
    if "gstore_brange_k_spin" in ds.variables and "gstore_brange_kq_spin" in ds.variables:
        brange_k = np.asarray(ds.variables["gstore_brange_k_spin"][0], dtype=np.int64)
        brange_kq = np.asarray(ds.variables["gstore_brange_kq_spin"][0], dtype=np.int64)
        bstart_k = int(brange_k[0]) - 1
        bstop_k = int(brange_k[1])
        bstart_kq = int(brange_kq[0]) - 1
        bstop_kq = int(brange_kq[1])
        if bstop_k - bstart_k != nb_k_gvals or bstop_kq - bstart_kq != nb_kq_gvals:
            raise ValueError(
                "Inconsistent band range metadata vs gvals dimensions: "
                f"k={bstart_k + 1}..{bstop_k} vs {nb_k_gvals}, "
                f"kq={bstart_kq + 1}..{bstop_kq} vs {nb_kq_gvals}"
            )
    elif "gstore_brange_spin" in ds.variables:
        brange = np.asarray(ds.variables["gstore_brange_spin"][0], dtype=np.int64)
        bstart_k = int(brange[0]) - 1
        bstop = int(brange[1])
        bstart_kq = bstart_k
        if bstop - bstart_k != nb_k_gvals or nb_k_gvals != nb_kq_gvals:
            raise ValueError(
                f"Inconsistent gstore_brange_spin={brange.tolist()} vs "
                f"gvals band dims ({nb_k_gvals}, {nb_kq_gvals})"
            )
    elif "bstart" in grp.variables:
        bstart_k = int(grp.variables["bstart"][...]) - 1
        bstart_kq = bstart_k
    else:
        bstart_k = 0
        bstart_kq = 0

    if bstart_k < 0 or bstart_k + nb_k_gvals > mband:
        raise ValueError(
            f"k band slice [{bstart_k}, {bstart_k + nb_k_gvals}) out of bounds for mband={mband}"
        )
    if bstart_kq < 0 or bstart_kq + nb_kq_gvals > mband:
        raise ValueError(
            f"kq band slice [{bstart_kq}, {bstart_kq + nb_kq_gvals}) out of bounds "
            f"for mband={mband}"
        )
    return bstart_k, bstart_kq


@dataclass(frozen=True)
class GStoreMetadata:
    """Validated metadata and lightweight eigenvalue/grid arrays from GSTORE.nc."""

    path: Path
    nk: int
    nq: int
    nbranch: int
    nb_k: int
    nb_kq: int
    bstart_k: int
    bstart_kq: int
    cplex: int
    fermi_energy: float
    kbz: np.ndarray
    qbz: np.ndarray
    e_eigvals_full: np.ndarray
    e_eigvals_k: np.ndarray
    e_eigvals_kq: np.ndarray
    ph_eigvals: np.ndarray
    rprimd: np.ndarray
    bvec: np.ndarray
    kptrlatt: np.ndarray
    shiftk: np.ndarray


class GStoreReader:
    """Read-only GSTORE.nc reader supporting validated metadata and streamed q-slab access."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"GSTORE file does not exist: {self.path}")
        self.meta = self._read_metadata()

    def _read_metadata(self) -> GStoreMetadata:
        with nc.Dataset(self.path, "r") as ds:
            ds.set_auto_mask(False)

            if len(ds.groups) != 1 or "gqk_spin1" not in ds.groups:
                raise NotImplementedError(
                    "Only spin-unpolarized GSTORE.nc files with a single 'gqk_spin1' group "
                    f"are supported (found groups: {list(ds.groups.keys())})"
                )

            if "gstore_kzone" in ds.variables:
                kzone = _decode_nc_str(ds.variables["gstore_kzone"])
                if kzone != "bz":
                    raise NotImplementedError(f"Only gstore_kzone='bz' is supported, got {kzone!r}")

            if "gstore_qzone" in ds.variables:
                qzone = _decode_nc_str(ds.variables["gstore_qzone"])
                if qzone != "bz":
                    raise NotImplementedError(f"Only gstore_qzone='bz' is supported, got {qzone!r}")

            if "gstore_kfilter" in ds.variables:
                kfilter = _decode_nc_str(ds.variables["gstore_kfilter"])
                if kfilter != "none":
                    raise NotImplementedError(
                        f"Filtered k-grids (gstore_kfilter={kfilter!r}) are not supported"
                    )

            if "gstore_done_qbz_spin" in ds.variables:
                done_q = np.asarray(ds.variables["gstore_done_qbz_spin"][0], dtype=np.int64)
                if not np.all(done_q == 1):
                    n_missing = int(np.sum(done_q != 1))
                    raise ValueError(
                        f"Incomplete GSTORE file: {n_missing}/{done_q.size} q-points "
                        "have gstore_done_qbz_spin != 1"
                    )

            kbz = np.asarray(ds.variables["gstore_kbz"][:], dtype=np.float64)
            qbz = np.asarray(ds.variables["gstore_qbz"][:], dtype=np.float64)
            nk = int(kbz.shape[0])
            nq = int(qbz.shape[0])

            if "gstore_kglob2bz" in ds.variables:
                kglob2bz = np.asarray(ds.variables["gstore_kglob2bz"][0], dtype=np.int64)
                if not np.array_equal(kglob2bz, np.arange(1, nk + 1, dtype=np.int64)):
                    raise NotImplementedError(
                        "Non-identity gstore_kglob2bz mapping is not supported"
                    )

            if "gstore_qglob2bz" in ds.variables:
                qglob2bz = np.asarray(ds.variables["gstore_qglob2bz"][0], dtype=np.int64)
                if not np.array_equal(qglob2bz, np.arange(1, nq + 1, dtype=np.int64)):
                    raise NotImplementedError(
                        "Non-identity gstore_qglob2bz mapping is not supported"
                    )

            grp = ds.groups["gqk_spin1"]
            gvals_var = grp.variables["gvals"]
            if len(gvals_var.shape) != 6:
                raise ValueError(f"Expected 6D gvals tensor, got shape {gvals_var.shape}")
            gq, gk, nbranch, nb_k, nb_kq, cplex = (int(x) for x in gvals_var.shape)
            if (gq, gk) != (nq, nk):
                raise ValueError(
                    f"gvals shape {(gq, gk)} does not match (nq, nk)={(nq, nk)}"
                )
            if cplex not in (1, 2):
                raise ValueError(f"Expected gvals cplex in (1, 2), got {cplex}")

            fermi_energy = float(ds.variables["fermi_energy"][...])

            # Reconstruct full-BZ electron eigenvalues centered at Fermi level
            k_bz2ibz = np.asarray(ds.variables["gstore_kbz2ibz"][:, 0], dtype=np.int64) - 1
            e_ibz = np.asarray(ds.variables["eigenvalues"][0], dtype=np.float64)
            e_eigvals_full = np.ascontiguousarray(e_ibz[k_bz2ibz] - fermi_energy, dtype=np.float64)
            mband = int(e_eigvals_full.shape[1])

            bstart_k, bstart_kq = _extract_band_range(ds, grp, nb_k, nb_kq, mband)
            e_eigvals_k = np.ascontiguousarray(
                e_eigvals_full[:, bstart_k : bstart_k + nb_k], dtype=np.float64
            )
            e_eigvals_kq = np.ascontiguousarray(
                e_eigvals_full[:, bstart_kq : bstart_kq + nb_kq], dtype=np.float64
            )

            # Reconstruct full-BZ phonon frequencies
            q_bz2ibz = np.asarray(ds.variables["gstore_qbz2ibz"][:, 0], dtype=np.int64) - 1
            ph_ibz = np.asarray(ds.variables["phfreqs_ibz"][:], dtype=np.float64)
            ph_eigvals = np.ascontiguousarray(ph_ibz[q_bz2ibz], dtype=np.float64)

            # Primitive vectors (rows a1, a2, a3 in Bohr) and reciprocal vectors (rows b1, b2, b3)
            rprimd = np.asarray(ds.variables["primitive_vectors"][:], dtype=np.float64)
            bvec = (2.0 * np.pi) * np.linalg.inv(rprimd).T

            kptrlatt = np.asarray(ds.variables["kptrlatt"][:], dtype=np.int64)
            shiftk = np.asarray(ds.variables["shiftk"][:], dtype=np.float64)

        return GStoreMetadata(
            path=self.path,
            nk=nk,
            nq=nq,
            nbranch=nbranch,
            nb_k=nb_k,
            nb_kq=nb_kq,
            bstart_k=bstart_k,
            bstart_kq=bstart_kq,
            cplex=cplex,
            fermi_energy=fermi_energy,
            kbz=kbz,
            qbz=qbz,
            e_eigvals_full=e_eigvals_full,
            e_eigvals_k=e_eigvals_k,
            e_eigvals_kq=e_eigvals_kq,
            ph_eigvals=ph_eigvals,
            rprimd=rprimd,
            bvec=bvec,
            kptrlatt=kptrlatt,
            shiftk=shiftk,
        )

    def iter_q_chunks(
        self, q_indices: np.ndarray, chunk_size: int = 4
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Stream |g|^2 slabs for the given q_indices in batches of chunk_size.

        Yields
        ------
        batch_q : np.ndarray, shape (m,)
            Global q-point indices in this chunk.
        g2_chunk : np.ndarray, shape (m, nk, nbranch, nb_k, nb_kq)
            Squared electron-phonon matrix elements |g|^2.
        """
        if q_indices.size == 0:
            return

        m = self.meta
        with nc.Dataset(self.path, "r") as ds:
            ds.set_auto_mask(False)
            gvals_var = ds.groups["gqk_spin1"].variables["gvals"]

            for start in range(0, int(q_indices.size), chunk_size):
                batch = np.asarray(q_indices[start : start + chunk_size], dtype=np.int64)
                nbatch = int(batch.size)
                g2_chunk = np.empty(
                    (nbatch, m.nk, m.nbranch, m.nb_k, m.nb_kq), dtype=np.float64
                )
                for local_i, iq in enumerate(batch):
                    slab = np.asarray(gvals_var[int(iq), ...], dtype=np.float64)
                    if m.cplex == 2:
                        np.square(slab[..., 0], out=g2_chunk[local_i])
                        g2_chunk[local_i] += slab[..., 1] ** 2
                    else:
                        g2_chunk[local_i] = slab[..., 0]
                yield batch, g2_chunk
