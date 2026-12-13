"""Shared pytest fixtures and brute-force NumPy reference oracle."""

from __future__ import annotations

from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest

EXAMPLE_GSTORE = Path(__file__).resolve().parents[1] / "example" / "indata" / "GSTORE_small.nc"


def _gaussian(x: np.ndarray, x0: np.ndarray | float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - x0) / sigma) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)


def oracle_gaussian_a2f(
    gstore_path: Path,
    mode: str,
    egrid: np.ndarray | None,
    e1grid: np.ndarray | None,
    phgrid: np.ndarray,
    esmear: float,
    e1smear: float | None,
    phsmear: float,
    normalization: str = "none",
) -> dict[str, np.ndarray | float]:
    """Independent brute-force NumPy reference for Gaussian a2F and per-spin DOS."""
    with nc.Dataset(gstore_path, "r") as ds:
        ds.set_auto_mask(False)
        kbz = np.asarray(ds.variables["gstore_kbz"][:], dtype=np.float64)
        qbz = np.asarray(ds.variables["gstore_qbz"][:], dtype=np.float64)
        ef = float(ds.variables["fermi_energy"][...])
        k_map = np.asarray(ds.variables["gstore_kbz2ibz"][:, 0], dtype=np.int64) - 1
        q_map = np.asarray(ds.variables["gstore_qbz2ibz"][:, 0], dtype=np.int64) - 1
        e_full = np.asarray(ds.variables["eigenvalues"][0], dtype=np.float64)[k_map] - ef
        ph_eigs = np.asarray(ds.variables["phfreqs_ibz"][:], dtype=np.float64)[q_map]
        grp = ds.groups["gqk_spin1"]
        bstart = int(grp.variables["bstart"][...]) - 1 if "bstart" in grp.variables else 0
        raw_g = np.asarray(grp.variables["gvals"][:], dtype=np.float64)
        g2 = (
            raw_g[..., 0] ** 2 + raw_g[..., 1] ** 2
            if raw_g.shape[-1] == 2
            else raw_g[..., 0]
        )

    nq, nk, nbranch, nb_k, nb_kq = g2.shape
    ek = e_full[:, bstart : bstart + nb_k]
    ekq = e_full[:, bstart : bstart + nb_kq]

    # Per-spin DOS from all bands in eigenvalues
    dos_ef = float(np.sum(_gaussian(0.0, e_full, esmear)) / nk)
    dos_e = None
    if egrid is not None:
        dos_e = (
            np.sum(_gaussian(egrid[None, None, :], e_full[:, :, None], esmear), axis=(0, 1)) / nk
        )

    # Brute-force k+q matching modulo reciprocal lattice
    ikq = np.empty((nq, nk), dtype=np.int64)
    for iq in range(nq):
        for ik in range(nk):
            diff = (kbz[ik] + qbz[iq]) - kbz
            diff -= np.rint(diff)
            matches = np.where(np.max(np.abs(diff), axis=1) < 1e-6)[0]
            assert matches.size == 1
            ikq[iq, ik] = matches[0]

    w_ph = _gaussian(phgrid[None, None, :], ph_eigs[:, :, None], phsmear) / nq
    e1sm = e1smear if e1smear is not None else esmear

    if mode == "fs":
        a2f = np.zeros(phgrid.shape[0], dtype=np.float64)
        dk = _gaussian(0.0, ek, esmear)
        dkq = _gaussian(0.0, ekq, e1sm)
        for iq in range(nq):
            for inu in range(nbranch):
                val = np.sum(g2[iq, :, inu] * dk[:, :, None] * dkq[ikq[iq], None, :]) / nk
                a2f += val * w_ph[iq, inu]
    elif mode == "ew":
        assert egrid is not None
        a2f = np.zeros((egrid.shape[0], phgrid.shape[0]), dtype=np.float64)
        dk = _gaussian(egrid[None, None, :], ek[:, :, None], esmear)
        dkq = _gaussian(egrid[None, None, :], ekq[:, :, None], esmear)
        for iq in range(nq):
            for inu in range(nbranch):
                val = np.einsum("knm,kni,kmi->i", g2[iq, :, inu], dk, dkq[ikq[iq]]) / nk
                a2f += val[:, None] * w_ph[iq, inu, None, :]
    elif mode == "eew":
        assert egrid is not None and e1grid is not None
        a2f = np.zeros((egrid.shape[0], e1grid.shape[0], phgrid.shape[0]), dtype=np.float64)
        dk = _gaussian(egrid[None, None, :], ek[:, :, None], esmear)
        dkq = _gaussian(e1grid[None, None, :], ekq[:, :, None], e1sm)
        for iq in range(nq):
            for inu in range(nbranch):
                val = np.einsum("knm,kni,kmj->ij", g2[iq, :, inu], dk, dkq[ikq[iq]]) / nk
                a2f += val[:, :, None] * w_ph[iq, inu, None, None, :]
    else:
        raise ValueError(mode)

    if normalization == "ef":
        a2f = a2f / dos_ef
    elif normalization == "eps":
        assert dos_e is not None
        scale = np.where(dos_e > 0.0, 1.0 / dos_e, 0.0)
        if mode == "ew":
            a2f = a2f * scale[:, None]
        elif mode == "eew":
            a2f = a2f * scale[:, None, None]

    return {"a2f": a2f, "dos_ef": dos_ef, "dos_e": dos_e}


def create_synthetic_gstore(
    path: Path,
    ngk: tuple[int, int, int] = (4, 4, 4),
    ngq: tuple[int, int, int] = (2, 2, 2),
    mband: int = 6,
    bstart: int = 3,
    nb_sub: int = 3,
    nbranch: int = 3,
    cplex: int = 2,
    kptrlatt: np.ndarray | None = None,
    shiftk: np.ndarray | None = None,
    done_q: np.ndarray | None = None,
    seed: int = 42,
) -> Path:
    """Create a synthetic GSTORE.nc file with configurable band offset and grid."""
    rng = np.random.default_rng(seed)
    nk = int(np.prod(ngk))
    nq = int(np.prod(ngq))

    if kptrlatt is None:
        kptrlatt = np.diag(ngk).astype(np.int32)
    if shiftk is None:
        shiftk = np.zeros((1, 3), dtype=np.float64)

    # Fortran canonical k-grid (first coordinate varies fastest)
    i1, i2, i3 = np.meshgrid(
        np.arange(ngk[0]), np.arange(ngk[1]), np.arange(ngk[2]), indexing="ij"
    )
    k_coords = np.stack(
        [i1.ravel(order="F"), i2.ravel(order="F"), i3.ravel(order="F")], axis=1
    )
    kbz = (k_coords + shiftk[0][None, :]) / np.array(ngk, dtype=np.float64)[None, :]

    # Star-like shuffled q-grid with q=0 at index 0
    q1, q2, q3 = np.meshgrid(
        np.arange(ngq[0]), np.arange(ngq[1]), np.arange(ngq[2]), indexing="ij"
    )
    q_coords = np.stack(
        [q1.ravel(order="F"), q2.ravel(order="F"), q3.ravel(order="F")], axis=1
    )
    qbz_all = q_coords / np.array(ngq, dtype=np.float64)[None, :]
    perm = np.arange(nq)
    perm[1:] = rng.permutation(perm[1:])
    qbz = qbz_all[perm]

    rprimd = np.array([[0.0, 4.0, 4.0], [4.0, 0.0, 4.0], [4.0, 4.0, 0.0]], dtype=np.float64)
    fermi_energy = 0.25

    # Tight-binding bands crossing E_F around bands 3..5 (1-based)
    band_offsets = np.linspace(-0.20, 0.35, mband)
    k_phase = np.cos(2.0 * np.pi * kbz).sum(axis=1)
    eigvals = fermi_energy + band_offsets[None, :] - 0.08 * k_phase[:, None]

    # Positive phonon frequencies (acoustic 0 at q=0, non-zero elsewhere)
    q_norm = np.linalg.norm(qbz - np.rint(qbz), axis=1)
    phfreqs = np.zeros((nq, nbranch), dtype=np.float64)
    for nu in range(nbranch):
        phfreqs[:, nu] = 0.001 * (nu + 1) * np.sin(np.pi * np.clip(q_norm, 0.0, 0.5)) + 0.0005 * (
            nu > 0 or q_norm > 1e-8
        )

    gvals = rng.uniform(0.0, 1e-3, size=(nq, nk, nbranch, nb_sub, nb_sub, cplex))

    if done_q is None:
        done_q = np.ones((1, nq), dtype=np.int32)

    with nc.Dataset(path, "w") as ds:
        ds.createDimension("three", 3)
        ds.createDimension("nshiftk", shiftk.shape[0])
        ds.createDimension("nsppol", 1)
        ds.createDimension("nkibz", nk)
        ds.createDimension("nqibz", nq)
        ds.createDimension("nkbz", nk)
        ds.createDimension("nqbz", nq)
        ds.createDimension("mband", mband)
        ds.createDimension("nbranch", nbranch)
        ds.createDimension("nb_sub", nb_sub)
        ds.createDimension("cplex", cplex)
        ds.createDimension("six", 6)
        ds.createDimension("two", 2)
        ds.createDimension("slen", 16)

        ds.createVariable("primitive_vectors", "f8", ("three", "three"))[:] = rprimd
        ds.createVariable("kptrlatt", "i4", ("three", "three"))[:] = kptrlatt
        ds.createVariable("shiftk", "f8", ("nshiftk", "three"))[:] = shiftk
        ds.createVariable("fermi_energy", "f8", ())[:] = fermi_energy

        ds.createVariable("gstore_kbz", "f8", ("nkbz", "three"))[:] = kbz
        ds.createVariable("gstore_qbz", "f8", ("nqbz", "three"))[:] = qbz

        kbz2ibz = np.zeros((nk, 6), dtype=np.int32)
        kbz2ibz[:, 0] = np.arange(1, nk + 1, dtype=np.int32)
        ds.createVariable("gstore_kbz2ibz", "i4", ("nkbz", "six"))[:] = kbz2ibz

        qbz2ibz = np.zeros((nq, 6), dtype=np.int32)
        qbz2ibz[:, 0] = np.arange(1, nq + 1, dtype=np.int32)
        ds.createVariable("gstore_qbz2ibz", "i4", ("nqbz", "six"))[:] = qbz2ibz

        ds.createVariable("gstore_kglob2bz", "i4", ("nsppol", "nkbz"))[0, :] = np.arange(
            1, nk + 1, dtype=np.int32
        )
        ds.createVariable("gstore_qglob2bz", "i4", ("nsppol", "nqbz"))[0, :] = np.arange(
            1, nq + 1, dtype=np.int32
        )
        ds.createVariable(
            "gstore_done_qbz_spin", "i4", ("nsppol", "nqbz"), fill_value=0
        )[:] = done_q

        ds.createVariable("gstore_kzone", "S1", ("slen",))[:] = nc.stringtoarr("bz", 16)
        ds.createVariable("gstore_qzone", "S1", ("slen",))[:] = nc.stringtoarr("bz", 16)
        ds.createVariable("gstore_kfilter", "S1", ("slen",))[:] = nc.stringtoarr("none", 16)

        ds.createVariable("gstore_brange_spin", "i4", ("nsppol", "two"))[0, :] = [
            bstart,
            bstart + nb_sub - 1,
        ]
        ds.createVariable("eigenvalues", "f8", ("nsppol", "nkibz", "mband"))[0, :, :] = eigvals
        ds.createVariable("phfreqs_ibz", "f8", ("nqibz", "nbranch"))[:, :] = phfreqs

        grp = ds.createGroup("gqk_spin1")
        grp.createVariable("bstart", "i4", ())[:] = bstart
        grp.createVariable(
            "gvals",
            "f8",
            ("nqbz", "nkbz", "nbranch", "nb_sub", "nb_sub", "cplex"),
            fill_value=0.0,
        )[:] = gvals

    return path


@pytest.fixture(scope="session")
def small_gstore_path() -> Path:
    assert EXAMPLE_GSTORE.exists(), f"Missing sample file: {EXAMPLE_GSTORE}"
    return EXAMPLE_GSTORE


@pytest.fixture
def synthetic_gstore_bstart(tmp_path: Path) -> Path:
    return create_synthetic_gstore(tmp_path / "GSTORE_bstart.nc", bstart=3, nb_sub=3, mband=6)


@pytest.fixture
def synthetic_gstore_incomplete(tmp_path: Path) -> Path:
    done = np.ones((1, 8), dtype=np.int32)
    done[0, 3] = 0
    return create_synthetic_gstore(tmp_path / "GSTORE_incomplete.nc", done_q=done)
