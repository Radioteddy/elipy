"""Tests comparing the BLAS Gaussian engine against the brute-force NumPy oracle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from elipy.bz.mesh import BZMesh
from elipy.integration.gaussian import (
    build_gaussian_matrix,
    compute_dos_gaussian,
    compute_phonon_weights_gaussian,
    integrate_q_chunk_gaussian,
)
from elipy.io.gstore import GStoreReader
from tests.conftest import oracle_gaussian_a2f


def _run_blas_gaussian(
    gstore_path: Path,
    mode: str,
    egrid: np.ndarray | None,
    e1grid: np.ndarray | None,
    phgrid: np.ndarray,
    esmear: float,
    e1smear: float | None,
    phsmear: float,
    normalization: str,
) -> tuple[np.ndarray, float]:
    reader = GStoreReader(gstore_path)
    m = reader.meta
    mesh = BZMesh.from_gstore(m.kbz, m.qbz, m.bvec, m.kptrlatt, m.shiftk)

    e1sm = e1smear if e1smear is not None else esmear
    dos_ef = float(compute_dos_gaussian(m.e_eigvals_full, np.array([0.0]), esmear)[0])
    dos_e = (
        compute_dos_gaussian(m.e_eigvals_full, egrid, esmear) if egrid is not None else None
    )
    w_ph = compute_phonon_weights_gaussian(m.ph_eigvals, phgrid, phsmear)

    if mode == "fs":
        L_k = build_gaussian_matrix(m.e_eigvals_k, np.array([0.0]), esmear)
        L_kq = build_gaussian_matrix(m.e_eigvals_kq, np.array([0.0]), e1sm)
        a2f = np.zeros(phgrid.shape[0], dtype=np.float64)
    elif mode == "ew":
        assert egrid is not None
        L_k = build_gaussian_matrix(m.e_eigvals_k, egrid, esmear)
        L_kq = build_gaussian_matrix(m.e_eigvals_kq, egrid, esmear)
        a2f = np.zeros((egrid.shape[0], phgrid.shape[0]), dtype=np.float64)
    elif mode == "eew":
        assert egrid is not None and e1grid is not None
        L_k = build_gaussian_matrix(m.e_eigvals_k, egrid, esmear)
        L_kq = build_gaussian_matrix(m.e_eigvals_kq, e1grid, e1sm)
        a2f = np.zeros((egrid.shape[0], e1grid.shape[0], phgrid.shape[0]), dtype=np.float64)
    else:
        raise ValueError(mode)

    q_all = np.arange(m.nq, dtype=np.int64)
    for batch_q, g2_chunk in reader.iter_q_chunks(q_all, chunk_size=5):
        integrate_q_chunk_gaussian(
            mode=mode,
            g2_chunk=g2_chunk,
            q_indices=batch_q,
            ikq_map=mesh.ikq_map,
            L_k=L_k,
            L_kq=L_kq,
            w_ph=w_ph,
            ph_eigvals=m.ph_eigvals,
            omega_cutoff=1e-6,
            a2f_acc=a2f,
        )

    if normalization == "ef":
        a2f = a2f / dos_ef
    elif normalization == "eps":
        assert dos_e is not None
        scale = np.where(dos_e > 0.0, 1.0 / dos_e, 0.0)
        if mode == "ew":
            a2f = a2f * scale[:, None]
        elif mode == "eew":
            a2f = a2f * scale[:, None, None]

    return a2f, dos_ef


@pytest.mark.parametrize("mode", ["fs", "ew", "eew"])
@pytest.mark.parametrize("normalization", ["none", "ef", "eps"])
def test_gaussian_vs_oracle_small_gstore(
    small_gstore_path: Path, mode: str, normalization: str
) -> None:
    if mode == "fs" and normalization == "eps":
        pytest.skip("eps normalization is not valid for fs mode")

    egrid = np.linspace(-0.2, 0.2, 15) if mode in ("ew", "eew") else None
    e1grid = np.linspace(-0.15, 0.15, 11) if mode == "eew" else None
    phgrid = np.linspace(0.0, 0.002, 25)
    esmear, e1smear, phsmear = 0.02, 0.025, 1e-4

    ref = oracle_gaussian_a2f(
        small_gstore_path, mode, egrid, e1grid, phgrid, esmear, e1smear, phsmear, normalization
    )
    got, dos_ef = _run_blas_gaussian(
        small_gstore_path, mode, egrid, e1grid, phgrid, esmear, e1smear, phsmear, normalization
    )
    assert np.isclose(dos_ef, ref["dos_ef"], rtol=1e-13, atol=1e-14)
    assert np.allclose(got, ref["a2f"], rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("mode", ["fs", "ew", "eew"])
def test_gaussian_vs_oracle_bstart_gt_1(synthetic_gstore_bstart: Path, mode: str) -> None:
    egrid = np.linspace(-0.25, 0.25, 13) if mode in ("ew", "eew") else None
    e1grid = np.linspace(-0.2, 0.2, 9) if mode == "eew" else None
    phgrid = np.linspace(0.0, 0.005, 20)
    esmear, e1smear, phsmear = 0.03, 0.035, 2e-4

    ref = oracle_gaussian_a2f(
        synthetic_gstore_bstart, mode, egrid, e1grid, phgrid, esmear, e1smear, phsmear, "ef"
    )
    got, dos_ef = _run_blas_gaussian(
        synthetic_gstore_bstart, mode, egrid, e1grid, phgrid, esmear, e1smear, phsmear, "ef"
    )
    assert np.isclose(dos_ef, ref["dos_ef"], rtol=1e-13, atol=1e-14)
    assert np.allclose(got, ref["a2f"], rtol=1e-12, atol=1e-13)
