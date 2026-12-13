"""Cross-validation of native Numba Kawamura engine against PyPI libtetrabz.

libtetrabz (MIT, M. Kawamura) ships only as a C-extension sdist, so installing it needs a C
compiler. On Windows, run ``uv sync`` from an MSVC "x64 Native Tools" prompt (or after
``vcvarsall.bat x64``) with ``DISTUTILS_USE_SDK=1`` set. These tests are skipped without it.

Note: elipy deliberately deviates from libtetrabz in one measure-zero case: when an entire
iso-triangle edge lies on eps' = 0, elipy gives each of the two triangles sharing that edge
half of the weight, whereas libtetrabz gives the full weight to both (double counting).
The randomized / real-data inputs below never hit that case.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from elipy import Eliashberg, EliashbergConfig, GridConfig, IntegrationConfig
from elipy.bz.mesh import BZMesh
from elipy.integration.gaussian import compute_phonon_weights_gaussian
from elipy.integration.tetra_numba import (
    compute_dbldelta_weights_numba,
    compute_dos_tetra,
    compute_single_delta_weights,
)
from elipy.io.gstore import GStoreReader

libtetrabz = pytest.importorskip("libtetrabz")


def _to_libtetrabz(vals: np.ndarray, ng: np.ndarray, grid_to_gstore: np.ndarray) -> np.ndarray:
    """GSTORE-ordered (n, nb) -> libtetrabz C-ordered (ng0, ng1, ng2, nb)."""
    ordered = vals[grid_to_gstore]  # Fortran flat grid order (i0 fastest)
    return np.ascontiguousarray(
        ordered.reshape(int(ng[2]), int(ng[1]), int(ng[0]), -1).transpose(2, 1, 0, 3)
    )


def _from_libtetrabz(w: np.ndarray, ng: np.ndarray, grid_to_gstore: np.ndarray) -> np.ndarray:
    """libtetrabz (ng0, ng1, ng2, ...) -> GSTORE-ordered (n, ...)."""
    n = int(np.prod(ng))
    flat = w.transpose(2, 1, 0, *range(3, w.ndim)).reshape(n, *w.shape[3:])
    out = np.empty_like(flat)
    out[grid_to_gstore] = flat
    return out


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / np.abs(b).max())


@pytest.fixture(scope="module")
def small_data(small_gstore_path: Path):
    reader = GStoreReader(small_gstore_path)
    m = reader.meta
    mesh = BZMesh.from_gstore(m.kbz, m.qbz, m.bvec, m.kptrlatt, m.shiftk)
    assert mesh.ngk is not None and mesh.k_grid_to_gstore is not None
    g2 = np.concatenate([c for _, c in reader.iter_q_chunks(np.arange(m.nq), chunk_size=m.nq)])
    return m, mesh, g2


def test_dos_and_phonon_weights_vs_libtetrabz(small_data) -> None:
    m, mesh, _ = small_data

    e_grid = np.linspace(-0.15, 0.15, 13)
    dos_elipy = compute_dos_tetra(m.e_eigvals_full, e_grid, mesh.get_k_tetrahedra(), "tetra_opt")
    eig_c = _to_libtetrabz(m.e_eigvals_full, mesh.ngk, mesh.k_grid_to_gstore)
    dos_lt = libtetrabz.dos(bvec=m.bvec, eig=eig_c, e0=e_grid).sum(axis=(0, 1, 2, 3))
    assert _max_rel(dos_elipy, dos_lt) < 1e-12

    # Phonon single-delta weights on the inferred (star-ordered) q-mesh
    assert mesh.ngq is not None and mesh.q_grid_to_gstore is not None
    w_grid = np.linspace(1e-4, 1.7e-3, 17)
    w_elipy = compute_single_delta_weights(
        m.ph_eigvals, w_grid, mesh.get_q_tetrahedra(), "tetra_opt"
    )
    ph_c = _to_libtetrabz(m.ph_eigvals, mesh.ngq, mesh.q_grid_to_gstore)
    w_lt = _from_libtetrabz(
        libtetrabz.dos(bvec=m.bvec, eig=ph_c, e0=w_grid), mesh.ngq, mesh.q_grid_to_gstore
    )
    assert _max_rel(w_elipy, w_lt) < 1e-12


@pytest.mark.parametrize("mode", ["ew", "eew"])
def test_energy_resolved_production_path_vs_libtetrabz(
    small_gstore_path: Path, small_data, mode: str
) -> None:
    """Production ew/eew contraction kernel vs libtetrabz.dbldelta on shifted eigenvalues."""
    m, mesh, g2 = small_data
    egrid = GridConfig(-0.1, 0.1, 5)
    e1grid = GridConfig(-0.08, 0.08, 4) if mode == "eew" else None
    phgrid = GridConfig(0.0, 0.002, 20, smear=5e-5)

    cfg = EliashbergConfig(
        integration=IntegrationConfig(
            mode=mode, e_intmeth="tetra_opt", normalization="none", q0_strategy="skip"
        ),
        egrid=egrid,
        e1grid=e1grid,
        phgrid=phgrid,
    )
    res = Eliashberg(small_gstore_path, config=cfg).compute()
    assert res is not None

    w_ph = compute_phonon_weights_gaussian(m.ph_eigvals, phgrid.grid, phgrid.smear_ha)
    ng, g2g = mesh.ngk, mesh.k_grid_to_gstore
    eps_list = egrid.grid
    eps1_list = e1grid.grid if e1grid is not None else None
    ref = np.zeros_like(res.a2f)
    for iq in range(m.nq):
        if mesh.q0_mask[iq]:
            continue
        ekq = m.e_eigvals_kq[mesh.ikq_map[iq]]
        for i, eps in enumerate(eps_list):
            targets = [eps] if eps1_list is None else eps1_list
            for j, eps1 in enumerate(targets):
                w = _from_libtetrabz(
                    libtetrabz.dbldelta(
                        bvec=m.bvec,
                        eig1=_to_libtetrabz(m.e_eigvals_k - eps, ng, g2g),
                        eig2=_to_libtetrabz(ekq - eps1, ng, g2g),
                    ),
                    ng,
                    g2g,
                )
                contrib = np.einsum("knm,kvnm->v", w, g2[iq]) @ w_ph[iq]
                if eps1_list is None:
                    ref[i] += contrib
                else:
                    ref[i, j] += contrib

    assert _max_rel(res.a2f, ref) < 1e-12


def test_numba_vs_libtetrabz_anisotropic_grid() -> None:
    ng = np.array([4, 5, 6], dtype=np.int64)
    nk = int(np.prod(ng))
    nb = 3
    rprimd = np.array([[4.0, 0.2, 0.0], [0.0, 5.0, 0.1], [0.0, 0.0, 6.0]], dtype=np.float64)
    bvec = (2.0 * np.pi) * np.linalg.inv(rprimd).T

    i1, i2, i3 = np.meshgrid(
        np.arange(ng[0]), np.arange(ng[1]), np.arange(ng[2]), indexing="ij"
    )
    coords = np.stack([i1.ravel(order="F"), i2.ravel(order="F"), i3.ravel(order="F")], axis=1)
    kbz = coords / ng[None, :]
    qbz = np.array([[0.25, 0.2, 0.0]], dtype=np.float64)

    mesh = BZMesh.from_gstore(kbz, qbz, bvec, np.diag(ng), np.zeros((1, 3)))

    rng = np.random.default_rng(7)
    eig_base = (
        np.cos(2.0 * np.pi * kbz[:, 0])[:, None]
        + 0.7 * np.cos(2.0 * np.pi * kbz[:, 1])[:, None]
        + 0.5 * np.cos(2.0 * np.pi * kbz[:, 2])[:, None]
        + np.array([-0.5, 0.1, 0.8])[None, :]
        + rng.uniform(-0.02, 0.02, size=(nk, nb))
    )
    eig_k = np.ascontiguousarray(eig_base, dtype=np.float64)
    eig_kq = np.ascontiguousarray(eig_base[mesh.ikq_map[0]], dtype=np.float64)

    w_numba = compute_dbldelta_weights_numba(eig_k, eig_kq, mesh.get_k_tetrahedra(), "tetra_opt")

    assert mesh.k_grid_to_gstore is not None
    eig1_c = (
        eig_k[mesh.k_grid_to_gstore]
        .reshape(int(ng[2]), int(ng[1]), int(ng[0]), nb)
        .transpose(2, 1, 0, 3)
        .copy()
    )
    eig2_c = (
        eig_kq[mesh.k_grid_to_gstore]
        .reshape(int(ng[2]), int(ng[1]), int(ng[0]), nb)
        .transpose(2, 1, 0, 3)
        .copy()
    )
    w_lt_c = libtetrabz.dbldelta(bvec=bvec, eig1=eig1_c, eig2=eig2_c)
    w_lt = np.empty_like(w_numba)
    w_lt[mesh.k_grid_to_gstore] = w_lt_c.transpose(2, 1, 0, 3, 4).reshape(nk, nb, nb)

    assert np.allclose(w_numba, w_lt, rtol=1e-11, atol=1e-12)


def test_numba_vs_libtetrabz_end_to_end_fs(small_gstore_path: Path) -> None:
    phgrid = GridConfig(0.0, 0.002, 100, unit="Ha", smear=5e-5)
    cfg_numba = EliashbergConfig(
        integration=IntegrationConfig(
            mode="fs", e_intmeth="tetra_opt", tetra_backend="numba", q0_strategy="skip"
        ),
        phgrid=phgrid,
    )
    cfg_lt = EliashbergConfig(
        integration=IntegrationConfig(
            mode="fs", e_intmeth="tetra_opt", tetra_backend="libtetrabz", q0_strategy="skip"
        ),
        phgrid=phgrid,
    )
    res_numba = Eliashberg(small_gstore_path, config=cfg_numba).compute()
    res_lt = Eliashberg(small_gstore_path, config=cfg_lt).compute()
    assert res_numba is not None and res_lt is not None
    assert np.allclose(res_numba.a2f, res_lt.a2f, rtol=1e-11, atol=1e-12)

    # Raw weights check for q != 0
    m = GStoreReader(small_gstore_path).meta
    mesh = BZMesh.from_gstore(m.kbz, m.qbz, m.bvec, m.kptrlatt, m.shiftk)
    assert mesh.ngk is not None and mesh.k_grid_to_gstore is not None
    w_nb = compute_dbldelta_weights_numba(
        m.e_eigvals_k, m.e_eigvals_kq[mesh.ikq_map[1]], mesh.get_k_tetrahedra(), "tetra_opt"
    )
    assert np.all(np.isfinite(w_nb))
