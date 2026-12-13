"""Cross-validation of native Numba Kawamura engine against PyPI libtetrabz."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from elipy import Eliashberg, EliashbergConfig, GridConfig, IntegrationConfig
from elipy.bz.mesh import BZMesh
from elipy.integration.tetra_numba import compute_dbldelta_weights_numba
from elipy.io.gstore import GStoreReader

libtetrabz = pytest.importorskip("libtetrabz")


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
