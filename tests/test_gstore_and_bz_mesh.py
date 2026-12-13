"""Tests for GStoreReader metadata validation and BZMesh mappings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from elipy.bz.mesh import BZMesh
from elipy.io.gstore import GStoreReader
from tests.conftest import create_synthetic_gstore


def test_gstore_small_metadata_and_mesh(small_gstore_path: Path) -> None:
    reader = GStoreReader(small_gstore_path)
    m = reader.meta
    assert (m.nk, m.nq, m.nbranch, m.nb_k, m.nb_kq) == (512, 64, 3, 4, 4)
    assert (m.bstart_k, m.bstart_kq) == (0, 0)
    assert np.allclose(m.rprimd @ m.bvec.T, 2.0 * np.pi * np.eye(3), atol=1e-12)

    mesh = BZMesh.from_gstore(m.kbz, m.qbz, m.bvec, m.kptrlatt, m.shiftk)
    assert mesh.is_regular_tetra_kmesh
    assert mesh.is_regular_tetra_qmesh
    assert tuple(mesh.ngk.tolist()) == (8, 8, 8)
    assert tuple(mesh.ngq.tolist()) == (4, 4, 4)
    assert np.array_equal(np.where(mesh.q0_mask)[0], np.array([0]))

    # Verify O(Nk) modular ikq_map against brute-force k+q mod 1
    for iq in range(m.nq):
        diff = (m.kbz + m.qbz[iq][None, :]) - m.kbz[mesh.ikq_map[iq]]
        diff -= np.rint(diff)
        assert np.allclose(diff, 0.0, atol=1e-8)

    ktet = mesh.get_k_tetrahedra()
    qtet = mesh.get_q_tetrahedra()
    assert ktet.shape == (6 * m.nk, 20)
    assert qtet.shape == (6 * m.nq, 20)


def test_bstart_and_cplex2_reader(synthetic_gstore_bstart: Path) -> None:
    reader = GStoreReader(synthetic_gstore_bstart)
    m = reader.meta
    assert (m.nk, m.nq, m.nbranch, m.nb_k, m.nb_kq) == (64, 8, 3, 3, 3)
    assert (m.bstart_k, m.bstart_kq) == (2, 2)
    assert m.cplex == 2
    assert np.allclose(m.e_eigvals_k, m.e_eigvals_full[:, 2:5])

    chunks = list(reader.iter_q_chunks(np.array([0, 2, 5]), chunk_size=2))
    assert len(chunks) == 2
    assert np.array_equal(chunks[0][0], np.array([0, 2]))
    assert chunks[0][1].shape == (2, 64, 3, 3, 3)
    assert np.all(chunks[0][1] >= 0.0)


def test_incomplete_gstore_rejected(synthetic_gstore_incomplete: Path) -> None:
    with pytest.raises(ValueError, match="Incomplete GSTORE"):
        GStoreReader(synthetic_gstore_incomplete)


def test_nondiagonal_kptrlatt_and_multishift_rejected_for_tetra(tmp_path: Path) -> None:
    # Non-diagonal kptrlatt still builds BZMesh for Gaussian, but rejects tetrahedra
    nondiag = np.array([[4, 0, 0], [1, 4, 0], [0, 0, 4]], dtype=np.int32)
    path = create_synthetic_gstore(tmp_path / "nondiag.nc", kptrlatt=nondiag)
    m = GStoreReader(path).meta
    mesh = BZMesh.from_gstore(m.kbz, m.qbz, m.bvec, m.kptrlatt, m.shiftk)
    assert not mesh.is_regular_tetra_kmesh
    with pytest.raises(ValueError, match="diagonal kptrlatt"):
        mesh.get_k_tetrahedra()

    multishift = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64)
    path2 = create_synthetic_gstore(tmp_path / "multishift.nc", shiftk=multishift)
    m2 = GStoreReader(path2).meta
    mesh2 = BZMesh.from_gstore(m2.kbz, m2.qbz, m2.bvec, m2.kptrlatt, m2.shiftk)
    assert not mesh2.is_regular_tetra_kmesh
    with pytest.raises(ValueError, match="nshiftk == 1"):
        mesh2.get_k_tetrahedra()


def test_general_ikq_map_matches_modular_map(small_gstore_path: Path) -> None:
    # The KD-tree fallback used for non-diagonal kptrlatt / multi-shift meshes must reproduce
    # the exact O(Nk) modular map, including points that wrap through the BZ boundary.
    m = GStoreReader(small_gstore_path).meta
    mesh = BZMesh.from_gstore(m.kbz, m.qbz, m.bvec, m.kptrlatt, m.shiftk)
    general = BZMesh._build_ikq_general(m.kbz, m.qbz)
    assert np.array_equal(general, mesh.ikq_map)

    # Shifted k-mesh with coordinates given in [-0.5, 0.5) and a q-point that wraps around
    n = 6
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    kbz = (idx + 0.5) / n
    kbz -= np.rint(kbz)
    qbz = np.array([[0.0, 0.0, 0.0], [-1.0 / n, 0.5, 2.0 / n]])
    ikq = BZMesh._build_ikq_general(kbz, qbz)
    for iq in range(qbz.shape[0]):
        diff = kbz + qbz[iq] - kbz[ikq[iq]]
        assert np.allclose(diff - np.rint(diff), 0.0, atol=1e-10)
    assert np.array_equal(ikq[0], np.arange(kbz.shape[0]))


def test_general_ikq_map_memory_is_linear_in_nk() -> None:
    # Regression: the fallback used to allocate an (nk, nk, 3) array per q-point
    # (~1 GiB for nk = 16^3, ~64 GiB for 32^3).
    import tracemalloc

    n = 16
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    kbz = (idx + 0.5) / n
    qbz = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, -0.125]])
    tracemalloc.start()
    try:
        ikq = BZMesh._build_ikq_general(kbz, qbz)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert ikq.shape == (2, n**3)
    assert peak < 64 * 2**20, f"peak traced memory {peak / 2**20:.1f} MiB"


def test_noncommensurate_q_raises_clear_error(small_gstore_path: Path) -> None:
    m = GStoreReader(small_gstore_path).meta
    bad_qbz = m.qbz.copy()
    bad_qbz[1] = np.array([0.137, 0.0, 0.0])
    with pytest.raises(ValueError, match="not commensurate"):
        BZMesh.from_gstore(m.kbz, bad_qbz, m.bvec, m.kptrlatt, m.shiftk)
