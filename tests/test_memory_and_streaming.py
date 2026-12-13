"""Memory-bounded Gaussian streaming, in-place a2F accumulation and cached tetra corners."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from elipy import Eliashberg, EliashbergConfig, GridConfig, IntegrationConfig
from elipy.bz.mesh import BZMesh
from elipy.integration.gaussian import (
    GaussianWeights,
    accumulate_branch_spectra,
    build_gaussian_matrix,
    compute_dos_gaussian,
    integrate_single_q_gaussian,
)
from elipy.integration.tetra_numba import integrate_q_chunk_tetra_numba, level_eigenvalues
from elipy.io.gstore import GStoreReader


@pytest.mark.parametrize("mode", ["fs", "ew", "eew"])
def test_streamed_gaussian_weights_match_cached(small_gstore_path: Path, mode: str) -> None:
    """gaussian_cache_mb=0 (rebuild every k-block) must reproduce the cached engine."""
    egrid = GridConfig(-0.04, 0.04, 21, smear=0.008) if mode != "fs" else None
    results = []
    for cache_mb in (1024.0, 0.0):
        ic = IntegrationConfig(
            mode=mode,
            e_intmeth="gaussian",
            fs_smear=0.01 if mode == "fs" else None,
            gaussian_cache_mb=cache_mb,
        )
        cfg = EliashbergConfig(integration=ic, egrid=egrid, ph_npoints=80)
        results.append(Eliashberg(small_gstore_path, cfg).compute())
    cached, streamed = results
    assert cached is not None and streamed is not None
    np.testing.assert_allclose(streamed.a2f, cached.a2f, rtol=1e-12, atol=1e-14)
    if mode == "fs":
        assert streamed.lambda_iso == pytest.approx(cached.lambda_iso, rel=1e-12)


def test_gaussian_weights_cache_decision_and_blocks() -> None:
    rng = np.random.default_rng(0)
    eig = rng.uniform(-0.1, 0.1, size=(50, 3))
    grid = np.linspace(-0.1, 0.1, 40)
    sigma = rng.uniform(0.005, 0.02, size=eig.shape)  # per-state widths
    ref = build_gaussian_matrix(eig, grid, sigma)

    cached = GaussianWeights(eig, grid, sigma, cache_mb=1.0)
    streamed = GaussianWeights(eig, grid, sigma, cache_mb=0.0)
    assert cached.is_cached and not streamed.is_cached
    idx = np.array([7, 3, 3, 49])
    np.testing.assert_array_equal(streamed.block(idx), ref[idx])
    np.testing.assert_array_equal(cached.block(slice(10, 20)), ref[10:20])
    np.testing.assert_allclose(streamed.summed(), ref.sum(axis=(0, 1)), rtol=1e-13)
    np.testing.assert_allclose(
        compute_dos_gaussian(eig, grid, sigma), ref.sum(axis=(0, 1)) / 50, rtol=1e-13
    )
    with pytest.raises(ValueError, match="sigma"):
        GaussianWeights(eig, grid, sigma[:10])
    with pytest.raises(ValueError, match="> 0"):
        GaussianWeights(eig, grid, np.zeros_like(eig))


@pytest.mark.parametrize("lead_shape", [(), (7,), (5, 6)])
def test_accumulate_branch_spectra_is_exact_and_in_place(lead_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(1)
    nbranch, n_omega = 4, 9
    acc = rng.normal(size=(*lead_shape, n_omega))
    coeff = rng.normal(size=(nbranch, *lead_shape))
    w = rng.normal(size=(nbranch, n_omega))
    expected = acc + np.tensordot(coeff, w, axes=([0], [0]))
    buf = acc
    accumulate_branch_spectra(acc, coeff, w)
    assert acc is buf
    np.testing.assert_allclose(acc, expected, rtol=1e-13, atol=1e-13)


def test_accumulate_branch_spectra_allocates_no_accumulator_copy() -> None:
    """eew accumulation must not build an (ne, ne1, n_omega) temporary (64 MiB here)."""
    ne, ne1, n_omega, nbranch = 128, 128, 512, 6
    acc = np.zeros((ne, ne1, n_omega))
    coeff = np.ones((nbranch, ne, ne1))
    w = np.ones((nbranch, n_omega))
    tracemalloc.start()
    accumulate_branch_spectra(acc, coeff, w)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < acc.nbytes // 8
    assert acc[3, 5, 7] == pytest.approx(nbranch)


def test_streamed_gaussian_memory_is_bounded_by_block_size() -> None:
    """Peak memory of one q-point must stay far below the full (nk, nb, ne) tensor size."""
    rng = np.random.default_rng(2)
    nk, nb, nbranch, ne = 8000, 4, 3, 600
    eig = rng.uniform(-0.05, 0.05, size=(nk, nb))
    grid = np.linspace(-0.05, 0.05, ne)
    g2 = rng.uniform(0.0, 1.0, size=(nk, nbranch, nb, nb))
    ikq = rng.permutation(nk)
    w_ph = rng.uniform(size=(nbranch, 20))
    W = GaussianWeights(eig, grid, 0.004, cache_mb=0.0)
    full_bytes = W.nbytes  # ~154 MB per tensor
    acc = np.zeros((ne, 20))

    tracemalloc.start()
    integrate_single_q_gaussian(
        "ew", g2, ikq, W, W, w_ph, np.ones(nbranch), 0.0, acc
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < full_bytes / 3

    # Cross-check the streamed result against the dense reference on a subset of k
    L = build_gaussian_matrix(eig, grid, 0.004)
    coeff = np.stack(
        [np.einsum("knm,kni,kmi->i", g2[:, nu], L, L[ikq]) / nk for nu in range(nbranch)]
    )
    np.testing.assert_allclose(acc, coeff.T @ w_ph, rtol=1e-10, atol=1e-12 * np.abs(acc).max())


def test_precomputed_tetra_corner_energies_are_reused(small_gstore_path: Path) -> None:
    reader = GStoreReader(small_gstore_path)
    m = reader.meta
    mesh = BZMesh.from_gstore(m.kbz, m.qbz, m.bvec, m.kptrlatt, m.shiftk)
    ik20 = mesh.get_k_tetrahedra()
    q_idx = np.arange(1, 5)
    g2 = next(iter(reader.iter_q_chunks(q_idx, chunk_size=4)))[1]
    w_ph = np.ones((m.nq, m.nbranch, 3)) / m.nq
    outs = []
    for ei1 in (None, level_eigenvalues(m.e_eigvals_k, ik20, "tetra_opt")):
        acc = np.zeros(3)
        integrate_q_chunk_tetra_numba(
            "fs", "tetra_opt", g2, q_idx, mesh.ikq_map, mesh.q0_mask, m.e_eigvals_k,
            m.e_eigvals_kq, ik20, None, None, w_ph, m.ph_eigvals, 0.0, acc, ei1=ei1,
        )
        outs.append(acc)
    np.testing.assert_array_equal(outs[0], outs[1])
    assert outs[0].sum() > 0.0
