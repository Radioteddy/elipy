"""Adaptive Gaussian smearing: per-state widths and accuracy against tetrahedron integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from elipy import Eliashberg, EliashbergConfig, GridConfig, IntegrationConfig
from elipy.bz.mesh import BZMesh
from elipy.integration.adaptive import adaptive_sigma


def _regular_mesh(ng: tuple[int, int, int], bvec: np.ndarray) -> tuple[BZMesh, np.ndarray]:
    i1, i2, i3 = np.meshgrid(*(np.arange(n) for n in ng), indexing="ij")
    coords = np.stack([i1.ravel(order="F"), i2.ravel(order="F"), i3.ravel(order="F")], axis=1)
    kbz = coords / np.asarray(ng, dtype=np.float64)
    perm = np.random.default_rng(0).permutation(kbz.shape[0])  # arbitrary GSTORE ordering
    kbz = kbz[perm]
    mesh = BZMesh.from_gstore(kbz, kbz[:1] * 0.0, bvec, np.diag(ng), np.zeros((1, 3)))
    return mesh, kbz


def _band(frac: np.ndarray) -> np.ndarray:
    """Smooth periodic band with first-, second- and mixed-derivative content."""
    x = 2.0 * np.pi * frac
    return (
        -0.1 * np.cos(x[..., 0])
        - 0.07 * np.cos(x[..., 1])
        + 0.05 * np.cos(x[..., 0]) * np.cos(x[..., 2])
        + 0.03 * np.sin(x[..., 1] + x[..., 2] + 0.4)
    )


def test_adaptive_sigma_matches_cell_standard_deviation() -> None:
    """factor=1 width equals the std of eps over the mesh cell (brute-force sub-sampling)."""
    ng = (20, 24, 16)
    mesh, kbz = _regular_mesh(ng, 2.0 * np.pi * np.eye(3))
    eig = _band(kbz)[:, None]
    sigma = adaptive_sigma(eig, mesh.ngk, mesh.k_grid_to_gstore)

    s = (np.arange(8) + 0.5) / 8.0 - 0.5  # midpoint sampling of [-1/2, 1/2]^3
    sub = np.stack(np.meshgrid(s, s, s, indexing="ij"), axis=-1).reshape(-1, 3)
    cell = kbz[:, None, :] + sub[None, :, :] / np.asarray(ng)[None, None, :]
    exact = _band(cell).std(axis=1)

    rel = np.abs(sigma[:, 0] - exact) / exact.max()
    assert np.max(rel) < 0.03
    assert np.median(np.abs(sigma[:, 0] - exact) / exact) < 0.03


def test_adaptive_sigma_extremum_saddle_floor_and_ordering() -> None:
    ng = (12, 12, 12)
    mesh, kbz = _regular_mesh(ng, 2.0 * np.pi * np.eye(3))
    x = 2.0 * np.pi * kbz
    # band 0: product band with vanishing axis derivatives at (1/4,1/4,1/4); band 1: flat
    eig = np.stack(
        [np.cos(x[:, 0]) * np.cos(x[:, 1]) + np.cos(x[:, 1]) * np.cos(x[:, 2]), np.zeros(len(x))],
        axis=1,
    )
    sigma = adaptive_sigma(eig, mesh.ngk, mesh.k_grid_to_gstore, min_smear=1e-7)
    ik = int(np.argmin(np.linalg.norm(kbz - 0.25, axis=1)))
    assert sigma[ik, 0] > 1e-3  # mixed-derivative term keeps it finite
    assert np.all(sigma[:, 1] == 1e-7)

    # gamma point (band extremum): curvature term only
    ig = int(np.argmin(np.linalg.norm(kbz, axis=1)))
    assert sigma[ig, 0] > 0.0

    s2 = adaptive_sigma(eig, mesh.ngk, mesh.k_grid_to_gstore, factor=2.0, min_smear=1e-7)
    above = sigma[:, 0] > 1e-6  # isolated third-order points sit on the floor
    assert above.mean() > 0.95
    np.testing.assert_allclose(s2[above, 0], 2.0 * sigma[above, 0])
    with pytest.raises(ValueError):
        adaptive_sigma(eig, mesh.ngk, mesh.k_grid_to_gstore, factor=0.0)


# ---------------------------------------------------------------------------
# Accuracy against tetrahedron integration on a generic two-band tight-binding model
# ---------------------------------------------------------------------------

_BVEC_TB = 2.0 * np.pi * np.array([[1.0, 0.0, 0.0], [0.3, 1.0, 0.0], [0.1, 0.2, 1.0]])
_Q_TB = np.array([[a, b, c] for a in range(4) for b in range(4) for c in range(4)]) / 4.0
_IQ_TB = list(range(1, 64))  # all q != 0 of the 4x4x4 mesh (index 0 is Gamma)
_NBRANCH_TB = 2


def _tb_model(n: int) -> tuple[BZMesh, np.ndarray, np.ndarray]:
    """Anisotropic two-band model without exact nesting for any q of the 4x4x4 set."""
    i1, i2, i3 = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    coords = np.stack([i1.ravel(order="F"), i2.ravel(order="F"), i3.ravel(order="F")], axis=1)
    kbz = coords / float(n)
    mesh = BZMesh.from_gstore(kbz, _Q_TB, _BVEC_TB, np.diag([n, n, n]), np.zeros((1, 3)))
    x = 2.0 * np.pi * kbz
    c = np.cos(x)
    cc = c[:, 0] * c[:, 1] + c[:, 1] * c[:, 2] + c[:, 2] * c[:, 0]
    h2 = np.cos(2 * x[:, 0] + 0.4) + 0.8 * np.cos(2 * x[:, 1] - 1.1) + 0.6 * np.cos(2 * x[:, 2] + 2)
    e1 = -2.0 * (np.array([0.05, 0.04, 0.03]) * c).sum(axis=1) - 0.04 * cc + 0.02 + 0.012 * h2
    e2 = (
        -0.01
        + 0.03 * c[:, 0] * c[:, 1]
        - 0.02 * c[:, 2]
        + 0.012 * np.sin(x[:, 0] + 0.7)
        - 0.01 * np.cos(x[:, 1] - x[:, 2] + 0.3)
        + 0.009 * h2
    )
    return mesh, kbz, np.stack([e1, e2], axis=1)


def _tb_g2(kbz: np.ndarray, q: np.ndarray) -> np.ndarray:
    x = 2.0 * np.pi * kbz
    base = 1.0 + 0.4 * np.cos(x[:, 0]) + 0.3 * np.sin(x[:, 1] + x[:, 2]) ** 2
    g2 = np.empty((kbz.shape[0], _NBRANCH_TB, 2, 2))
    for nu in range(_NBRANCH_TB):
        f = 1.0 + 0.5 * nu + 0.3 * np.cos(2.0 * np.pi * q[nu])
        g2[:, nu, 0, 0] = base * f
        g2[:, nu, 1, 1] = 0.7 * base * f
        g2[:, nu, 0, 1] = g2[:, nu, 1, 0] = 0.4 * f * (1.0 + 0.2 * np.cos(x[:, 2]))
    return g2


def _tb_kernel(n: int, method: str, egrid: np.ndarray, sigma: float = 0.004) -> np.ndarray:
    """Energy-diagonal double-delta kernel I[iq, ie, nu] for the q subset."""
    from elipy.integration.gaussian import GaussianWeights, integrate_single_q_gaussian
    from elipy.integration.tetra_numba import integrate_q_chunk_tetra_numba, level_eigenvalues

    mesh, kbz, eig = _tb_model(n)
    eye = np.eye(_NBRANCH_TB)
    out = np.zeros((len(_IQ_TB), egrid.shape[0], _NBRANCH_TB))
    if method == "tetra_opt":
        ik20 = mesh.get_k_tetrahedra()
        ei1 = level_eigenvalues(eig, ik20, method)
        w_ph = np.broadcast_to(eye, (mesh.nq, _NBRANCH_TB, _NBRANCH_TB)).copy()
    else:
        assert mesh.ngk is not None and mesh.k_grid_to_gstore is not None
        sig = (
            adaptive_sigma(eig, mesh.ngk, mesh.k_grid_to_gstore) if method == "adaptive" else sigma
        )
        weights = GaussianWeights(eig, egrid, sig)
    for j, iq in enumerate(_IQ_TB):
        g2 = _tb_g2(kbz, _Q_TB[iq])
        acc = np.zeros((egrid.shape[0], _NBRANCH_TB))
        if method == "tetra_opt":
            integrate_q_chunk_tetra_numba(
                "ew", "tetra_opt", g2[None], np.array([iq]), mesh.ikq_map, mesh.q0_mask,
                eig, eig, ik20, egrid, None, w_ph, np.ones((mesh.nq, _NBRANCH_TB)), 0.0, acc,
                ei1=ei1,
            )
        else:
            integrate_single_q_gaussian(
                "ew", g2, mesh.ikq_map[iq], weights, weights, eye, np.ones(_NBRANCH_TB), 0.0, acc
            )
        out[j] = acc
    return out


def _lambda_like(kernel: np.ndarray) -> np.ndarray:
    """sum_{q,nu} 2 I_qnu(e) / omega_qnu for a model dispersion, per energy."""
    q = _Q_TB[_IQ_TB]
    qq = np.sqrt((np.sin(np.pi * q) ** 2).sum(axis=1))
    omega = np.stack([0.002 * qq * (1 + 0.3 * nu) + 0.0005 * nu for nu in range(_NBRANCH_TB)], 1)
    return (2.0 * kernel / omega[:, None, :]).sum(axis=(0, 2))


@pytest.fixture(scope="module")
def tb_reference() -> np.ndarray:
    egrid = np.linspace(-0.03, 0.03, 5)
    return _lambda_like(_tb_kernel(32, "tetra_opt", egrid))


def test_adaptive_smearing_vs_tetrahedra(tb_reference: np.ndarray) -> None:
    """Adaptive smearing tracks the optimized-tetrahedron result on a coarse mesh.

    Reference: tetra_opt on 32^3 (converged to ~1% against 64^3). On 16^3, adaptive smearing
    must be within 6% at every energy, beat the best of several fixed widths at their worst
    energy, and improve on 8^3. tetra_opt on the same 16^3 mesh is expected to stay more
    accurate (this is why it remains the default).
    """
    egrid = np.linspace(-0.03, 0.03, 5)
    err = {}
    for name, n, method, sigma in [
        ("adaptive8", 8, "adaptive", 0.0),
        ("adaptive16", 16, "adaptive", 0.0),
        ("tetra16", 16, "tetra_opt", 0.0),
        ("gauss16_2", 16, "gaussian", 0.002),
        ("gauss16_4", 16, "gaussian", 0.004),
        ("gauss16_8", 16, "gaussian", 0.008),
    ]:
        lam = _lambda_like(_tb_kernel(n, method, egrid, sigma))
        err[name] = np.abs(lam / tb_reference - 1.0)

    assert np.all(err["adaptive16"] < 0.06), err["adaptive16"]
    assert err["adaptive16"].max() < err["adaptive8"].max()
    best_fixed = min(err[k].max() for k in ("gauss16_2", "gauss16_4", "gauss16_8"))
    assert err["adaptive16"].max() < 0.6 * best_fixed, (err, best_fixed)
    assert err["tetra16"].max() < 0.03


# ---------------------------------------------------------------------------
# End-to-end driver: brute-force oracle with the same per-state widths, config, output
# ---------------------------------------------------------------------------


def _g(x: np.ndarray, sigma: np.ndarray | float) -> np.ndarray:
    return np.exp(-0.5 * (x / sigma) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)


@pytest.mark.parametrize("mode", ["fs", "ew", "eew"])
def test_adaptive_end_to_end_matches_bruteforce(small_gstore_path: Path, mode: str) -> None:
    from elipy.integration.gaussian import compute_phonon_weights_gaussian
    from elipy.io.gstore import GStoreReader

    egrid = GridConfig(-0.03, 0.03, 7) if mode != "fs" else None
    e1grid = GridConfig(-0.02, 0.02, 5) if mode == "eew" else None
    cfg = EliashbergConfig(
        integration=IntegrationConfig(
            mode=mode, e_intmeth="gaussian_adaptive", adaptive_factor=1.3
        ),
        egrid=egrid,
        e1grid=e1grid,
        ph_npoints=40,
    )
    res = Eliashberg(small_gstore_path, cfg).compute()
    assert res is not None

    reader = GStoreReader(small_gstore_path)
    m = reader.meta
    mesh = BZMesh.from_gstore(m.kbz, m.qbz, m.bvec, m.kptrlatt, m.shiftk)

    def sig(e: np.ndarray) -> np.ndarray:
        return adaptive_sigma(e, mesh.ngk, mesh.k_grid_to_gstore, factor=1.3)

    s_full, s_k, s_kq = sig(m.e_eigvals_full), sig(m.e_eigvals_k), sig(m.e_eigvals_kq)
    assert res.dos_ef_per_spin == pytest.approx(
        float(_g(m.e_eigvals_full, s_full).sum() / m.nk), rel=1e-12
    )

    e = np.array([0.0]) if mode == "fs" else egrid.to_ha().grid  # type: ignore[union-attr]
    e1 = e1grid.to_ha().grid if e1grid is not None else e
    dk = _g(e[None, None, :] - m.e_eigvals_k[:, :, None], s_k[:, :, None])
    dkq = _g(e1[None, None, :] - m.e_eigvals_kq[:, :, None], s_kq[:, :, None])
    w_ph = compute_phonon_weights_gaussian(m.ph_eigvals, res.frequency, cfg.effective_ph_smear_ha)
    a2f = np.zeros(res.a2f.shape)
    for q_idx, g2 in reader.iter_q_chunks(np.arange(m.nq), chunk_size=8):
        for j, iq in enumerate(q_idx):
            ikq = mesh.ikq_map[iq]
            for nu in range(m.nbranch):
                if mode == "eew":
                    val = np.einsum("knm,kni,kmj->ij", g2[j][:, nu], dk, dkq[ikq]) / m.nk
                    a2f += val[:, :, None] * w_ph[iq, nu]
                else:
                    val = np.einsum("knm,kni,kmi->i", g2[j][:, nu], dk, dkq[ikq]) / m.nk
                    a2f += (val[:, None] * w_ph[iq, nu]).reshape(a2f.shape)
    if mode == "fs":
        a2f /= res.dos_ef_per_spin
    np.testing.assert_allclose(res.a2f, a2f, rtol=1e-10, atol=1e-12 * np.abs(a2f).max())


def test_adaptive_config_validation_and_output(small_gstore_path: Path, tmp_path: Path) -> None:
    import netCDF4 as nc

    # no smearing width is needed for adaptive smearing in any mode
    EliashbergConfig(integration=IntegrationConfig(mode="fs", e_intmeth="gaussian_adaptive"))
    EliashbergConfig(
        integration=IntegrationConfig(mode="ew", e_intmeth="gaussian_adaptive"),
        egrid=GridConfig(-0.1, 0.1, 11),
    )
    with pytest.raises(ValueError, match="ph_intmeth"):
        IntegrationConfig(ph_intmeth="gaussian_adaptive")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="adaptive_factor"):
        IntegrationConfig(e_intmeth="gaussian_adaptive", adaptive_factor=0.0)
    with pytest.raises(ValueError, match="adaptive_min_smear"):
        IntegrationConfig(e_intmeth="gaussian_adaptive", adaptive_min_smear=-1.0)
    ic = IntegrationConfig(adaptive_min_smear=1.0, adaptive_min_smear_unit="meV")
    assert ic.adaptive_min_smear_ha == pytest.approx(1.0 / 27211.386, rel=1e-4)
    assert IntegrationConfig().e_intmeth == "tetra_opt"  # default unchanged (see README)

    out = tmp_path / "a2f.nc"
    cfg = EliashbergConfig(
        integration=IntegrationConfig(mode="fs", e_intmeth="gaussian_adaptive"), ph_npoints=30
    )
    res = Eliashberg(small_gstore_path, cfg, out_file=out).compute()
    assert res is not None and res.lambda_iso is not None and res.lambda_iso > 0.0
    with nc.Dataset(out) as ds:
        assert ds.e_intmeth == "gaussian_adaptive"
        assert ds.adaptive_factor == pytest.approx(1.0)
        assert ds.q0_strategy == "none" and ds.tetra_backend == "none"


def test_adaptive_requires_regular_kmesh(tmp_path: Path) -> None:
    from conftest import create_synthetic_gstore

    kptrlatt = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]], dtype=np.int32)
    shiftk = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    path = create_synthetic_gstore(
        tmp_path / "G.nc", ngk=(2, 2, 2), ngq=(2, 2, 2), kptrlatt=kptrlatt, shiftk=shiftk
    )
    cfg = EliashbergConfig(integration=IntegrationConfig(mode="fs", e_intmeth="gaussian_adaptive"))
    with pytest.raises(ValueError, match="gaussian_adaptive"):
        Eliashberg(path, cfg).compute()
