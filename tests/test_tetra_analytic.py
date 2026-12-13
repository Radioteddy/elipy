"""Analytic free-electron benchmarks and conservation checks for tetrahedron engines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from elipy import Eliashberg, EliashbergConfig, GridConfig, IntegrationConfig
from elipy.bz.mesh import BZMesh
from elipy.integration.tetra_numba import (
    compute_dbldelta_weights_numba,
    compute_dos_tetra,
    compute_single_delta_weights,
)


def _parabolic_mesh_and_eigs(n: int) -> tuple[BZMesh, np.ndarray, np.ndarray]:
    """Build simple-cubic n x n x n BZMesh (a=1) and parabolic band eps = 0.5 * |k|^2."""
    bvec = 2.0 * np.pi * np.eye(3, dtype=np.float64)
    kptrlatt = np.diag([n, n, n]).astype(np.int64)
    shiftk = np.zeros((1, 3), dtype=np.float64)

    i1, i2, i3 = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    coords = np.stack([i1.ravel(order="F"), i2.ravel(order="F"), i3.ravel(order="F")], axis=1)
    kbz = coords / float(n)
    qbz = kbz.copy()

    mesh = BZMesh.from_gstore(kbz, qbz, bvec, kptrlatt, shiftk)

    # Periodic wrapped k-vectors in [-0.5, 0.5) * 2*pi
    k_wrap = kbz - np.rint(kbz)
    k_cart = k_wrap @ bvec
    eigs = (0.5 * np.sum(k_cart**2, axis=1))[:, None]
    return mesh, kbz, eigs


def test_parabolic_dos_analytic_and_order_convergence() -> None:
    # Energies well inside first BZ sphere (max inside sphere = pi^2 / 2 ~ 4.93 Ha)
    e_grid = np.linspace(0.4, 3.0, 20)
    analytic_dos = np.sqrt(2.0 * e_grid) / (2.0 * np.pi**2)

    mesh_10, _, eigs_10 = _parabolic_mesh_and_eigs(10)
    mesh_16, _, eigs_16 = _parabolic_mesh_and_eigs(16)

    dos_lin_10 = compute_dos_tetra(eigs_10, e_grid, mesh_10.get_k_tetrahedra(), "tetra_linear")
    dos_opt_10 = compute_dos_tetra(eigs_10, e_grid, mesh_10.get_k_tetrahedra(), "tetra_opt")
    dos_opt_16 = compute_dos_tetra(eigs_16, e_grid, mesh_16.get_k_tetrahedra(), "tetra_opt")

    # Also verify compute_dos_tetra equals sum(compute_single_delta_weights)
    w_10 = compute_single_delta_weights(eigs_10, e_grid, mesh_10.get_k_tetrahedra(), "tetra_opt")
    assert np.allclose(dos_opt_10, w_10.sum(axis=(0, 1)), rtol=1e-13, atol=1e-14)

    err_lin_10 = np.linalg.norm(dos_lin_10 - analytic_dos)
    err_opt_10 = np.linalg.norm(dos_opt_10 - analytic_dos)
    err_opt_16 = np.linalg.norm(dos_opt_16 - analytic_dos)

    assert err_opt_10 < err_lin_10
    assert err_opt_16 < err_opt_10
    assert np.allclose(dos_opt_16, analytic_dos, rtol=0.02)


def test_parabolic_double_delta_nesting_analytic() -> None:
    # Test Pi(q, Ef) = 1 / (4 * pi^2 * q) for 0 < q < 2*kF inside BZ
    kf = 1.5  # ensures q + kF < pi for q = pi/2
    ef = 0.5 * kf**2
    n = 16
    mesh, kbz, eigs = _parabolic_mesh_and_eigs(n)
    eigs_centered = eigs - ef
    ik_20 = mesh.get_k_tetrahedra()

    # Test both on-plane (0.25, 0, 0) [shared-face symmetry] and off-plane (3/16, 0, 0)
    for target_q in (np.array([0.25, 0.0, 0.0]), np.array([3.0 / n, 0.0, 0.0])):
        iq = int(np.argmin(np.linalg.norm(kbz - target_q, axis=1)))
        q_cart = np.linalg.norm((kbz[iq] - np.rint(kbz[iq])) @ mesh.bvec)
        assert 0.0 < q_cart < 2.0 * kf
        assert q_cart + kf < np.pi  # Both spheres strictly inside BZ

        analytic_pi = 1.0 / (4.0 * np.pi**2 * q_cart)
        ekq = eigs_centered[mesh.ikq_map[iq]]
        pi_lin = float(
            np.sum(compute_dbldelta_weights_numba(eigs_centered, ekq, ik_20, "tetra_linear"))
        )
        pi_opt = float(
            np.sum(compute_dbldelta_weights_numba(eigs_centered, ekq, ik_20, "tetra_opt"))
        )

        assert abs(pi_lin - analytic_pi) < 0.03 * analytic_pi
        assert abs(pi_opt - analytic_pi) < 0.03 * analytic_pi
        assert abs(pi_opt - analytic_pi) <= abs(pi_lin - analytic_pi) + 1e-4


@pytest.mark.parametrize("ph_intmeth", ["gaussian", "tetra_opt"])
def test_spectral_sum_rule_and_q0_strategies(small_gstore_path: Path, ph_intmeth: str) -> None:
    # Compare integrated raw a2F(w) dw across Gaussian and phonon-tetrahedron schemes
    cfg_raw = EliashbergConfig(
        integration=IntegrationConfig(
            mode="fs",
            e_intmeth="tetra_opt",
            ph_intmeth=ph_intmeth,
            normalization="none",
            q0_strategy="skip",
        ),
        phgrid=GridConfig(-0.0005, 0.0025, 400, unit="Ha", smear=2e-5),
    )
    res_skip = Eliashberg(small_gstore_path, config=cfg_raw).compute()
    assert res_skip is not None
    assert np.all(np.isfinite(res_skip.a2f))

    cfg_fb = EliashbergConfig(
        integration=IntegrationConfig(
            mode="fs",
            e_intmeth="tetra_opt",
            ph_intmeth=ph_intmeth,
            normalization="ef",
            q0_strategy="gaussian_fallback",
            q0_smear=0.01,
        ),
        phgrid=GridConfig(-0.0005, 0.0025, 400, unit="Ha", smear=2e-5),
    )
    res_fb = Eliashberg(small_gstore_path, config=cfg_fb).compute()
    assert res_fb is not None
    assert np.all(np.isfinite(res_fb.a2f))
    assert res_fb.lambda_iso is not None and res_fb.lambda_iso > 0.0
    assert res_fb.omega_log is not None and res_fb.omega_log > 0.0

    # Integrated area should match lambda_iso relation roughly via sum rule:
    # int 2 * a2F(w) / w dw ≈ lambda_iso (exact as ph_smear -> 0 for modes above omega_cutoff)
    mask = res_fb.frequency > 5e-5
    lam_grid = float(
        np.trapezoid(2.0 * res_fb.a2f[mask] / res_fb.frequency[mask], res_fb.frequency[mask])
    )
    assert np.isclose(lam_grid, res_fb.lambda_iso, rtol=0.15)
