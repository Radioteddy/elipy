"""Tests for physical constants and v0.2 configuration validation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import physical_constants as pc

from elipy.config import EliashbergConfig, GridConfig, IntegrationConfig, IOConfig
from elipy.constants import UNIT_TO_HA, THz_Ha


def test_thz_unit_conversion() -> None:
    expected = pc["hertz-hartree relationship"][0] * 1e12
    assert np.isclose(THz_Ha, expected, rtol=1e-14, atol=0.0)
    assert "THz" in UNIT_TO_HA
    assert "Thz" not in UNIT_TO_HA
    assert np.isclose(UNIT_TO_HA["THz"], expected, rtol=1e-14)


def test_grid_config_conversion_and_validation() -> None:
    g = GridConfig(-10.0, 10.0, 21, unit="meV", smear=2.0)
    g_ha = g.to_ha()
    assert g_ha.unit == "Ha"
    assert np.isclose(g_ha.emin, -10.0 * UNIT_TO_HA["meV"])
    assert np.isclose(g_ha.smear, 2.0 * UNIT_TO_HA["meV"])
    assert g.grid.shape == (21,)

    with pytest.raises(ValueError, match="Unsupported"):
        GridConfig(-1.0, 1.0, 10, unit="Ry")
    with pytest.raises(ValueError, match="npoints"):
        GridConfig(-1.0, 1.0, 0)
    with pytest.raises(ValueError, match="emax"):
        GridConfig(1.0, -1.0, 10)
    with pytest.raises(ValueError, match="smear"):
        GridConfig(-1.0, 1.0, 10, smear=0.0)


def test_integration_config_validation() -> None:
    cfg = IntegrationConfig(mode="fs", e_intmeth="tetra_opt")
    assert cfg.effective_normalization == "ef"

    cfg_ew = IntegrationConfig(mode="ew", e_intmeth="tetra_opt")
    assert cfg_ew.effective_normalization == "none"

    with pytest.raises(ValueError, match="Invalid mode"):
        IntegrationConfig(mode="bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="only supported for mode='fs'"):
        IntegrationConfig(mode="eew", tetra_backend="libtetrabz")

    with pytest.raises(ValueError, match="tetra_opt"):
        IntegrationConfig(mode="fs", e_intmeth="tetra_linear", tetra_backend="libtetrabz")

    with pytest.raises(ValueError, match="normalization='eps'"):
        IntegrationConfig(mode="fs", normalization="eps")


def test_eliashberg_config_validation() -> None:
    with pytest.raises(ValueError, match="egrid must be provided"):
        EliashbergConfig(integration=IntegrationConfig(mode="ew"))

    with pytest.raises(ValueError, match="egrid.smear"):
        EliashbergConfig(
            integration=IntegrationConfig(mode="ew", e_intmeth="gaussian"),
            egrid=GridConfig(-0.1, 0.1, 11, smear=None),
        )

    with pytest.raises(ValueError, match="fs_smear"):
        EliashbergConfig(integration=IntegrationConfig(mode="fs", e_intmeth="gaussian"))

    # Valid fs + gaussian via fs_smear without needing an egrid
    ok = EliashbergConfig(
        integration=IntegrationConfig(mode="fs", e_intmeth="gaussian", fs_smear=0.01),
        io=IOConfig(q_chunk_size=2),
    )
    assert np.isclose(ok.effective_fs_smear_ha, 0.01)
