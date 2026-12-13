"""Configuration dataclasses for elipy v0.2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .constants import (
    DEFAULT_ESMEAR,
    DEFAULT_OMEGA_CUTOFF,
    DEFAULT_PHPOINTS,
    DEFAULT_PHSMEAR,
    UNIT_TO_HA,
)
from .integration.adaptive import DEFAULT_ADAPTIVE_FACTOR, DEFAULT_ADAPTIVE_MIN_SMEAR

Mode = Literal["fs", "ew", "eew"]
IntMethod = Literal["gaussian", "gaussian_adaptive", "tetra_linear", "tetra_opt"]
TetraBackend = Literal["numba", "libtetrabz"]
Normalization = Literal["auto", "none", "ef", "eps"]
Q0Strategy = Literal["gaussian_fallback", "skip"]

_VALID_MODES = ("fs", "ew", "eew")
_VALID_INTMETHS = ("gaussian", "gaussian_adaptive", "tetra_linear", "tetra_opt")
_VALID_PH_INTMETHS = ("gaussian", "tetra_linear", "tetra_opt")
_VALID_BACKENDS = ("numba", "libtetrabz")
_VALID_NORMS = ("auto", "none", "ef", "eps")
_VALID_Q0_STRATEGIES = ("gaussian_fallback", "skip")


def _validate_unit(unit: str, name: str = "unit") -> float:
    if unit not in UNIT_TO_HA:
        valid = ", ".join(sorted(UNIT_TO_HA))
        raise ValueError(f"Unsupported {name} {unit!r}; expected one of: {valid}")
    return UNIT_TO_HA[unit]


@dataclass(frozen=True)
class GridConfig:
    """Uniform 1D energy or frequency grid definition."""

    emin: float
    emax: float
    npoints: int
    unit: str = "Ha"
    smear: float | None = None

    def __post_init__(self) -> None:
        _validate_unit(self.unit, "grid unit")
        if self.npoints < 1:
            raise ValueError(f"npoints must be >= 1, got {self.npoints}")
        if self.emax < self.emin:
            raise ValueError(f"emax ({self.emax}) must be >= emin ({self.emin})")
        if self.npoints == 1 and self.emax != self.emin:
            raise ValueError("npoints == 1 requires emin == emax")
        if self.smear is not None and self.smear <= 0.0:
            raise ValueError(f"smear must be > 0 when provided, got {self.smear}")

    @property
    def factor_to_ha(self) -> float:
        return UNIT_TO_HA[self.unit]

    @property
    def emin_ha(self) -> float:
        return float(self.emin) * self.factor_to_ha

    @property
    def emax_ha(self) -> float:
        return float(self.emax) * self.factor_to_ha

    @property
    def smear_ha(self) -> float | None:
        if self.smear is None:
            return None
        return float(self.smear) * self.factor_to_ha

    @property
    def grid(self) -> np.ndarray:
        """Return grid points in Hartree."""
        return np.linspace(self.emin_ha, self.emax_ha, self.npoints, dtype=np.float64)

    def to_ha(self) -> GridConfig:
        """Return an equivalent GridConfig expressed in Hartree."""
        if self.unit == "Ha":
            return self
        return GridConfig(
            emin=self.emin_ha,
            emax=self.emax_ha,
            npoints=self.npoints,
            unit="Ha",
            smear=self.smear_ha,
        )


@dataclass(frozen=True)
class IntegrationConfig:
    """Integration method, backend, normalization, and q=0 settings."""

    mode: Mode = "fs"
    e_intmeth: IntMethod = "tetra_opt"
    ph_intmeth: IntMethod = "gaussian"
    tetra_backend: TetraBackend = "numba"
    normalization: Normalization = "auto"
    q0_strategy: Q0Strategy = "gaussian_fallback"
    q0_smear: float | None = None
    q0_smear_unit: str = "Ha"
    fs_smear: float | None = None
    fs_smear_unit: str = "Ha"
    omega_cutoff: float = DEFAULT_OMEGA_CUTOFF
    num_threads: int | None = None
    gaussian_cache_mb: float = 1024.0
    adaptive_factor: float = DEFAULT_ADAPTIVE_FACTOR
    adaptive_min_smear: float | None = None
    adaptive_min_smear_unit: str = "Ha"

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"Invalid mode {self.mode!r}; expected one of {_VALID_MODES}")
        if self.e_intmeth not in _VALID_INTMETHS:
            raise ValueError(
                f"Invalid e_intmeth {self.e_intmeth!r}; expected one of {_VALID_INTMETHS}"
            )
        if self.ph_intmeth not in _VALID_PH_INTMETHS:
            raise ValueError(
                f"Invalid ph_intmeth {self.ph_intmeth!r}; expected one of {_VALID_PH_INTMETHS}"
            )
        if self.tetra_backend not in _VALID_BACKENDS:
            raise ValueError(
                f"Invalid tetra_backend {self.tetra_backend!r}; expected one of {_VALID_BACKENDS}"
            )
        if self.normalization not in _VALID_NORMS:
            raise ValueError(
                f"Invalid normalization {self.normalization!r}; expected one of {_VALID_NORMS}"
            )
        if self.q0_strategy not in _VALID_Q0_STRATEGIES:
            raise ValueError(
                f"Invalid q0_strategy {self.q0_strategy!r}; expected one of {_VALID_Q0_STRATEGIES}"
            )
        _validate_unit(self.q0_smear_unit, "q0_smear_unit")
        _validate_unit(self.fs_smear_unit, "fs_smear_unit")
        if self.q0_smear is not None and self.q0_smear <= 0.0:
            raise ValueError(f"q0_smear must be > 0, got {self.q0_smear}")
        if self.fs_smear is not None and self.fs_smear <= 0.0:
            raise ValueError(f"fs_smear must be > 0, got {self.fs_smear}")
        if self.omega_cutoff < 0.0:
            raise ValueError(f"omega_cutoff must be >= 0, got {self.omega_cutoff}")
        if self.num_threads is not None and self.num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {self.num_threads}")
        if self.gaussian_cache_mb < 0.0:
            raise ValueError(f"gaussian_cache_mb must be >= 0, got {self.gaussian_cache_mb}")
        if self.adaptive_factor <= 0.0:
            raise ValueError(f"adaptive_factor must be > 0, got {self.adaptive_factor}")
        _validate_unit(self.adaptive_min_smear_unit, "adaptive_min_smear_unit")
        if self.adaptive_min_smear is not None and self.adaptive_min_smear <= 0.0:
            raise ValueError(f"adaptive_min_smear must be > 0, got {self.adaptive_min_smear}")

        if self.mode == "fs" and self.normalization == "eps":
            raise ValueError("normalization='eps' is not valid for mode='fs'; use 'ef' or 'none'")

        if self.tetra_backend == "libtetrabz":
            if self.mode != "fs":
                raise ValueError(
                    "tetra_backend='libtetrabz' is only supported for mode='fs'; "
                    "use tetra_backend='numba' for energy-resolved 'ew'/'eew' modes"
                )
            if self.e_intmeth != "tetra_opt":
                raise ValueError(
                    "tetra_backend='libtetrabz' only supports e_intmeth='tetra_opt'"
                )

    @property
    def is_tetra(self) -> bool:
        """True when the electron double delta uses tetrahedra (q=0 needs special care)."""
        return self.e_intmeth in ("tetra_linear", "tetra_opt")

    @property
    def adaptive_min_smear_ha(self) -> float:
        if self.adaptive_min_smear is None:
            return DEFAULT_ADAPTIVE_MIN_SMEAR
        return float(self.adaptive_min_smear) * UNIT_TO_HA[self.adaptive_min_smear_unit]

    @property
    def effective_normalization(self) -> Literal["none", "ef", "eps"]:
        if self.normalization == "auto":
            return "ef" if self.mode == "fs" else "none"
        return self.normalization

    @property
    def q0_smear_ha(self) -> float | None:
        if self.q0_smear is None:
            return None
        return float(self.q0_smear) * UNIT_TO_HA[self.q0_smear_unit]

    @property
    def fs_smear_ha(self) -> float | None:
        if self.fs_smear is None:
            return None
        return float(self.fs_smear) * UNIT_TO_HA[self.fs_smear_unit]


@dataclass(frozen=True)
class IOConfig:
    """I/O streaming settings for GSTORE slab reads."""

    q_chunk_size: int = 4

    def __post_init__(self) -> None:
        if self.q_chunk_size < 1:
            raise ValueError(f"q_chunk_size must be >= 1, got {self.q_chunk_size}")


@dataclass(frozen=True)
class EliashbergConfig:
    """Top-level configuration for an Eliashberg calculation."""

    integration: IntegrationConfig = field(default_factory=IntegrationConfig)
    egrid: GridConfig | None = None
    e1grid: GridConfig | None = None
    phgrid: GridConfig | None = None
    ph_smear: float = DEFAULT_PHSMEAR
    ph_npoints: int = DEFAULT_PHPOINTS
    ph_unit: str = "Ha"
    io: IOConfig = field(default_factory=IOConfig)

    def __post_init__(self) -> None:
        _validate_unit(self.ph_unit, "ph_unit")
        if self.ph_npoints < 1:
            raise ValueError(f"ph_npoints must be >= 1, got {self.ph_npoints}")
        if self.ph_smear <= 0.0:
            raise ValueError(f"ph_smear must be > 0, got {self.ph_smear}")

        mode = self.integration.mode
        e_intmeth = self.integration.e_intmeth

        if mode in ("ew", "eew"):
            if self.egrid is None:
                raise ValueError(f"egrid must be provided for mode={mode!r}")
            if e_intmeth == "gaussian" and self.egrid.smear is None:
                raise ValueError("egrid.smear must be set when e_intmeth='gaussian'")
            if mode == "eew" and self.e1grid is not None and e_intmeth == "gaussian":
                if self.e1grid.smear is None:
                    raise ValueError("e1grid.smear must be set when e_intmeth='gaussian'")
        else:
            # mode == "fs"
            if e_intmeth == "gaussian":
                has_fs_smear = self.integration.fs_smear is not None
                has_egrid_smear = self.egrid is not None and self.egrid.smear is not None
                if not (has_fs_smear or has_egrid_smear):
                    raise ValueError(
                        "Gaussian Fermi-surface calculation requires integration.fs_smear "
                        "or egrid.smear to be set"
                    )

        if self.phgrid is not None and self.integration.ph_intmeth == "gaussian":
            if self.phgrid.smear is None:
                raise ValueError("phgrid.smear must be set when phgrid is given with Gaussian")

    @property
    def effective_e1grid(self) -> GridConfig | None:
        if self.integration.mode != "eew":
            return None
        return self.e1grid if self.e1grid is not None else self.egrid

    @property
    def effective_fs_smear_ha(self) -> float | None:
        if self.integration.fs_smear_ha is not None:
            return self.integration.fs_smear_ha
        if self.egrid is not None and self.egrid.smear_ha is not None:
            return self.egrid.smear_ha
        return None

    @property
    def effective_q0_smear_ha(self) -> float:
        if self.integration.q0_smear_ha is not None:
            return self.integration.q0_smear_ha
        if self.integration.fs_smear_ha is not None:
            return self.integration.fs_smear_ha
        if self.egrid is not None and self.egrid.smear_ha is not None:
            return self.egrid.smear_ha
        return DEFAULT_ESMEAR

    @property
    def effective_ph_smear_ha(self) -> float:
        if self.phgrid is not None and self.phgrid.smear_ha is not None:
            return self.phgrid.smear_ha
        return float(self.ph_smear) * UNIT_TO_HA[self.ph_unit]
