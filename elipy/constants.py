"""Physical constants, unit conversion factors, and default grid parameters."""

from scipy.constants import physical_constants as pc

Ha_eV: float = float(pc["hartree-electron volt relationship"][0])
eV_Ha: float = float(pc["electron volt-hartree relationship"][0])
THz_Ha: float = float(pc["hertz-hartree relationship"][0]) * 1e12
inv_cm_Ha: float = float(pc["inverse meter-hartree relationship"][0]) * 1e2

UNIT_TO_HA: dict[str, float] = {
    "Ha": 1.0,
    "eV": eV_Ha,
    "meV": eV_Ha * 1e-3,
    "THz": THz_Ha,
    "cm-1": inv_cm_Ha,
}

# Default electron grid parameters in Hartree
DEFAULT_EMIN: float = -0.4
DEFAULT_EMAX: float = 0.4
DEFAULT_ESMEAR: float = 0.01  # Ha
DEFAULT_EPOINTS: int = 50

# Default phonon grid parameters in Hartree
DEFAULT_PHSMEAR: float = 2e-5  # ~0.544 meV
DEFAULT_PHPOINTS: int = 100

# Small padding added above the highest phonon frequency when auto-building phgrid
PH_DELTA: float = eV_Ha * 1e-2  # 10 meV

# Acoustic mode cutoff in Hartree for exact per-mode lambda and omega_log sums
DEFAULT_OMEGA_CUTOFF: float = 1e-6
