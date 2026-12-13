"""Minimal v0.2 example computing Fermi-surface and energy-resolved a2F for Al."""

from pathlib import Path

from elipy import Eliashberg, EliashbergConfig, GridConfig, IntegrationConfig

DATA_DIR = Path(__file__).resolve().parent / "indata"
GSTORE_PATH = DATA_DIR / "GSTORE_small.nc"


def main() -> None:
    # 1. Fermi-surface Eliashberg function a2F(w) with Kawamura optimized tetrahedra
    fs_config = EliashbergConfig(
        integration=IntegrationConfig(
            mode="fs",
            e_intmeth="tetra_opt",
            ph_intmeth="gaussian",
            normalization="ef",
        ),
        ph_smear=2.0,
        ph_npoints=400,
        ph_unit="meV",
    )
    res_fs = Eliashberg(
        GSTORE_PATH,
        config=fs_config,
        out_file=Path("eliashberg_fs.nc"),
    ).compute()

    if res_fs is not None:
        print(
            f"[FS tetra_opt] N_spin(E_F)={res_fs.dos_ef_per_spin:.4f} states/Ha/spin, "
            f"lambda={res_fs.lambda_iso:.4f}, omega_log={res_fs.omega_log * 1e3:.4f} mHa"
        )

    # 2. Energy-resolved a2F(e, w) with BLAS Gaussian smearing
    ew_config = EliashbergConfig(
        integration=IntegrationConfig(
            mode="ew",
            e_intmeth="gaussian",
            ph_intmeth="gaussian",
            normalization="none",
        ),
        egrid=GridConfig(-0.4, 0.4, 200, unit="Ha", smear=0.01),
        ph_smear=2.0,
        ph_npoints=400,
        ph_unit="meV",
    )
    Eliashberg(
        GSTORE_PATH,
        config=ew_config,
        out_file=Path("eliashberg_ew.nc"),
    ).compute()


if __name__ == "__main__":
    main()
