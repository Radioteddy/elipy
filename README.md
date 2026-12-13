# Elipy

Post-processing tool for **ABINIT** ($\ge 9.8.1$, `optdriver 7`, `eph_task 11`) `GSTORE.nc` electron-phonon coupling files to compute Fermi-surface and energy-resolved Eliashberg spectral functions $\alpha^2 F(\omega)$, $\alpha^2 F(\epsilon, \omega)$, and $\alpha^2 F(\epsilon, \epsilon', \omega)$ using `uv`, Numba, BLAS, and optional `mpi4py` / `libtetrabz`.

## Physics & Theory

### 1. Energy-Resolved Eliashberg Spectral Kernel

For a spin-unpolarized periodic crystal in Hartree atomic units, `elipy` evaluates the unnormalized electron-energy-resolved Eliashberg spectral function:

$$\alpha^2 F(\epsilon, \epsilon', \omega) = \frac{1}{N_{\mathbf{k}} N_{\mathbf{q}}} \sum_{\mathbf{k}\mathbf{q}mn\nu} \left| g_{mn\nu}(\mathbf{k}, \mathbf{q}) \right|^2 \delta(\epsilon_{n\mathbf{k}} - \epsilon)\, \delta(\epsilon_{m\mathbf{k+q}} - \epsilon')\, \delta(\omega_{\mathbf{q}\nu} - \omega)$$

where:

- $g_{mn\nu}(\mathbf{k}, \mathbf{q}) = \langle m, \mathbf{k}+\mathbf{q} | \Delta_{\mathbf{q}\nu} V_{\text{KS}} | n, \mathbf{k} \rangle$ is the electron-phonon deformation-potential matrix element (in $\text{Ha}$),
- $\epsilon_{n\mathbf{k}}$ are Kohn-Sham electronic eigenvalues (in $\text{Ha}$) shifted so that the Fermi energy is at $\epsilon_F = 0$,
- $\omega_{\mathbf{q}\nu}$ are phonon frequencies (in $\text{Ha}$) at wavevector $\mathbf{q}$ and branch $\nu$,
- $N_{\mathbf{k}}$ and $N_{\mathbf{q}}$ are the numbers of $\mathbf{k}$- and $\mathbf{q}$-points in the full Brillouin zone (BZ).

Because $|g|^2$ has dimensions of $\text{Ha}^2$ and each Dirac delta has dimensions of $\text{Ha}^{-1}$, the unnormalized $\alpha^2 F(\epsilon, \epsilon', \omega)$ has units of $\text{Ha}^{-1}$.

### 2. Per-Spin Electronic DOS & Spin-Factor Convention

The **per-spin** electronic density of states (DOS) is computed over all bands stored in `eigenvalues`:

$$N_{\text{spin}}(\epsilon) = \frac{1}{N_{\mathbf{k}}} \sum_{\mathbf{k}n} \delta(\epsilon_{n\mathbf{k}} - \epsilon)$$

with units of $\text{states} / \text{Ha} / \text{spin} / \text{unit cell}$. In spin-unpolarized systems, the total DOS is $N_{\text{tot}}(\epsilon) = 2 N_{\text{spin}}(\epsilon)$, so dividing the unnormalized $\alpha^2 F$ by $N_{\text{spin}}(E_F)$ is identical to $\frac{2}{N_{\text{tot}}(E_F)} \alpha^2 F$:

$$\alpha^2 F_{\text{norm}}(\omega) = \frac{\alpha^2 F(0, 0, \omega)}{N_{\text{spin}}(E_F)} = \frac{2}{N_{\text{tot}}(E_F)} \alpha^2 F(0, 0, \omega)$$

Starting in v0.2, `elipy` removes the ambiguous factor-of-2 prefactor from the unnormalized function (`normalization="none"`) and explicitly exposes the per-spin DOS (`dos_per_spin` and `dos_ef_per_spin`) alongside selectable normalizations.

### 3. Operating Modes & Normalization

| `mode` | Definition | Physical Application | Default `normalization` (`"auto"`) |
| :--- | :--- | :--- | :--- |
| `"fs"` | $\alpha^2 F(0, 0, \omega) / N_{\text{spin}}(E_F) \equiv \alpha^2 F(\omega) / N_{\text{spin}}(E_F)$ | Isotropic Migdal-Eliashberg superconductivity, $\lambda$, $\omega_{\log}$ | `"ef"` (dimensionless) |
| `"ew"` | $\alpha^2 F(\epsilon, \epsilon, \omega) / N(\cdot) \equiv \alpha^2 F(\epsilon, \omega) / N(\cdot)$ | Quasi-elastic / two-temperature electron-phonon coupling ($\hbar\omega \ll \epsilon - E_F$) |`"none"` (`Ha^-1`; `"ef"` or `"eps"` optional)| |  |
| `"eew"` | $\alpha^2 F(\epsilon, \epsilon', \omega) / N(\cdot)$ | Full inelastic hot-carrier & energy-resolved electron-phonon scattering | `"none"` (`Ha^-1`; `"ef"` or `"eps"` optional) |

When `normalization="eps"` is selected in `"ew"` or `"eew"` mode, $\alpha^2 F$ is divided by $N_{\text{spin}}(\epsilon)$ (and safely set to $0$ where $N_{\text{spin}}(\epsilon) \le 0$).

### 4. Isotropic Coupling $\lambda$ and $\omega_{\log}$ (`mode="fs"`)

Defining the mode-resolved Fermi-surface coupling kernel

$$I_{\mathbf{q}\nu} = \frac{1}{N_{\mathbf{k}}} \sum_{\mathbf{k}mn} \left| g_{mn\nu}(\mathbf{k}, \mathbf{q}) \right|^2 \delta(\epsilon_{n\mathbf{k}})\, \delta(\epsilon_{m\mathbf{k+q}}), \qquad \gamma_{\mathbf{q}\nu} = 2\pi \omega_{\mathbf{q}\nu} I_{\mathbf{q}\nu}$$

the Fermi-surface Eliashberg function is $\alpha^2 F(\omega) = \frac{1}{N_{\text{spin}}(E_F) N_{\mathbf{q}}} \sum_{\mathbf{q}\nu} I_{\mathbf{q}\nu}\, \delta(\omega_{\mathbf{q}\nu} - \omega)$. To avoid $1/\omega$ singularities near $\omega = 0$ and spurious Gaussian tail leakage into $\omega \le 0$, `elipy` computes $\lambda$ and $\omega_{\log}$ directly from exact per-mode sums above an acoustic frequency cutoff $\omega_{\text{cut}}$:

$$\lambda = 2 \int_0^\infty \frac{\alpha^2 F(\omega)}{\omega}\, d\omega = \frac{1}{N_{\text{spin}}(E_F) N_{\mathbf{q}}} \sum_{\mathbf{q}\nu:\, \omega_{\mathbf{q}\nu} > \omega_{\text{cut}}} \frac{2 I_{\mathbf{q}\nu}}{\omega_{\mathbf{q}\nu}}$$

$$\omega_{\log} = \exp\!\left(\frac{2}{\lambda} \int_0^\infty \frac{\alpha^2 F(\omega)}{\omega} \ln\omega\, d\omega\right) = \exp\!\left(\frac{1}{\lambda N_{\text{spin}}(E_F) N_{\mathbf{q}}} \sum_{\mathbf{q}\nu:\, \omega_{\mathbf{q}\nu} > \omega_{\text{cut}}} \frac{2 I_{\mathbf{q}\nu} \ln\omega_{\mathbf{q}\nu}}{\omega_{\mathbf{q}\nu}}\right)$$

### 5. Brillouin-Zone Integration Methods

The unnormalized spectral function factorizes naturally over phonon wavevectors:

$$\alpha^2 F(\epsilon, \epsilon', \omega) = \sum_{\mathbf{q}\nu} w^{\text{ph}}_{\mathbf{q}\nu}(\omega)\, I_{\mathbf{q}\nu}(\epsilon, \epsilon')$$

where $w^{\text{ph}}_{\mathbf{q}\nu}(\omega)$ already includes $1/N_{\mathbf{q}}$ and $I_{\mathbf{q}\nu}(\epsilon, \epsilon')$ includes $1/N_{\mathbf{k}}$. This enables embarrassingly parallel round-robin distribution of $\mathbf{q}$-points across MPI ranks with streamed per-$\mathbf{q}$ slab reads from `GSTORE.nc`.

- **Kawamura Double-Delta Tetrahedron (`e_intmeth="tetra_opt"` [default] or `"tetra_linear"`)**:
  - Subdivides each reciprocal-space subcell along its shortest main diagonal into 6 tetrahedra.
  - For `tetra_opt`, applies Kawamura, Gohda, and Tsuneyuki's 3rd-order polynomial least-squares leveling ($4 \times 20$ stencil matrix $\mathbf{P}$, *Phys. Rev. B* **89**, 094515, 2014) to eliminate systematic convexity/concavity errors while preserving analytical integrability.
  - Evaluates the double-delta integral via two-step geometric slicing: cutting iso-energy triangles $\epsilon_{n\mathbf{k}} = \epsilon$ inside each tetrahedron, then integrating $\delta(\epsilon_{m\mathbf{k+q}} - \epsilon')$ along the intersection line segments on each triangle, using symmetric half-weighting when an entire triangle edge lies on $\epsilon' = 0$ across a shared tetrahedron face.
  - **$\mathbf{q} = \mathbf{0}$ Exact-Nesting Guard**: At $\mathbf{q} = \mathbf{0}$ (modulo $\mathbf{G}$), intraband terms satisfy $\epsilon_{n\mathbf{k}+\mathbf{q}} = \epsilon_{n\mathbf{k}}$, making the double-delta integral singular. Following ABINIT (`m_gstore.F90`), `elipy` intercepts $\mathbf{q} = \mathbf{0}$ via `q0_strategy="gaussian_fallback"` (default) or `"skip"`.
  - Native Numba-JIT (`tetra_backend="numba"`) supports `"fs"`, `"ew"`, and `"eew"` with optional intra-rank `prange` threading (`num_threads`). For `mode="fs"` with `tetra_opt`, `tetra_backend="libtetrabz"` can also be selected when `libtetrabz` is installed.
- **Phonon Frequency Integration (`ph_intmeth`)**: Supports both `"gaussian"` smearing and single-delta Kawamura tetrahedron integration (`"tetra_linear"`, `"tetra_opt"`) over the $\mathbf{q}$-mesh.
- **Adaptive Gaussian (`e_intmeth="gaussian_adaptive"`)**: Same BLAS engine, but every state gets its own width $\sigma_{n\mathbf{k}}$ = `adaptive_factor` (default 1) $\times$ the standard deviation of $\epsilon_n$ over the $\mathbf{k}$-mesh cell centred at $\mathbf{k}$ (in the spirit of Yates *et al.*, *Phys. Rev. B* **75**, 195121, 2007). It is evaluated from periodic central differences along the three mesh steps, using a local quadratic model, so no band velocities are needed in `GSTORE.nc`:
  $$\sigma_{n\mathbf{k}}^2 = a^2 \Big[\sum_i \Big(\frac{d_i^2}{12} + \frac{c_{ii}^2}{720}\Big) + \sum_{i<j} \frac{c_{ij}^2}{144}\Big],$$
  where $d_i$, $c_{ii}$ and $c_{ij}$ are the first, second and mixed differences of $\epsilon_{n\mathbf{k}}$ per mesh step. The curvature terms keep $\sigma$ finite at band extrema and saddle points, and `adaptive_min_smear` (default $10^{-6}$ Ha) protects exactly flat bands. The DOS used for normalization is computed with the same widths. No smearing width has to be chosen, and $\mathbf{q} = \mathbf{0}$ needs no special treatment. It requires the same regular $\mathbf{k}$-mesh as the tetrahedra.
- **BLAS Matrix-Multiply Gaussian (`e_intmeth="gaussian"`)**: Evaluates pruned ($\pm 8\sigma$) electron weight matrices and the sums over $(\mathbf{k}, n, m)$ via batched matrix multiplication (`DGEMM`), streamed over blocks of $\mathbf{k}$-points. The full $(N_\mathbf{k}, N_b, N_\epsilon)$ weight tensors are cached only while they fit in `IntegrationConfig.gaussian_cache_mb` (default 1024 MiB per tensor and MPI rank); larger ones are rebuilt block by block, so memory stays bounded by the block size (~16 MiB) at a small extra cost.

### 6. Choosing `e_intmeth`: Adaptive Smearing vs. Tetrahedra

`tetra_opt` remains the default. At a given $\mathbf{k}$-mesh, which is the expensive input from ABINIT, it is clearly the most accurate method. `gaussian_adaptive` replaces fixed-width smearing when a smearing method is wanted.

The table compares methods on a generic anisotropic two-band tight-binding model with a skewed reciprocal lattice. The quantity is $\lambda(\epsilon) \propto \sum_{\mathbf{q}\nu} 2 I_{\mathbf{q}\nu}(\epsilon)/\omega_{\mathbf{q}\nu}$ over all 63 $\mathbf{q} \neq 0$ of a $4^3$ mesh, at 7 energies within ±30 mHa of $E_F$. The reference is `tetra_opt` on $64^3$, converged to 1% against $48^3$. Each entry is the maximum relative error over the energies:

| $\mathbf{k}$-mesh | `tetra_opt` | `tetra_linear` | `gaussian_adaptive` | `gaussian`, $\sigma$ = 4 mHa |
|---|---|---|---|---|
| $8^3$  | 7.3% | 29% | 9.9% | 35% |
| $12^3$ | 3.2% | 15% | 5.9% | 19% |
| $16^3$ | 0.9% | 6.9% | 3.0% | 13% |
| $24^3$ | 1.0% | 3.5% | 2.3% | 13% |
| $32^3$ | 0.4% | 1.0% | 3.6% | 14% |

Adaptive smearing is uniform in energy and needs no width to be tuned. A single fixed width cannot suit all energies, and $a = 1$ was the best prefactor at every mesh. Adaptive smearing does level off at a 2–4% bias, while `tetra_opt` keeps converging. Per $\mathbf{q}$-point, adaptive smearing is 8–19x faster in `fs` mode and 1–3x faster for `ew` (41 energies), with equal thread counts. End to end, with GSTORE reading and set-up included (24³ $\mathbf{k}$, 4 bands, 9 branches), it was 1.5–2.3x faster in `fs` mode and on par or slower for `ew` on 16 threads. That gain does not offset a 3–10x larger error at a fixed mesh, so it is not the default. The model is part of the test suite (`tests/test_adaptive_smearing.py`).

## Current Scope & Limitations

- Spin-unpolarized calculations only (`nsppol == 1`, single `gqk_spin1` group).
- Full-BZ `GSTORE.nc` grids only (`gstore_kzone == "bz"`, `gstore_qzone == "bz"`, `gstore_kfilter == "none"`, identity `glob2bz` maps), with explicit validation of `gstore_done_qbz_spin` and band window offsets (`bstart` / `gstore_brange_*`).
- Tetrahedron integration requires a diagonal `kptrlatt` with `nshiftk == 1` (and a complete regular $\mathbf{q}$-mesh when `ph_intmeth` is tetrahedral).
- Adaptive smearing (`gaussian_adaptive`) needs a diagonal `kptrlatt` with `nshiftk == 1`, like the tetrahedra; it is available for the electron double delta only (`ph_intmeth` stays `gaussian` or tetrahedral).

## Installation (`uv`)

`elipy` uses [`uv`](https://docs.astral.sh/uv/) for project and environment management (Python $\ge 3.10$):

```bash
git clone https://github.com/Radioteddy/elipy.git
cd elipy

# Core installation
uv sync

# With MPI support (mpi4py) and dev tools
uv sync --extra mpi --group dev

# Optional libtetrabz runtime backend (requires a C compiler)
uv sync --extra libtetrabz
```

`libtetrabz` is published only as a C-extension source distribution. On Linux/macOS any system C compiler works. On Windows it needs the MSVC Build Tools, and setuptools may not find them by itself: run the command from an "x64 Native Tools Command Prompt for VS" (or after `vcvarsall.bat x64`) with `set DISTUTILS_USE_SDK=1`. The libtetrabz cross-validation tests are skipped when the package is not installed.

Or install into an existing environment with `uv pip`:

```bash
uv pip install elipy
uv pip install "elipy[mpi]"
```

## Quick Start (v0.2 API)

```python
from elipy import Eliashberg, EliashbergConfig, GridConfig, IntegrationConfig

# 1. Fermi-surface a2F(w), lambda, and omega_log via Kawamura optimized tetrahedra
cfg_fs = EliashbergConfig(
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
res = Eliashberg("example/indata/GSTORE_small.nc", config=cfg_fs, out_file="a2f_fs.nc").compute()

# 2. Diagonal energy-resolved a2F(e, w)
cfg_ew = EliashbergConfig(
    integration=IntegrationConfig(mode="ew", e_intmeth="tetra_opt", normalization="none"),
    egrid=GridConfig(-0.4, 0.4, 200, unit="Ha"),
    ph_smear=2.0,
    ph_npoints=400,
    ph_unit="meV",
)
Eliashberg("example/indata/GSTORE_small.nc", config=cfg_ew, out_file="a2f_ew.nc").compute()

# 3. Full energy-resolved a2F(e, e', w)
cfg_eew = EliashbergConfig(
    integration=IntegrationConfig(mode="eew", e_intmeth="tetra_opt", normalization="none"),
    egrid=GridConfig(-0.4, 0.4, 100, unit="Ha"),
    e1grid=GridConfig(-0.4, 0.4, 100, unit="Ha"),
    ph_smear=2.0,
    ph_npoints=400,
    ph_unit="meV",
)
Eliashberg("example/indata/GSTORE_small.nc", config=cfg_eew, out_file="a2f_eew.nc").compute()

# 4. Adaptive Gaussian smearing (no width to choose; tetra_opt stays the default)
cfg_ad = EliashbergConfig(
    integration=IntegrationConfig(mode="fs", e_intmeth="gaussian_adaptive", adaptive_factor=1.0),
    ph_smear=2.0,
    ph_npoints=400,
    ph_unit="meV",
)
Eliashberg("example/indata/GSTORE_small.nc", config=cfg_ad, out_file="a2f_fs_adaptive.nc").compute()
```

### Executing with MPI

```bash
mpiexec -n 4 uv run python example/epc.py
```

## Output NetCDF4 Schema

All output variables are stored in Hartree atomic units (`Ha`) unless dimensionless:

| Variable | Dimensions | Description |
| :--- | :--- | :--- |
| `fermi_energy` | scalar | Electronic Fermi level $E_F$ (`Ha`) |
| `dos_ef_per_spin` | scalar | Per-spin DOS at Fermi level $N_{\text{spin}}(E_F)$ (`states / Ha / spin / cell`) |
| `frequency` | `(n_omega,)` | Phonon frequency grid $\omega$ (`Ha`) |
| `energy` | `(n_eps,)` | Electron energy grid $\epsilon$ relative to $E_F$ (`ew`, `eew`) |
| `energy_pr` | `(n_eps_pr,)` | Final electron energy grid $\epsilon'$ relative to $E_F$ (`eew`) |
| `dos_per_spin` | `(n_eps,)` | Per-spin DOS $N_{\text{spin}}(\epsilon)$ (`ew`, `eew`) |
| `a2f` | `(n_omega,)` / `(n_eps, n_omega)` / `(n_eps, n_eps_pr, n_omega)` | Eliashberg function (`dimensionless` if normalized, `Ha^-1` if `"none"`) |
| `lambda_iso` | scalar | Exact per-mode isotropic coupling $\lambda$ (`fs`) |
| `omega_log` | scalar | Exact per-mode logarithmic average frequency $\omega_{\log}$ (`Ha`, `fs`) |

Global attributes record `elipy_version`, `mode`, `e_intmeth`, `ph_intmeth`, `tetra_backend`, `normalization`, `dos_convention="per_spin"`, `q0_strategy`, `omega_cutoff`, and `source_file`.

## Testing & Linting

```bash
uv run pytest -v
uv run ruff check elipy tests example
```

## Authors

[Fedor Akhmetov](https://github.com/Radioteddy)

## Version History

- **0.2.3**
  - New `e_intmeth="gaussian_adaptive"`: per-state widths from the band-energy variance over each $\mathbf{k}$-mesh cell (`adaptive_factor`, `adaptive_min_smear`), used for the double delta and the DOS, in all modes. It is validated against `tetra_opt` on a tight-binding model (see "Choosing `e_intmeth`"). It is not the default: `tetra_opt` is more accurate at a given mesh, and the end-to-end speed gain is modest.
  - Tetrahedron corner energies are levelled by a threaded Numba kernel that reads through the $\mathbf{k}\to\mathbf{k+q}$ map directly, without the NumPy gather/einsum copy. This lowers the per-$\mathbf{q}$ cost of `tetra_opt` 2–3x single-threaded and up to 5x on 16 threads (24³–32³ meshes). `num_threads` now also bounds this kernel; it defaults to 1 thread, which is safe with many MPI ranks per node.

- **0.2.2**
  - Gaussian engine: electron weights are streamed over $\mathbf{k}$-blocks with an optional cache (`gaussian_cache_mb`), removing the dense $(N_\mathbf{k}, N_b, N_\epsilon)$ copies and per-branch temporaries (one $\mathbf{q}$-point on an 8000-$\mathbf{k}$, 600-energy test: 40 MB peak instead of ~300 MB of temporaries on top of two 154 MB cached tensors). The DOS is also accumulated block-wise.
  - The $\alpha^2F$ accumulation of all engines is one in-place `DGEMM` per $\mathbf{q}$-point instead of an $N_\epsilon N_{\epsilon'} N_\omega$ temporary per $(\mathbf{q}, \nu)$ (`eew` Gaussian is ~3.5x faster on the bundled example).
  - The tetrahedron corner energies at $\mathbf{k}$ are computed once per run instead of once per $\mathbf{q}$-chunk.
  - Corrected the author e-mail in `pyproject.toml`.

- **0.2.1**
  - MPI runs now abort all ranks (`MPI_Abort`) when any rank raises, instead of leaving the other ranks blocked in the final reduction until the job's wall-time limit.
  - `num_threads` larger than Numba's thread pool (`NUMBA_NUM_THREADS`) is clamped with a warning instead of failing inside the calculation.
  - The k+q mapping for non-diagonal `kptrlatt` / multi-shift meshes uses a periodic KD-tree (O(Nk log Nk) time, O(Nk) memory) instead of an O(Nk²)-memory brute-force search.
  - The libtetrabz cross-validation now also covers the energy-resolved `ew`/`eew` tetrahedron kernels, the tetrahedron DOS, and the phonon q-tetrahedron weights.
- **0.2.0**
  - Added native Numba-JIT Kawamura linear (`tetra_linear`) and improved 20-point LSM (`tetra_opt`) double-delta tetrahedron integration for `fs`, `ew`, and `eew` modes, plus optional `libtetrabz` backend for `fs` and single-delta phonon $\mathbf{q}$-tetrahedra.
  - Replaced $\mathbf{k}$-scatter MPI with round-robin $\mathbf{q}$-point parallelization, streamed per-$\mathbf{q}$ slab reads (`set_auto_mask(False)`), and `MPI.IN_PLACE` reductions; fixed multi-rank eigenvalue indexing, 1-rank crash, band offsets (`bstart`), `GSTORE` completeness checks, NumPy 2 compatibility, and `THz_Ha` unit factor.
  - Rebuilt Gaussian engine around BLAS `DGEMM`; added explicit per-spin DOS normalization and exact per-mode $\lambda$ and $\omega_{\log}$; migrated to `uv` and clean MIT-licensed implementations.
- **0.1.8**
  - Collective communication for matrix elements replaced by p2p one.
- **0.1.7**
  - Electron and phonon eigenvalues are taken from GSTORE.
- **0.1.6**
  - Minor bugfixes and improvements.
- **0.1.5**
  - Working release.
- **0.1.0**
  - Initial release.

## Attribution & References

`elipy` builds on conventions, algorithms, and inspiration from the electronic-structure community:

- **ABINIT** (`src/78_eph`, `m_gstore.F90`): X. Gonze *et al.*, *Comput. Phys. Commun.* **248**, 107042 (2020), [github.com/abinit/abinit](https://github.com/abinit/abinit).
- **Kawamura Improved Tetrahedron Method & `libtetrabz`**: M. Kawamura, Y. Gohda, and S. Tsuneyuki, *"Improved tetrahedron method for the Brillouin-zone integration applicable to response functions"*, *Phys. Rev. B* **89**, 094515 (2014); [github.com/mitsuaki1987/libtetrabz](https://github.com/mitsuaki1987/libtetrabz) (MIT License).
- **Energy-Resolved Eliashberg Formalism (Two-Temperature / Hot-Electron Relaxation)**: P. B. Allen, *Phys. Rev. Lett.* **59**, 1460 (1987); Z. Lin, L. V. Zhigilei, and V. Celli, *Phys. Rev. B* **77**, 075133 (2008).
- **AbiPy**: M. Giantomassi *et al.*, [github.com/abinit/abipy](https://github.com/abinit/abipy) — inspired k-point and `GSTORE` handling conventions (reimplemented cleanly in v0.2).
- **ElectronPhononCoupling**: G. Antonius, [github.com/GkAntonius/ElectronPhononCoupling](https://github.com/GkAntonius/ElectronPhononCoupling) — inspired early MPI workflow design (reimplemented cleanly in v0.2).
- **AI-Assisted Engineering**: The v0.2.0 architecture, bug fixes, Kawamura tetrahedron implementation, and test suite were made possible only due to heavy usage of **Gemini Neon** and **Claude Opus 5.5**.

## License

MIT License — see [LICENSE.txt](LICENSE.txt).
