"""Adaptive (state-dependent) Gaussian smearing widths from the band structure on the k-mesh.

Each state ``(n, k)`` gets a width equal to ``factor`` times the standard deviation of
``eps_n`` over the k-mesh cell centred at ``k``. With the local quadratic model

    eps_n(k + sum_i s_i b_i / N_i) ~ eps_nk + sum_i s_i d_i + sum_i s_i^2 c_ii / 2
                                     + sum_{i<j} s_i s_j c_ij,           s_i in [-1/2, 1/2],

where ``d_i``, ``c_ii`` and ``c_ij`` are periodic central first, second and mixed differences
along the mesh steps ``e_i``, the variance over the cell (independent uniform ``s_i``) is

    var_nk = sum_i (d_i^2 / 12 + c_ii^2 / 720) + sum_{i<j} c_ij^2 / 144.

The first term is the usual ``|v_nk . dk|`` broadening (Yates et al., PRB 75, 195121, 2007;
the cell is the mesh parallelepiped, so no Cartesian velocities are needed and any lattice is
handled exactly). The curvature terms keep the width finite at band extrema and saddle points,
where the velocity vanishes but the energy still varies across the cell.
"""

from __future__ import annotations

import numpy as np

DEFAULT_ADAPTIVE_FACTOR = 1.0
#: Absolute floor on adaptive widths (Ha) protecting exactly flat bands.
DEFAULT_ADAPTIVE_MIN_SMEAR = 1.0e-6


def eigvals_on_grid(
    eigvals: np.ndarray, ngk: np.ndarray, k_grid_to_gstore: np.ndarray
) -> np.ndarray:
    """Reorder ``(nk, nb)`` GSTORE-ordered energies to a ``(n3, n2, n1, nb)`` grid array."""
    n1, n2, n3 = (int(x) for x in ngk)
    eig = np.asarray(eigvals, dtype=np.float64)
    return eig[np.asarray(k_grid_to_gstore)].reshape(n3, n2, n1, eig.shape[1])


def adaptive_sigma(
    eigvals: np.ndarray,
    ngk: np.ndarray,
    k_grid_to_gstore: np.ndarray,
    factor: float = DEFAULT_ADAPTIVE_FACTOR,
    min_smear: float = DEFAULT_ADAPTIVE_MIN_SMEAR,
) -> np.ndarray:
    """Return per-state adaptive Gaussian widths ``sigma_nk`` (Hartree), shape ``(nk, nb)``.

    Parameters
    ----------
    eigvals : np.ndarray, shape (nk, nb)
        Band energies in GSTORE k-ordering on a complete regular k-mesh.
    ngk : np.ndarray, shape (3,)
        Mesh divisions ``(n1, n2, n3)``.
    k_grid_to_gstore : np.ndarray, shape (nk,)
        Maps the Fortran grid index ``i1 + n1*i2 + n1*n2*i3`` to the GSTORE k index.
    factor : float, optional
        Multiplier ``a`` on the cell standard deviation.
    min_smear : float, optional
        Lower bound on every width, in Hartree.
    """
    if factor <= 0.0:
        raise ValueError(f"adaptive smearing factor must be > 0, got {factor}")
    if min_smear <= 0.0:
        raise ValueError(f"adaptive minimum smearing must be > 0, got {min_smear}")
    grid = eigvals_on_grid(eigvals, ngk, k_grid_to_gstore)
    var = np.zeros_like(grid)
    # grid axes 0, 1, 2 run along i3, i2, i1; a single-point axis contributes nothing
    axes = [ax for ax in range(3) if grid.shape[ax] > 1]
    for ax in axes:
        plus = np.roll(grid, -1, axis=ax)
        minus = np.roll(grid, 1, axis=ax)
        d = 0.5 * (plus - minus)
        c = plus + minus - 2.0 * grid
        var += d * d / 12.0 + c * c / 720.0
    for a_i, ax_i in enumerate(axes):
        for ax_j in axes[a_i + 1 :]:
            pp = np.roll(grid, (-1, -1), axis=(ax_i, ax_j))
            pm = np.roll(grid, (-1, 1), axis=(ax_i, ax_j))
            mp = np.roll(grid, (1, -1), axis=(ax_i, ax_j))
            mm = np.roll(grid, (1, 1), axis=(ax_i, ax_j))
            c_ij = 0.25 * (pp - pm - mp + mm)
            var += c_ij * c_ij / 144.0

    sigma_grid = factor * np.sqrt(var)
    np.maximum(sigma_grid, min_smear, out=sigma_grid)
    nk, nb = np.asarray(eigvals).shape
    sigma = np.empty((nk, nb), dtype=np.float64)
    sigma[np.asarray(k_grid_to_gstore)] = sigma_grid.reshape(nk, nb)
    return sigma
