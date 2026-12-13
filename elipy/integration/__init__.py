"""Brillouin-zone integration engines (BLAS Gaussian and Kawamura tetrahedron)."""

from .adaptive import adaptive_sigma
from .gaussian import (
    GaussianWeights,
    accumulate_branch_spectra,
    build_gaussian_matrix,
    compute_dos_gaussian,
    compute_phonon_weights_gaussian,
    integrate_q_chunk_gaussian,
    integrate_single_q_gaussian,
)
from .tetra_libtetrabz import integrate_q_chunk_libtetrabz
from .tetra_numba import (
    compute_dbldelta_weights_numba,
    compute_dos_tetra,
    compute_single_delta_weights,
    integrate_q_chunk_tetra_numba,
    level_eigenvalues,
)

__all__ = [
    "GaussianWeights",
    "accumulate_branch_spectra",
    "adaptive_sigma",
    "build_gaussian_matrix",
    "compute_dbldelta_weights_numba",
    "compute_dos_gaussian",
    "compute_dos_tetra",
    "compute_phonon_weights_gaussian",
    "compute_single_delta_weights",
    "integrate_q_chunk_gaussian",
    "integrate_q_chunk_libtetrabz",
    "integrate_q_chunk_tetra_numba",
    "integrate_single_q_gaussian",
    "level_eigenvalues",
]
