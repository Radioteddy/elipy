"""BLAS matrix-multiply Gaussian smearing integration engine."""

from __future__ import annotations

import math

import numpy as np


def build_gaussian_matrix(
    eigvals: np.ndarray,
    grid: np.ndarray,
    sigma: float | np.ndarray,
    cutoff_sigmas: float | None = 8.0,
) -> np.ndarray:
    """Evaluate normalized Gaussian weights delta(grid - eigvals).

    Parameters
    ----------
    eigvals : np.ndarray, shape (nk, nb)
        Eigenvalues in Hartree (electron energies centered at E_F, or phonon frequencies).
    grid : np.ndarray, shape (ne,)
        Target energy or frequency grid in Hartree.
    sigma : float or np.ndarray
        Scalar smearing width or per-state broadening array of shape ``(nk, nb)``.
    cutoff_sigmas : float or None, optional
        Zero out entries beyond ``cutoff_sigmas * sigma`` (default 8.0, tail < 1e-14).

    Returns
    -------
    np.ndarray, shape (nk, nb, ne)
        Normalized Gaussian weight tensor.
    """
    eigvals = np.asarray(eigvals, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    if sigma_arr.ndim == 0:
        sig = sigma_arr
        sig_b = sigma_arr
    elif sigma_arr.shape == eigvals.shape:
        sig = sigma_arr[:, :, None]
        sig_b = sig
    else:
        raise ValueError(
            f"sigma must be scalar or match eigvals shape {eigvals.shape}, got {sigma_arr.shape}"
        )

    diff = grid[None, None, :] - eigvals[:, :, None]
    pref = 1.0 / (math.sqrt(2.0 * math.pi) * sig_b)
    mat = np.exp(-0.5 * (diff / sig) ** 2) * pref

    if cutoff_sigmas is not None:
        mat[np.abs(diff) > cutoff_sigmas * sig] = 0.0

    return np.ascontiguousarray(mat, dtype=np.float64)


def compute_dos_gaussian(
    eigvals: np.ndarray,
    grid: np.ndarray,
    sigma: float | np.ndarray,
    cutoff_sigmas: float | None = 8.0,
) -> np.ndarray:
    """Compute per-spin density of states N_spin(e) = (1 / Nk) sum_{k,n} delta(e - eps_{kn})."""
    nk = int(eigvals.shape[0])
    mat = build_gaussian_matrix(eigvals, grid, sigma, cutoff_sigmas=cutoff_sigmas)
    return np.sum(mat, axis=(0, 1)) / float(nk)


def compute_phonon_weights_gaussian(
    ph_eigvals: np.ndarray,
    ph_grid: np.ndarray,
    ph_smear: float,
    cutoff_sigmas: float | None = 8.0,
) -> np.ndarray:
    """Precompute phonon weights w_ph(q, nu, w) already normalized by 1 / Nq."""
    nq = int(ph_eigvals.shape[0])
    mat = build_gaussian_matrix(
        ph_eigvals, ph_grid, ph_smear, cutoff_sigmas=cutoff_sigmas
    )
    return mat / float(nq)


def integrate_single_q_gaussian(
    mode: str,
    g2_q: np.ndarray,
    ikq_q: np.ndarray,
    L_k: np.ndarray,
    L_kq: np.ndarray,
    w_ph_q: np.ndarray,
    ph_eigvals_q: np.ndarray,
    omega_cutoff: float,
    a2f_acc: np.ndarray,
) -> tuple[float, float]:
    """Accumulate BLAS Gaussian electron-phonon contribution for a single q-point.

    Parameters
    ----------
    mode : {"fs", "ew", "eew"}
        Eliashberg calculation mode.
    g2_q : np.ndarray, shape (nk, nbranch, nb_k, nb_kq)
        Squared matrix elements |g|^2 for one q-point.
    ikq_q : np.ndarray, shape (nk,)
        Mapping k -> k+q index for this q-point.
    L_k : np.ndarray, shape (nk, nb_k, ne)
        Electron Gaussian weights at k (ne == 1 for mode="fs").
    L_kq : np.ndarray, shape (nk, nb_kq, ne1)
        Electron Gaussian weights at k+q (ne1 == 1 for mode="fs").
    w_ph_q : np.ndarray, shape (nbranch, n_omega)
        Phonon weights (already including 1/Nq) for this q-point.
    ph_eigvals_q : np.ndarray, shape (nbranch,)
        Phonon frequencies for this q-point in Hartree.
    omega_cutoff : float
        Acoustic cutoff in Hartree for per-mode lambda / omega_log sums.
    a2f_acc : np.ndarray
        In-place accumulator for unnormalized a2F.

    Returns
    -------
    tuple[float, float]
        Per-q contributions ``(lambda_sum, wlog_sum)`` (0.0 for non-``fs`` modes).
    """
    nk, nbranch, nb_k, _ = g2_q.shape
    ne = L_k.shape[2]
    ne1 = L_kq.shape[2]
    inv_nk = 1.0 / float(nk)

    R_q = L_kq[ikq_q]  # (nk, nb_kq, ne1)
    L_k_flat = L_k.reshape(nk * nb_k, ne)

    lambda_sum = 0.0
    wlog_sum = 0.0

    for inu in range(nbranch):
        g2 = g2_q[:, inu, :, :]  # (nk, nb_k, nb_kq)
        T = np.matmul(g2, R_q)  # (nk, nb_k, ne1)

        if mode == "eew":
            A = (L_k_flat.T @ T.reshape(nk * nb_k, ne1)) * inv_nk
            a2f_acc += A[:, :, None] * w_ph_q[inu, None, None, :]
        elif mode == "ew":
            A = np.einsum("kni,kni->i", L_k, T) * inv_nk
            a2f_acc += A[:, None] * w_ph_q[inu, None, :]
        elif mode == "fs":
            I_qnu = float(np.sum(L_k[:, :, 0] * T[:, :, 0])) * inv_nk
            a2f_acc += I_qnu * w_ph_q[inu, :]
            omega = float(ph_eigvals_q[inu])
            if omega > omega_cutoff:
                term = 2.0 * I_qnu / omega
                lambda_sum += term
                wlog_sum += term * math.log(omega)
        else:
            raise ValueError(f"Unsupported mode {mode!r}")

    return lambda_sum, wlog_sum


def integrate_q_chunk_gaussian(
    mode: str,
    g2_chunk: np.ndarray,
    q_indices: np.ndarray,
    ikq_map: np.ndarray,
    L_k: np.ndarray,
    L_kq: np.ndarray,
    w_ph: np.ndarray,
    ph_eigvals: np.ndarray,
    omega_cutoff: float,
    a2f_acc: np.ndarray,
) -> tuple[float, float]:
    """Integrate a chunk of q-points using the BLAS Gaussian engine."""
    lambda_sum = 0.0
    wlog_sum = 0.0
    for local_i, iq in enumerate(q_indices):
        iq_int = int(iq)
        lam, wlog = integrate_single_q_gaussian(
            mode=mode,
            g2_q=g2_chunk[local_i],
            ikq_q=ikq_map[iq_int],
            L_k=L_k,
            L_kq=L_kq,
            w_ph_q=w_ph[iq_int],
            ph_eigvals_q=ph_eigvals[iq_int],
            omega_cutoff=omega_cutoff,
            a2f_acc=a2f_acc,
        )
        lambda_sum += lam
        wlog_sum += wlog
    return lambda_sum, wlog_sum
