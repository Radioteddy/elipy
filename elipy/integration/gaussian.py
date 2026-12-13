"""BLAS matrix-multiply Gaussian smearing integration engine.

Electron weights ``delta(e - eps_kn)`` are handled through :class:`GaussianWeights`, which
serves them in blocks of k-points. The full ``(nk, nb, ne)`` tensor is kept in memory only
when it fits in a user-set budget; otherwise each block is rebuilt on the fly, which costs
a small fraction of the contraction with ``|g|^2`` and bounds memory by the block size.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg.blas import dgemm

DEFAULT_CUTOFF_SIGMAS = 8.0
DEFAULT_CACHE_MB = 1024.0
_BLOCK_TARGET_BYTES = 16 * 1024**2


def build_gaussian_matrix(
    eigvals: np.ndarray,
    grid: np.ndarray,
    sigma: float | np.ndarray,
    cutoff_sigmas: float | None = DEFAULT_CUTOFF_SIGMAS,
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
    elif sigma_arr.shape == eigvals.shape:
        sig = sigma_arr[:, :, None]
    else:
        raise ValueError(
            f"sigma must be scalar or match eigvals shape {eigvals.shape}, got {sigma_arr.shape}"
        )

    x = (grid[None, None, :] - eigvals[:, :, None]) / sig
    mat = np.exp(-0.5 * x * x)
    mat *= 1.0 / (math.sqrt(2.0 * math.pi) * sig)

    if cutoff_sigmas is not None:
        mat[np.abs(x) > cutoff_sigmas] = 0.0

    return np.ascontiguousarray(mat, dtype=np.float64)


def _block_size(row_bytes: int, target_bytes: int = _BLOCK_TARGET_BYTES) -> int:
    return max(1, int(target_bytes // max(1, row_bytes)))


class GaussianWeights:
    """Gaussian electron weights ``delta(grid - eps_kn)`` served in blocks of k-points.

    Parameters
    ----------
    eigvals : np.ndarray, shape (nk, nb)
        Band energies in Hartree (relative to E_F).
    grid : np.ndarray, shape (ne,)
        Energy grid in Hartree.
    sigma : float or np.ndarray
        Scalar width or per-state widths of shape ``(nk, nb)`` (adaptive smearing).
    cutoff_sigmas : float or None, optional
        Gaussian tail cutoff in units of sigma.
    cache_mb : float, optional
        Keep the full ``(nk, nb, ne)`` tensor in memory if it needs at most this many MiB;
        otherwise build every requested block on the fly. ``0`` disables caching.
    """

    def __init__(
        self,
        eigvals: np.ndarray,
        grid: np.ndarray,
        sigma: float | np.ndarray,
        cutoff_sigmas: float | None = DEFAULT_CUTOFF_SIGMAS,
        cache_mb: float = DEFAULT_CACHE_MB,
    ) -> None:
        self.eigvals = np.ascontiguousarray(eigvals, dtype=np.float64)
        self.grid = np.ascontiguousarray(grid, dtype=np.float64)
        sig = np.asarray(sigma, dtype=np.float64)
        if sig.ndim != 0 and sig.shape != self.eigvals.shape:
            raise ValueError(
                f"sigma must be scalar or match eigvals shape {self.eigvals.shape}, "
                f"got {sig.shape}"
            )
        if np.any(sig <= 0.0):
            raise ValueError("Gaussian smearing widths must be > 0")
        self.sigma = sig
        self.cutoff_sigmas = cutoff_sigmas
        self.nk, self.nb = self.eigvals.shape
        self.ne = int(self.grid.shape[0])
        self._cache: np.ndarray | None = None
        if self.nbytes <= cache_mb * 1024.0**2:
            self._cache = self._build(slice(None))

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> GaussianWeights:
        """Wrap an already-evaluated ``(nk, nb, ne)`` weight tensor."""
        obj = cls.__new__(cls)
        obj._cache = np.ascontiguousarray(mat, dtype=np.float64)
        obj.nk, obj.nb, obj.ne = obj._cache.shape
        obj.eigvals = obj.grid = obj.sigma = None  # type: ignore[assignment]
        obj.cutoff_sigmas = None
        return obj

    @property
    def nbytes(self) -> int:
        """Size in bytes of the full ``(nk, nb, ne)`` tensor."""
        return 8 * self.nk * self.nb * self.ne

    @property
    def is_cached(self) -> bool:
        return self._cache is not None

    @property
    def block_size(self) -> int:
        """Number of k-points per block, targeting ~16 MiB per block."""
        return _block_size(8 * self.nb * self.ne)

    def _build(self, idx: slice | np.ndarray) -> np.ndarray:
        sig = self.sigma if self.sigma.ndim == 0 else self.sigma[idx]
        return build_gaussian_matrix(self.eigvals[idx], self.grid, sig, self.cutoff_sigmas)

    def block(self, idx: slice | np.ndarray) -> np.ndarray:
        """Return weights ``(len(idx), nb, ne)`` for k-points ``idx`` (slice or index array)."""
        if self._cache is not None:
            return self._cache[idx]
        return self._build(idx)

    def full(self) -> np.ndarray:
        """Return the full ``(nk, nb, ne)`` tensor (allocates it if not cached)."""
        return self.block(slice(None))

    def summed(self) -> np.ndarray:
        """Return ``sum_{k,n}`` of the weights, shape ``(ne,)``, block by block."""
        out = np.zeros(self.ne, dtype=np.float64)
        bs = self.block_size
        for start in range(0, self.nk, bs):
            out += self.block(slice(start, min(self.nk, start + bs))).sum(axis=(0, 1))
        return out


def _as_weights(w: GaussianWeights | np.ndarray) -> GaussianWeights:
    return w if isinstance(w, GaussianWeights) else GaussianWeights.from_matrix(w)


def accumulate_branch_spectra(
    a2f_acc: np.ndarray, coeff: np.ndarray, w_ph_q: np.ndarray
) -> None:
    """In place ``a2f_acc[..., w] += sum_nu coeff[nu, ...] * w_ph_q[nu, w]``.

    Uses one in-place BLAS ``dgemm`` per call, so no temporary of the accumulator's
    size is allocated (``a2f_acc`` must be C-contiguous float64).

    Parameters
    ----------
    a2f_acc : np.ndarray, shape (..., n_omega)
        Accumulator; leading shape ``()`` for fs, ``(ne,)`` for ew, ``(ne, ne1)`` for eew.
    coeff : np.ndarray, shape (nbranch, ...)
        Electronic factor per phonon branch, trailing shape equal to ``a2f_acc.shape[:-1]``.
    w_ph_q : np.ndarray, shape (nbranch, n_omega)
        Phonon weights for this q-point.
    """
    nbranch = int(coeff.shape[0])
    if a2f_acc.ndim == 1:
        a2f_acc += np.asarray(coeff, dtype=np.float64).reshape(nbranch) @ w_ph_q
        return
    if not (a2f_acc.flags.c_contiguous and a2f_acc.dtype == np.float64):
        raise ValueError("a2f_acc must be a C-contiguous float64 array")
    n_omega = int(a2f_acc.shape[-1])
    m = a2f_acc.size // n_omega
    c = a2f_acc.reshape(m, n_omega).T  # Fortran-contiguous (n_omega, m) view
    b = np.ascontiguousarray(coeff, dtype=np.float64).reshape(nbranch, m)
    a = np.asarray(w_ph_q, dtype=np.float64).T  # (n_omega, nbranch)
    res = dgemm(1.0, a, b.T, beta=1.0, c=c, overwrite_c=True, trans_b=True)
    if not np.shares_memory(res, a2f_acc):  # pragma: no cover - BLAS copied c
        a2f_acc.reshape(m, n_omega)[...] = res.T


def compute_dos_gaussian(
    eigvals: np.ndarray,
    grid: np.ndarray,
    sigma: float | np.ndarray,
    cutoff_sigmas: float | None = DEFAULT_CUTOFF_SIGMAS,
) -> np.ndarray:
    """Per-spin DOS N_spin(e) = (1 / Nk) sum_{k,n} delta(e - eps_{kn}), built block-wise."""
    nk = int(eigvals.shape[0])
    weights = GaussianWeights(eigvals, grid, sigma, cutoff_sigmas, cache_mb=0.0)
    return weights.summed() / float(nk)


def compute_phonon_weights_gaussian(
    ph_eigvals: np.ndarray,
    ph_grid: np.ndarray,
    ph_smear: float,
    cutoff_sigmas: float | None = DEFAULT_CUTOFF_SIGMAS,
) -> np.ndarray:
    """Precompute phonon weights w_ph(q, nu, w) already normalized by 1 / Nq."""
    nq = int(ph_eigvals.shape[0])
    mat = build_gaussian_matrix(ph_eigvals, ph_grid, ph_smear, cutoff_sigmas=cutoff_sigmas)
    mat /= float(nq)
    return mat


def integrate_single_q_gaussian(
    mode: str,
    g2_q: np.ndarray,
    ikq_q: np.ndarray,
    L_k: GaussianWeights | np.ndarray,
    L_kq: GaussianWeights | np.ndarray,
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
    L_k : GaussianWeights or np.ndarray of shape (nk, nb_k, ne)
        Electron Gaussian weights at k (ne == 1 for mode="fs").
    L_kq : GaussianWeights or np.ndarray of shape (nk, nb_kq, ne1)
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
    if mode not in ("fs", "ew", "eew"):
        raise ValueError(f"Unsupported mode {mode!r}")
    Wk = _as_weights(L_k)
    Wkq = _as_weights(L_kq)
    nk, nbranch, nb_k, nb_kq = g2_q.shape
    ne = Wk.ne
    ne1 = Wkq.ne
    inv_nk = 1.0 / float(nk)
    ikq_q = np.asarray(ikq_q)

    if mode == "eew":
        coeff = np.zeros((nbranch, ne, ne1), dtype=np.float64)
    else:
        coeff = np.zeros((nbranch, ne), dtype=np.float64)

    # k-blocks bound the memory of L_k, L_k+q and T = g2 @ L_k+q by the block size
    bs = _block_size(8 * (nb_k * ne + nb_kq * ne1 + nb_k * ne1))
    for start in range(0, nk, bs):
        blk = slice(start, min(nk, start + bs))
        Lk = Wk.block(blk)  # (kb, nb_k, ne)
        R = Wkq.block(ikq_q[blk])  # (kb, nb_kq, ne1)
        kb = Lk.shape[0]
        Lk_flat = Lk.reshape(kb * nb_k, ne)
        for inu in range(nbranch):
            T = np.matmul(g2_q[blk, inu], R)  # (kb, nb_k, ne1)
            if mode == "eew":
                coeff[inu] += Lk_flat.T @ T.reshape(kb * nb_k, ne1)
            elif mode == "ew":
                coeff[inu] += np.einsum("kni,kni->i", Lk, T)
            else:
                coeff[inu, 0] += float(np.vdot(Lk[:, :, 0], T[:, :, 0]))

    coeff *= inv_nk
    if mode == "fs":
        I_nu = coeff[:, 0]
        accumulate_branch_spectra(a2f_acc, I_nu, w_ph_q)
        lambda_sum = 0.0
        wlog_sum = 0.0
        for inu in range(nbranch):
            omega = float(ph_eigvals_q[inu])
            if omega > omega_cutoff:
                term = 2.0 * float(I_nu[inu]) / omega
                lambda_sum += term
                wlog_sum += term * math.log(omega)
        return lambda_sum, wlog_sum

    accumulate_branch_spectra(a2f_acc, coeff, w_ph_q)
    return 0.0, 0.0


def integrate_q_chunk_gaussian(
    mode: str,
    g2_chunk: np.ndarray,
    q_indices: np.ndarray,
    ikq_map: np.ndarray,
    L_k: GaussianWeights | np.ndarray,
    L_kq: GaussianWeights | np.ndarray,
    w_ph: np.ndarray,
    ph_eigvals: np.ndarray,
    omega_cutoff: float,
    a2f_acc: np.ndarray,
) -> tuple[float, float]:
    """Integrate a chunk of q-points using the BLAS Gaussian engine."""
    Wk = _as_weights(L_k)
    Wkq = Wk if L_kq is L_k else _as_weights(L_kq)
    lambda_sum = 0.0
    wlog_sum = 0.0
    for local_i, iq in enumerate(q_indices):
        iq_int = int(iq)
        lam, wlog = integrate_single_q_gaussian(
            mode=mode,
            g2_q=g2_chunk[local_i],
            ikq_q=ikq_map[iq_int],
            L_k=Wk,
            L_kq=Wkq,
            w_ph_q=w_ph[iq_int],
            ph_eigvals_q=ph_eigvals[iq_int],
            omega_cutoff=omega_cutoff,
            a2f_acc=a2f_acc,
        )
        lambda_sum += lam
        wlog_sum += wlog
    return lambda_sum, wlog_sum
