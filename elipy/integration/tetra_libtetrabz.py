"""Optional runtime wrapper around PyPI libtetrabz (scoped to mode='fs')."""

from __future__ import annotations

import math

import numpy as np

from .gaussian import GaussianWeights, integrate_single_q_gaussian


def _import_libtetrabz():
    try:
        import libtetrabz  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "tetra_backend='libtetrabz' requires the optional 'libtetrabz' package. "
            "Install it with `uv pip install 'elipy[libtetrabz]'` or use tetra_backend='numba'."
        ) from exc
    return libtetrabz


def _gstore_eig_to_libtetrabz(
    eig: np.ndarray, ng: np.ndarray, k_grid_to_gstore: np.ndarray
) -> np.ndarray:
    """Convert GSTORE-ordered (nk, nb) eigenvalues to C-ordered (ng0, ng1, ng2, nb)."""
    nb = eig.shape[1]
    ordered = eig[k_grid_to_gstore]  # Fortran flat grid order: i0 fastest
    return np.ascontiguousarray(
        ordered.reshape(int(ng[2]), int(ng[1]), int(ng[0]), nb).transpose(2, 1, 0, 3),
        dtype=np.float64,
    )


def _libtetrabz_wght_to_gstore(
    wght: np.ndarray, ng: np.ndarray, k_grid_to_gstore: np.ndarray
) -> np.ndarray:
    """Convert libtetrabz (ng0, ng1, ng2, nb, nb) weights back to GSTORE (nk, nb, nb)."""
    nk = int(np.prod(ng))
    nb1, nb2 = wght.shape[3], wght.shape[4]
    flat_f = wght.transpose(2, 1, 0, 3, 4).reshape(nk, nb1, nb2)
    out = np.empty_like(flat_f)
    out[k_grid_to_gstore] = flat_f
    return out


def integrate_q_chunk_libtetrabz(
    g2_chunk: np.ndarray,
    q_indices: np.ndarray,
    ikq_map: np.ndarray,
    q0_mask: np.ndarray,
    e_eigvals_k: np.ndarray,
    e_eigvals_kq: np.ndarray,
    bvec: np.ndarray,
    ngk: np.ndarray,
    k_grid_to_gstore: np.ndarray,
    w_ph: np.ndarray,
    ph_eigvals: np.ndarray,
    omega_cutoff: float,
    a2f_acc: np.ndarray,
    q0_strategy: str = "gaussian_fallback",
    L_k_q0: GaussianWeights | np.ndarray | None = None,
    L_kq_q0: GaussianWeights | np.ndarray | None = None,
) -> tuple[float, float]:
    """Integrate Fermi-surface a2F(w) over a chunk of q-points via libtetrabz.dbldelta."""
    libtetrabz = _import_libtetrabz()
    if e_eigvals_k.shape[1] != e_eigvals_kq.shape[1]:
        raise ValueError(
            "tetra_backend='libtetrabz' requires nb_k == nb_kq; "
            "use tetra_backend='numba' otherwise"
        )

    eig1_c = _gstore_eig_to_libtetrabz(e_eigvals_k, ngk, k_grid_to_gstore)
    bvec_c = np.ascontiguousarray(bvec, dtype=np.float64)

    lambda_sum = 0.0
    wlog_sum = 0.0

    for local_i, iq in enumerate(q_indices):
        iq_int = int(iq)
        g2_q = g2_chunk[local_i]

        if q0_mask[iq_int]:
            if q0_strategy == "skip":
                continue
            if q0_strategy == "gaussian_fallback":
                if L_k_q0 is None or L_kq_q0 is None:
                    raise ValueError("Gaussian fallback weights required for q=0")
                lam, wlog = integrate_single_q_gaussian(
                    mode="fs",
                    g2_q=g2_q,
                    ikq_q=ikq_map[iq_int],
                    L_k=L_k_q0,
                    L_kq=L_kq_q0,
                    w_ph_q=w_ph[iq_int],
                    ph_eigvals_q=ph_eigvals[iq_int],
                    omega_cutoff=omega_cutoff,
                    a2f_acc=a2f_acc,
                )
                lambda_sum += lam
                wlog_sum += wlog
                continue
            raise ValueError(f"Unsupported q0_strategy {q0_strategy!r}")

        ekq_shifted = e_eigvals_kq[ikq_map[iq_int]]
        eig2_c = _gstore_eig_to_libtetrabz(ekq_shifted, ngk, k_grid_to_gstore)
        wght_c = libtetrabz.dbldelta(bvec=bvec_c, eig1=eig1_c, eig2=eig2_c)
        wght = _libtetrabz_wght_to_gstore(wght_c, ngk, k_grid_to_gstore)

        nbranch = g2_q.shape[1]
        for inu in range(nbranch):
            val = float(np.sum(wght * g2_q[:, inu, :, :]))
            a2f_acc += val * w_ph[iq_int, inu, :]
            omega = float(ph_eigvals[iq_int, inu])
            if omega > omega_cutoff:
                term = 2.0 * val / omega
                lambda_sum += term
                wlog_sum += term * math.log(omega)

    return lambda_sum, wlog_sum
