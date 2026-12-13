"""Native Numba-JIT Kawamura linear and optimized (20-pt LSM) tetrahedron engines."""

from __future__ import annotations

import math
import warnings

import numba
import numpy as np
from numba import njit, prange

from .gaussian import GaussianWeights, accumulate_branch_spectra, integrate_single_q_gaussian
from .tetra_common import (
    dbldelta2_single,
    get_wlsm,
    sort4,
    triangle_a1,
    triangle_b1,
    triangle_b2,
    triangle_c1,
)


@njit(cache=True)
def _dos_weights_kernel(
    eigvals: np.ndarray,
    e_grid: np.ndarray,
    ik_20: np.ndarray,
    wlsm: np.ndarray,
    npts: int,
) -> np.ndarray:
    """Compute single-delta tetrahedron weights (nk, nb, ne) divided by 6*nk."""
    nk, nb = eigvals.shape
    ne = e_grid.shape[0]
    ntet = ik_20.shape[0]

    wght = np.zeros((nk, nb, ne), dtype=np.float64)
    tsmall = np.empty((3, 4), dtype=np.float64)
    ei = np.empty(4, dtype=np.float64)
    w_sorted = np.empty(4, dtype=np.float64)
    w1 = np.empty(4, dtype=np.float64)

    for it in range(ntet):
        for ib in range(nb):
            for a in range(4):
                val = 0.0
                for p in range(npts):
                    val += wlsm[a, p] * eigvals[ik_20[it, p], ib]
                ei[a] = val

            s0, s1, s2, s3, i0, i1, i2, i3 = sort4(ei[0], ei[1], ei[2], ei[3])
            ie_start = np.searchsorted(e_grid, s0, side="left")
            ie_end = np.searchsorted(e_grid, s3, side="right")
            if ie_start >= ie_end:
                continue

            for ie in range(ie_start, ie_end):
                e_val = e_grid[ie]
                e0 = s0 - e_val
                e1 = s1 - e_val
                e2 = s2 - e_val
                e3 = s3 - e_val

                w_sorted[0] = 0.0
                w_sorted[1] = 0.0
                w_sorted[2] = 0.0
                w_sorted[3] = 0.0

                if (e0 < 0.0 <= e1) or (e0 <= 0.0 < e1):
                    v = triangle_a1(e0, e1, e2, e3, tsmall)
                    fac = v / 3.0
                    for c in range(4):
                        w_sorted[c] += fac * (tsmall[0, c] + tsmall[1, c] + tsmall[2, c])
                elif (e1 < 0.0 <= e2) or (e1 <= 0.0 < e2):
                    v1 = triangle_b1(e0, e1, e2, e3, tsmall)
                    fac1 = v1 / 3.0
                    for c in range(4):
                        w_sorted[c] += fac1 * (tsmall[0, c] + tsmall[1, c] + tsmall[2, c])
                    v2 = triangle_b2(e0, e1, e2, e3, tsmall)
                    fac2 = v2 / 3.0
                    for c in range(4):
                        w_sorted[c] += fac2 * (tsmall[0, c] + tsmall[1, c] + tsmall[2, c])
                elif (e2 < 0.0 <= e3) or (e2 <= 0.0 < e3):
                    v = triangle_c1(e0, e1, e2, e3, tsmall)
                    fac = v / 3.0
                    for c in range(4):
                        w_sorted[c] += fac * (tsmall[0, c] + tsmall[1, c] + tsmall[2, c])
                else:
                    continue

                w1[i0] = w_sorted[0]
                w1[i1] = w_sorted[1]
                w1[i2] = w_sorted[2]
                w1[i3] = w_sorted[3]

                for p in range(npts):
                    ik_p = ik_20[it, p]
                    acc = 0.0
                    for a in range(4):
                        acc += w1[a] * wlsm[a, p]
                    wght[ik_p, ib, ie] += acc

    wght /= 6.0 * float(nk)
    return wght


@njit(cache=True)
def _dos_total_kernel(
    eigvals: np.ndarray,
    e_grid: np.ndarray,
    ik_20: np.ndarray,
    wlsm: np.ndarray,
    npts: int,
) -> np.ndarray:
    """Compute per-spin DOS N_spin(e) directly without allocating (nk, nb, ne)."""
    nk, nb = eigvals.shape
    ne = e_grid.shape[0]
    ntet = ik_20.shape[0]

    dos = np.zeros(ne, dtype=np.float64)
    tsmall = np.empty((3, 4), dtype=np.float64)
    ei = np.empty(4, dtype=np.float64)

    for it in range(ntet):
        for ib in range(nb):
            for a in range(4):
                val = 0.0
                for p in range(npts):
                    val += wlsm[a, p] * eigvals[ik_20[it, p], ib]
                ei[a] = val

            s0, s1, s2, s3, _, _, _, _ = sort4(ei[0], ei[1], ei[2], ei[3])
            ie_start = np.searchsorted(e_grid, s0, side="left")
            ie_end = np.searchsorted(e_grid, s3, side="right")
            if ie_start >= ie_end:
                continue

            for ie in range(ie_start, ie_end):
                e_val = e_grid[ie]
                e0 = s0 - e_val
                e1 = s1 - e_val
                e2 = s2 - e_val
                e3 = s3 - e_val

                # Sum of tsmall over all 3 vertices and 4 corners is always 3.0;
                # sum over 20 stencil points of wlsm[a, :] is 1.0, so total weight is V!
                if (e0 < 0.0 <= e1) or (e0 <= 0.0 < e1):
                    v = triangle_a1(e0, e1, e2, e3, tsmall)
                    dos[ie] += v
                elif (e1 < 0.0 <= e2) or (e1 <= 0.0 < e2):
                    v1 = triangle_b1(e0, e1, e2, e3, tsmall)
                    v2 = triangle_b2(e0, e1, e2, e3, tsmall)
                    dos[ie] += v1 + v2
                elif (e2 < 0.0 <= e3) or (e2 <= 0.0 < e3):
                    v = triangle_c1(e0, e1, e2, e3, tsmall)
                    dos[ie] += v

    dos /= 6.0 * float(nk)
    return dos


def compute_single_delta_weights(
    eigvals: np.ndarray,
    e_grid: np.ndarray,
    ik_20: np.ndarray,
    intmeth: str,
) -> np.ndarray:
    """Compute single-delta tetrahedron weights (nk, nb, ne) normalized by 1/(6*nk)."""
    wlsm, npts = get_wlsm(intmeth)
    return _dos_weights_kernel(
        np.ascontiguousarray(eigvals, dtype=np.float64),
        np.ascontiguousarray(e_grid, dtype=np.float64),
        np.ascontiguousarray(ik_20, dtype=np.int64),
        wlsm,
        npts,
    )


def compute_dos_tetra(
    eigvals: np.ndarray,
    e_grid: np.ndarray,
    ik_20: np.ndarray,
    intmeth: str,
) -> np.ndarray:
    """Compute per-spin DOS N_spin(e) using linear or Kawamura optimized tetrahedra."""
    wlsm, npts = get_wlsm(intmeth)
    return _dos_total_kernel(
        np.ascontiguousarray(eigvals, dtype=np.float64),
        np.ascontiguousarray(e_grid, dtype=np.float64),
        np.ascontiguousarray(ik_20, dtype=np.int64),
        wlsm,
        npts,
    )


@njit(cache=True)
def _dbldelta_weights_single_energy_kernel(
    eig_k: np.ndarray,
    eig_kq: np.ndarray,
    ik_20: np.ndarray,
    wlsm: np.ndarray,
    npts: int,
    eps: float,
    eps1: float,
) -> np.ndarray:
    """Compute raw double-delta weights (nk, nb_k, nb_kq) at fixed (eps, eps1)."""
    nk, nb_k = eig_k.shape
    nb_kq = eig_kq.shape[1]
    ntet = ik_20.shape[0]
    thr = 1e-10

    wght = np.zeros((nk, nb_k, nb_kq), dtype=np.float64)
    ei = np.empty(4, dtype=np.float64)
    ej1 = np.empty((nb_kq, 4), dtype=np.float64)
    tsmall_a = np.empty((3, 4), dtype=np.float64)
    tsmall_b = np.empty((3, 4), dtype=np.float64)
    w1 = np.empty((nb_kq, 4), dtype=np.float64)
    ej_s = np.empty((nb_kq, 4), dtype=np.float64)

    for it in range(ntet):
        for ibp in range(nb_kq):
            for a in range(4):
                val = 0.0
                for p in range(npts):
                    val += wlsm[a, p] * eig_kq[ik_20[it, p], ibp]
                ej1[ibp, a] = val - eps1

        for ib in range(nb_k):
            for a in range(4):
                val = 0.0
                for p in range(npts):
                    val += wlsm[a, p] * eig_k[ik_20[it, p], ib]
                ei[a] = val - eps

            e0, e1, e2, e3, i0, i1, i2, i3 = sort4(ei[0], ei[1], ei[2], ei[3])

            ntri = 0
            v_a = 0.0
            v_b = 0.0
            if e0 < 0.0 <= e1:
                v_a = triangle_a1(e0, e1, e2, e3, tsmall_a)
                ntri = 1
            elif e1 < 0.0 <= e2:
                v_a = triangle_b1(e0, e1, e2, e3, tsmall_a)
                v_b = triangle_b2(e0, e1, e2, e3, tsmall_b)
                ntri = 2
            elif e2 < 0.0 < e3:
                v_a = triangle_c1(e0, e1, e2, e3, tsmall_a)
                ntri = 1
            else:
                continue

            for ibp in range(nb_kq):
                ej_s[ibp, 0] = ej1[ibp, i0]
                ej_s[ibp, 1] = ej1[ibp, i1]
                ej_s[ibp, 2] = ej1[ibp, i2]
                ej_s[ibp, 3] = ej1[ibp, i3]
                w1[ibp, 0] = 0.0
                w1[ibp, 1] = 0.0
                w1[ibp, 2] = 0.0
                w1[ibp, 3] = 0.0

            if v_a > thr:
                for ibp in range(nb_kq):
                    ej2_0 = (
                        tsmall_a[0, 0] * ej_s[ibp, 0]
                        + tsmall_a[0, 1] * ej_s[ibp, 1]
                        + tsmall_a[0, 2] * ej_s[ibp, 2]
                        + tsmall_a[0, 3] * ej_s[ibp, 3]
                    )
                    ej2_1 = (
                        tsmall_a[1, 0] * ej_s[ibp, 0]
                        + tsmall_a[1, 1] * ej_s[ibp, 1]
                        + tsmall_a[1, 2] * ej_s[ibp, 2]
                        + tsmall_a[1, 3] * ej_s[ibp, 3]
                    )
                    ej2_2 = (
                        tsmall_a[2, 0] * ej_s[ibp, 0]
                        + tsmall_a[2, 1] * ej_s[ibp, 1]
                        + tsmall_a[2, 2] * ej_s[ibp, 2]
                        + tsmall_a[2, 3] * ej_s[ibp, 3]
                    )
                    w2_0, w2_1, w2_2, is_nested = dbldelta2_single(ej2_0, ej2_1, ej2_2, thr)
                    if not is_nested:
                        w1[ibp, i0] += v_a * (
                            w2_0 * tsmall_a[0, 0] + w2_1 * tsmall_a[1, 0] + w2_2 * tsmall_a[2, 0]
                        )
                        w1[ibp, i1] += v_a * (
                            w2_0 * tsmall_a[0, 1] + w2_1 * tsmall_a[1, 1] + w2_2 * tsmall_a[2, 1]
                        )
                        w1[ibp, i2] += v_a * (
                            w2_0 * tsmall_a[0, 2] + w2_1 * tsmall_a[1, 2] + w2_2 * tsmall_a[2, 2]
                        )
                        w1[ibp, i3] += v_a * (
                            w2_0 * tsmall_a[0, 3] + w2_1 * tsmall_a[1, 3] + w2_2 * tsmall_a[2, 3]
                        )

            if ntri == 2 and v_b > thr:
                for ibp in range(nb_kq):
                    ej2_0 = (
                        tsmall_b[0, 0] * ej_s[ibp, 0]
                        + tsmall_b[0, 1] * ej_s[ibp, 1]
                        + tsmall_b[0, 2] * ej_s[ibp, 2]
                        + tsmall_b[0, 3] * ej_s[ibp, 3]
                    )
                    ej2_1 = (
                        tsmall_b[1, 0] * ej_s[ibp, 0]
                        + tsmall_b[1, 1] * ej_s[ibp, 1]
                        + tsmall_b[1, 2] * ej_s[ibp, 2]
                        + tsmall_b[1, 3] * ej_s[ibp, 3]
                    )
                    ej2_2 = (
                        tsmall_b[2, 0] * ej_s[ibp, 0]
                        + tsmall_b[2, 1] * ej_s[ibp, 1]
                        + tsmall_b[2, 2] * ej_s[ibp, 2]
                        + tsmall_b[2, 3] * ej_s[ibp, 3]
                    )
                    w2_0, w2_1, w2_2, is_nested = dbldelta2_single(ej2_0, ej2_1, ej2_2, thr)
                    if not is_nested:
                        w1[ibp, i0] += v_b * (
                            w2_0 * tsmall_b[0, 0] + w2_1 * tsmall_b[1, 0] + w2_2 * tsmall_b[2, 0]
                        )
                        w1[ibp, i1] += v_b * (
                            w2_0 * tsmall_b[0, 1] + w2_1 * tsmall_b[1, 1] + w2_2 * tsmall_b[2, 1]
                        )
                        w1[ibp, i2] += v_b * (
                            w2_0 * tsmall_b[0, 2] + w2_1 * tsmall_b[1, 2] + w2_2 * tsmall_b[2, 2]
                        )
                        w1[ibp, i3] += v_b * (
                            w2_0 * tsmall_b[0, 3] + w2_1 * tsmall_b[1, 3] + w2_2 * tsmall_b[2, 3]
                        )

            for p in range(npts):
                ik_p = ik_20[it, p]
                for ibp in range(nb_kq):
                    acc = 0.0
                    for a in range(4):
                        acc += w1[ibp, a] * wlsm[a, p]
                    wght[ik_p, ib, ibp] += acc

    wght /= 6.0 * float(nk)
    return wght


def compute_dbldelta_weights_numba(
    eig_k: np.ndarray,
    eig_kq: np.ndarray,
    ik_20: np.ndarray,
    intmeth: str,
    eps: float = 0.0,
    eps1: float = 0.0,
) -> np.ndarray:
    """Compute raw double-delta tetrahedron weights (nk, nb_k, nb_kq) at fixed (eps, eps1)."""
    wlsm, npts = get_wlsm(intmeth)
    return _dbldelta_weights_single_energy_kernel(
        np.ascontiguousarray(eig_k, dtype=np.float64),
        np.ascontiguousarray(eig_kq, dtype=np.float64),
        np.ascontiguousarray(ik_20, dtype=np.int64),
        wlsm,
        npts,
        float(eps),
        float(eps1),
    )


@njit(cache=True)
def _tet_block_contract(
    it_start: int,
    it_end: int,
    mode_id: int,  # 0: fs, 1: ew, 2: eew
    ei1: np.ndarray,  # (ntet, nb_k, 4)
    ej1: np.ndarray,  # (ntet, nb_kq, 4)
    g2_q: np.ndarray,  # (nk, nbranch, nb_k, nb_kq)
    ik_20: np.ndarray,  # (ntet, 20)
    wlsm: np.ndarray,  # (4, 20)
    npts: int,
    e_grid: np.ndarray,
    e1_grid: np.ndarray,
    out: np.ndarray,  # (nbranch, ne, ne1)
) -> None:
    """Contract tetrahedron double-delta weights with |g|^2 over [it_start, it_end)."""
    nbranch = g2_q.shape[1]
    nb_k = ei1.shape[1]
    nb_kq = ej1.shape[1]
    thr = 1e-10

    tsmall_a = np.empty((3, 4), dtype=np.float64)
    tsmall_b = np.empty((3, 4), dtype=np.float64)
    g_bar = np.empty((nb_kq, nbranch, 4), dtype=np.float64)
    ej_s = np.empty((nb_kq, 4), dtype=np.float64)

    for it in range(it_start, it_end):
        for ib in range(nb_k):
            s0, s1, s2, s3, i0, i1, i2, i3 = sort4(
                ei1[it, ib, 0], ei1[it, ib, 1], ei1[it, ib, 2], ei1[it, ib, 3]
            )
            if s3 - s0 <= thr:
                continue

            ie_start = np.searchsorted(e_grid, s0, side="left")
            ie_end = np.searchsorted(e_grid, s3, side="right")
            if ie_start >= ie_end:
                continue

            # Precompute leveled |g|^2 matrix elements once per active (it, ib)
            for ibp in range(nb_kq):
                ej_s[ibp, 0] = ej1[it, ibp, i0]
                ej_s[ibp, 1] = ej1[it, ibp, i1]
                ej_s[ibp, 2] = ej1[it, ibp, i2]
                ej_s[ibp, 3] = ej1[it, ibp, i3]
                for inu in range(nbranch):
                    gb0 = 0.0
                    gb1 = 0.0
                    gb2 = 0.0
                    gb3 = 0.0
                    for p in range(npts):
                        gval = g2_q[ik_20[it, p], inu, ib, ibp]
                        gb0 += wlsm[0, p] * gval
                        gb1 += wlsm[1, p] * gval
                        gb2 += wlsm[2, p] * gval
                        gb3 += wlsm[3, p] * gval
                    # Reorder columns to match sorted corners (i0, i1, i2, i3)
                    g_bar[ibp, inu, 0] = (
                        gb0 if i0 == 0 else (gb1 if i0 == 1 else (gb2 if i0 == 2 else gb3))
                    )
                    g_bar[ibp, inu, 1] = (
                        gb0 if i1 == 0 else (gb1 if i1 == 1 else (gb2 if i1 == 2 else gb3))
                    )
                    g_bar[ibp, inu, 2] = (
                        gb0 if i2 == 0 else (gb1 if i2 == 1 else (gb2 if i2 == 2 else gb3))
                    )
                    g_bar[ibp, inu, 3] = (
                        gb0 if i3 == 0 else (gb1 if i3 == 1 else (gb2 if i3 == 2 else gb3))
                    )

            for ie in range(ie_start, ie_end):
                eps = e_grid[ie]
                e0 = s0 - eps
                e1 = s1 - eps
                e2 = s2 - eps
                e3 = s3 - eps

                ntri = 0
                v_a = 0.0
                v_b = 0.0
                if e0 < 0.0 <= e1:
                    v_a = triangle_a1(e0, e1, e2, e3, tsmall_a)
                    ntri = 1
                elif e1 < 0.0 <= e2:
                    v_a = triangle_b1(e0, e1, e2, e3, tsmall_a)
                    v_b = triangle_b2(e0, e1, e2, e3, tsmall_b)
                    ntri = 2
                elif e2 < 0.0 < e3:
                    v_a = triangle_c1(e0, e1, e2, e3, tsmall_a)
                    ntri = 1
                else:
                    continue

                if v_a > thr:
                    for ibp in range(nb_kq):
                        ej2_0 = (
                            tsmall_a[0, 0] * ej_s[ibp, 0]
                            + tsmall_a[0, 1] * ej_s[ibp, 1]
                            + tsmall_a[0, 2] * ej_s[ibp, 2]
                            + tsmall_a[0, 3] * ej_s[ibp, 3]
                        )
                        ej2_1 = (
                            tsmall_a[1, 0] * ej_s[ibp, 0]
                            + tsmall_a[1, 1] * ej_s[ibp, 1]
                            + tsmall_a[1, 2] * ej_s[ibp, 2]
                            + tsmall_a[1, 3] * ej_s[ibp, 3]
                        )
                        ej2_2 = (
                            tsmall_a[2, 0] * ej_s[ibp, 0]
                            + tsmall_a[2, 1] * ej_s[ibp, 1]
                            + tsmall_a[2, 2] * ej_s[ibp, 2]
                            + tsmall_a[2, 3] * ej_s[ibp, 3]
                        )
                        ej_min = min(ej2_0, min(ej2_1, ej2_2))
                        ej_max = max(ej2_0, max(ej2_1, ej2_2))

                        if mode_id == 0:
                            ie1_s, ie1_e = 0, 1
                        elif mode_id == 1:
                            if eps < ej_min or eps > ej_max:
                                continue
                            ie1_s, ie1_e = 0, 1
                        else:
                            ie1_s = np.searchsorted(e1_grid, ej_min, side="left")
                            ie1_e = np.searchsorted(e1_grid, ej_max, side="right")

                        for ie1 in range(ie1_s, ie1_e):
                            eps1 = 0.0 if mode_id == 0 else (eps if mode_id == 1 else e1_grid[ie1])
                            w2_0, w2_1, w2_2, is_nested = dbldelta2_single(
                                ej2_0 - eps1, ej2_1 - eps1, ej2_2 - eps1, thr
                            )
                            if is_nested:
                                continue
                            ws0 = v_a * (
                                w2_0 * tsmall_a[0, 0]
                                + w2_1 * tsmall_a[1, 0]
                                + w2_2 * tsmall_a[2, 0]
                            )
                            ws1 = v_a * (
                                w2_0 * tsmall_a[0, 1]
                                + w2_1 * tsmall_a[1, 1]
                                + w2_2 * tsmall_a[2, 1]
                            )
                            ws2 = v_a * (
                                w2_0 * tsmall_a[0, 2]
                                + w2_1 * tsmall_a[1, 2]
                                + w2_2 * tsmall_a[2, 2]
                            )
                            ws3 = v_a * (
                                w2_0 * tsmall_a[0, 3]
                                + w2_1 * tsmall_a[1, 3]
                                + w2_2 * tsmall_a[2, 3]
                            )
                            for inu in range(nbranch):
                                out[inu, ie, ie1] += (
                                    ws0 * g_bar[ibp, inu, 0]
                                    + ws1 * g_bar[ibp, inu, 1]
                                    + ws2 * g_bar[ibp, inu, 2]
                                    + ws3 * g_bar[ibp, inu, 3]
                                )

                if ntri == 2 and v_b > thr:
                    for ibp in range(nb_kq):
                        ej2_0 = (
                            tsmall_b[0, 0] * ej_s[ibp, 0]
                            + tsmall_b[0, 1] * ej_s[ibp, 1]
                            + tsmall_b[0, 2] * ej_s[ibp, 2]
                            + tsmall_b[0, 3] * ej_s[ibp, 3]
                        )
                        ej2_1 = (
                            tsmall_b[1, 0] * ej_s[ibp, 0]
                            + tsmall_b[1, 1] * ej_s[ibp, 1]
                            + tsmall_b[1, 2] * ej_s[ibp, 2]
                            + tsmall_b[1, 3] * ej_s[ibp, 3]
                        )
                        ej2_2 = (
                            tsmall_b[2, 0] * ej_s[ibp, 0]
                            + tsmall_b[2, 1] * ej_s[ibp, 1]
                            + tsmall_b[2, 2] * ej_s[ibp, 2]
                            + tsmall_b[2, 3] * ej_s[ibp, 3]
                        )
                        ej_min = min(ej2_0, min(ej2_1, ej2_2))
                        ej_max = max(ej2_0, max(ej2_1, ej2_2))

                        if mode_id == 0:
                            ie1_s, ie1_e = 0, 1
                        elif mode_id == 1:
                            if eps < ej_min or eps > ej_max:
                                continue
                            ie1_s, ie1_e = 0, 1
                        else:
                            ie1_s = np.searchsorted(e1_grid, ej_min, side="left")
                            ie1_e = np.searchsorted(e1_grid, ej_max, side="right")

                        for ie1 in range(ie1_s, ie1_e):
                            eps1 = 0.0 if mode_id == 0 else (eps if mode_id == 1 else e1_grid[ie1])
                            w2_0, w2_1, w2_2, is_nested = dbldelta2_single(
                                ej2_0 - eps1, ej2_1 - eps1, ej2_2 - eps1, thr
                            )
                            if is_nested:
                                continue
                            ws0 = v_b * (
                                w2_0 * tsmall_b[0, 0]
                                + w2_1 * tsmall_b[1, 0]
                                + w2_2 * tsmall_b[2, 0]
                            )
                            ws1 = v_b * (
                                w2_0 * tsmall_b[0, 1]
                                + w2_1 * tsmall_b[1, 1]
                                + w2_2 * tsmall_b[2, 1]
                            )
                            ws2 = v_b * (
                                w2_0 * tsmall_b[0, 2]
                                + w2_1 * tsmall_b[1, 2]
                                + w2_2 * tsmall_b[2, 2]
                            )
                            ws3 = v_b * (
                                w2_0 * tsmall_b[0, 3]
                                + w2_1 * tsmall_b[1, 3]
                                + w2_2 * tsmall_b[2, 3]
                            )
                            for inu in range(nbranch):
                                out[inu, ie, ie1] += (
                                    ws0 * g_bar[ibp, inu, 0]
                                    + ws1 * g_bar[ibp, inu, 1]
                                    + ws2 * g_bar[ibp, inu, 2]
                                    + ws3 * g_bar[ibp, inu, 3]
                                )


@njit(cache=True)
def _tet_contract_seq(
    mode_id: int,
    ei1: np.ndarray,
    ej1: np.ndarray,
    g2_q: np.ndarray,
    ik_20: np.ndarray,
    wlsm: np.ndarray,
    npts: int,
    e_grid: np.ndarray,
    e1_grid: np.ndarray,
) -> np.ndarray:
    nk = g2_q.shape[0]
    nbranch = g2_q.shape[1]
    ne = e_grid.shape[0]
    ne1 = e1_grid.shape[0] if mode_id == 2 else 1
    out = np.zeros((nbranch, ne, ne1), dtype=np.float64)
    _tet_block_contract(
        0, ei1.shape[0], mode_id, ei1, ej1, g2_q, ik_20, wlsm, npts, e_grid, e1_grid, out
    )
    out /= 6.0 * float(nk)
    return out


@njit(parallel=True, cache=True)
def _tet_contract_par(
    mode_id: int,
    ei1: np.ndarray,
    ej1: np.ndarray,
    g2_q: np.ndarray,
    ik_20: np.ndarray,
    wlsm: np.ndarray,
    npts: int,
    e_grid: np.ndarray,
    e1_grid: np.ndarray,
    n_workers: int,
) -> np.ndarray:
    nk = g2_q.shape[0]
    nbranch = g2_q.shape[1]
    ne = e_grid.shape[0]
    ne1 = e1_grid.shape[0] if mode_id == 2 else 1
    ntet = ei1.shape[0]

    buf = np.zeros((n_workers, nbranch, ne, ne1), dtype=np.float64)
    block = (ntet + n_workers - 1) // n_workers
    for wid in prange(n_workers):
        it_start = wid * block
        it_end = min(ntet, it_start + block)
        if it_start < it_end:
            _tet_block_contract(
                it_start,
                it_end,
                mode_id,
                ei1,
                ej1,
                g2_q,
                ik_20,
                wlsm,
                npts,
                e_grid,
                e1_grid,
                buf[wid],
            )
    out = np.sum(buf, axis=0) / (6.0 * float(nk))
    return out


def _resolve_num_threads(num_threads: int | None) -> int:
    """Clamp the requested thread count to what Numba's thread pool allows."""
    if num_threads is None or num_threads <= 1:
        return 1
    max_threads = int(numba.config.NUMBA_NUM_THREADS)
    if num_threads > max_threads:
        warnings.warn(
            f"num_threads={num_threads} exceeds the {max_threads} threads available to Numba "
            f"(NUMBA_NUM_THREADS); using {max_threads}",
            RuntimeWarning,
            stacklevel=3,
        )
        return max_threads
    return int(num_threads)


@njit(parallel=True, cache=True)
def _level_kernel(
    eigvals: np.ndarray, kmap: np.ndarray, ik_20: np.ndarray, wlsm: np.ndarray, npts: int
) -> np.ndarray:
    """out[t, b, a] = sum_p wlsm[a, p] * eigvals[kmap[ik_20[t, p]], b]."""
    ntet = ik_20.shape[0]
    nb = eigvals.shape[1]
    out = np.zeros((ntet, nb, 4), dtype=np.float64)
    for it in prange(ntet):
        for p in range(npts):
            ik = kmap[ik_20[it, p]]
            w0 = wlsm[0, p]
            w1 = wlsm[1, p]
            w2 = wlsm[2, p]
            w3 = wlsm[3, p]
            for ib in range(nb):
                e = eigvals[ik, ib]
                out[it, ib, 0] += w0 * e
                out[it, ib, 1] += w1 * e
                out[it, ib, 2] += w2 * e
                out[it, ib, 3] += w3 * e
    return out


def level_eigenvalues(
    eigvals: np.ndarray,
    ik_20: np.ndarray,
    intmeth: str,
    kmap: np.ndarray | None = None,
) -> np.ndarray:
    """Project band energies onto the 4 tetrahedron corners, shape ``(ntet, nb, 4)``.

    For ``tetra_opt`` this applies the 20-point Kawamura LSM matrix; for ``tetra_linear``
    it returns the corner energies. ``kmap`` (e.g. the k -> k+q map) is applied to the
    stencil indices on the fly, so ``level_eigenvalues(e, ik20, m, ikq)`` equals
    ``level_eigenvalues(e[ikq], ik20, m)`` without the gathered copy. The k-side result does
    not depend on q, so callers should compute it once and pass it as ``ei1`` to
    :func:`integrate_q_chunk_tetra_numba`. Runs on the current Numba thread count.
    """
    wlsm, npts = get_wlsm(intmeth)
    eig = np.ascontiguousarray(eigvals, dtype=np.float64)
    if kmap is None:
        kmap_arr = np.arange(eig.shape[0], dtype=np.int64)
    else:
        kmap_arr = np.ascontiguousarray(kmap, dtype=np.int64)
    return _level_kernel(
        eig,
        kmap_arr,
        np.ascontiguousarray(ik_20, dtype=np.int64),
        np.ascontiguousarray(wlsm, dtype=np.float64),
        int(npts),
    )


def integrate_q_chunk_tetra_numba(
    mode: str,
    intmeth: str,
    g2_chunk: np.ndarray,
    q_indices: np.ndarray,
    ikq_map: np.ndarray,
    q0_mask: np.ndarray,
    e_eigvals_k: np.ndarray,
    e_eigvals_kq: np.ndarray,
    ik_20: np.ndarray,
    e_grid: np.ndarray | None,
    e1_grid: np.ndarray | None,
    w_ph: np.ndarray,
    ph_eigvals: np.ndarray,
    omega_cutoff: float,
    a2f_acc: np.ndarray,
    q0_strategy: str = "gaussian_fallback",
    L_k_q0: GaussianWeights | np.ndarray | None = None,
    L_kq_q0: GaussianWeights | np.ndarray | None = None,
    num_threads: int | None = None,
    ei1: np.ndarray | None = None,
) -> tuple[float, float]:
    """Integrate a chunk of q-points using native Numba Kawamura tetrahedra.

    ``ei1`` is the q-independent output of :func:`level_eigenvalues` for ``e_eigvals_k``;
    it is computed here when not given.
    """
    wlsm, npts = get_wlsm(intmeth)
    ik_20_full = np.ascontiguousarray(ik_20, dtype=np.int64)

    n_threads = _resolve_num_threads(num_threads)
    # Also bounds the prange levelling kernel (default 1 thread: safe with many MPI ranks)
    numba.set_num_threads(n_threads)

    mode_id = {"fs": 0, "ew": 1, "eew": 2}[mode]
    e_arr = np.array([0.0], dtype=np.float64) if mode == "fs" else np.ascontiguousarray(e_grid)
    e1_arr = (
        np.ascontiguousarray(e1_grid, dtype=np.float64)
        if mode == "eew" and e1_grid is not None
        else np.array([0.0], dtype=np.float64)
    )

    if ei1 is None:
        ei1 = level_eigenvalues(e_eigvals_k, ik_20_full, intmeth)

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
                    mode=mode,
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

        ej1 = level_eigenvalues(e_eigvals_kq, ik_20_full, intmeth, kmap=ikq_map[iq_int])

        if n_threads > 1:
            I_q = _tet_contract_par(
                mode_id, ei1, ej1, g2_q, ik_20_full, wlsm, npts, e_arr, e1_arr, n_threads
            )
        else:
            I_q = _tet_contract_seq(
                mode_id, ei1, ej1, g2_q, ik_20_full, wlsm, npts, e_arr, e1_arr
            )

        if mode == "fs":
            I_nu = I_q[:, 0, 0]
            accumulate_branch_spectra(a2f_acc, I_nu, w_ph[iq_int])
            for inu in range(I_nu.shape[0]):
                omega = float(ph_eigvals[iq_int, inu])
                if omega > omega_cutoff:
                    term = 2.0 * float(I_nu[inu]) / omega
                    lambda_sum += term
                    wlog_sum += term * math.log(omega)
        elif mode == "ew":
            accumulate_branch_spectra(a2f_acc, I_q[:, :, 0], w_ph[iq_int])
        else:
            accumulate_branch_spectra(a2f_acc, I_q, w_ph[iq_int])

    return lambda_sum, wlog_sum
