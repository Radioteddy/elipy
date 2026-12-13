"""Kawamura tetrahedron primitives (PRB 89, 094515) in Numba-compiled kernels."""

from __future__ import annotations

import numpy as np
from numba import njit

# 4x20 least-squares leveling matrix P from Eqs. (17)-(21) of
# M. Kawamura, Y. Gohda, and S. Tsuneyuki, Phys. Rev. B 89, 094515 (2014).
WLSM_OPT: np.ndarray = (
    np.array(
        [
            # P^(1) (cols 0..3)
            [1440, 0, 30, 0, -38, 7, 17, -28, -56, 9, -46, 9, -38, -28, 17, 7, -18, -18, 12, -18],
            [0, 1440, 0, 30, -28, -38, 7, 17, 9, -56, 9, -46, 7, -38, -28, 17, -18, -18, -18, 12],
            [30, 0, 1440, 0, 17, -28, -38, 7, -46, 9, -56, 9, 17, 7, -38, -28, 12, -18, -18, -18],
            [0, 30, 0, 1440, 7, 17, -28, -38, 9, -46, 9, -56, -28, 17, 7, -38, -18, 12, -18, -18],
        ],
        dtype=np.float64,
    )
    / 1260.0
)

WLSM_LIN: np.ndarray = np.zeros((4, 20), dtype=np.float64)
WLSM_LIN[:4, :4] = np.eye(4, dtype=np.float64)


def get_wlsm(intmeth: str) -> tuple[np.ndarray, int]:
    """Return (4x20 leveling matrix, active stencil point count) for a tetrahedron scheme."""
    if intmeth == "tetra_linear":
        return WLSM_LIN, 4
    if intmeth == "tetra_opt":
        return WLSM_OPT, 20
    raise ValueError(f"Expected 'tetra_linear' or 'tetra_opt', got {intmeth!r}")


@njit(cache=True)
def sort4(
    a0: float, a1: float, a2: float, a3: float
) -> tuple[float, float, float, float, int, int, int, int]:
    """Sort 4 floats ascending and return sorted values + original 0-based indices."""
    i0, i1, i2, i3 = 0, 1, 2, 3
    if a0 > a1:
        a0, a1 = a1, a0
        i0, i1 = i1, i0
    if a2 > a3:
        a2, a3 = a3, a2
        i2, i3 = i3, i2
    if a0 > a2:
        a0, a2 = a2, a0
        i0, i2 = i2, i0
    if a1 > a3:
        a1, a3 = a3, a1
        i1, i3 = i3, i1
    if a1 > a2:
        a1, a2 = a2, a1
        i1, i2 = i2, i1
    return a0, a1, a2, a3, i0, i1, i2, i3


@njit(cache=True)
def sort3(a0: float, a1: float, a2: float) -> tuple[float, float, float, int, int, int]:
    """Sort 3 floats ascending and return sorted values + original 0-based indices."""
    i0, i1, i2 = 0, 1, 2
    if a0 > a1:
        a0, a1 = a1, a0
        i0, i1 = i1, i0
    if a1 > a2:
        a1, a2 = a2, a1
        i1, i2 = i2, i1
    if a0 > a1:
        a0, a1 = a1, a0
        i0, i1 = i1, i0
    return a0, a1, a2, i0, i1, i2


@njit(cache=True)
def triangle_a1(
    e0: float, e1: float, e2: float, e3: float, tsmall: np.ndarray
) -> float:
    """Cut iso-surface triangle when e0 < 0 <= e1 (or e0 <= 0 < e1). Returns area factor V."""
    a21 = -e0 / (e1 - e0)
    a12 = e1 / (e1 - e0)
    a31 = -e0 / (e2 - e0)
    a13 = e2 / (e2 - e0)
    a41 = -e0 / (e3 - e0)
    a14 = e3 / (e3 - e0)

    v = 3.0 * a21 * a31 / (e3 - e0)

    tsmall[0, 0] = a12
    tsmall[0, 1] = a21
    tsmall[0, 2] = 0.0
    tsmall[0, 3] = 0.0

    tsmall[1, 0] = a13
    tsmall[1, 1] = 0.0
    tsmall[1, 2] = a31
    tsmall[1, 3] = 0.0

    tsmall[2, 0] = a14
    tsmall[2, 1] = 0.0
    tsmall[2, 2] = 0.0
    tsmall[2, 3] = a41
    return v


@njit(cache=True)
def triangle_b1(
    e0: float, e1: float, e2: float, e3: float, tsmall: np.ndarray
) -> float:
    """Cut first iso-surface triangle when e1 < 0 <= e2 (or e1 <= 0 < e2)."""
    a31 = -e0 / (e2 - e0)
    a13 = e2 / (e2 - e0)
    a41 = -e0 / (e3 - e0)
    a14 = e3 / (e3 - e0)
    a24 = e3 / (e3 - e1)
    a42 = -e1 / (e3 - e1)

    v = 3.0 * a41 * a24 / (e2 - e0)

    tsmall[0, 0] = a13
    tsmall[0, 1] = 0.0
    tsmall[0, 2] = a31
    tsmall[0, 3] = 0.0

    tsmall[1, 0] = a14
    tsmall[1, 1] = 0.0
    tsmall[1, 2] = 0.0
    tsmall[1, 3] = a41

    tsmall[2, 0] = 0.0
    tsmall[2, 1] = a24
    tsmall[2, 2] = 0.0
    tsmall[2, 3] = a42
    return v


@njit(cache=True)
def triangle_b2(
    e0: float, e1: float, e2: float, e3: float, tsmall: np.ndarray
) -> float:
    """Cut second iso-surface triangle when e1 < 0 <= e2 (or e1 <= 0 < e2)."""
    a31 = -e0 / (e2 - e0)
    a13 = e2 / (e2 - e0)
    a23 = e2 / (e2 - e1)
    a32 = -e1 / (e2 - e1)
    a24 = e3 / (e3 - e1)
    a42 = -e1 / (e3 - e1)

    v = 3.0 * a23 * a42 / (e2 - e0)

    tsmall[0, 0] = a13
    tsmall[0, 1] = 0.0
    tsmall[0, 2] = a31
    tsmall[0, 3] = 0.0

    tsmall[1, 0] = 0.0
    tsmall[1, 1] = a23
    tsmall[1, 2] = a32
    tsmall[1, 3] = 0.0

    tsmall[2, 0] = 0.0
    tsmall[2, 1] = a24
    tsmall[2, 2] = 0.0
    tsmall[2, 3] = a42
    return v


@njit(cache=True)
def triangle_c1(
    e0: float, e1: float, e2: float, e3: float, tsmall: np.ndarray
) -> float:
    """Cut iso-surface triangle when e2 < 0 <= e3 (or e2 <= 0 < e3)."""
    a41 = -e0 / (e3 - e0)
    a14 = e3 / (e3 - e0)
    a42 = -e1 / (e3 - e1)
    a24 = e3 / (e3 - e1)
    a43 = -e2 / (e3 - e2)
    a34 = e3 / (e3 - e2)

    v = 3.0 * a14 * a24 / (e3 - e2)

    tsmall[0, 0] = a14
    tsmall[0, 1] = 0.0
    tsmall[0, 2] = 0.0
    tsmall[0, 3] = a41

    tsmall[1, 0] = 0.0
    tsmall[1, 1] = a24
    tsmall[1, 2] = 0.0
    tsmall[1, 3] = a42

    tsmall[2, 0] = 0.0
    tsmall[2, 1] = 0.0
    tsmall[2, 2] = a34
    tsmall[2, 3] = a43
    return v


@njit(cache=True)
def dbldelta2_single(
    ej0: float, ej1: float, ej2: float, thr: float = 1e-10
) -> tuple[float, float, float, bool]:
    """2nd-step line-intersection weights on an iso-surface triangle.

    Returns ``(w0, w1, w2, is_nested)`` where ``is_nested`` flags a degenerate
    flat triangle (``max(|ej|) < thr``) instead of aborting the process.
    """
    max_abs = max(abs(ej0), max(abs(ej1), abs(ej2)))
    if max_abs < thr:
        return 0.0, 0.0, 0.0, True

    s0, s1, s2, i0, i1, i2 = sort3(ej0, ej1, ej2)

    w0, w1, w2 = 0.0, 0.0, 0.0
    if abs(s0) < thr and abs(s1) < thr and s2 >= thr:
        # Shared tetrahedron edge lies on 0: split weight symmetrically across adjacent faces
        ws0 = 0.5 / s2
        ws1 = 0.5 / s2
        ws2 = 0.0
    elif s0 <= -thr and abs(s1) < thr and abs(s2) < thr:
        ws0 = 0.0
        ws1 = 0.5 / (-s0)
        ws2 = 0.5 / (-s0)
    elif (s0 < 0.0 <= s1) or (s0 <= 0.0 < s1):
        a21 = -s0 / (s1 - s0)
        a12 = s1 / (s1 - s0)
        a31 = -s0 / (s2 - s0)
        a13 = s2 / (s2 - s0)
        v = a21 / (s2 - s0)
        ws0 = v * (a12 + a13)
        ws1 = v * a21
        ws2 = v * a31
    elif (s1 <= 0.0 < s2) or (s1 < 0.0 <= s2):
        a31 = -s0 / (s2 - s0)
        a13 = s2 / (s2 - s0)
        a32 = -s1 / (s2 - s1)
        a23 = s2 / (s2 - s1)
        v = a23 / (s2 - s0)
        ws0 = v * a13
        ws1 = v * a23
        ws2 = v * (a31 + a32)
    else:
        return 0.0, 0.0, 0.0, False

    if i0 == 0:
        w0 = ws0
    elif i0 == 1:
        w1 = ws0
    else:
        w2 = ws0

    if i1 == 0:
        w0 = ws1
    elif i1 == 1:
        w1 = ws1
    else:
        w2 = ws1

    if i2 == 0:
        w0 = ws2
    elif i2 == 1:
        w1 = ws2
    else:
        w2 = ws2

    return w0, w1, w2, False
