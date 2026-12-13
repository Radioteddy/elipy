"""Brillouin-zone mesh topology, O(Nk) k+q mapping, and Kawamura tetrahedron stencils."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def _wrap_unit_cube(x: np.ndarray) -> np.ndarray:
    """Map fractional coordinates into [0, 1); np.mod alone can return 1.0 for tiny negatives."""
    out = np.mod(np.asarray(x, dtype=np.float64), 1.0)
    out[out >= 1.0] = 0.0
    return out


def _is_diagonal_matrix(mat: np.ndarray) -> bool:
    return bool(np.all(mat == np.diag(np.diag(mat))))


def _infer_regular_mesh(
    pts: np.ndarray, atol: float = 1e-6
) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Infer a regular unshifted/shifted grid from arbitrary-ordered BZ fractional coordinates."""
    npts = int(pts.shape[0])
    if npts == 0:
        return False, None, None, None, None

    p0 = pts[0]
    diffs = np.mod(pts - p0[None, :], 1.0)
    ng = np.empty(3, dtype=np.int64)
    for d in range(3):
        col = diffs[:, d]
        pos = col[(col > atol) & (col < 1.0 - atol)]
        if pos.size == 0:
            ng[d] = 1
        else:
            step = float(np.min(pos))
            n_d = int(np.rint(1.0 / step))
            if n_d < 1 or not np.allclose(col * n_d, np.rint(col * n_d), atol=1e-4):
                return False, None, None, None, None
            ng[d] = n_d

    if int(np.prod(ng)) != npts:
        return False, None, None, None, None

    coords = np.rint(diffs * ng[None, :]).astype(np.int64) % ng[None, :]
    # Fortran canonical flat index: i1 + ng1 * i2 + ng1 * ng2 * i3
    flat = coords[:, 0] + ng[0] * coords[:, 1] + ng[0] * ng[1] * coords[:, 2]

    grid_to_gstore = np.full(npts, -1, dtype=np.int64)
    grid_to_gstore[flat] = np.arange(npts, dtype=np.int64)
    if np.any(grid_to_gstore < 0):
        return False, None, None, None, None

    return True, ng, coords, flat, grid_to_gstore


def _build_kawamura_stencil(
    ng: np.ndarray, bvec: np.ndarray, grid_to_gstore: np.ndarray
) -> np.ndarray:
    """Build 20-point Kawamura tetrahedron stencils mapped directly to GSTORE indices.

    Follows the shortest-main-diagonal 6-tetrahedra subcell decomposition and the
    20-point sampling table (Table I & Fig. 3) of Kawamura, Gohda, and Tsuneyuki,
    Phys. Rev. B 89, 094515 (2014).

    Parameters
    ----------
    ng : np.ndarray, shape (3,)
        Grid divisions (ng1, ng2, ng3).
    bvec : np.ndarray, shape (3, 3)
        Reciprocal lattice vectors as rows (b1, b2, b3).
    grid_to_gstore : np.ndarray, shape (prod(ng),)
        Maps canonical Fortran grid index ``i1 + ng1*i2 + ng1*ng2*i3`` to GSTORE index.

    Returns
    -------
    np.ndarray, shape (6 * prod(ng), 20), dtype int64
        20 stencil point indices (in GSTORE ordering) for each tetrahedron.
    """
    b2 = bvec / ng[:, None]
    diagonals = np.array(
        [
            -b2[0] + b2[1] + b2[2],
            b2[0] - b2[1] + b2[2],
            b2[0] + b2[1] - b2[2],
            b2[0] + b2[1] + b2[2],
        ],
        dtype=np.float64,
    )
    itype = int(np.argmin(np.einsum("ij,ij->i", diagonals, diagonals)))

    ivvec0 = np.zeros(4, dtype=np.int64)
    divvec = np.eye(4, dtype=np.int64)
    ivvec0[itype] = 1
    divvec[itype, itype] = -1

    ivvec = np.zeros((6, 20, 3), dtype=np.int64)
    it = 0
    for p1 in range(3):
        for p2 in range(3):
            if p2 == p1:
                continue
            for p3 in range(3):
                if p3 == p1 or p3 == p2:
                    continue
                c0 = ivvec0[:3]
                c1 = c0 + divvec[:3, p1]
                c2 = c1 + divvec[:3, p2]
                c3 = c2 + divvec[:3, p3]
                ivvec[it, 0] = c0
                ivvec[it, 1] = c1
                ivvec[it, 2] = c2
                ivvec[it, 3] = c3
                it += 1

    # Additional 16 points from Table I of Kawamura et al. (PRB 89, 094515)
    c0, c1, c2, c3 = ivvec[:, 0], ivvec[:, 1], ivvec[:, 2], ivvec[:, 3]
    ivvec[:, 4] = 2 * c0 - c1
    ivvec[:, 5] = 2 * c1 - c2
    ivvec[:, 6] = 2 * c2 - c3
    ivvec[:, 7] = 2 * c3 - c0

    ivvec[:, 8] = 2 * c0 - c2
    ivvec[:, 9] = 2 * c1 - c3
    ivvec[:, 10] = 2 * c2 - c0
    ivvec[:, 11] = 2 * c3 - c1

    ivvec[:, 12] = 2 * c0 - c3
    ivvec[:, 13] = 2 * c1 - c0
    ivvec[:, 14] = 2 * c2 - c1
    ivvec[:, 15] = 2 * c3 - c2

    ivvec[:, 16] = c3 - c0 + c1
    ivvec[:, 17] = c0 - c1 + c2
    ivvec[:, 18] = c1 - c2 + c3
    ivvec[:, 19] = c2 - c3 + c0

    # Generate all subcell base indices in Fortran canonical order (i1 fastest)
    i1 = np.arange(ng[0], dtype=np.int64)
    i2 = np.arange(ng[1], dtype=np.int64)
    i3 = np.arange(ng[2], dtype=np.int64)
    g1, g2, g3 = np.meshgrid(i1, i2, i3, indexing="ij")
    # Flatten in Fortran order so i1 varies fastest
    base = np.stack([g1.ravel(order="F"), g2.ravel(order="F"), g3.ravel(order="F")], axis=1)

    # Broadcast: (n_cells, 1, 1, 3) + (1, 6, 20, 3) -> (n_cells, 6, 20, 3)
    pts = (base[:, None, None, :] + ivvec[None, :, :, :]) % ng[None, None, None, :]
    flat = pts[..., 0] + ng[0] * pts[..., 1] + ng[0] * ng[1] * pts[..., 2]
    return np.ascontiguousarray(grid_to_gstore[flat.reshape(-1, 20)], dtype=np.int64)


@dataclass
class BZMesh:
    """Brillouin-zone mesh mappings and lazy tetrahedron stencils."""

    nk: int
    nq: int
    bvec: np.ndarray
    ngk: np.ndarray | None
    kshift: np.ndarray | None
    is_regular_tetra_kmesh: bool
    k_gstore_to_grid: np.ndarray | None
    k_grid_to_gstore: np.ndarray | None
    ikq_map: np.ndarray
    q0_mask: np.ndarray
    ngq: np.ndarray | None
    is_regular_tetra_qmesh: bool
    q_gstore_to_grid: np.ndarray | None
    q_grid_to_gstore: np.ndarray | None
    _k_ik20: np.ndarray | None = None
    _q_ik20: np.ndarray | None = None

    @classmethod
    def from_gstore(
        cls,
        kbz: np.ndarray,
        qbz: np.ndarray,
        bvec: np.ndarray,
        kptrlatt: np.ndarray,
        shiftk: np.ndarray,
        atol: float = 1e-6,
    ) -> BZMesh:
        nk = int(kbz.shape[0])
        nq = int(qbz.shape[0])

        kptrlatt = np.asarray(kptrlatt, dtype=np.int64)
        shiftk = np.asarray(shiftk, dtype=np.float64)

        is_diag = _is_diagonal_matrix(kptrlatt)
        single_shift = shiftk.shape[0] == 1

        if is_diag and single_shift:
            ngk = np.diag(kptrlatt).astype(np.int64)
            kshift = shiftk[0].astype(np.float64)
            if int(np.prod(ngk)) != nk:
                raise ValueError(
                    f"Diagonal kptrlatt {ngk.tolist()} implies {int(np.prod(ngk))} k-points, "
                    f"but GSTORE has nk={nk}"
                )
            k_scaled = kbz * ngk[None, :] - kshift[None, :]
            k_coords = np.rint(k_scaled).astype(np.int64)
            if not np.allclose(k_scaled, k_coords, atol=atol):
                raise ValueError("gstore_kbz coordinates do not match kptrlatt/shiftk grid")
            k_coords %= ngk[None, :]

            k_gstore_to_grid = (
                k_coords[:, 0] + ngk[0] * k_coords[:, 1] + ngk[0] * ngk[1] * k_coords[:, 2]
            )
            k_grid_to_gstore = np.full(nk, -1, dtype=np.int64)
            k_grid_to_gstore[k_gstore_to_grid] = np.arange(nk, dtype=np.int64)
            if np.any(k_grid_to_gstore < 0):
                raise ValueError("gstore_kbz does not cover the full k-mesh bijectively")

            # O(Nk) modular integer k + q mapping
            ikq_map = np.empty((nq, nk), dtype=np.int32)
            for iq in range(nq):
                dq_float = qbz[iq] * ngk
                dq = np.rint(dq_float).astype(np.int64)
                if not np.allclose(dq_float, dq, atol=atol):
                    raise ValueError(
                        f"q-point {iq} ({qbz[iq].tolist()}) is not commensurate with "
                        f"k-mesh {ngk.tolist()}"
                    )
                kq_coords = (k_coords + dq[None, :]) % ngk[None, :]
                kq_flat = (
                    kq_coords[:, 0] + ngk[0] * kq_coords[:, 1] + ngk[0] * ngk[1] * kq_coords[:, 2]
                )
                ikq_map[iq] = k_grid_to_gstore[kq_flat].astype(np.int32)

            is_regular_tetra_kmesh = True
        else:
            # Fallback for non-diagonal kptrlatt or nshiftk > 1 (Gaussian allowed, tetra rejected)
            ngk = None
            kshift = None
            k_gstore_to_grid = None
            k_grid_to_gstore = None
            is_regular_tetra_kmesh = False
            ikq_map = cls._build_ikq_general(kbz, qbz, atol=atol)

        q0_mask = np.all(np.abs(qbz - np.rint(qbz)) < 1e-8, axis=1)

        is_reg_q, ngq, _, q_gstore_to_grid, q_grid_to_gstore = _infer_regular_mesh(qbz, atol=atol)

        return cls(
            nk=nk,
            nq=nq,
            bvec=np.asarray(bvec, dtype=np.float64),
            ngk=ngk,
            kshift=kshift,
            is_regular_tetra_kmesh=is_regular_tetra_kmesh,
            k_gstore_to_grid=k_gstore_to_grid,
            k_grid_to_gstore=k_grid_to_gstore,
            ikq_map=ikq_map,
            q0_mask=q0_mask,
            ngq=ngq,
            is_regular_tetra_qmesh=is_reg_q,
            q_gstore_to_grid=q_gstore_to_grid,
            q_grid_to_gstore=q_grid_to_gstore,
        )

    @staticmethod
    def _build_ikq_general(kbz: np.ndarray, qbz: np.ndarray, atol: float = 1e-6) -> np.ndarray:
        """Map k+q -> k modulo reciprocal lattice vectors for non-diagonal grids.

        Uses a periodic KD-tree on the unit cube of fractional coordinates
        (Chebyshev distance), i.e. O(Nk log Nk) time and O(Nk) memory per q-point.
        """
        nq = int(qbz.shape[0])
        nk = int(kbz.shape[0])
        ikq_map = np.empty((nq, nk), dtype=np.int32)
        kbz_mod = _wrap_unit_cube(kbz)
        tree = cKDTree(kbz_mod, boxsize=1.0)
        for iq in range(nq):
            kq_mod = _wrap_unit_cube(kbz_mod + qbz[iq][None, :])
            min_dist, best = tree.query(kq_mod, k=1, p=np.inf)
            bad = np.where(min_dist > atol)[0]
            if bad.size > 0:
                raise ValueError(
                    f"q-point {iq} ({qbz[iq].tolist()}) is not commensurate with k-mesh: "
                    f"no match for k-point index {int(bad[0])}"
                )
            ikq_map[iq] = best.astype(np.int32)
        return ikq_map

    def get_k_tetrahedra(self) -> np.ndarray:
        """Return (6 * nk, 20) Kawamura stencil indices in GSTORE k-ordering."""
        if not self.is_regular_tetra_kmesh or self.ngk is None or self.k_grid_to_gstore is None:
            raise ValueError(
                "Tetrahedron integration over k requires a diagonal kptrlatt with nshiftk == 1"
            )
        if self._k_ik20 is None:
            self._k_ik20 = _build_kawamura_stencil(self.ngk, self.bvec, self.k_grid_to_gstore)
        return self._k_ik20

    def get_q_tetrahedra(self) -> np.ndarray:
        """Return (6 * nq, 20) Kawamura stencil indices in GSTORE q-ordering."""
        if not self.is_regular_tetra_qmesh or self.ngq is None or self.q_grid_to_gstore is None:
            raise ValueError(
                "Tetrahedron integration over q requires a complete regular q-mesh"
            )
        if self._q_ik20 is None:
            self._q_ik20 = _build_kawamura_stencil(self.ngq, self.bvec, self.q_grid_to_gstore)
        return self._q_ik20
