"""Loaded-face area estimates on the bodies' reference exterior surfaces.

The face inventory is fixed at setup. Current geometry supplies each face's
area, cell activity supplies its presence, and nodal force supplies its
loaded mask. The ANY and ALL vertex rules are distinct proxies, not exact
contact interface integration. Newly exposed interior faces do not join
this reporting inventory; the force-producing contact boundary is managed
separately.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True, eq=False)
class ExteriorFaces:
    """Reference exterior faces retained on this rank for area reporting.

    Triangles repeat their third vertex in the four-entry vertex table.
    Owner-cell activity removes a face after deletion. Body indices are
    zero for the target and one for the projectile population.
    """

    verts: np.ndarray  # (n, 4) int64 local vertex ids
    tri: np.ndarray  # (n,) bool
    owner: np.ndarray  # (n,) int64 local cell index
    body: np.ndarray  # (n,) int64

    @classmethod
    def build(
        cls, loops: Sequence[Sequence[int]], owners: npt.ArrayLike, bodies: npt.ArrayLike
    ) -> ExteriorFaces:
        """Build from loops of 3 or 4 local ids, owner cells and bodies."""
        n = len(loops)
        verts = np.empty((n, 4), dtype=np.int64)
        tri = np.empty(n, dtype=bool)
        for i, loop in enumerate(loops):
            if len(loop) not in (3, 4):
                raise ValueError("an exterior face has 3 or 4 vertices")
            tri[i] = len(loop) == 3
            verts[i] = (*loop, loop[2]) if tri[i] else loop
        return cls(
            verts,
            tri,
            np.asarray(owners, dtype=np.int64).reshape(n),
            np.asarray(bodies, dtype=np.int64).reshape(n),
        )


def carea_parts(
    faces: ExteriorFaces,
    activity: npt.NDArray[np.float64],
    coords: npt.NDArray[np.float64],
    loaded: npt.NDArray[np.bool_],
) -> tuple[float, float, float, float]:
    """Return local current-area sums [m^2]: bullet ANY/ALL, plate ANY/ALL.

    Only active reference-exterior faces count. ANY requires at least one
    loaded vertex; ALL requires every vertex to carry a nonzero contact
    force. The area rule uses half the edge cross product for triangles and
    half the diagonal cross product for quads. Both sums use the same
    masked-array reduction, preserving ALL <= ANY. Only counted faces need
    geometry.
    """
    n = len(faces.owner)
    if (
        coords.ndim != 2
        or coords.shape[1:] != (3,)
        or loaded.shape != (len(coords),)
        or activity.ndim != 1
        or faces.verts.shape != (n, 4)
        or faces.tri.shape != (n,)
        or faces.owner.shape != (n,)
        or faces.body.shape != (n,)
    ):
        raise ValueError("contact-area inputs require aligned exterior faces and nodal arrays")
    L = loaded[faces.verts]
    live = activity[faces.owner] > 0.0
    counted = (live & L.any(axis=1), live & L.all(axis=1))
    if not np.any(counted[0]):
        return (0.0, 0.0, 0.0, 0.0)
    P = coords[faces.verts[counted[0]]]
    tri = faces.tri[counted[0], None]
    a = np.where(
        tri, P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    )  # triangle (P1 - P0) x (P2 - P0), quad (P2 - P0) x (P3 - P1)
    b = np.where(tri, P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    area = np.zeros(n)
    area[counted[0]] = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
    return tuple(  # type: ignore[return-value]
        float(np.sum(np.where((faces.body == body) & c, area, 0.0)))
        for body in (1, 0)
        for c in counted
    )
