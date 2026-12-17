"""Surface-distance observations for optional contact captures.

These read-only helpers inspect captured geometry and distance bounds using
the selected kernels. They do not decide contact admission or produce
forces; functional projection, rim eligibility and state authority live in
imppy/contact.
"""

import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from imppy.contact import geometry as _cg

if TYPE_CHECKING:
    from imppy.contact.kernels import ContactKernels


def _face_atol(pts: npt.NDArray[np.float64]) -> float:
    """Return the certificate floor atol = (_CP_CERT_FLOOR_REL |J|)^2."""
    if len(pts) not in (3, 4):
        return 0.0
    P = pts if len(pts) == 4 else np.vstack((pts, pts[2:3]))
    jn = max(
        _cg._norm3_fresh(0.25 * (-P[0] + P[1] + P[2] - P[3])),
        _cg._norm3_fresh(0.25 * (-P[0] - P[1] + P[2] + P[3])),
    )
    a = _cg._CP_CERT_FLOOR_REL * jn
    return a * a


def face_certificate(
    pts: npt.NDArray[np.float64], x: npt.NDArray[np.float64], d2: float, kernels: "ContactKernels"
) -> tuple[float, float, float] | tuple[None, None, float]:
    """Run the ONE per-face certificate of surface_bounds and face_bounds.

    Returns (U_c, bound2, atol): the certificate's final U and
    bound2 = max(U_c (1 - rtol) - atol, 0) when it certified within its
    budget, else (None, None, atol); (None, None, nan) for another polygon.
    The d2 argument is the caller's independent evaluated upper bound,
    whose parametric coordinates this helper does not own. It cannot be
    paired with an invented (0, 0) seed. The caller still takes min(d2,
    U_c) after certification.
    """
    if len(pts) not in (3, 4):
        return None, None, np.nan
    P = pts if len(pts) == 4 else np.vstack((pts, pts[2:3]))
    atol = _face_atol(pts)
    if not math.isfinite(d2) or d2 < 0.0:
        return None, None, atol
    # Actual feasible centre of the original Q1 patch, query-local and with
    # scalar reductions. The certificate itself encloses these original
    # inputs; a rounded world point never supplies its upper-bound
    # authority.
    r = [0.0, 0.0, 0.0]
    for i in range(4):
        for j in range(3):
            r[j] += 0.25 * (float(P[i][j]) - float(x[j]))
    seed = ((0.0 + r[0] * r[0]) + r[2] * r[2]) + r[1] * r[1]
    ok, U_c, _, _, _ = kernels.certify_global(
        P,
        x,
        seed,
        0.0,
        0.0,
        rtol=_cg._CP_CERT_RTOL,
        atol=atol,
        max_boxes=_cg._CP_CERT_MAX_BOXES,
        max_levels=40,
    )
    if not ok:
        return None, None, atol
    return float(U_c), max(float(U_c) * (1.0 - _cg._CP_CERT_RTOL) - atol, 0.0), atol


def shadow_d2(
    shadow: tuple[tuple[tuple[int, ...], int], ...],
    coordinates: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    cap2: float,
    *,
    kernels: "ContactKernels",
) -> float:
    """Return the squared distance from x to the nearest shadow face."""
    return surface_d2([loop for loop, _ in shadow], coordinates, x, cap2, kernels=kernels)


def _box_distance_squared(pts: npt.NDArray[np.float64], x: npt.NDArray[np.float64]) -> float:
    """Return squared distance to a face's vertex box in scalar order."""
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    dx = max(float(lo[0]) - float(x[0]), float(x[0]) - float(hi[0]), 0.0)
    dy = max(float(lo[1]) - float(x[1]), float(x[1]) - float(hi[1]), 0.0)
    dz = max(float(lo[2]) - float(x[2]), float(x[2]) - float(hi[2]), 0.0)
    return dx * dx + dy * dy + dz * dz


def _projection_distance_squared(
    loop: tuple[int, ...],
    pts: npt.NDArray[np.float64],
    normal: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    kernels: "ContactKernels",
) -> float:
    """Evaluate the projection and reject an invalid squared distance."""
    d2 = float(kernels.face_closest_eval(list(loop), pts, normal, x, assume_ordered=True)[6])
    if not np.isfinite(d2) or d2 < 0:
        raise ValueError("invalid surface face projection")
    return d2


def surface_d2(
    loops: list[tuple[int, ...]],
    coordinates: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    cap2: float,
    *,
    kernels: "ContactKernels",
) -> float:
    """Return the squared distance from x to the nearest of `loops`."""
    x = np.asarray(x, dtype=float)
    best = np.inf
    for loop in loops:
        pts = coordinates[np.asarray(loop, dtype=np.int64)]
        if _box_distance_squared(pts, x) > cap2:
            continue
        normal = kernels.polygon_normal_newell(pts)
        other2 = _projection_distance_squared(loop, pts, normal, x, kernels)
        best = min(best, other2)
    return best


def surface_bounds(
    loops: list[tuple[int, ...]],
    coordinates: npt.NDArray[np.float64],
    x: npt.ArrayLike,
    cap2: float,
    *,
    kernels: "ContactKernels",
    with_face: bool = False,
    face_bounds: list[float] | None = None,
) -> tuple[float, float, int, int] | tuple[float, float, int, int, int]:
    """Return two-sided bounds on the distance from x to surface `loops`.

    Returns (U2, L, n_unverified, n_box):
    - U2: the smallest evaluated d^2 (inf if none) -- every returned point
      lies on its face: an upper bound;
    - L: a CERTIFIED lower bound of the DISTANCE, the minimum over the
      faces of: an evaluated face -> the global subdivision certificate run
      HERE (kernels.certify_global returns the global certificate; the
      local convex/KKT repair and triangle projection do not themselves
      certify it), from the evaluated d^2, on the bilinear patch of the
      quadrilateral or of the triangle COLLAPSED as (p0, p1, p2, p2) (the
      Duffy map: its image is exactly the triangle; the collapse vertex
      affects tightness only): no point below U_c (1 - rtol) - atol (its
      own final U_c, atol = (_CP_CERT_FLOOR_REL J)^2, J
      quad_closest_robust's of that patch); a pruned face, or an evaluated
      face whose certificate exhausts its budget (a sliver), -> its box
      distance (n_box counts the evaluated ones); each face's bound less
      the rounding allowance 64 eps x its coordinate scale;
    - n_unverified: the engine's own evaluations reported unverified (the
      CP statistics of each one).
    The caller isolates the run's statistics (isolated_geometry_stats).
    L <= U is not forced; the capture records any inconsistent enclosure.
    With with_face, a fifth value is the index attaining U2 (the first
    strict decrease, evaluated d^2 or the certificate's own U; -1 if none).
    face_bounds: a list receiving each loop's own certified lower bound of
    the distance, in loop order (the terms of L's minimum).
    """
    x = np.asarray(x, dtype=float)
    xs = float(np.max(np.abs(x)))
    eps64 = 64.0 * np.finfo(float).eps
    best, lower, unverified, boxed, best_g = np.inf, np.inf, 0, 0, -1
    for g, loop in enumerate(loops):
        pts = coordinates[np.asarray(loop, dtype=np.int64)]
        box2 = _box_distance_squared(pts, x)
        allow = eps64 * max(float(np.max(np.abs(pts))), xs)
        if box2 > cap2:
            face_lower = max(math.sqrt(box2) - allow, 0.0)
            lower = min(lower, face_lower)
            if face_bounds is not None:
                face_bounds.append(face_lower)
            continue
        normal = kernels.polygon_normal_newell(pts)
        before = _cg._CP_STATS["unverified"]
        other2 = _projection_distance_squared(loop, pts, normal, x, kernels)
        if other2 < best:
            best, best_g = other2, g
        unverified += int(_cg._CP_STATS["unverified"] != before)
        U_c, bound2, _ = face_certificate(
            pts, x, other2, kernels
        )  # the certificate's own statement, run here
        if U_c is not None and U_c < best:
            best, best_g = U_c, g
        if bound2 is None:
            boxed += 1
            bound2 = box2
        face_lower = max(math.sqrt(bound2) - allow, 0.0)
        lower = min(lower, face_lower)
        if face_bounds is not None:
            face_bounds.append(face_lower)
    if with_face:
        return best, lower, unverified, boxed, best_g
    return best, lower, unverified, boxed
