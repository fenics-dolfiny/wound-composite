"""Certified finite-element body membership for reverse contact selection.

Authority is the image of a closed reference element under its trilinear
(hex), multiaffine (wedge) or affine (tet) map: the volume bounded by the
corresponding contact faces. classify_cell uses convex-hull exclusion,
Krawczyk inclusion and cell-validity evidence, returning INSIDE, OUTSIDE or
INDETERMINATE. Uncertain membership does not establish penetration.

The reverse selector uses this evidence beside the unfiltered nearest
boundary. For a certified inside point, a nonnegative selected gap becomes
-sqrt(gap^2+dip^2), with dip=0 and the nearest face/point/weights
unchanged. An exactly zero boundary distance remains grazing. A farther
filtered or hysteretic face cannot replace the physical nearest boundary.
Consumers: nts._reverse_search_batch and cpp/reverse.hpp reverse_select.

point_in_cell's 5/3/1-tetrahedron hull decomposition of hex/wedge/tet is a
separate diagnostic, not admission authority: on warped cells it may
include points outside the actual FE domain. Its explicit scalar order is
mirrored by cpp/membership.hpp; flat tetrahedra contribute no diagnostic
interior.
"""

import math
from collections import deque
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from fractions import Fraction

CONTACT_CELL_POSITIVE_UNCLASSIFIED = 3


def contact_cell_positive(verdict: int | npt.NDArray[np.int64]) -> bool | npt.NDArray[np.bool_]:
    """Physical admission, independent of the optional EPS_J band proof."""
    return (verdict == 1) | (verdict == 2) | (verdict == CONTACT_CELL_POSITIVE_UNCLASSIFIED)


# the hull's tetrahedra by corner count, in the solver corner order (the
# G36 table)
HULL_TETRAHEDRA = {
    8: ((0, 2, 5, 7), (1, 0, 2, 5), (3, 0, 2, 7), (4, 0, 5, 7), (6, 2, 5, 7)),
    6: ((0, 1, 2, 3), (3, 1, 2, 5), (3, 1, 5, 4)),
    4: ((0, 1, 2, 3),),
}
FLAT = 64.0 * float(np.finfo(float).eps)  # |6V| <= FLAT L^3: numerically flat, holds nothing


_Point = list[float] | npt.NDArray[np.float64]


def volume6(
    a: _Point,
    b: _Point,
    c: _Point,
    d: _Point,
) -> float:
    """Return six times the signed volume of (a, b, c, d)."""
    bx, by, bz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    cx, cy, cz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    dx, dy, dz = d[0] - a[0], d[1] - a[1], d[2] - a[2]
    volume: float = bx * (cy * dz - cz * dy) + by * (cz * dx - cx * dz) + bz * (cx * dy - cy * dx)
    return volume


def point_in_cell(point: npt.NDArray[np.float64], corners: npt.NDArray[np.float64]) -> bool:
    """Test if the point lies inside or on one cell's tetrahedral hull."""
    n = len(corners)
    extent = 0.0
    for k in range(3):
        lo = hi = float(corners[0][k])
        for j in range(1, n):
            lo, hi = min(lo, float(corners[j][k])), max(hi, float(corners[j][k]))
        extent = max(extent, hi - lo)
    floor = FLAT * extent * extent * extent
    for tet in HULL_TETRAHEDRA[n]:
        a, b, c, d = (corners[i] for i in tet)
        v = volume6(a, b, c, d)
        if not abs(v) > floor:
            continue
        inside = True
        for sub in (
            volume6(point, b, c, d),
            volume6(a, point, c, d),
            volume6(a, b, point, d),
            volume6(a, b, c, point),
        ):
            if (sub < 0.0) if v > 0.0 else (sub > 0.0):
                inside = False
                break
        if inside:
            return True
    return False


# -------------------------------------------------------------------------
# The certified membership of one point in one cell's FE domain. Scalar
# arithmetic in a fixed order: imppy/contact/cpp/membership.hpp
# classify_cell computes the same bits.
INSIDE, OUTSIDE, INDETERMINATE = 1, 0, -1
DEPTH_LIMIT, BOX_BUDGET = 24, 4096
_EPS = float(np.finfo(float).eps)
ALLOWANCE = 64.0 * _EPS  # dimensionless rounding reserve factor used by the comparisons below


def selected_patch_contains_exact(
    corners: npt.NDArray[np.float64],
    point: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    parameters: tuple[float, float] | None = None,
) -> bool:
    """Sufficient exact zero-distance proof on an ORIGINAL selected TRI/Q1.

    Only rare loaded opening/support rejections use this proof. Rounded
    closest-point residuals do not establish geometric coincidence. Exact
    stencils and parameters are sufficient witnesses; rational inversion is
    complete for nonplanar Q1 patches, with convex containment for planar
    ones.
    """
    from imppy.cpp._exact_binary64 import binary64 as q

    corners, point, weights = (np.asarray(value) for value in (corners, point, weights))
    m = len(corners) if corners.ndim == 2 else 0
    if (
        m not in (3, 4)
        or corners.shape != (m, 3)
        or point.shape != (3,)
        or weights.shape != (m,)
        or any(value.dtype != np.dtype(float) for value in (corners, point, weights))
        or not all(np.all(np.isfinite(value)) for value in (corners, point, weights))
        or np.any(weights < 0.0)
    ):
        return False
    if m == 4 and parameters is not None:
        params = np.asarray(parameters)
        if (
            params.shape != (2,)
            or params.dtype != np.dtype(float)
            or not np.all(np.isfinite(params))
        ):
            return False
    # Comparisons alone are only a negative screen, never a positive proof.
    if np.any(point < corners.min(axis=0)) or np.any(point > corners.max(axis=0)):
        return False
    P = [tuple(map(q, row)) for row in corners]
    X, W = tuple(map(q, point)), tuple(map(q, weights))
    if any(w < 0 for w in W):  # also under DAZ, where float comparison may flush
        return False

    def sub(a: "tuple[Fraction,...]", b: "tuple[Fraction,...]") -> "tuple[Fraction,...]":
        return tuple(x - y for x, y in zip(a, b))

    def cross(
        a: "tuple[Fraction,...]", b: "tuple[Fraction,...]"
    ) -> "tuple[Fraction, Fraction, Fraction]":
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    def dot(a: "tuple[Fraction,...]", b: "tuple[Fraction,...]") -> "Fraction":
        return sum((x * y for x, y in zip(a, b)), q(0.0))

    if (
        sum(W) > 0
        and (m == 3 or W[0] * W[2] == W[1] * W[3])
        and all(sum(W[i] * (P[i][j] - X[j]) for i in range(m)) == 0 for j in range(3))
    ):
        return True
    if m == 4 and parameters is not None:
        u, v = map(q, params)
        if -1 <= u <= 1 and -1 <= v <= 1:
            N = (
                (1 - u) * (1 - v) / 4,
                (1 + u) * (1 - v) / 4,
                (1 + u) * (1 + v) / 4,
                (1 - u) * (1 + v) / 4,
            )
            if all(sum(N[i] * (P[i][j] - X[j]) for i in range(4)) == 0 for j in range(3)):
                return True
    if m == 4:
        # Q1(s,t) = P0 + s*E + t*F + s*t*G, (s,t) in [0,1]^2.
        # For a nonplanar patch E,F,G are independent. Cramer's exact
        # numerators must satisfy s=a/d, t=b/d and s*t=c/d.
        E, F, R = sub(P[1], P[0]), sub(P[3], P[0]), sub(X, P[0])
        G = sub(sub(P[2], P[1]), F)
        d, a, b, c = (
            dot(E, cross(F, G)),
            dot(R, cross(F, G)),
            dot(E, cross(R, G)),
            dot(E, cross(F, R)),
        )
        if d:
            if d < 0:
                d, a, b, c = -d, -a, -b, -c
            return 0 <= a <= d and 0 <= b <= d and c * d == a * b
    normal = cross(sub(P[1], P[0]), sub(P[2], P[0]))
    if not any(normal) or dot(normal, sub(X, P[0])) != 0:
        return False
    if any(dot(normal, sub(p, P[0])) != 0 for p in P):
        return False
    edges = [sub(P[(i + 1) % m], P[i]) for i in range(m)]
    if any(dot(normal, cross(edges[i], edges[(i + 1) % m])) <= 0 for i in range(m)):
        return False
    return all(dot(normal, cross(edges[i], sub(X, P[i]))) >= 0 for i in range(m))


def _hex_shape(u: float, v: float, w: float) -> tuple[list[float], list[tuple[Any, ...]]]:
    """Return trilinear weights of the 8 corners and their derivatives."""
    a, b, c = 1.0 - u, 1.0 - v, 1.0 - w
    fu, fv, fw = (a, u, u, a, a, u, u, a), (b, b, v, v, b, b, v, v), (c, c, c, c, w, w, w, w)
    su, sv, sw = (
        (-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0),
        (-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0),
    )
    N = [(fu[k] * fv[k]) * fw[k] for k in range(8)]
    dN = [
        (su[k] * (fv[k] * fw[k]), sv[k] * (fu[k] * fw[k]), sw[k] * (fu[k] * fv[k]))
        for k in range(8)
    ]
    return N, dN


def _wedge_shape(u: float, v: float, w: float) -> tuple[list[float], list[tuple[Any, ...]]]:
    """Return wedge weights (L = (1-u-v, u, v)) and their derivatives."""
    L = ((1.0 - u) - v, u, v)
    dLu, dLv = (-1.0, 1.0, 0.0), (-1.0, 0.0, 1.0)
    c = 1.0 - w
    N = [L[0] * c, L[1] * c, L[2] * c, L[0] * w, L[1] * w, L[2] * w]
    dN = [(dLu[i] * c, dLv[i] * c, -L[i]) for i in range(3)] + [
        (dLu[i] * w, dLv[i] * w, L[i]) for i in range(3)
    ]
    return N, dN


def _map(
    corners: list[list[float]], n: int, u: float, v: float, w: float
) -> tuple[list[float], list[list[Any]]]:
    """Return X(u, v, w) and J (J[i][k] = dX_i / ds_k), in corner order."""
    N, dN = _hex_shape(u, v, w) if n == 8 else _wedge_shape(u, v, w)
    X = [0.0, 0.0, 0.0]
    J = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for a in range(n):
        for i in range(3):
            X[i] = X[i] + N[a] * corners[a][i]
            for k in range(3):
                J[i][k] = J[i][k] + dN[a][k] * corners[a][i]
    return X, J


def _excluded(point: list[float], images: list[list[float]], size: float) -> bool:
    """Test if the point is outside the convex hull of the corner images.

    Conservative by the rounding allowance tau = 64 eps (max_a |X_a| + |p|)
    in cell-local coordinates (`size` = max_a |X_a|: the bound of every map
    value's error, R2).
    """
    tau = ALLOWANCE * (size + max(abs(point[0]), abs(point[1]), abs(point[2])))
    for i in range(3):
        lo = hi = images[0][i]
        for C in images[1:]:
            lo, hi = min(lo, C[i]), max(hi, C[i])
        if point[i] < lo - tau or point[i] > hi + tau:
            return True
    centre = [0.0, 0.0, 0.0]
    for C in images:
        for i in range(3):
            centre[i] = centre[i] + C[i]
    n = [point[i] - centre[i] * 0.125 for i in range(3)]
    norm1 = abs(n[0]) + abs(n[1]) + abs(n[2])
    if not norm1 > 0.0:
        return False
    worst = -np.inf
    for C in images:
        d = ((C[0] - point[0]) * n[0] + (C[1] - point[1]) * n[1]) + (C[2] - point[2]) * n[2]
        worst = max(worst, d)
    return worst < -(tau * norm1)


def _inverse3(J: list[list[float]]) -> list[list[float]] | None:
    """Return a 3 x 3 cofactor inverse (None: singular or not finite)."""
    c00 = J[1][1] * J[2][2] - J[1][2] * J[2][1]
    c01 = J[1][2] * J[2][0] - J[1][0] * J[2][2]
    c02 = J[1][0] * J[2][1] - J[1][1] * J[2][0]
    det = (J[0][0] * c00 + J[0][1] * c01) + J[0][2] * c02
    if not (np.isfinite(det) and det != 0.0):
        return None
    c10 = J[0][2] * J[2][1] - J[0][1] * J[2][2]
    c11 = J[0][0] * J[2][2] - J[0][2] * J[2][0]
    c12 = J[0][1] * J[2][0] - J[0][0] * J[2][1]
    c20 = J[0][1] * J[1][2] - J[0][2] * J[1][1]
    c21 = J[0][2] * J[1][0] - J[0][0] * J[1][2]
    c22 = J[0][0] * J[1][1] - J[0][1] * J[1][0]
    return [
        [c00 / det, c10 / det, c20 / det],
        [c01 / det, c11 / det, c21 / det],
        [c02 / det, c12 / det, c22 / det],
    ]


def _krawczyk(
    point: list[float],
    corners: list[list[float]],
    n: int,
    lo: tuple[float, ...],
    hi: tuple[float, ...],
    jacobians: list[list[list[Any]]],
    size: float,
) -> tuple[list[float], list[float], bool] | None:
    """Return (K_lo, K_hi, contained) of K(B), or None without Y."""
    m = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
    r = [(hi[i] - lo[i]) * 0.5 for i in range(3)]
    Xm, Jm = _map(corners, n, m[0], m[1], m[2])
    Y = _inverse3(Jm)
    if Y is None:
        return None
    F = [Xm[i] - point[i] for i in range(3)]
    eF = ALLOWANCE * (
        size + max(abs(point[0]), abs(point[1]), abs(point[2]))
    )  # |X(m)| error <= gamma_8 max_a |X_a|
    Jlo = [[min(J[i][k] for J in jacobians) for k in range(3)] for i in range(3)]
    Jhi = [[max(J[i][k] for J in jacobians) for k in range(3)] for i in range(3)]
    K_lo, K_hi = [0.0] * 3, [0.0] * 3
    contained = True
    for i in range(3):
        c = m[i]
        yf = 0.0
        yabs = 0.0
        for j in range(3):
            c = c - Y[i][j] * F[j]
            yf = yf + abs(Y[i][j] * F[j])
            yabs = yabs + abs(Y[i][j])
        R = 0.0
        for k in range(3):
            slo = shi = 0.0
            for j in range(3):
                a, b = Y[i][j] * Jlo[j][k], Y[i][j] * Jhi[j][k]
                slo, shi = slo + min(a, b), shi + max(a, b)
            delta = 1.0 if i == k else 0.0
            # every computed J entry errs by <= gamma_8 2 max_a |X_a|
            # (sum_a |dN_a / ds_k| = 2), the products Y J and their sums by
            # eps |Y| |J|: 8 |Y_i.|_1 max_a |X_a| (+1 for delta - s) bounds
            # the entry's error
            M = max(abs(delta - shi), abs(delta - slo)) + ALLOWANCE * (1.0 + 8.0 * (yabs * size))
            R = R + M * r[k]
        E = (yabs * eF + ALLOWANCE * (abs(m[i]) + yf)) + ALLOWANCE * R
        K_lo[i], K_hi[i] = (c - R) - E, (c + R) + E
        contained = contained and (lo[i] < K_lo[i] and K_hi[i] < hi[i])
    return K_lo, K_hi, contained


def _permanent(
    a: _Point,
    b: _Point,
    c: _Point,
    d: _Point,
) -> float:
    """Return the orient3d permanent of volume6(a, b, c, d)."""
    bx, by, bz = abs(b[0] - a[0]), abs(b[1] - a[1]), abs(b[2] - a[2])
    cx, cy, cz = abs(c[0] - a[0]), abs(c[1] - a[1]), abs(c[2] - a[2])
    dx, dy, dz = abs(d[0] - a[0]), abs(d[1] - a[1]), abs(d[2] - a[2])
    permanent: float = (
        bx * (cy * dz + cz * dy) + by * (cz * dx + cx * dz) + bz * (cx * dy + cy * dx)
    )
    return permanent


def _tet_classify(point: list[float], corners: list[list[float]]) -> int:
    """Classify the point by an affine tetrahedron's sub-volumes."""
    a, b, c, d = corners
    v = volume6(a, b, c, d)
    if not abs(v) > ALLOWANCE * _permanent(a, b, c, d):
        return INDETERMINATE
    sign = 1.0 if v > 0.0 else -1.0
    quads = ((point, b, c, d), (a, point, c, d), (a, b, point, d), (a, b, c, point))
    inside, outside = True, False
    for q in quads:
        x, tau = sign * volume6(*q), ALLOWANCE * _permanent(*q)
        inside = inside and x > tau
        outside = outside or x < -tau
    if inside:
        return INSIDE
    if outside:
        return OUTSIDE
    return INDETERMINATE


BUDGET, BAND = 2, 3  # an exhausted subdivision budget or unresolved boundary band
IMAGE = 4  # a root was enclosed, but the cell is not certified valid


def classify_cell(
    point: npt.NDArray[np.float64] | tuple[float, ...],
    corners: list[tuple[float, ...]] | npt.NDArray[np.float64],
    *,
    certify_inside: bool = True,
) -> tuple[int, ...]:
    """Return a point's certified membership in one valid cell's FE domain.

    Deterministic first-in-first-out branch and bound over reference boxes
    (octants in (u, v, w) bit order) in cell-local coordinates with corner
    zero as the origin.

    With ``certify_inside=False``, only exclusion has authority. A proved
    root gives INDETERMINATE/IMAGE, never INSIDE. Convex-hull and Krawczyk
    exclusion do not require an injective or orientation-preserving cell
    map: OUTSIDE then excludes the point from the finite cell image. This
    does not certify the cell as a valid finite element or change any
    material-validity gate.
    """
    n = len(corners)
    if n not in (4, 6, 8):
        raise ValueError("membership: a cell has neither 4, 6 nor 8 corners")
    if not all(math.isfinite(float(x)) for x in point) or not all(
        math.isfinite(float(x)) for c in corners for x in c
    ):
        return INDETERMINATE, 0, 1  # a non-finite input never certifies
    if n == 4:
        # the orient3d permanents bound the rounding of the RAW inputs
        # (Shewchuk 1997): no cell-local shift
        code = _tet_classify(
            [float(x) for x in point], [[float(c[0]), float(c[1]), float(c[2])] for c in corners]
        )
        if not certify_inside and code == INSIDE:
            return INDETERMINATE, 0, IMAGE
        return code, 0, 0 if code != INDETERMINATE else 1
    o = [float(corners[0][0]), float(corners[0][1]), float(corners[0][2])]
    local_point = [float(point[i]) - o[i] for i in range(3)]
    local_corners = [[float(c[0]) - o[0], float(c[1]) - o[1], float(c[2]) - o[2]] for c in corners]
    size = 0.0
    for c in local_corners:
        size = max(size, abs(c[0]), abs(c[1]), abs(c[2]))
    queue: deque[tuple[tuple[float, ...], tuple[float, ...], int]] = deque(
        [((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 0)]
    )
    processed, undecided = 0, False
    while queue:
        lo, hi, depth = queue.popleft()
        processed += 1
        if processed > BOX_BUDGET:
            return INDETERMINATE, processed, BUDGET
        if n == 6 and lo[0] + lo[1] > 1.0:
            continue  # the box lies beyond the triangle u + v <= 1
        images, jacobians = [], []
        for j in range(8):
            s = [hi[i] if (j >> i) & 1 else lo[i] for i in range(3)]
            X, J = _map(local_corners, n, s[0], s[1], s[2])
            images.append(X)
            jacobians.append(J)
        if _excluded(local_point, images, size):
            continue
        # (I) on the box dilated by its half-width and clipped to [0, 1]^3:
        # a zero on a bisection plane lies in the INTERIOR of the dilated
        # box (any sub-box of the reference cube is a valid Krawczyk
        # domain)
        dlo = tuple(max(0.0, lo[i] - (hi[i] - lo[i]) * 0.5) for i in range(3))
        dhi = tuple(min(1.0, hi[i] + (hi[i] - lo[i]) * 0.5) for i in range(3))
        djac = []
        for j in range(8):
            s = [dhi[i] if (j >> i) & 1 else dlo[i] for i in range(3)]
            djac.append(_map(local_corners, n, s[0], s[1], s[2])[1])
        K = _krawczyk(local_point, local_corners, n, dlo, dhi, djac, size)
        if (
            K is not None
            and all(math.isfinite(x) for x in K[0])
            and all(math.isfinite(x) for x in K[1])
        ):
            # only a finite K is used: an overflow to -inf would pass K_hi
            # < lo
            K_lo, K_hi, contained = K
            if contained and n == 8:
                return (
                    (INSIDE, processed, 0) if certify_inside else (INDETERMINATE, processed, IMAGE)
                )
            if contained and K_hi[0] + K_hi[1] < 1.0 - ALLOWANCE:
                return (
                    (INSIDE, processed, 0) if certify_inside else (INDETERMINATE, processed, IMAGE)
                )
            if n == 6 and K_lo[0] + K_lo[1] > 1.0 + ALLOWANCE:
                continue  # every zero of the dilated box lies beyond the triangle
            if not contained and (
                K_hi[0] < lo[0]
                or K_lo[0] > hi[0]
                or K_hi[1] < lo[1]
                or K_lo[1] > hi[1]
                or K_hi[2] < lo[2]
                or K_lo[2] > hi[2]
            ):
                continue  # K(D) holds every zero of D, and misses B (in D)
        if depth >= DEPTH_LIMIT:
            undecided = True
            continue
        mid = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
        for j in range(8):
            clo = tuple(mid[i] if (j >> i) & 1 else lo[i] for i in range(3))
            chi = tuple(hi[i] if (j >> i) & 1 else mid[i] for i in range(3))
            queue.append((clo, chi, depth + 1))
    return (INDETERMINATE, processed, BAND) if undecided else (OUTSIDE, processed, 0)


def cell_reference_scales(
    reference: npt.ArrayLike, vertices: npt.ArrayLike, nvert: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return the signed reference scale of each cell's Jacobian."""
    from imppy.fem import validity

    reference = np.asarray(reference, dtype=float).reshape(-1, 3)
    vertices = np.asarray(vertices, dtype=np.int64).reshape(-1, 8)
    nvert = np.asarray(nvert, dtype=np.int64)
    refs = np.zeros(len(nvert))
    for n, fn in ((8, validity.hex_ref), (6, validity.wedge_ref), (4, validity.tet_ref)):
        sel = np.flatnonzero(nvert == n)
        if sel.size:
            refs[sel] = fn(reference[vertices[sel, :n]])
    return refs


def complete_cell_certificate(
    corners: npt.NDArray[np.float64], ref: float, floating: int = 0
) -> int:
    """Complete the positive-map certificate; raw reserve/bmin untouched.

    1 proves detJ/ref > EPS_J over the full cell. 2 proves strict
    positivity and contains an actual exact point at/below EPS_J. 3 proves
    strict positivity without settling that diagnostic band; 0 does not
    prove positivity. None of these exact completions supplies a motion
    radius.
    """
    from imppy.cpp._exact_binary64 import binary64

    if not np.isfinite(ref) or (ref == 0.0 and not binary64(ref)):
        return 0
    if int(floating) != 0:
        return int(floating)
    X = np.asarray(corners, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) not in (4, 6, 8) or not np.all(np.isfinite(X)):
        return 0
    from imppy.fem._exact_cell import (
        _HEX_CORNERS,
        _coefficients,
        _positive,
        _quadratic_minimum,
        _split_axis,
    )
    from imppy.fem.validity import EPS_J

    vertices = tuple(tuple(binary64(x) for x in row) for row in X)
    values = _coefficients(vertices, binary64(ref))
    if not _positive(values, len(X), 3):
        return 0
    floor = binary64(EPS_J)
    if len(X) == 4:
        return 1 if values[0] > floor else 2
    if len(X) == 6:
        lower = min(_quadratic_minimum(*values[j : j + 3]) for j in (0, 3, 6))
        return 1 if lower > floor else 2
    if _positive(tuple(x - floor for x in values), 8, 3):
        return 1

    def low_point(values: "tuple[Fraction, ...]", depth: int) -> bool:
        if any(values[j] <= floor for j in _HEX_CORNERS):
            return True
        if not depth:
            return False
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    child = _split_axis(_split_axis(_split_axis(values, 0, i), 1, j), 2, k)
                    if low_point(child, depth - 1):
                        return True
        return False

    return 2 if low_point(values, 3) else CONTACT_CELL_POSITIVE_UNCLASSIFIED


def cell_valid(corners: npt.ArrayLike, ref: float) -> bool:
    """Return True for a CERTIFIED POSITIVE cell (verdict 1, 2 or 3)."""
    from imppy.fem import validity

    if not np.isfinite(ref) or ref == 0.0:
        return False
    X = np.asarray(corners, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) not in (4, 6, 8):
        return False
    X = X[None]
    n = X.shape[1]
    r = np.asarray([ref], dtype=float)
    if n == 8:
        verdict = validity.hex_validity(X, r, 3)[0][0]
    elif n == 6:
        verdict = validity.wedge_validity(X, r, 3)[0][0]
    else:
        verdict = validity.tet_validity(X, r)[0][0]
    if contact_cell_positive(int(verdict)):
        return True
    if int(verdict) != 0:
        return False
    # UNKNOWN may be coefficient-formation conservatism at a large common
    # translation. Contact admits strictly positive orientation, including
    # its existing small-positive band; it imposes no reference-ratio floor
    # here. The exact unit denominator is positive and min_ratio=0 discards
    # it, so only the ORIGINAL current determinant / signed reference scale
    # is proved.
    from imppy.fem._exact_cell import cell_positive

    count = {4: 1, 6: 9, 8: 27}[n]
    return cell_positive(X[0], (1.0,) * count, ref, min_ratio=0.0, max_depth=3)


class MasterCells:
    """The master body's live cells at one evaluation, with their boxes.

    Built per evaluation from ContactTopology.reverse_cells and the cell
    activity.
    """

    rows: npt.NDArray[np.int64]  # Provided by live_master_cells for topology lookups.

    def __init__(
        self,
        coordinates: npt.ArrayLike,
        vertices: npt.ArrayLike,
        nvert: npt.ArrayLike,
        refs: npt.ArrayLike | None = None,
    ) -> None:
        self.tested = self.admitted = (
            0  # the selection's grazing winners tested, those admitted (the reverse search)
        )
        # the inside-nearest rule: consulted, inside, replaced (filter),
        # replaced (hysteresis / custody), exact ties kept by the previous
        # face, inside flips of a face-interior closest point, outside,
        # indeterminate
        self.inside_nearest = [0] * 8
        self.rim = [
            0,
            0,
            0,
        ]  # (rim rule) the reverse selection's rim sides: inside, outside, undecided
        # (the Python selection's instrument for the selection-level
        # witnesses; unpublished -- diag 'rim' is the law's per-pass
        # record) the admission outcome of the membership-admitted
        # candidates: admitted, rejected 'deep', rejected otherwise; and
        # the largest forced depth |x - x_c|
        self.inside_nodes: set[int]
        self.inside_nodes, self.outcome, self.flip_max = set(), [0, 0, 0], 0.0
        # per membership-admitted node the rule's evidence for the record:
        # (gap, dip) before the flip, the query's candidate-set size,
        # replaced (the unfiltered nearest replaced the winner), flipped
        # (the sign forced)
        self.flips: dict[int, tuple[float, float, int, bool, bool]] = {}
        # the certified classification's counters: INSIDE / OUTSIDE
        # / INDETERMINATE answers of classify(), and the candidate cells
        # whose validity certificate refused (exclusion can still decide
        # OUTSIDE)
        self.classified = [0, 0, 0]
        self.invalid_cells = 0
        # (condition 2) the INDETERMINATE answers by cause: an invalid
        # candidate cell, a cell's undecided band (a point within the
        # certification limit of its boundary: shared faces included), the
        # box budget; and the most boxes one cell query took; (cost) the
        # boxes processed over the counted cell queries
        self.indeterminate_cause = [0, 0, 0]
        self.boxes_max = 0
        self.boxes_total = 0
        self.coordinates = np.asarray(coordinates, dtype=float).reshape(-1, 3)
        self.refs = None if refs is None else np.asarray(refs, dtype=float)
        self._valid: dict[int, bool] = {}
        self._invalid_counted: set[int] = (
            set()
        )  # invalid cells counted by a counting call (the cache is shared)
        self.vertices = np.asarray(vertices, dtype=np.int64).reshape(-1, 8)
        self.nvert = np.asarray(nvert, dtype=np.int64)
        if len(self.vertices):
            corner = np.arange(8)[None, :] < self.nvert[:, None]
            xyz = self.coordinates[np.where(corner, self.vertices, 0)]
            # a cell with a non-finite corner is a candidate for every
            # point and invalid
            self.nonfinite = ~np.all(
                np.isfinite(np.where(corner[..., None], xyz, 0.0)), axis=(1, 2)
            )
            self.lower = np.where(corner[..., None], xyz, np.inf).min(axis=1)
            self.upper = np.where(corner[..., None], xyz, -np.inf).max(axis=1)
            self.lower[self.nonfinite], self.upper[self.nonfinite] = -np.inf, np.inf
            self.global_lower, self.global_upper = self.lower.min(axis=0), self.upper.max(axis=0)
        else:
            self.nonfinite = np.zeros(0, dtype=bool)
            self.lower = self.upper = np.zeros((0, 3))
            self.global_lower, self.global_upper = np.full(3, np.inf), np.full(3, -np.inf)

    def hull_contains(self, point: npt.NDArray[np.float64]) -> bool:
        """Test if the point is in a live cell's hull (diagnostic only)."""
        if not len(self.vertices):
            return False
        p = np.asarray(point, dtype=float)
        if not bool(np.all((self.global_lower <= p) & (p <= self.global_upper))):
            return False
        near = np.flatnonzero(np.all((self.lower <= p) & (p <= self.upper), axis=1))
        for c in near:
            corners = self.coordinates[self.vertices[c, : self.nvert[c]]]
            if point_in_cell(p, corners):
                return True
        return False

    def _cell_valid(self, c: np.int64, count: bool) -> bool:
        valid = self._valid.get(int(c))
        if valid is None:
            if self.refs is None:
                raise RuntimeError(
                    "membership: the certified classification needs the cells' reference scales"
                )
            valid = self._valid[int(c)] = not self.nonfinite[c] and cell_valid(
                self.coordinates[self.vertices[c, : self.nvert[c]]], self.refs[c]
            )
        if count and not valid and int(c) not in self._invalid_counted:
            self._invalid_counted.add(int(c))
            self.invalid_cells += 1
        return valid

    def classify(self, point: npt.ArrayLike, count: bool = True) -> int:
        """Return the body's certified INSIDE/OUTSIDE/INDETERMINATE answer.

        Invalid candidates have exclusion authority only: they can exclude
        their image but can never certify INSIDE. Boundary bands and
        exhausted budgets stay unknown. `count` False (the record's inside
        flag): the same answer, no counter touched -- a reporting flag must
        not change the selection's counters.
        """
        result, cause = OUTSIDE, None
        p = np.asarray(point, dtype=float)
        if not bool(np.all(np.isfinite(p))):
            result, cause = INDETERMINATE, 0  # a non-finite query never certifies
        elif len(self.vertices):
            if bool(np.all((self.global_lower <= p) & (p <= self.global_upper))):
                near = np.flatnonzero(np.all((self.lower <= p) & (p <= self.upper), axis=1))
                for c in near:
                    valid = self._cell_valid(c, count)
                    code, boxes, why = classify_cell(
                        p, self.coordinates[self.vertices[c, : self.nvert[c]]], certify_inside=valid
                    )
                    if count:
                        self.boxes_max = max(self.boxes_max, boxes)
                        self.boxes_total += boxes
                    if code == INSIDE:
                        result, cause = INSIDE, None
                        break
                    if code == INDETERMINATE:
                        result = INDETERMINATE
                        cause = (
                            (0 if not valid else 2 if why == BUDGET else 1)
                            if cause is None
                            else cause
                        )
        if count:
            self.classified[0 if result == INSIDE else 1 if result == OUTSIDE else 2] += 1
            if cause is not None:
                self.indeterminate_cause[cause] += 1
        return result

    def contains(self, point: npt.NDArray[np.float64]) -> bool:
        """Return whether the body CERTIFIES the point inside."""
        return self.classify(point) == INSIDE


# Element IDs, padded vertex rows and the number of corners per element.
# Mesh import and the live adjacency cache use different count widths.
TopologyCells = tuple[
    npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int32] | npt.NDArray[np.int64]
]


_SCALES: dict[
    tuple[int, int],
    tuple[TopologyCells, npt.NDArray[np.float64], npt.NDArray[np.float64]],
] = {}


def topology_scales(
    topology_cells: TopologyCells,
    reference: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return the reference scales of the topology's cells, cached."""
    key = (id(topology_cells), id(reference))
    cached = _SCALES.get(key)
    if cached is None or cached[0] is not topology_cells or cached[1] is not reference:
        _ids, vertices, nvert = topology_cells
        _SCALES.clear()
        _SCALES[key] = cached = (
            topology_cells,
            reference,
            cell_reference_scales(reference, vertices, nvert),
        )
    return cached[2]


def floor_cells(
    topology_cells: TopologyCells | None,
    activity: npt.NDArray[np.float64] | None,
    threshold: float,
) -> int:
    """Count master cells live for membership but eroded for face lanes."""
    if topology_cells is None or activity is None:
        return 0
    a = np.asarray(activity, dtype=float)[np.asarray(topology_cells[0], dtype=np.int64)]
    return int(np.count_nonzero((a > 0.0) & (a < threshold)))


def _live_cell_mask(
    topology_cells: TopologyCells,
    activity: npt.ArrayLike | None,
) -> npt.NDArray[np.bool_]:
    """Mark positive-activity owners live, below the lane floor too."""
    ids = topology_cells[0]
    return (
        np.ones(len(ids), dtype=bool)
        if activity is None
        else np.asarray(activity)[np.asarray(ids, dtype=np.int64)] > 0.0
    )


def live_rows(
    topology_cells: TopologyCells, activity: npt.ArrayLike | None
) -> npt.NDArray[np.int64]:
    """Return the topology rows of the master body's live cells."""
    return np.flatnonzero(_live_cell_mask(topology_cells, activity))


def live_master_cells(
    coordinates: npt.NDArray[np.float64],
    topology_cells: TopologyCells,
    activity: npt.ArrayLike | None,
    reference: npt.NDArray[np.float64],
) -> "MasterCells":
    """Build the master body's live cells from the topology cells.

    `rows`: their topology rows (live_rows).
    """
    _ids, vertices, nvert = topology_cells
    rows = live_rows(topology_cells, activity)
    refs = topology_scales(topology_cells, reference)
    cells = MasterCells(
        coordinates, np.asarray(vertices)[rows], np.asarray(nvert)[rows], refs[rows]
    )
    cells.rows = rows
    return cells


def request_cells(
    topology_cells: TopologyCells | None,
    activity: npt.NDArray[np.float64] | None,
    reference: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int32], npt.NDArray[np.float64]] | None:
    """Return the native request's live master cells, or None."""
    if topology_cells is None:
        return None
    _, vertices, nvert = topology_cells
    live = _live_cell_mask(topology_cells, activity)
    refs = topology_scales(topology_cells, reference)
    return (
        np.ascontiguousarray(np.asarray(vertices, dtype=np.int64)[live].reshape(-1)),
        np.ascontiguousarray(np.asarray(nvert, dtype=np.int32)[live]),
        np.ascontiguousarray(np.asarray(refs, dtype=np.float64)[live]),
    )


def flipped(
    entry: tuple[
        float,
        list[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        int,
        tuple[float, float],
        float,
    ],
) -> tuple[
    float,
    list[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    int,
    tuple[float, float],
    float,
]:
    """Return the entry with gap := -sqrt(gap^2 + dip^2) and dip := 0."""
    gap, dip = float(entry[0]), float(entry[6])
    return (-float(np.sqrt(gap * gap + dip * dip)), *entry[1:6], 0.0)
