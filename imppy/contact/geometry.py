"""Pure contact geometry primitives.

NumPy and math only. Process-global _CP_STATS and _FD_STATS
record numerical refusal evidence and stencil outcomes. face_closest_eval
is the per-pair evaluator used by search reroutes; certified distances use
the explicit relative and face-scale tolerance tier below.
"""

import math
from collections.abc import Callable, Sequence
from typing import Any, overload

import numpy as np
import numpy.typing as npt


def tangent_basis_from_normal(
    nvec: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return orthonormal tangents (t1,t2) orthogonal to nvec."""
    nn = float(np.linalg.norm(nvec))
    if (
        not np.isfinite(nn) or nn < 1e-20
    ):  # nvec is a unit normal by contract (PCA): a zero/NaN guard
        n = np.array([0.0, 0.0, 1.0])
    else:
        n = np.asarray(nvec, dtype=float) / nn
    a = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(a, n))) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, a)
    t1n = float(np.linalg.norm(t1))
    if t1n < 1e-20:
        t1 = np.array([0.0, 1.0, 0.0])
        t1n = float(np.linalg.norm(t1))
    t1 = t1 / t1n
    t2 = np.cross(n, t1)
    t2 = t2 / max(float(np.linalg.norm(t2)), 1e-20)
    return t1, t2


def project_uv(
    points3: npt.NDArray[np.float64],
    origin3: npt.NDArray[np.float64],
    t1: npt.NDArray[np.float64],
    t2: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Project 3D points to 2D coordinates in the (t1,t2) plane."""
    p = np.asarray(points3, dtype=float) - np.asarray(origin3, dtype=float)
    return np.stack([p @ t1, p @ t2], axis=-1)


def order_face_vertices(uv_verts: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """Order 2D polygon vertices counterclockwise around the centroid."""
    uv = np.asarray(uv_verts, dtype=float)
    c = uv.mean(axis=0)
    ang = np.arctan2(uv[:, 1] - c[1], uv[:, 0] - c[0])
    return np.argsort(ang)


def polygon_normal_newell(pts: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Robust polygon normal (Newell's method).

    Works for triangles/quads; handles slightly non-planar quads better
    than a single cross product.
    """
    normal = _polygon_normal_newell_checked(pts)
    return np.array([0.0, 0.0, 1.0], dtype=float) if normal is None else normal


def _polygon_normals_newell_checked(points: npt.ArrayLike) -> list[npt.NDArray[np.float64] | None]:
    """Scalar Newell edge order, batched over independent tri/quad rows.

    A fresh scalar norm operand is essential: the qualified dot3 kernel can
    associate a length-three dot differently for an unaligned row view.
    """
    p = np.asarray(points, dtype=float)
    if p.ndim != 3 or p.shape[2] != 3:
        raise ValueError("expected (faces, vertices, 3) reference coordinates")
    count, width, _ = p.shape
    if width not in (3, 4):
        return [_polygon_normal_newell_checked(row) for row in p]
    q = p - p[:, :1]
    raw = np.zeros((count, 3), dtype=float)
    for i in range(width):
        a, b = q[:, i], q[:, (i + 1) % width]
        raw[:, 0] += (a[:, 1] - b[:, 1]) * (a[:, 2] + b[:, 2])
        raw[:, 1] += (a[:, 2] - b[:, 2]) * (a[:, 0] + b[:, 0])
        raw[:, 2] += (a[:, 0] - b[:, 0]) * (a[:, 1] + b[:, 1])
    edges = np.roll(p, -1, axis=1) - p
    max_edge = (edges * edges).sum(axis=2).max(axis=1)
    result: list[npt.NDArray[np.float64] | None] = []
    for i in range(count):
        # Match a freshly allocated zeros(3) array, not the alignment of
        # raw[i].
        n = raw[i].copy()
        length = _newell_area_norm(n)
        result.append(
            None
            if not np.isfinite(length) or length <= float(_GUARD_EPS) * float(max_edge[i])
            else n / length
        )
    return result


def polygon_normals_newell(points: npt.NDArray[np.float64]) -> list[npt.NDArray[np.float64]]:
    return [
        np.array([0.0, 0.0, 1.0], dtype=float) if n is None else n
        for n in _polygon_normals_newell_checked(points)
    ]


_NEWELL_NORM_FLOOR = math.sqrt(np.finfo(float).tiny)


def _newell_area_norm(raw: npt.NDArray[np.float64], ordinary: float | None = None) -> float:
    """Recover finite Newell-area norms whose ordinary squares lose range.

    Preserve the caller's ordinary reduction bits. Only exceptional norms
    use max scaling and the explicit ((x*x+y*y)+z*z) association shared by
    C++. Raw products, edge squares and the relative degeneracy rule are
    unchanged.
    """
    if ordinary is None:
        # A recoverable range loss in the dot product must reach the
        # scaled calculation even when NumPy raises on floating errors.
        with np.errstate(over="ignore", under="ignore"):
            ordinary = float(np.linalg.norm(raw))
    if math.isfinite(ordinary) and ordinary >= _NEWELL_NORM_FLOOR:
        return ordinary
    x, y, z = map(float, raw)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return ordinary
    scale = max(abs(x), abs(y), abs(z))
    if scale == 0.0:
        return ordinary
    x, y, z = x / scale, y / scale, z / scale
    return scale * math.sqrt((x * x + y * y) + z * z)


def _polygon_normal_newell_checked(pts: npt.ArrayLike) -> npt.NDArray[np.float64] | None:
    """Return the unit normal without substituting a fallback axis."""
    measure = _newell_normal_area(pts)
    return None if measure is None else measure[0]


def _newell_normal_area(pts: npt.ArrayLike) -> tuple[npt.NDArray[np.float64], float] | None:
    """Compute unit normal and projected area from one checked norm.

    The raw magnitude and longest edge squared both have units of area.
    """
    p = np.asarray(pts, dtype=float)
    n = np.zeros(3, dtype=float)
    m = int(p.shape[0])
    if m < 3:
        return None
    # Newell's vector area is translation invariant. Accumulating
    # differences times WORLD-coordinate sums can cancel a valid area's
    # local terms.
    q = p - p[0]
    for i in range(m):
        p0 = q[i]
        p1 = q[(i + 1) % m]
        n[0] += (p0[1] - p1[1]) * (p0[2] + p1[2])
        n[1] += (p0[2] - p1[2]) * (p0[0] + p1[0])
        n[2] += (p0[0] - p1[0]) * (p0[1] + p1[1])
    nn = _newell_area_norm(n)
    _e = np.roll(p, -1, axis=0) - p
    _maxe2 = float((_e * _e).sum(axis=1).max())  # (GUARDS) the polygon's longest edge squared
    if not np.isfinite(nn) or nn <= float(_GUARD_EPS) * _maxe2:
        return None
    return n / nn, 0.5 * nn


_GAUSS2 = (
    0.5 - 0.5 / math.sqrt(3.0),
    0.5 + 0.5 / math.sqrt(3.0),
)  # Gauss-Legendre on [0, 1], weights 1/2
_TRI3 = (
    (1.0 / 6.0, 1.0 / 6.0),
    (2.0 / 3.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0),
)  # the triangle's degree-2 rule, weights 1/6


def _det3(J: list[list[float]]) -> float:
    """Return det of a 3 x 3 by cofactors along row 0 in a fixed order."""
    return (
        J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
        - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
    ) + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0])


def _cell_jacobian(
    C: list[list[float]], dN: Sequence[tuple[float, float, float]]
) -> list[list[float]]:
    """J[i][k] = sum_a dN[a][k] (C[a][i]-C[0][i]), in corner order.

    Shape derivatives sum to zero. Center before multiplication so rounded
    Gauss derivatives cannot turn a common translation into a Jacobian
    term.
    """
    J = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for a in range(len(C)):
        for i in range(3):
            local = C[a][i] - C[0][i]
            for k in range(3):
                J[i][k] = J[i][k] + dN[a][k] * local
    return J


def cell_volume(C: npt.NDArray[np.float64]) -> float:
    """Integrate signed volume in corner order, or return NaN."""
    vertices = [[float(x) for x in r] for r in C]
    n = len(vertices)
    if n == 4:
        b = [vertices[1][i] - vertices[0][i] for i in range(3)]
        c = [vertices[2][i] - vertices[0][i] for i in range(3)]
        d = [vertices[3][i] - vertices[0][i] for i in range(3)]
        return _det3([[b[0], c[0], d[0]], [b[1], c[1], d[1]], [b[2], c[2], d[2]]]) / 6.0
    V = 0.0
    if n == 8:
        su, sv, sw = (
            (-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0),
            (-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0),
        )
        for u in _GAUSS2:
            for v in _GAUSS2:
                for w in _GAUSS2:
                    a_, b_, c_ = 1.0 - u, 1.0 - v, 1.0 - w
                    fu, fv, fw = (
                        (a_, u, u, a_, a_, u, u, a_),
                        (b_, b_, v, v, b_, b_, v, v),
                        (c_, c_, c_, c_, w, w, w, w),
                    )
                    dN = [
                        (su[k] * (fv[k] * fw[k]), sv[k] * (fu[k] * fw[k]), sw[k] * (fu[k] * fv[k]))
                        for k in range(8)
                    ]
                    V = V + 0.125 * _det3(_cell_jacobian(vertices, dN))
        return V
    if n == 6:
        for u, v in _TRI3:
            for w in _GAUSS2:
                L = ((1.0 - u) - v, u, v)
                dLu, dLv = (-1.0, 1.0, 0.0), (-1.0, 0.0, 1.0)
                c_ = 1.0 - w
                dN = [(dLu[i] * c_, dLv[i] * c_, -L[i]) for i in range(3)] + [
                    (dLu[i] * w, dLv[i] * w, L[i]) for i in range(3)
                ]
                V = V + (1.0 / 12.0) * _det3(_cell_jacobian(vertices, dN))
        return V
    return float("nan")


def cell_layers(face_pts: npt.ArrayLike, cell_pts: npt.ArrayLike) -> tuple[float, ...]:
    """Return normal extent and signed volume divided by projected area.

    A degenerate face or nonfinite projection invalidates both measures.
    A nonpositive volume invalidates the ratio. A positive integral alone
    cannot rule out a local change of orientation.
    """
    F = np.asarray(face_pts, dtype=float)
    Cn = np.asarray(cell_pts, dtype=float)
    nan = float("nan")
    if F.ndim != 2 or F.shape[1] != 3 or Cn.ndim != 2 or Cn.shape[1] != 3 or len(Cn) == 0:
        return nan, nan
    measure = _newell_normal_area(F)
    if measure is None or measure[1] == 0.0:
        return nan, nan
    n, area = measure
    # The span does not depend on the projection origin. A local anchor
    # avoids summing large absolute coordinates to form a centroid.
    c0, c1, c2 = map(float, F[0])
    n0, n1, n2 = map(float, n)
    hi, lo = -math.inf, math.inf
    for q in Cn:
        sv = ((float(q[0]) - c0) * n0 + (float(q[1]) - c1) * n1) + (float(q[2]) - c2) * n2
        if not math.isfinite(sv):
            return nan, nan
        hi, lo = max(hi, sv), min(lo, sv)
    E = hi - lo
    V = cell_volume(Cn)
    VA = V / area if (V > 0.0 and math.isfinite(V)) else nan
    return float(E), float(VA)


def plane_normal_pca(pts: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Best-fit plane normal via SVD/PCA (sign undefined).

    More stable than cross products for nearly-coplanar quads.
    """
    p = np.asarray(pts, dtype=float)
    if p.shape[0] < 3:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    c = p.mean(axis=0)
    a = p - c
    # SVD: normal is the singular vector corresponding to smallest singular
    # value
    try:
        _, _, vh = np.linalg.svd(a, full_matrices=False)
        n: npt.NDArray[np.float64] = vh[-1, :]
    except np.linalg.LinAlgError:
        n = np.array([0.0, 0.0, 1.0], dtype=float)
    nn = float(np.linalg.norm(n))
    if not np.isfinite(nn) or nn < 1e-20:  # a unit singular vector: a zero/NaN guard, dimensionless
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return n / nn


# Process-local closest-point evaluation counters, not terminal run
# evidence. Speculative calls snapshot/restore them. evals counts solves;
# stuck counts clipped fixed points; robust counts bounded minimisations;
# unverified counts results without the requested certificate. Callers
# apply their own admission checks; this dictionary alone neither flags nor
# certifies accepted contact. reroute counts scalar retries. gain_max
# measures relative squared-distance improvement of robust minimization
# over the Gauss-Newton iterate.
_CP_STATS = {
    "evals": 0,
    "convex": 0,
    "nonconvex": 0,
    "pruned": 0,
    "local_probe": 0,
    "fd_basin_switch": 0,
    "stuck": 0,
    "kkt_fixed": 0,
    "robust": 0,
    "certified": 0,
    "unverified": 0,
    "reroute": 0,
    "selected_uncertified": 0,
    "cert_fail": 0,
    "cert_boxes_max": 0,
    "gain_max": 0.0,
}
# The roundoff allowance of the Bernstein bounds and the
# convexity certificate, K eps with K = 128. The construction uses:
# (1) TRANSLATION AT ENTRY. The four bound helpers (_cp_biquadratic_
# bernstein_min, cp_convex_on_patches, cp_patch_lower_bound,
# _cp_certify_global) subtract the query point from the patch first and
# work with the point at the origin, so the coefficients A, B, C, D are
# formed from coordinates of the face's size instead of its absolute
# position R and their error is independent of where the face sits.
# Subtracting inside the coefficient helper alone would
# NOT do: the sub-patch corners of the certificate and of the prune
# arrive from the bilinear map already rounded in absolute coordinates.
# (2) THE ALLOWANCE HAS A DERIVATION. For the translated helper, under the
# standard model with no FMA and the mirrored evaluation orders, the
# computed Bernstein coefficients differ from the exact ones by at most ~94
# eps sum|c| (a priori: Jeannerod & Rump 2013 for the dot products,
# Higham's Lemma 8.4 for the sums), so K = 128 makes the coefficient part a
# proven outward bound with a 1.35x margin (observed maximum: 2 eps
# sum|c|). The bilinear map's own error on a sub-patch corner, ~4 u R' per
# coordinate with R' the translated patch's coordinate scale (~ face size
# + gap), perturbs every point of the sub-patch by at most that much (the
# shape functions are a convex combination), so d2_true >= d2_computed - 2
# d delta - delta^2: the terms R' sqrt(c00) and eps R'^2 of the allowance,
# the same form fwd_lane_bound already carries, cover it. This term is
# bounded because the sub-box shape functions are exact dyadics, a computed
# sub-corner is within (gamma_3 + u) sum_k N_k |Pt_k| <= 4 u R' per
# coordinate of the exact one, the exact Bernstein minimum of the perturbed
# corners is at most the centre value c00, and t -> t - 2 delta sqrt(t) is
# increasing, so K_map >= 8.7 suffices for the R' sqrt(c00) term and 18.75
# for eps R'^2; measured on ~5,500 zero-slack corner minima down to level
# 20: no violation, map shift <= 0.26 eps R' sqrt(c00). Under the stated
# model (IEEE double, no FMA, the mirrored evaluation orders, no underflow,
# exact dyadic sub-boxes) the whole allowance is therefore an outward
# bound; it is not an interval computation, and an outward-rounded or
# error-free-transformation bound could not be mirrored bit for bit against
# numpy. The convexity expression uses this allowance ONLY as an
# opportunity screen. Positive authority additionally requires the
# original-input finite error filter or outward Sylvester proof in
# cp_convex_on_patches. The Bernstein bounds use the rounding derivation
# above.
_CP_FP_ALLOWANCE = 128.0 * np.finfo(float).eps
# The singularity guards of the closest-point family are RELATIVE, like
# every other tolerance of the chain. Gauss-Newton: detA = a11 a22 - a12^2
# = a11 a22 sin^2(theta) exactly (Lagrange), theta the angle between the
# tangents, so the test detA <= _GN_SINGULAR_REL a11 a22 is sin^2(theta)
# <= 1e-12: the degeneracy notion of the fold certificate
# (contact.quad_degeneracy_eps = 1e-6 on sin theta) carried into the units
# detA has, ~2000x above detA's own cancellation floor (2 eps). What it
# licenses is the COMPUTED step: through Cramer's rule detA's relative
# error is ~2 eps / sin^2 theta, so below the threshold a tiny computed
# step says nothing about the gradient. The substitution guards on a NORMAL
# (replaced by (0, 0, 1) when |J1 x J2| or a Newell sum is below _GUARD_EPS
# times the tangents' |J1||J2| or the longest edge squared) sit at the
# arithmetic level: below that the cross product's direction is roundoff
# and the substitute is the better answer, above it a merely slender face
# keeps its own normal. The Newell threshold scales with the square of the
# longest edge. Triangles use area coordinates and their own convex
# distance certificate; no Gram-denominator centroid substitution remains.
# The EDGE guards (the projection parameter replaced by its endpoint) test
# an EXACT zero, LAPACK's convention: a short edge's |ab|^2 is accurate to
# a few ulp and its projection is meaningful, so a length threshold must
# not replace it. Guards on UNIT-scale inputs (a normal already normalised,
# the PCA singular vector, a sum of clipped weights) keep their
# dimensionless absolute floors. In kilometres the absolute detA guard
# fired on every element (sin^2 theta < 6.4), in micrometres never: the
# relative forms are the same test in every unit.
_GN_SINGULAR_REL = 1e-12  # sin^2 of the tangents' angle: Gauss-Newton singular below this
_GUARD_EPS = (
    32.0 * np.finfo(float).eps
)  # arithmetic-level floor of the substitution guards, times the natural scale


def cp_free_hessian_min(
    P: npt.ArrayLike,
    x: npt.ArrayLike,
    xi: float,
    eta: float,
    fix_xi: bool = False,
    fix_eta: bool = False,
) -> tuple[float, npt.NDArray[np.float64], float]:
    """Return the smallest eigenvalue of d2's FREE-coordinate Hessian.

    On a bilinear patch x_xixi = x_etaeta = 0 and
    x_xieta = c = (P0 - P1 + P2 - P3) / 4, so H / 2 = [[a11, a12 + r.c],
    [a12 + r.c, a22]] exactly. A stationary point with a negative
    eigenvalue is a saddle (or maximum) of the distance function, not a
    closest point: checking the free Hessian distinguishes these stationary
    points from minima. Returns (lam_min, direction, trace); with one free
    coordinate the curvature is 2 a_free >= 0 (never a saddle), with none
    it is 0.
    """
    P = np.asarray(P, dtype=float)
    x = np.asarray(x, dtype=float)
    N = 0.25 * np.array(
        [(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]
    )
    dNxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
    dNeta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
    r = N @ (P - x)
    J1 = dNxi @ (P - P[0])
    J2 = dNeta @ (P - P[0])
    Pa = P - P[0]
    c = 0.25 * (Pa[0] - Pa[1] + Pa[2] - Pa[3])
    h11 = 2.0 * float(J1 @ J1)
    h22 = 2.0 * float(J2 @ J2)
    h12 = 2.0 * (float(J1 @ J2) + float(r @ c))
    if fix_xi and fix_eta:
        return 0.0, np.zeros(2), h11 + h22
    if fix_xi:
        return h22, np.array([0.0, 1.0]), h11 + h22
    if fix_eta:
        return h11, np.array([1.0, 0.0]), h11 + h22
    tr = h11 + h22
    det = h11 * h22 - h12 * h12
    disc = math.sqrt(max(tr * tr - 4.0 * det, 0.0))
    lam = 0.5 * (tr - disc)
    # eigenvector of lam: (h12, lam - h11) or (lam - h22, h12)
    v = np.array([h12, lam - h11]) if abs(h12) + abs(lam - h11) > 0.0 else np.array([1.0, 0.0])
    nv = float(np.linalg.norm(v))
    v = v / nv if nv > 0.0 else np.array([1.0, 0.0])
    return lam, v, tr


_CP_CERT_RTOL = 1e-7  # (CERTIFY) global certificate: no point below U (1 - rtol) - atol
_CP_CERT_FLOOR_REL = (
    1e-5  # atol = (_CP_CERT_FLOOR_REL |J|)^2, the ONE floor; see quad_closest_robust
)


def _norm3_fresh(v: npt.NDArray[np.float64]) -> float:
    """Return |v| of a 3-vector in native order, never np.linalg.norm."""
    v0, v1, v2 = float(v[0]), float(v[1]), float(v[2])
    return math.sqrt(((0.0 + v0 * v0) + v2 * v2) + v1 * v1)


_CP_CERT_MAX_BOXES = (
    4096  # evaluation budget; exhaustion is counted, with admission decided by the caller
)
_CP_BERN_T = np.array(
    [[1.0, -1.0, 1.0], [1.0, 0.0, -1.0], [1.0, 1.0, 1.0]]
)  # power [-1,1] -> Bernstein [0,1], degree 2


def _row_dot(u: npt.NDArray[np.float64], v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """One dot product per row in the original reduction order."""
    result: npt.NDArray[np.float64] = (u * v).sum(axis=1)
    return result


def _cp_biquadratic_bernstein_min(
    Q4: npt.NDArray[np.float64],
    x: npt.ArrayLike | None,
    R: float | npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return the Bernstein lower bound of d2 on bilinear patches Q4.

    The patch is TRANSLATED by the query point first (x = None: the caller
    already did, the point is the origin), so the coefficients carry the
    face's size, not its position; the roundoff allowance K eps (sum|c| + R
    sqrt(c00) + eps R^2) with R the translated patch's coordinate scale
    (given by the caller for a sub-patch: the PARENT's scale, since the
    map's error is the parent's) is subtracted before any pruning decision
    (the derivation at _CP_FP_ALLOWANCE). Returns (lower (n,), corner_min
    (n,)): corner_min is the smallest of the four corner values (Bernstein
    corner coefficients are function values), an upper bound on the box
    minimum.
    """
    Q4 = np.asarray(Q4, dtype=float)
    if x is not None:
        Xa = np.asarray(x, dtype=float)
        Q4 = Q4 - (
            Xa[None, None, :] if Xa.ndim == 1 else Xa[:, None, :]
        )  # one point, or one point per patch
    if R is None:
        R = np.abs(Q4).max(axis=(1, 2))
    R = np.asarray(R, dtype=float)
    A = 0.25 * (Q4[:, 0] + Q4[:, 1] + Q4[:, 2] + Q4[:, 3])
    B = 0.25 * (-Q4[:, 0] + Q4[:, 1] + Q4[:, 2] - Q4[:, 3])
    C = 0.25 * (-Q4[:, 0] - Q4[:, 1] + Q4[:, 2] + Q4[:, 3])
    D = 0.25 * (Q4[:, 0] - Q4[:, 1] + Q4[:, 2] - Q4[:, 3])
    r0 = A

    c = np.zeros((Q4.shape[0], 3, 3))
    c[:, 0, 0] = _row_dot(r0, r0)
    c[:, 1, 0] = 2.0 * _row_dot(r0, B)
    c[:, 0, 1] = 2.0 * _row_dot(r0, C)
    c[:, 1, 1] = 2.0 * (_row_dot(r0, D) + _row_dot(B, C))
    c[:, 2, 0] = _row_dot(B, B)
    c[:, 0, 2] = _row_dot(C, C)
    c[:, 2, 1] = 2.0 * _row_dot(B, D)
    c[:, 1, 2] = 2.0 * _row_dot(C, D)
    c[:, 2, 2] = _row_dot(D, D)
    bern = np.einsum("ia,nab,jb->nij", _CP_BERN_T, c, _CP_BERN_T)
    _eps = np.finfo(float).eps
    lower = bern.min(axis=(1, 2)) - _CP_FP_ALLOWANCE * (
        (np.abs(c).sum(axis=(1, 2)) + R * np.sqrt(c[:, 0, 0])) + _eps * R * R
    )
    corner_min = np.minimum(
        np.minimum(bern[:, 0, 0], bern[:, 0, 2]), np.minimum(bern[:, 2, 0], bern[:, 2, 2])
    )
    return lower, corner_min


def cp_convex_on_patches(
    Q4: npt.NDArray[np.float64], X: npt.NDArray[np.float64]
) -> npt.NDArray[np.bool_]:
    """Check a sufficient condition for STRICT convexity of d2, per lane.

    With x = A + B xi + C eta + D xi eta and r0 = A - X, H/2 = [[h11, g],
    [g, h22]] with h11(eta) = |B|^2 + 2 eta B.D + eta^2 |D|^2,
    h22(xi) = |C|^2 + 2 xi C.D + xi^2 |D|^2 (quadratics: exact box minima)
    and g(xi,eta) = (B.C + r0.D) + 2 xi B.D + 2 eta C.D + 2 xi eta |D|^2
    (bilinear: extreme at a corner). H is positive definite everywhere,
    hence d2 strictly convex with a unique minimum, when h11_min > 0,
    h22_min > 0 and h11_min h22_min > g_max^2 with an original-input error
    proof. Then a converged Gauss-Newton point is the global closest point
    on the face and an exterior minimiser means the boundary minimum. Faces
    failing the test are certified by subdivision. The patch is translated
    by the point first, like the Bernstein bound: the test's arithmetic is
    then independent of where the face sits.
    """
    original = Q4 = np.asarray(Q4, dtype=float)
    X = np.asarray(X, dtype=float)
    if not _cp_support_arithmetic():
        return np.zeros(Q4.shape[0], dtype=bool)
    Q4 = Q4 - (
        X[None, None, :] if X.ndim == 1 else X[:, None, :]
    )  # one point, or one point per patch
    A = 0.25 * (Q4[:, 0] + Q4[:, 1] + Q4[:, 2] + Q4[:, 3])
    B = 0.25 * (-Q4[:, 0] + Q4[:, 1] + Q4[:, 2] - Q4[:, 3])
    C = 0.25 * (-Q4[:, 0] - Q4[:, 1] + Q4[:, 2] + Q4[:, 3])
    D = 0.25 * (Q4[:, 0] - Q4[:, 1] + Q4[:, 2] - Q4[:, 3])
    r0 = A

    BB, CC, DD = _row_dot(B, B), _row_dot(C, C), _row_dot(D, D)
    BD, CD, BC, r0D = _row_dot(B, D), _row_dot(C, D), _row_dot(B, C), _row_dot(r0, D)

    def _qmin(
        a0: npt.NDArray[np.float64], a1: npt.NDArray[np.float64], a2: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        # min over t in [-1, 1] of a0 + 2 a1 t + a2 t^2 (a2 >= 0)
        t = np.where(a2 > 0.0, np.clip(-a1 / np.where(a2 > 0.0, a2, 1.0), -1.0, 1.0), -np.sign(a1))
        minimum: npt.NDArray[np.float64] = a0 + 2.0 * a1 * t + a2 * t * t
        return minimum

    h11 = _qmin(BB, BD, DD)
    h22 = _qmin(CC, CD, DD)
    g0 = BC + r0D
    gmax = np.zeros(Q4.shape[0])
    for sx in (-1.0, 1.0):
        for se in (-1.0, 1.0):
            gmax = np.maximum(gmax, np.abs(g0 + 2.0 * sx * BD + 2.0 * se * CD + 2.0 * sx * se * DD))
    # Range loss in this preliminary test sends the patch to subdivision.
    with np.errstate(over="ignore", under="ignore"):
        scale = (BB + CC + DD + _row_dot(r0, r0)) ** 2
        opportunity = (
            (h11 > 0.0) & (h22 > 0.0) & (h11 * h22 > gmax * gmax + _CP_FP_ALLOWANCE * scale)
        )
    radius = np.abs(Q4).max(axis=(1, 2))
    selected = np.flatnonzero(opportunity & (radius >= 2.0**-200) & (radius <= 2.0**200))
    proved = np.zeros(Q4.shape[0], dtype=bool)
    if selected.size:
        # R <= 2^exponent. Both error thresholds are exact NORMAL powers of
        # two, so their evaluation cannot round the required reserve down.
        _, exponent = np.frexp(radius[selected])
        diagonal_error = np.ldexp(2.0**-44, 2 * exponent)
        determinant_error = np.ldexp(2.0**-36, 4 * exponent)
        determinant = h11[selected] * h22[selected] - gmax[selected] * gmax[selected]
        proved[selected] = (
            (h11[selected] > diagonal_error)
            & (h22[selected] > diagonal_error)
            & (determinant > determinant_error)
        )
    for i in np.flatnonzero(opportunity & ~proved):
        proved[i] = _cp_convexity_certified(original[i], X if X.ndim == 1 else X[i])
    return proved


def cp_convex_on_patch(P: npt.ArrayLike, x: npt.ArrayLike) -> bool:
    return bool(
        cp_convex_on_patches(np.asarray(P, dtype=float)[None], np.asarray(x, dtype=float)[None])[0]
    )


def competitor_prune_hint(
    best: float, points: npt.NDArray[np.float64], query: npt.NDArray[np.float64]
) -> float | None:
    """Retain a strict nearest-face margin through the optional CP prune.

    The CP certificate subtracts its relative tolerance from a supplied
    hint. Compensate that reduction and coordinate/distance rounding, as
    the native shared-feature and reverse helper does. A lost reserve means
    no pruning.
    """
    best = float(best)
    if not math.isfinite(best) or best < 0.0:
        return None
    radius = 0.0
    for axis in range(3):
        value = float(query[axis])
        if not math.isfinite(value):
            return None
        radius = max(radius, abs(value))
        for point in points:
            value = float(point[axis])
            if not math.isfinite(value):
                return None
            radius = max(radius, abs(value))
    if not radius > 0.0:
        return None
    eps = float(np.finfo(float).eps)
    root = math.sqrt(best) * (1.0 + 16.0 * eps) + 64.0 * eps * radius
    hint = root * root / (1.0 - _CP_CERT_RTOL)
    threshold = hint * (1.0 - _CP_CERT_RTOL)
    if not math.isfinite(hint) or not threshold > best or threshold - best <= 8.0 * math.ulp(0.0):
        return None
    return hint


def cp_patch_lower_bound(
    Q4: npt.NDArray[np.float64], X: npt.NDArray[np.float64], levels: int = 2
) -> npt.NDArray[np.float64]:
    """Return a d2 lower bound over whole patches, tightened by `levels`.

    Used to discard candidates that provably cannot beat a competitor or
    enter the force band, before any solve. Translated at entry; the
    sub-patches carry the parent's coordinate scale into their allowance
    (the map's error is the parent's).
    """
    Q4 = np.asarray(Q4, dtype=float)
    X = np.asarray(X, dtype=float)
    Q4 = Q4 - (X[None, None, :] if X.ndim == 1 else X[:, None, :])
    Rp = np.abs(Q4).max(axis=(1, 2))  # (n,) the translated parent's scale
    n = Q4.shape[0]
    g = np.linspace(-1.0, 1.0, 2**levels + 1)
    ga, gb = np.meshgrid(g[:-1], g[:-1], indexing="ij")
    xa, ea = ga.ravel(), gb.ravel()
    xb, eb = xa + (g[1] - g[0]), ea + (g[1] - g[0])
    nb = xa.size

    def _N(xi_: npt.NDArray[np.float64], eta_: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return 0.25 * np.stack(
            [
                (1 - xi_) * (1 - eta_),
                (1 + xi_) * (1 - eta_),
                (1 + xi_) * (1 + eta_),
                (1 - xi_) * (1 + eta_),
            ],
            axis=-1,
        )  # (nb, 4)

    corners = []
    for cx, ce in ((xa, ea), (xb, ea), (xb, eb), (xa, eb)):
        corners.append(np.einsum("bk,nkd->nbd", _N(cx, ce), Q4))  # (n, nb, 3)
    sub = np.stack(corners, axis=2).reshape(n * nb, 4, 3)  # (n*nb, 4, 3)
    lower, _cm = _cp_biquadratic_bernstein_min(sub, None, R=np.repeat(Rp, nb))
    minimum: npt.NDArray[np.float64] = lower.reshape(n, nb).min(axis=1)
    return minimum


_CP_CORNER_PARAM = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def cp_edge_param(w_edge: npt.ArrayLike) -> tuple[float, ...]:
    """Return (xi, eta) of an edge-fallback point from its two weights."""
    w = np.asarray(w_edge, dtype=float)
    k = int(np.argmax(w))
    nxt = (k + 1) % 4
    prv = (k - 1) % 4
    if w[nxt] >= w[prv]:
        t = float(w[nxt])
        a, b = _CP_CORNER_PARAM[k], _CP_CORNER_PARAM[nxt]
    else:
        t = float(w[k])
        a, b = _CP_CORNER_PARAM[prv], _CP_CORNER_PARAM[k]
    pt = (1.0 - t) * a + t * b
    return float(pt[0]), float(pt[1])


def cp_projected_kkt(
    P: npt.ArrayLike, x: npt.ArrayLike, xi: float, eta: float, tol_rel: float = 1e-6
) -> bool:
    """Check the projected first-order (KKT) conditions at (xi, eta).

    For a strictly convex d2 this is sufficient for the global constrained
    minimum.
    """
    P = np.asarray(P, dtype=float)
    x = np.asarray(x, dtype=float)
    N = 0.25 * np.array(
        [(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]
    )
    dNxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
    dNeta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
    r = N @ (P - x)
    J1 = dNxi @ (P - P[0])
    J2 = dNeta @ (P - P[0])
    g1, g2 = 2.0 * float(J1 @ r), 2.0 * float(J2 @ r)
    Jn = max(float(np.linalg.norm(J1)), float(np.linalg.norm(J2)))
    tol = tol_rel * 2.0 * Jn * max(math.sqrt(max(float(r @ r), 0.0)), Jn) + 1e-300

    def _ok(u: float, g: float) -> bool:
        if u >= 1.0 - 1e-12:
            return g <= tol
        if u <= -1.0 + 1e-12:
            return g >= -tol
        return abs(g) <= tol

    return _ok(xi, g1) and _ok(eta, g2)


def _quad_normal_recover(
    tangent1: list[float] | npt.NDArray[np.float64], tangent2: list[float] | npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Scale Q1 tangents before normalizing an exceptional area norm.

    Positive scales preserve orientation and the existing relative sine
    guard. A truly degenerate iterate keeps its old placeholder; the
    caller's geometry certificate still decides admission. Nonfinite data
    cannot become a normal.
    """
    a, b = np.asarray(tangent1, dtype=float), np.asarray(tangent2, dtype=float)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return np.full(3, np.nan)
    sa, sb = float(np.max(np.abs(a))), float(np.max(np.abs(b)))
    if sa == 0.0 or sb == 0.0:
        return np.array([0.0, 0.0, 1.0])
    a, b = a / sa, b / sb
    normal = np.asarray(np.cross(a, b), dtype=float)
    length = _norm3_fresh(normal)
    guard = _GUARD_EPS * math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return np.array([0.0, 0.0, 1.0]) if length <= guard else normal / length


def _quad_unit_normal(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Use scaled tangents if the squared area loses range."""
    product = float(a @ a) * float(b @ b)
    if not math.isfinite(product) or product == 0.0:
        return _quad_normal_recover(a, b)
    normal = np.asarray(np.cross(a, b), dtype=float)
    length = float(np.linalg.norm(normal))
    if not math.isfinite(length) or length < _NEWELL_NORM_FLOOR:
        return _quad_normal_recover(a, b)
    if length <= _GUARD_EPS * math.sqrt(product):
        return np.array([0.0, 0.0, 1.0])
    normal /= length
    return normal


def cp_surface_point(
    P: npt.ArrayLike, xi: float, eta: float
) -> tuple[npt.NDArray[np.float64], ...]:
    """Bilinear point and unit normal at (xi, eta)."""
    P = np.asarray(P, dtype=float)
    N = 0.25 * np.array(
        [(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]
    )
    dNxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
    dNeta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
    xq = P[0] + N @ (P - P[0])
    J1 = dNxi @ (P - P[0])
    J2 = dNeta @ (P - P[0])
    return xq, _quad_unit_normal(J1, J2)


def cp_convex_exterior_repair(
    P: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    xi_e: float,
    eta_e: float,
    max_it: int = 80,
) -> tuple[float, float, bool]:
    """Repair a convex-face exterior result whose edge minimum failed KKT.

    Returns (xi, eta, ok); with ok False the caller counts the evaluation
    unverified and returns the best point; callers decide admission.
    """
    xr, er, _d2r, ver = quad_closest_robust(P, x, certify=True, start=(xi_e, eta_e), max_it=max_it)
    ok = bool(ver) and cp_projected_kkt(P, x, float(xr), float(er))
    return float(xr), float(er), ok


def _cp_feasible_value(
    P: npt.NDArray[np.float64], x: npt.NDArray[np.float64], u: float, v: float, value: float
) -> tuple[float, float] | None:
    """Return an original-input Q1 objective enclosure, or None."""
    if (
        not _cp_support_arithmetic()
        or not all(map(math.isfinite, (u, v, value)))
        or abs(u) > 1.0
        or abs(v) > 1.0
        or value < 0.0
    ):
        return None
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(x)):
        return None
    Pt = np.asarray(P) - np.asarray(x)
    w = 0.25 * np.array(
        [(1 - u) * (1 - v), (1 + u) * (1 - v), (1 + u) * (1 + v), (1 - u) * (1 + v)]
    )
    r = w @ Pt
    R, S = float(np.max(np.abs(Pt))), float(np.max(np.abs(r)))
    if math.isfinite(R) and math.isfinite(S) and 2.0**-450 <= R <= 2.0**450 and S <= 2.0 * R:
        eps = np.finfo(float).eps
        error = eps * (((16.0 * S) * S + (64.0 * R) * S) + ((128.0 * eps) * R) * R)
        computed = float(r @ r)
        hi = math.nextafter(computed + error, math.inf)
        if math.isfinite(error) and math.isfinite(hi) and error > 0.0:
            return max(0.0, math.nextafter(computed - error, -math.inf)), hi
    one, quarter, iu, iv = (1.0, 1.0), (0.25, 0.25), (u, u), (v, v)
    minus_u, plus_u = _tri_isub(one, iu), _tri_iadd(one, iu)
    minus_v, plus_v = _tri_isub(one, iv), _tri_iadd(one, iv)
    weights = [
        _tri_imul(_tri_imul(quarter, a), b)
        for a, b in ((minus_u, minus_v), (plus_u, minus_v), (plus_u, plus_v), (minus_u, plus_v))
    ]
    residual = []
    for j in range(3):
        z = (0.0, 0.0)
        for i in range(4):
            original = _tri_isub((float(P[i][j]),) * 2, (float(x[j]),) * 2)
            z = _tri_iadd(z, _tri_imul(weights[i], original))
        residual.append(z)
    bound = _tri_inorm2(residual)
    return bound if all(map(math.isfinite, bound)) and bound[0] <= bound[1] else None


def _cp_certify_global(
    P: npt.ArrayLike,
    x: npt.ArrayLike,
    U: float,
    xi_u: float,
    eta_u: float,
    rtol: float = _CP_CERT_RTOL,
    atol: float = 0.0,
    max_boxes: int = _CP_CERT_MAX_BOXES,
    max_levels: int = 40,
    boxes0: npt.ArrayLike | None = None,
) -> tuple[bool, float, float, float, int]:
    """Certify by branch-and-bound: no patch point has d2 below U - tol.

    Boxes of [-1,1]^2 are bounded below by the Bernstein form of the
    sub-patch (a sub-patch of a bilinear patch is bilinear with the corner
    values) and above by their corner and centre values, which also improve
    U. A box is DISCARDED when its lower bound cannot beat U - tol and
    SPLIT in four otherwise; no box-size constant is involved, the gap
    closes quadratically with the box size. The discard rule is
    monotone-safe: U only decreases and U - tol increases with U, so a box
    discarded early still satisfies the final claim. A box's own
    upper-minus-lower gap is not an acceptance criterion: its upper bound
    need not coincide with the incumbent U after rounded point evaluation.

    Returns (ok, U, xi, eta, n_boxes): ok = certified within the evaluation
    budget and the level limit; when U was improved the caller polishes the
    new point and certifies again. Adaptive subdivision also resolves
    stationary points with a zero Hessian eigenvalue: eigenvalues zero and
    one can accompany a lower minimum along a curved path, beyond a local
    test.

    """
    original_P, original_x = np.asarray(P, dtype=float), np.asarray(x, dtype=float)
    enclosure = _cp_feasible_value(original_P, original_x, xi_u, eta_u, U)
    if enclosure is None or not all(map(math.isfinite, (rtol, atol))) or rtol < 0.0 or atol < 0.0:
        return False, U, xi_u, eta_u, 0
    translated = original_P - original_x  # the query point is the origin
    Rp = float(np.abs(translated).max())  # the translated patch's coordinate scale

    def _N(xi_: npt.NDArray[np.float64], eta_: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return 0.25 * np.stack(
            [
                (1 - xi_) * (1 - eta_),
                (1 + xi_) * (1 - eta_),
                (1 + xi_) * (1 + eta_),
                (1 - xi_) * (1 + eta_),
            ],
            axis=-1,
        )

    def _map(
        xi_: npt.NDArray[np.float64], eta_: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        points: npt.NDArray[np.float64] = _N(xi_, eta_) @ translated
        return points

    # start from the caller's boxes (the robust solve passes the cells of
    # its sample grid, one vectorised level instead of four) or the whole
    # patch
    boxes = (
        np.array([[-1.0, 1.0, -1.0, 1.0]]) if boxes0 is None else np.asarray(boxes0, dtype=float)
    )
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or len(boxes) == 0
        or not np.all(np.isfinite(boxes))
        or np.any(boxes[:, (0, 2)] < -1.0)
        or np.any(boxes[:, (1, 3)] > 1.0)
        or np.any(boxes[:, 0] > boxes[:, 1])
        or np.any(boxes[:, 2] > boxes[:, 3])
    ):
        return False, U, xi_u, eta_u, 0
    n_boxes = 0
    discarded_lower = math.inf
    for _level in range(max_levels):
        if boxes.shape[0] == 0:
            return True, U, xi_u, eta_u, n_boxes
        n_boxes += boxes.shape[0]
        if n_boxes > max_boxes:
            return False, U, xi_u, eta_u, n_boxes
        xa, xb, ea, eb = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        xc, ec = 0.5 * (xa + xb), 0.5 * (ea + eb)
        # one map evaluation for the four corners and the centre of every
        # box
        pts = _map(np.concatenate([xa, xb, xb, xa, xc]), np.concatenate([ea, ea, eb, eb, ec]))
        nb = boxes.shape[0]
        Q4 = np.stack(
            [pts[0:nb], pts[nb : 2 * nb], pts[2 * nb : 3 * nb], pts[3 * nb : 4 * nb]], axis=1
        )
        lower, corner_min = _cp_biquadratic_bernstein_min(Q4, None, R=Rp)
        if not np.all(np.isfinite(lower)):
            return False, U, xi_u, eta_u, n_boxes
        rc = pts[4 * nb :]
        d2c = (rc * rc).sum(axis=1)
        upper = np.minimum(corner_min, d2c)
        k = int(np.argmin(upper))
        if upper[k] < U * (1.0 - 1e-15):
            # the best known value moved: locate it (centre or a corner of
            # box k)
            cands = [(xc[k], ec[k]), (xa[k], ea[k]), (xb[k], ea[k]), (xb[k], eb[k]), (xa[k], eb[k])]
            for cx, ce in cands:
                rr = _map(np.array([cx]), np.array([ce]))[0]
                d2k = float(rr @ rr)
                if d2k < U * (1.0 - 1e-15):
                    candidate = _cp_feasible_value(
                        original_P, original_x, float(cx), float(ce), d2k
                    )
                    if candidate is not None:
                        U, xi_u, eta_u, enclosure = d2k, float(cx), float(ce), candidate
        relative = max(0.0, math.nextafter(rtol * max(0.0, min(U, enclosure[0])), -math.inf))
        tol = max(0.0, math.nextafter(relative + atol, -math.inf))
        value_error = max(
            math.nextafter(enclosure[1] - U, math.inf), math.nextafter(U - enclosure[0], math.inf)
        )
        if not value_error <= tol:
            return False, U, xi_u, eta_u, n_boxes
        threshold = math.nextafter(max(U, enclosure[1]) - tol, math.inf)
        if threshold > discarded_lower:
            return False, U, xi_u, eta_u, n_boxes
        alive = lower < threshold
        if np.any(~alive):
            discarded_lower = min(
                discarded_lower, float(np.min(lower[~alive]))
            )  # could still hold a lower point
        boxes = boxes[alive]
        if boxes.shape[0] == 0:
            return True, U, xi_u, eta_u, n_boxes
        xa, xb, ea, eb = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        xm, em = 0.5 * (xa + xb), 0.5 * (ea + eb)
        boxes = np.concatenate(
            [
                np.stack([xa, xm, ea, em], axis=1),
                np.stack([xm, xb, ea, em], axis=1),
                np.stack([xa, xm, em, eb], axis=1),
                np.stack([xm, xb, em, eb], axis=1),
            ],
            axis=0,
        )
    return False, U, xi_u, eta_u, n_boxes


def _quad_stationarity_polish(
    P: npt.ArrayLike, x: npt.ArrayLike, u: npt.ArrayLike, v: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], ...]:
    """Finish a proven strictly convex interior root, free of d2 rounding.

    The caller owns the whole-patch convexity proof and rechecks its
    original distance certificate. This changes no boundary support or root
    selection. Leading dimensions are lanes, so the scalar and batch
    producers share it.
    """
    P, x = np.asarray(P, dtype=float), np.asarray(x, dtype=float)
    u, v = np.array(u, dtype=float, copy=True), np.array(v, dtype=float, copy=True)
    z, p = P - x[..., None, :], P - P[..., :1, :]
    A = 0.25 * (((z[..., 0, :] + z[..., 1, :]) + z[..., 2, :]) + z[..., 3, :])
    B = 0.25 * (((-p[..., 0, :] + p[..., 1, :]) + p[..., 2, :]) - p[..., 3, :])
    C = 0.25 * (((-p[..., 0, :] - p[..., 1, :]) + p[..., 2, :]) + p[..., 3, :])
    D = 0.25 * (((p[..., 0, :] - p[..., 1, :]) + p[..., 2, :]) - p[..., 3, :])

    def dot(
        a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
    ) -> float | npt.NDArray[np.float64]:
        return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]

    def gradient(
        a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float | npt.NDArray[np.float64],
        float | npt.NDArray[np.float64],
    ]:
        r = ((A + B * a[..., None]) + C * b[..., None]) + (D * a[..., None]) * b[..., None]
        j1, j2 = B + D * b[..., None], C + D * a[..., None]
        return r, j1, j2, dot(j1, r), dot(j2, r)

    active = np.isfinite(u) & np.isfinite(v) & (np.abs(u) < 1.0) & (np.abs(v) < 1.0)
    for _ in range(4):
        if not np.any(active):
            break
        r, j1, j2, g1, g2 = gradient(u, v)
        h11, h22 = dot(j1, j1), dot(j2, j2)
        h12 = dot(j1, j2) + dot(r, D)
        det = h11 * h22 - h12 * h12
        safe = (
            active
            & np.isfinite(det)
            & np.isfinite(g1)
            & np.isfinite(g2)
            & (h11 > 0.0)
            & (h22 > 0.0)
            & (det > 0.0)
        )
        den = np.where(safe, det, 1.0)
        un, vn = u - (h22 * g1 - h12 * g2) / den, v - (h11 * g2 - h12 * g1) / den
        _, _, _, gn1, gn2 = gradient(un, vn)
        improve = (
            safe
            & np.isfinite(un)
            & np.isfinite(vn)
            & np.isfinite(gn1)
            & np.isfinite(gn2)
            & (np.abs(un) < 1.0)
            & (np.abs(vn) < 1.0)
            & ((un != u) | (vn != v))
            & (np.maximum(np.abs(gn1), np.abs(gn2)) < np.maximum(np.abs(g1), np.abs(g2)))
        )
        u, v = np.where(improve, un, u), np.where(improve, vn, v)
        active = improve
    return u, v


def quad_closest_robust(
    P: npt.ArrayLike,
    x: npt.ArrayLike,
    grid: int = 17,
    max_it: int = 80,
    certify: bool = True,
    cert_max_boxes: int | None = None,
    start: tuple[float, float] | list[float] | None = None,
    convex_proven: bool | None = None,
) -> tuple[float, float, float, bool]:
    """Return the certified closest point on a bilinear quad over [-1,1]^2.

    Grid seed (or a caller's local start), bound-constrained
    Levenberg-Marquardt with the exact Newton Hessian of the bilinear patch
    and an active set on the bounds, saddle escape along the negative-
    curvature direction, then (certify=True) the branch-and-bound global
    certificate; a lower point found by it is polished and certified again.
    `verified` means: projected gradient zero at the returned point AND the
    certificate complete within its budget, i.e. the global closest point
    on the face to the certificate's tolerance (numerical, with the padding
    of every bound). An exhausted budget gives verified = False: the best
    point is returned with verified=False. Returns (xi, eta, d2, verified).
    """
    P = np.asarray(P, dtype=float)
    x = np.asarray(x, dtype=float)
    Pt, Pa = P - x, P - P[0]
    # The Newton determinant and curvature discriminant scale as length^4.
    # Change units just for refinement, within the convexity test's range.
    # Keep the certificate and final gradient in the original coordinates.
    fit_points, fit_query, offsets, edges = P, x, Pt, Pa
    radius = float(np.max(np.abs(Pt)))
    if 0.0 < radius < 2.0**-200 or 2.0**200 < radius < math.inf:
        exponent = math.frexp(radius)[1]
        with np.errstate(over="ignore", under="ignore"):
            points: npt.NDArray[np.float64] = np.ldexp(P, -exponent)
            query: npt.NDArray[np.float64] = np.ldexp(x, -exponent)
            if np.array_equal(np.ldexp(points, exponent), P) and np.array_equal(
                np.ldexp(query, exponent), x
            ):
                fit_points, fit_query = points, query
                offsets, edges = points - query, points - points[0]
    _strict_convex = cp_convex_on_patch(P, x) if convex_proven is None else bool(convex_proven)

    def _N(xi_: float, eta_: float) -> npt.NDArray[np.float64]:
        return 0.25 * np.array(
            [
                (1 - xi_) * (1 - eta_),
                (1 + xi_) * (1 - eta_),
                (1 + xi_) * (1 + eta_),
                (1 - xi_) * (1 + eta_),
            ]
        )

    def _grad(
        xi_: float,
        eta_: float,
        residuals: npt.NDArray[np.float64],
        tangents: npt.NDArray[np.float64],
    ) -> tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], float, float, float, float, float, float
    ]:
        dNxi = 0.25 * np.array([-(1 - eta_), (1 - eta_), (1 + eta_), -(1 + eta_)])
        dNeta = 0.25 * np.array([-(1 - xi_), -(1 + xi_), (1 + xi_), (1 - xi_)])
        r_ = _N(xi_, eta_) @ residuals
        J1_ = dNxi @ tangents
        J2_ = dNeta @ tangents
        b1_, b2_ = float(J1_ @ r_), float(J2_ @ r_)
        g1_, g2_ = 2.0 * b1_, 2.0 * b2_
        if (xi_ >= 1.0 and g1_ < 0.0) or (xi_ <= -1.0 and g1_ > 0.0):
            g1_ = 0.0
        if (eta_ >= 1.0 and g2_ < 0.0) or (eta_ <= -1.0 and g2_ > 0.0):
            g2_ = 0.0
        d2_ = float(r_ @ r_)
        _Jn = max(float(np.linalg.norm(J1_)), float(np.linalg.norm(J2_)))
        scale_ = 2.0 * _Jn * max(math.sqrt(max(d2_, 0.0)), _Jn)
        return J1_, J2_, b1_, b2_, g1_, g2_, d2_, scale_

    def _fixed(xi_: float, eta_: float, b1_: float, b2_: float) -> tuple[bool, ...]:
        return (
            (xi_ >= 1.0 and b1_ < 0.0) or (xi_ <= -1.0 and b1_ > 0.0),
            (eta_ >= 1.0 and b2_ < 0.0) or (eta_ <= -1.0 and b2_ > 0.0),
        )

    def _escape(
        xi_: float, eta_: float, best_: float, v_: npt.NDArray[np.float64]
    ) -> tuple[float, float, float, bool]:
        for sgn in (1.0, -1.0):
            step = 0.25
            for _h in range(20):
                xin = min(1.0, max(-1.0, xi_ + sgn * step * v_[0]))
                etan = min(1.0, max(-1.0, eta_ + sgn * step * v_[1]))
                rr = _N(xin, etan) @ offsets
                d2n = float(rr @ rr)
                if d2n < best_:
                    return xin, etan, d2n, True
                step *= 0.5
        return xi_, eta_, best_, False

    c_mix = 0.25 * (edges[0] - edges[1] + edges[2] - edges[3])

    def _lm(xi: float, eta: float, best: float) -> tuple[float, ...]:
        mu = 0.0
        for _ in range(max_it):
            J1, J2, b1, b2, g1, g2, best, scale = _grad(xi, eta, offsets, edges)
            fix_xi, fix_eta = _fixed(xi, eta, b1, b2)
            if math.hypot(g1, g2) <= 1e-9 * scale or (fix_xi and fix_eta):
                lam, v, tr = cp_free_hessian_min(fit_points, fit_query, xi, eta, fix_xi, fix_eta)
                if lam >= -1e-10 * tr:
                    break
                xi, eta, best, moved = _escape(xi, eta, best, v)
                if not moved:
                    break
                continue
            a11, a22 = float(J1 @ J1), float(J2 @ J2)
            a12 = float(J1 @ J2) + float((_N(xi, eta) @ offsets) @ c_mix)
            accepted = False
            for _try in range(40):
                if fix_xi:
                    dxi, deta = 0.0, b2 / (a22 + mu * a22 + 1e-300)
                elif fix_eta:
                    dxi, deta = b1 / (a11 + mu * a11 + 1e-300), 0.0
                else:
                    m11, m22 = a11 * (1.0 + mu), a22 * (1.0 + mu)
                    det = m11 * m22 - a12 * a12
                    if not np.isfinite(det) or det <= 0.0:
                        mu = max(10.0 * mu, 1e-3)
                        continue
                    dxi = (m22 * b1 - a12 * b2) / det
                    deta = (-a12 * b1 + m11 * b2) / det
                xin = min(1.0, max(-1.0, xi - dxi))
                etan = min(1.0, max(-1.0, eta - deta))
                rr = _N(xin, etan) @ offsets
                d2n = float(rr @ rr)
                if d2n < best:
                    xi, eta, best, accepted = xin, etan, d2n, True
                    mu = mu / 10.0 if mu > 1e-12 else 0.0
                    break
                mu = max(10.0 * mu, 1e-3)
            if not accepted:
                lam, v, tr = cp_free_hessian_min(fit_points, fit_query, xi, eta, fix_xi, fix_eta)
                if lam >= -1e-10 * tr:
                    break
                xi, eta, best, moved = _escape(xi, eta, best, v)
                if not moved:
                    break
        if _strict_convex:
            xi, eta = map(float, _quad_stationarity_polish(fit_points, fit_query, xi, eta))
        if _strict_convex or offsets is not Pt:
            rr = _N(xi, eta) @ Pt
            best = float(rr @ rr)
        return xi, eta, best

    _cells = None
    if start is not None:
        # (SELECT) a local finish from a given point (the accepted pair's
        # parametric coordinates): no global reseeding, so the iteration is
        # not sent to another basin by a grid seed; a local iteration can
        # still cross a basin boundary, which the caller's basin check
        # reports (fd_basin_switch). Only meaningful with certify=False.
        # (CUSTODY: the grid and the certificate cells are not built here.)
        xi0_, eta0_ = min(1.0, max(-1.0, float(start[0]))), min(1.0, max(-1.0, float(start[1])))
        r0_ = _N(xi0_, eta0_) @ Pt
        xi, eta, best = _lm(xi0_, eta0_, float(r0_ @ r0_))
    else:
        g = np.linspace(-1.0, 1.0, grid)
        XI, ETA = np.meshgrid(g, g, indexing="ij")
        Ng = 0.25 * np.stack(
            [
                (1 - XI) * (1 - ETA),
                (1 + XI) * (1 - ETA),
                (1 + XI) * (1 + ETA),
                (1 - XI) * (1 + ETA),
            ],
            axis=-1,
        )
        D = ((Ng @ Pt) ** 2).sum(-1)
        k = np.unravel_index(int(np.argmin(D)), D.shape)
        xi, eta, best = _lm(float(XI[k]), float(ETA[k]), float(D[k]))
        if certify:
            # Retain the existing grid-layout refusal before a shortcut can
            # succeed; only the unused 2D cell arrays are deferred.
            if g.size < 2:
                raise IndexError("grid needs at least two sample points")
    # ONE certificate tier: no other basin lies below the candidate by more
    # than rtol d2 + (1e-5 |J|)^2 in d2, i.e. in distance d - d_true
    # <= rtol d + (1e-5 |J|)^2 / d, a distance statement for every d
    # >= 1e-5 |J|. The floor must remain nonzero; it bounds the unresolved
    # stationary-point distance at small separation. In particular, tol
    # = rtol U + atol is what terminates the branch-and-bound, and with a
    # floor that vanishes with U (for example, min(|J|, sqrt U), or rtol
    # alone) the box holding the minimiser can never be discarded at U = 0,
    # a node exactly on the face, which a penalty formulation reaches at
    # every crossing: the evaluation would count as unverified. Why 1e-5
    # and not a 1e-7 threshold: the level count at a zero gap is set by the
    # floor (the box holding the minimiser is discarded once (|B| s)^2
    # falls below it, s its parametric size: 14 levels from the 17x17 seed
    # at 1e-5, 20-22 at 1e-7), and the isotropic 4-way split keeps about 4
    # x aspect boxes alive per level on a face of aspect ratio `aspect`
    # (the short direction adds nothing to d2 yet is split with the long
    # one). Slender faces can exhaust the finite box budget; no
    # aspect-ratio range is guaranteed to converge. An exhausted solve
    # returns unverified for the caller's admission decision. A lower point
    # found by the certificate is polished and certified again.
    _Jn = max(
        _norm3_fresh(0.25 * (-Pa[0] + Pa[1] + Pa[2] - Pa[3])),  # kernels.hpp's Jn:
        _norm3_fresh(0.25 * (-Pa[0] - Pa[1] + Pa[2] + Pa[3])),
    )  # norm3_fresh, never a BLAS reduction
    ok, n_total = False, 0
    _mb = _CP_CERT_MAX_BOXES if cert_max_boxes is None else int(cert_max_boxes)
    if not certify:
        # (GLOBAL) the caller proved d2 strictly convex on this face: the
        # LM iteration converges to the unique minimum; no subdivision
        # needed
        ok = True
    else:
        for _round in range(4):
            _J1, _J2, _b1, _b2, g1, g2, best, scale = _grad(xi, eta, Pt, Pa)
            atol = (_CP_CERT_FLOOR_REL * _Jn) ** 2
            if math.hypot(g1, g2) <= 1e-6 * scale + 1e-300 and _cp_convex_support_certified(
                P, x, xi, eta, best, atol
            ):
                ok, U, xi_c, eta_c, n_b = True, best, xi, eta, 0
            else:
                if start is None and _cells is None:
                    # Preserve the same ordered sample cells, only on
                    # actual subdivision fallback. Closed value proofs
                    # never use them.
                    _ga, _gb = np.meshgrid(g[:-1], g[:-1], indexing="ij")
                    _gx, _gy = np.meshgrid(g[1:], g[1:], indexing="ij")
                    _cells = np.stack([_ga.ravel(), _gx.ravel(), _gb.ravel(), _gy.ravel()], axis=1)
                ok, U, xi_c, eta_c, n_b = _cp_certify_global(
                    P, x, best, xi, eta, rtol=_CP_CERT_RTOL, atol=atol, boxes0=_cells, max_boxes=_mb
                )
            n_total += n_b
            if xi_c != xi or eta_c != eta:
                xi, eta, best = _lm(xi_c, eta_c, U)
                ok = False  # The polished incumbent needs its own certificate.
                continue
            break
    _CP_STATS["cert_boxes_max"] = max(_CP_STATS["cert_boxes_max"], n_total)
    if not ok:
        _CP_STATS["cert_fail"] += 1
    _J1, _J2, _b1, _b2, g1, g2, best, scale = _grad(xi, eta, Pt, Pa)
    verified = ok and math.isfinite(best) and (math.hypot(g1, g2) <= 1e-6 * scale + 1e-300)
    return xi, eta, best, verified


def bilinear_quad_eval_3d(
    pts3_ord: npt.ArrayLike,
    x3: npt.ArrayLike,
    xi0: float = 0.0,
    eta0: float = 0.0,
    max_it: int = 10,
    d2_hint: float | None = None,
    local_only: bool = False,
) -> tuple[float, float, npt.NDArray[np.float64], npt.NDArray[np.float64], bool, str]:
    """Return the closest point on a bilinear quad in 3D by Gauss-Newton.

    Assumes pts3_ord are ordered CCW and correspond to reference square
    nodes:
      (xi,eta)=(-1,-1),(+1,-1),(+1,+1),(-1,+1)

    Returns (xi, eta, xq, n_q, converged, outcome)
      outcome:  one of 'convex' (proven convex face,
        unique minimum), 'certified' (subdivision certificate), 'pruned'
        (cannot win against the caller's hint: the caller treats the
        candidate as absent), 'unverified' (certificate budget exhausted or
        polish failed: counted as unverified), 'local' / 'basin_switch'
        (derivative probes).
      converged:  True when the free Gauss-Newton
        converged, when it reached a projected fixed point at the +-1.5
        clip (exterior foot: the caller's edge fallback is exact there), or
        when the bounded robust fallback verified its result; False only
        for an unverified robust result (counted and reported).
      xq: rounded world-space view of the point; residuals are query-local
      n_q: unit normal from cross(dx/dxi, dx/deta) at (xi,eta)
    """
    X = np.asarray(pts3_ord, dtype=float)
    x = np.asarray(x3, dtype=float)
    Pt, Pa = X - x, X - X[0]
    xi = float(xi0)
    eta = float(eta0)

    def _shape(xi_: float, eta_: float) -> tuple[npt.NDArray[np.float64], ...]:
        N = 0.25 * np.array(
            [
                (1 - xi_) * (1 - eta_),
                (1 + xi_) * (1 - eta_),
                (1 + xi_) * (1 + eta_),
                (1 - xi_) * (1 + eta_),
            ],
            dtype=float,
        )
        dN_dxi = 0.25 * np.array(
            [
                -(1 - eta_),
                +(1 - eta_),
                +(1 + eta_),
                -(1 + eta_),
            ],
            dtype=float,
        )
        dN_deta = 0.25 * np.array(
            [
                -(1 - xi_),
                -(1 + xi_),
                +(1 + xi_),
                +(1 - xi_),
            ],
            dtype=float,
        )
        return N, dN_dxi, dN_deta

    converged = False
    _singular = False
    _last_move2 = np.inf
    for _ in range(max_it):
        N, dN_dxi, dN_deta = _shape(xi, eta)
        xq = (N[:, None] * Pt).sum(axis=0)
        r = xq
        dx_dxi = (dN_dxi[:, None] * Pa).sum(axis=0)
        dx_deta = (dN_deta[:, None] * Pa).sum(axis=0)

        # Gauss-Newton step: solve (J^T J) d = J^T r
        a11 = float(np.dot(dx_dxi, dx_dxi))
        a12 = float(np.dot(dx_dxi, dx_deta))
        a22 = float(np.dot(dx_deta, dx_deta))
        b1 = float(np.dot(dx_dxi, r))
        b2 = float(np.dot(dx_deta, r))
        detA = a11 * a22 - a12 * a12
        if not np.isfinite(detA) or detA <= _GN_SINGULAR_REL * (
            a11 * a22
        ):  # (GUARDS) sin^2 theta <= 1e-12
            _singular = True
            break

        dxi = (a22 * b1 - a12 * b2) / detA
        deta = (-a12 * b1 + a11 * b2) / detA
        _xi_prev, _eta_prev = xi, eta
        xi -= float(dxi)
        eta -= float(deta)
        xi = float(np.clip(xi, -1.5, 1.5))
        eta = float(np.clip(eta, -1.5, 1.5))
        _last_move2 = (xi - _xi_prev) ** 2 + (eta - _eta_prev) ** 2
        if (dxi * dxi + deta * deta) < 1e-20:
            converged = True
            break
        if _last_move2 < 1e-20:
            break  # (CLOSEST-POINT) projected fixed point: classified below

    # Final surface evaluation FIRST, at the final (xi, eta): the residual
    # and tangents used below belong to the returned point (the previous
    # screening used the pre-update iterate).
    N, dN_dxi, dN_deta = _shape(xi, eta)
    xq = (N[:, None] * Pt).sum(axis=0)
    dx_dxi = (dN_dxi[:, None] * Pa).sum(axis=0)
    dx_deta = (dN_deta[:, None] * Pa).sum(axis=0)
    _CP_STATS["evals"] += 1
    # The contract: EVERY returned point is certified as the global closest
    # point on its face, or counted unverified. Complete-search callers
    # refuse on an unverified evaluation; this primitive alone does not
    # admit contact.
    # (a) d2 provably strictly convex on the face (cp_convex_on_patch): a
    # unique minimum. A converged interior iterate is it; an iterate
    # that left the box (stuck at the clip) means the unique constrained
    # minimum is on the boundary, which the caller's edge fallback
    # computes exactly; a truncated iteration is finished by the LM
    # polish alone (no subdivision).
    # (b) not provably convex: the subdivision certificate, unless the
    # caller's hint (the current best of a competing candidate) and the
    # whole-patch lower bound prove this face cannot win (pruned).
    outcome = "convex"
    if local_only:
        # a derivative probe of an accepted pair: the stability operator's
        # finite differences measure a tangent inside the pair's basin, so
        # the probe starts from the accepted (xi, eta) and finishes locally
        # (LM polish, no certificate, no convexity claim). A result more
        # than 0.5 away in either parametric coordinate has left the basin
        # and is reported as 'basin_switch'. The finite-difference stencil
        # independently tests that displacement in parameter space when
        # classifying a branch crossing.
        _CP_STATS["local_probe"] += 1
        if not converged:
            _xr, _er, _d2r, _ver = quad_closest_robust(
                X, x, certify=False, start=(xi0, eta0), convex_proven=False
            )
            xi = 1.5 * math.copysign(1.0, _xr) if abs(_xr) >= 1.0 else float(_xr)
            eta = 1.5 * math.copysign(1.0, _er) if abs(_er) >= 1.0 else float(_er)
            converged = bool(_ver)
        if abs(xi - xi0) > 0.5 or abs(eta - eta0) > 0.5:
            _CP_STATS["fd_basin_switch"] += 1
            outcome = "basin_switch"
        else:
            outcome = "local"
        N, dN_dxi, dN_deta = _shape(xi, eta)
        xq = (N[:, None] * Pt).sum(axis=0)
        dx_dxi = (dN_dxi[:, None] * Pa).sum(axis=0)
        dx_deta = (dN_deta[:, None] * Pa).sum(axis=0)
        n = _quad_unit_normal(dx_dxi, dx_deta)
        return xi, eta, x + xq, n, converged, outcome
    _convex = cp_convex_on_patch(X, x)
    if _convex:
        _CP_STATS["convex"] += 1
        if not converged and (not _singular) and _last_move2 < 1e-20:
            _CP_STATS["stuck"] += 1
            converged = True
        elif not converged:
            _CP_STATS["robust"] += 1
            _xr, _er, _d2r, _ver = quad_closest_robust(X, x, certify=False, convex_proven=False)
            xi = 1.5 * math.copysign(1.0, _xr) if abs(_xr) >= 1.0 else float(_xr)
            eta = 1.5 * math.copysign(1.0, _er) if abs(_er) >= 1.0 else float(_er)
            converged = bool(_ver)
    else:
        _CP_STATS["nonconvex"] += 1
        _r0 = xq
        _d2_gn = float(np.dot(_r0, _r0))
        _pruned = False
        if d2_hint is not None and np.isfinite(d2_hint) and _d2_gn > float(d2_hint):
            # strictly worse than the competitor: a candidate EQUAL to the
            # hint may be the node's own minimum lane and must be
            # certified, not pruned
            _lo = cp_patch_lower_bound(X[None], x)
            if float(_lo[0]) >= float(d2_hint) * (1.0 - _CP_CERT_RTOL):
                _pruned = True  # cannot beat the competitor / enter the force band
        if _pruned:
            # (SELECT) an explicit outcome: the caller must treat the
            # candidate as absent (the wrapper returns an infinite
            # distance); the local iterate is NOT a certified point and is
            # not returned
            _CP_STATS["pruned"] += 1
            outcome = "pruned"
        else:
            _CP_STATS["robust"] += 1
            _xr, _er, _d2r, _ver = quad_closest_robust(X, x, convex_proven=False)
            if _d2r > 0.0 and _d2_gn > _d2r:
                _CP_STATS["gain_max"] = max(_CP_STATS["gain_max"], (_d2_gn - _d2r) / _d2r)
            if _ver:
                _CP_STATS["certified"] += 1
                outcome = "certified"
            else:
                _CP_STATS["unverified"] += 1
                outcome = "unverified"
            xi = 1.5 * math.copysign(1.0, _xr) if abs(_xr) >= 1.0 else float(_xr)
            eta = 1.5 * math.copysign(1.0, _er) if abs(_er) >= 1.0 else float(_er)
            converged = bool(_ver)
    if _convex and converged:
        xi, eta = map(float, _quad_stationarity_polish(X, x, xi, eta))
        # Strict convexity establishes uniqueness, not the error of a
        # finite Newton iterate. Certify the actual feasible interior/edge
        # proposal.
        if abs(xi) <= 1.0 and abs(eta) <= 1.0:
            cu, cv = xi, eta
            residual = _shape(cu, cv)[0] @ Pt
        else:
            _, edge_weights = _contact_closest_on_edges_3d(X, x)
            cu, cv = cp_edge_param(edge_weights)
            residual = material_residual(X, edge_weights, x)
        value = float(residual @ residual)
        Jn = max(
            _norm3_fresh(0.25 * (-Pa[0] + Pa[1] + Pa[2] - Pa[3])),
            _norm3_fresh(0.25 * (-Pa[0] - Pa[1] + Pa[2] + Pa[3])),
        )
        atol = (_CP_CERT_FLOOR_REL * Jn) ** 2
        if not _cp_distance_tier_certified(X, x, cu, cv, value, atol):
            _CP_STATS["robust"] += 1
            xr, er, _, verified = quad_closest_robust(X, x, certify=True, convex_proven=True)
            xi = 1.5 * math.copysign(1.0, xr) if abs(xr) >= 1.0 else float(xr)
            eta = 1.5 * math.copysign(1.0, er) if abs(er) >= 1.0 else float(er)
            converged = bool(verified)
            if converged:
                _CP_STATS["certified"] += 1
                outcome = "certified"
    if not converged and _convex:
        _CP_STATS["unverified"] += 1
        outcome = "unverified"
    # surface evaluation at the (possibly moved) point
    N, dN_dxi, dN_deta = _shape(xi, eta)
    xq = (N[:, None] * Pt).sum(axis=0)
    dx_dxi = (dN_dxi[:, None] * Pa).sum(axis=0)
    dx_deta = (dN_deta[:, None] * Pa).sum(axis=0)
    n = _quad_unit_normal(dx_dxi, dx_deta)
    return xi, eta, x + xq, n, converged, outcome


def _contact_segment_projection(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], x: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], float, float]:
    """Project on an unoriented segment with one anchored arithmetic order.

    Coordinates order the arithmetic only; physical feature identity still
    belongs to vertex IDs. Return weights in the caller's endpoint order,
    swapping the two canonical weights without a second complementation.
    """
    a, b, x = (np.asarray(v, dtype=float) for v in (a, b, x))
    if any(v.shape != (3,) or not np.all(np.isfinite(v)) for v in (a, b, x)):
        raise ValueError("segment projection requires finite 3-vectors")
    reverse = tuple(b) < tuple(a)
    if reverse:
        a, b = b, a
    ab = b - a

    # Same scalar order as the native fresh-vector dot, independent of
    # NumPy row alignment. An absolute-coordinate midpoint loses endpoint
    # weights when a short representable edge lies far from the coordinate
    # origin.
    def dot(u: npt.NDArray[np.float64], v: npt.NDArray[np.float64]) -> float:
        return ((0.0 + float(u[0]) * float(v[0])) + float(u[2]) * float(v[2])) + float(
            u[1]
        ) * float(v[1])

    denom = dot(ab, ab)
    if not math.isfinite(denom):
        raise ValueError("nonfinite segment projection denominator")
    if denom <= 0.0:
        t, q = 0.0, a.copy()
    else:
        numerator = dot(x - a, ab)
        if not math.isfinite(numerator):
            raise ValueError("nonfinite segment projection numerator")
        t = float(np.clip(numerator / denom, 0.0, 1.0))
        q = (
            a.copy()
            if t == 0.0
            else b.copy()
            if t == 1.0
            else np.array([float(a[d]) + t * float(ab[d]) for d in range(3)])
        )
    first, second = 1.0 - t, t
    return q, (second if reverse else first), (first if reverse else second)


def _canonical_boundary_projection(
    pts: npt.NDArray[np.float64], x: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...] | None:
    """Normalize only exact vertex/adjacent-edge support; never snap lanes.

    In particular a local finite-difference solve with any positive third
    weight remains on its independently solved facet-interior branch.
    """
    active = np.flatnonzero(np.asarray(weights) > 0.0)
    count = len(weights)
    if len(active) == 1:
        out = np.zeros(count)
        out[active[0]] = 1.0
        return np.array(pts[active[0]], copy=True), out
    if len(active) != 2 or not (
        (int(active[0]) + 1) % count == active[1] or (int(active[1]) + 1) % count == active[0]
    ):
        return None
    i, j = map(int, active)
    point, first, second = _contact_segment_projection(pts[i], pts[j], x)
    out = np.zeros(count)
    out[i], out[j] = first, second
    return point, out


def _contact_closest_on_edges_3d(
    pts3_ord: npt.ArrayLike, x3: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], ...]:
    """Closest point on polygon edges in 3D.

    Returns (x_edge, weights). weights are linear along the closest edge
    (only two non-zeros).
    """
    P = np.asarray(pts3_ord, dtype=float)
    x = np.asarray(x3, dtype=float)
    m = int(P.shape[0])
    best_d2 = float("inf")
    best_i = 0
    best_weights = (1.0, 0.0)
    best_q = P[0].copy()
    for i in range(m):
        j = (i + 1) % m
        q, first, second = _contact_segment_projection(P[i], P[j], x)
        residual = first * (P[i] - x) + second * (P[j] - x)
        d2 = float(np.dot(residual, residual))
        if d2 < best_d2:
            best_d2 = d2
            best_i = i
            best_weights = first, second
            best_q = q

    w = np.zeros(m, dtype=float)
    w[best_i], w[(best_i + 1) % m] = best_weights
    return best_q, w


def quad_orientation_flip(
    points: npt.ArrayLike, normal: npt.NDArray[np.float64]
) -> np.bool_ | npt.NDArray[np.bool_]:
    """One orientation for an ordered patch, never a query-dependent flip.

    The centre normal fixes the orientation relative to the supplied
    outward representative. A regular warped patch may turn beyond its
    hemisphere. Also accepts (...,4,3) batches with matching (...,3)
    normals.
    """
    p = np.asarray(points)
    a = 0.25 * ((p[..., 1, :] - p[..., 0, :]) + (p[..., 2, :] - p[..., 3, :]))
    b = 0.25 * ((p[..., 3, :] - p[..., 0, :]) + (p[..., 2, :] - p[..., 1, :]))
    n = np.cross(a, b)
    flipped: np.bool_ | npt.NDArray[np.bool_] = (
        n[..., 0] * normal[..., 0] + n[..., 1] * normal[..., 1]
    ) + n[..., 2] * normal[..., 2] < 0.0
    return flipped


_Interval = tuple[float, float]


def _tri_iadd(a: _Interval, b: _Interval) -> _Interval:
    if a == (0.0, 0.0):
        return b
    if b == (0.0, 0.0):
        return a
    return math.nextafter(a[0] + b[0], -math.inf), math.nextafter(a[1] + b[1], math.inf)


def _tri_isub(a: _Interval, b: _Interval) -> _Interval:
    if b == (0.0, 0.0):
        return a
    if a == (0.0, 0.0):
        return -b[1], -b[0]
    return math.nextafter(a[0] - b[1], -math.inf), math.nextafter(a[1] - b[0], math.inf)


def _tri_imul(a: _Interval, b: _Interval) -> _Interval:
    if a == (0.0, 0.0) or b == (0.0, 0.0):
        return 0.0, 0.0
    products = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return math.nextafter(min(products), -math.inf), math.nextafter(max(products), math.inf)


def _tri_idiv(a: _Interval, b: _Interval) -> _Interval:
    if b[0] <= 0.0:
        raise ValueError("triangle interval divisor must be positive")
    if a == (0.0, 0.0):
        return 0.0, 0.0
    values = (a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1])
    return math.nextafter(min(values), -math.inf), math.nextafter(max(values), math.inf)


def _tri_isquare(a: _Interval) -> _Interval:
    if a == (0.0, 0.0):
        return 0.0, 0.0
    lo = 0.0 if a[0] <= 0.0 <= a[1] else min(a[0] * a[0], a[1] * a[1])
    return max(0.0, math.nextafter(lo, -math.inf)), math.nextafter(
        max(a[0] * a[0], a[1] * a[1]), math.inf
    )


def _tri_inorm2(vector: Sequence[_Interval]) -> _Interval:
    lo, hi = _tri_iadd(
        _tri_iadd(_tri_isquare(vector[0]), _tri_isquare(vector[1])), _tri_isquare(vector[2])
    )
    return max(lo, 0.0), hi


def _cp_support_arithmetic() -> bool:
    """Cold-path binary64 nearest rounding and gradual-underflow probes."""
    eps = float.fromhex("0x1p-53")
    normal = float.fromhex("0x1p-1022")
    tiny = float.fromhex("0x0.0000000000001p-1022")
    return (
        (1.0 + eps).hex() == "0x1.0000000000000p+0"
        and (-1.0 - eps).hex() == "-0x1.0000000000000p+0"
        and (1.0 + 3.0 * eps).hex() == "0x1.0000000000002p+0"
        and (normal * 0.5).hex() == "0x0.8000000000000p-1022"
        and (tiny * 2.0).hex() == "0x0.0000000000002p-1022"
    )


_CP_SUPPORT_TRANSFORM = ((1.0, -1.0, 1.0), (1.0, 0.0, -1.0), (1.0, 1.0, 1.0))


def _cp_support_opportunity(P: npt.NDArray[np.float64], x: npt.NDArray[np.float64]) -> bool:
    """Run a cheap opportunity screen; never a convexity/distance proof."""
    A, B, C, D = [], [], [], []
    for j in range(3):
        z0, z1, z2, z3 = [float(P[k][j]) - float(x[j]) for k in range(4)]
        A.append(0.25 * (((z0 + z1) + z2) + z3))
        B.append(0.25 * (((-z0 + z1) + z2) - z3))
        C.append(0.25 * (((-z0 - z1) + z2) + z3))
        D.append(0.25 * (((z0 - z1) + z2) - z3))

    def dot(a: list[float], b: list[float]) -> float:
        return ((0.0 + a[0] * b[0]) + a[1] * b[1]) + a[2] * b[2]

    a, b, d, p, q, g = dot(B, B), dot(C, C), dot(D, D), dot(B, D), dot(C, D), dot(B, C) + dot(A, D)
    c = (
        (a * b - g * g, 2.0 * b * p - 4.0 * g * q, b * d - 4.0 * q * q),
        (2.0 * a * q - 4.0 * g * p, -4.0 * (p * q + g * d), -6.0 * q * d),
        (a * d - 4.0 * p * p, -6.0 * p * d, -3.0 * d * d),
    )
    T = _CP_SUPPORT_TRANSFORM
    for i in range(3):
        for j in range(3):
            z = 0.0
            for k in range(3):
                for m in range(3):
                    z += T[i][k] * c[k][m] * T[j][m]
            if not math.isfinite(z) or z <= 0.0:
                return False
    return True


class _QuadInterval:
    """Checked adapter to the existing outward triangle arithmetic."""

    __slots__ = ("hi", "lo")

    def __init__(self, lo: float = 0.0, hi: float | None = None) -> None:
        self.lo, self.hi = float(lo), float(lo if hi is None else hi)
        if not (math.isfinite(self.lo) and math.isfinite(self.hi) and self.lo <= self.hi):
            raise ArithmeticError("indeterminate quad certificate interval")

    def _pair(self) -> _Interval:
        return self.lo, self.hi

    def __add__(self, other: "_QuadInterval") -> "_QuadInterval":
        return _QuadInterval(*_tri_iadd(self._pair(), other._pair()))

    def __neg__(self) -> "_QuadInterval":
        return _QuadInterval(-self.hi, -self.lo)

    def __sub__(self, other: "_QuadInterval") -> "_QuadInterval":
        return _QuadInterval(*_tri_isub(self._pair(), other._pair()))

    def __mul__(self, other: "_QuadInterval") -> "_QuadInterval":
        return _QuadInterval(*_tri_imul(self._pair(), other._pair()))

    def square(self) -> "_QuadInterval":
        return _QuadInterval(*_tri_isquare(self._pair()))


def _cp_convexity_certified(P: npt.NDArray[np.float64], x: npt.NDArray[np.float64]) -> bool:
    """Outward whole-box Sylvester proof for an inconclusive scalar screen.

    Diagonal minima use lower coefficient envelopes, including vanishing
    warp; four mixed-entry corners bound its absolute maximum. This proves
    convexity, not returned-point, gradient, force or impact accuracy.
    """
    if not _cp_support_arithmetic():
        return False
    Interval = _QuadInterval
    try:
        if not np.isfinite(P).all() or not np.isfinite(x).all():
            return False
        A, B, C, D = [], [], [], []
        for j in range(3):
            z = [Interval(float(P[k][j])) - Interval(float(x[j])) for k in range(4)]
            A.append(Interval(0.25) * (((z[0] + z[1]) + z[2]) + z[3]))
            B.append(Interval(0.25) * (((-z[0] + z[1]) + z[2]) - z[3]))
            C.append(Interval(0.25) * (((-z[0] - z[1]) + z[2]) + z[3]))
            D.append(Interval(0.25) * (((z[0] - z[1]) + z[2]) - z[3]))

        def valid(value: "_QuadInterval") -> bool:
            return math.isfinite(value.lo) and math.isfinite(value.hi) and value.lo <= value.hi

        def dot(a: "list[_QuadInterval]", b: "list[_QuadInterval]") -> "_QuadInterval":
            value = Interval()
            for aj, bj in zip(a, b):
                value = value + aj * bj
            return value

        def norm2(a: "list[_QuadInterval]") -> "_QuadInterval":
            value = Interval()
            for aj in a:
                value = value + aj.square()
            if not valid(value):
                raise ValueError("nonfinite squared-norm enclosure")
            return Interval(max(0.0, value.lo), value.hi)

        a, b, d = norm2(B), norm2(C), norm2(D)
        p, q, f = dot(B, D), dot(C, D), dot(B, C) + dot(A, D)
        if not all(valid(value) for value in (a, b, d, p, q, f)):
            return False

        def diagonal(aa: "_QuadInterval", pp: "_QuadInterval") -> float:
            magnitude = max(abs(pp.lo), abs(pp.hi))
            if d.lo > 0.0 and magnitude <= d.lo:
                quotient = Interval(*_tri_idiv((magnitude, magnitude), (d.lo, d.lo)))
                value = Interval(aa.lo) - Interval(magnitude) * quotient
            else:
                value = (Interval(aa.lo) - Interval(2.0) * Interval(magnitude)) + Interval(d.lo)
            return value.lo if valid(value) else -math.inf

        m1, m2 = diagonal(a, p), diagonal(b, q)
        if not (m1 > 0.0 and m2 > 0.0):
            return False
        mixed = 0.0
        for u in (-1.0, 1.0):
            for v in (-1.0, 1.0):
                value = ((f + Interval(2.0 * u) * p) + Interval(2.0 * v) * q) + Interval(
                    2.0 * u * v
                ) * d
                if not valid(value):
                    return False
                mixed = max(mixed, abs(value.lo), abs(value.hi))
        product, squared = Interval(m1) * Interval(m2), Interval(mixed).square()
        return valid(product) and valid(squared) and product.lo > squared.hi
    except (ArithmeticError, OverflowError, ValueError):
        return False


def _cp_convex_support_certified(
    P: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    u: float,
    v: float,
    reported: float,
    raw_atol: float,
) -> bool:
    """Certify a finished interior iterate without changing its output.

    A strict interval Bernstein determinant proves convexity; an outward
    first-order support bound proves the existing squared-distance target.
    Inconclusive arithmetic or curvature retains the subdivision fallback.
    """
    if not _cp_support_arithmetic():
        return False
    if not (
        math.isfinite(u)
        and math.isfinite(v)
        and abs(u) < 1.0
        and abs(v) < 1.0
        and math.isfinite(reported)
        and reported >= 0.0
        and math.isfinite(raw_atol)
        and raw_atol >= 0.0
    ):
        return False
    N = 0.25 * np.array(
        [(1.0 - u) * (1.0 - v), (1.0 + u) * (1.0 - v), (1.0 + u) * (1.0 + v), (1.0 - u) * (1.0 + v)]
    )
    total = (((0.0 + float(N[0])) + float(N[1])) + float(N[2])) + float(N[3])
    if not all(float(w) > 0.0 for w in N) or total != 1.0:
        return False
    if not _cp_support_opportunity(P, x):
        return False
    if not cp_projected_kkt(P, x, u, v):
        return False
    Interval = _QuadInterval
    try:

        def dot(a: "list[_QuadInterval]", b: "list[_QuadInterval]") -> "_QuadInterval":
            result = Interval()
            for aj, bj in zip(a, b):
                result = result + aj * bj
            return result

        def norm2(a: "list[_QuadInterval]") -> "_QuadInterval":
            result = Interval()
            for aj in a:
                result = result + aj.square()
            return result

        A, B, C, D = [], [], [], []
        for j in range(3):
            z = [Interval(P[k][j]) - Interval(x[j]) for k in range(4)]
            A.append(Interval(0.25) * (((z[0] + z[1]) + z[2]) + z[3]))
            B.append(Interval(0.25) * (((-z[0] + z[1]) + z[2]) - z[3]))
            C.append(Interval(0.25) * (((-z[0] - z[1]) + z[2]) + z[3]))
            D.append(Interval(0.25) * (((z[0] - z[1]) + z[2]) - z[3]))
        a, b, d = norm2(B), norm2(C), norm2(D)
        p, q, g = dot(B, D), dot(C, D), dot(B, C) + dot(A, D)
        c = [
            [
                a * b - g.square(),
                Interval(2.0) * b * p - Interval(4.0) * g * q,
                b * d - Interval(4.0) * q.square(),
            ],
            [
                Interval(2.0) * a * q - Interval(4.0) * g * p,
                -Interval(4.0) * (p * q + g * d),
                -Interval(6.0) * q * d,
            ],
            [
                a * d - Interval(4.0) * p.square(),
                -Interval(6.0) * p * d,
                -Interval(3.0) * d.square(),
            ],
        ]
        T = _CP_SUPPORT_TRANSFORM
        for i in range(3):
            for j in range(3):
                lower = Interval()
                for k in range(3):
                    for m in range(3):
                        lower = lower + Interval(T[i][k]) * c[k][m] * Interval(T[j][m])
                if lower.lo <= 0.0:
                    return False
        r = [
            ((A[j] + B[j] * Interval(u)) + C[j] * Interval(v)) + (D[j] * Interval(u)) * Interval(v)
            for j in range(3)
        ]
        J1 = [B[j] + D[j] * Interval(v) for j in range(3)]
        J2 = [C[j] + D[j] * Interval(u) for j in range(3)]
        f, gu, gv = norm2(r), Interval(2.0) * dot(J1, r), Interval(2.0) * dot(J2, r)

        def support(gradient: "_QuadInterval", t: float) -> "_QuadInterval":
            positive = Interval(max(0.0, gradient.hi)) * (Interval(t) + Interval(1.0))
            negative = Interval(max(0.0, -gradient.lo)) * (Interval(1.0) - Interval(t))
            return Interval(0.0, max(positive.hi, negative.hi))

        gap = support(gu, u) + support(gv, v)
        floor = Interval(_CP_CERT_FLOOR_REL).square() * Interval(max(a.lo, b.lo), max(a.hi, b.hi))
        tolerance = Interval(_CP_CERT_RTOL) * Interval(min(f.lo, reported)) + Interval(
            min(floor.lo, raw_atol)
        )
        distance_lower = math.nextafter(f.lo - gap.hi, -math.inf)
        error = max(
            math.nextafter(f.hi - distance_lower, math.inf),
            math.nextafter(reported - distance_lower, math.inf),
            math.nextafter(f.hi - reported, math.inf),
        )
        return math.isfinite(error) and 0.0 <= error <= tolerance.lo
    except (ArithmeticError, OverflowError, ValueError):
        return False


def _cp_distance_tier_certified(
    P: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    u: float,
    v: float,
    reported: float,
    raw_atol: float,
) -> bool:
    """Prove the retained distance tier at an interior/boundary proposal.

    No optimization runs here. A failed proof routes the lane to the
    existing certified solve. The convex-hull support is valid for every Q1
    patch, independently of its strict-convexity opportunity screen.
    """
    if _cp_convex_support_certified(P, x, u, v, reported, raw_atol):
        return True
    if (
        not _cp_support_arithmetic()
        or not all(map(math.isfinite, (u, v, reported, raw_atol)))
        or abs(u) > 1.0
        or abs(v) > 1.0
        or reported < 0.0
        or raw_atol < 0.0
    ):
        return False
    P, x = np.asarray(P, dtype=float), np.asarray(x, dtype=float)
    if P.shape != (4, 3) or x.shape != (3,) or not np.isfinite(P).all() or not np.isfinite(x).all():
        return False
    enclosure = _cp_feasible_value(P, x, u, v, reported)
    if enclosure is None:
        return False
    w = 0.25 * np.array(
        [(1 - u) * (1 - v), (1 + u) * (1 - v), (1 + u) * (1 + v), (1 - u) * (1 + v)]
    )
    z = w @ (P - x)
    if not np.isfinite(z).all():
        return False
    try:
        zi = [(float(a), float(a)) for a in z]
        norm = _tri_inorm2(zi)
        minimum = math.inf
        for point in P:
            dot = (0.0, 0.0)
            for j in range(3):
                original = _tri_isub((float(point[j]),) * 2, (float(x[j]),) * 2)
                dot = _tri_iadd(dot, _tri_imul(zi[j], original))
            minimum = min(minimum, dot[0])
        lower = max(
            0.0, _tri_isub(_tri_imul((2.0, 2.0), (minimum, minimum)), (norm[1], norm[1]))[0]
        )
        relative = max(
            0.0, math.nextafter(_CP_CERT_RTOL * max(0.0, min(reported, enclosure[0])), -math.inf)
        )
        tolerance = max(0.0, math.nextafter(relative + raw_atol, -math.inf))
        error = max(
            math.nextafter(enclosure[1] - reported, math.inf),
            math.nextafter(reported - enclosure[0], math.inf),
        )
        threshold = math.nextafter(max(reported, enclosure[1]) - tolerance, math.inf)
        return (
            all(map(math.isfinite, (lower, relative, tolerance, error, threshold)))
            and error <= tolerance
            and lower >= threshold
        )
    except (ArithmeticError, ValueError):
        return False


def _tri_dot(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    return (float(a[0]) * float(b[0]) + float(a[1]) * float(b[1])) + float(a[2]) * float(b[2])


def triangle_material_point(
    points: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the triangle's canonical anchored interpolation."""
    active = np.flatnonzero(np.asarray(weights) != 0.0)
    total = (float(weights[0]) + float(weights[1])) + float(weights[2])
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("triangle interpolation needs a positive finite weight sum")
    if len(active) == 1:
        return np.array(points[int(active[0])], copy=True)
    if len(active) == 2:
        a, b = map(int, active)
        if tuple(points[b]) < tuple(points[a]):
            a, b = b, a
        fraction = float(weights[b]) / total
        return np.array(
            [float(points[a, d]) + fraction * float(points[b, d] - points[a, d]) for d in range(3)]
        )
    return np.array(
        [
            float(points[0, d])
            + (
                (
                    float(weights[1]) * float(points[1, d] - points[0, d])
                    + float(weights[2]) * float(points[2, d] - points[0, d])
                )
                / total
            )
            for d in range(3)
        ]
    )


def _triangle_partition(weights: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return an exact real partition on the binary64 mantissa grid."""
    largest = int(np.argmax(weights))
    integers = [0, 0, 0]
    for i in range(3):
        if i != largest:
            integers[i] = math.ceil(float(weights[i]) * (1 << 52))
    integers[largest] = (1 << 52) - sum(integers)
    return np.array([v * (2.0**-52) for v in integers])


def _triangle_closest_certified(
    pts: npt.ArrayLike, x: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """Return the constant-work closest point on a closed triangle.

    Three canonical segments and an area-coordinate plane foot supply
    feasible candidates; no squared Gram solve. For ANY q, convexity gives
    min_T |v-x|^2 >= |q-x|^2 + 2 min_i (q-x).(v_i-q). Outward-rounded
    intervals bound that supporting-plane lower bound and a feasible
    barycentric upper bound. The published query-local stencil and rounded
    squared distance must both agree with those bounds to rtol*U + atol.
    The world point is a rounded view, never residual authority. Arithmetic
    is query-translated and power-of-two scaled. Exhausting the four
    candidates fails closed, never substitutes a centroid or silently
    treats an uncertified lane as absent. Degenerate triangles have their
    convex edge hull.
    """
    pts, x = np.asarray(pts, dtype=float), np.asarray(x, dtype=float)
    if (
        pts.shape != (3, 3)
        or x.shape != (3,)
        or not np.isfinite(pts).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("triangle closest point requires finite (3,3) corners and a (3,) query")
    shifted = pts - x
    if not np.isfinite(shifted).all():
        raise RuntimeError("CONTACT_CLOSEST_POINT_UNVERIFIED: triangle coordinate range")
    radius = float(np.max(np.abs(shifted)))
    if radius == 0.0:
        return np.array([1.0, 0.0, 0.0]), pts[0].copy(), 0.0
    scale = math.ldexp(1.0, math.frexp(radius)[1] - 1)
    Y = shifted / scale
    scale_i = (scale, scale)
    Yi = [
        [
            _tri_idiv(
                (math.nextafter(float(v), -math.inf), math.nextafter(float(v), math.inf))
                if v != 0.0
                else (0.0, 0.0),
                scale_i,
            )
            for v in row
        ]
        for row in shifted
    ]
    if not all(math.isfinite(endpoint) for row in Yi for value in row for endpoint in value):
        raise RuntimeError("CONTACT_CLOSEST_POINT_UNVERIFIED: triangle interval range")
    # Same collapsed-patch floor as the quads, enclosed from below rather
    # than enlarged by an arbitrary epsilon.
    ja = [_tri_imul((0.25, 0.25), _tri_isub(Yi[1][d], Yi[0][d])) for d in range(3)]
    jb = [
        _tri_imul(
            (0.25, 0.25), _tri_isub(_tri_isub(_tri_imul((2.0, 2.0), Yi[2][d]), Yi[0][d]), Yi[1][d])
        )
        for d in range(3)
    ]
    j2 = max(_tri_inorm2(ja)[0], _tri_inorm2(jb)[0])
    floor_i = _tri_imul(
        _tri_imul(
            (_CP_CERT_FLOOR_REL, _CP_CERT_FLOOR_REL), (_CP_CERT_FLOOR_REL, _CP_CERT_FLOOR_REL)
        ),
        (j2, j2),
    )
    candidates = []
    for i in range(3):
        j = (i + 1) % 3
        _, first, second = _contact_segment_projection(Y[i], Y[j], np.zeros(3))
        w = np.zeros(3)
        w[i], w[j] = first, second
        candidates.append(w)
    e0, e1 = Y[1] - Y[0], Y[2] - Y[0]
    normal = np.cross(e0, e1)
    length = math.sqrt(_tri_dot(normal, normal))
    if math.isfinite(length) and length > 0.0:
        normal /= length
        foot = _tri_dot(Y[0], normal) * normal
        t = foot - Y[0]
        drop = int(np.argmax(np.abs(normal)))
        i, j = ((1, 2), (0, 2), (0, 1))[drop]
        det = float(e0[i]) * float(e1[j]) - float(e0[j]) * float(e1[i])
        if math.isfinite(det) and det != 0.0:
            u = (float(t[i]) * float(e1[j]) - float(t[j]) * float(e1[i])) / det
            v = (float(e0[i]) * float(t[j]) - float(e0[j]) * float(t[i])) / det
            w = np.array([(1.0 - u) - v, u, v])
            if np.isfinite(w).all() and np.all(w >= 0.0):
                w /= (float(w[0]) + float(w[1])) + float(w[2])
                candidates.append(w)
    evaluated = []
    for raw in candidates:
        active = np.flatnonzero(raw > 0.0)
        canonical = None
        original_supported = len(active) == 1
        if len(active) == 2:
            ia, ib = map(int, active)
            if tuple(pts[ib]) < tuple(pts[ia]):
                ia, ib = ib, ia
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                edge, offset = pts[ib] - pts[ia], x - pts[ia]
                den, num = float(np.dot(edge, edge)), float(np.dot(offset, edge))
            original_supported = bool(
                np.isfinite(edge).all()
                and np.isfinite(offset).all()
                and math.isfinite(den)
                and math.isfinite(num)
                and (den > 0.0 or np.all(edge == 0.0))
            )
        if original_supported:
            canonical = _canonical_boundary_projection(pts, x, raw)
            if canonical is not None and not (
                np.isfinite(canonical[0]).all() and np.isfinite(canonical[1]).all()
            ):
                canonical = None
        w = _triangle_partition(raw) if canonical is None else canonical[1]
        world = triangle_material_point(pts, w) if canonical is None else canonical[0]
        residual = material_residual(pts, w, x)
        d2 = float(np.dot(residual, residual))
        evaluated.append((d2, w, residual / scale, world, residual))
    # A valid interior face foot retains its positive support on EXACT
    # computed-value ties; no tolerance equality or snapping is introduced.
    evaluated.sort(key=lambda row: (row[0], -int(np.all(row[1] > 0.0))))
    for d2, w, q, world, residual in evaluated:
        active = np.flatnonzero(w > 0.0)
        diff = -residual
        if not np.isfinite(world).all() or not math.isfinite(d2):
            continue
        qi = [(float(v), float(v)) for v in q]
        support = []
        for vertex in Yi:
            dot = (0.0, 0.0)
            for d in range(3):
                dot = _tri_iadd(dot, _tri_imul(qi[d], _tri_isub(vertex[d], qi[d])))
            support.append(dot[0])
        lower = max(
            0.0, _tri_iadd(_tri_inorm2(qi), _tri_imul((2.0, 2.0), (min(support), min(support))))[0]
        )
        wi = [(float(value), float(value)) for value in w]
        sum_i = _tri_iadd(_tri_iadd(wi[0], wi[1]), wi[2])
        feasible = [
            _tri_iadd(
                Yi[0][d],
                _tri_idiv(
                    _tri_iadd(
                        _tri_imul(wi[1], _tri_isub(Yi[1][d], Yi[0][d])),
                        _tri_imul(wi[2], _tri_isub(Yi[2][d], Yi[0][d])),
                    ),
                    sum_i,
                ),
            )
            for d in range(3)
        ]
        upper = _tri_inorm2(feasible)[1]
        out = [
            _tri_idiv(
                (math.nextafter(float(value), -math.inf), math.nextafter(float(value), math.inf))
                if value != 0.0
                else (0.0, 0.0),
                scale_i,
            )
            for value in diff
        ]
        output_i = _tri_inorm2(out)
        stored_i = _tri_idiv(_tri_idiv((d2, d2), scale_i), scale_i) if d2 != 0.0 else (0.0, 0.0)
        output_i = min(output_i[0], stored_i[0]), max(output_i[1], stored_i[1])
        tolerance = _tri_iadd(
            _tri_imul((_CP_CERT_RTOL, _CP_CERT_RTOL), (output_i[0], output_i[0])), floor_i
        )[0]
        over = _tri_isub((output_i[1], output_i[1]), (lower, lower))[1]
        under = _tri_isub((upper, upper), (output_i[0], output_i[0]))[1]
        feasible_gap = _tri_isub((upper, upper), (lower, lower))[1]
        map_error = (
            0.0
            if len(active) == 1
            else _tri_inorm2([_tri_isub((-out[d][1], -out[d][0]), feasible[d]) for d in range(3)])[
                1
            ]
        )
        if (
            over <= tolerance
            and under <= tolerance
            and feasible_gap <= tolerance
            and map_error <= floor_i[0]
        ):
            return w, world, d2
    _CP_STATS["unverified"] += 1
    raise RuntimeError("CONTACT_CLOSEST_POINT_UNVERIFIED: triangle closest-point certificate")


def material_residual(
    points: npt.ArrayLike, weights: npt.ArrayLike, query: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return the material-minus-query stencil in one reduction order."""
    points, weights, query = (
        np.asarray(points, dtype=float),
        np.asarray(weights, dtype=float),
        np.asarray(query, dtype=float),
    )
    active = np.flatnonzero(weights != 0.0)
    residual: npt.NDArray[np.float64]
    if len(active) == 1:
        residual = weights[active[0]] * (points[active[0]] - query)
    elif len(active) == 2:
        a, b = map(int, active)
        if tuple(points[b]) < tuple(points[a]):
            a, b = b, a
        residual = weights[a] * (points[a] - query) + weights[b] * (points[b] - query)
    else:
        residual = np.sum(weights[:, None] * (points - query), axis=0)
    return residual


def face_closest_eval(
    face_verts: Sequence[int] | npt.NDArray[np.int64],
    face_pts3: npt.ArrayLike,
    face_normal: npt.ArrayLike,
    x_point3: npt.ArrayLike,
    xi_eta0: npt.NDArray[np.float64] | tuple[float, ...] | None = None,
    assume_ordered: bool = True,
    d2_hint: float | None = None,
    local_only: bool = False,
) -> tuple[
    list[int | np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64] | None,
    float,
    float,
    float,
    tuple[float, ...] | None,
]:
    """Closest-point evaluation on a master face.

    Contract for quads: the returned point is certified (convex face:
    unique minimum, exterior verified by projected KKT; other faces:
    subdivision certificate) or the candidate is ABSENT: with `d2_hint`
    (the caller's current best or force band) a non-convex face that
    provably cannot beat it returns dist2 = inf, x_closest = None and zero
    weights, and no caller may select or track it. `local_only` is for
    derivative probes of an accepted pair: start from `xi_eta0` (the
    accepted parametric point), finish locally, no certificate, no
    convexity claim.

    Returns (ordered_verts, weights, n_use, x_closest, gap_signed,
    dip_dist, dist2, xi_eta)
      - gap_signed is computed with the face normal used for contact
      - dip_dist is the in-plane (tangential) distance to the closest point
      - dist2 uses the published material stencil in query-local
        coordinates; x_closest is its rounded world-space view, not a
        residual authority
      - xi_eta is only provided for quads (else None)
    """
    pts = np.asarray(face_pts3, dtype=float)
    nv_face = len(face_verts)
    if nv_face < 3:
        x = np.asarray(x_point3, dtype=float)
        return (
            list(face_verts),
            (np.ones(nv_face, dtype=float) / max(nv_face, 1)),
            np.array([0.0, 0.0, 1.0], dtype=float),
            x,
            0.0,
            0.0,
            0.0,
            None,
        )

    if not assume_ordered:
        n_tmp = plane_normal_pca(pts)
        t1, t2 = tangent_basis_from_normal(n_tmp)
        origin_tmp = pts.mean(axis=0)
        uv_tmp = project_uv(pts, origin_tmp, t1, t2)
        order = order_face_vertices(uv_tmp)
        pts = pts[order]
        verts_ord = [face_verts[int(i)] for i in order]
    else:
        verts_ord = list(face_verts)

    x = np.asarray(x_point3, dtype=float)
    # A COPY, never the caller's row view: OpenBLAS
    # sums a 3-vector dot in an order that depends on the address of its
    # second operand (16-byte aligned: (p0 + p2) + p1; 8-byte offset:
    # (p0 + p1) + p2). A fresh aligned array prevents face-index-dependent
    # grouping in the norm of a row of the (n, 3) normal array.
    n = np.array(face_normal, dtype=float)
    nn = float(np.linalg.norm(n))
    if (
        not np.isfinite(nn) or nn < 1e-20
    ):  # the caller's unit face normal: a zero/NaN guard, dimensionless
        n = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        n = n / nn

    if nv_face == 3:
        w, x_closest, dist2 = _triangle_closest_certified(pts, x)
        diff = -material_residual(pts, w, x)
        gap_signed = float(np.dot(diff, n))
        dip2 = max(dist2 - gap_signed * gap_signed, 0.0)
        return verts_ord, w, n, x_closest, gap_signed, float(math.sqrt(dip2)), dist2, None

    if nv_face == 4:
        if xi_eta0 is None:
            xi0, eta0 = 0.0, 0.0
        else:
            xi0, eta0 = float(xi_eta0[0]), float(xi_eta0[1])

        xi, eta, xq, n_q, _cv, outcome = bilinear_quad_eval_3d(
            pts, x, xi0=xi0, eta0=eta0, max_it=10, d2_hint=d2_hint, local_only=local_only
        )
        if outcome == "pruned":
            # a pruned candidate is ABSENT: no point, no weights, infinite
            # distance; no caller can select or track it
            return verts_ord, np.zeros(nv_face), n, None, 0.0, 0.0, float("inf"), (xi, eta)
        if not np.all(np.isfinite(n_q)):
            raise ValueError("quad normal cannot be certified in finite coordinate range")
        flip = quad_orientation_flip(pts, n)
        if flip:
            n_q = -n_q
        inside = (-1.0 <= xi <= 1.0) and (-1.0 <= eta <= 1.0)
        if (not inside) and outcome == "convex":
            # the exterior path of a convex face: the edge search gives the
            # boundary minimum; it is the constrained global minimum only
            # if the projected KKT conditions hold there. Verified
            # explicitly; on failure the bounded convex solve decides,
            # FAIL-CLOSED: its convergence and the KKT conditions at its
            # result are required, otherwise the evaluation is counted
            # unverified and the best point found is returned. The returned
            # coordinates are those of the selected point (edge or
            # interior), never the stuck iterate.
            _x_e, w_e = _contact_closest_on_edges_3d(pts, x)
            xi_e, eta_e = cp_edge_param(w_e)
            if cp_projected_kkt(pts, x, xi_e, eta_e):
                xi, eta = xi_e, eta_e
            else:
                _CP_STATS["kkt_fixed"] += 1
                xi, eta, _ok = cp_convex_exterior_repair(pts, x, xi_e, eta_e)
                if not _ok:
                    _CP_STATS["unverified"] += 1
                xq, n_q = cp_surface_point(pts, xi, eta)
                if flip:
                    n_q = -n_q
                inside = (-1.0 <= xi <= 1.0) and (-1.0 <= eta <= 1.0)
        if inside:
            N = 0.25 * np.array(
                [
                    (1 - xi) * (1 - eta),
                    (1 + xi) * (1 - eta),
                    (1 + xi) * (1 + eta),
                    (1 - xi) * (1 + eta),
                ],
                dtype=float,
            )
            N = np.maximum(N, 0.0)
            s = float(N.sum())
            if s > 1e-30:
                N /= s
            else:
                N[:] = 0.25
            boundary = _canonical_boundary_projection(pts, x, N)
            if boundary is not None:
                xq, N = boundary
                xi, eta = cp_edge_param(N)
                _, n_q = cp_surface_point(pts, xi, eta)
                if flip:
                    n_q = -n_q
            diff = -material_residual(pts, N, x)
            if boundary is None:
                xq = x - diff
            dist2 = float(np.dot(diff, diff))
            if not np.all(np.isfinite(n_q)):
                raise ValueError("quad normal cannot be certified in finite coordinate range")
            gap_signed = float(np.dot(diff, n_q))
            dip2 = max(dist2 - gap_signed * gap_signed, 0.0)
            return verts_ord, N, n_q, xq, gap_signed, float(math.sqrt(dip2)), dist2, (xi, eta)

        x_edge, w_edge = _contact_closest_on_edges_3d(pts, x)
        diff = -material_residual(pts, w_edge, x)
        dist2 = float(np.dot(diff, diff))
        # (CUSTODY) the parametric coordinates of the SELECTED edge point,
        # not of the exterior iterate: the tracker stores them and the
        # derivative probes start there
        xi_e, eta_e = cp_edge_param(w_edge)
        _, n_edge = cp_surface_point(pts, xi_e, eta_e)
        if flip:
            n_edge = -n_edge
        if not np.all(np.isfinite(n_edge)):
            raise ValueError("quad normal cannot be certified in finite coordinate range")
        gap_signed = float(np.dot(diff, n_edge))
        dip2 = max(dist2 - gap_signed * gap_signed, 0.0)
        return (
            verts_ord,
            w_edge,
            n_edge,
            x_edge,
            gap_signed,
            float(math.sqrt(dip2)),
            dist2,
            (xi_e, eta_e),
        )

    x_edge, w_edge = _contact_closest_on_edges_3d(pts, x)
    diff = x - x_edge
    dist2 = float(np.dot(diff, diff))
    gap_signed = float(np.dot(diff, n))
    dip2 = max(dist2 - gap_signed * gap_signed, 0.0)
    return verts_ord, w_edge, n, x_edge, gap_signed, float(math.sqrt(dip2)), dist2, None


@overload
def smooth_tangent_multiplier(kn: float, kt: float, mu: float, sliding: bool) -> float: ...


@overload
def smooth_tangent_multiplier(
    kn: npt.ArrayLike, kt: npt.ArrayLike, mu: float, sliding: npt.ArrayLike
) -> float | npt.NDArray[np.float64]: ...


def smooth_tangent_multiplier(
    kn: npt.ArrayLike, kt: npt.ArrayLike, mu: float, sliding: npt.ArrayLike
) -> float | npt.NDArray[np.float64]:
    """Return a conservative smooth-branch tangent per nodal stiffness [1].

    Sticking has orthogonal normal/tangential eigenvalues kn and kt. During
    Coulomb sliding, a normal-gap increment changes the vector force as
    kn*(n-mu*t_hat), whose norm is kn*sqrt(1+mu**2). Geometry,
    damping-normal, history and active-set derivatives are separate
    evidence channels.
    """
    _kn = np.asarray(kn, dtype=float)
    _slide = np.asarray(sliding, dtype=bool)
    _normal = _kn * np.where(_slide, np.hypot(1.0, float(mu)), 1.0)
    _bound: npt.NDArray[np.float64] | np.float64 = np.maximum(np.asarray(kt, dtype=float), _normal)
    if _bound.ndim == 0:
        return float(_bound)
    return _bound


_FD_STATS = {
    "central": 0,
    "one_sided": 0,
    "both_sided": 0,
}  # (FD-ENVELOPE) stencil branch statistics
_FD_MIN_AREA = 1e-30  # Shared admission boundary for reference and native wrappers.


def geometry_fd_rows(
    x_slave: npt.ArrayLike,
    verts: npt.ArrayLike,
    n_ref: npt.ArrayLike,
    A_eff_ref: float,
    force_ref: npt.ArrayLike,
    xieta_ref: tuple[float, ...] | None = None,
    closest_eval: Callable[..., Any] | None = None,
) -> npt.NDArray[np.float64] | None:
    """Sample CP/weight derivatives and apply the radial force chain rule.

    Only the closest-point map is differenced. Differencing the normalized
    force itself can cross its zero-distance singularity, or under-resolve
    the 1/d curvature at a shallow edge. Radial normalization and
    tangential projection are differentiated analytically at the accepted
    point instead. Penalty/slip magnitudes and the fixed reference area are
    held constant; their analytic oscillator bound is a separate channel.

    Use a central CP stencil on the accepted support/basin, one-sided when
    only one leg stays there, and a componentwise two-sided envelope when
    neither does. These are sampled geometry rows, not a rigorous global
    Lipschitz certificate across arbitrary active-set changes.
    """
    if closest_eval is None:
        closest_eval = face_closest_eval
    pts0 = np.asarray(verts, dtype=float)
    m = int(pts0.shape[0])
    if m < 3 or A_eff_ref <= _FD_MIN_AREA:
        return None
    # Perturb the local chart, not an absolute world coordinate whose ULP
    # may exceed the entire stencil. These probes are explicitly
    # local_only.
    query = np.asarray(x_slave, dtype=float)
    X0 = np.vstack([np.zeros(3), pts0 - query])
    n_ref = np.asarray(n_ref, dtype=float)
    force_ref = np.asarray(force_ref, dtype=float)
    fn_ref = float(np.dot(force_ref, n_ref))
    ft_ref = force_ref - fn_ref * n_ref

    anchor = (
        cp_surface_point(pts0, *xieta_ref)[1]
        if m == 4 and xieta_ref is not None
        else polygon_normal_newell(pts0)
    )
    # The native stencil uses a fresh 3-vector dot for this chart
    # orientation. Keep the force split above on the caller's original
    # layout semantics.
    reverse_orientation = float(np.dot(anchor, np.array(n_ref, copy=True))) < 0.0

    def local_geometry(X: npt.NDArray[np.float64]) -> tuple[Any, ...] | None:
        pts = X[1:]
        normal = _polygon_normal_newell_checked(pts)
        if normal is None:
            return None
        if reverse_orientation:
            normal = -normal
        try:
            _, w, n_use, _closest, _, _, d2, xe = closest_eval(
                list(range(m)),
                pts,
                normal,
                X[0],
                xi_eta0=xieta_ref,
                assume_ordered=True,
                local_only=True,
            )
        except Exception:
            return None
        w = np.asarray(w, dtype=float)
        direction = np.sum(w[:, None] * (pts - X[0]), axis=0)
        if (
            w.size != m
            or not np.all(np.isfinite(w))
            or not np.all(np.isfinite(n_use))
            or not np.isfinite(d2)
            or not np.all(np.isfinite(direction))
        ):
            return None
        branch = tuple(int(i) for i in np.nonzero(w > 1e-12)[0])
        if xieta_ref is not None and xe is not None:
            branch += (
                int(
                    abs(float(xe[0]) - float(xieta_ref[0])) > 0.5
                    or abs(float(xe[1]) - float(xieta_ref[1])) > 0.5
                ),
            )
        interior: bool | np.bool_ = m in (3, 4) and np.all(w > 0)
        if m == 4:
            interior = (
                interior
                and xe is not None
                and abs(xe[0]) < 1
                and abs(xe[1]) < 1
                and cp_projected_kkt(pts, X[0], *xe)
            )
        return direction, w, branch, np.asarray(n_use, dtype=float), interior

    h_face = max(float(np.linalg.norm(pts0[(j + 1) % m] - pts0[j])) for j in range(m))
    eps = np.cbrt(np.finfo(float).eps) * max(h_face, 1e-12)
    base = local_geometry(X0)
    if base is None:
        return None
    r0, w0, b0, normal0, interior = base
    distance = float(np.linalg.norm(r0))
    # At the fallback-normal threshold the radial derivative is undefined.
    if not np.isfinite(distance) or distance <= 1e-15:
        return None
    n = r0 / distance
    normal_sign = 1.0 if float(np.dot(normal0, n)) >= 0 else -1.0
    ft_dot = float(np.dot(ft_ref, n))
    fs = fn_ref * n + (ft_ref - ft_dot * n)

    def derivative(
        a: tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            tuple[int, ...],
            npt.NDArray[np.float64],
            bool,
        ],
        b: tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            tuple[int, ...],
            npt.NDArray[np.float64],
            bool,
        ],
        step: float,
    ) -> npt.NDArray[np.float64]:
        dr = (a[0] - b[0]) / step
        dw = (a[1] - b[1]) / step
        if interior and a[4] and b[4] and a[2] == b0 and b[2] == b0:
            # Inside a facet the CP residual is normal to the patch. Its
            # normal chart avoids amplifying CP interpolation roundoff by
            # 1/d. Use it only on the accepted support AND parameter basin.
            dn = normal_sign * ((a[3] - b[3]) / step)
        else:
            dn = (dr - float(np.dot(n, dr)) * n) / distance
        df = (fn_ref - ft_dot) * dn - float(np.dot(ft_ref, dn)) * n
        return np.vstack([df, -dw[:, None] * fs[None, :] - w0[:, None] * df[None, :]])

    rows = np.zeros((m + 1, 3))
    for q in range(m + 1):
        for c in range(3):
            xp, xm = X0.copy(), X0.copy()
            xp[q, c] += eps
            xm[q, c] -= eps
            plus, minus = local_geometry(xp), local_geometry(xm)
            if plus is None or minus is None:
                return None
            bp, bm = plus[2] == b0, minus[2] == b0
            if bp and bm:
                _FD_STATS["central"] += 1
                rows += np.abs(derivative(plus, minus, 2.0 * eps))
            elif bp:
                _FD_STATS["one_sided"] += 1
                rows += np.abs(derivative(plus, base, eps))
            elif bm:
                _FD_STATS["one_sided"] += 1
                rows += np.abs(derivative(base, minus, eps))
            else:
                _FD_STATS["both_sided"] += 1
                rows += np.maximum(
                    np.abs(derivative(plus, base, eps)), np.abs(derivative(base, minus, eps))
                )
    maxima: npt.NDArray[np.float64] = np.max(rows, axis=1)
    return maxima
