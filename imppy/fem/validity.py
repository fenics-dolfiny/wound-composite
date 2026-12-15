"""Whole-cell Jacobian and contact-face area checks from vertices.

These pure NumPy operations classify fixed-topology volume maps and face
regularity. CellAdmissibility and contact masking select their inputs and
handle the verdicts; this module performs no search, state commit or MPI.

Element certificate. For a Q1 hexahedron det J(xi, eta, zeta) is a tensor
polynomial of degree at most 2 in each variable, so its 27 values on the
{-1, 0, 1}^3 grid determine it exactly and convert to the 27 Bernstein
coefficients of the (2, 2, 2) tensor basis, which bound it on the cell:
coefficients above the rounding reserve certify det J > 0 everywhere. A
computed sample <= 0 is a nominal violation used to fail contact masking
closed; it is not an exact inversion proof. Material removal rechecks the
witness with exact arithmetic. Otherwise the cell is split (de Casteljau, 8
children) up to a depth, and an undecided element FAILS CLOSED. For a wedge
det J is affine over the triangle and quadratic in zeta (9 coefficients);
for a tetrahedron it is constant. The sign is taken relative to the
element's reference configuration, so a left-handed vertex order is not an
inversion.

Face certificate. For a bilinear quad the surface normal n(xi, eta) =
x_xi x x_eta = (B + D eta) x (C + D xi) is AFFINE in (xi, eta) (the xi eta
term is D x D = 0). A fixed unit separator whose corner projections exceed
eps*maxedge^2 certifies that area floor everywhere. The centre normal is
tried first; otherwise the closest point of the normal parallelogram to
zero supplies a candidate separator. Acceptance always verifies all four
projections, with coordinate/normal formation roundoff reserved. A regular
patch need not stay in the mean normal's hemisphere. The `folded`
counter denotes failure to certify the global area floor, not a volume
inversion. Nonfinite/degenerate corners or centres fail closed as zero.
Triangles have one normal.

The face-centroid test (loop normal against the owning element's current
centroid) is only a gross orientation cross-check. Positive Gauss-point
determinants and this test do not prove positivity throughout a Q1 cell;
the whole-cell polynomial checks supply that separate evidence.
"""

import math
from typing import Any

import numpy as np
import numpy.typing as npt

_HEX_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)
_G3 = np.array([-1.0, 0.0, 1.0])


def _hex_grad_N(xi: float, eta: float, zeta: float) -> npt.NDArray[np.float64]:
    """(8, 3) gradients of the trilinear shape functions at one point."""
    s = _HEX_CORNERS
    g = np.empty((8, 3))
    g[:, 0] = s[:, 0] * (1 + s[:, 1] * eta) * (1 + s[:, 2] * zeta)
    g[:, 1] = (1 + s[:, 0] * xi) * s[:, 1] * (1 + s[:, 2] * zeta)
    g[:, 2] = (1 + s[:, 0] * xi) * (1 + s[:, 1] * eta) * s[:, 2]
    return g / 8.0


# gradients at the 27 tensor points, cached: (27, 8, 3), point order (i, j,
# k) -> i*9 + j*3 + k
_HEX_G27 = np.array(
    [_hex_grad_N(_G3[i], _G3[j], _G3[k]) for i in range(3) for j in range(3) for k in range(3)]
)


def det3_cofactor(J: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return det of the trailing 3x3 by first-row cofactor expansion.

    Six products and five subtractions, no pivoting: its rounding error is
    at most ~30 eps times the product of the row norms.
    """
    a: npt.NDArray[np.float64] = np.asarray(J, dtype=float)
    return (
        a[..., 0, 0] * (a[..., 1, 1] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 1])
        - a[..., 0, 1] * (a[..., 1, 0] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 0])
        + a[..., 0, 2] * (a[..., 1, 0] * a[..., 2, 1] - a[..., 1, 1] * a[..., 2, 0])
    )


def _hex_jacobians(X: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return (n, 27, 3, 3) Jacobians on {-1, 0, 1}^3, UNSHIFTED."""
    return np.einsum("pak,nad->npkd", _HEX_G27, np.asarray(X, dtype=float))  # type: ignore[no-any-return]


def _hex_detJ_grid(X: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return det J at the 27 tensor points of X (n, 8, 3) as (n, 3, 3, 3).

    The determinant is the cofactor expansion (det3_cofactor), not NumPy's
    LU, as used by the certificates.
    """
    X = np.asarray(X, dtype=float)
    return det3_cofactor(_hex_jacobians(X)).reshape(X.shape[0], 3, 3, 3)


# THE ROUNDING RESERVE tau of a certificate's computed coefficients. The
# computed Bernstein coefficients b^ differ from the exact coefficients b
# of the float cell's det J / ref; a Classification 2 ("det J > 0 proven",
# contact's positive-but-compressed label) needs bmin^ > tau, every |b^
# - b| <= tau, so every exact coefficient is positive (Bernstein convex
# hull). The bound, term by term, all in the code's own arithmetic (EPS
# = 2u, u the unit roundoff; gamma_n = n u / (1 - n u); generous integer
# factors):
# - J entries: at the {-1, 0, 1} grid points the shape gradients are dyadic
# (0, +-1/8, +-1/4, +-1/2: the products are exact) with sum_a |G_a,k| = 1
# (hex; a wedge 2 for the xi / eta rows, 1 for zeta); the coordinates are
# UNSHIFTED, so an entry's error is <= gamma_7 M (wedge 2 gamma_5 M), M
# = max |X|: e = 7 EPS M (wedge 10 EPS M). A tet's rows are differences X_k
# - X_0, each rounded once: a row's error <= EPS s_k.
# - one sample from perturbed entries (det multilinear in the rows,
# Hadamard with 1-norms >= 2-norms, a row perturbation's norm <= 3e):
# Delta_1 = prod(s_k + 3e) - prod s_k = 3e (s0 s1 + s0 s2 + s1 s2) + 9e^2
# (s0 + s1 + s2) + 27e^3, s_k the computed rows' 1-norms; its cofactor
# evaluation (det3_cofactor): Delta_2 <= gamma_5 per|J| <= 6 EPS prod s_k
# (Higham 2002 s3.1). The wedge's and the tet's samples are numpy's LU
# determinant (det3_numpy): the cofactor value is their WITNESS, |d_np
# - det| <= |fl(d_np - d_cof)| (1 + EPS) + Delta_2, no LU / libm analysis.
# - hex Bernstein transforms (three axes, absolute row sums 3): 27 delta
# + 81 gamma_2 V <= 27 (delta + 6 EPS V), V = max |sample|; the division by
# ref: EPS B, B = max |b^|; every de Casteljau level (three axis splits,
# m01 / m12 one rounding, mm two): 6 u B, so 6 D EPS B for the D levels.
# The wedge: the samples scaled first, then ONE zeta transform (row sum 3):
# 3 delta / |ref| + 9 EPS V' (V' = max |scaled sample|); its polynomials
# subdivide along zeta ONLY, one split per level: 2 u B (charged 2 D EPS B,
# 2x). The tet: delta / |ref| + EPS |d|. (The hex's 6 u B per level is
# charged 6 D EPS B, 2x as well.)
# - B and V of the top level bound every descendant (the floating-point
# convex hull: endpoints copied exactly, a midpoint lies in [min, max] of
# its two operands under monotone rounding).
# - x 2 covers the evaluation of tau itself (non-negative terms, each with
# relative error O(10 u)). The bound assumes no underflow: a cell whose
# largest row-norm product p = max (s0 s1) s2 is below DBL_MIN / EPS^2
# (products near the subnormal range, ~1e-276 in model units^3) or whose
# |ref| is below DBL_MIN / EPS gets tau = +inf: no verdict 2 (fail closed).
# Non-finite input makes tau NaN: no positive proof. Both positive labels
# now require bmin > tau; label 1 retains the nominal ratio band too, bmin
# > max(min_ratio,tau). Exceptional zero/subnormal/nonfinite normalized
# reserves become +inf. Reusing a positive proof requires the snapshot's
# reserved coefficient margin and an outward bound on ORIGINAL new
# geometry, never an invariant future tau.
_EPS = np.finfo(float).eps


def _sample_reserve(
    J: npt.NDArray[np.float64],
    e3: npt.NDArray[np.float64],
    witness: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Return Delta_1 + Delta_2 (+ the LU witness) per sample."""
    a: npt.NDArray[np.float64] = np.abs(J)
    s = (a[..., 0] + a[..., 1]) + a[..., 2]
    s0, s1, s2 = s[..., 0], s[..., 1], s[..., 2]
    ee = e3 * e3
    d = ((e3 * ((s0 * s1 + s0 * s2) + s1 * s2) + ee * ((s0 + s1) + s2)) + ee * e3) + (
        6.0 * _EPS
    ) * ((s0 * s1) * s2)
    return d if witness is None else d + witness


def _max_abs(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    a = np.abs(a)
    return np.max(a.reshape(a.shape[0], -1), axis=1)  # type: ignore[no-any-return]


_TINY_PRODUCT = np.finfo(float).tiny / (_EPS * _EPS)  # below: the products near the subnormal range
_TINY_SCALE = np.finfo(float).tiny / _EPS


def _underflow_guard(
    tau: npt.NDArray[np.float64], J: npt.NDArray[np.float64], scale: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return tau, set to +inf where the no-underflow premise fails."""
    a = np.abs(J)
    s = (a[..., 0] + a[..., 1]) + a[..., 2]
    p = np.max(((s[..., 0] * s[..., 1]) * s[..., 2]).reshape(len(tau), -1), axis=1)
    return np.where((p >= _TINY_PRODUCT) & (np.abs(scale) >= _TINY_SCALE), tau, np.inf)


def _positive_reserve(tau: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return tau, or +inf outside normal range (no positive proof)."""
    return np.where(np.isfinite(tau) & (tau >= np.finfo(float).tiny), tau, np.inf)


def _quad_to_bernstein_axis(v: npt.NDArray[np.float64], axis: int) -> npt.NDArray[np.float64]:
    """Map values at {-1, 0, 1} along `axis` to Bernstein coefficients."""
    v = np.moveaxis(v, axis, -1)
    b = np.empty_like(v)
    b[..., 0] = v[..., 0]
    b[..., 2] = v[..., 2]
    b[..., 1] = 2.0 * v[..., 1] - 0.5 * (v[..., 0] + v[..., 2])
    return np.moveaxis(b, -1, axis)


def _hex_detJ_bernstein(X: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return (n, 3, 3, 3) Bernstein coefficients of det J."""
    v = _hex_detJ_grid(X)
    for ax in (1, 2, 3):
        v = _quad_to_bernstein_axis(v, ax)
    return v


def _bernstein_split_axis(
    b: npt.NDArray[np.float64], axis: int, half: int
) -> npt.NDArray[np.float64]:
    """Split degree-2 Bernstein coefficients on `axis` (de Casteljau)."""
    b = np.moveaxis(b, axis, -1)
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    m01 = 0.5 * (b0 + b1)
    m12 = 0.5 * (b1 + b2)
    mm = 0.5 * (m01 + m12)
    out = np.empty_like(b)
    if half == 0:
        out[..., 0], out[..., 1], out[..., 2] = b0, m01, mm
    else:
        out[..., 0], out[..., 1], out[..., 2] = mm, m12, b2
    return np.moveaxis(out, -1, axis)


# Contact-owner validity labels: a Jacobian ratio det J / det J_ref at or
# below this value is labelled DEGENERATE (2) -- certified positive but
# highly compressed. Both labels 1 and 2 are admissible for contact. This
# value separates reporting labels and reuse margins; it is not a universal
# finite-element constant.
CONTACT_JACOBIAN_RATIO_MIN = 1e-3
EPS_J = CONTACT_JACOBIAN_RATIO_MIN  # short alias used by the certificates


def _certify_positive(
    b: npt.NDArray[np.float64],
    max_depth: int,
    min_ratio: float = EPS_J,
    reserve: float | npt.NDArray[np.float64] = 0.0,
    strict_positive: bool = False,
) -> npt.NDArray[np.int64]:
    """Classify triquadratic Bernstein polynomials b of shape (n, 3, 3, 3).

    Return one integer per cell: -1 for a sampled nonpositive corner value
    (not an exact inversion proof); 2 for proven positivity with a sampled
    value at or below min_ratio; 1 for a positive proof with samples above
    min_ratio; 0 when unresolved. The ratio-band labels use computed
    samples and coefficients, including subdivision corners.

    reserve is the nonnegative coefficient-rounding bound tau, scalar or
    (n,). Every positive proof requires coefficients above tau. With
    strict_positive=False, the coefficient bound is max(min_ratio, tau);
    True uses tau alone. Corner comparisons still use min_ratio. These
    separate comparisons prove positivity, not generally an exact margin
    above min_ratio; cell_validity includes that margin in its polynomial.
    A zero min_ratio excludes label 2. Unresolved cells subdivide up to
    max_depth. Callers supply the formation/subdivision error reserve;
    nonfinite coefficients cannot produce a positive proof.
    """
    n = b.shape[0]
    out = np.zeros(n, dtype=np.int64)
    corners = b[:, ::2, ::2, ::2].reshape(n, -1)
    cmin = np.min(corners, axis=1)
    bmin = np.min(b.reshape(n, -1), axis=1)
    reserve = np.broadcast_to(np.asarray(reserve, dtype=float), (n,))
    out[cmin <= 0.0] = -1
    finite_positive = np.all(np.isfinite(b), axis=(1, 2, 3))
    out[(out == 0) & (cmin <= min_ratio) & (bmin > reserve) & finite_positive] = 2
    # Whole-cell margins use min_ratio=0; contact also keeps its nominal
    # band.
    positive_bound = reserve if strict_positive else np.maximum(min_ratio, reserve)
    out[(out == 0) & (cmin > min_ratio) & (bmin > positive_bound) & finite_positive] = 1
    # If every nominal coefficient is positive but a persistent corner
    # cannot clear the reserve, no descendant can complete a positive proof
    # and no nominal negative witness exists. Avoid an empty full-depth
    # tree.
    todo_mask = (out == 0) & finite_positive
    todo_mask &= ~((bmin > 0.0) & (cmin <= reserve))
    todo = np.where(todo_mask)[0]
    if todo.size == 0 or max_depth <= 0:
        return out
    # subdivide the undecided ones: 8 children each, recurse on the
    # coefficient blocks
    sub, sub_reserve = b[todo], reserve[todo]
    classification = np.zeros(
        todo.size, dtype=np.int64
    )  # -1 if any child proves a non-positive sample
    any_deg = np.zeros(todo.size, dtype=bool)
    all_ok = np.ones(todo.size, dtype=bool)
    for hx in (0, 1):
        bx = _bernstein_split_axis(sub, 1, hx)
        for hy in (0, 1):
            bxy = _bernstein_split_axis(bx, 2, hy)
            for hz in (0, 1):
                child = _bernstein_split_axis(bxy, 3, hz)
                r = _certify_positive(child, max_depth - 1, min_ratio, sub_reserve, strict_positive)
                classification[r == -1] = -1
                any_deg |= r == 2
                all_ok &= (r == 1) | (r == 2)
    res = np.where(classification == -1, -1, np.where(all_ok, np.where(any_deg, 2, 1), 0))
    out[todo] = res
    return out


def hex_validity(
    X: npt.ArrayLike, ref: npt.ArrayLike, max_depth: int = 3, min_ratio: float = EPS_J
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Classify HEX8 coordinates X (n, 8, 3), normalized by signed ref.

    ref is det J at the reference-cell centre, from hex_ref. The ratio det
    J/ref is dimensionless; finite-range guards can still prevent a proof
    at extreme coordinate scales. Return (classification, min_corner).
    Labels 1 and 2 both prove positivity: 1 passes the nominal min_ratio
    band, 2 has a sampled ratio at/below it. Neither label alone proves an
    exact margin above that band. -1 is a nominal nonpositive sample and 0
    is unresolved. min_corner reports original cell corners only; it is not
    the whole-cell minimum or the lowest subdivision sample.
    """
    classification, mc, _, _ = hex_certificate(X, ref, max_depth, min_ratio)
    return classification, mc


def hex_certificate(
    X: npt.ArrayLike, ref: npt.ArrayLike, max_depth: int = 3, min_ratio: float = EPS_J
) -> tuple[
    npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
]:
    """Return hex_validity plus the rounding reserve tau and bmin."""
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(0)
    n = X.shape[0]
    ref = np.asarray(ref, dtype=float)
    scale = np.where(np.abs(ref) > 0.0, ref, 1.0)
    J = _hex_jacobians(X)
    samples = det3_cofactor(J).reshape(n, 3, 3, 3)
    v = samples
    for ax in (1, 2, 3):
        v = _quad_to_bernstein_axis(v, ax)
    b = v / scale[:, None, None, None]
    with np.errstate(over="ignore", invalid="ignore"):
        e3 = 3.0 * ((7.0 * _EPS) * _max_abs(X))
        delta = np.max(_sample_reserve(J, e3[:, None]), axis=1)
        tau = _underflow_guard(
            2.0
            * (
                (27.0 * (delta + (6.0 * _EPS) * _max_abs(samples))) / np.abs(scale)
                + ((1.0 + 6.0 * max_depth) * _EPS) * _max_abs(b)
            ),
            J,
            scale,
        )
    tau = _positive_reserve(tau)
    classification = _certify_positive(b, max_depth, min_ratio, tau)
    mc = np.min(b[:, ::2, ::2, ::2].reshape(n, -1), axis=1)
    return classification, mc, tau, np.min(b.reshape(n, -1), axis=1)


def hex_ref(X: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Signed reference scale: det J at the reference cell centre."""
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.zeros(0)
    g = _hex_grad_N(0.0, 0.0, 0.0)
    J = np.einsum("ak,nad->nkd", g, X)
    return np.linalg.det(J)  # type: ignore[no-any-return]


def _wedge_grads(xi: float, eta: float, zeta: float) -> npt.NDArray[np.float64]:
    L = np.array([1.0 - xi - eta, xi, eta])
    dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    g = np.empty((6, 3))
    for a_ in range(3):
        g[a_, :2] = dL[a_] * 0.5 * (1.0 - zeta)
        g[a_, 2] = -0.5 * L[a_]
        g[a_ + 3, :2] = dL[a_] * 0.5 * (1.0 + zeta)
        g[a_ + 3, 2] = 0.5 * L[a_]
    return g


def _certify_quadratic_groups(
    b: npt.NDArray[np.float64],
    max_depth: int,
    min_ratio: float = EPS_J,
    reserve: float | npt.NDArray[np.float64] = 0.0,
    strict_positive: bool = False,
) -> npt.NDArray[np.int64]:
    """Classify n groups of m quadratic Bernstein polynomials, b (n, m, 3).

    Each group yields one integer with the same -1/0/1/2 meanings, rounding
    reserve and strict_positive rule as _certify_positive. Wedges use one
    polynomial at each triangle vertex and subdivide only the axial
    parameter. Samples are original or subdivision endpoints. Explicit
    index arrays select unresolved groups; coefficients are never replaced
    by sentinel values to suppress a group.
    """
    n = b.shape[0]
    out = np.zeros(n, dtype=np.int64)
    if n == 0:
        return out
    ends = np.stack([b[:, :, 0], b[:, :, 2]], axis=2).reshape(
        n, -1
    )  # evaluated endpoint values of every polynomial
    emin = np.min(ends, axis=1)
    bmin = np.min(b.reshape(n, -1), axis=1)
    reserve = np.broadcast_to(np.asarray(reserve, dtype=float), (n,))
    out[emin <= 0.0] = -1
    finite_positive = np.all(np.isfinite(b), axis=(1, 2))
    out[(out == 0) & (emin <= min_ratio) & (bmin > reserve) & finite_positive] = 2
    positive_bound = reserve if strict_positive else np.maximum(min_ratio, reserve)
    out[(out == 0) & (emin > min_ratio) & (bmin > positive_bound) & finite_positive] = 1
    todo_mask = (out == 0) & finite_positive
    todo_mask &= ~((bmin > 0.0) & (emin <= reserve))
    todo = np.where(todo_mask)[0]
    if todo.size == 0 or max_depth <= 0:
        return out
    sub, sub_reserve = b[todo], reserve[todo]
    b0, b1, b2 = sub[..., 0], sub[..., 1], sub[..., 2]
    m01 = 0.5 * (b0 + b1)
    m12 = 0.5 * (b1 + b2)
    mm = 0.5 * (m01 + m12)
    left = np.stack([b0, m01, mm], axis=2)
    right = np.stack([mm, m12, b2], axis=2)
    rl = _certify_quadratic_groups(left, max_depth - 1, min_ratio, sub_reserve, strict_positive)
    rr = _certify_quadratic_groups(right, max_depth - 1, min_ratio, sub_reserve, strict_positive)
    res = np.zeros(todo.size, dtype=np.int64)
    inv = (rl == -1) | (rr == -1)
    und = (~inv) & ((rl == 0) | (rr == 0))
    deg = (~inv) & (~und) & ((rl == 2) | (rr == 2))
    val = (~inv) & (~und) & (~deg)
    res[inv] = -1
    res[und] = 0
    res[deg] = 2
    res[val] = 1
    out[todo] = res
    return out


def wedge_validity(
    X: npt.ArrayLike, ref: npt.ArrayLike, max_depth: int = 3, min_ratio: float = EPS_J
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Classify wedges X (n, 6, 3) via Bernstein bounds on j = det J / ref.

    An affine function on a simplex takes its minimum at a vertex, so the
    minimum over the cell is the minimum over the three vertex quadratics,
    and bisection along zeta alone is complete: no subdivision of the
    triangle is needed. _certify_quadratic_groups supplies the same four
    classifications as hex_validity, using min_ratio and the rounding
    reserve. Return (classification, min_endpoint), where min_endpoint is
    the minimum at the three triangle vertices on the original end faces.
    It is not the whole-cell minimum or the lowest subdivision sample.
    """
    classification, me, _, _ = wedge_certificate(X, ref, max_depth, min_ratio)
    return classification, me


def wedge_certificate(
    X: npt.ArrayLike, ref: npt.ArrayLike, max_depth: int = 3, min_ratio: float = EPS_J
) -> tuple[
    npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
]:
    """Return wedge_validity plus the rounding reserve tau and bmin."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(0)
    pts = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    vals = np.empty((n, 3, 3))
    delta = np.zeros(n)
    Js = np.empty((n, 9, 3, 3))
    e3 = 3.0 * ((10.0 * _EPS) * _max_abs(X))
    for i, (xi, eta) in enumerate(pts):
        for j_, z in enumerate(_G3):
            J = np.einsum("ak,nad->nkd", _wedge_grads(xi, eta, z), X)
            Js[:, 3 * i + j_] = J
            vals[:, i, j_] = np.linalg.det(J)
            with np.errstate(over="ignore", invalid="ignore"):
                witness = np.abs(vals[:, i, j_] - det3_cofactor(J)) * (1.0 + _EPS)
                delta = np.maximum(delta, _sample_reserve(J, e3, witness))
    _ref = np.asarray(ref, dtype=float)
    scale = np.where(np.abs(_ref) > 0.0, _ref, 1.0)
    vals /= scale[:, None, None]
    b = _quad_to_bernstein_axis(vals, 2)
    with np.errstate(over="ignore", invalid="ignore"):
        tau = _underflow_guard(
            2.0
            * (
                ((3.0 * delta) / np.abs(scale) + (9.0 * _EPS) * _max_abs(vals))
                + ((2.0 * max_depth) * _EPS) * _max_abs(b)
            ),
            Js,
            scale,
        )
    tau = _positive_reserve(tau)
    classification = _certify_quadratic_groups(b, max_depth, min_ratio, tau)
    return (
        classification,
        np.min(vals[:, :, ::2].reshape(n, -1), axis=1),
        tau,
        np.min(b.reshape(n, -1), axis=1),
    )


def wedge_ref(X: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the signed reference scale, det J at the reference centre."""
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.zeros(0)
    J = np.einsum("ak,nad->nkd", _wedge_grads(1.0 / 3.0, 1.0 / 3.0, 0.0), X)
    return np.linalg.det(J)  # type: ignore[no-any-return]


def tet_validity(
    X: npt.ArrayLike, ref: npt.ArrayLike, min_ratio: float = EPS_J
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Tetrahedra: det J constant; relative to the signed reference value.

    Return (classification, d): 1 when d exceeds both min_ratio and the
    rounding reserve tau; 2 when 0 < d <= min_ratio and d > tau; -1 when
    computed d <= 0 (a nominal violation, not an exact inversion proof);
    0 otherwise. Nonfinite or underflow-scale data cannot prove positivity.
    """
    classification, d, _, _ = tet_certificate(X, ref, min_ratio)
    return classification, d


def tet_certificate(
    X: npt.ArrayLike, ref: npt.ArrayLike, min_ratio: float = EPS_J
) -> tuple[
    npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
]:
    """Return tet_validity plus tau: (classification, d, tau, d)."""
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(0)
    _ref = np.asarray(ref, dtype=float)
    scale = np.where(np.abs(_ref) > 0.0, _ref, 1.0)
    M = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=1)
    raw = np.linalg.det(M)
    a = np.abs(M)
    s = (a[..., 0] + a[..., 1]) + a[..., 2]
    prod = (s[:, 0] * s[:, 1]) * s[:, 2]
    delta = (10.0 * _EPS) * prod + np.abs(raw - det3_cofactor(M)) * (1.0 + _EPS)
    d = raw / scale
    with np.errstate(over="ignore", invalid="ignore"):
        tau = _underflow_guard(2.0 * (delta / np.abs(scale) + _EPS * np.abs(d)), M[:, None], scale)
    # Nonfinite evidence receives the unresolved verdict, never a positive
    # proof.
    tau = _positive_reserve(tau)
    classification = np.where(
        d <= 0.0,
        -1,
        np.where((d > min_ratio) & (d > tau), 1, np.where((d <= min_ratio) & (d > tau), 2, 0)),
    ).astype(np.int64)
    return classification, d, tau, d


def tet_ref(X: npt.ArrayLike) -> npt.NDArray[np.float64]:
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.zeros(0)
    return np.linalg.det(  # type: ignore[no-any-return]
        np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=1)
    )


def cell_coefficients(X: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return Bernstein determinant coefficients for HEX8/WEDGE6/TET4 maps.

    Unlike contact's centre-scaled certificate, whole-cell compression
    compares two polynomials at the same reference point. Reference
    coefficients are cached once by CellAdmissibility; no reference
    geometry pass per step.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 3 or X.shape[1:] not in ((8, 3), (6, 3), (4, 3)):
        raise ValueError("cell coordinates must have shape (n, 8|6|4, 3)")
    n, nv, _ = X.shape
    if nv == 8:
        return _hex_detJ_bernstein(X).reshape(n, 27)
    if nv == 4:
        return tet_ref(X).reshape(n, 1)
    vals = np.empty((n, 3, 3))
    for i, (xi, eta) in enumerate(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))):
        for j, z in enumerate(_G3):
            vals[:, i, j] = np.linalg.det(np.einsum("ak,nad->nkd", _wedge_grads(xi, eta, z), X))
    return _quad_to_bernstein_axis(vals, 2).reshape(n, 9)


def _cell_current_coefficients(
    X: npt.NDArray[np.float64], scale: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return whole-cell coefficients and the ORIGINAL-coordinate reserve.

    The signed floating scale is an exact common normalizer, not a rounded
    approximation required by the ratio theorem. Wedge coefficients here
    transform RAW samples before division, matching cell_coefficients.
    """
    n, nv, _ = X.shape
    if nv == 8:
        J = _hex_jacobians(X)
        values = det3_cofactor(J).reshape(n, 3, 3, 3)
        raw: npt.NDArray[np.float64] = values
        for axis in (1, 2, 3):
            raw = _quad_to_bernstein_axis(raw, axis)
        current = raw.reshape(n, 27) / scale[:, None]
        e3 = 3.0 * ((7.0 * _EPS) * _max_abs(X))
        delta = np.max(_sample_reserve(J, e3[:, None]), axis=1)
        tau = _underflow_guard(
            2.0
            * (
                (27.0 * (delta + (6.0 * _EPS) * _max_abs(values))) / np.abs(scale)
                + _EPS * _max_abs(current)
            ),
            J,
            scale,
        )
    elif nv == 6:
        values = np.empty((n, 3, 3))
        J = np.empty((n, 9, 3, 3))
        delta = np.zeros(n)
        e3 = 3.0 * ((10.0 * _EPS) * _max_abs(X))
        for i, (xi, eta) in enumerate(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))):
            for j, z in enumerate(_G3):
                matrix = np.einsum("ak,nad->nkd", _wedge_grads(xi, eta, z), X)
                J[:, 3 * i + j] = matrix
                values[:, i, j] = np.linalg.det(matrix)
                witness = np.abs(values[:, i, j] - det3_cofactor(matrix)) * (1.0 + _EPS)
                delta = np.maximum(delta, _sample_reserve(matrix, e3, witness))
        raw = _quad_to_bernstein_axis(values, 2).reshape(n, 9)
        current = raw / scale[:, None]
        # One raw-sample Bernstein transform, absolute row sum three.
        tau = _underflow_guard(
            2.0
            * (
                (3.0 * (delta + (6.0 * _EPS) * _max_abs(values))) / np.abs(scale)
                + _EPS * _max_abs(current)
            ),
            J,
            scale,
        )
    else:
        J = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=1)
        raw = np.linalg.det(J)
        a = np.abs(J)
        s = (a[..., 0] + a[..., 1]) + a[..., 2]
        delta = (10.0 * _EPS) * ((s[:, 0] * s[:, 1]) * s[:, 2]) + np.abs(raw - det3_cofactor(J)) * (
            1.0 + _EPS
        )
        current = (raw / scale)[:, None]
        tau = _underflow_guard(
            2.0 * (delta / np.abs(scale) + _EPS * np.abs(current[:, 0])), J[:, None], scale
        )
    # The relative-error model cannot manufacture a positive proof in
    # exceptional normalization range. No new physical-geometry tolerance.
    tau = _positive_reserve(tau)
    return current, tau


def _reserve_add(
    a: float | npt.NDArray[np.float64], b: float | npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    value = np.nextafter(np.asarray(a) + b, np.inf)
    return np.where((np.asarray(a) == 0.0) & (np.asarray(b) == 0.0), 0.0, value)


def _reserve_mul(
    a: float | npt.NDArray[np.float64], b: float | npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    value = np.nextafter(np.asarray(a) * b, np.inf)
    return np.where((np.asarray(a) == 0.0) | (np.asarray(b) == 0.0), 0.0, value)


def _cell_margin_reserve(
    current_tau: npt.NDArray[np.float64],
    reference_tau: npt.NDArray[np.float64],
    threshold: float,
    product: npt.NDArray[np.float64],
    margin: npt.NDArray[np.float64],
    depth: int,
    axes: int,
) -> npt.NDArray[np.float64]:
    """Return the reserve for formation plus ALL descendant rounding."""
    tiny = np.nextafter(0.0, 1.0)
    B = _max_abs(margin)
    result = _reserve_add(current_tau, _reserve_mul(threshold, reference_tau))
    # Two finite RN operations: product r*reference and current-product.
    error = _reserve_add(_reserve_mul(_EPS, _max_abs(product)), _reserve_mul(_EPS, B))
    result = _reserve_add(result, _reserve_add(error, 2.0 * tiny))
    # Per axis/level a degree-two split adds at most 2*eps*B+2*tiny.
    count = 2 * axes * depth
    return _reserve_add(result, _reserve_add(_reserve_mul(count * _EPS, B), count * tiny))


def _interval_add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    lo, hi = a[0] + b[0], a[1] + b[1]
    if math.isnan(lo) or math.isnan(hi):
        return -math.inf, math.inf
    return math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf)


def _interval_mul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    if a == (0.0, 0.0) or b == (0.0, 0.0):
        return 0.0, 0.0
    values = [x * y for x in a for y in b]
    if any(math.isnan(x) for x in values):
        return -math.inf, math.inf
    return math.nextafter(min(values), -math.inf), math.nextafter(max(values), math.inf)


def _interval_sub(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return _interval_add(a, (-b[1], -b[0]))


def _quadratic_lower(b0: float, b1: float, b2: float) -> float:
    """Lower bound on the EXACT polynomial of represented coefficients.

    RN nextafter enclosures cover subnormals too. No rounded stationary
    point is treated as an exact minimum; ambiguous curvature falls back
    to the Bernstein hull. Called only on otherwise unresolved HEX leaves.
    """
    if not all(math.isfinite(v) for v in (b0, b1, b2)):
        return -math.inf
    p0, p1, p2 = (b0, b0), (b1, b1), (b2, b2)
    curvature = _interval_add(_interval_sub(p0, _interval_mul((2.0, 2.0), p1)), p2)
    if curvature[1] <= 0.0:
        return min(b0, b2)
    if not curvature[0] > 0.0:
        return min(b0, b1, b2)
    numerator = _interval_sub(p0, p1)
    inverse = (
        math.nextafter(1.0 / curvature[1], -math.inf),
        math.nextafter(1.0 / curvature[0], math.inf),
    )
    t = _interval_mul(numerator, inverse)
    t = (max(0.0, min(1.0, t[0])), max(0.0, min(1.0, t[1])))
    s = _interval_sub((1.0, 1.0), t)
    left = _interval_add(_interval_mul(s, p0), _interval_mul(t, p1))
    right = _interval_add(_interval_mul(s, p1), _interval_mul(t, p2))
    value = _interval_add(_interval_mul(s, left), _interval_mul(t, right))
    return min(b0, b2, value[0])


def _quadratic_minimum(b0: float, b1: float, b2: float) -> tuple[float, float]:
    """Return the degree-two Bernstein minimum and its [0,1] location."""
    value, t = (b0, 0.0) if b0 <= b2 else (b2, 1.0)
    curvature = (b0 - 2.0 * b1) + b2
    numerator = b0 - b1
    if curvature > 0.0 and 0.0 < numerator < curvature:
        s = numerator / curvature
        # de Casteljau avoids subtracting a squared term from b0.
        candidate = (1.0 - s) * ((1.0 - s) * b0 + s * b1) + s * ((1.0 - s) * b1 + s * b2)
        if candidate < value:
            value, t = candidate, s
    return value, t


def _hex_refine_margin(
    b: npt.NDArray[np.float64],
    depth: int,
    lower: npt.NDArray[np.float64] | None = None,
    upper: npt.NDArray[np.float64] | None = None,
    reserve: float = 0.0,
) -> tuple[int, npt.NDArray[np.float64] | None]:
    """Tighter proof for a previously unresolved triquadratic margin.

    In any one axis p is a convex combination, in the other two
    coordinates, of nine scalar quadratics. The minimum of their exact
    minima bounds p below. Maximizing these three lower bounds is valid; a
    negative bound is NOT a violation. Only a quadratic on an actual
    subcell edge can witness rejection. Ambiguous roundoff stays
    unresolved, as does depth exhaustion.
    """
    lower = np.full(3, -1.0) if lower is None else lower
    upper = np.ones(3) if upper is None else upper
    if np.all(np.isfinite(b)) and np.min(b) > reserve:
        return 1, None
    if np.min(b) > 0.0 and np.min(b[::2, ::2, ::2]) <= reserve:
        return 0, None
    guard = 64.0 * np.finfo(float).eps * float(np.max(np.abs(b)))
    bound = -np.inf
    for axis in range(3):
        other = [a for a in range(3) if a != axis]
        axis_bound = np.inf
        for i in range(3):
            for j in range(3):
                index = [0, 0, 0]
                index[other[0]], index[other[1]] = i, j
                values = []
                for k in range(3):
                    index[axis] = k
                    values.append(float(b[tuple(index)]))
                minimum, t = _quadratic_minimum(*values)
                axis_bound = min(axis_bound, _quadratic_lower(*values))
                if i != 1 and j != 1 and minimum < -guard:
                    point = lower.copy()
                    point[axis] = (1.0 - t) * lower[axis] + t * upper[axis]
                    point[other[0]] = upper[other[0]] if i else lower[other[0]]
                    point[other[1]] = upper[other[1]] if j else lower[other[1]]
                    return -1, point
        bound = max(bound, axis_bound)
    if bound > reserve:
        return 1, None
    if depth == 0:
        return 0, None
    middle = 0.5 * (lower + upper)
    all_positive = True
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                halves = np.array([i, j, k])
                child = b
                for axis, half in enumerate(halves):
                    child = _bernstein_split_axis(child, axis, half)
                classification, point = _hex_refine_margin(  # type: ignore[assignment]
                    child,
                    depth - 1,
                    np.where(halves == 0, lower, middle),
                    np.where(halves == 0, middle, upper),
                    reserve,
                )
                if classification == -1:
                    return classification, point
                all_positive &= classification == 1
    return (1 if all_positive else 0), None


def cell_validity(
    X: npt.ArrayLike,
    reference_coefficients: npt.ArrayLike,
    scale: npt.ArrayLike,
    max_depth: int = 6,
    min_ratio: float = 1e-8,
    reference_reserve: npt.ArrayLike | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Certify det(J_current)/det(J_reference) > min_ratio everywhere.

    Reference coefficients must describe a separately certified,
    consistently oriented reference map, divided by its SIGNED centre
    determinant `scale`. Omitted reference_reserve means the supplied
    polynomial is exact input. CellAdmissibility supplies its cached
    ORIGINAL-coordinate formation bound. Nonnegative +inf reserves refuse
    positive proof; NaN/negative is invalid. Returns (classification,
    corner_ratio_min): 1 proven above threshold, -1 an evaluated point
    at/below threshold, 0 unresolved/nonfinite. In particular, -1 is NOT a
    claim of inversion. Only unresolved subcells are subdivided, to the
    hard depth cap; the reported corner minimum is not a cell minimum.
    """
    if (
        type(max_depth) is not int
        or not 0 <= max_depth <= 8
        or not np.isfinite(min_ratio)
        or not 0 <= min_ratio <= 1
    ):
        raise ValueError("invalid whole-cell certificate policy")
    X = np.asarray(X, dtype=float)
    ref, scale = np.asarray(reference_coefficients, dtype=float), np.asarray(scale, dtype=float)
    if X.ndim != 3 or X.shape[1:] not in ((8, 3), (6, 3), (4, 3)):
        raise ValueError("cell coordinates must have shape (n, 8|6|4, 3)")
    n, nv, _ = X.shape
    nc = {8: 27, 6: 9, 4: 1}[nv]
    if ref.shape != (n, nc) or scale.shape != (n,):
        raise ValueError("invalid whole-cell reference shape")
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(scale) & (scale != 0)):
        raise ValueError("invalid whole-cell reference coefficients/scale")
    ref_tau = (
        np.zeros(n) if reference_reserve is None else np.asarray(reference_reserve, dtype=float)
    )
    if ref_tau.shape != (n,) or np.any(np.isnan(ref_tau) | (ref_tau < 0.0)):
        raise ValueError("invalid whole-cell reference reserve")
    if not n:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        current, tau = _cell_current_coefficients(X, scale)
        product = min_ratio * ref
        margin = current - product
        reserve = _cell_margin_reserve(
            tau,
            ref_tau,
            min_ratio,
            product,
            margin,
            max_depth,
            3 if nv == 8 else 1 if nv == 6 else 0,
        )
    finite = np.all(np.isfinite(margin), axis=1) & np.all(np.isfinite(X), axis=(1, 2))
    out = np.zeros(n, dtype=np.int64)
    corners = (
        np.arange(27).reshape(3, 3, 3)[::2, ::2, ::2].ravel()
        if nc == 27
        else np.array([0, 2, 3, 5, 6, 8])
        if nc == 9
        else np.array([0])
    )
    if np.any(ref[:, corners] <= 0):
        raise ValueError("reference corner Jacobians must have consistent orientation")
    minimum = np.full(n, np.nan)
    if not np.any(finite):
        return out, minimum
    minimum[finite] = np.min(current[finite][:, corners] / ref[finite][:, corners], axis=1)
    if nc == 27:
        out[finite] = _certify_positive(
            margin[finite].reshape(-1, 3, 3, 3), max_depth, 0.0, reserve[finite], True
        )
        for index in np.flatnonzero(finite & (out == 0)):
            out[index] = _hex_refine_margin(
                margin[index].reshape(3, 3, 3), max_depth, reserve=reserve[index]
            )[0]
    elif nc == 9:
        out[finite] = _certify_quadratic_groups(
            margin[finite].reshape(-1, 3, 3), max_depth, 0.0, reserve[finite], True
        )
    else:
        out[finite] = np.where(
            margin[finite, 0] <= 0.0, -1, np.where(margin[finite, 0] > reserve[finite], 1, 0)
        )
    return out, minimum


def cell_witness(
    X: npt.ArrayLike,
    reference_coefficients: npt.ArrayLike,
    scale: npt.ArrayLike,
    max_depth: int = 6,
    min_ratio: float = 1e-8,
    reference_reserve: npt.ArrayLike | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the classification plus a failing reference point, or NaNs.

    Evaluated subcell corners or edge-quadratic minima are witnesses.
    Negative Bernstein bounds and depth exhaustion are not physical
    violations. Keep the original classification; a point is emitted only
    for classification -1. Hex points use [-1,1]^3; wedges use the unit
    triangle times [-1,1]; tetrahedra use the unit simplex. Search order is
    deterministic.
    """
    classification, minimum = cell_validity(
        X, reference_coefficients, scale, max_depth, min_ratio, reference_reserve
    )
    X = np.asarray(X, dtype=float)
    points = np.full((len(X), 3), np.nan)

    def hex_point(
        b: npt.NDArray[np.float64],
        lower: npt.NDArray[np.float64],
        upper: npt.NDArray[np.float64],
        depth: int,
    ) -> npt.NDArray[np.float64] | None:
        for i in (0, 2):
            for j in (0, 2):
                for k in (0, 2):
                    if b[i, j, k] <= 0.0:
                        return np.where(np.array([i, j, k]) == 0, lower, upper)
        if np.min(b) > 0.0 or depth == 0:
            return None
        middle = 0.5 * (lower + upper)
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    halves = np.array([i, j, k])
                    child = b
                    for axis, half in enumerate(halves):
                        child = _bernstein_split_axis(child, axis, half)
                    point = hex_point(
                        child,
                        np.where(halves == 0, lower, middle),
                        np.where(halves == 0, middle, upper),
                        depth - 1,
                    )
                    if point is not None:
                        return point
        return None

    def wedge_point(
        b: npt.NDArray[np.float64], lo: float, hi: float, depth: int
    ) -> npt.NDArray[np.float64] | None:
        for i, xy in enumerate(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))):
            for j, z in ((0, lo), (2, hi)):
                if b[i, j] <= 0.0:
                    return np.array([*xy, z])
        if np.min(b) > 0.0 or depth == 0:
            return None
        middle = 0.5 * (lo + hi)
        for half, bounds in enumerate(((lo, middle), (middle, hi))):
            point = wedge_point(_bernstein_split_axis(b, 1, half), *bounds, depth - 1)
            if point is not None:
                return point
        return None

    indices = np.flatnonzero(classification == -1)
    if len(indices):
        margin = (
            cell_coefficients(X[indices]) / np.asarray(scale)[indices, None]
            - min_ratio * np.asarray(reference_coefficients)[indices]
        )
        for index, b in zip(indices, margin):
            if X.shape[1] == 8:
                point = hex_point(b.reshape(3, 3, 3), np.full(3, -1.0), np.ones(3), max_depth)
                if point is None:
                    _, point = _hex_refine_margin(b.reshape(3, 3, 3), max_depth)
            elif X.shape[1] == 6:
                point = wedge_point(b.reshape(3, 3), -1.0, 1.0, max_depth)
            else:
                point = np.zeros(3)
            if point is not None:
                points[index] = point
    return classification, minimum, points


def _quad_separator_fallback(
    B: npt.NDArray[np.float64],
    C: npt.NDArray[np.float64],
    D: npt.NDArray[np.float64],
    normals: npt.NDArray[np.float64],
    threshold: float,
    reserve: float,
) -> int:
    """Try the nearest normal-image point's separator to prove validity."""

    def dot(a: npt.NDArray[np.floating[Any]], b: npt.NDArray[np.floating[Any]]) -> float:
        return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]  # type: ignore[no-any-return]

    a, b, c = np.cross(B, C), np.cross(B, D), np.cross(D, C)
    best, best2 = a, dot(a, a)
    candidates = []
    crossbc = np.cross(b, c)
    den = dot(crossbc, crossbc)
    if den > 0.0 and np.isfinite(den):
        u, v = dot(np.cross(c, a), crossbc) / den, dot(np.cross(a, b), crossbc) / den
        if abs(u) <= 1.0 and abs(v) <= 1.0:
            candidates.append((a + u * b) + v * c)
    for i in range(4):
        edge = normals[(i + 1) % 4] - normals[i]
        e2 = dot(edge, edge)
        t = min(max(-dot(normals[i], edge) / e2, 0.0), 1.0) if e2 > 0.0 else 0.0
        candidates.append(normals[i] + t * edge)
    for candidate in candidates:
        d2 = dot(candidate, candidate)
        if d2 < best2:
            best, best2 = candidate, d2
    length = np.sqrt(best2)
    if not length > threshold:
        return -1
    unit = best / length
    return 1 if min(dot(n, unit) for n in normals) - threshold > reserve else -1


def triangle_face_validity(P: npt.ArrayLike, degeneracy_eps: float) -> npt.NDArray[np.int64]:
    """Check area-regularity of TRIANGULAR contact faces, as for quads.

    The quad certificate requires, at every corner, the bilinear map's
    normal (half-edge vectors on [-1, 1]^2: |e01 x e03| / 4) to exceed
    eps * maxedge^2; a triangle's corner cross product is 2A at every
    corner, so the SAME inequality reads 2A > 4 eps maxedge^2
    (eps = contact.quad_degeneracy_eps), with a rounding reserve 64 EPS
    maxedge^2 on the computed 2A (its cross products and norm: <= ~10 u
    maxedge^2; the translation / scaling of the corners likewise).
    Coordinates translated by the first corner and scaled by their largest
    |value| (scale invariance), every operation in a fixed order (the
    native triangle_face_validity_one mirrors it bit for bit). Returns 1
    regular, 0 degenerate / non-finite (fail closed).
    """
    P = np.asarray(P, dtype=float)
    if P.size == 0:
        return np.zeros(0, dtype=np.int64)
    if P.ndim != 3 or P.shape[1:] != (3, 3):
        raise ValueError("triangle coordinates must have shape (n,3,3)")
    out = np.zeros(len(P), dtype=np.int64)
    eps = float(degeneracy_eps)
    if not np.isfinite(eps) or eps < 0.0:
        return out
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        shifted = P - P[:, :1]
        scale = np.max(np.abs(shifted), axis=(1, 2))
        rows = np.flatnonzero(np.isfinite(P).all(axis=(1, 2)) & np.isfinite(scale) & (scale > 0.0))
        q = shifted[rows] / scale[rows, None, None]
        u, v = q[:, 1], q[:, 2]  # q[:, 0] is exactly 0
        w = q[:, 2] - q[:, 1]
        n0 = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
        n1 = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
        n2 = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        area2 = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        h2 = np.maximum(
            np.maximum(
                u[:, 0] * u[:, 0] + u[:, 1] * u[:, 1] + u[:, 2] * u[:, 2],
                v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] + v[:, 2] * v[:, 2],
            ),
            w[:, 0] * w[:, 0] + w[:, 1] * w[:, 1] + w[:, 2] * w[:, 2],
        )
        threshold = (4.0 * eps) * h2
        reserve = (64.0 * _EPS) * h2
        ok = (
            np.isfinite(area2) & np.isfinite(threshold) & (h2 > 0.0) & (area2 - threshold > reserve)
        )
    out[rows[ok]] = 1
    return out


def quad_face_validity(P: npt.ArrayLike, degeneracy_eps: float) -> npt.NDArray[np.int64]:
    """Check global area-regularity of physically ordered bilinear quads.

    The normal image is an affine parallelogram. A verified unit separator
    whose four corner projections exceed eps*maxedge**2 proves the same
    area floor everywhere. This allows normals to turn beyond the mean
    hemisphere. Coordinates are translated/scaled before arithmetic.

    Returns 1 for certified regular, 0 for nonfinite/degenerate corner or
    centre, -1 for no strict separator. The counter named 'folded'
    counts -1; this verdict alone is NOT evidence of volume inversion.
    """
    P = np.asarray(P, dtype=float)
    if P.size == 0:
        return np.zeros(0, dtype=np.int64)
    if P.ndim != 3 or P.shape[1:] != (4, 3):
        raise ValueError("quad coordinates must have shape (n,4,3)")
    out = np.zeros(len(P), dtype=np.int64)
    eps = float(degeneracy_eps)
    if not np.isfinite(eps) or eps < 0.0:
        return out
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        shifted = P - P[:, :1]
        scale = np.max(np.abs(shifted), axis=(1, 2))
        rows = np.flatnonzero(np.isfinite(P).all(axis=(1, 2)) & np.isfinite(scale) & (scale > 0.0))
        q = shifted[rows] / scale[rows, None, None]
        B = 0.25 * (q[:, 1] + (q[:, 2] - q[:, 3]))
        C = 0.25 * (q[:, 3] + (q[:, 2] - q[:, 1]))
        D = 0.25 * ((q[:, 2] - q[:, 1]) - q[:, 3])
        normals = np.empty((len(rows), 4, 3))
        product = np.zeros(len(rows))
        for i, (u, v) in enumerate(((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))):
            j1, j2 = B + v * D, C + u * D
            normals[:, i] = np.cross(j1, j2)
            product = np.maximum(
                product, np.sqrt(np.sum(j1 * j1, axis=1)) * np.sqrt(np.sum(j2 * j2, axis=1))
            )
        edges = np.roll(q, -1, axis=1) - q
        h2 = np.max(np.sum(edges * edges, axis=2), axis=1)
        threshold = eps * h2
        reserve = 1024.0 * np.finfo(float).eps * (h2 + product + threshold)
        a = np.cross(B, C)
        length = np.sqrt(np.sum(a * a, axis=1))
        regular = (
            np.isfinite(threshold)
            & (length > threshold)
            & (np.sqrt(np.sum(normals * normals, axis=2)) > threshold[:, None]).all(axis=1)
        )
        unit = a / np.where(length > 0.0, length, 1.0)[:, None]
        margin = np.sum(normals * unit[:, None], axis=2).min(axis=1) - threshold
        accepted = regular & (margin > reserve)
        out[rows[accepted]] = 1
        for i in np.flatnonzero(regular & ~accepted):
            out[rows[i]] = _quad_separator_fallback(
                B[i], C[i], D[i], normals[i], threshold[i], reserve[i]
            )
    return out
