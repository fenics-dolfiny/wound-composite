"""Certified distance bounds between straight triangles and bilinear quads.

This standalone reference is deliberately separate from the contact
operator. Quad corners are ordered (00, 10, 11, 01); triangles use (00, 10,
01). Subdivision retains the bilinear geometry. A returned distance
certificate is global; derivatives describe the selected closest-feature
branch, not a proof that a global minimizer is unique. Unresolved searches
raise Indeterminate.
"""

import heapq
import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from typing import TypeVar

    _Bound = TypeVar("_Bound", float, npt.NDArray[np.float64])


class InvalidPatch(ValueError):
    """Malformed, nonfinite, or uncertifiably regular surface geometry."""


class Indeterminate(RuntimeError):
    """The work budget did not establish the distance certificate."""

    def __init__(self, message: str, result: "PatchDistance | None" = None) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class PatchDistance:
    lower: float
    upper: float
    parameters_a: np.ndarray
    parameters_b: np.ndarray
    weights_a: np.ndarray
    weights_b: np.ndarray
    point_a: np.ndarray
    point_b: np.ndarray
    gradient: npt.NDArray[np.float64] | None
    hessian: npt.NDArray[np.float64] | None
    regular_branch: bool
    derivative_reason: str
    nodes: int
    certified: bool


def _down(x: "_Bound") -> "_Bound":
    lower: _Bound = np.nextafter(x, -np.inf)
    return lower


def _up(x: "_Bound") -> "_Bound":
    upper: _Bound = np.nextafter(x, np.inf)
    return upper


def _ldexp_interval(value: npt.ArrayLike, exponent: int) -> tuple[npt.NDArray[np.float64], ...]:
    """Enclose exact power-two scaling of finite stored binary coordinates.

    Scaling up is exact unless it overflows. Scaling down can round only at
    the subnormal boundary; reversing that operation scales up exactly.
    Thus a finite forward result that roundtrips to the input proves
    exactness. Reverse overflow fails that test; genuine forward overflow
    refuses.
    """
    if np.iscomplexobj(value):
        raise InvalidPatch("power-two scaling requires finite real coordinates")
    value = np.asarray(value, dtype=float)
    if not np.isfinite(value).all():
        raise InvalidPatch("power-two scaling requires finite real coordinates")
    if isinstance(exponent, (bool, np.bool_)) or not isinstance(exponent, (int, np.integer)):
        raise InvalidPatch("power-two scaling requires an integer exponent")
    exponent = int(exponent)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = np.ldexp(value, exponent)
        if not np.isfinite(scaled).all():
            raise InvalidPatch("power-two coordinate scaling exceeds finite range")
        reverse = np.ldexp(scaled, -exponent)
        exact = reverse == value
        return np.where(exact, scaled, _down(scaled)), np.where(exact, scaled, _up(scaled))


def _scale_interval(
    interval: tuple[npt.NDArray[np.float64], ...], exponent: int
) -> tuple[npt.NDArray[np.float64], ...]:
    """Scale monotonically, keeping the lower/upper directed bounds."""
    return _ldexp_interval(interval[0], exponent)[0], _ldexp_interval(interval[1], exponent)[1]


def _add(
    a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    return _down(a[0] + b[0]), _up(a[1] + b[1])


def _sub(a: "tuple[_Bound,...]", b: "tuple[_Bound,...]") -> "tuple[_Bound, _Bound]":
    return _down(a[0] - b[1]), _up(a[1] - b[0])


def _mul(
    a: "tuple[_Bound,...]", b: tuple[float | npt.NDArray[np.float64], ...]
) -> "tuple[_Bound, _Bound]":
    values = np.array([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    return _down(values.min(axis=0)), _up(values.max(axis=0))


def _lerp(
    a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...], t: float
) -> tuple[npt.NDArray[np.float64], ...]:
    # Both factors are enclosed, including the subtraction forming 1-t.
    return _add(_mul(a, (_down(1.0 - t), _up(1.0 - t))), _mul(b, (t, t)))


def _dot(
    a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
) -> tuple[float, ...]:
    p = _mul(a, b)
    lo = hi = 0.0
    for low, high in zip(np.ravel(p[0]), np.ravel(p[1])):
        lo = float(_down(lo + low))
        hi = float(_up(hi + high))
    return lo, hi


def _cross(
    a: tuple[npt.NDArray[np.float64], ...], b: tuple[npt.NDArray[np.float64], ...]
) -> tuple[npt.NDArray[np.float64], ...]:
    pairs = ((1, 2), (2, 0), (0, 1))
    values = [
        _sub(
            _mul((a[0][i], a[1][i]), (b[0][j], b[1][j])),
            _mul((a[0][j], a[1][j]), (b[0][i], b[1][i])),
        )
        for i, j in pairs
    ]
    return np.array([x[0] for x in values]), np.array([x[1] for x in values])


def _norm_upper(a: tuple[npt.NDArray[np.float64], ...]) -> float:
    x = np.maximum(np.abs(a[0]), np.abs(a[1]))
    total = 0.0
    for value in x:
        total = float(_up(total + float(_up(value * value))))
    return float(_up(math.sqrt(total)))


def _norm_lower(a: tuple[npt.NDArray[np.float64], ...]) -> float:
    x = np.maximum(0.0, np.maximum(a[0], -a[1]))
    total = 0.0
    for value in x:
        total = max(0.0, float(_down(total + max(0.0, float(_down(value * value))))))
    return max(0.0, float(_down(math.sqrt(total))))


def _weights(vertices: int, p: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], ...]:
    u, v = p
    if vertices == 3:
        return np.array([1.0 - u - v, u, v]), np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    return (
        np.array([(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v]),
        np.array([[-(1.0 - v), -(1.0 - u)], [1.0 - v, -u], [v, u], [-v, 1.0 - u]]),
    )


def _evaluate(
    x: npt.NDArray[np.float64], p: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    w, dw = _weights(len(x), p)
    mixed = x[0] - x[1] + x[2] - x[3] if len(x) == 4 else np.zeros(3)
    return w @ x, x.T @ dw, mixed, w, dw


def _interval_evaluate(
    control: tuple[npt.NDArray[np.float64], ...], p: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    lo, hi = control
    u, v = p
    if len(lo) == 4:
        return _lerp(
            _lerp((lo[0], hi[0]), (lo[1], hi[1]), u), _lerp((lo[3], hi[3]), (lo[2], hi[2]), u), v
        )
    # Use an affine expression; no division or implicit geometry
    # substitution.
    return _add(
        (lo[0], hi[0]),
        _add(
            _mul(_sub((lo[1], hi[1]), (lo[0], hi[0])), (u, u)),
            _mul(_sub((lo[2], hi[2]), (lo[0], hi[0])), (v, v)),
        ),
    )


def _project(p: npt.NDArray[np.float64], vertices: int) -> npt.NDArray[np.float64]:
    p = np.clip(p, 0.0, 1.0)
    if vertices == 3 and math.fsum(p) >= 1.0:
        u = min(1.0, max(0.0, 0.5 * (p[0] - p[1] + 1.0)))
        v = 1.0 - u
        # Make the real sum of the two stored binary floats exactly one.
        if v >= 0.5:
            u = 1.0 - v
        p = np.array([u, v])
    return p


def _project_pair(p: npt.NDArray[np.float64], na: int, nb: int) -> npt.NDArray[np.float64]:
    return np.concatenate((_project(p[:2], na), _project(p[2:], nb)))


def _objective_terms(
    r: npt.NDArray[np.float64],
    j: npt.NDArray[np.float64],
    da: npt.NDArray[np.float64],
    db: npt.NDArray[np.float64],
) -> tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Half squared distance and its parameter gradient and Hessian."""
    g = j.T @ r
    h = j.T @ j
    h[0, 1] += r @ da
    h[1, 0] += r @ da
    h[2, 3] -= r @ db
    h[3, 2] -= r @ db
    return 0.5 * float(r @ r), g, h


def _objective(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], p: npt.NDArray[np.float64]
) -> tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    xa, ja, da, _, _ = _evaluate(a, p[:2])
    xb, jb, db, _, _ = _evaluate(b, p[2:])
    r = xa - xb
    j = np.column_stack((ja, -jb))
    return _objective_terms(r, j, da, db)


def _polish(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    seed: npt.NDArray[np.float64],
    iterations: int = 80,
) -> npt.NDArray[np.float64]:
    p = _project_pair(seed, len(a), len(b))
    for _ in range(iterations):
        value, gradient, hessian = _objective(a, b, p)
        projected = _project_pair(p - gradient, len(a), len(b)) - p
        if np.linalg.norm(projected, ord=np.inf) < 4e-14:
            break
        # Work on the active feasible face. Solving the full Newton system
        # and subsequently clipping it does not solve the reduced Newton
        # equation.
        probe = _project_pair(p - gradient, len(a), len(b))
        columns = []
        for start, vertices in ((0, len(a)), (2, len(b))):
            q, z = p[start : start + 2], probe[start : start + 2]
            constraints = []
            for i in range(2):
                if q[i] == 0.0 and z[i] == 0.0:
                    constraints.append(np.eye(2)[i])
                if vertices == 4 and q[i] == 1.0 and z[i] == 1.0:
                    constraints.append(np.eye(2)[i])
            if vertices == 3 and math.fsum(q) == 1.0 and math.fsum(z) == 1.0:
                constraints.append(np.ones(2))
            if constraints:
                _, singular, vt = np.linalg.svd(np.array(constraints), full_matrices=True)
                basis = vt[int(np.count_nonzero(singular > 1e-12)) :].T
            else:
                basis = np.eye(2)
            for column in basis.T:
                full = np.zeros(4)
                full[start : start + 2] = column
                columns.append(full)
        tangent = np.array(columns).T.reshape(4, -1)
        if not tangent.shape[1]:
            break
        reduced = tangent.T @ hessian @ tangent
        scale = max(1.0, float(np.linalg.norm(hessian, ord=np.inf)))
        floor = scale * 1e-10
        shift = max(0.0, floor - float(np.linalg.eigvalsh(reduced)[0]))
        try:
            direction = tangent @ np.linalg.solve(
                reduced + shift * np.eye(len(reduced)), -tangent.T @ gradient
            )
        except np.linalg.LinAlgError:
            direction = -gradient / scale
        accepted = False
        for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
            trial = _project_pair(p + step * direction, len(a), len(b))
            trial_value, trial_gradient, _ = _objective(a, b, trial)
            improves_stationarity = np.linalg.norm(
                _project_pair(trial - trial_gradient, len(a), len(b)) - trial
            ) < 0.5 * np.linalg.norm(projected)
            if trial_value < value or (
                trial_value <= value + 8.0 * np.finfo(float).eps * max(1.0, value)
                and improves_stationarity
            ):
                p, accepted = trial, True
                break
        if not accepted:
            direction = projected
            for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
                trial = _project_pair(p + step * direction, len(a), len(b))
                if _objective(a, b, trial)[0] < value:
                    p, accepted = trial, True
                    break
        if not accepted:
            break
    return p


@dataclass
class _Cell:
    control: tuple
    parameter: npt.NDArray[np.float64]
    depth: int = 0

    def midpoint(self) -> npt.NDArray[np.float64]:
        midpoint: npt.NDArray[np.float64] = self.parameter.mean(axis=0)
        return midpoint

    def children(self) -> "tuple[_Cell, ...]":
        lo, hi = self.control
        p = self.parameter
        if len(lo) == 3:
            lengths = [np.linalg.norm(p[i] - p[j]) for i, j in ((0, 1), (1, 2), (2, 0))]
            i, j = ((0, 1), (1, 2), (2, 0))[int(np.argmax(lengths))]
            k = 3 - i - j
            mid = _lerp((lo[i], hi[i]), (lo[j], hi[j]), 0.5)
            pm = 0.5 * (p[i] + p[j])
            return tuple(
                _Cell(
                    (np.array([lo[k], lo[t], mid[0]]), np.array([hi[k], hi[t], mid[1]])),
                    np.array([p[k], p[t], pm]),
                    self.depth + 1,
                )
                for t in (i, j)
            )
        # Split the longest MATERIAL parameter side. This converges even if
        # current geometry is stretched; no heuristic can indefinitely
        # starve it.
        axis = int(np.linalg.norm(p[1] - p[0]) < np.linalg.norm(p[3] - p[0]))
        if axis == 0:
            m0 = _lerp((lo[0], hi[0]), (lo[1], hi[1]), 0.5)
            m1 = _lerp((lo[3], hi[3]), (lo[2], hi[2]), 0.5)
            pm0, pm1 = 0.5 * (p[0] + p[1]), 0.5 * (p[3] + p[2])
            rows = (
                (
                    [lo[0], m0[0], m1[0], lo[3]],
                    [hi[0], m0[1], m1[1], hi[3]],
                    [p[0], pm0, pm1, p[3]],
                ),
                (
                    [m0[0], lo[1], lo[2], m1[0]],
                    [m0[1], hi[1], hi[2], m1[1]],
                    [pm0, p[1], p[2], pm1],
                ),
            )
        else:
            m0 = _lerp((lo[0], hi[0]), (lo[3], hi[3]), 0.5)
            m1 = _lerp((lo[1], hi[1]), (lo[2], hi[2]), 0.5)
            pm0, pm1 = 0.5 * (p[0] + p[3]), 0.5 * (p[1] + p[2])
            rows = (
                (
                    [lo[0], lo[1], m1[0], m0[0]],
                    [hi[0], hi[1], m1[1], m0[1]],
                    [p[0], p[1], pm1, pm0],
                ),
                (
                    [m0[0], m1[0], lo[2], lo[3]],
                    [m0[1], m1[1], hi[2], hi[3]],
                    [pm0, pm1, p[2], p[3]],
                ),
            )
        return tuple(
            _Cell((np.array(a), np.array(b)), np.array(q), self.depth + 1) for a, b, q in rows
        )


def _regular_geometry(cell: "_Cell", budget: int = 512) -> None:
    todo = [cell]
    while todo and budget:
        patch = todo.pop()
        budget -= 1
        lo, hi = patch.control
        if len(lo) == 3:
            normals = [
                _cross(_sub((lo[1], hi[1]), (lo[0], hi[0])), _sub((lo[2], hi[2]), (lo[0], hi[0])))
            ]
        else:
            # The bilinear normal is AFFINE in (u,v); its corner hull is
            # exact.
            normals = []
            for i in range(4):
                if i == 0:
                    du, dv = (
                        _sub((lo[1], hi[1]), (lo[0], hi[0])),
                        _sub((lo[3], hi[3]), (lo[0], hi[0])),
                    )
                elif i == 1:
                    du, dv = (
                        _sub((lo[1], hi[1]), (lo[0], hi[0])),
                        _sub((lo[2], hi[2]), (lo[1], hi[1])),
                    )
                elif i == 2:
                    du, dv = (
                        _sub((lo[2], hi[2]), (lo[3], hi[3])),
                        _sub((lo[2], hi[2]), (lo[1], hi[1])),
                    )
                else:
                    du, dv = (
                        _sub((lo[2], hi[2]), (lo[3], hi[3])),
                        _sub((lo[3], hi[3]), (lo[0], hi[0])),
                    )
                normals.append(_cross(du, dv))
        axis = np.mean([0.5 * (n[0] + n[1]) for n in normals], axis=0)
        if all(_dot(n, (axis, axis))[0] > 0.0 for n in normals):
            continue
        if len(lo) == 3 or patch.depth >= 12:
            raise InvalidPatch(
                "surface regularity is not certified (collapsed, folded, or too ill-conditioned)"
            )
        todo.extend(patch.children())
    if todo:
        raise InvalidPatch("surface regularity certificate exhausted its bounded work budget")


def _bound(a: "_Cell", b: "_Cell", axes: list[npt.NDArray[np.float64]]) -> float:
    alo, ahi = a.control
    blo, bhi = b.control
    gap = _sub((alo.min(axis=0), ahi.max(axis=0)), (blo.min(axis=0), bhi.max(axis=0)))
    lower = _norm_lower(gap)
    for axis in axes:
        norm = _norm_upper((axis, axis))
        if not norm > 0.0:
            continue
        ap = [_dot((lo, hi), (axis, axis)) for lo, hi in zip(alo, ahi)]
        bp = [_dot((lo, hi), (axis, axis)) for lo, hi in zip(blo, bhi)]
        separation = max(
            0.0,
            float(_down(min(x[0] for x in ap) - max(x[1] for x in bp))),
            float(_down(min(x[0] for x in bp) - max(x[1] for x in ap))),
        )
        lower = max(lower, max(0.0, float(_down(separation / norm))))
    return lower


def _free_basis(
    p: npt.NDArray[np.float64], vertices: int, gradient: npt.NDArray[np.float64], tolerance: float
) -> tuple[npt.NDArray[np.float64], bool | np.bool_]:
    u, v = p
    if vertices == 4:
        free, strict = [], True
        for i, value in enumerate(p):
            if value == 0.0:
                strict &= gradient[i] > tolerance
            elif value == 1.0:
                strict &= gradient[i] < -tolerance
            else:
                free.append(np.eye(2)[:, i])
        return np.array(free).T.reshape(2, -1), strict
    if u == 0.0 and v == 0.0:
        return np.empty((2, 0)), bool(min(gradient) > tolerance)
    if u == 1.0:
        return np.empty((2, 0)), bool(
            gradient[0] < -tolerance and gradient[1] - gradient[0] > tolerance
        )
    if v == 1.0:
        return np.empty((2, 0)), bool(
            gradient[1] < -tolerance and gradient[0] - gradient[1] > tolerance
        )
    if u == 0.0:
        return np.array([[0.0], [1.0]]), bool(gradient[0] > tolerance)
    if v == 0.0:
        return np.array([[1.0], [0.0]]), bool(gradient[1] > tolerance)
    if math.fsum(p) == 1.0:
        return np.array([[1.0], [-1.0]]) / math.sqrt(2.0), bool(sum(gradient) < -2.0 * tolerance)
    return np.eye(2), True


def _derivatives(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    p: npt.NDArray[np.float64],
    exponent: int,
) -> tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, bool, str]:
    xa, ja, da, wa, dwa = _evaluate(a, p[:2])
    xb, jb, db, wb, dwb = _evaluate(b, p[2:])
    r = xa - xb
    distance = math.hypot(*r)
    if distance == 0.0:
        return None, None, False, "zero distance: no unit normal or regular distance Hessian"
    c = np.concatenate((wa, -wb))
    g = np.asarray(np.outer(c, r / distance), dtype=np.float64).ravel()
    j = np.column_stack((ja, -jb))
    _, parameter_gradient, parameter_hessian = _objective_terms(r, j, da, db)
    tolerance = (
        1024.0
        * np.finfo(float).eps
        * max(1.0, float(np.linalg.norm(parameter_hessian, ord=np.inf)))
    )
    ta, strict_a = _free_basis(p[:2], len(a), parameter_gradient[:2], tolerance)
    tb, strict_b = _free_basis(p[2:], len(b), parameter_gradient[2:], tolerance)
    t = np.zeros((4, ta.shape[1] + tb.shape[1]))
    t[:2, : ta.shape[1]], t[2:, ta.shape[1] :] = ta, tb
    if not (strict_a and strict_b) or np.linalg.norm(t.T @ parameter_gradient) > tolerance:
        return (
            g.reshape(-1, 3),
            None,
            False,
            "weak feature boundary or unresolved local stationarity",
        )
    reduced = t.T @ parameter_hessian @ t
    if len(reduced) and float(np.linalg.eigvalsh(reduced)[0]) <= tolerance:
        return g.reshape(-1, 3), None, False, "nonunique/ill-conditioned closest-parameter branch"
    dc = np.zeros((len(c), 4))
    dc[: len(a), :2], dc[len(a) :, 2:] = dwa, -dwb
    mixed = np.vstack([np.outer(r, dc[i]) + c[i] * j for i in range(len(c))]) @ t
    hq = np.kron(np.outer(c, c), np.eye(3))
    if len(reduced):
        hq -= mixed @ np.linalg.solve(reduced, mixed.T)
    hd = (hq - np.outer(g, g)) / distance
    with np.errstate(over="ignore", invalid="ignore"):
        hd = np.ldexp(0.5 * (hd + hd.T), -exponent)
    if not np.isfinite(hd).all():
        return g.reshape(-1, 3), None, False, "physical distance Hessian exceeds float64 range"
    return (
        g.reshape(-1, 3),
        hd,
        True,
        (
            "numerically resolved strict local feature branch; "
            "global uniqueness and derivative error are not certified"
        ),
    )


def patch_distance(
    a: npt.ArrayLike,
    b: npt.ArrayLike,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-8,
    max_nodes: int = 20000,
    max_depth: int = 48,
    derivatives: bool = True,
) -> "PatchDistance":
    """Return a global ``[lower, upper]`` distance certificate or raise.

    Finite triangular or bilinear quadrilateral surfaces must have
    certified nonvanishing normals. ``upper-lower <= atol+rtol*upper`` is
    the admission condition. Work and memory are bounded by ``max_nodes``;
    the exception on exhaustion carries the best partial result, with
    ``certified=False``.

    ``gradient`` is the selected envelope gradient in input vertex order.
    ``hessian`` is the exact analytic Schur-complement formula evaluated in
    float64, supplied only on a strict, nonsingular local feature chart.
    The distance certificate does not assert a unique global minimizer; at
    ties the selected gradient is not a claim of ordinary
    differentiability. Returned points are floating approximations
    reconstructed in the centered power-of-two frame. The outward distance
    interval, not subtraction of those approximate physical points, is the
    certificate.
    """
    try:
        if np.iscomplexobj(a) or np.iscomplexobj(b):
            raise InvalidPatch("surface coordinates must be real")
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidPatch("surface coordinates must be finite real arrays") from exc
    if any(
        x.ndim != 2 or x.shape not in ((3, 3), (4, 3)) or not np.isfinite(x).all() for x in (a, b)
    ):
        raise InvalidPatch("expected finite (3,3) triangle or (4,3) bilinear corner arrays")
    if not (
        math.isfinite(atol)
        and atol >= 0.0
        and math.isfinite(rtol)
        and rtol >= 0.0
        and atol + rtol > 0.0
    ):
        raise ValueError("distance tolerances must be finite, nonnegative, and not both zero")
    if (
        not isinstance(max_nodes, int)
        or max_nodes < 1
        or not isinstance(max_depth, int)
        or max_depth < 0
    ):
        raise ValueError("positive integer node budget and nonnegative integer depth are required")
    magnitude = float(max(np.max(np.abs(a)), np.max(np.abs(b))))
    if magnitude == 0.0:
        raise InvalidPatch("collapsed surfaces")
    outer_exponent = math.frexp(magnitude)[1]
    sa, sb = np.ldexp(a, -outer_exponent), np.ldexp(b, -outer_exponent)
    origin = sa[0].copy()
    ia: tuple[npt.NDArray[np.float64], ...] = _sub(
        _ldexp_interval(a, -outer_exponent), (origin, origin)
    )
    ib: tuple[npt.NDArray[np.float64], ...] = _sub(
        _ldexp_interval(b, -outer_exponent), (origin, origin)
    )
    extent = float(max(np.max(np.abs(sa - origin)), np.max(np.abs(sb - origin))))
    if not extent > 0.0:
        raise InvalidPatch("unresolved collapsed geometry")
    inner_exponent = math.frexp(extent)[1]
    exponent = outer_exponent + inner_exponent
    ia = _scale_interval(ia, -inner_exponent)
    ib = _scale_interval(ib, -inner_exponent)
    na, nb = np.ldexp(sa - origin, -inner_exponent), np.ldexp(sb - origin, -inner_exponent)

    def parameter(n: int) -> npt.NDArray[np.float64]:
        return (
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
            if n == 3
            else np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        )

    ca, cb = _Cell(ia, parameter(len(a))), _Cell(ib, parameter(len(b)))
    _regular_geometry(ca)
    _regular_geometry(cb)
    try:
        tolerance_absolute = math.ldexp(atol, -exponent)
    except OverflowError:
        tolerance_absolute = math.inf
    best, best_upper = np.r_[ca.midpoint(), cb.midpoint()], math.inf

    def candidate(p: npt.NDArray[np.float64], polish: bool = False) -> None:
        nonlocal best, best_upper
        p = _polish(na, nb, p) if polish else _project_pair(p, len(a), len(b))
        residual = _sub(_interval_evaluate(ia, p[:2]), _interval_evaluate(ib, p[2:]))
        upper = _norm_upper(residual)
        if upper < best_upper:
            best, best_upper = p.copy(), upper

    candidate(best, True)
    for pa, pb in itertools.product(ca.parameter, cb.parameter):
        candidate(np.r_[pa, pb], True)
    xa, ja, _, _, _ = _evaluate(na, best[:2])
    xb, jb, _, _, _ = _evaluate(nb, best[2:])
    axes: list[npt.NDArray[np.float64]] = [
        xa - xb,
        np.asarray(np.cross(ja[:, 0], ja[:, 1]), dtype=np.float64),
        np.asarray(np.cross(jb[:, 0], jb[:, 1]), dtype=np.float64),
    ]
    serial = itertools.count()
    queue = [(_bound(ca, cb, axes), next(serial), ca, cb)]
    nodes, lower, certified, refusal = 0, queue[0][0], False, ""
    while queue:
        lower = min(best_upper, queue[0][0])
        if best_upper - lower <= tolerance_absolute + rtol * best_upper:
            certified = True
            break
        if nodes >= max_nodes:
            refusal = "distance branch-and-bound exhausted max_nodes"
            break
        bound, _, left, right = heapq.heappop(queue)
        if bound >= best_upper:
            continue
        if max(left.depth, right.depth) >= max_depth:
            heapq.heappush(queue, (bound, next(serial), left, right))
            refusal = "distance branch-and-bound exhausted max_depth"
            break
        nodes += 1
        split_left = left.depth <= right.depth
        for child in (left if split_left else right).children():
            aa, bb = (child, right) if split_left else (left, child)
            candidate(np.r_[aa.midpoint(), bb.midpoint()])
            if nodes % 64 == 0:
                candidate(np.r_[aa.midpoint(), bb.midpoint()], True)
            xa = _evaluate(na, best[:2])[0]
            xb = _evaluate(nb, best[2:])[0]
            axis = xa - xb
            child_bound = _bound(aa, bb, [axis, *axes[1:]])
            if child_bound < best_upper:
                heapq.heappush(queue, (child_bound, next(serial), aa, bb))
    if not queue:
        lower, certified = best_upper, True
    # Select a stationary representative even when the interval evaluation
    # widths hide the last few ulps of objective decrease. Preserve the
    # search lower bound and explicitly enclose the returned representative
    # as well.
    polished = _polish(na, nb, best)
    polished_upper = _norm_upper(
        _sub(_interval_evaluate(ia, polished[:2]), _interval_evaluate(ib, polished[2:]))
    )
    if polished_upper <= best_upper + 32.0 * np.finfo(float).eps * max(1.0, best_upper):
        best, best_upper = polished, max(best_upper, polished_upper)
    if best_upper - lower > tolerance_absolute + rtol * best_upper:
        certified, refusal = (
            False,
            "returned candidate cannot meet tolerance after explicit rounding enclosure",
        )
    try:
        physical_lower = max(0.0, float(_down(math.ldexp(lower, exponent))))
        physical_upper = float(_up(math.ldexp(best_upper, exponent)))
    except OverflowError as exc:
        raise Indeterminate("physical distance exceeds float64 output range") from exc
    if not (math.isfinite(physical_lower) and math.isfinite(physical_upper)):
        raise Indeterminate("physical distance interval exceeds float64 output range")
    width_upper = (
        float(_up(physical_upper - physical_lower)) if physical_upper > physical_lower else 0.0
    )
    relative_lower = max(0.0, float(_down(rtol * physical_upper)))
    tolerance_lower = max(0.0, float(_down(atol + relative_lower)))
    if width_upper > tolerance_lower:
        certified, refusal = False, "physical distance rounding prevents the requested tolerance"
    wa, _ = _weights(len(a), best[:2])
    wb, _ = _weights(len(b), best[2:])
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        pa = np.ldexp(np.ldexp(_evaluate(na, best[:2])[0], inner_exponent) + origin, outer_exponent)
        pb = np.ldexp(np.ldexp(_evaluate(nb, best[2:])[0], inner_exponent) + origin, outer_exponent)
    if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
        raise Indeterminate("approximate closest-point reconstruction exceeds float64 range")
    gradient, hessian, regular, reason = (None, None, False, "derivatives not requested")
    if derivatives:
        gradient, hessian, regular, reason = _derivatives(na, nb, best, exponent)
    result = PatchDistance(
        physical_lower,
        physical_upper,
        best[:2].copy(),
        best[2:].copy(),
        wa,
        wb,
        pa,
        pb,
        gradient,
        hessian,
        regular,
        reason,
        nodes,
        certified,
    )
    if not certified:
        raise Indeterminate(refusal, result)
    return result
