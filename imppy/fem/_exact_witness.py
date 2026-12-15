"""Negative-only reference-point recovery for HEX controller trials.

This is not a cell acceptance test. The cached margin only locates
unresolved boxes at the original depth. Exact sign domains of each admitted
face locate negative rational points. A candidate becomes a witness only
after exact evaluation of the ORIGINAL start/end/reference vertex maps at
its represented binary64 reference point. No positive cell verdict is
produced.
"""

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from fractions import Fraction as Q
from itertools import pairwise, product
from typing import TYPE_CHECKING

from imppy.fem._exact_cell import (
    _HEX_INDICES,
    _axis_positive,
    _binary64,
    _coefficients,
    _determinant,
    _integerize,
    _primitive_remainder,
    _split_integer_axis,
)

if TYPE_CHECKING:
    from fractions import Fraction

    import numpy as np
    import numpy.typing as npt


def _trim(p: "Iterable[Fraction]") -> "tuple[Fraction, ...]":
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return tuple(p)


def _primitive(p: "Iterable[Fraction]") -> "tuple[Fraction, ...]":
    """Rescale positively, keeping exact Sturm signs and small content."""
    p = _trim(p)
    if not p:
        return p
    denominator = math.lcm(*(value.denominator for value in p))
    integers = [value.numerator * (denominator // value.denominator) for value in p]
    divisor = math.gcd(*integers)
    return tuple(Q(value // divisor) for value in integers)


def _value(p: "tuple[Fraction, ...]", x: "Fraction") -> "Fraction":
    result = Q(0)
    for coefficient in reversed(p):
        result = result * x + coefficient
    return result


def _divide(
    p: "tuple[Fraction, ...] | list[Fraction]", q: "tuple[Fraction, ...]"
) -> "tuple[tuple[Fraction, ...], ...]":
    """Return the exact polynomial quotient and remainder (ascending)."""
    p, q = list(_trim(p)), _trim(q)
    if not q:
        raise ZeroDivisionError("zero exact polynomial divisor")
    quotient = [Q(0)] * max(0, len(p) - len(q) + 1)
    while p and len(p) >= len(q):
        offset = len(p) - len(q)
        ratio = p[-1] / q[-1]
        quotient[offset] = ratio
        for j, coefficient in enumerate(q):
            p[offset + j] -= ratio * coefficient
        p = list(_trim(p))
    return _trim(quotient), tuple(p)


def _multiply(p: "tuple[Fraction, ...]", q: "tuple[Fraction, ...]") -> "tuple[Fraction, ...]":
    if not p or not q:
        return ()
    result = [Q(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i + j] += a * b
    return _primitive(result)


def _squarefree(p: "tuple[Fraction, ...]") -> "tuple[Fraction, ...]":
    p = _primitive(p)
    if len(p) < 2:
        return p
    derivative = tuple(i * p[i] for i in range(1, len(p)))
    a, b = p, _primitive(derivative)
    while b:
        a, b = b, _primitive_remainder(a, b)
    quotient, remainder = _divide(p, a)
    assert not remainder
    return _primitive(quotient)


def _sturm(p: "tuple[Fraction, ...]") -> "list[tuple[Fraction, ...]]":
    sequence = [p, _primitive(i * p[i] for i in range(1, len(p)))]
    while sequence[-1]:
        remainder = _primitive_remainder(sequence[-2], sequence[-1])
        if not remainder:
            break
        sequence.append(_primitive(-value for value in remainder))
    return sequence


def _variations(sequence: "list[tuple[Fraction, ...]]", x: "Fraction") -> int:
    signs = []
    for p in sequence:
        value = _value(p, x)
        if value:
            signs.append(value > 0)
    return sum(a != b for a, b in pairwise(signs))


def _unit_root_intervals(polynomial: "tuple[Fraction, ...]") -> "list[tuple[Fraction, ...]]":
    """Disjoint rational brackets for every distinct root strictly in(0,1).

    Exact bisection stops by algebraic root separation, not a numerical
    tolerance or an iteration cap. A discovered dyadic root is deflated
    once; there are at most ten roots in the face sign product. Each
    non-point bracket is strictly inside its root-isolating partition,
    leaving a nonempty rational gap representing each connected root-free
    interval.
    """
    p = _squarefree(polynomial)
    for endpoint in (Q(0), Q(1)):
        if len(p) > 1 and _value(p, endpoint) == 0:
            p, remainder = _divide(p, (-endpoint, Q(1)))
            assert not remainder
    rational: list[Q] = []
    while len(p) > 1:
        sequence = _sturm(p)
        partitions = [Q(0), *sorted(rational), Q(1)]
        pending = [
            (lo, hi, _variations(sequence, lo) - _variations(sequence, hi))
            for lo, hi in pairwise(partitions)
        ]
        brackets, found = [], None
        while pending:
            lo, hi, count = pending.pop()
            if not count:
                continue
            left_gap = right_gap = False
            while True:
                midpoint = (lo + hi) / 2
                if _value(p, midpoint) == 0:
                    found = midpoint
                    break
                left = _variations(sequence, lo) - _variations(sequence, midpoint)
                assert 0 <= left <= count
                if count > 1:
                    if left:
                        pending.append((lo, midpoint, left))
                    if count - left:
                        pending.append((midpoint, hi, count - left))
                    break
                if left:
                    hi, right_gap = midpoint, True
                else:
                    lo, left_gap = midpoint, True
                if left_gap and right_gap:
                    brackets.append((lo, hi))
                    break
            if found is not None:
                break
        if found is None:
            return sorted(brackets + [(x, x) for x in rational])
        p, remainder = _divide(p, (-found, Q(1)))
        assert not remainder
        p = _primitive(p)
        rational.append(found)
    return [(x, x) for x in sorted(rational)]


def _negative_face_points(face: "list[Fraction]") -> "Iterator[tuple[Fraction, Fraction]]":
    """Rational negative regions of one tensor-biquadratic on[0,1]^2.

    Boundary quadratics are handled exactly. In the interior, a quadratic
    a(v)u^2+b(v)u+c(v) can be negative away from its boundaries only when
    a>0, b<0<b+2a, and D=4ac-b^2<0. Roots of their degree<=10 product split
    v into all sign-invariant intervals. Zero-only/tangent sets may
    decline; they never create positive authority or a fabricated
    represented witness.
    """

    def minimum(values: "list[Fraction]") -> "tuple[Fraction, ...]":
        a, b, c = values
        candidates = [(a, Q(0)), (c, Q(1))]
        curvature, numerator = a - 2 * b + c, a - b
        if curvature > 0 and 0 < numerator < curvature:
            candidates.append((a - numerator * numerator / curvature, numerator / curvature))
        return min(candidates)

    for axis in range(2):
        for side in (0, 2):
            line = (
                [face[3 * side + j] for j in range(3)]
                if axis == 0
                else [face[3 * i + side] for i in range(3)]
            )
            value, at = minimum(line)
            if value <= 0:
                yield (Q(side, 2), at) if axis == 0 else (at, Q(side, 2))

    def power(values: "list[Fraction]") -> "tuple[Fraction, ...]":
        x, y, z = values
        return _trim((x, 2 * (y - x), x - 2 * y + z))

    a = power([face[6 + j] - 2 * face[3 + j] + face[j] for j in range(3)])
    b = power([2 * (face[3 + j] - face[j]) for j in range(3)])
    c = power(face[:3])
    r = _trim(
        tuple(
            (b[j] if j < len(b) else Q(0)) + 2 * (a[j] if j < len(a) else Q(0))
            for j in range(max(len(a), len(b)))
        )
    )
    # Preserve the RELATIVE scaling in 4ac-b^2; primitive rescaling of the
    # individual products here would change the polynomial's sign.
    coefficients = [Q(0)] * 5
    for i in range(3):
        for j in range(3):
            coefficients[i + j] += 4 * (a[i] if i < len(a) else Q(0)) * (
                c[j] if j < len(c) else Q(0)
            ) - (b[i] if i < len(b) else Q(0)) * (b[j] if j < len(b) else Q(0))
    delta = _trim(coefficients)
    if not all((a, b, r, delta)):
        return
    sign_product: tuple[Q, ...] = (Q(1),)
    for factor in (a, b, r, delta):
        sign_product = _multiply(sign_product, factor)
    roots = _unit_root_intervals(sign_product)
    previous = Q(0)
    for lo, hi in [*roots, (Q(1), Q(1))]:
        if previous < lo:
            v = (previous + lo) / 2
            av, bv = _value(a, v), _value(b, v)
            if av > 0 and bv < 0 < _value(r, v) and _value(delta, v) < 0:
                yield -bv / (2 * av), v
        previous = hi


def _face_proposals(
    values: "tuple[Fraction, ...]", lower: "tuple[Fraction, ...]", upper: "tuple[Fraction, ...]"
) -> Iterator[tuple[float, ...]]:
    """Propose negative sign regions on each existing monotone face.

    The exact face sign domains need no Hessian condition. Every
    represented proposal still requires the ORIGINAL reference/start/end
    determinant gate.
    """
    for axis in range(3):
        differences = []
        index: tuple[int, ...] | list[int]
        for index in _HEX_INDICES:
            if index[axis] < 2:
                following = list(index)
                following[axis] += 1
                differences.append(
                    values[following[0] * 9 + following[1] * 3 + following[2]]
                    - values[index[0] * 9 + index[1] * 3 + index[2]]
                )
        if min(differences) > 0:
            side = 0
        elif max(differences) < 0:
            side = 2
        else:
            continue
        other = [j for j in range(3) if j != axis]
        face = []
        for i, j in product(range(3), repeat=2):
            index = [0, 0, 0]
            index[axis], index[other[0]], index[other[1]] = side, i, j
            face.append(values[index[0] * 9 + index[1] * 3 + index[2]])
        for uv in _negative_face_points(face):
            point = [Q(0)] * 3
            point[axis] = lower[axis] if side == 0 else upper[axis]
            for j, value in zip(other, uv):
                point[j] = lower[j] + (upper[j] - lower[j]) * value
            yield tuple(float(value) for value in point)


def _search_hex(
    values: tuple[int, ...],
    actual: tuple[int, ...],
    lower: "tuple[Fraction, ...]",
    upper: "tuple[Fraction, ...]",
    depth: int,
    verified: Callable[[tuple[float, ...]], bool],
) -> tuple[float, ...] | None:
    """Search unresolved boxes for a point verified on the original map."""
    # The validated reference upper and nonnegative floor imply actual
    # margin >= cached margin everywhere (Bernstein partition of
    # unity). A cached-positive prune therefore cannot hide an actual
    # violation.
    if min(values) > 0 or _axis_positive(values):
        return None
    if depth == 0:
        # Sign components belong to the ORIGINAL vertex-defined margin,
        # not an enlarged negative region from reference uncertainty.
        # Uniform positive scaling preserves edge argmins, derivative
        # signs and primitive Sturm polynomials, hence canonical
        # points.
        point: tuple[float, ...] | None
        for point in _face_proposals(tuple(Q(value) for value in actual), lower, upper):
            if verified(point):
                return point
        return None
    middle = tuple((a + b) / 2 for a, b in zip(lower, upper))
    for halves in product((0, 1), repeat=3):
        child, physical = values, actual
        for axis, half in enumerate(halves):
            child = _split_integer_axis(child, axis, half)
            physical = _split_integer_axis(physical, axis, half)
        point = _search_hex(
            child,
            physical,
            tuple(middle[j] if halves[j] else lower[j] for j in range(3)),
            tuple(upper[j] if halves[j] else middle[j] for j in range(3)),
            depth - 1,
            verified,
        )
        if point is not None:
            return point
    return None


def negative_hex_point(
    reference: "list[list[float]] | npt.NDArray[np.float64] | tuple[tuple[float, ...], ...]",
    start: "Sequence[Sequence[float]] | npt.NDArray[np.float64]",
    current: "Sequence[Sequence[float]] | npt.NDArray[np.float64]",
    reference_coefficients: "Sequence[float] | npt.NDArray[np.float64]",
    scale: "Fraction | float",
    *,
    min_ratio: float,
    max_depth: int,
    reference_reserve: float | None = None,
) -> tuple[float, ...] | None:
    """Return a verified represented failing point, or None (UNKNOWN).

    Only the private controller consumes this helper. It does not modify a
    native witness/verdict, admit any endpoint, or change the ratio floor.
    Non-HEX and exceptional range decline. Malformed policy/shape is
    invalid.
    """
    if type(max_depth) is not int or not 0 <= max_depth <= 8:
        raise ValueError("invalid whole-cell witness depth")
    threshold, normalizer = float(min_ratio), float(scale)
    reserve = 0.0 if reference_reserve is None else float(reference_reserve)
    if not all(map(math.isfinite, (threshold, normalizer, reserve))):
        return None
    floor, normalization, tau = map(_binary64, (threshold, normalizer, reserve))
    if not 0 <= floor <= 1 or normalization == 0 or tau < 0:
        return None
    if len(current) != 8:
        return None
    if (
        len(reference) != 8
        or len(start) != 8
        or len(reference_coefficients) != 27
        or any(len(row) != 3 for vertices in (reference, start, current) for row in vertices)
    ):
        raise ValueError("invalid whole-cell witness geometry shape")
    if any(
        not math.isfinite(float(x))
        for vertices in (reference, start, current)
        for row in vertices
        for x in row
    ) or any(not math.isfinite(float(x)) for x in reference_coefficients):
        return None

    def convert(
        vertices: "Sequence[Sequence[float]] | npt.NDArray[np.float64]",
    ) -> "tuple[tuple[Fraction, ...], ...]":
        return tuple(tuple(_binary64(x) for x in row) for row in vertices)

    original, accepted, endpoint = (convert(x) for x in (reference, start, current))
    current_coefficients = _coefficients(endpoint, normalization)
    original_coefficients = _coefficients(original, normalization)
    reference_upper = tuple(_binary64(r) + tau for r in reference_coefficients)
    if any(r > upper for r, upper in zip(original_coefficients, reference_upper)):
        return None
    # These bounds locate candidates only. ORIGINAL vertices below own
    # proof. Clear each polynomial's positive common denominator once. The
    # two scales may differ: only their own signs are tested, never their
    # values against one another. The ORIGINAL vertex verifier remains
    # authoritative.
    margin = _integerize(
        tuple(c - floor * r for c, r in zip(current_coefficients, reference_upper))
    )
    actual_margin = _integerize(
        tuple(c - floor * r for c, r in zip(current_coefficients, original_coefficients))
    )

    def verified(point: tuple[float, ...]) -> bool:
        if any(not math.isfinite(x) or not -1.0 <= x <= 1.0 for x in point):
            return False
        represented = tuple(_binary64(x) for x in point)
        denominator = _determinant(original, represented)
        if denominator == 0:
            return False
        return (
            _determinant(accepted, represented) / denominator > floor
            and _determinant(endpoint, represented) / denominator <= floor
        )

    return _search_hex(margin, actual_margin, (Q(-1),) * 3, (Q(1),) * 3, max_depth, verified)
