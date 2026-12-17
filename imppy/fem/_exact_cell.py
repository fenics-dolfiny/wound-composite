"""Exact positive-only completion of an unresolved whole-cell certificate.

The exact completion runs only on unresolved cells. Binary64 input
coordinates, signed normalization, supplied reference coefficients and its
uniform coefficient reserve are exact rational data here. No witness,
negative verdict, history, cache, communication or changed policy is
produced.

The two HEX proofs each visit at most (8**(max_depth+1)-1)//7 boxes;
reference positivity and the margin use the SAME original depth cap. Any
failed child immediately ends the positive proof. WEDGE uses at most three
exact quadratic minima per proof; TET is one constant sign per proof.
"""

import math
from collections.abc import Iterable, Sequence
from fractions import Fraction as Q
from itertools import pairwise, product
from typing import TYPE_CHECKING, TypeGuard

from imppy.cpp._exact_binary64 import binary64 as _binary64

if TYPE_CHECKING:
    from fractions import Fraction

    import numpy as np
    import numpy.typing as npt

_HEX_SIGNS = (
    (-1, -1, -1),
    (1, -1, -1),
    (1, 1, -1),
    (-1, 1, -1),
    (-1, -1, 1),
    (1, -1, 1),
    (1, 1, 1),
    (-1, 1, 1),
)
_HEX_INDICES = tuple(product(range(3), repeat=3))
_HEX_CORNERS = tuple(i * 9 + j * 3 + k for i, j, k in product((0, 2), repeat=3))


def _det3(a: Sequence[Q], b: Sequence[Q], c: Sequence[Q]) -> Q:
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _determinant(
    vertices: "tuple[tuple[Fraction | int, ...], ...]", point: "tuple[Fraction, ...]"
) -> "Fraction":
    """Return the exact vertex-defined map determinant at one point."""
    count = len(vertices)
    if count == 8:
        gradients: list[Sequence[Q]] = []
        for signs in _HEX_SIGNS:
            gradient = []
            for axis in range(3):
                value = Q(signs[axis], 8)
                for other in range(3):
                    if other != axis:
                        value *= 1 + signs[other] * point[other]
                gradient.append(value)
            gradients.append(gradient)
    elif count == 6:
        r, s, z = point
        shapes, dr, ds = (1 - r - s, r, s), (-1, 1, 0), (-1, 0, 1)
        gradients = [
            (
                Q(1, 2) * (1 + sign * z) * dr[j],
                Q(1, 2) * (1 + sign * z) * ds[j],
                Q(sign, 2) * shapes[j],
            )
            for sign in (-1, 1)
            for j in range(3)
        ]
    elif count == 4:
        # A linear tetrahedron has a constant edge-vector Jacobian.
        origin = vertices[0]
        a, b, c = ([Q(v[d] - origin[d]) for d in range(3)] for v in vertices[1:])
        return _det3(a, b, c)
    else:
        raise ValueError("the cell map requires 4, 6 or 8 vertices")
    jac = [
        [
            sum((vertex[c] * gradient[a] for vertex, gradient in zip(vertices, gradients)), Q(0))
            for a in range(3)
        ]
        for c in range(3)
    ]
    return _det3(*jac)


def _coefficients(
    vertices: "tuple[tuple[Fraction | int, ...], ...]", scale: "Fraction"
) -> "tuple[Fraction, ...]":
    count = len(vertices)
    if count == 4:
        return (_determinant(vertices, (Q(0),) * 3) / scale,)
    if count == 6:
        result: list[Q] = []
        for r, s in ((0, 0), (1, 0), (0, 1)):
            a, b, c = (_determinant(vertices, (Q(r), Q(s), Q(z))) / scale for z in (-1, 0, 1))
            result.extend((a, 2 * b - (a + c) / 2, c))
        return tuple(result)
    if (
        count == 8
        and isinstance(scale, (int, Q))
        and all(isinstance(x, (int, Q)) for row in vertices for x in row)
    ):
        return _hex_coefficients(vertices, scale)
    # Preserve the generic private helper's arithmetic for non-rational
    # data.
    values = [
        _determinant(vertices, tuple(Q(j - 1) for j in index)) / scale for index in _HEX_INDICES
    ]
    for axis in range(3):
        old = values[:]
        for index in _HEX_INDICES:
            if index[axis] == 1:
                low, high = list(index), list(index)
                low[axis], high[axis] = 0, 2

                def flat(p: tuple[int, ...] | list[int]) -> int:
                    return p[0] * 9 + p[1] * 3 + p[2]

                values[flat(index)] = 2 * old[flat(index)] - (old[flat(low)] + old[flat(high)]) / 2
    return tuple(values)


def _hex_coefficients(
    vertices: "tuple[tuple[Fraction | int, ...], ...]", scale: "Fraction"
) -> "tuple[Fraction, ...]":
    """Return the same 27 rational coefficients with integer arithmetic."""
    common = math.lcm(*(x.denominator for row in vertices for x in row))
    integer = [[x.numerator * (common // x.denominator) for x in row] for row in vertices]
    # Shape gradients sum to zero: this exact translation cannot change J.
    origin = integer[0]
    integer = [[x - origin[axis] for axis, x in enumerate(row)] for row in integer]
    values = []
    for index in _HEX_INDICES:
        point = tuple(j - 1 for j in index)
        # At this grid each Q1 gradient is grad/8, so J=J_int/(8*common).
        gradients = [
            [
                signs[axis]
                * (1 + signs[(axis + 1) % 3] * point[(axis + 1) % 3])
                * (1 + signs[(axis + 2) % 3] * point[(axis + 2) % 3])
                for axis in range(3)
            ]
            for signs in _HEX_SIGNS
        ]
        jac = [
            [
                sum(vertex[c] * gradient[a] for vertex, gradient in zip(integer, gradients))
                for a in range(3)
            ]
            for c in range(3)
        ]
        a, b, c = jac
        values.append(
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
    for axis in range(3):
        previous = values
        values = [2 * x for x in previous]
        for index in _HEX_INDICES:
            if index[axis] == 1:
                low, high = list(index), list(index)
                low[axis], high[axis] = 0, 2

                def flat(p: list[int] | tuple[int, ...]) -> int:
                    return p[0] * 9 + p[1] * 3 + p[2]

                values[flat(index)] = (
                    4 * previous[flat(index)] - previous[flat(low)] - previous[flat(high)]
                )
    # Each integer Bernstein transform adds a factor 2. Keep scale signed.
    denominator = 8 * (8 * common) ** 3 * scale.numerator
    return tuple(Q(x * scale.denominator, denominator) for x in values)


def _quadratic_minimum(a: "Fraction", b: "Fraction", c: "Fraction") -> "Fraction":
    """Exact minimum on[0,1] of one degree-two Bernstein polynomial."""
    lower = min(a, c)
    curvature = a - 2 * b + c
    numerator = a - b
    if curvature > 0 and 0 < numerator < curvature:
        lower = min(lower, a - numerator * numerator / curvature)
    return lower


def _quadratic_positive(a: int, b: int, c: int) -> bool:
    """Exact strict sign of the degree-two Bernstein minimum on[0,1].

    Positive endpoints are necessary. If b<0 the minimum is interior and
    its positive denominator leaves the sign of a*c-b*b. For b>=0 the
    Bernstein combination is strictly positive. No division is needed.
    """
    return a > 0 and c > 0 and (b >= 0 or a * c > b * b)


def _all_integers(values: Sequence[Q | int]) -> TypeGuard[Sequence[int]]:
    return all(isinstance(value, int) for value in values)


def _integerize(values: "Sequence[Fraction | int]") -> tuple[int, ...]:
    """Clear one positive common denominator without changing any sign."""
    if _all_integers(values):
        return tuple(values)
    denominator = math.lcm(*(value.denominator for value in values))
    return tuple(value.numerator * (denominator // value.denominator) for value in values)


def _primitive_integer_polynomial(
    values: "list[Fraction] | tuple[Fraction, ...]",
) -> tuple[int, ...]:
    """Trim and remove positive content, keeping a polynomial's sign."""
    values = list(values)
    while values and values[-1] == 0:
        values.pop()
    if not values:
        return ()
    integers = _integerize(values)
    content = math.gcd(*integers)
    return tuple(value // content for value in integers)


def _primitive_remainder(
    p: "list[Fraction] | tuple[Fraction, ...]", q: "list[Fraction] | tuple[Fraction, ...]"
) -> "tuple[Fraction, ...]":
    """Primitive rational remainder through positive integer rescalings.

    Multiplying each division step by abs(lc(q)) and removing only positive
    gcd content preserves every Sturm sign, including a negative divisor
    leading coefficient. Quotients and exact factor deflation use rational
    division separately.
    """
    remainder = list(_primitive_integer_polynomial(p))
    divisor = _primitive_integer_polynomial(q)
    if not divisor:
        raise ZeroDivisionError("zero exact polynomial divisor")
    lead = divisor[-1]
    while remainder and len(remainder) >= len(divisor):
        offset = len(remainder) - len(divisor)
        coefficient = remainder[-1] if lead > 0 else -remainder[-1]
        remainder = [abs(lead) * value for value in remainder]
        for j, value in enumerate(divisor):
            remainder[offset + j] -= coefficient * value
        while remainder and remainder[-1] == 0:
            remainder.pop()
        if remainder:
            content = math.gcd(*remainder)
            remainder = [value // content for value in remainder]
    return tuple(Q(value) for value in remainder)


def _split_axis(values: "tuple[Fraction, ...]", axis: int, half: int) -> "tuple[Fraction, ...]":
    result = list(values)
    other = [j for j in range(3) if j != axis]
    for i, j in product(range(3), repeat=2):
        index = [0, 0, 0]
        index[other[0]], index[other[1]] = i, j
        ids = []
        for k in range(3):
            index[axis] = k
            ids.append(index[0] * 9 + index[1] * 3 + index[2])
        a, b, c = (values[k] for k in ids)
        ab, bc = (a + b) / 2, (b + c) / 2
        middle = (ab + bc) / 2
        for k, value in zip(ids, (a, ab, middle) if half == 0 else (middle, bc, c)):
            result[k] = value
    return tuple(result)


def _split_integer_axis(values: tuple[int, ...], axis: int, half: int) -> tuple[int, ...]:
    """Integer de Casteljau: the entire result is four times the split."""
    result = [4 * value for value in values]
    other = [j for j in range(3) if j != axis]
    for i, j in product(range(3), repeat=2):
        index = [0, 0, 0]
        index[other[0]], index[other[1]] = i, j
        ids = []
        for k in range(3):
            index[axis] = k
            ids.append(index[0] * 9 + index[1] * 3 + index[2])
        a, b, c = (values[k] for k in ids)
        middle = a + 2 * b + c
        split = (4 * a, 2 * (a + b), middle) if half == 0 else (middle, 2 * (b + c), 4 * c)
        for k, value in zip(ids, split):
            result[k] = value
    return tuple(result)


def _axis_positive(values: tuple[int, ...]) -> bool:
    """Check an exact positive quadratic lower bound on one tensor axis."""
    for axis in range(3):
        other = [j for j in range(3) if j != axis]
        positive = True
        for i, j in product(range(3), repeat=2):
            index = [0, 0, 0]
            index[other[0]], index[other[1]] = i, j
            axis_coefficients = []
            for k in range(3):
                index[axis] = k
                axis_coefficients.append(values[index[0] * 9 + index[1] * 3 + index[2]])
            if not _quadratic_positive(*axis_coefficients):
                positive = False
                break
        # The other axes are nonnegative Bernstein combinations of these
        # nine quadratics. Their strictly positive minima bound the cell.
        if positive:
            return True
    return False


def _root_free_unit(coefficients: "list[Fraction] | tuple[Fraction, ...]") -> bool:
    """No interior roots of a nonzero degree<=5 rational polynomial."""

    def trim(p: "Iterable[Fraction]") -> "list[Fraction]":
        p = list(p)
        while p and p[-1] == 0:
            p.pop()
        return p

    p = trim(Q(value) for value in coefficients)
    if not p or len(p) > 6:
        return False
    # Boundary stationary points are already covered by the strict
    # face-edge minima. Remove their exact factors before counting interior
    # roots.
    while len(p) > 1 and p[0] == 0:
        p = p[1:]
    while len(p) > 1 and sum(p, Q(0)) == 0:
        quotient, value = [], p[-1]
        quotient.append(value)
        for coefficient in reversed(p[1:-1]):
            value += coefficient
            quotient.append(value)
        assert p[0] + value == 0
        p = list(reversed(quotient))
    if len(p) == 1:
        return True
    sequence = [p, [i * p[i] for i in range(1, len(p))]]
    while sequence[-1]:
        remainder = _primitive_remainder(sequence[-2], sequence[-1])
        if not remainder:
            break
        sequence.append([-value for value in remainder])

    def variations(at_one: bool) -> int:
        signs = []
        for p in sequence:
            value = sum(p, Q(0)) if at_one else p[0]
            if value:
                signs.append(1 if value > 0 else -1)
        return sum(a != b for a, b in pairwise(signs))

    # The remaining endpoints are nonroots. Sturm counts distinct interior
    # roots, including even multiplicities, without a numerical estimate.
    return variations(False) == variations(True)


def _positive_quartic_unit(coefficients: "list[Fraction]") -> bool:
    """Exact strict positivity of a degree<=4 rational polynomial."""
    p = [Q(value) for value in coefficients]
    while p and p[-1] == 0:
        p.pop()
    return bool(p and len(p) <= 5 and p[0] > 0 and sum(p, Q(0)) > 0 and _root_free_unit(p))


def _positive_stationary_free_face(face: "list[Fraction]") -> bool:
    """Positive edges and no possible interior critical point on[0,1]^2."""
    for axis in range(2):
        for side in (0, 2):
            line = (
                [face[3 * side + j] for j in range(3)]
                if axis == 0
                else [face[3 * i + side] for i in range(3)]
            )
            if _quadratic_minimum(*line) <= 0:
                return False

    def power(p: "Sequence[Fraction]") -> "tuple[Fraction, ...]":
        return (p[0], 2 * (p[1] - p[0]), p[0] - 2 * p[1] + p[2])

    a = power([face[6 + j] - 2 * face[3 + j] + face[j] for j in range(3)])
    b = power([2 * (face[3 + j] - face[j]) for j in range(3)])
    c = power(face[:3])
    stationary = [Q(0)] * 6
    for i, j in product(range(3), repeat=2):
        for k in (1, 2):
            stationary[i + j + k - 1] += (
                4 * a[i] * a[j] * k * c[k] - 2 * a[i] * b[j] * k * b[k] + k * a[k] * b[i] * b[j]
            )
    # f=a(v)u²+b(v)u+c(v). Any interior critical point with a!=0
    # zeros 4a²c'-2abb'+a'b²; a=b=0 also zeros it. Thus a nonzero
    # root-free eliminant forces the compact-face minimum to an edge.
    # Cached reference rounding can make its degree five, not just four.
    return _root_free_unit(stationary)


def _positive_face_quartic(face: "list[Fraction]") -> bool:
    """Schur-complement positivity for one tensor-biquadratic face."""
    a: list[Q] | tuple[Q, ...] = [face[6 + j] - 2 * face[3 + j] + face[j] for j in range(3)]
    if min(a) <= 0:
        return False
    b: list[Q] | tuple[Q, ...] = [2 * (face[3 + j] - face[j]) for j in range(3)]
    c: list[Q] | tuple[Q, ...] = list(face[:3])

    def power(p: "Sequence[Fraction]") -> "tuple[Fraction, ...]":
        return (p[0], 2 * (p[1] - p[0]), p[0] - 2 * p[1] + p[2])

    a, b, c = power(a), power(b), power(c)
    h = [Q(0)] * 5
    for i, j in product(range(3), repeat=2):
        h[i + j] += 4 * a[i] * c[j] - b[i] * b[j]
    # f=a(v)(u+b(v)/(2a(v)))^2+h(v)/(4a(v)); this is a
    # sufficient bound for all real u, not a boundary theorem for detJ.
    return _positive_quartic_unit(h)


def _positive_monotone_face(values: "tuple[Fraction, ...]") -> bool:
    """Check an exact lower bound on one monotone tensor-quadratic box.

    A strict Bernstein gradient sign puts the minimum on a boundary face.
    The old convex midpoint/quartic bounds are tried first. Positive edges
    with no possible interior critical point also certify the full face.
    No stationary-point approximation is used.
    """
    for axis in range(3):
        differences = []
        index: tuple[int, ...] | list[int]
        for index in _HEX_INDICES:
            if index[axis] < 2:
                next_index = list(index)
                next_index[axis] += 1
                differences.append(
                    values[next_index[0] * 9 + next_index[1] * 3 + next_index[2]]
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
        yy = [2 * (face[6 + j] - 2 * face[3 + j] + face[j]) for j in range(3)]
        zz = [2 * (face[3 * i + 2] - 2 * face[3 * i + 1] + face[3 * i]) for i in range(3)]
        yz = [
            4
            * (
                face[3 * (i + 1) + j + 1]
                - face[3 * (i + 1) + j]
                - face[3 * i + j + 1]
                + face[3 * i + j]
            )
            for i, j in product(range(2), repeat=2)
        ]
        a, c, b = min(yy), min(zz), max(abs(x) for x in yz)
        determinant = a * c - b * b
        if a > 0 and c > 0 and determinant > 0:
            weights = (1, 2, 1)
            value = (
                sum(
                    (
                        face[3 * i + j] * weights[i] * weights[j]
                        for i, j in product(range(3), repeat=2)
                    ),
                    Q(0),
                )
                / 16
            )
            dy = sum(((face[6 + j] - face[j]) * weights[j] for j in range(3)), Q(0)) / 4
            dz = sum(((face[3 * i + 2] - face[3 * i]) * weights[i] for i in range(3)), Q(0)) / 4
            # Positive orthant Hessian minorant; the inverse has
            # nonnegative entries. These original proofs remain first.
            penalty = (c * dy * dy + 2 * b * abs(dy * dz) + a * dz * dz) / (2 * determinant)
            if value - penalty > 0:
                return True
        # The Schur-complement proof needs only its own positive quadratic
        # coefficient and quartic remainder. Full Hessian positivity is not
        # a prerequisite (for example, (u-v)^2+epsilon has rank-one
        # Hessian).
        if _positive_face_quartic(face):
            return True
        if _positive_stationary_free_face(face):
            return True
    return False


def _positive_hex(values: "Sequence[Fraction]", depth: int) -> bool:
    return _positive_integer_hex(_integerize(values), depth)


def _positive_integer_hex(values: tuple[int, ...], depth: int) -> bool:
    if min(values) > 0:
        return True
    # A nonpositive value at an actual corner precludes this strict proof;
    # it is NOT promoted into a physical negative witness by this routine.
    if any(values[i] <= 0 for i in _HEX_CORNERS):
        return False
    if _axis_positive(values):
        return True
    if depth == 0:
        # Every accumulated split scale is positive. The existing rational
        # face proofs are homogeneous, including their exact root
        # predicates.
        return _positive_monotone_face(tuple(Q(value) for value in values))
    for halves in product((0, 1), repeat=3):
        child = values
        for axis, half in enumerate(halves):
            child = _split_integer_axis(child, axis, half)
        if not _positive_integer_hex(child, depth - 1):
            return False
    return True


def _positive(values: "tuple[Fraction, ...] | tuple[int,...]", count: int, depth: int) -> bool:
    values = _integerize(values)
    if count == 8:
        return _positive_integer_hex(values, depth)
    if count == 6:
        # Affine triangle interpolation is a convex combination of the
        # three vertex quadratics. Their exact minima settle the full wedge
        # without taking any subdivision beyond the caller's depth cap.
        return all(_quadratic_positive(*values[j : j + 3]) for j in (0, 3, 6))
    return values[0] > 0


def cell_positive(
    coordinates: "list[list[float]] | npt.NDArray[np.float64]",
    reference_coefficients: "npt.NDArray[np.float64] | tuple[float, ...] | list[float]",
    scale: float,
    *,
    min_ratio: float,
    max_depth: int,
    reference_reserve: float | None = None,
) -> bool:
    """Prove the original whole-cell ratio predicate, else return False.

    None reserve means caller-supplied EXACT reference polynomial.
    Otherwise each exact reference coefficient lies in supplied
    coefficient+-reserve. Bernstein nonnegative partition of unity makes
    these polynomial lower/ upper bounds. Prove the lower reference
    positive and the exact current minus min_ratio times the UPPER
    reference positive, over the same cell.
    """
    if type(max_depth) is not int or not 0 <= max_depth <= 8:
        raise ValueError("invalid whole-cell certificate depth")
    threshold, normalizer = float(min_ratio), float(scale)
    reserve = 0.0 if reference_reserve is None else float(reference_reserve)
    if not all(map(math.isfinite, (threshold, normalizer, reserve))):
        return False
    ratio, normalization, tau = map(_binary64, (threshold, normalizer, reserve))
    if not 0 <= ratio <= 1 or normalization == 0 or tau < 0:
        return False
    count = len(coordinates)
    if count not in (4, 6, 8) or len(reference_coefficients) != {4: 1, 6: 9, 8: 27}[count]:
        raise ValueError("invalid whole-cell exact completion shape")
    if (
        any(len(row) != 3 for row in coordinates)
        or any(not math.isfinite(float(x)) for row in coordinates for x in row)
        or any(not math.isfinite(float(x)) for x in reference_coefficients)
    ):
        return False
    reference = tuple(_binary64(x) for x in reference_coefficients)
    if not _positive(tuple(x - tau for x in reference), count, max_depth):
        return False
    vertices = tuple(tuple(_binary64(x) for x in row) for row in coordinates)
    current = _coefficients(vertices, normalization)
    margin = tuple(c - ratio * (r + tau) for c, r in zip(current, reference))
    return _positive(margin, count, max_depth)
