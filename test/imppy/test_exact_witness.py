"""Analytical HEX8 maps for whole-cell bounds and violation searches."""

from collections.abc import Callable
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest
from _mesh_fixture import gmsh_hex_vertices

from imppy.contact.kernels import cpp_kernels as contact_kernels
from imppy.contact.kernels import python_kernels
from imppy.fem import _exact_witness
from imppy.fem.admissibility import CellAdmissibility
from imppy.regncontrol import cell_impulse, kernels

REFERENCE = 2 * gmsh_hex_vertices() - 1
FLOOR = 39 / 64 + 2.0**-13


def _search(native: bool) -> Callable[..., tuple[float, ...] | None]:
    if not native:
        return _exact_witness.negative_hex_point
    find = kernels.cpp_kernels(1).exact_negative_hex_point
    assert find is not None
    return find


def _warped(side: int) -> npt.NDArray[np.float64]:
    # Reflect both the reference and physical x axes for the opposite face.
    x, y, z = REFERENCE.T
    u, v, w = side * x, y - 0.25, z + 0.375
    a = (u + 1.5) / 4
    return np.column_stack((side * (u - v * w / 8), v + a * w, w + a * v))


def _ratio(side: int, point: tuple[float, ...]) -> Fraction:
    # Differentiate the manufactured map explicitly. J decreases toward
    # u=1. The quadratic in v,w is positive definite, with minimum 39/64
    # on that face at v=w=0. The reference determinant is identically 1.
    x, y, z = (Fraction(float(coord)) for coord in point)
    a = (side * x + Fraction(3, 2)) / 4
    v, w = y - Fraction(1, 4), z + Fraction(3, 8)
    return 1 - a * a + (v * v + w * w - 2 * a * v * w) / 32


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("depth", [0, 2])
def test_face_interior_reaches_controller(side: int, depth: int) -> None:
    end = _warped(side)
    assert all(_ratio(side, tuple(p)) > FLOOR for p in REFERENCE)
    assert _ratio(side, (side, 0.25, -0.375)) == Fraction(39, 64)
    guard = CellAdmissibility.from_connectivity(
        REFERENCE, np.arange(8).reshape(1, 8), contact_kernels(1), FLOOR, max_depth=depth
    )
    for bundle, calls in ((kernels.python_kernels(), 1), (kernels.cpp_kernels(1), 0)):
        trial = cell_impulse.CellImpulseTrial(
            guard, bundle, np.zeros(24), np.ones(1), np.ones(24), 1.0
        )
        velocity = (end - REFERENCE).T.ravel()
        with patch.object(
            _exact_witness, "negative_hex_point", wraps=_exact_witness.negative_hex_point
        ) as fallback:
            assert trial.refresh(velocity)
            assert fallback.call_count == calls
        assert trial.pending and len(trial.records) == 1
        (cell, x, y, z), (vertices, gradient, diagonal, target) = next(iter(trial.records.items()))
        assert cell == 0 and x == side and abs(y) < 1 and abs(z) < 1
        ratio = _ratio(side, (x, y, z))
        assert Fraction(39, 64) <= ratio <= FLOOR
        np.testing.assert_array_equal(vertices, np.arange(8))
        # At the identity the derivative of J is divergence. Its nodal
        # coefficients are the trilinear shape gradients at this point.
        factors = 1.0 + REFERENCE * [x, y, z]
        expected = REFERENCE * factors[:, [1, 2, 0]] * factors[:, [2, 0, 1]] / 8
        np.testing.assert_allclose(gradient, expected, rtol=0, atol=1e-14)
        # This map preserves the diagonal of the deformation gradient.
        rate = np.sum(gradient * (end - REFERENCE))
        assert abs(rate) < 1e-14
        assert diagonal == pytest.approx(np.sum(expected**2), rel=1e-14, abs=0)
        assert target == pytest.approx(float(1 - ratio), rel=1e-14)
        np.testing.assert_array_equal(velocity, (end - REFERENCE).T.ravel())


@pytest.mark.parametrize("native", [False, True])
def test_refine_warped_hex(native: bool) -> None:
    geometry = contact_kernels(1) if native else python_kernels()
    sides = (-1, 1)
    cells = np.stack([_warped(side) for side in sides])
    corners = [float(min(_ratio(side, tuple(p)) for p in REFERENCE)) for side in sides]
    assert min(corners) > FLOOR
    # At depth three y=1/4 is on a subdivision edge. Its minimum at
    # z=-3/8 is still between samples. A lower floor admits both cells
    # only if the reference uncertainty leaves a strict margin.
    safe = 39 / 64 - 2.0**-13
    for depth, floor, reserve, expected in (
        (2, FLOOR, [0.0, 0.0], [0, 0]),
        (3, FLOOR, [0.0, 0.0], [-1, -1]),
        (4, safe, [0.0, 2.0**-10], [1, 0]),
    ):
        verdict, minimum, points = geometry.cell_witness(
            cells, np.ones((2, 27)), np.ones(2), depth, floor, np.array(reserve)
        )
        np.testing.assert_array_equal(verdict, expected)
        np.testing.assert_allclose(minimum, corners, rtol=1e-14, atol=0)
        for side, status, point in zip(sides, expected, points, strict=True):
            if status == -1:
                assert np.all(np.abs(point) <= 1) and _ratio(side, tuple(point)) <= floor
            else:
                assert np.isnan(point).all()


@pytest.mark.parametrize("native", [False, True])
def test_edge_minimum_between_binary64_points(native: bool) -> None:
    # J = (3z + x/8)^2 + 1/4 - y/8 - x^2/64. Its minimum occurs
    # only at (x,y,z)=(+/-1,1,-/+1/24). No binary64 z realizes it.
    x, y, z = REFERENCE.T
    end = np.column_stack((3 * x * z + y / 2, y * (3 * z + x / 4) - x / 2, z))
    find = _search(native)
    minimum = 7 / 64
    # Rounding the stationary point must not produce a false violation
    # at equality. A strict positive margin cannot be proved either.
    geometry = contact_kernels(1) if native else python_kernels()
    status, _, points = geometry.cell_witness(end[None], np.ones((1, 27)), np.ones(1), 0, minimum)
    assert status[0] == 0 and np.isnan(points).all()
    args = REFERENCE, REFERENCE, end, np.ones(27), 1.0
    assert find(*args, min_ratio=minimum, max_depth=0) is None
    floor = float(np.nextafter(minimum, 1.0))
    point = find(*args, min_ratio=floor, max_depth=0)
    assert point is not None
    r, s, t = (Fraction(float(coord)) for coord in point)
    assert abs(r) == 1 and s == 1 and abs(t) < 1
    value = (3 * t + r / 8) ** 2 + Fraction(1, 4) - s / 8 - r * r / 64
    assert minimum < value <= floor


@pytest.mark.parametrize("native", [False, True])
def test_face_minimum_between_dyadic_roots(native: bool) -> None:
    # J decreases with x. On x=1 it is 3/4 + ((v-z/2)^2 + 3z^2/4)/64.
    # Minimizing in v lands on the boundary at z=-1 and exposes a
    # violation exactly between the two dyadic roots z=+/-1/4.
    x, y, z = REFERENCE.T
    v, a = y + 0.5, (x + 3) / 8
    end = np.column_stack((x - v * z / 8, v + a * z, z + a * v))
    floor = 0.75 + 3 / 4096
    point = _search(native)(
        REFERENCE, REFERENCE, end, np.ones(27), 1.0, min_ratio=floor, max_depth=0
    )
    assert point is not None
    r, s, t = point
    assert r == 1 and -1 < s < 1 and abs(t) <= 0.25
    assert 0.75 + ((s + 0.5 - t / 2) ** 2 + 0.75 * t**2) / 64 <= floor


@pytest.mark.parametrize("native", [False, True])
def test_subnormal_edge_minimizer(native: bool) -> None:
    # Add eps*(1+z)*(x-y) to X. Only two nodal entries change and
    # both start at zero. On the first edge x=-1, y=1 this gives
    # J = 3/16 - 3 eps/8 + eps*z/8 + (1+2 eps)*z^2/4.
    x, y, z = REFERENCE.T
    unit = float(np.nextafter(0.0, 1.0))
    eps = 7 * unit
    end = np.column_stack(
        ((x * z + y) / 2 + eps * (1 + z) * (x - y), y * (z / 2 + (x + 1) / 8) - x / 2, z)
    )
    point = _search(native)(
        REFERENCE, REFERENCE, end, np.ones(27), 1.0, min_ratio=3 / 16, max_depth=0
    )
    # The exact minimizer -eps/(4 + 8 eps) rounds to -2 grid steps.
    assert point == (-1.0, 1.0, -2 * unit)


@pytest.mark.parametrize("native", [False, True])
def test_cached_reference_cannot_authorize_violation(native: bool) -> None:
    find = _search(native)
    end = _warped(1)
    # Reference uncertainty cannot lower the actual ratio.
    assert (
        find(REFERENCE, REFERENCE, end, np.full(27, 2.0), 1.0, min_ratio=0.5, max_depth=0) is None
    )
    # The reserve must cover the reference error.
    low = np.full(27, 0.875)
    assert find(REFERENCE, REFERENCE, end, low, 1.0, min_ratio=FLOOR, max_depth=0) is None
    point = find(
        REFERENCE, REFERENCE, end, low, 1.0, min_ratio=FLOOR, max_depth=0, reference_reserve=0.125
    )
    assert point is not None and _ratio(1, point) <= FLOOR
    # The initial state must be above the floor.
    assert find(REFERENCE, end, end, np.ones(27), 1.0, min_ratio=FLOOR, max_depth=0) is None


def test_unresolved_cell_without_a_witness_stays_pending() -> None:
    guard = CellAdmissibility.from_connectivity(
        REFERENCE, np.arange(8).reshape(1, 8), contact_kernels(1), FLOOR, max_depth=0
    )
    trial = cell_impulse.CellImpulseTrial(
        guard, kernels.python_kernels(), np.zeros(24), np.ones(1), np.ones(24), 1.0
    )
    velocity = (_warped(1) - REFERENCE).T.ravel()
    with patch.object(_exact_witness, "negative_hex_point", return_value=None) as fallback:
        assert not trial.refresh(velocity, defer_unknown=True)
        assert trial.pending and not trial.records
        with pytest.raises(ValueError, match="DC_CELL_UNRESOLVED"):
            trial.refresh(velocity)
        assert fallback.call_count == 2
    assert trial.refresh(velocity) and len(trial.records) == 1


def test_sturm_intervals_exclude_endpoints_and_separate_repeated_roots() -> None:
    # x(x-1)(2x-1)^2(3x-1)(3x-2), in ascending powers.
    coefficients = (0, -2, 19, -70, 125, -108, 36)
    roots = _exact_witness._unit_root_intervals(tuple(map(Fraction, coefficients)))
    assert len(roots) == 3
    previous = Fraction(0)
    for (lo, hi), root in zip(roots, [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)], strict=True):
        assert previous < lo <= root <= hi < 1
        previous = hi


@pytest.mark.parametrize("depth", [-1, 9, True])
def test_reject_invalid_subdivision_depth(depth: int) -> None:
    with pytest.raises(ValueError, match="witness depth"):
        _exact_witness.negative_hex_point(
            REFERENCE, REFERENCE, REFERENCE, np.ones(27), 1.0, min_ratio=FLOOR, max_depth=depth
        )


def test_strict_cell_margin_with_reference_uncertainty() -> None:
    from imppy.fem._exact_cell import cell_positive

    native = kernels.cpp_kernels(1).exact_cell_positive
    assert native is not None
    for positive in (cell_positive, native):

        def check(reference: np.ndarray, reserve: float, ratio: float = 0.5) -> bool:
            return positive(
                REFERENCE, reference, 1.0, min_ratio=ratio, max_depth=0, reference_reserve=reserve
            )

        coeff = np.full(27, 1.5)
        # J = 1. At reserve 1/2 the upper reference reaches 2
        # exactly, so the strict margin vanishes at ratio 1/2.
        assert check(coeff, 0.5, np.nextafter(0.5, 0.0))
        assert not check(coeff, 0.5)
        assert not check(coeff, 1.5, 0.0)
        assert not check(coeff, -0.5)
        assert not check(coeff, np.inf)
        assert not check(np.full(27, np.nan), 0.0)
        with pytest.raises(ValueError):
            check(coeff[:-1], 0.0)


def test_open_interval_roots_and_exact_face_minima() -> None:
    from itertools import product

    from imppy.fem._exact_cell import _positive_hex, _root_free_unit

    # Endpoints of x(x-1)^2 are excluded. A double interior root
    # after multiplication by (2x-1)^2 must still be detected.
    assert _root_free_unit(list(map(Fraction, (0, 1, -2, 1))))
    assert not _root_free_unit(list(map(Fraction, (0, 1, -6, 13, -12, 4))))
    assert not _root_free_unit([Fraction(0)])
    # Degree-two Bernstein coefficients for x, u and v on [0,1]^3.
    # A=(2u-1)^2, B=(2v-1)^2. Each tensor has minimum zero at
    # x=0, u=v=1/2. Strict positivity requires the added margin.
    sq = (1, -1, 1)
    for coupling in (0, Fraction(1, 2)):
        values = tuple(
            Fraction(i, 2) + sq[j] + sq[k] + coupling * sq[j] * sq[k]
            for i, j, k in product(range(3), repeat=3)
        )
        assert not _positive_hex(values, 0)
        lifted = tuple(x + Fraction(1, 64) for x in values)
        assert _positive_hex(lifted, 0)
        assert _positive_hex(lifted, 1)


def test_hex_bernstein_values_and_polynomial_signs() -> None:
    from itertools import product

    from imppy.fem import _exact_cell as exact

    for side in (-1, 1):
        # The map has dyadic coefficients. Both coefficient builders
        # can represent its determinant exactly at this scale.
        xyz = tuple(map(tuple, _warped(side).tolist()))
        rational = tuple(tuple(Fraction(v) for v in x) for x in xyz)
        coeff = exact._coefficients(rational, Fraction(1))
        assert exact._coefficients(xyz, Fraction(1)) == coeff
        for p in ((side, 0.25, -0.375), (-0.5, 0.75, 0.5), (0.0, 0.0, 0.0)):
            u = [(Fraction(x) + 1) / 2 for x in p]
            basis = [((1 - v) ** 2, 2 * v * (1 - v), v**2) for v in u]
            value = sum(c * i * j * k for c, (i, j, k) in zip(coeff, product(*basis), strict=True))
            assert value == _ratio(side, p)
    with pytest.raises(ValueError, match="vertices"):
        exact._coefficients(rational[:-1], Fraction(1))
    with pytest.raises(ValueError, match="certificate depth"):
        exact.cell_positive(REFERENCE, np.ones(27), 1.0, min_ratio=0.1, max_depth=-1)
    # (x² - 2) mod (1 - x) is -1. Ignore trailing zeros only.
    zero = Fraction(0)
    polynomial = (Fraction(-2), zero, Fraction(1), zero)
    assert exact._primitive_remainder(polynomial, (Fraction(1), Fraction(-1), zero)) == (-1,)
    with pytest.raises(ZeroDivisionError, match="zero exact"):
        exact._primitive_remainder(polynomial, (zero, zero))
