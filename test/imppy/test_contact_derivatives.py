"""Analytical force derivatives for a moving face and a fixed corner."""

from collections.abc import Iterator
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest

from imppy.contact import geometry, tangent
from imppy.contact.kernels import ContactKernels, cpp_kernels, python_kernels

_F64 = npt.NDArray[np.float64]
_TRIANGLE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
_SQUARE = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])


@pytest.fixture(params=["python", "native"])
def kernels(request: pytest.FixtureRequest) -> Iterator[ContactKernels]:
    with patch.dict(geometry._CP_STATS), patch.dict(geometry._FD_STATS):
        yield (python_kernels if request.param == "python" else cpp_kernels)()


def _flat_rows(weights: _F64, gradient: _F64, height: float, normal: _F64, force: _F64) -> _F64:
    """Differentiate the flat patch at the projection, without probes."""
    rows = np.zeros((len(weights) + 1, 3))
    for mode in np.eye(rows.size):
        # One unit motion of the query or one corner. Tilting the plane
        # shifts the projection by the signed height times its slope.
        motion = mode.reshape(rows.shape)
        slope = motion[1:, 2] @ gradient
        shift = motion[0, :2] - weights @ motion[1:, :2] + height * slope
        dw = gradient @ shift
        dn = -normal[2] * np.r_[slope, 0.0]
        # Rotate the normal load and project the fixed tangential load.
        df = (force @ normal) * dn - (force @ dn) * normal
        rows[0] += np.abs(df)
        rows[1:] += np.abs(np.outer(dw, force) + np.outer(weights, df))
    return np.asarray(rows.max(axis=1), dtype=np.float64)


@pytest.mark.parametrize("quad", [False, True])
@pytest.mark.parametrize(("scale", "side", "offset"), [(1.0, 1.0, 0.0), (0.125, -1.0, 2.0**30)])
def test_interior_force_rows(
    kernels: ContactKernels, quad: bool, scale: float, side: float, offset: float
) -> None:
    if quad:
        face = _SQUARE
        weights = np.full(4, 0.25)
        gradient = face[:, :2] / 4.0
    else:
        face = _TRIANGLE
        weights = np.array([0.5, 0.25, 0.25])
        gradient = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    height = -side * 0.125
    query = weights @ face + np.array([0.0, 0.0, height])
    normal = np.array([0.0, 0.0, side])
    force = 4.0 * normal + np.array([0.75, -0.5, 0.0])
    expected = _flat_rows(weights, gradient, height, normal, force) / scale
    rows = kernels.geometry_fd_rows(
        offset + scale * query,
        offset + scale * face,
        normal,
        2.0,
        force,
        (0.0, 0.0) if quad else None,
    )
    assert rows is not None
    np.testing.assert_allclose(rows, expected, rtol=2.0e-8, atol=0.0)


@pytest.mark.parametrize("distance", [0.5, 2.0**-10])
def test_corner_curvature(kernels: ContactKernels, distance: float) -> None:
    # The nearest vertex carries the full reaction. The radial unit
    # vector has derivative (I-n n^T)/distance. Moving either endpoint
    # gives an equal contribution to each of the two force rows.
    normal = np.array([0.6, 0.8, 0.0])
    rows = kernels.geometry_fd_rows(-distance * normal, _TRIANGLE, normal, 1.0, 3.0 * normal)
    expected = (
        6.0 / distance * float(np.linalg.norm(np.eye(3) - np.outer(normal, normal), ord=np.inf))
    )
    assert rows is not None
    np.testing.assert_allclose(rows, [expected, expected, 0.0, 0.0], rtol=2.0e-9, atol=1.0e-12)


def test_one_sided_edge(kernels: ContactKernels) -> None:
    # The limiting row is transverse to the edge. Moving the query or
    # the edge changes this component by the normal force over the gap.
    normal = np.array([0.0, 0.0, 1.0])
    before = geometry._FD_STATS["one_sided"]
    rows = kernels.geometry_fd_rows(
        np.array([0.5, 0.0, -0.125]), _TRIANGLE, normal, 1.0, 2.0 * normal
    )
    assert rows is not None
    assert geometry._FD_STATS["one_sided"] > before
    np.testing.assert_allclose(rows, [32.0, 16.0, 16.0, 0.0], rtol=2.0e-8, atol=1.0e-12)


@pytest.mark.parametrize(("height", "area"), [(0.0, 1.0), (-0.5, 0.0)])
def test_undefined_geometry_has_no_rows(
    kernels: ContactKernels, height: float, area: float
) -> None:
    normal = np.array([0.0, 0.0, 1.0])
    assert (
        kernels.geometry_fd_rows(np.array([0.25, 0.25, height]), _TRIANGLE, normal, area, normal)
        is None
    )


def test_invalid_closest_probe_cannot_supply_a_partial_tangent() -> None:
    from unittest.mock import Mock

    normal = np.array([0.0, 0.0, 1.0])
    query = np.array([0.25, 0.25, -0.5])
    base = geometry.face_closest_eval(range(3), _TRIANGLE, normal, query)
    invalid = (*base[:6], np.inf, None)
    for probes in ([invalid], [base, ArithmeticError(), base], [base, base, invalid]):
        closest = Mock(side_effect=probes)
        assert (
            geometry.geometry_fd_rows(query, _TRIANGLE, normal, 1.0, normal, closest_eval=closest)
            is None
        )
        assert closest.call_count == len(probes)
    assert geometry.geometry_fd_rows(query, _TRIANGLE * 0, normal, 1.0, normal) is None


def test_polygon_edge_and_projection_range(contact_ops: ContactKernels) -> None:
    # Split the upper edge. The closest point lies on the right edge,
    # with a 3:4 split between signed depth and in-plane offset.
    face = np.insert(_SQUARE, 3, [0.0, 1.0, 0.0], axis=0)
    query = np.array([5.0, -0.5, -3.0])
    _, w, _, point, gap, offset, d2, chart = contact_ops.face_closest_eval(
        list(range(5)), face, [0, 0, 1], query
    )
    np.testing.assert_array_equal(w, [0.0, 0.75, 0.25, 0.0, 0.0])
    np.testing.assert_array_equal(point, w @ face)
    assert (gap, offset, d2, chart) == (-3.0, 4.0, 25.0, None)
    for b, x, error in (
        (np.nan, 0, "finite"),
        (1e160, 1, "denominator"),
        (1e153, 1e160, "numerator"),
    ):
        with pytest.raises(ValueError, match=error):
            geometry._contact_segment_projection(np.zeros(3), np.full(3, b), np.full(3, x))


def test_two_sided_vertex_switch(kernels: ContactKernels) -> None:
    # At the origin, the two x probes enter different edges. For
    # either edge the projected x and y slopes have magnitude 1/2.
    # The retained vertex supplies unit y slope for the y probe.
    face = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
    normal = np.array([0.0, 0.0, 1.0])
    before = geometry._FD_STATS["both_sided"]
    rows = kernels.geometry_fd_rows(np.array([0.0, 0.0, -0.125]), face, normal, 1.0, 2.0 * normal)
    assert rows is not None
    assert geometry._FD_STATS["both_sided"] > before
    np.testing.assert_allclose(rows, [48.0, 48.0, 2.0, 2.0], rtol=3.0e-5, atol=0.0)


@pytest.mark.parametrize("face", [_TRIANGLE, _SQUARE])
def test_face_normal_and_signed_depth(face: _F64) -> None:
    weights = np.full(len(face), 1 / len(face))
    # A vanishing residual must not change the surface normal.
    for depth in (0.0, 0.125):
        xyz = np.vstack((face, weights @ face - [0.0, 0.0, depth]))
        prepared = tangent.prepare_closest_chart(range(len(face)), weights, xyz, len(face), None)
        for side in (-1.0, 1.0):
            direction = [0.0, 0.0, side]
            result = tangent.regular_interior_geometry(prepared, direction)
            assert result is not None
            np.testing.assert_array_equal(result[0], direction)
            assert result[1] == pytest.approx(side * depth)
        with pytest.raises(ValueError, match="orientation"):
            tangent.regular_interior_geometry(prepared, [1.0, 0.0, 0.0])


@pytest.mark.parametrize("face", [_TRIANGLE, _SQUARE, _TRIANGLE[:2]])
@pytest.mark.parametrize("corner", [False, True])
def test_one_sided_weight_envelope(face: _F64, corner: bool) -> None:
    """At an edge or vertex, include motion into the adjacent edge."""
    n = len(face)
    w = np.zeros(n)
    w[:2] = (1, 0) if corner else (0.5, 0.5)
    point = w @ face
    query = point - [0.0, 0.0, 0.125]
    prepared = tangent.prepare_closest_chart(range(n), w, np.vstack((face, query)), n, None)
    assert tangent.regular_interior_geometry(prepared, [0.0, 0.0, 1.0]) is None
    data, exponent = prepared
    bounds = tangent._differentiate_chart(data)
    # A unit displacement along the first edge transfers 1/L
    # of the reaction between its two ends.
    derivative = 1 / np.linalg.norm(face[1] - face[0])
    assert np.all(np.ldexp(bounds.weights[:2, -1], -exponent) >= derivative)
    assert np.ldexp(bounds.normal[-1], -exponent) >= 1 / 0.125
    at_zero, _ = tangent.prepare_closest_chart(range(n), w, np.vstack((face, point)), n, None)
    with pytest.raises(ValueError, match="zero closest distance"):
        tangent._differentiate_chart(at_zero)


def test_saddle_distance_hessian() -> None:
    # On (x,y,xy), half the squared distance to (0,0,h) has
    # eigenvalues 1-h and 1+h at the origin.
    face = _SQUARE.copy()
    face[:, 2] = face[:, 0] * face[:, 1]
    for h, failure in ((0.5, ""), (1.0, "nonregular"), (2.0, "not a minimum")):
        xyz = np.vstack((face, [0.0, 0.0, h]))
        if failure:
            with pytest.raises(ValueError, match=failure):
                tangent.prepare_closest_chart(range(4), np.full(4, 0.25), xyz, 4, (0.0, 0.0))
        else:
            chart, power = tangent.prepare_closest_chart(
                range(4), np.full(4, 0.25), xyz, 4, (0.0, 0.0)
            )
            assert 0 < np.ldexp(chart[2][0][3], 2 * power) <= 1 - h
            with pytest.raises(ValueError, match="outward normal"):
                tangent.regular_interior_geometry((chart, power), [np.nan, 0, 1])
    assert tangent._coercivity((-np.eye(1), -np.eye(1))) is None
    with pytest.raises(ValueError, match="nonfinite"):
        tangent._coercivity((np.eye(1), np.full((1, 1), np.inf)))


def test_tangent_scaling_limits() -> None:
    # The unscaled intermediate product overflows. The exact final
    # result is one. Preserve outward rounding on either side of unity.
    for exponent in (-900, 900):
        result = tangent.power_product(2.0**exponent, 2.0**exponent, -2 * exponent)
        assert 1.0 <= result <= 1.0 + 1e-15
    assert tangent.power_product(0, 1.0, 2000) == 0
    with pytest.raises(ValueError, match="nonfinite"):
        tangent.power_product(1.0, 1.0, 1024)
    with pytest.raises(ValueError, match="denominator"):
        tangent.div(1.0, 0.0)
    with pytest.raises(ValueError, match="nonfinite"):
        tangent.div(2.0**900, 2.0**-900)
    for scales, error in (([0.0] * 3, "degenerate"), ([2.0**900, 2.0**-900, 1.0], "unresolved")):
        with pytest.raises(ValueError, match=error):
            tangent.scaled_points(range(3), _TRIANGLE * scales)
    with pytest.raises(ValueError, match="normal denominator"):
        tangent.frame_envelope(range(3), _TRIANGLE * [1, 0, 0])
