"""Closest points on regular and collapsed triangles."""

import math
from collections.abc import Callable

import numpy as np
import pytest

from imppy.contact import geometry, kernels

TRIANGLE = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])


@pytest.fixture(scope="module", params=["python", "native"])
def closest(request: pytest.FixtureRequest) -> Callable:
    bundle = kernels.python_kernels() if request.param == "python" else kernels.cpp_kernels(1)
    return bundle.face_closest_eval


@pytest.mark.parametrize(
    ("query", "weights", "tangential_distance"),
    [
        ([0.25, 0.75, 0.5], [0.5, 0.125, 0.375], 0.0),
        ([1.5, 1.5, -0.5], [0.0, 0.5, 0.5], math.sqrt(0.5)),
        ([-1.0, -0.5, 0.0], [1.0, 0.0, 0.0], math.sqrt(1.25)),
        ([0.5, 0.0, 0.0], [0.75, 0.25, 0.0], 0.0),
    ],
    ids=["interior", "edge", "vertex", "touching"],
)
@pytest.mark.parametrize("scale", [2.0**-400, 1.0, 2.0**400])
def test_triangle_projection(
    closest: Callable,
    query: list[float],
    weights: list[float],
    tangential_distance: float,
    scale: float,
) -> None:
    # Permute both the coordinate axes and the local connectivity. The
    # supplied normal, independent of edge order, defines the sign.
    for order, axis in (([0, 1, 2], 0), ([2, 1, 0], 1), ([1, 2, 0], 2)):
        vertices = np.roll(TRIANGLE[order], axis, axis=1) * scale
        normal = np.roll([0.0, 0.0, 1.0], axis)
        found, w, unit, point, gap, tangent, d2, params = closest(
            order, vertices, 4.0 * normal, np.roll(query, axis) * scale
        )
        assert list(found) == order and params is None
        np.testing.assert_array_equal(unit, normal)
        assert np.all(w >= 0) and sum(w) == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_allclose(w, np.array(weights)[order], rtol=0, atol=2e-14)
        np.testing.assert_allclose(
            point / scale, np.roll(np.array(weights) @ TRIANGLE, axis), rtol=0, atol=2e-14
        )
        np.testing.assert_allclose(
            [gap / scale, tangent / scale, d2 / scale**2],
            [query[2], tangential_distance, tangential_distance**2 + query[2] ** 2],
            rtol=0,
            atol=2e-14,
        )


@pytest.mark.parametrize(
    ("line", "query", "expected"),
    [
        ([0.0, 2.0, 1.0], [1.25, 1.0, 0.0], 1.25),
        ([2.0, 2.0, 0.0], [-1.0, 0.0, 1.0], 0.0),
        ([1.0, 1.0, 1.0], [0.5, 2.0, 0.0], 1.0),
        ([1.0, 1.0, 1.0], [1.0, 0.0, 0.0], 1.0),
    ],
)
def test_degenerate_triangle_projects_to_its_convex_hull(
    closest: Callable, line: list[float], query: list[float], expected: float
) -> None:
    vertices = np.zeros((3, 3))
    vertices[:, 0] = line
    _, w, _, point, _, _, d2, _ = closest([0, 1, 2], vertices, [0.0, 0.0, 1.0], query)
    # A degenerate face need not have unique barycentric coordinates.
    assert np.all(w >= 0) and sum(w) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(w @ vertices, [expected, 0.0, 0.0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(point, [expected, 0.0, 0.0], rtol=0, atol=1e-14)
    assert d2 == (query[0] - expected) ** 2 + query[1] ** 2 + query[2] ** 2


def test_translated_triangle_uses_local_residual(closest: Callable) -> None:
    # The exact edge foot (4/5,2/5,0) rounds to (3/4,1/2,0) after the
    # translation. Its rounded world position gives the wrong distance.
    origin = 2.0**50
    vertices = origin + np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
    query = origin + np.array([1.0, 0.0, 0.0])
    _, w, _, point, gap, tangential_distance, d2, _ = closest(
        [0, 1, 2], vertices, [0.0, 0.0, 1.0], query
    )
    np.testing.assert_allclose(w, [0.6, 0.4, 0.0], rtol=0, atol=1e-15)
    assert gap == 0.0 and d2 == pytest.approx(0.2, rel=1e-14)
    assert tangential_distance == pytest.approx(math.sqrt(0.2), rel=1e-14)
    assert np.dot(point - query, point - query) != d2


@pytest.mark.parametrize("bad_vertex", [False, True])
def test_triangle_rejects_nonfinite_input(closest: Callable, bad_vertex: bool) -> None:
    pts = TRIANGLE.copy()
    query = np.zeros(3)
    if bad_vertex:
        pts[1, 2] = np.inf
    else:
        query[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        closest([0, 1, 2], pts, [0.0, 0.0, 1.0], query)


@pytest.mark.parametrize("ordered", [True, False])
def test_triangle_rejects_unrepresentable_distance(
    closest: Callable, ordered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # All inputs are finite. Overflow can affect the subtraction,
    # its outward interval, or just the final squared distance.
    largest = np.finfo(float).max
    monkeypatch.setitem(geometry._CP_STATS, "unverified", 0)
    for z, height, reason in (
        (2.0**1020, -largest, "coordinate range"),
        (0.0, largest, "interval range"),
        (0.0, 2.0**520, "closest-point certificate"),
    ):
        vertices = TRIANGLE + np.array([0.0, 0.0, z])
        with np.errstate(over="ignore"), pytest.raises(RuntimeError, match=reason):
            closest([0, 1, 2], vertices, [0, 0, 1], [0, 0, height], assume_ordered=ordered)
    # Only the last query reaches the closest-point certificate.
    assert geometry._CP_STATS["unverified"] == 1
