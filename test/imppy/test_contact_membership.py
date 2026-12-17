"""Certified membership of points in linear and warped cells."""

from importlib import import_module
from types import ModuleType

import numpy as np
import pytest
from _mesh_fixture import gmsh_hex_vertices

from imppy.contact import membership as m
from imppy.contact.kernels import cpp_kernels


@pytest.fixture(scope="module")
def native() -> ModuleType:
    cpp_kernels(1)
    return import_module("imppy.contact.cpp._contact_cpp")


@pytest.mark.parametrize(
    ("h", "lift", "expected"),
    [
        (5 / 16, 1 / 128, m.INSIDE),
        (5 / 16, -1 / 1024, m.INDETERMINATE),
        (-0.5, -0.25 + 2**-16, m.INSIDE),
    ],
)
def test_warped_hex_membership(native: ModuleType, h: float, lift: float, expected: int) -> None:
    # On the unit cube, with s = (u+v)/2 - h, the Jacobian determinant is
    # (31+2t)(u-v)^2/32 + (1+2t)(s^2+lift)/8. A fold at u=v=5/16
    # lies between sampled corners. For h=-1/2 the minimum is on an edge.
    u, v, t = gmsh_hex_vertices().T
    height = ((u - h) * (v - h) + lift) / 8
    cell = np.column_stack((u + t * (u - v), v - t * (u - v), u * v + t * height))
    # Image of (3/4, 1/4, 1/2) lies in a regular part in all three cases.
    point = [[1.0, 0.0, 3 / 16 + ((0.75 - h) * (0.25 - h) + lift) / 16]]
    verdict, minimum = native.hex_validity(cell[None], [0.125])
    assert minimum[0] == (h * h + lift) / 8
    # The edge minimum is positive but below the quality threshold.
    assert verdict[0] == (2 if h < 0 else 0)
    assert native.membership_classify_cells(point, cell[None])[0][0] == m.INSIDE
    codes, counters = native.membership_classify_body(cell, np.arange(8)[None], [8], [0.125], point)
    assert codes.tolist() == [expected]
    assert counters[6] == int(expected == m.INDETERMINATE)


@pytest.mark.parametrize(("ids", "ref"), [([0, 1, 3, 4], 1.0), ([0, 1, 3, 4, 5, 7], 0.5)])
def test_simplex_and_wedge_membership(native: ModuleType, ids: list[int], ref: float) -> None:
    # An exterior point in the vertex box violates the simplex constraint.
    # A reversed reference permits exclusion only. Translation is exact.
    cell = gmsh_hex_vertices()[ids] + 2**46
    points = 2**46 + np.array([[0.125, 0.125, 0.125], [0.75, 0.75, 0.75], [0, 0.375, 0.25]])
    corners = np.broadcast_to(cell, (3, *cell.shape))
    codes, boxes, causes = native.membership_classify_cells(points, corners, certify_inside=False)
    assert codes.tolist() == [m.INDETERMINATE, m.OUTSIDE, m.INDETERMINATE]
    assert causes.tolist() == [m.IMAGE, 0, m.BAND if len(ids) == 6 else 1]
    vertices = [list(range(len(ids))) + [-1] * (8 - len(ids))]
    for scale, first in ((ref, m.INSIDE), (-ref, m.INDETERMINATE)):
        args = (cell, vertices, [len(ids)], [scale], points)
        answers, counters = native.membership_classify_body(*args)
        assert answers.tolist() == [first, m.OUTSIDE, m.INDETERMINATE]
        assert list(counters[:7]) == ([1, 1, 1, 0, 1, 0, 0] if scale > 0 else [0, 1, 2, 2, 0, 0, 1])
        assert list(counters[7:]) == [max(boxes), sum(boxes)]
        uncounted, quiet = native.membership_classify_body(*args, count=False)
        np.testing.assert_array_equal(uncounted, answers)
        assert not any(quiet)


def test_collapsed_cell_budget(native: ModuleType) -> None:
    # Every reference box contains a preimage of the collapsed point.
    corners = np.zeros((2, 8, 3))
    codes, boxes, causes = native.membership_classify_cells([[0, 0, 0], [1, 0, 0]], corners)
    assert codes.tolist() == [m.INDETERMINATE, m.OUTSIDE]
    assert causes.tolist() == [m.BUDGET, 0]
    assert boxes.tolist() == [m.BOX_BUDGET + 1, 1]
