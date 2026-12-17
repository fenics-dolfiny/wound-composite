"""Numerical limits and borrowed array contracts of native mechanics."""

import math
from importlib import import_module
from types import ModuleType

import numpy as np
import numpy.typing as npt
import pytest
from _coarse_fixture import projection
from _mesh_fixture import gmsh_hex_vertices

from imppy.regncontrol.kernels import cpp_kernels

_F64 = npt.NDArray[np.float64]


@pytest.fixture(scope="module")
def native() -> ModuleType:
    cpp_kernels(1)
    return import_module("imppy.regncontrol.cpp._regncontrol_cpp")


def _unaligned(values: _F64) -> _F64:
    raw = bytearray(values.nbytes + 1)
    view = np.ndarray(values.shape, dtype=np.float64, buffer=raw, offset=1)
    view[:] = values
    return view


def test_exact_wedge_and_tetrahedron_margins(native: ModuleType) -> None:
    # Twist a reference prism by mapping (r,s,z) to
    # (zr-s/2, zs+r/2, z). The determinant z^2+1/4 is smallest
    # halfway between the triangular faces. The tet has constant J.
    r, s = np.tile([[0, 1, 0], [0, 0, 1]], 2)
    z = np.repeat([-1, 1], 3)
    wedge = np.column_stack((z * r - s / 2, z * s + r / 2, z))
    tet = np.vstack([np.zeros(3), np.diag([1.0, 1.0, 0.25])])
    for cell, width in ((wedge, 9), (tet, 1)):
        args = _unaligned(cell), np.ones(width), 1.0
        assert native.exact_cell_positive(*args, min_ratio=math.nextafter(0.25, 0.0), max_depth=0)
        assert not native.exact_cell_positive(*args, min_ratio=0.25, max_depth=0)


def test_exact_geometry_validation(native: ModuleType) -> None:
    cube, coefficients = 2 * gmsh_hex_vertices() - 1, np.ones(27)
    with pytest.raises(ValueError, match="depth"):
        native.exact_cell_positive(cube, coefficients, 1.0, max_depth=2**80, min_ratio=0.5)
    with pytest.raises(ValueError, match="shape"):
        native.exact_cell_positive(cube, coefficients[None], 1.0, max_depth=0, min_ratio=0.5)
    find = native.exact_negative_hex_point
    for bad in (cube.ravel(), cube[:, :2]):
        with pytest.raises(ValueError, match="shape"):
            find(cube, cube, bad, coefficients, 1.0, min_ratio=0.5, max_depth=0)
    with pytest.raises(ValueError, match="shape"):
        native.cell_jacobians(cube, cube, np.zeros(3))
    initial = cube.copy()
    initial[0, 1] = np.nan
    assert find(cube, initial, cube, coefficients, 1.0, min_ratio=0.5, max_depth=0) is None


def test_velocity_alignment_and_mass_scaling(native: ModuleType) -> None:
    values, mask = np.array([3.0, 1.0]), np.ones(2, bool)
    packed = _unaligned(values)
    for velocity, acceleration in ((values, packed), (packed, values)):
        with pytest.raises(ValueError, match="must be aligned"):
            native.velocity_kick(velocity, acceleration, mask, 1.0)
        np.testing.assert_array_equal(velocity, [3, 1])
    # The two lanes peak at different nodes, so adding their individual
    # maxima would overestimate the combined maximum.
    inverse = np.array([1.0, 2.0])
    assert native.mass_scaled_maxima(packed, values[::-1], inverse) == (8, 3, 6)
    with pytest.raises(ValueError, match="lane rows"):
        native.mass_scaled_maxima(values, None, inverse[:1])


@pytest.mark.parametrize("scale", [2.0**-900, 2.0**900])
def test_gradient_bounds_survive_squaring_range(native: ModuleType, scale: float) -> None:
    # Norms 5s and s have sum 6s. Neither squared norm is representable.
    gradients = np.array([[[3, -4, 0], [0, 0, 1]]]) * scale
    args = gradients, np.array([[0, 1]]), np.array([0]), np.array([1 / scale])
    expected = np.array([30, 6]) * scale
    rows = native.nodal_gradient_bound(*args, 2)
    assert np.all(rows >= expected)
    np.testing.assert_allclose(rows, expected, rtol=4e-15, atol=0)


def test_assembled_overflow_is_local_to_the_affected_lane(native: ModuleType) -> None:
    gradients = np.tile([[1.0, 0, 0], [-1.0, 0, 0]], (2, 1, 1))
    vertices, point = np.array([[0, 1], [1, 2]]), np.arange(2)
    small, large = np.ones(2), np.full(2, 2.0**1022)
    pair, transform = native.nodal_gradient_bound_pair, np.tile(np.eye(3), (2, 1, 1))
    rows, other = pair(gradients, vertices, point, small, large, 3, transform)
    np.testing.assert_array_equal(rows, [2, 4, 2])
    assert other is None
    for bound, tail in ((native.nodal_gradient_bound, (3,)), (pair, (small, 3, transform))):
        with pytest.raises(FloatingPointError, match="gradient-bound rows"):
            bound(gradients, vertices, point, large, *tail)
        with pytest.raises(ValueError, match="vertex out of range"):
            bound(gradients, vertices + 1, point, small, *tail)
        with pytest.raises(ValueError, match="element out of range"):
            bound(gradients, vertices, point + 1, small, *tail)


def test_hyperelastic_weighted_mean_and_stiffness_range(native: ModuleType) -> None:
    # One point with J=1/2. Its weighted numerator rounds to zero,
    # but the mean is exactly J. The mass cancels the squared gradient
    # so the row is the pure bulk modulus contribution 3*(1-log J).
    unit, zero, eye = np.ones(1), np.zeros(1), np.eye(3)[None]
    mass = np.array([math.ulp(0.0)])
    grad = np.array([[[2.0**537, 0, 0]]])
    geometry = [[1, 1, 0.5]], eye, eye, grad, [[0]], [0]
    args = *geometry, unit, zero, unit / 2, zero, zero
    rows = native.element_stiffness(*args, mass, unit, unit, 1, hyper=True)
    np.testing.assert_allclose(rows, [3 * (1 + math.log(2))], rtol=3e-15, atol=0)
    with pytest.raises(ValueError, match="stiffness activity"):
        native.element_stiffness(*args, mass, unit, -unit, 1)
    with pytest.raises(ValueError, match="stiffness rows"):
        native.element_stiffness(*args, unit, unit, unit, 1)


def test_barrier_energy_over_many_active_points(native: ModuleType) -> None:
    n = 129
    values, frames = np.ones(n), np.tile(np.eye(3), (n, 1, 1))
    stretches = np.tile([1.0, 1.0, 0.5], (n, 1))
    args = stretches, frames, frames, values, values, values
    indices, _, energy, _, floors = native.barrier_fields(*args, 0.0, 1.0, 0.25, 1.0)
    np.testing.assert_array_equal(indices, np.arange(n))
    assert floors == 0 and energy == pytest.approx(n * math.log(2) / 4, rel=1e-14)
    with pytest.raises(ValueError, match="barrier parameters"):
        native.barrier_fields(*args, 0.0, 1.0, 1.0, 1.0)


def test_skew_corner_face_and_unrepresentable_tangent(native: ModuleType) -> None:
    # The face edges (1,0) and (2,1) require pivoting. The projected
    # foot has barycentric weights 1/2, 1/4, 1/4. Both forces fit,
    # but the second tangent K/(1/2)^2 exceeds the binary64 range.
    coords = np.array([[0.75, 0.25, 0.125], [0, 0, 0], [1, 0, 0], [2, 1, 0]])
    stiffness = np.array([4.0, 2.0**1022])
    args = np.stack([coords, coords]), np.ones(2), np.ones(2), stiffness
    forces, rows, _, status = native.corner_force_pairs(*args, 0.25)
    np.testing.assert_array_equal(forces[:, :, 2], stiffness[:, None] / 4 * [1, -0.5, -0.25, -0.25])
    np.testing.assert_array_equal(status, [2, 2 | 4])
    assert np.isfinite(rows[0]).all() and np.isposinf(rows[1]).all()
    with pytest.raises(ValueError, match="activation ratio"):
        native.corner_force_pairs(*args, 0.0)


def test_corner_screen_checks_padded_vertices(native: ModuleType) -> None:
    displacement = np.zeros(12)
    gradient = np.zeros((1, 1, 4, 3))
    with pytest.raises(ValueError, match="invalid corner batch"):
        native.corner_candidates(displacement, gradient[0], [[0, 1, 2, 3]], [1], [0], 0.5)
    with pytest.raises(ValueError, match="corner vertex out of range"):
        native.corner_candidates(displacement, gradient, [[0, 1, 2, -1]], [1], [0], 0.5)


def test_hourglass_rejects_bad_active_data_only(native: ModuleType) -> None:
    cube = 2 * gmsh_hex_vertices() - 1
    x, y, _ = cube.T
    modes = (x * y)[None]
    displacement = np.zeros(24)
    one = np.ones(1)
    args = np.arange(8)[None], cube[None], cube[None] / 8, 8 * one, modes
    force, rows = native.hourglass_viscous_force, native.hourglass_viscous_rows
    with pytest.raises(ValueError, match="velocity must match"):
        force(*args, one, one, displacement, displacement[:-1])
    for bad, message in (
        (displacement[:-1], "array layout"),
        (_unaligned(displacement), "aligned"),
        (np.full(24, np.nan), "nonfinite active"),
        (-cube.T.ravel(), "singular"),
    ):
        with pytest.raises(ValueError, match=message):
            rows(*args, one, one, bad)
    for base, activity, message in (
        (one, 2 * one, "activity"),
        (-one, one, "reference coefficient"),
        (2.0**1023 * one, one, "damping coefficient"),
    ):
        with pytest.raises(ValueError, match=message):
            rows(*args, base, activity, displacement)
    huge = args[0], args[1] * 2.0**400, *args[2:]
    with pytest.raises(ValueError, match="unrepresentable active"):
        rows(*huge, one, one, displacement)
    np.testing.assert_array_equal(rows(*huge, one, np.zeros(1), displacement), 0.0)


def test_impulse_aliases_rejected_before_copy_or_write(native: ModuleType) -> None:
    problem = projection()
    prepared = problem["workspace"]
    v, rows, group = problem["initial"], problem["packed"], np.arange(3)
    before, lam = v.copy(), np.zeros(3)
    with pytest.raises(ValueError, match="aliased"):
        prepared.sweep(0, v, v[:3], 1.0)
    with pytest.raises(ValueError, match="aliased"):
        prepared.row_product(v, v[-3:])
    with pytest.raises(ValueError, match="relaxation"):
        prepared.sweep(0, v, lam, 2.0)
    # Even though the strided input would be copied on conversion, the
    # borrowed fixed operator must survive an update of v.
    with pytest.raises(ValueError, match="overlaps fixed"):
        native.impulse_sweep(*rows, group, v, memoryview(v[::-1]), lam)
    inv = problem["inverse_mass"]
    with pytest.raises(ValueError, match="base count"):
        native.impulse_pair_sweep(*rows, group, group, 4, v, inv, lam)
    with pytest.raises(ValueError, match="row data"):
        native.PreparedImpulse(*rows, inv, group, 3, [group], -np.ones(3), lam, 1e-8)
    np.testing.assert_array_equal(v, before)
    np.testing.assert_array_equal(lam, 0)


def test_coarse_assembly_rejects_unstable_or_aliased_inputs_before_writes(
    native: ModuleType,
) -> None:
    order, keys = np.arange(2), np.zeros(2, np.int64)
    reversed_order = order[::-1].copy()
    parent, labels = np.full(2, -1), np.full(2, -1)
    label = native.coarse_labels
    for bad, message in (
        ((order, keys, order, parent, order), "alias inputs"),
        ((order, keys, order, parent, parent), "disjoint"),
        ((order, keys, order, parent, labels[:1]), "shape mismatch"),
        ((order + 1, keys, order, parent, labels), "index out of range"),
        ((order, keys, reversed_order, parent, labels), "stable sorted"),
    ):
        with pytest.raises(ValueError, match=message):
            label(*bad)
    np.testing.assert_array_equal(order, [0, 1])
    np.testing.assert_array_equal(parent, -1)
    np.testing.assert_array_equal(labels, -1)

    offsets, columns, values = np.full(2, -1), np.full(2, -1), np.full(2, -1.0)
    weights = np.array([3.0, -2.0])
    for permutation, indices, data, message in (
        (order, order, weights[None], "require vectors"),
        (order[:1], order, weights, "shape mismatch"),
        (order, order + 1, weights, "index out of range"),
        (reversed_order, order, weights, "stable sorted"),
        (order, order, np.full(2, 2.0**1023), "nonfinite"),
    ):
        with pytest.raises(ValueError, match=message):
            native.coarse_csr_fill(keys, keys, permutation, indices, data, offsets, columns, values)
        for output in (offsets, columns, values):
            np.testing.assert_array_equal(output, -1)
    used = native.coarse_csr_fill(keys, keys, order, order, weights, offsets, columns, values)
    assert used == 1 and values[0] == 1.0 and columns[0] == 0
    np.testing.assert_array_equal(offsets, [0, 1])
