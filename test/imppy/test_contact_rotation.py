"""Transport of a sticking spring through a finite change of normal."""

from dataclasses import replace
from functools import partial
from math import sqrt

import numpy as np
import numpy.typing as npt
import pytest
from _mesh_fixture import configuration
from mpi4py import MPI

from imppy.contact import tangent
from imppy.contact.kernels import cpp_kernels, python_kernels
from imppy.contact.law import (
    FrictionIncrementData,
    PreparedContactPoint,
    evaluate_prepared,
    material_spin_jacobian,
    normal_averaged_drive,
    objective_pair_kinematics,
)
from imppy.contact.state import slip_transport

_F64 = npt.NDArray[np.float64]
_Z = np.array([0.0, 0.0, 1.0])
_SLIP = np.array([1.0, 2.0, 0.0]) / 32.0
# The normal turns around the edge from z to (0,3/5,4/5).
_TURN = np.array([[1.0, 0.0, 0.0], [0.0, 0.8, 0.6], [0.0, -0.6, 0.8]])
_QUARTER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_OLD = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.125, 0.0, -0.125]])
_MOVE = np.array([0.125, -3.0 / 32.0, 0.0])


@pytest.mark.parametrize("cosine", [0.8, 0.0, -0.8])
def test_slip_and_average_drive(cosine: float) -> None:
    sine = sqrt(1.0 - cosine**2)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, cosine, sine], [0.0, -sine, cosine]])
    normal = rotation @ _Z
    slip = slip_transport(_SLIP, _Z, normal)
    np.testing.assert_allclose(slip, rotation @ _SLIP, rtol=0.0, atol=2.0e-16)
    assert abs(float(slip @ normal)) < 2.0e-16
    assert float(slip @ slip) == pytest.approx(float(_SLIP @ _SLIP), abs=2.0e-17)
    drive = normal_averaged_drive(_MOVE, _Z, normal)
    np.testing.assert_allclose(drive, (_MOVE + rotation @ _MOVE) / 2, rtol=0.0, atol=2.0e-16)
    # The Frobenius distance from identity is 2 sqrt(1 - cos).
    bound = tangent._normal_rotation_difference(
        tangent._interval_point([-sine, 0.0, 0.0]), tangent._interval_point(cosine)
    )
    exact = 2.0 * sqrt(1.0 - cosine)
    assert exact <= bound <= exact * (1.0 + 1.0e-13)


@pytest.mark.parametrize("branch", ["axis", "cosine"])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_exact_transport_cuts(branch: str, direction: int) -> None:
    # Let the interval straddle a cut, so the exact comparison must
    # resolve both adjacent floats and reject the cut itself.
    cut = 1.0e-12 if branch == "axis" else -0.999999
    lo = float(np.nextafter(cut, -np.inf))
    hi = float(np.nextafter(cut, np.inf))
    value = (lo, cut, hi)[direction + 1]
    if branch == "axis":
        normal = np.array([value, 0.0, 1.0])
        lower, upper, cosine = lo, hi, (1.0, 1.0)
    else:
        normal = np.array([sqrt(1.0 - value**2), 0.0, value])
        lower, upper, cosine = 0.001, 0.002, (lo, hi)
    if direction == 0:
        with pytest.raises(ValueError, match="CONTACT_FRICTION_TRANSPORT_UNRESOLVED"):
            tangent._normal_transport_rotation(_Z, normal, lower, upper, cosine)
    else:
        assert tangent._normal_transport_rotation(_Z, normal, lower, upper, cosine) == (
            direction > 0
        )


def _edge_point(rotation: _F64, endpoints: bool) -> tuple[PreparedContactPoint, _F64]:
    # The old and current closest points have different weights.
    # Rotate and translate the whole current state after relative motion.
    current = _OLD.copy()
    current[3] += _MOVE
    current = current @ rotation.T + np.array([2.0, -3.0, 1.0])
    weights = np.array([0.75, 0.25, 0.0])
    closest = weights @ current[:3]
    relative = current[3] - closest
    old_relative = _OLD[3] - weights @ _OLD[:3]
    history = FrictionIncrementData()
    vertices: list[int | np.int64] = [0, 1, 2]
    drive, slip, old_normal, frame = objective_pair_kinematics(
        vertices,
        current,
        current - _OLD,
        relative,
        relative - old_relative,
        _SLIP.copy(),
        _Z.copy(),
        (np.arange(3, dtype=np.int64), np.eye(3)),
        weights=weights,
        old_weights=np.array([0.875, 0.125, 0.0]),
        history=history,
        previous_coordinates=_OLD if endpoints else None,
        previous_relative=old_relative if endpoints else None,
    )
    point = PreparedContactPoint(
        node=3,
        face=0,
        vertices=vertices,
        weights=weights,
        normal=rotation @ _TURN @ _Z,
        position=current[3],
        closest=closest,
        displacement=drive,
        velocity=np.zeros(3),
        penetration=5.0 / 32.0,
        raw_penetration=5.0 / 32.0,
        normal_stiffness=1.0,
        new=False,
        onset_tau=0.0,
        old_gap=0.125,
        previous_face=0,
        previous_tracker=0,
        xieta=None,
        slip0=slip,
        normal0=old_normal,
        previous_cap=False,
        frame=frame,
        history=history,
    )
    return point, current


def _query_error_norm() -> float:
    """Differentiate the endpoint spring with the triangle fixed."""
    # The radial distance is 5/32. The normal derivative along the
    # turning direction t is -t/r. Only the query moves in this block.
    n = _TURN[:, 2]
    t = _TURN[:, 1]
    projector = np.eye(3) - np.outer(n, n)
    dprojector = -np.outer(t, n) - np.outer(n, t)
    drotation = np.column_stack([np.zeros(3), -n, t])
    # s = R s0 + P (I+R) d/2. Remove the instantaneous P term.
    turn = (
        drotation @ _SLIP
        + (dprojector @ (_MOVE + _TURN @ _MOVE) + projector @ drotation @ _MOVE) / 2
    )
    correction = projector @ (_TURN - np.eye(3)) / 2 + np.outer(turn, -t / (5.0 / 32.0))
    return float(np.linalg.norm(correction, ord=2))


@pytest.mark.parametrize("rotation", [np.eye(3), _QUARTER], ids=["translation", "quarter-turn"])
@pytest.mark.parametrize("endpoints", [False, True], ids=["increments", "endpoints"])
def test_edge_history_derivative_bound(rotation: _F64, endpoints: bool) -> None:
    point, current = _edge_point(rotation, endpoints)
    np.testing.assert_allclose(point.displacement, rotation @ _MOVE, atol=2.0e-16, rtol=0.0)
    np.testing.assert_allclose(point.slip0, rotation @ _SLIP, atol=2.0e-16, rtol=0.0)
    assert point.normal0 is not None
    np.testing.assert_allclose(point.normal0, rotation @ _Z, atol=2.0e-16, rtol=0.0)
    spin = material_spin_jacobian((0, 1, 2), current)
    history_error = partial(
        tangent._finite_history_error,
        point,
        current,
        None if endpoints else current - _OLD,
        spin,
        None,
        previous_coordinates=_OLD if endpoints else None,
    )
    error, chart = history_error(None)
    assert chart is not None
    assert set(error) == {0, 1, 2, 3}
    assert all(0.0 <= v < np.inf for v in error.values())
    assert error[3] >= _query_error_norm() > 0.0
    # The same chart and differential can serve this unchanged state.
    data, exponent, norms = chart
    key = (3, (0, 1, 2))
    reused, _ = history_error({key: (data, exponent)}, {key: norms})
    assert reused == error


def test_history_requires_accepted_kinematics_and_anchors() -> None:
    point, current = _edge_point(np.eye(3), True)
    spin = material_spin_jacobian((0, 1, 2), current)
    with pytest.raises(ValueError, match="completed-interval kinematics"):
        tangent._finite_history_error(point, current, None, spin, None, None)
    assert point.history is not None
    point.history.anchors = np.array([1, 2, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="original history anchors"):
        tangent._finite_history_error(point, current, current - _OLD, spin, None, None)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("gradient", [0.0, 16.0])
def test_edge_spring_and_damper(native: bool, gradient: float) -> None:
    """Check trial slip and the fixed-velocity geometric damping term."""
    point, current = _edge_point(_QUARTER, True)
    velocity = np.ones((4, 3))
    if gradient:
        velocity[1] += gradient * point.normal
        velocity[3] += (gradient / 4.0 - 1.0) * point.normal
    damping = 2.0
    point = replace(
        point,
        velocity=velocity[3] - point.weights @ velocity[:3],
        normal_damping_coefficient=damping,
    )
    cfg = configuration(MPI.COMM_SELF, scenario=dict(mu_fric=1.0))
    kernels = (cpp_kernels if native else python_kernels)()
    _, law = next(evaluate_prepared([point], cfg=cfg, kernels=kernels, kt=0.5))
    assert not law.sliding
    # Average the current projection and the rotated old-plane drive.
    n = _TURN[:, 2]
    average = (_MOVE + _TURN @ _MOVE) / 2.0
    expected = _QUARTER @ (_TURN @ _SLIP + average - (n @ average) * n)
    np.testing.assert_allclose(law.slip, expected, rtol=0.0, atol=2.0e-15)
    assert law.normal_damping_force == pytest.approx(damping if gradient else 0.0, abs=2.0e-15)

    spin = material_spin_jacobian((0, 1, 2), current)
    _, chart = tangent._finite_history_error(
        point, current, None, spin, None, None, previous_coordinates=_OLD
    )
    assert chart is not None
    nodes = [3, 0, 1, 2]
    weights = {3: 1.0, 0: 0.75, 1: 0.25, 2: 0.0}
    zero_rate = dict.fromkeys(nodes, 0.0)
    bounds = tangent._damping_position_matrix(
        point, law, velocity, nodes, weights, zero_rate, damping, 1.0, False, True, chart
    )
    np.testing.assert_array_equal(bounds, bounds.T)
    if gradient:
        # Moving the query by dx along the edge changes the interpolated
        # normal velocity by gradient*dx. The diagonal must cover it.
        assert np.all(np.isfinite(bounds)) and np.all(bounds >= 0.0)
        assert bounds[0, 0] >= damping * gradient
    else:
        np.testing.assert_array_equal(bounds, 0.0)


def test_onset_derivative_uses_the_two_original_depths() -> None:
    from imppy.contact.state import OnsetObservation

    point, _ = _edge_point(np.eye(3), False)
    # Equal gaps give tau=1/2. With unit tangential motion the
    # derivative is kt/(4 gap), even when gap**2 rounds to zero.
    for gap in (0.25, 2.0**-600, 2.0**-1023):
        obs = OnsetObservation(0, gap, point.face, point.weights, np.asarray(point.vertices))
        p = replace(
            point,
            new=True,
            observation=obs,
            onset_tau=0.5,
            raw_penetration=gap,
            displacement=np.array([1.0, 0.0, 0.0]),
        )
        upper = tangent._onset_fraction_coupling(p, 1.0)
        assert 0.25 <= upper * gap < 0.25 + 1e-14
        with pytest.raises(ValueError, match="inconsistent"):
            tangent._onset_fraction_coupling(replace(p, onset_tau=0.75), 1.0)
    with pytest.raises(ValueError, match="nonfinite contact onset"):
        tangent._onset_fraction_coupling(p, 16.0)
    with pytest.raises(ValueError, match="positive gap"):
        tangent._onset_fraction_coupling(replace(p, observation=None), 1.0)
    with pytest.raises(ValueError, match="positive contact"):
        tangent._onset_fraction_coupling(replace(p, onset_tau=1.0), 1.0)


def test_loaded_edge_comparison_and_fixed_support() -> None:
    point, x = _edge_point(np.eye(3), True)
    p = replace(point, history=None, normal_damping_coefficient=2.0)
    cfg = configuration(MPI.COMM_SELF, scenario=dict(mu_fric=1.0))
    _, law = next(evaluate_prepared([p], cfg=cfg, kernels=python_kernels(), kt=0.5))
    spin = material_spin_jacobian((0, 1, 2), x)
    envelope = partial(tangent.geometry_envelope, p, law, x, spin, {}, normal_force=law.spring)
    direct = envelope()
    prepared = tangent.prepare_closest_chart([0, 1, 2], p.weights, x, p.node, p.xieta)
    cached = envelope({(3, (0, 1, 2)): prepared})
    assert direct[0] == cached[0] == [0, 1, 2, 3]
    for a, b in zip(direct[1:], cached[1:], strict=True):
        assert a is not None and b is not None
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=1e-12)
    _, unloaded, _ = tangent.geometry_envelope(p, replace(law, friction=np.zeros(3)), x, spin, {})
    np.testing.assert_array_equal(unloaded, 0)
    compare = partial(
        tangent.complete_dual_bounds,
        law=law,
        coordinates=x,
        spin=spin,
        kn=1.0,
        kt=0.5,
        damping=2.0,
        mu=1.0,
        coupled=True,
        spring_only=False,
        frame_cache={},
        velocity=np.zeros_like(x),
    )
    free, fixed = np.ones(4), np.zeros(4)
    nodes, k, c, dt = compare(p, mass=free)
    assert nodes == [3, 0, 1, 2] and 0 < dt < np.inf
    assert min(k) >= 0 and c[0] >= 4 * sqrt(2)
    assert compare(p, mass=fixed)[3] == np.inf
    assert 0 < compare(p, mass=np.array([0.0, 0.0, 0.0, 1.0]))[3] < np.inf
    with pytest.raises(ValueError, match="mass"):
        compare(p, mass=-free)
    with pytest.raises(ValueError, match="spin"):
        compare(p, mass=free, spin=None)
    with pytest.raises(ValueError, match="velocities"):
        compare(p, mass=free, velocity=None)
    with pytest.raises(ValueError, match="spring-only"):
        compare(replace(p, new=True, onset_tau=0.5), mass=free)
