"""Independent impulse and work checks for rigid contact constraints."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest
from _rigid_fixture import rigid_cube

from imppy.regncontrol.rigid import RigidFrame, RigidRuntime
from imppy.reporting.runtime import MomentumAccount

_DT = 0.125


def _correct(
    runtime: RigidRuntime, speed: float = 1.0
) -> tuple[RigidFrame, npt.NDArray[np.float64], MomentumAccount, float]:
    velocity = np.zeros(3 * runtime.n_vertices)
    velocity.reshape(3, -1)[2, :8] = speed
    frame = runtime.project_velocity(velocity)
    assert frame is not None
    momentum = MomentumAccount.build(runtime.nodal_mass, velocity)
    rhs = np.linspace(-2.0, 1.0, velocity.size)
    internal = np.linspace(0.5, 2.0, velocity.size)
    before = velocity.copy()
    impulse = runtime.apply_contact(
        frame, velocity, rhs_arr=rhs, internal_force=internal, dt_step=_DT, momentum=momentum
    )
    if runtime.pgs_fail[0] is None and np.any(velocity != before):
        # Both endpoint products must refer to this kick and timestep.
        delta = velocity - before
        expected = (_DT * float((rhs + internal) @ delta), _DT * float(internal @ delta), _DT)
        np.testing.assert_allclose(runtime.state.cross_term[0], expected, atol=2e-15, rtol=2e-14)
    return frame, velocity, momentum, impulse


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize(("x", "y"), [(0.0, 0.0), (0.5, 0.25)])
def test_normal_impulse_and_work(fixed: bool, x: float, y: float) -> None:
    """Stop approach at one point with both translation and rotation."""
    point = np.array([x, y, 0.75])
    body = rigid_cube(point[None, :], fixed=fixed)
    frame, velocity, momentum, impulse = _correct(body)
    assert body.pgs_fail[0] is None
    assert body.check_contact_velocity(frame, velocity, dt_step=_DT)
    # A unit impulse changes the normal speed by the inverse mass
    # plus the rotational compliance of the lever arm (x, y).
    inv_target = 0.0 if fixed else 0.5
    lam = 1.0 / (1.0 / 8 + (x * x + y * y) / 16 + inv_target)
    assert impulse == pytest.approx(-lam, abs=2e-14)
    omega = lam / 16 * np.array([-y, x, 0.0])
    expected = np.cross(omega, body.reference) + np.array([0.0, 0.0, 1.0 - lam / 8])
    actual = velocity.reshape(3, -1).T
    np.testing.assert_allclose(actual[:8], expected, atol=2e-14, rtol=0.0)
    np.testing.assert_allclose(actual[8], [0.0, 0.0, lam * inv_target], atol=2e-14, rtol=0.0)
    # Initial kinetic energy is 4 J. A stationary support does no work.
    loss = 4.0 - 0.5 * np.sum(actual[:8] ** 2) - np.sum(actual[8] ** 2)
    assert loss == pytest.approx(0.5 * lam, abs=2e-14)
    assert body.energy_transfers.kc == pytest.approx(loss, abs=2e-14)
    reaction = np.array([0.0, 0.0, -lam if fixed else 0.0])
    if fixed:
        assert body.state.kin["support_work"] == 0.0
        assert body.state.kin["support_impulse_z"] == pytest.approx(-lam, abs=2e-14)
    angular = np.cross(body.reference, actual[:8]).sum(axis=0) + np.cross(point, 2.0 * actual[8])
    np.testing.assert_allclose(angular, np.cross(point, reaction), atol=2e-14, rtol=0.0)
    momentum.accept()
    np.testing.assert_allclose(momentum.contact, [0.0, 0.0, -lam], atol=2e-14, rtol=0.0)
    np.testing.assert_allclose(momentum.support, [reaction, np.zeros(3)], atol=2e-14, rtol=0.0)
    np.testing.assert_allclose(
        momentum.local_momentum(velocity) - momentum.initial,
        [reaction, momentum.contact],
        atol=2e-14,
        rtol=0.0,
    )


def test_later_velocity_change_is_detected_without_second_impulse() -> None:
    body = rigid_cube(np.array([[0.25, 0.0, 0.75]]))
    frame, velocity, _, _ = _correct(body)
    assert body.check_contact_velocity(frame, velocity, dt_step=_DT)
    energy = body.energy_transfers.kc
    velocity[-1] -= 0.1
    changed = velocity.copy()
    assert not body.check_contact_velocity(frame, velocity, dt_step=_DT)
    failure = body.pgs_forensic[0]
    assert failure is not None and failure[:2] == ("KIN", "KIN_DC_INCOMPATIBLE")
    np.testing.assert_array_equal(velocity, changed)
    assert body.energy_transfers.kc == energy


def _symmetric_pair(sweeps: int | None = None) -> RigidRuntime:
    return rigid_cube(np.array([[0.5, 0.0, 0.75], [-0.5, 0.0, 0.75]]), sweeps=sweeps)


def test_coupled_rows_stop_at_common_speed() -> None:
    body = _symmetric_pair()
    frame, velocity, _, impulse = _correct(body)
    assert body.pgs_fail[0] is None
    assert body.check_contact_velocity(frame, velocity, dt_step=_DT)
    # Symmetry cancels rotation and the common speed is 8/(8+2+2).
    expected = np.zeros((3, 10))
    expected[2, :] = 2.0 / 3
    np.testing.assert_allclose(velocity, expected.ravel(), atol=1.0e-10, rtol=0.0)
    assert impulse == pytest.approx(-8.0 / 3, abs=1.0e-10)
    assert body.energy_transfers.kc == pytest.approx(4.0 / 3, abs=1.0e-10)
    assert body.state.kin["sweeps_max"] > 1


@pytest.mark.parametrize("fault", ["compliance", "velocity"])
def test_invalid_contact_row_leaves_velocity_and_work_intact(fault: str) -> None:
    body = _symmetric_pair()
    v = np.zeros(3 * body.n_vertices)
    v.reshape(3, -1)[2, :8] = 1.0
    frame = body.project_velocity(v)
    assert frame is not None
    assert body.check_contact_velocity(frame, v, dt_step=_DT)  # No planes yet.
    momentum = MomentumAccount.build(body.nodal_mass, v)
    if fault == "velocity":
        v[-1] = np.nan
    before = v.copy()
    zero = np.zeros_like(v)
    with patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve:
        if fault == "compliance":
            solve.return_value = np.full((3, 2), np.nan)
        assert (
            body.apply_contact(
                frame, v, rhs_arr=zero, internal_force=zero, dt_step=_DT, momentum=momentum
            )
            == 0.0
        )
    failure = body.pgs_forensic[0]
    assert failure is not None and failure[:2] == ("KIN", "KIN_INVALID_OPERATOR")
    assert ("row velocity" if fault == "velocity" else "diagonal") in failure[2]
    np.testing.assert_array_equal(v, before)
    np.testing.assert_array_equal(momentum.pending_contact, 0.0)
    assert body.energy_transfers.kc == 0.0


def test_rejected_sweep_books_no_impulse_or_energy() -> None:
    body = _symmetric_pair(sweeps=1)
    _, _, momentum, impulse = _correct(body)
    failure = body.pgs_forensic[0]
    assert failure is not None and failure[:2] == ("KIN", "KIN_PGS_NONCONVERGED")
    assert body.pgs_fail[0] == "KIN"
    assert body.state.kin["nonconverged"] == 1
    assert impulse == 0.0
    assert body.energy_transfers.kc == 0.0
    np.testing.assert_array_equal(momentum.pending_contact, 0.0)
    np.testing.assert_array_equal(momentum.pending_support, 0.0)


@pytest.mark.parametrize(("height", "speed"), [(1.25, 1.0), (0.995, 1.0), (0.75, -1.0)])
def test_exterior_shallow_or_separating_point(height: float, speed: float) -> None:
    body = rigid_cube(np.array([[0.0, 0.0, height]]))
    frame, velocity, momentum, impulse = _correct(body, speed)
    assert body.pgs_fail[0] is None
    assert body.check_contact_velocity(frame, velocity, dt_step=_DT)
    assert impulse == 0.0
    expected = np.zeros((3, 9))
    expected[2, :8] = speed
    np.testing.assert_array_equal(velocity, expected.ravel())
    assert body.energy_transfers.kc == 0.0
    np.testing.assert_array_equal(momentum.pending_contact, 0.0)


@pytest.mark.parametrize("scale", [2.0**-700, 1.0, 2.0**700])
def test_free_asymmetric_rotation(scale: float) -> None:
    from imppy.regncontrol.rigid import _torque_free_rotation

    inertia = np.diag([2.0, 3.0, 4.0])
    initial = np.array([1.0, 2.0, -3.0])
    path: list[tuple[np.ndarray, np.ndarray]] = []
    rotation, final = _torque_free_rotation(scale * inertia, scale * initial, 2.0, 1e-12, path=path)
    # A non-principal spin changes body momentum over several
    # substeps. The spatial momentum and rotational energy stay fixed.
    assert len(path) > 1 and not np.allclose(final / scale, initial)
    np.testing.assert_allclose(rotation @ (final / scale), initial, atol=1e-14)
    energy = initial @ np.linalg.solve(inertia, initial)
    assert (final / scale) @ np.linalg.solve(inertia, final / scale) == pytest.approx(
        energy, rel=2e-14
    )
    inverse, recovered = _torque_free_rotation(scale * inertia, final, -2.0, 1e-12)
    np.testing.assert_allclose(rotation @ inverse, np.eye(3), atol=2e-14)
    np.testing.assert_allclose(recovered / scale, initial, atol=2e-14)


def test_free_rotation_limits() -> None:
    from imppy.regncontrol.rigid import _torque_free_rotation

    spin = np.array([1.0, 0.0, 0.0])
    rotation, unchanged = _torque_free_rotation(np.eye(3), spin, 0, 1e-12)
    np.testing.assert_array_equal(rotation, np.eye(3))
    assert not np.shares_memory(spin, unchanged)
    for inertia in (np.zeros((3, 3)), np.diag([1.0, 1.0, -1.0]), np.triu(np.ones((3, 3)))):
        with pytest.raises(np.linalg.LinAlgError, match="invalid torque-free"):
            _torque_free_rotation(inertia, spin, 1, 1e-12)
    for speed, dt in ((1.0, np.nextafter(32.0, np.inf)), (1e300, 1e300)):
        with pytest.raises(np.linalg.LinAlgError, match="subdivision budget"):
            _torque_free_rotation(np.eye(3), speed * spin, dt, 1e-12)


def test_rigid_radial_curvature() -> None:
    runtime = rigid_cube(np.empty((0, 3)))
    radial = runtime.reference.T.ravel()
    # With unit masses and f_i = k r_i, the curvature is k times
    # the inertia tensor, so the mass-scaled eigenvalues are all k.
    assert runtime.force_curvature_bound((None, 1.0)) == 0
    for k in (2.0**-700, 1.0, 2.0**700):
        bound = runtime.force_curvature_bound((2 * k * radial, 1.0), (k * radial, -1.0))
        assert k <= bound <= k * (1 + 1e-12)
    with pytest.raises(ValueError, match="channel sign"):
        runtime.force_curvature_bound((radial, 0.0))
    with pytest.raises(ValueError, match="component-blocked"):
        runtime.force_curvature_bound((radial[:-1], 1.0))
    with pytest.raises(ValueError, match="nonfinite"):
        runtime.force_curvature_bound((np.full_like(radial, np.inf), 1.0))
    for trial in (radial[:-1], np.full_like(radial, np.nan)):
        velocity = radial.copy()
        with pytest.raises(ValueError, match="incoming rigid velocity"):
            runtime.project_velocity(velocity, incoming_velocity=trial)
        np.testing.assert_array_equal(velocity, radial)


def test_cube_midpoint_drift() -> None:
    from imppy.fem.fields import as_array

    body = rigid_cube(np.empty((0, 3)))
    spin = np.array([0.0, 0.0, 1.0])
    translation = np.array([0.25, -0.5, 1.0])
    v = (translation + np.cross(spin, body.reference)).T.flatten()
    u = as_array(body.displacement.vec)
    u[:] = _DT * v
    path: dict = {}
    assert body.project_pose(v, dt_step=_DT, trajectory=path)
    # Spherical inertia keeps the spin fixed. One midpoint step is
    # a Cayley rotation through 2 atan(dt/2), about the moving centre.
    angle = 2 * np.arctan(_DT / 2)
    c, s = np.cos(angle), np.sin(angle)
    radius = body.reference @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    np.testing.assert_allclose(
        body.reference + u.reshape(3, -1).T, radius + _DT * translation, atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(
        v.reshape(3, -1).T, translation + np.cross(spin, radius), atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(path["new_center"], _DT * translation)
    assert len(path["substeps"]) == 1 and body.state.pose["projection_events"] == 1
    assert abs(body.energy_transfers.artif) < 1e-13


@pytest.mark.parametrize("fault", ["step", "velocity", "readonly", "spin"])
def test_failed_rigid_drift_leaves_both_fields_intact(fault: str) -> None:
    from imppy.fem.fields import as_array

    body = rigid_cube(np.empty((0, 3)))
    dt = np.nan if fault == "step" else _DT
    v = np.cross([0, 0, 512 if fault == "spin" else 1], body.reference).T.astype(np.float64).ravel()
    u = as_array(body.displacement.vec)
    u[:] = _DT * v
    if fault == "velocity":
        v[0] = np.inf
    if fault == "readonly":
        v.setflags(write=False)
    initial = u.copy(), v.copy()
    path: dict = {}
    assert not body.project_pose(v, dt_step=dt, trajectory=path)
    np.testing.assert_array_equal((u, v), initial)
    assert not path and body.energy_transfers.artif == body.state.dissipation == 0
    assert not body.check_contact_velocity(None, v, dt_step=_DT)
    failure = body.pgs_forensic[0]
    assert failure is not None and failure[1] == "KIN_INVALID_OPERATOR"


def test_singular_rigid_projection_and_curvature() -> None:
    from imppy.fem.fields import as_array

    body = rigid_cube(np.empty((0, 3)))
    u = as_array(body.displacement.vec)
    radial = body.reference.T.ravel()
    v = radial.copy()
    with pytest.raises(ValueError, match="incoming rigid kinetic energy"):
        body.project_velocity(v, incoming_velocity=np.full_like(v, 1.0e200))
    with patch.object(np.linalg, "eigvalsh", side_effect=np.linalg.LinAlgError("failed")):
        assert body.project_velocity(v) is None
    with patch.object(np.linalg, "solve", side_effect=[np.zeros(3), np.full(3, np.nan)]):
        assert body.project_velocity(v, incoming_velocity=radial) is None
    failure = body.pgs_forensic[0]
    assert failure is not None and "incoming velocity projection" in failure[2]
    with (
        patch.object(np.linalg, "solve", side_effect=[np.zeros(3), np.full(3, 1e200)]),
        pytest.raises(ValueError, match="projected incoming"),
    ):
        body.project_velocity(v, incoming_velocity=radial)
    with pytest.raises(ValueError, match="curvature mass"):
        replace(body, masses=np.zeros_like(body.masses)).force_curvature_bound((radial, 1.0))
    # The curvature bound must independently check its whitening map.
    for corrupt, reason in ((np.linalg.LinAlgError(), "whitening"), (np.zeros((3, 3)), "residual")):
        with (
            patch.object(np.linalg, "solve", side_effect=[corrupt]),
            pytest.raises(ValueError, match=reason),
        ):
            body.force_curvature_bound((radial, 1.0))
    u[8:] = -radial[8:]  # All vertices now lie on a line.
    with pytest.raises(ValueError, match="inertia"):
        body.force_curvature_bound((radial, 1.0))
    assert body.project_velocity(v) is None
    u[0] = np.inf
    with pytest.raises(ValueError, match="geometry"):
        body.force_curvature_bound((radial, 1.0))
    assert body.projected_omega(np.full((3, 3), np.nan), np.zeros(3), "trial") is None
    np.testing.assert_array_equal(v, radial)
    assert body.state.dissipation == body.energy_transfers.artif == 0.0
