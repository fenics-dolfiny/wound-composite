"""Geometric and modal damping for prescribed velocity fields."""

from collections.abc import Callable
from math import sqrt
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pytest

from imppy.fem.damping import geometric_point_values
from imppy.regncontrol.kernels import cpp_kernels

_F64 = npt.NDArray[np.float64]
_I64 = npt.NDArray[np.int64]
_Evaluate = Callable[..., tuple[_F64, ...]]
# Map a unit tetrahedron through unequal stretches and a quarter turn.
# J = 1/2, minimum stretch = 1/4. The rotation exposes transposed maps.
_F = np.array([[0.0, -1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.25]])
_COF = np.array([[0.0, -0.5, 0.0], [0.25, 0.0, 0.0], [0.0, 0.0, 2.0]])
_SHEAR = np.array([[0.0, 4.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


class _Points(NamedTuple):
    velocity: _F64
    vertices: _I64
    gp2el: _I64
    gradients: _F64
    cofactor: _F64
    determinant: _F64
    diagonal: _F64
    constants: _F64
    stretch: _F64
    activity: _F64
    weights: _F64


def _points(rate: _F64, count: int = 1) -> _Points:
    # v(x) = rate @ x plus a rigid translation. Density 2, wave speed
    # 4 and length 1 give bulk coefficients 1 and 1/2 for b1=.5, b2=2.
    reference = np.vstack([np.zeros(3), np.eye(3)])
    grad = np.vstack([-np.ones(3), np.eye(3)])
    return _Points(
        rate @ _F @ reference.T + 3.0,
        np.arange(4, dtype=np.int64)[None, :],
        np.zeros(count, dtype=np.int64),
        np.tile(grad, (count, 1, 1)),
        np.tile(_COF, (count, 1, 1)),
        np.full(count, 0.5),
        np.tile(np.diag(rate), (count, 1)),
        np.tile([2.0, 4.0, 1.0], (count, 1)),
        np.full(count, 0.25),
        np.full(count, 0.75),
        np.full(count, 1 / 6),
    )


@pytest.fixture(params=["python", "native"])
def evaluate(request: pytest.FixtureRequest) -> _Evaluate:
    if request.param == "python":
        return geometric_point_values
    native = cpp_kernels().geometric_points
    assert native is not None
    return native


# Both laws use the same mapped gradient. Activity times reference
# volume is 1/8, and the inverse mapping contributes denom squared / J.
def _check_geometry(
    evaluate: _Evaluate,
    rate: _F64,
    floor: float,
    controls: tuple[float, ...],
    inner: float,
    expected: tuple[float, float, float],
) -> None:
    points = _points(rate)
    denom = max(0.5, floor)
    points.diagonal[:] *= 0.5 / denom
    matrix, coefficient, diagnostics = evaluate(*points, floor, 2.0, *controls)
    np.testing.assert_array_equal(matrix[0], _COF / denom)
    np.testing.assert_allclose(coefficient, [0.25 * denom**2 * inner], rtol=2e-15)
    np.testing.assert_allclose(diagnostics, [*expected, -0.5], rtol=2e-15)


@pytest.mark.parametrize(
    ("rate", "floor", "inner", "pressure_trace_norm"),
    [
        # Cap the pressure law at |tr L|=2. Keep the full trace.
        pytest.param(
            -2 * np.eye(3), 0.25, 4 + 3 * (2 * sqrt(3) + 2), (4, 6, 2 * sqrt(3)), id="compression"
        ),
        pytest.param(np.eye(3), 0.25, 4 + sqrt(3), (2, 3, sqrt(3)), id="expansion"),
        # At floor 1, the mapped gradient halves and the bound includes
        # the absolute trace of that regularized gradient.
        pytest.param(-2 * np.eye(3), 1.0, 4 + 3 * (sqrt(3) + 3 + 2), (4, 3, sqrt(3)), id="floored"),
    ],
)
def test_bulk_geometry(
    evaluate: _Evaluate,
    rate: _F64,
    floor: float,
    inner: float,
    pressure_trace_norm: tuple[float, float, float],
) -> None:
    _check_geometry(evaluate, rate, floor, (0.5, 2.0), inner, pressure_trace_norm)


@pytest.mark.parametrize(
    ("rate", "floor", "c1", "c2", "inner", "stress_trace_norm"),
    [
        # Simple shear gives |dev D|^2 = gamma_dot^2/2. Below the floor
        # the rate contribution to the bound doubles at the reduced rate.
        pytest.param(_SHEAR, 0.25, 0.0, 0.5, 8 + 8 * sqrt(8), (8, 0, 4), id="shear"),
        pytest.param(_SHEAR, 1.0, 0.0, 0.5, 2 + 8 * sqrt(2), (2, 0, 2), id="floored-shear"),
        pytest.param(
            -np.eye(3), 0.25, 0.25, 0.0, 6 + 2 * sqrt(3), (6, 3, sqrt(3)), id="compression"
        ),
    ],
)
def test_strain_rate_geometry(
    evaluate: _Evaluate,
    rate: _F64,
    floor: float,
    c1: float,
    c2: float,
    inner: float,
    stress_trace_norm: tuple[float, float, float],
) -> None:
    _check_geometry(evaluate, rate, floor, (0.0, 0.0, c1, c2), inner, stress_trace_norm)


def test_deleted_point_cannot_poison_active_value(evaluate: _Evaluate) -> None:
    points = _points(np.eye(3), count=2)
    points.activity[0] = 0.0
    for field in (
        points.gradients,
        points.cofactor,
        points.determinant,
        points.diagonal,
        points.stretch,
    ):
        field[0] = np.nan
    matrix, coefficient, diagnostics = evaluate(*points, 0.25, 2.0, 0.5, 2.0)
    np.testing.assert_array_equal(matrix[0], 0.0)
    np.testing.assert_array_equal(matrix[1], 2.0 * _COF)
    np.testing.assert_allclose(coefficient, [0.0, (4.0 + sqrt(3.0)) / 16], rtol=2.0e-15)
    np.testing.assert_allclose(diagnostics, [2.0, 3.0, sqrt(3.0), -0.5], rtol=2.0e-15)


@pytest.mark.parametrize("count", [0, 2])
def test_empty_or_inactive_set_is_neutral(evaluate: _Evaluate, count: int) -> None:
    points = _points(_SHEAR, count)
    points.activity.fill(0.0)
    matrix, coefficient, diagnostics = evaluate(*points, 0.25, 2.0, 0.5, 2.0)
    np.testing.assert_array_equal(matrix, np.zeros((count, 3, 3)))
    np.testing.assert_array_equal(coefficient, np.zeros(count))
    np.testing.assert_array_equal(diagnostics, [0.0, 0.0, 0.0, -np.inf])


def test_deleted_point_still_requires_valid_connectivity(evaluate: _Evaluate) -> None:
    points = _points(_SHEAR)
    points.activity.fill(0.0)
    points.vertices[0, 0] = -1
    with pytest.raises(ValueError, match="out of range"):
        evaluate(*points, 0.25, 2.0, 0.5, 2.0)


@pytest.mark.parametrize("determinant", [0.0, -1.0, np.nan])
def test_invalid_live_volume(evaluate: _Evaluate, determinant: float) -> None:
    points = _points(_SHEAR)
    points.determinant[0] = determinant
    with pytest.raises(FloatingPointError, match="nonpositive determinant"):
        evaluate(*points, 0.25, 2.0, 0.5, 2.0)


def test_activity_and_controls_must_be_admissible(evaluate: _Evaluate) -> None:
    points = _points(_SHEAR)
    with pytest.raises(ValueError, match="controls"):
        evaluate(*points, 0.25, 0.0, 0.5, 2.0)
    points.activity[0] = np.nan
    with pytest.raises(ValueError, match="activity"):
        evaluate(*points, 0.25, 2.0, 0.5, 2.0)


def test_native_bulk_velocity_coefficient() -> None:
    native = cpp_kernels().geometric_points
    assert native is not None
    points = _points(-2.0 * np.eye(3), 2)
    points.activity[1] = 0.0
    points.determinant[1] = np.nan
    _, _, _, damping = native(*points, 0.25, 2.0, 0.5, 2.0, with_damping=True)
    # The clipped compression has viscosity slope 1 + 2*(1/2)*2.
    # Weight by activity, reference volume and determinant.
    np.testing.assert_array_equal(damping, [3.0 / 16.0, 0.0])
    with pytest.raises(ValueError, match="bulk viscosity alone"):
        native(*points, 0.25, 2.0, 0.0, 0.0, 0.25, 0.5, with_damping=True)
    with pytest.raises(ValueError, match="shapes"):
        native(*points._replace(velocity=points.velocity.T), 0.25, 2.0, 0.5, 2.0)
    points.gp2el[1] = 1
    with pytest.raises(ValueError, match="element out of range"):
        native(*points, 0.25, 2.0, 0.5, 2.0)


@pytest.mark.parametrize("mode", ["viscous", "native", "physical"])
def test_wedge_hourglass_work(mode: str) -> None:
    from imppy.regncontrol.hourglass import HourglassRuntime

    # Unit-volume triangular prism. This velocity is orthogonal to
    # every affine field. The modal projector multiplies it by six.
    base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    points = np.vstack((base, base + np.array([0, 0, 2])))
    gradient = np.tile([[-0.5, -0.5, 0], [0.5, 0, 0], [0, 0.5, 0]], (2, 1))
    gradient[:, 2] = np.repeat([-1 / 6, 1 / 6], 3)
    hg = HourglassRuntime.build(
        elverts=np.arange(6)[None, :],
        nvert=[6],
        offsets=[0, 1],
        weights=[1.0],
        gradN=gradient[None],
        mat_idx_el=[1],
        reference_coordinates=points,
        corners_by_ndof={6: points},
        rho_c_by_body={1: 8.0},
        coefficient=1.0,
        mode="physical" if mode == "physical" else "viscous",
        kernels=cpp_kernels(1) if mode == "native" else None,
        shear_modulus=[1.0],
        bulk_modulus=[1.0],
    )
    u, v, active = np.zeros(18), np.zeros(18), np.array([0.5])
    v[:6] = [1, -1, 0, -1, 1, 0]
    with pytest.raises(RuntimeError, match="nodal field"):
        hg.force(u, v, active, statuses=["DISTRIBUTED"])
    force, power, share = hg.force(u, v, active)
    np.testing.assert_allclose(force, -6 * v, atol=1e-14)
    np.testing.assert_allclose([power, share], [24, 24])
    np.testing.assert_allclose(hg.damping_rows(u, active), 6)

    from imppy.fem.forces import restore_hourglass, snapshot_hourglass

    snapshot = snapshot_hourglass(hg)
    # Deletion closes the interval with a zero right force.
    removed = np.zeros(1)
    final, power, share = hg.force(v / 8, v, removed)
    assert not final.any() and power == share == 0
    if mode == "physical":
        assert hg.viscous_work_local is not None
        np.testing.assert_allclose(hg.viscous_work_local, [1.5, 1.5])
        hg.force(v / 4, v, removed)
        assert not hg.viscous_work_local.any()
        restore_hourglass(hg, snapshot)
        hg.force(v / 8, v, removed)
        np.testing.assert_allclose(hg.viscous_work_local, [1.5, 1.5])


def test_linear_tetrahedron_has_no_hourglass_modes() -> None:
    from imppy.regncontrol import hourglass as hg

    points = np.vstack([np.zeros(3), np.eye(3)])
    grad = np.vstack([-np.ones(3), np.eye(3)])
    h = hg.hourglass_basis(points)
    assert h.shape == (0, 4)
    mean, volume = hg.uniform_gradient((np.array([1 / 6]), grad[None]))
    np.testing.assert_array_equal(mean, grad)
    weights = np.array([volume])
    force, power, scale, gamma = hg.viscous_forces(
        points[None], points[None], mean[None], weights, h, np.ones(1)
    )
    assert not force.any() and not power.any()
    np.testing.assert_array_equal(hg.damping_row_bound(scale, gamma), np.zeros((1, 4)))
    with pytest.raises(ValueError, match="volume"):
        hg.uniform_gradient((-weights, grad[None]))
    with pytest.raises(ValueError, match="rank"):
        hg.hourglass_basis(points[:3])


def test_material_hourglass_release_and_restore() -> None:
    from _contact_fixture import contact_from_config
    from _mesh_fixture import configuration, mesh_fixture

    cfg = configuration(
        kernels=dict(use_cpp=True),
        model=dict(irs_order=0),
        regularization=dict(hourglass_control="material"),
        limits=dict(enable_damage=True),
    )
    with mesh_fixture() as mesh:
        solver = contact_from_config(cfg, mesh)
        material = solver.material.runtime
        hg = solver.forces.hourglass
        assert hg is not None
        group = hg.material_group()
        assert group is not None
        mh = group["runtime"]
        assert mh is not None and mh.damage is not None
        i = int(np.flatnonzero(mh.damage["lanes"])[0] // 8)
        mh.state["promoted"][i] = True
        mh.state["eqp"][i, 0] = 0.125
        # A single point at shear stress 2G stores 2G per unit volume.
        # It replaces the mean-cell energy in every accepted-state query.
        expected = np.zeros(len(solver.cells.array))
        expected[group["cells"][i]] = group["V0"][i] * mh.mu[i] / 4.0
        mh.state["s"][i, 0, 3] = 2 * mh.mu[i]
        np.testing.assert_allclose(material.energy_per_element(), expected, atol=0.0)
        assert material.energy_total() == pytest.approx(expected.sum(), abs=0.0)
        assert material.energy_for_elements(expected > 0) == pytest.approx(expected.sum(), abs=0.0)
        assert material.energy_for_elements(expected == 0) == 0.0
        mh.state["s"][i, 0, 3] = np.nan
        with pytest.raises(FloatingPointError, match="accumulated per-element"):
            material.energy_per_element()
        mh.state["s"][i, 0, 3] = 0.0
        saved = solver.forces.snapshot()
        means = np.zeros(material.gp.n_gp)
        hg.material_observe_eqp(means)
        assert means[group["points"][i]] == 0.125 / 8
        assert hg.material_field_maxima(material) == (0, 0.125)
        assert not hg.material_eqp_crossing(material, np.full_like(means, 0.125))

        # One of eight equal volumes loses half its shear energy.
        trial = {key: value.copy() for key, value in mh.state.items()}
        mh.trial = trial
        trial["eqp"][i, 0] = 0.25
        assert hg.material_eqp_crossing(material, np.full_like(means, 0.125))
        trial["D"][i, 0] = 0.5
        trial["s"][i, 0, 3] = 2 * mh.mu[i]
        trial["truncated"][i, 0] = 4
        pressure = -mh.kappa
        j = np.full(mh.n, 2.0)
        active = np.full(mh.n, 0.25)
        volume = group["V0"][i] / 8
        release = mh.damage_release(p_cell=pressure, J=j, activity=active)
        assert release == pytest.approx((0.5 * volume * mh.mu[i], volume), abs=0)
        j[i] = -1
        with pytest.raises(ValueError, match="Jacobian"):
            mh.damage_release(p_cell=pressure, J=j, activity=active)
        assert mh.damage_release(p_cell=pressure, J=j, activity=active, staged=j < 0) == (0, 0)
        mh.state["eqp"].fill(0)
        solver.forces.restore(saved)
        assert mh.trial is None and hg.material_field_maxima(material) == (0, 0.125)


def test_two_cube_hourglass_support_and_release() -> None:
    from itertools import product

    from imppy.regncontrol.hourglass import HourglassRuntime

    corners = np.array(list(product([0.0, 1.0], repeat=3)))

    def build(
        mode: str, *, rigid: bool = False, bodies: tuple[int, int] = (0, 1)
    ) -> HourglassRuntime:
        return HourglassRuntime.build(
            elverts=np.arange(16).reshape(2, 8),
            nvert=[8, 8],
            offsets=[0, 1, 2],
            weights=[1.0, 1.0],
            gradN=np.stack([(2 * corners - 1) / 4] * 2),
            mat_idx_el=bodies,
            reference_coordinates=np.vstack([corners, corners + np.array([2.0, 0.0, 0.0])]),
            corners_by_ndof={8: corners},
            rho_c_by_body={0: 1.0, 1: 1.0},
            mode=mode,
            shear_modulus=[1.0, 1.0],
            bulk_modulus=[2.0, 2.0],
            rigid_bullet=rigid,
        )

    u, v, active = np.zeros(48), np.zeros(48), np.ones(2)
    v[:16] = np.tile((2 * corners[:, 0] - 1) * (2 * corners[:, 1] - 1), 2)
    control = build("physical")
    with pytest.raises(RuntimeError, match="stiffness rows"):
        control.stiffness_rows(u, active, ["DISTRIBUTED"])
    with pytest.raises(ValueError, match="point flow stress"):
        control.force(u, v, active)
    with pytest.raises(FloatingPointError, match="invalid flow stress in 1"):
        control.force(u, v, active, dt=0.0, flow_stress=np.array([np.inf, np.nan]))

    # The second cell has one quarter of the first cell's stiffness.
    damage = np.array([0.0, 0.75])
    rows = control.stiffness_rows(u, active, damage=damage)
    assert np.all(rows > 0)
    np.testing.assert_allclose(rows[:8], 4 * rows[8:])
    limit = np.full(2, np.inf)
    dt = 1.0e-3
    f, _, _ = control.force(dt * v, v, active, dt=dt, flow_stress=limit, damage=damage)
    first, second = np.split(f.reshape(3, 16), 2, axis=1)
    np.testing.assert_allclose(first, 4 * second, atol=1.0e-16)
    stored = control.physical_local[8:10].copy()
    assert stored[1] > 0
    np.testing.assert_allclose(stored[0], 5 * stored[1])
    for expected in (stored, np.zeros(2)):
        f, _, _ = control.force(dt * v, u, np.zeros(2), dt=dt, flow_stress=limit)
        assert not f.any()
        np.testing.assert_allclose(control.physical_local[4:6], expected)
        assert not control.physical_local[8:10].any()
    rigid = build("physical", rigid=True)
    np.testing.assert_allclose(rigid.stiffness_rows(u, active), np.r_[rows[:8], np.zeros(8)])
    assert not rigid.stiffness_rows(u, [0.0, 1.0]).any()
    material = build("material", rigid=True)
    np.testing.assert_array_equal(material.stiffness_rows(u, active), np.zeros(16))
    bare = build("material", rigid=True, bodies=(1, 1))
    assert bare.material_group() is None
    np.testing.assert_array_equal(bare.stiffness_rows(u, active), np.zeros(16))
    group = material.material_group()
    assert group is not None
    np.testing.assert_array_equal(group["points"], [0])
    np.testing.assert_array_equal(group["verts"], np.arange(8)[None])
