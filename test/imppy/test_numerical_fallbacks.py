"""Known answers for numerical fallback paths and reference geometry."""

import math
from dataclasses import replace
from fractions import Fraction
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
from _mesh_fixture import configuration, gmsh_hex_vertices

from imppy.constitutive.damage import DamageState, state_defects
from imppy.contact import endpoint_work, features, geometry, surface
from imppy.contact.features import same_feature
from imppy.contact.kernels import cpp_kernels
from imppy.contact.law import _friction_radial_return, oscillator_step, pair_oscillator_step
from imppy.contact.membership import selected_patch_contains_exact
from imppy.contact.setup import (
    ContactSetup,
    _nodal_damping_values,
    _nodal_series_stiffness,
    _reference_metrics_agree,
    nodal_damping_times,
    nodal_pair_stiffness,
)
from imppy.fem import gauss_points, validity
from imppy.fem._exact_cell import _coefficients
from imppy.regncontrol.stability import (
    _exceptional_event_cap,
    bulk_viscosity_factor,
    coupled_step_cap,
    damped_step_cap,
    event_step_cap,
)


def test_state_defect_reason_reports_first_bad_lane() -> None:
    state = DamageState(omega=np.array([0.2, 1.5, 0.4]), D=np.array([0.0, 0.0, 0.0]))
    bad, reason = state_defects(state, deletion=True)
    assert bad.tolist() == [False, True, False]
    assert "first lane 1" in reason and "omega=" in reason


Term = tuple[float, float, float, int, int]


def _exact_sum(terms: list[Term]) -> float:
    total = Fraction(0)
    for force, now, old, sign, exponent in terms:
        total += sign * Fraction(force) * (Fraction(now) - Fraction(old)) * Fraction(2) ** exponent
    return float(total)  # float(Fraction) rounds to nearest, ties to even


@pytest.mark.parametrize(
    "terms",
    [
        [(1e-300, 1e-10, 0.0, 1, 0)],  # subnormal product: the error-free product cannot hold it
        [(3e-170, 7e-160, -2e-160, 1, -1), (5e-300, 1e-12, 3e-13, -1, 0)],
        [(1.0, 1e308, -1e308, 1, -1)],  # now - old overflows: two_sum leaves its domain
    ],
)
def test_endpoint_work_exact_replay_is_correctly_rounded(terms: list[Term]) -> None:
    assert endpoint_work.accurate_endpoint_work(lambda: iter(terms)) == _exact_sum(terms)


def test_endpoint_work_overflowing_sum_raises() -> None:
    with pytest.raises(OverflowError):
        endpoint_work.accurate_endpoint_work(lambda: iter([(1e300, 1e300, -1e300, 1, 0)]))


def test_friction_radial_return_scales_by_exponent_with_subnormal_fraction() -> None:
    elastic = np.array([1e300, -2e300, 5e299])
    trial = np.array([3e300, 1e300, 0.0])
    limit = 1e-20
    magnitude = math.inf  # force evaluation with an overflowed norm estimate
    friction, returned, fraction = _friction_radial_return(elastic, trial, limit, magnitude)
    assert 0.0 < fraction < np.finfo(float).tiny
    scale = limit / math.sqrt(5.25)
    np.testing.assert_allclose(friction, [scale, -2 * scale, 0.5 * scale], rtol=2e-15, atol=0)
    np.testing.assert_allclose(returned, [3 * scale, scale, 0], rtol=2e-15, atol=0)


def test_polar_fallback_keeps_previous_state_for_nonfinite_points() -> None:
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    F = np.stack([2.0 * rot, np.full((3, 3), np.nan), np.diag([1.0, 2.0, 0.5])])
    previous_J = np.array([1.0, 0.7, 1.0])
    previous = np.stack([np.eye(3), rot.T, np.eye(3)])
    for active, minima in [(True, (0.0, 0.0)), (False, (0.5, 1.0))]:
        R, J, smin, jmin = gauss_points._polar_fallback(
            F, previous, np.array([True, active, True]), previous_J
        )
        np.testing.assert_allclose(R, [rot, rot.T, np.eye(3)], atol=1e-14)
        np.testing.assert_allclose(J, [8.0, 0.7, 1.0])
        np.testing.assert_allclose([smin, jmin], minima)
        assert not np.shares_memory(J, previous_J)


def test_feature_refusals_are_typed_exceptions() -> None:
    assert isinstance(features._refuse("x"), features.ContactFeatureRefused)
    assert isinstance(features._geometry_refuse("x"), features.ContactFeatureGeometryUnresolved)


_SQUARE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])


def test_feature_distance_bounds_bracket_the_true_distance() -> None:
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    x = np.array([0.25, 0.25, 0.5])  # above the interior: distance^2 = 0.25
    weights = np.array([0.5, 0.25, 0.25])
    lower = features.feature_distance_lower(tri, x, weights)
    upper = features.feature_distance_upper(0.3, tri, x, weights)
    assert 0.25 - 1e-12 <= lower <= 0.25 <= upper <= 0.3
    w4 = np.full(4, 0.25)
    # Enclose the distance at the center with a zero initial bound.
    assert (
        1.0
        <= features.feature_distance_upper(0.0, _SQUARE, np.array([0.5, 0.5, 1.0]), w4)
        <= 1.0 + 1e-12
    )


def test_same_feature_compares_supports_not_distances() -> None:
    assert same_feature((3, 7, 9), (0.5, 0.5, 0.0), (7, 3, 11), (0.25, 0.75, 0.0))
    assert not same_feature((3, 7, 9), (0.5, 0.5, 0.0), (7, 9, 3), (0.5, 0.5, 0.0))
    assert not same_feature((3, 7, 9), (0.4, 0.3, 0.3), (3, 7, 9), (0.4, 0.3, 0.3))  # interior


def test_convex_exterior_repair_returns_a_kkt_point() -> None:
    P = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.2], [0.0, 1.0, 0.0]])
    x = np.array([3.0, 1.5, 0.5])  # outside, nearest to the corner region
    xi, eta, ok = geometry.cp_convex_exterior_repair(P, x, 1.0, 0.0)
    assert ok and geometry.cp_projected_kkt(P, x, xi, eta)
    np.testing.assert_allclose((xi, eta), (1.0, 1.0), atol=1e-14)


def test_selected_patch_contains_exact_planar_convex_quad() -> None:
    weights = np.array([0.25, 0.25, 0.25, 0.25])  # not this point's stencil
    assert selected_patch_contains_exact(_SQUARE, np.array([0.25, 0.5, 0.0]), weights)
    assert not selected_patch_contains_exact(_SQUARE, np.array([0.25, 0.5, 1e-300]), weights)
    assert not selected_patch_contains_exact(_SQUARE, np.array([1.25, 0.5, 0.0]), weights)


def _check_bracket(dt: float, a: Fraction, b: Fraction, budget: Fraction) -> None:
    """Check that the step fits the budget and its successor exceeds it."""
    assert dt >= 0
    x, y = Fraction(dt), Fraction(math.nextafter(dt, math.inf))
    assert a * x**2 + b * x <= budget < a * y**2 + b * y


def test_exceptional_event_cap_solves_the_quadratic_exactly() -> None:
    dt = _exceptional_event_cap(2.0, 4.0, 1.0, 1.0, 10.0, 1.0)
    _check_bracket(dt, Fraction(2), Fraction(2), Fraction(9))


@pytest.mark.parametrize("offset", [0, 6, 8])
def test_damping_budget_near_exhaustion(offset: int) -> None:
    # The rounded product may erase, increase or decrease the remainder.
    previous = 1.5
    rate = 2 / 3 - offset * math.ulp(2 / 3)
    left = 1 - Fraction(previous) * Fraction(rate)
    # A cap of 0.5 at budget 4 implies stiffness 8. Divide the
    # whole inequality by four to compare with the nodal budget.
    dt = damped_step_cap(0.5, previous, 4 * rate)
    _check_bracket(dt, Fraction(1), Fraction(previous) + Fraction(rate), left)
    assert coupled_step_cap(2, rate, 1, previous) == dt
    split = event_step_cap(2, 0.5, rate, 0.25, 1, previous)
    _check_bracket(split, Fraction(1, 4), Fraction(7, 4), left)


def test_damped_step_limits() -> None:
    # With no previous step the stiffness and damping spend 1 + 3.
    assert damped_step_cap(2, 0, 3) == 1
    assert math.isclose(damped_step_cap(1, 1, 1), (math.sqrt(33) - 3) / 4, rel_tol=2e-15)
    assert damped_step_cap(2, 1, 0) == 2
    assert damped_step_cap(0, 1, 2) == 0
    assert damped_step_cap(1, 2, 2) == 0
    assert damped_step_cap(1, 2, 3) == 0
    assert damped_step_cap(math.inf, 1, 1) == 3
    for cap in (1e-200, 1e200):
        dt = damped_step_cap(cap, 0, 1)
        _check_bracket(dt, 4 / Fraction(cap) ** 2, Fraction(1), Fraction(4))
    with pytest.raises(ValueError, match="damped timestep"):
        damped_step_cap(1, -1, 1)


def test_nodal_series_stiffness() -> None:
    # Add the two spring compliances using exact fractions.
    for ks, rho, area, beta in (
        (6.0, 3.0, 4.0, 0.5),
        (2.0, 2.0**900, 2.0**200, 1.0),
        (1.0, 2.0**-900, 2.0**-200, 2.0**200),
        (2.0**1023, 2.0**1023, 1.0, 8.0),
    ):
        compliance = 1 / Fraction(ks) + 1 / (Fraction(rho) * Fraction(area))
        exact = Fraction(beta) / compliance
        expected = math.inf if exact >= 2**1024 else float(exact)
        for retained in (False, True):
            value = _nodal_series_stiffness(ks, rho, area, beta, retained=retained)
            assert math.isclose(value, expected, rel_tol=2e-15)


def test_nodal_startup_bound_on_fixed_support() -> None:
    from mpi4py import MPI

    from imppy.contact.setup import _startup_reduced_mass

    cfg = configuration(contact=dict(kn_beta=1.0), time=dict(contact_cfl=0.5))
    setup = Mock(
        spec=ContactSetup, n_verts=2, global_n_verts=None, forward_pass=True, reverse_pass=False
    )
    topology = Mock(layer_stiffness=[None], slave_nodes=[0])
    rows = np.array([0], dtype=np.int64)
    k, zero = np.array([16.0]), np.zeros(1)
    envelope = (rows, k, zero, zero)
    masses = np.array([4, 0, 9, 0, 0, 0])
    # The lightest free component has m=4. The fixed side adds no
    # compliance, so the step is 0.5 times 2 sqrt(m/k).
    bound = ContactSetup.startup_bound(
        setup, cfg, topology, masses, nodal_startup=envelope, master_nodes=[1], comm=MPI.COMM_SELF
    )
    assert bound == 0.5
    assert (
        ContactSetup.startup_bound(
            setup, cfg, topology, np.zeros(2), nodal_startup=envelope, master_nodes=[1]
        )
        > bound
    )
    assert _startup_reduced_mass(0.0, math.inf, 1.0) is None
    with pytest.raises(ValueError, match="reduced-mass"):
        _startup_reduced_mass(4.0, 0.0, 1.0)

    for invalid in (masses[:-1], -masses, masses * np.nan):
        with pytest.raises(ValueError, match="mass storage"):
            ContactSetup.startup_bound(setup, cfg, topology, invalid)
    with pytest.raises(ValueError, match="master-body"):
        ContactSetup.startup_bound(setup, cfg, topology, masses, master_nodes=[1, 1])
    with pytest.raises(ValueError, match="startup envelopes"):
        ContactSetup.startup_bound(
            setup, cfg, topology, masses, nodal_startup=(rows, -k, zero, zero)
        )
    with pytest.raises(ValueError, match="volume-layer"):
        ContactSetup.startup_bound(setup, cfg, topology, masses)


def test_nodal_pair_stiffness() -> None:
    cfg = configuration(contact=dict(kn_beta=0.5))
    setup = Mock(spec=ContactSetup, forward_pass=True, reverse_pass=False)
    layer = surface.LayerStiffness(
        np.array([3.0]),
        np.zeros(2),
        np.array([5.0]),
        np.zeros(2),
        plate_K=np.array([0.0, 10.0]),
        plate_A=np.array([0.0, 2.0]),
        bullet_K=np.array([0.0, 6.0]),
        bullet_A=np.array([0.0, 4.0]),
    )
    # Reversing the pass swaps the retained node and face sources.
    assert nodal_pair_stiffness(cfg, setup, layer, False, 1, 0, (4.0, 2.0, 2.0)) == 1.0
    assert nodal_pair_stiffness(cfg, setup, layer, False, 1, 0) == 2.0
    setup.forward_pass, setup.reverse_pass = False, True
    assert nodal_pair_stiffness(cfg, setup, layer, True, 1, 0) == 2.5
    with pytest.raises(ValueError, match="requires reference"):
        nodal_pair_stiffness(cfg, setup, replace(layer, plate_A=None), True, 1, 0)
    for value in (0.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="finite positive"):
            nodal_pair_stiffness(
                cfg, setup, replace(layer, bullet_face=np.array([value])), True, 1, 0
            )
        with pytest.raises(ValueError, match="volume-element support"):
            nodal_pair_stiffness(cfg, setup, layer, True, 1, 0, (1.0, value, 1.0))
    with pytest.raises(ValueError, match="finite positive stiffness"):
        nodal_pair_stiffness(cfg, setup, layer, True, 1, 0, (1.0, math.ulp(0.0), 0.25))


def test_accepted_step_roundoff_and_incomplete_evidence() -> None:
    from imppy.regncontrol import runtime
    from imppy.reporting.output import accepted_contact_timestep_report, timestep_assessment

    # 1/3 rounds down. The first interval is exactly on the rounded
    # threshold, the second is just above despite the same float ratio.
    limit = 1 / 3
    assert Fraction(limit) < Fraction(1, 3)
    cfg = configuration(time=dict(stability_contact_cfl_max=limit, stability_cfl_max=0.1))
    stats = runtime.StabilityState().stats
    for step, dt, critical in ((1, limit, 1.0), (2, 1.0, 3.0), (3, limit, 1.0)):
        runtime._record_contact_pair_step(
            stats, dt, critical, previous=0.0, stamp=(step, float(step)), limit=limit
        )
        stats["committed_steps"] = step
        report = accepted_contact_timestep_report(cfg, stats)
        assert report["maximum"] == limit
        assert report["exceeded"] is (step >= 2)
    end = dict(step=2, time=2.0)
    assert report["maximum_interval_end"] == end
    assert report["first_known_exceedance_interval_end"] == end
    reasons, _ = timestep_assessment(cfg, stats)
    assert "TIME_STEP_STABILITY_LIMIT_EXCEEDED" in reasons

    for stamp in (None, (2, -1.0), (1, 1.0), (2, 10**400)):
        assert runtime._accepted_interval_end(stamp, 2) is None
        rejected = accepted_contact_timestep_report(
            cfg, stats, state_available=False, accepted_interval_end=stamp
        )
        assert rejected["exceeded"] is None
    snapshot = stats.copy()
    for previous, bound in ((math.nan, 1.0), (0.25, None)):
        runtime._record_contact_pair_step(
            stats, 1.0, bound, previous=previous, stamp=None, limit=limit
        )
    assert stats == snapshot


def test_free_contact_bound_takes_precedence() -> None:
    from imppy.regncontrol.runtime import _fresh_contact_pair_step

    cfg = configuration()
    for count, critical in ((1.5, 1), (-1, 1), (2, math.nan), (2, 0)):
        assert _fresh_contact_pair_step(cfg, dict(n_active=count, dt_pair_min=critical)) is None
    assert _fresh_contact_pair_step(cfg, dict(n_active=1, dt_pair_min=0.5)) == 0.5
    for raw in ({}, dict(dt_pair_min=0.5)):
        assert _fresh_contact_pair_step(cfg, dict(n_active=1, _free_contact_step=2.0, **raw)) == 2.0


def test_contact_oscillator_step() -> None:
    # At h=1 the spring supplies 3/4 and the dashpot 1/4 of 4m.
    for scale in (1.0, 2.0**600, 2.0**-600):
        assert math.isclose(oscillator_step(3 * scale, scale / 2, scale), 1.0, rel_tol=2e-15)
    assert oscillator_step(0, 4, 2) == 1.0
    assert oscillator_step(1, 2.0**600, 1) == 2.0**-599
    assert oscillator_step(0, math.ulp(0.0), 1) == math.inf
    assert oscillator_step(0, 0, 1) == math.inf
    assert oscillator_step(1, 1, 0) == 0.0
    for args in ((-1, 0, 1), (1, math.nan, 1), (1, 0, math.inf)):
        with pytest.raises(ValueError, match="oscillator coefficients"):
            oscillator_step(*args)


def test_pair_oscillator_step() -> None:
    def step(ms: float, m1: float, m2: float, w: float, k: float, c: float = 0.0) -> float:
        masses = np.array([ms, m1, m2], dtype=float)
        return pair_oscillator_step(0, [1, 2], [w, 1 - w], masses, k, c)

    # Inverse mass = 1/2 + (3/4)^2/3 + (1/4)^2 = 3/4.
    assert math.isclose(step(2, 3, 1, 0.75, 4), 2 / math.sqrt(3), rel_tol=2e-15)
    assert step(0, 0, 1, 1, 4) == math.inf
    with pytest.raises(ValueError, match="oscillator weight"):
        step(1, 1, 1, math.nan, 1)
    for ms, m1 in ((-1, 1), (1, math.inf)):
        with pytest.raises(ValueError, match="oscillator mass"):
            step(ms, m1, 1, 0.5, 1)
    # h can be finite even when m_eff or w^2 rounds to zero.
    u = math.ulp(0.0)
    for actual, expected in (
        (step(u, u, 0, 1, u), math.sqrt(2)),
        (step(u, u, 0, 1, 0, u), 1.0),
        (step(2 * u, u, 0, 1, u), math.sqrt(8 / 3)),
        (step(1, u, 0, 2.0**-538, 1), 2 / math.sqrt(1.25)),
        (step(0, 2.0**1023, 2.0**1023, 0.5, 1), 2.0**513),
    ):
        assert math.isclose(actual, expected, rel_tol=2e-15)


def test_nodal_damping_transit_times() -> None:
    # Each support uses its own material's wave speed. At zeta=1/4
    # the damping time is half the transit time through that layer.
    cfg = configuration(contact=dict(damping_ratio=0.25))
    cards = (cfg.properties.plate, cfg.properties.bullet)
    layers = np.array([1e-3, 2e-3])
    stiffness = [card.rho * card.c_p**2 / layers for card in cards]
    actual = nodal_damping_times(cfg, *stiffness)
    expected = [0.5 * layers / card.c_p for card in cards]
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=0)


def test_nodal_damping_range() -> None:
    # Scaling density, modulus and stiffness together leaves tau unchanged,
    # even when the intermediate product overflows or rounds to zero.
    for scale in (1.0, 2.0**600, 2.0**-600):
        times = _nodal_damping_values(4 * scale, 9 * scale, 0.25, [0, scale, 2 * scale])
        np.testing.assert_array_equal(times, [0, 3, 1.5])
    tiny = math.ulp(0.0)
    np.testing.assert_array_equal(_nodal_damping_values(1, 1, tiny, [1, 2]), [2 * tiny, tiny])
    np.testing.assert_array_equal(_nodal_damping_values(1, 1, 1, [0]), [0])
    for ratio, stiffness in ((1.0, tiny), (tiny, 8.0)):
        with pytest.raises(ValueError, match="no finite positive"):
            _nodal_damping_values(1, 1, ratio, [stiffness])
    with pytest.raises(ValueError, match="finite ratio"):
        _nodal_damping_values(1, 1, math.nan, [1])
    with pytest.raises(ValueError, match="nonnegative finite layers"):
        _nodal_damping_values(1, 1, 0.5, [-1])


def test_bulk_viscosity_wave_factor() -> None:
    assert bulk_viscosity_factor(0, 1, 1, 1, 0) == 1
    assert bulk_viscosity_factor(0.25, 2, 0.5, 4, 1) == 0.5
    assert math.isclose(bulk_viscosity_factor(1e20, 0, 1, 1, 1), 5e-21, rel_tol=2e-15)
    # Both extreme scalings give xi = 1 despite overflow or underflow
    # in the squared coefficient. A larger xi can exhaust binary64.
    for scale in (2.0**600, 2.0**-600):
        factor = bulk_viscosity_factor(0, scale, 1 / scale, scale, 1)
        _check_bracket(factor, Fraction(1), Fraction(2), Fraction(1))
    assert bulk_viscosity_factor(0, 2.0**600, 1, 1, 1) == 0
    tiny = bulk_viscosity_factor(1e308, 0, 1, 1, 1)
    _check_bracket(tiny, Fraction(1), 2 * Fraction(1e308), Fraction(1))
    with pytest.raises(ValueError, match="positive wave speed"):
        bulk_viscosity_factor(0, 1, 1, 0, 1)


def test_quad_closest_robust_escapes_a_saddle_start() -> None:
    # For z = xi*eta, the center is a stationary saddle.
    P = np.array([[-1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]])
    x = np.array([0.0, 0.0, 2.0])
    # Minimize x² + y² + (xy - 2)² on the square.
    for solve in (geometry.quad_closest_robust, cpp_kernels(1).quad_closest_robust):
        for scale in (1.0, 2.0**-300, 2.0**300):
            xi, eta, d2, ok = solve(scale * P, scale * x, start=(0.0, 0.0), certify=False)
            assert ok and d2 / scale**2 == pytest.approx(3.0, abs=1e-13)
            assert xi * eta == pytest.approx(1.0, abs=1e-13)


def test_hex_coefficients_on_affine_cell() -> None:
    vertices = tuple(tuple(int(x) for x in row) for row in gmsh_hex_vertices())
    # [-1,1]^3 mapped onto the unit cube has constant det(J) = 1/8.
    assert _coefficients(vertices, Fraction(1)) == (Fraction(1, 8),) * 27


WEDGE = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.1],
        [0.0, 1.0, 0.9],
    ]
)
TET = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
# Cross sections of the unit-height frustum have area (1 - z/2)^2.
FRUSTUM = gmsh_hex_vertices()
FRUSTUM[4:, :2] *= 0.5


@pytest.mark.parametrize(
    "cell, face, volume, area, extent, thickness",
    [
        (TET, [0, 1, 2], 1 / 6, 0.5, 1, 1),
        # Wedge heights 1, 1.1 and 0.9 average to 1. The side is a
        # trapezoid. Its effective thickness is twice V/A.
        (WEDGE, [0, 1, 2], 0.5, 0.5, 1.1, 1),
        (WEDGE, [0, 1, 4, 3], 0.5, 1.05, 1, 20 / 21),
        (FRUSTUM, [0, 1, 2, 3], 7 / 12, 1, 1, 7 / 12),
    ],
)
@np.errstate(over="raise", under="raise")
def test_reference_layers(
    cell: npt.NDArray[np.float64],
    face: list[int],
    volume: float,
    area: float,
    extent: float,
    thickness: float,
) -> None:
    native = cpp_kernels(threads=1)
    owner = surface.owner_arrays([face], np.array([0]), (tuple(range(len(cell))),))
    # Area and volume stay representable even when area squared does not.
    for scale in (1.0, 2.0**-300, 2.0**300):
        x = cell * scale
        p = x[face]
        for layers in (geometry.cell_layers, native.cell_layers):
            np.testing.assert_allclose(
                layers(p, x), [extent * scale, volume / area * scale], rtol=2e-14
            )
            span, ratio = layers(-p, -x)
            assert math.isclose(span, extent * scale, rel_tol=2e-14) and math.isnan(ratio)
        # Reversing orientation flips signed volume. Reference mass
        # and stiffness use positive physical volumes.
        np.testing.assert_allclose(
            [geometry.cell_volume(x), geometry.cell_volume(-x)],
            [volume * scale**3, -volume * scale**3],
            rtol=2e-14,
        )
        volumes = surface.reference_cell_volumes(np.stack([x, -x]))
        np.testing.assert_allclose(volumes, volume * scale**3, rtol=2e-13)
        k, nodal, shares = surface.node_layer_stiffness([face], owner, 3.0, x, len(x))
        np.testing.assert_allclose(k, 3.0 / (thickness * scale), rtol=2e-13)
        np.testing.assert_allclose(nodal.sum(), 3 * area * scale / thickness, rtol=2e-13)
        areas = (shares.sum(), surface.face_area(p), surface._reference_face_areas([face], x)[0])
        np.testing.assert_allclose(areas, area * scale**2, rtol=2e-14)


@np.errstate(over="raise", under="raise")
def test_invalid_reference_layers() -> None:
    flat = TET.copy()
    flat[3] = flat[0]
    folded = gmsh_hex_vertices()
    folded[[4, 5], 2] = -0.5
    with pytest.raises(ValueError, match="degenerate"):
        surface.reference_cell_volumes(flat[None])
    with pytest.raises(ValueError, match="changes sign"):
        surface.reference_cell_volumes(folded[None])
    invalid = TET.copy()
    invalid[3, 2] = np.nan
    # The doubled area is the smallest binary64 number. Halving it
    # rounds to zero, even though the tall cell's volume is nonzero.
    tiny = TET * [2.0**-537, 2.0**-537, 64.0]
    owner = surface.owner_arrays([[0, 1, 2]], np.array([0]), ((0, 1, 2, 3),))
    with pytest.raises(ValueError, match="finite positive face areas"):
        surface.body_layer_stiffness([[0, 1, 2]], owner, 1.0, tiny, len(tiny))
    for layers in (geometry.cell_layers, cpp_kernels(threads=1).cell_layers):
        assert np.isnan(layers(tiny[:3], tiny)).all()
        assert np.isnan(layers(flat[[0, 1, 3]], flat)).all()
        assert np.isnan(layers(invalid[:3], invalid)).all()
        assert np.isnan(layers(TET[:3], TET[:, :2])).all()


@pytest.mark.parametrize(
    "cell, vertices, name", [(WEDGE, 6, "wedge_certificate"), (TET, 4, "tet_certificate")]
)
def test_reference_metric_cross_check(
    cell: npt.NDArray[np.float64], vertices: int, name: str
) -> None:
    kernels = cpp_kernels(threads=1)
    X, ref = cell[None, :, :], np.ones(1)
    _, c0, tau0, _ = getattr(validity, name)(X, ref)
    _, c1, tau1, _ = getattr(kernels, name)(X, ref)
    # the two certified producers agree within their own rounding reserves
    assert abs(float(c0[0]) - float(c1[0])) <= float(tau0[0]) + float(tau1[0])
    # A modified result cannot use the original error bound.
    borrowed = np.nextafter(np.maximum(c0, c1), np.inf)
    assert _reference_metrics_agree(X, ref, vertices, kernels, borrowed, np.asarray(c1)) is False


def test_reference_owner_rechecks_uncertain_metrics() -> None:
    from imppy.contact.setup import _check_reference_face, _check_reference_owner

    kernels = cpp_kernels(1)
    tet = np.stack([TET[[0, 2, 1, 3]], TET])
    rows = np.array([1])
    ref = np.ones(2)
    with pytest.raises(RuntimeError, match="do not certify"):
        _check_reference_owner(tet, ref, np.array([0]), 4, "test", kernels)
    with pytest.raises(RuntimeError, match="regularity"):
        _check_reference_face(np.zeros((1, 3, 3)), np.array([0]), 1e-14, "tri", "test", kernels)
    corrupt = replace(kernels, triangle_face_validity=Mock(return_value=np.zeros(1)))
    with pytest.raises(RuntimeError, match="disagrees"):
        _check_reference_face(tet[:, :3], rows, 1e-14, "tri", "test", corrupt)

    # A pending sign must be resolved on the selected cell (row 1).
    # Independent enclosures must overlap even when both signs agree.
    for value in (np.nextafter(1.0, 2.0), 1.01):
        metric = np.array([value])
        probe = replace(
            kernels,
            tet_validity=Mock(return_value=(np.zeros(1, dtype=np.int64), metric)),
            tet_certificate=Mock(return_value=(np.ones(1), metric, np.full(1, 1e-14), None)),
        )
        if value == 1.01:
            with pytest.raises(RuntimeError, match="disagrees"):
                _check_reference_owner(tet, ref, rows, 4, "test", probe)
        else:
            _check_reference_owner(tet, ref, rows, 4, "test", probe)
    assert not _reference_metrics_agree(tet, ref, 4, kernels, ref, ref[:1])


def test_shared_face_changes_orientation_with_surviving_cell() -> None:
    # Two tetrahedra on opposite sides of z = 0.
    x = np.vstack((TET, [0.0, 0.0, -1.0]))
    cells = [[0, 1, 2, 3], [0, 1, 2, 4]]
    face = [0, 1, 2]
    adj = surface.build_face_adjacency([face], [[0, 1]], cells, [0, 0], x)
    for live, owner, loop in (([1, 0], 0, (2, 1, 0)), ([0, 1], 1, (0, 1, 2))):
        boundary = surface.active_surface(adj, live, 0, x)
        assert boundary.loops == (loop,) and boundary.owner.tolist() == [owner]
        assert sum(boundary.trib_area.values()) == pytest.approx(0.5)
        hidden = surface.active_surface(adj, live, 0, x, expose_interior=False)
        assert not hidden.loops and hidden.physical_loops == (loop,)
    for invalid in ([1], [-1, 0], [1, np.nan]):
        with pytest.raises(ValueError, match="cell_active"):
            surface.active_surface(adj, invalid, 0, x)
    for vertices, owners, bodies in (
        ([face], [], [0, 0]),
        ([face], [[0]], [0]),
        ([face], [[0, 1]], [0, 1]),
        ([face], [[0, 0]], [0, 0]),
        ([face], [[2]], [0, 0]),
        ([face, face[::-1]], [[0], [1]], [0, 0]),
        ([[0, 0, 1]], [[0]], [0, 0]),
        ([[0, 1, 4]], [[0]], [0, 0]),
    ):
        with pytest.raises(ValueError, match="face adjacency"):
            surface.build_face_adjacency(vertices, owners, cells, bodies, x)


def test_nodal_elastic_block_assembly() -> None:
    # Unit simplex, lambda = 3 and mu = 2. At vertex zero the block is
    # (6 I + 5 ones) / 6. At vertex one grad N = (1, 0, 0).
    cells = [[0, 1, 2, 3], [0, 2, 1, 3]]
    table = surface.element_blocks_table(cells, [3, 6], [2, 4], TET, 4)
    for active, scale in ((None, 3), ([1, 0], 1), ([0, 1], 2)):
        blocks, maximum = surface.assemble_node_blocks(table, active, 4)
        np.testing.assert_allclose(blocks[0], np.array([11, 11, 11, 5, 5, 5]) * scale / 6)
        np.testing.assert_allclose(blocks[1], np.array([7, 2, 2, 0, 0, 0]) * scale / 6)
        np.testing.assert_allclose(maximum, np.array([21, 7, 7, 7]) * scale / 6)
    with pytest.raises(ValueError, match="activity"):
        surface.assemble_node_blocks(table, [np.nan, 0], 4)
    for lam, mu in (([3.0], [2.0, 4.0]), ([3.0, np.nan], [2.0, 4.0]), ([3.0, 6.0], [np.nan, 4.0])):
        with pytest.raises(ValueError):
            surface.element_blocks_table(cells, lam, mu, TET, 4)


def test_contact_reference_arithmetic_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib import import_module

    from imppy.contact import kernels

    # Perturb one result per tensor layout. Scalar references stay intact.
    def corrupt(rule: str, *arrays: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        result: npt.NDArray[np.float64] = np.einsum(rule, *arrays)
        result.flat[0] += 1.0
        return result

    backend = Mock(wraps=np)
    backend.einsum.side_effect = corrupt
    backend.min.return_value = 1.0
    backend.dot.return_value = 1.0
    backend.clip.return_value = 0.0
    ext = import_module(kernels._CPP_MODULE)
    monkeypatch.setattr(kernels, "np", backend)
    findings = "\n".join(kernels.arithmetic_self_test(ext))
    for rule in (
        "ncd,nd->nc",
        "pk,pkd->pd",
        "bk,nkd->nbd",
        "ak,nad->nkd",
        "pak,nad->npkd",
        "ia,nab,jb->nij",
    ):
        assert rule in findings
    for reason in ("zero reductions", "zero minimum", "zero-bound", "NaN bound"):
        assert reason in findings


def test_contact_loader_detects_corrupt_arithmetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject stale builds and report native faults together."""
    from importlib import import_module

    from imppy.contact.kernels import _CPP_MODULE

    ext = import_module(_CPP_MODULE)
    for name, value, reason in (
        ("SOURCE_SHA256", "", "stale build"),
        ("CP_CERT_RTOL", -1.0, "CP_CERT_RTOL"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(ext, name, value)
            with pytest.raises(RuntimeError, match=reason):
                cpp_kernels()

    # Finite, nonfinite and unaligned operations have distinct checks.
    for name in ("dot3_fresh", "dot3_off8", "py_sq", "py_hypot", "det3"):
        monkeypatch.setattr(ext, name, Mock(return_value=np.nan if name == "py_sq" else -1.0))
    with pytest.raises(RuntimeError, match="numerical runtime qualification") as error:
        cpp_kernels()
    for failure in ("192 of 192", "square violates", "hypot violates", "determinant violates"):
        assert failure in str(error.value)


def test_empty_partition_geometry() -> None:
    from imppy.contact.kernels import python_kernels

    for kernels in (python_kernels(), cpp_kernels(threads=1)):
        for cell, name in ((TET, "tet"), (WEDGE, "wedge"), (FRUSTUM, "hex")):
            X = cell[None, ...][:0]
            ref = getattr(validity, name + "_ref")(X)
            for operation, count in (("_validity", 2), ("_certificate", 4)):
                result = getattr(kernels, name + operation)(X, ref)
                assert len(result) == count
                for i, component in enumerate(result):
                    assert component.shape == (0,)
                    assert component.dtype == (np.int64 if i == 0 else np.float64)
        for vertices, check in (
            (3, kernels.triangle_face_validity),
            (4, kernels.quad_face_validity),
        ):
            codes = check(np.empty((0, vertices, 3)), 1e-14)
            assert codes.shape == (0,) and codes.dtype == np.int64


def test_native_tet_validity_matches_python() -> None:
    """Positive and inverted tetrahedra have opposite Jacobians."""
    kernels = cpp_kernels(threads=1)
    X = np.stack([TET, TET[[0, 2, 1, 3]]])  # one positive, one inverted tetrahedron
    ref = np.ones(2)
    native_verdict, native_min = kernels.tet_validity(X, ref)
    python_verdict, python_min = validity.tet_validity(X, ref)
    assert np.array_equal(np.asarray(native_verdict), np.asarray(python_verdict))
    assert native_verdict[0] == 1 and native_verdict[1] != 1
    np.testing.assert_array_equal(native_min, python_min)
    np.testing.assert_array_equal(native_min, [1.0, -1.0])


def test_enhanced_mode_descent_per_cell() -> None:
    """A quadratic modal potential has a known directional root."""
    from imppy.fem.material_hourglass_points import _descent_step

    modes = np.zeros((1, 8, 3))
    modes[0, :, 0] = [1, -1] * 4
    roots = np.array([0.25, 2.0, 1.0, 2.0**-8])
    eta = np.zeros((len(roots), 1))

    def evaluate(
        trial: npt.NDArray[np.float64], cells: npt.NDArray[np.int64]
    ) -> dict[str, npt.NDArray[np.float64]]:
        stress = np.zeros((len(cells), 8, 6))
        stress[:, :, 0] = (trial - roots[cells, None]) * modes[0, :, 0]
        return dict(sigma=stress, scale=np.ones(len(cells)), tol=np.zeros(len(cells)))

    cells = np.array([2, 0, 3, 1], dtype=np.int64)
    direction = np.ones_like(eta)
    with pytest.raises(RuntimeError, match=r"no descent point .*cells \[3\]"):
        _descent_step(evaluate, eta, cells, direction, -roots[cells], modes, 1)

    step, full, residual, converged = _descent_step(
        evaluate, eta, cells, direction, -roots[cells], modes, 5
    )
    np.testing.assert_array_equal(step, [1.0, 0.25, roots[3], 1.0])
    np.testing.assert_array_equal(converged, [True, False, False, False])
    np.testing.assert_array_equal(residual[:, 0], 1.0 - roots[cells])
    np.testing.assert_array_equal(full["sigma"][:, 0, 0], residual[:, 0])
    assert not eta.any()


def test_extreme_norm_bounds() -> None:
    from imppy.regncontrol.bound_math import norm3

    scales = np.array([2.0**-900, 2.0**900])
    rows = scales[:, None] * np.array([3.0, -4.0, 0.0])
    bounds = norm3(rows)
    assert np.all(bounds >= 5 * scales)
    np.testing.assert_allclose(bounds, 5 * scales, rtol=3e-15, atol=0)
    assert norm3([0.0, 0.0, scales[0]]) == scales[0]
    with pytest.raises(ValueError, match="finite"):
        norm3([0.0, np.inf, 0.0])
    with pytest.raises(ValueError, match="real"):
        norm3([0, 1j, 0])


@pytest.mark.parametrize(("dtype", "scale"), [(np.int32, 65537), (np.float32, 2.0**-75)])
def test_gradient_bound_uses_double_precision(dtype: type, scale: float) -> None:
    from imppy.regncontrol.stability import nodal_gradient_bound

    # Squaring in the input dtype wraps integers or loses small terms.
    # Both gradients have magnitude 5s, so each row is 5s times 10s.
    grad = np.array([[[3, -4, 0], [-3, 4, 0]]], dtype=dtype) * scale
    bounds = nodal_gradient_bound(grad, [[0, 1]], [0], [1.0], 2)
    np.testing.assert_array_equal(bounds, [50 * scale**2] * 2)


@pytest.mark.parametrize("native", [False, True])
def test_transformed_gradient_range_and_layout(native: bool) -> None:
    from imppy.regncontrol import kernels

    bundle = kernels.cpp_kernels(1) if native else kernels.python_kernels()
    bound = bundle.transformed_gradient_bound
    assert bound is not None
    vertices, point, weight = np.array([[0]], np.int64), np.zeros(1, np.int64), np.ones(1)
    # One row, M = s I and grad = s e_x, so the exact bound is s^4.
    for dtype, exponent in ((np.int32, 16), (np.float16, -15), (np.float32, -80), (np.float32, 80)):
        scale = 2.0**exponent
        matrix = (scale * np.eye(3)[None]).astype(dtype)
        grad = np.array([[[scale, 0, 0]]], dtype=dtype)
        actual = bound(matrix, grad, vertices, point, weight, 1)
        np.testing.assert_array_equal(actual, [scale**4])

    matrix = np.eye(3)[None]
    grad = np.ones((1, 1, 3))
    assert bound(matrix.tolist(), [[[1.0, 0.0, 0.0]]], vertices, point, [1.0], 1)[0] == 1
    for bad in (grad[0], grad[:, :, :2], np.ones((1, 1, 4)), grad * 1j):
        with pytest.raises(ValueError):
            bound(matrix, bad, vertices, point, weight, 1)
    with pytest.raises(ValueError, match="real"):
        bound(matrix * 1j, grad, vertices, point, weight, 1)
    with pytest.raises(ValueError, match="real"):
        bundle.nodal_gradient_bound(grad, vertices, point, weight * 1j, 1)
    pair = bundle.transformed_gradient_bound_pair
    if pair is not None:
        with pytest.raises(ValueError, match="real"):
            pair(matrix, grad, vertices, point, weight, weight * 1j, 1)

    # The first mapped component is exactly one. Rounding the inputs
    # first would cancel it and silently drop the entire stiffness row.
    difference = np.zeros_like(matrix)
    difference[0, 0, :2] = [1, -1]
    # A trailing float makes NumPy infer float64 for the entire row.
    for mixed in ([[[2**53 + 1, 2**53, 0.0]]], (((np.uint64(2**53 + 1), 2**53, 0.0),),)):
        with pytest.raises(ValueError, match="float64"):
            bound(difference, mixed, vertices, point, weight, 1)
    safe = [[[2**53 + 2, 2**53, 0.0]]]
    np.testing.assert_array_equal(bound(difference, safe, vertices, point, weight, 1), [4])
    for integer in (np.int64, np.uint64):
        wide = np.array([[[2**53 + 1, 2**53, 0]]], dtype=integer)
        with pytest.raises(ValueError, match="float64"):
            bound(difference, wide, vertices, point, weight, 1)
        wide[0, 0, 0] += 1
        np.testing.assert_array_equal(bound(difference, wide, vertices, point, weight, 1), [4])

    if np.finfo(np.longdouble).minexp < -1100:
        # A representable product, 2**-100, has a factor below float64.
        tiny = np.ldexp(np.longdouble(1), -1100)
        with pytest.raises(ValueError, match="float64"):
            bound(matrix * tiny, grad * 2.0**1000, vertices, point, weight, 1)


def test_gradient_bound_assembly_and_invalid_rows() -> None:
    from imppy.regncontrol.stability import nodal_gradient_bound, transformed_gradient_bound

    # Two equal point contributions share one node.
    grad = np.tile([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], (2, 1, 1))
    vertices = np.array([[0, 1], [1, 2]])
    index = np.arange(2)
    weights = np.ones(2)
    np.testing.assert_array_equal(
        nodal_gradient_bound(grad, vertices, index, weights, 3), [2.0, 4.0, 2.0]
    )
    with pytest.raises(ValueError, match="transform"):
        transformed_gradient_bound(np.eye(3), grad, vertices, index, weights, 3)
    with pytest.raises(ValueError, match="shapes"):
        nodal_gradient_bound(grad[:1], vertices, index, weights, 3)
    with pytest.raises(ValueError, match="connectivity"):
        nodal_gradient_bound(grad, vertices, index, weights, 2)
    with pytest.raises(ValueError, match="nonnegative"):
        nodal_gradient_bound(grad, vertices, index, -weights, 3)
    # Both local rows fit. Only their assembled sum overflows.
    with np.errstate(over="ignore"), pytest.raises(FloatingPointError, match="gradient-bound rows"):
        nodal_gradient_bound(grad, vertices, index, weights * 2.0**1022, 3)


def test_quadratic_step_limits_at_binary64_endpoints() -> None:
    from imppy.regncontrol.stability import FrozenStepBound, _exceptional_quadratic_cap

    limit = math.nextafter(math.inf, 0.0)
    # With a positive but subnormal coefficient even the largest
    # finite step costs less than this budget.
    assert coupled_step_cap(math.ulp(0.0), 0.0, limit, 0.0) == limit
    assert _exceptional_quadratic_cap(Fraction(), Fraction(), Fraction(1)) == limit
    for a in range(1, 9):
        for b in range(1, 9):
            x, y, r = Fraction(a), Fraction(b), Fraction(3)
            _check_bracket(_exceptional_quadratic_cap(x, y, r), x, y, r)
    bound = FrozenStepBound(1.0, limit, 0.0, 4.0, 1.0, old_lambda=limit, old_rate=0.0)
    assert bound.measure(2.0) == math.inf
    for bad in (replace(bound, old_rate=math.nan), replace(bound, damping_rate=math.nan)):
        assert math.isnan(bad.measure(0.5)) and not bad.accepts(0.5)


def test_rescaled_positive_products() -> None:
    from imppy.regncontrol.bound_math import positive_product

    a, b = 2.0**900, 2.0**-900
    value = positive_product(np.array([a, b, a]), np.array([a, b, a]), np.array([b, a, 0]))
    assert np.all(value >= [a, b, 0])
    np.testing.assert_allclose(value, [a, b, 0], rtol=2e-15, atol=0)
    with pytest.raises(ValueError, match="nonnegative"):
        positive_product(np.zeros(1), np.array([np.inf]))
    with pytest.raises(ValueError, match="at least one"):
        positive_product()


def test_return_budget_is_spent_only_on_commit() -> None:
    from imppy.regncontrol.stability import StepRegrowth

    with pytest.raises(ValueError, match="CFL"):
        StepRegrowth.build(1.0)
    control = StepRegrowth.build(0.5)
    with pytest.raises(ValueError, match="initial step"):
        control.commit(0, 2, 1, 2, 2)
    assert not control.started
    control.commit(0, 0.5, 1, 1, 1)
    control.commit(0.5, 0.125, 1, 1, 1)
    assert control.may_grow(0.125)
    before = control.gain
    dt, closing = control.propose(0.125, 4)
    assert closing and 0.125 < dt < control.target == 0.5
    with pytest.raises(ValueError, match="matching controller"):
        control.commit(0.125, dt, 4, 1, 1)
    offer = (dt, 4.0, closing)
    with pytest.raises(ValueError, match="amplification"):
        control.commit(0.125, dt, 8, 1, 1, admission=offer)
    assert control.gain == before and not control.closed

    # Charge the larger selection bound even if the live bound fell.
    control.commit(0.125, dt, 1, 1, 1, admission=offer)
    required = Fraction(before) * Fraction(63, 64) / (1 - Fraction(dt) ** 2)
    assert required <= control.gain <= control.gain_max <= Fraction(4, 3)
    assert control.closed and not control.may_grow(0.125)


@pytest.mark.parametrize(("dt", "lam"), [(2.0**-1023, 2.0**1023), (2.0**1023, 2.0**-1073)])
def test_extreme_step_measures(dt: float, lam: float) -> None:
    from imppy.regncontrol.stability import FrozenStepBound, stability_budget_values

    # The staggered product dt² overflows or underflows in isolation.
    # Both weighted endpoint measures are representable exactly.
    ordinary = float(Fraction(dt) ** 2 * Fraction(lam))
    limit = FrozenStepBound(
        cap=dt,
        lambda_bound=lam,
        damping_rate=0,
        budget=ordinary,
        previous=dt,
        old_lambda=lam / 2,
        old_rate=0,
    )
    assert limit.event_measure(dt) == 0.75 * ordinary
    assert limit.ordinary_measure(dt) == ordinary and limit.accepts(dt)
    assert not replace(limit, old_rate=None).accepts(dt)
    assert not replace(limit, old_lambda=math.nan).accepts(dt)
    assert not limit.accepts(0)
    element, other, total, _, available = stability_budget_values(dt, lam, lam, 0.5)
    assert (element, other, total) == (ordinary, ordinary, 2 * ordinary)
    assert available == (math.nextafter(1.0, 0.0) if ordinary < 1 else 0.0)


def test_step_caps_with_no_new_stiffness() -> None:
    assert coupled_step_cap(0, 2, 3, 1) == 0.5
    assert coupled_step_cap(math.inf, 0, 1, 1) == 0
    assert event_step_cap(2, 0, 0.5, 1, 1.5, 1) == 0.5
    assert event_step_cap(0, 0, 1, 0, 0.5, 1) == 0
    assert event_step_cap(0, 0, 1, 0, 1, 1) > 0
    assert event_step_cap(0, math.nan, 0, 0, 1, 1) == 0
    with pytest.raises(ValueError, match="budget"):
        event_step_cap(0, 1, 0, 0, -1, 0)
    with pytest.raises(ValueError, match="budget"):
        coupled_step_cap(0, 0, 1, -1)


def test_step_caps_with_empty_and_scaled_operators() -> None:
    from imppy.regncontrol import stability as dt

    ref = dt.ReferenceWaveBound(0.5, 0.25, 16)
    assert dt.barrier_stiffness_bound(0, ref) == 0
    with pytest.raises(ValueError, match="requires its reference"):
        dt.barrier_stiffness_bound(1, ref)
    with pytest.raises(ValueError, match="invalid barrier stiffness ratio"):
        dt.barrier_stiffness_bound(-1, ref)
    ref = replace(ref, lambda_barrier_reference=32)
    assert dt.barrier_stiffness_bound(2, ref) == 64
    with pytest.raises(ValueError, match="reference stiffness"):
        dt.barrier_stiffness_bound(1e308, ref)

    # Half of dt * (dt + previous) equals 1 at the positive
    # root dt=1 for previous=1, including subnormal coefficients.
    for scale in (math.ulp(0.0), 1.0, 2.0**1023):
        assert dt._variable_step_dt_cap(scale, scale, 1) == 1
    assert dt._variable_step_dt_cap(-1, 1, 1) == 0
    assert dt._variable_step_dt_cap(1, 0, 1) == 0
    assert dt._variable_step_dt_cap(0, 1, 1) == 1e9
    assert coupled_step_cap(0, 2, 4, 1) == 1
    assert event_step_cap(0, 0, 2, 4, 6, 1) == 1
    for value in (0, math.nan, -1):
        with pytest.raises(ValueError, match="committed timestep"):
            dt.record_committed_step({}, value)
        with pytest.raises(ValueError, match="nonincreasing"):
            dt.nonincreasing_step_cap(1, value if value else math.inf)


def test_dissipation_preserves_gross_injection() -> None:
    from imppy.constitutive.energy import EnergyTransfers
    from imppy.regncontrol.work import _book_dissipation, _endpoint_mean

    largest = float(np.finfo(float).max)
    assert _endpoint_mean((largest, largest)) == largest
    assert _endpoint_mean((-largest, largest)) == 0
    for invalid in (math.inf, math.nan):
        with pytest.raises(FloatingPointError, match="endpoint work"):
            _endpoint_mean((invalid, 0.0))
    totals = EnergyTransfers()
    for value in (-2.0, 5.0):
        _book_dissipation(totals, "bulk", "visc", value)
    assert totals.visc == 3 and totals.bulk_injection == 2
    _book_dissipation(totals, "bulk", "visc", math.nan)
    assert totals.numerical_nonfinite == 1 and math.isnan(totals.visc)


def test_wedge_validity_under_orientation_reversal() -> None:
    cells = np.stack([WEDGE, -WEDGE])
    refs = validity.wedge_ref(np.stack([WEDGE, WEDGE]))
    for evaluate in (validity.wedge_validity, cpp_kernels(1).wedge_validity):
        verdict, minimum = evaluate(cells, refs)
        assert verdict[0] == 1 and verdict[1] != 1
        # det J scales with height, 1 + 0.1 (r - s), before reflection.
        np.testing.assert_allclose(minimum, [0.9, -1.1], rtol=2e-14)
