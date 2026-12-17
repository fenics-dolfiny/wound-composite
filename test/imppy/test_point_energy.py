"""Point energy, plastic work, damage release and thermal accounts."""

import numpy as np
import numpy.typing as npt
import pytest

from imppy.config import ThermalConfig
from imppy.constitutive import damage, energy, kernels
from imppy.constitutive.thermal import AdiabaticState
from imppy.constitutive.thermoelastic import MeanThermoelastic


@pytest.mark.parametrize(
    ("offsets", "counts", "points", "reason"),
    [
        ([0.0, 2.0], [2], 2, "integer arrays"),
        ([0, 1], [1, 1], 2, "shapes"),
        ([0, 1], [1], True, "n_gp must be an integer"),
        ([1, 2], [1], 2, "run from 0"),
        ([0, 1, 1], [1, 0], 1, "element 1 has count"),
        ([0, 1, 3], [1, 1], 3, "element 1 has offsets"),
        (np.array([0, 254, 1], np.uint8), np.array([254, 3], np.uint8), 1, "increasing"),
        (np.array([0, 2**63], np.uint64), np.array([2**63], np.uint64), 2**63, "int64"),
    ],
)
def test_invalid_point_partition(
    offsets: npt.ArrayLike, counts: npt.ArrayLike, points: int, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        damage.block_partition(offsets, counts, points)


def test_reference_length_uses_finite_cell_volumes() -> None:
    offsets = np.array([0, 1, 3], np.uint8)
    counts = np.array([1, 2], np.uint8)
    blocks = damage.block_partition(offsets, counts, 3)
    offsets.fill(0)
    counts.fill(0)
    assert not blocks.offsets.flags.writeable and not blocks.counts.flags.writeable
    cells, points = damage.characteristic_length(np.array([1.0, 2.0, 6.0]), blocks)
    np.testing.assert_array_equal(cells, [1.0, 2.0])
    np.testing.assert_array_equal(points, [1.0, 2.0, 2.0])
    for weights, reason in (
        ([1.0, 2.0], "weights must have shape"),
        ([1.0, -1.0, 2.0], "point 1"),
        ([1.0, 0.0, 0.0], "element 1"),
        ([1.0, 1e308, 1e308], "element 1"),
    ):
        with pytest.raises(ValueError, match=reason):
            damage.characteristic_length(np.array(weights), blocks)


def test_element_means_preserve_representable_extremes() -> None:
    from imppy.constitutive.element_means import positive_block_mean, positive_label_mean

    # Both products in the first cell overflow and both in the second
    # underflow. Their means and the unrelated third mean are exact.
    a, b = 2.0**600, 2.0**-600
    values = [a, 3 * a, -b, 3 * b, 6.0, 2.0, a]
    weights = [a, a, b, b, 3.0, 1.0, 0.0]
    expected = [2 * a, 2 * a, b, b, 5.0, 5.0, 5.0]
    with np.errstate(all="raise"):
        blocks = positive_block_mean(values, weights, [0, 2, 4, 7], [2, 2, 3])
        labels = positive_label_mean(values, weights, [4, 4, 0, 0, 7, 7, 7])
    np.testing.assert_array_equal(blocks, expected)
    np.testing.assert_array_equal(labels, expected)
    with pytest.raises(FloatingPointError, match="unresolved normalized"):
        positive_label_mean([a, b], [a, b], [0, 0])
    with pytest.raises(ValueError, match="positive total"):
        positive_block_mean([1.0, 2.0], [0.0, 0.0], [0, 2], [2])
    with pytest.raises(ValueError, match="nonnegative integer"):
        positive_label_mean([1.0, 2.0], [1.0, 1.0], [0, -1])
    with pytest.raises(IndexError, match="representable"):
        positive_block_mean([1.0], [1.0], np.array([0, 2**63], np.uint64), [1])
    with pytest.raises(ValueError, match="positive block lengths"):
        positive_block_mean([1.0], [1.0], [0, 1], [2])


@pytest.fixture(scope="module", params=["python", "native"])
def material(request: pytest.FixtureRequest) -> kernels.ConstitutiveKernels:
    return kernels.python_kernels() if request.param == "python" else kernels.cpp_kernels(1)


def test_element_jacobian_extrema(material: kernels.ConstitutiveKernels) -> None:
    from imppy.fem.active_cells import min_element_average_J

    minimum = material.element_J_min_parts
    assert minimum([0.0], [0.0], [np.nan]) == (np.inf, 0)
    active = [0.0, 0.25, 1.0]
    volume = [0.0, 2.0**-600, 2.0]
    integral = [np.nan, -(2.0**-601), 1.0]
    assert minimum(active, volume, integral) == (-0.5, 2)
    assert min_element_average_J(active, volume, integral) == -0.5
    with pytest.raises(RuntimeError, match="no existing"):
        min_element_average_J([0.0], [1.0], [0.0])
    for v, j in ((0.0, 1.0), (1.0, np.nan), (1e-300, 1e300)):
        assert minimum([1.0], [v], [j]) == (-np.inf, 1)
        with pytest.raises(FloatingPointError, match="invalid existing"):
            min_element_average_J([1.0], [v], [j])
    # A worker with corrupt activity and no other live cells must
    # propagate failure through the global minimum.
    assert minimum([np.nan], [1.0], [1.0]) == (-np.inf, 0)
    with pytest.raises(FloatingPointError, match="invalid existing"):
        min_element_average_J([np.nan], [1.0], [1.0])


def test_failed_point_owners(material: kernels.ConstitutiveKernels) -> None:
    select = material.elements_with_points
    owners = np.array([2, 0, 2, 1])
    np.testing.assert_array_equal(
        select([True, False, True, True], owners, 4), [False, True, True, False]
    )
    for ids in (np.array([-1]), np.array([4]), np.array([1.2]), np.array([2**63], np.uint64)):
        with pytest.raises(IndexError):
            select([True], ids, 4)
    with pytest.raises(ValueError):
        select([True], owners, 4)
    with pytest.raises(ValueError):
        select([True], np.array([0]), -1)


def test_mixed_failure_thresholds(material: kernels.ConstitutiveKernels) -> None:
    blocks = damage.block_partition([0, 1, 4], [1, 3], 4)
    threshold = damage.element_failure_thresholds
    required = threshold(2, blocks.counts, eligible=[False, True])
    np.testing.assert_array_equal(required, [1, 2])
    assert not required.flags.writeable
    failed = np.array([True, True, False, True])
    np.testing.assert_array_equal(material.element_failure(failed, blocks), [True, False])
    np.testing.assert_array_equal(
        material.element_failure(failed, blocks, min_failed_points=required), [True, True]
    )
    for policy, counts, reason in (
        (2, [1, 3], "exceeds"),
        (True, [1], "threshold"),
        (0, [1], "positive"),
        ("all", [0], "counts"),
        (np.array([2]), [1], "actual GP count"),
    ):
        with pytest.raises(ValueError, match=reason):
            threshold(policy, counts)
    with pytest.raises(ValueError, match="eligible"):
        threshold(1, [1], eligible=[1])
    with pytest.raises(ValueError, match="bool array"):
        material.element_failure(failed.astype(int), blocks)


def test_tensile_degradation_uses_volume_weights() -> None:
    blocks = damage.block_partition([0, 2], [2], 2)
    weights = np.array([1.0, 3.0])
    d = np.array([0.0, 1.0])
    np.testing.assert_array_equal(damage.element_degradation(d, weights, blocks), [0.75, 0.75])
    pressure, _ = damage.damaged_pressure([8, -8], 1 - d, weights, blocks)
    np.testing.assert_array_equal(pressure, [6, -8])
    with pytest.raises(ValueError, match="pressure"):
        damage.damaged_pressure([np.nan, 0], d, weights, blocks)
    with pytest.raises(ValueError, match="degradation"):
        damage.element_degradation(-d, weights, blocks)
    with pytest.raises(ValueError, match="values"):
        damage.block_mean(d[:1], weights, blocks)


def test_damage_dissipation_range(material: kernels.ConstitutiveKernels) -> None:
    # Products overflow before multiplying by the damage increment.
    high = 2.0**600
    weights = np.full(3, high)
    density = np.array([high, high, 1.0 / high])
    total, terms = material.damage_dissip(weights, density, np.array([0.0, 1.0 / high, 0.5]))
    np.testing.assert_array_equal(terms, [0.0, high, 0.5])
    assert total == high
    for invalid in (weights[:2], -weights):
        with pytest.raises(ValueError, match="weight"):
            material.damage_dissip(invalid, density, weights)


def test_damage_card_and_trial_validation(material: kernels.ConstitutiveKernels) -> None:
    from dataclasses import replace

    strength = damage.Strength(8, 0, 1, 0, 1, np.inf)
    card = damage.DamageParams(2, 0, 0, 0, 0, 1, damage.RATE_LOG, 4, 0.5, strength, False)
    for invalid, field in (
        (replace(card, D1=np.ones(3)), "D1"),
        (replace(card, g_f=np.array([1.0, 0.0])), "g_f"),
        (replace(card, D2=np.nan), "D2"),
        (replace(card, rate_law=True), "rate_law"),
        (replace(card, rate_law=np.array(1.0)), "rate_law"),
        (replace(card, rate_law=np.array([-1, 1])), "rate_law"),
    ):
        with pytest.raises(ValueError, match=field):
            damage.resolve_params(invalid, 2)

    params = damage.resolve_params(card, 2)
    state = damage.DamageState(np.zeros(2), np.zeros(2))
    one = np.ones(2)
    inputs = dict(
        params=params,
        state=state,
        idx=np.arange(2),
        dt=1.0,
        dep=one,
        ep_old=one,
        q=one,
        p=one,
        J=one,
        ln_rate_strength=None,
    )
    for key, value, reason in (
        ("state", damage.DamageState(one, one[:1]), "one shape"),
        ("params", damage.resolve_params(card, 1), "resolved for"),
        ("idx", [0.0, 1.0], "integer"),
        ("idx", [1, 2], "out of range"),
        ("idx", [1, 1], "repeats"),
        ("dt", 0.0, "dt"),
        ("dep", one[:1], "shape of idx"),
        ("theta_star", [0, 1.01], "lane 1"),
    ):
        with pytest.raises(ValueError, match=reason):
            material.damage_step(**(inputs | {key: value}))
    np.testing.assert_array_equal(state.D, 0)
    np.testing.assert_array_equal(state.omega, 0)


def test_damage_rate_conventions() -> None:
    d3 = damage.normalize_d3(2.0, "abaqus")
    assert d3 == damage.normalize_d3(-2.0, "johnson-cook-1985")
    laws = np.array([damage.RATE_LOG, damage.RATE_RAW, damage.RATE_POWER])
    strain = damage.jc_failure_strain(
        0.5, 0.25, D1=1.0, D2=2.0, D3=d3, D4=0.5, D5=2.0, theta_star=0.25, rate_law=laws
    )
    expected = 1.5 * (1 + 2 / np.e) * np.array([1.0, 1.0 - np.log(2.0), np.sqrt(1.25)])
    np.testing.assert_allclose(strain, expected, rtol=1e-14)
    with pytest.raises(ValueError, match="convention"):
        damage.normalize_d3(2.0, "auto")
    with pytest.raises(ValueError, match="rate_law"):
        damage.rate_law_code("auto")


def test_damage_rate_range(material: kernels.ConstitutiveKernels) -> None:
    # dt and the reference rate are individually representable.
    # Their product loses range in either direction. No point initiates.
    laws = np.array([damage.RATE_LOG, damage.RATE_RAW, damage.RATE_POWER])
    strength = damage.Strength(8, 0, 1, 0, 1, np.inf)
    state = damage.DamageState(np.zeros(3), np.zeros(3))
    for k in (-600, 600):
        dt = 2.0**k
        card = damage.DamageParams(2, 0, 0, 1 / 2048, 0, dt, laws, 4, 0.5, strength, False)
        trial = material.damage_step(
            damage.resolve_params(card, 3),
            state,
            idx=np.arange(3),
            dep=np.ones(3),
            dt=dt,
            ep_old=np.zeros(3),
            q=np.full(3, 8.0),
            p=np.zeros(3),
            J=np.ones(3),
            ln_rate_strength=None,
        )
        # For |log2(rate)| = 1200, adding one changes the power
        # factor by less than double precision.
        log_rate = -2 * k * np.log(2.0)
        factors = np.array(
            [1 + max(log_rate, 0.0) / 2048, 1 + log_rate / 2048, 2.0 ** (max(-2 * k, 0) / 2048)]
        )
        assert not trial.bad.any(), trial.reason
        np.testing.assert_allclose(trial.omega, 0.5 / factors, rtol=2e-14)
        np.testing.assert_array_equal(trial.D, 0.0)


def test_scattered_damage_failures(material: kernels.ConstitutiveKernels) -> None:
    # Full-state order: invalid strain, unselected, invalid J, overflow
    # of reference work, then two good points after initiation.
    strength = damage.Strength(8, 0, 1, 0, 1, np.inf)
    card = damage.DamageParams(
        np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        0,
        0,
        0,
        0,
        1,
        damage.RATE_LOG,
        4,
        0.5,
        strength,
        False,
    )
    params = damage.resolve_params(card, 6)
    state = damage.DamageState(np.zeros(6), np.zeros(6))
    idx = np.array([4, 3, 2, 5, 0])
    trial = material.damage_step(
        params,
        state,
        idx=idx,
        dep=np.array([2.0, 2.0, 2.0, 9.0, 2.0]),
        dt=1.0,
        ep_old=np.zeros(5),
        q=np.full(5, 8.0),
        p=np.zeros(5),
        J=np.array([1.0, 1e308, 0.0, 1.0, 1.0]),
        ln_rate_strength=None,
    )
    np.testing.assert_array_equal(trial.bad, [True, False, True, True, False, False])
    np.testing.assert_array_equal(trial.omega, [0, 0, 0, 0, 1, 1])
    np.testing.assert_allclose(trial.D, [0.0, 0.0, 0.0, 0.0, 1 - np.exp(-1.0), 0.99], rtol=1e-14)
    np.testing.assert_array_equal(trial.dD, trial.D)
    np.testing.assert_array_equal(trial.truncated, 0.0)
    np.testing.assert_array_equal(state.D, 0.0)
    np.testing.assert_array_equal(state.omega, 0.0)


def test_weighted_release_matches_energy_decrease(material: kernels.ConstitutiveKernels) -> None:
    # Two unequal quadrature volumes in one cell, then an excluded cell
    # whose stored fields cannot be evaluated. Both active s:s equal 16.
    pressure = np.array([4.0, -2.0, np.nan])
    stress = tuple(
        np.array([a, b, np.inf])
        for a, b in zip(
            [2.0, -2.0, 0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 2.0, 2.0], strict=True
        )
    )
    bulk = np.array([4.0, 4.0, 0.0])
    shear = np.array([2.0, 2.0, -1.0])
    jacobian = np.array([2.0, 0.5, -1.0])
    active = np.array([True, True, False])
    volumes = np.array([1.0, 3.0, 2.0])
    with np.errstate(all="raise"):
        dev, tension, compression = energy.hypo_energy_densities(
            pressure, stress, bulk, shear, jacobian, active
        )
    np.testing.assert_array_equal(dev, [4.0, 1.0, 0.0])
    np.testing.assert_array_equal(tension, [4.0, 0.0, 0.0])
    np.testing.assert_array_equal(compression, [0.0, 0.25, 0.0])
    blocks = damage.block_partition([0, 2, 3], [2, 1], 3)
    initial = np.array([0.25, 0.75, 0.5])
    increment = np.array([0.125, 0.25, 0.0])
    stored, release = material.damaged_energy(dev, tension, compression, initial, volumes, blocks)
    # The first cell has mean intact fraction 3/8 and mean tensile
    # energy density 1. Compression contributes to storage only.
    np.testing.assert_array_equal(stored, [4.5, 1.5, 0.0])
    np.testing.assert_array_equal(release, [5.0, 2.0, 0.0])
    total, per_point = material.damage_dissip(volumes, release, increment)
    np.testing.assert_array_equal(per_point, [0.625, 1.5, 0.0])
    final, _ = material.damaged_energy(
        dev, tension, compression, initial + increment, volumes, blocks
    )
    assert total == 2.125 == stored.sum() - final.sum()
    weighted = material.strain_energy_points(
        active.astype(float),
        pressure,
        stress,
        kappa_gp=bulk,
        mu_gp=shear,
        mgp_diag=volumes,
        gp_J=jacobian,
        d=np.array([0.75, 0.25, np.nan]),
        dbar=np.array([0.375, 0.375, np.nan]),
    )
    np.testing.assert_array_equal(weighted, stored)


def test_scaled_stress_squares(material: kernels.ConstitutiveKernels) -> None:
    # Squaring stress directly would overflow or underflow. The energy
    # remains representable after division by the modulus in both cases.
    magnitude = np.array([2.0**600, 2.0**-600])
    modulus = np.array([2.0**800, 2.0**-800])
    pressure = magnitude * [1.0, -1.0]
    shear = (np.zeros(2),) * 5 + (magnitude,)
    exact = np.array([2.0**399, 2.0**-401])
    dev, plus, minus = energy.hypo_energy_densities(
        pressure, shear, modulus, modulus, None, np.ones(2, dtype=bool)
    )
    np.testing.assert_array_equal(dev, exact)
    np.testing.assert_array_equal(plus, [exact[0], 0.0])
    np.testing.assert_array_equal(minus, [0.0, exact[1]])
    result = material.strain_energy_points(
        np.array([0.5, 0.25]),
        pressure,
        shear,
        kappa_gp=modulus,
        mu_gp=modulus,
        mgp_diag=np.array([4.0, 0.5]),
        gp_J=np.array([0.25, 4.0]),
    )
    np.testing.assert_array_equal(result, exact)


def test_hyper_energy_rescales_before_range_loss(material: kernels.ConstitutiveKernels) -> None:
    # First weighted density underflows. The second pair of densities
    # overflows on addition. Both final integrals are representable.
    small, large = 2.0**-600, 2.0**1023
    weights = np.array([small, 0.25])
    volumes = np.array([1 / small, 1.0])
    density = np.array([small, large])
    zero = np.zeros(2)
    raw = material.hyper_energy_points(
        weights, volumes, w_ref=density, w_dev=zero, u_plus=zero, u_minus=zero
    )
    split = material.hyper_energy_points(
        weights,
        volumes,
        w_ref=zero,
        w_dev=density,
        u_plus=density,
        u_minus=zero,
        d=np.array([0.25, 1.0]),
        dbar=np.array([0.5, 1.0]),
    )
    np.testing.assert_array_equal(raw, [small, large / 4])
    np.testing.assert_array_equal(split, [0.75 * small, large / 2])


def test_hyper_reference_volume_and_inactive_fields(material: kernels.ConstitutiveKernels) -> None:
    # The inactive point's data and the unused representation are invalid.
    weight = np.array([0.5, 0.25, 0.0])
    volume = np.array([2.0, 8.0, 1.0])
    unused = np.full(3, np.nan)
    before = material.hyper_energy_points(
        weight,
        volume,
        w_ref=np.array([10.0, 6.0, np.inf]),
        w_dev=unused,
        u_plus=unused,
        u_minus=unused,
    )
    np.testing.assert_array_equal(before, [10.0, 12.0, 0.0])
    after = material.hyper_energy_points(
        weight,
        volume,
        w_ref=unused,
        w_dev=np.array([2.0, 4.0, np.nan]),
        u_plus=np.array([8.0, 0.0, np.inf]),
        u_minus=np.array([0.0, 2.0, np.nan]),
        d=np.array([0.75, 0.25, np.nan]),
        dbar=np.array([0.5, 0.5, np.nan]),
    )
    np.testing.assert_array_equal(after, [5.5, 6.0, 0.0])


@pytest.mark.parametrize("channel", ["pressure", "shear", "bulk", "modulus", "jacobian"])
def test_invalid_active_point_is_rejected(channel: str) -> None:
    fields = {name: np.ones(2) for name in ("pressure", "shear", "bulk", "modulus", "jacobian")}
    fields[channel][1] = np.nan if channel in ("pressure", "shear") else 0.0
    stress = (np.zeros(2),) * 5 + (fields["shear"],)

    def evaluate(mask: npt.NDArray[np.bool_]) -> tuple[npt.NDArray[np.float64], ...]:
        return energy.hypo_energy_densities(
            fields["pressure"], stress, fields["bulk"], fields["modulus"], fields["jacobian"], mask
        )

    dev, plus, minus = evaluate(np.array([True, False]))
    np.testing.assert_array_equal([dev, plus, minus], [[0.5, 0.0], [0.5, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="included"):
        evaluate(np.ones(2, dtype=bool))


def test_energy_layout_and_release_sign(material: kernels.ConstitutiveKernels) -> None:
    one = np.ones(2)
    zero = np.zeros(2)
    blocks = damage.block_partition([0, 2], [2], 2)
    with pytest.raises(ValueError, match="zero total weight"):
        material.damaged_energy(one, one, one, zero, zero, blocks)
    with pytest.raises(ValueError, match="non-negative"):
        material.damaged_energy(one, -one, one, zero, one, blocks)
    with pytest.raises(ValueError, match="negative damage increment"):
        material.damage_dissip(one, one, -one)
    with pytest.raises(ValueError, match="negative energy release"):
        material.damage_dissip(one, -one, one)


def test_thermal_pressure_domain(material: kernels.ConstitutiveKernels) -> None:
    evaluate = material.hypo_thermal_volume
    one = np.ones(1)
    # The cutoff compares log(J/H) with log(floor)/floor.
    pressure, _ = evaluate(one, one / 2, one, 0.5)
    np.testing.assert_allclose(pressure, -np.log(2.0))
    with pytest.raises(ValueError, match="HYPO_THERMAL_PRESSURE_FLOOR"):
        evaluate(one, one / 4, one, 0.5)
    with pytest.raises(ValueError, match="volume inputs"):
        evaluate(one, one, -one, 0.5)
    # K H overflows but the potential stays finite near free expansion.
    k, h = np.ldexp(one, 600), np.ldexp(one, 424)
    pressure, potential = evaluate(k, 1.5 * h, h, 0.5)
    np.testing.assert_allclose(pressure / k, np.log(1.5), rtol=2e-15)
    np.testing.assert_allclose(np.ldexp(potential, -1024), 1.5 * np.log(1.5) - 0.5, rtol=2e-15)
    with pytest.raises((FloatingPointError, RuntimeError), match="nonfinite hypo thermal"):
        evaluate(k, 4 * h, h, 0.5)


def test_thermal_cell_volume_and_expansion() -> None:
    room = np.full(2, 300.0)
    one = np.ones(2)

    def build(
        weights: npt.NDArray[np.float64],
        *,
        floor: float = 0.1,
        model: str = "hypo",
        kappa: npt.NDArray[np.float64] = one,
    ) -> MeanThermoelastic:
        return MeanThermoelastic.build(
            room, one, one / 100, kappa, weights, [0, 2], np.array([2]), floor, model=model
        )

    weights = np.array([3.0, 1.0])
    law = build(weights)
    weights[:] = 0
    np.testing.assert_array_equal(law.expansion([300, 400]), [2.75, 2.75])
    for invalid in (weights, one[:1], np.full(2, np.inf), np.full(2, 1e308)):
        with pytest.raises(ValueError, match="thermoelastic"):
            build(invalid)
    with pytest.raises(ValueError, match="compression floor"):
        build(one, floor=1.0)
    with pytest.raises(ValueError, match="model"):
        build(one, model="unknown")
    with pytest.raises(ValueError, match="single bulk modulus"):
        build(one, kappa=np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="temperature"):
        law.expansion([300])
    with pytest.raises(ValueError, match="stretch"):
        law.expansion([300, 200])
    with pytest.raises(ValueError, match="degradation"):
        law.evaluate(room, one, -one)
    with pytest.raises(ValueError, match="heat"):
        law.advance(room, one, one, one, one, -one)


def test_log_mean_temperature_derivative() -> None:
    from decimal import Decimal, localcontext

    from imppy.constitutive.thermoelastic import inverse_log_mean

    # Squared temperatures, squared ratios or reciprocals can lose
    # range even though the inverse mean and its slope are finite.
    old = np.array([2.0**-500, 2.0**100, 2.0**500, 2.0**513, 400.0, 2.0**-1030])
    new = np.array([2.0**100, 2.0**-500, 2.0**-1030, 2.0**513, 300.0, 2.0**-1074])
    expected = []
    with localcontext() as ctx:
        ctx.prec = 70
        for x, y in zip(old, new, strict=True):
            a, b = Decimal(float(x)), Decimal(float(y))
            mean = (b.ln() - a.ln()) / (b - a) if a != b else 1 / a
            slope = (1 / b - mean) / (b - a) if a != b else -1 / (2 * a * a)
            expected.append((float(mean), float(slope)))
    inv, deriv = inverse_log_mean(old, new)
    np.testing.assert_allclose(np.column_stack((inv, deriv)), expected, rtol=2e-14, atol=0)


def test_coupled_heat_capacity(material: kernels.ConstitutiveKernels) -> None:
    # One regular point, then a cell with volume fractions 1/4 and 3/4.
    # At room temperature and ln J = -2 the latter entropy Jacobian is
    # K alpha² times (diag(4,-1) + 9 * ones ⊗ fractions). Volume weighting
    # gives a positive definite matrix despite the negative local term.
    room = np.full(3, 300.0)
    bulk = 1e11
    capacity = np.array([4.8e6, 4.8e6, 3.3e6])
    weights = np.array([1.0, 1.0, 3.0])
    alpha = np.full(3, 1e-4)
    law = MeanThermoelastic.build(
        room, capacity, alpha, np.full(3, bulk), weights, [0, 1, 3], np.array([1, 2]), 0.04
    )
    intact = np.ones(3)
    J = np.exp([0.0, -2.0, -2.0])
    advance = material.thermoelastic_advance
    _, response = advance(law, room, J, intact, J, intact, np.zeros(3))
    matrix = 1e3 * np.array([[7, 0, 0], [0, 6.25, 6.75], [0, 2.25, 5.75]])
    rhs = np.array([1.0, 2.0, -3.0])
    solution = law.solve_entropy_jacobian(response, rhs)
    np.testing.assert_allclose(solution, np.linalg.solve(matrix, rhs), rtol=1e-13)
    with pytest.raises(ValueError, match="entropy correction"):
        law.solve_entropy_jacobian(response, rhs, np.nan)
    with pytest.raises(ValueError, match="coupled heat capacity"):
        law.solve_entropy_jacobian(response, rhs, np.array([-8000.0, 0.0, 0.0]))
    # Frozen-entropy correction from the dense inverse and pressure slopes.
    slope = 3e-4 * bulk / J
    correction = slope * np.linalg.solve(matrix, slope)
    expected = np.average(correction[1:], weights=[1, 3])
    np.testing.assert_allclose(
        response.bulk_adiabatic, [correction[0], expected, expected], rtol=1e-13
    )
    # Stronger compression first makes the Schur complement negative,
    # then leaves two nonpositive diagonals in the same cell.
    for log_j in (-2.5, -3.0):
        J[1:] = np.exp(log_j)
        with pytest.raises((ValueError, RuntimeError), match="THERMAL_CAPACITY_INVALID"):
            advance(law, room, J, intact, J, intact, np.zeros(3))


@pytest.mark.parametrize("initiation", [1.0, 2.0])
def test_melt_heat_and_removal(material: kernels.ConstitutiveKernels, initiation: float) -> None:
    # Flow stress and G_f/h_e both equal 8. Only strain past initiation
    # consumes fracture work. Plastic heat alone reaches Tmelt exactly.
    intact = np.exp(initiation - 2)
    strength = damage.Strength(8, 0, 1, 0, 1, np.inf)
    card = damage.DamageParams(initiation, 0, 0, 0, 0, 1, damage.RATE_LOG, 4, 0.5, strength, True)
    params = damage.resolve_params(card, 2)
    zero = np.zeros(2)
    trial = material.damage_step(
        params,
        damage.DamageState(zero, zero),
        idx=np.array([0]),
        dep=np.array([2.0]),
        dt=1.0,
        ep_old=np.zeros(1),
        q=np.array([8.0]),
        p=np.zeros(1),
        J=np.ones(1),
        ln_rate_strength=None,
    )
    assert not trial.bad.any()
    np.testing.assert_allclose(trial.dD, [1 - intact, 0], rtol=1e-14)
    room = np.full(2, 300.0)
    capacity = np.full(2, 4.0)
    weights = np.array([3.0, 2.0])
    config = ThermalConfig(True, True, 0.5, 0.25, 0.99, "damage")
    state = AdiabaticState.build(
        room.copy(), room, np.array([302.0, 400.0]), capacity, weights, config
    )
    alpha = np.array([0.0, 0.001])
    counts = np.ones(2, dtype=np.int64)
    law = MeanThermoelastic.build(
        room, capacity, alpha, np.full(2, 1000.0), weights, [0, 1, 2], counts, 0.25, model="hypo"
    )
    state.enable_expansion(law, material.thermoelastic_advance)
    # Cell 1 melts. In cell 2 prescribe compression for an isentropic
    # rise to 306 K by solving C ln(T/T0) + K(J/H - 1) H' = 0 for J.
    caloric_entropy = 4 * np.log(306 / 300)
    J = np.array([1.0, 1.006**3 * (1 - caloric_entropy / (3 * 1.006**2))])
    activity = np.array([0.5, 1.0])
    state.stage_plastic(np.array([16.0, 0.0]))
    with pytest.raises(RuntimeError, match=r"THERMAL_MELT_UNSUPPORTED:.*eligible"):
        state.prepare(activity, jacobian=J, degradation=1 - trial.D)
    proposal = state.prepare(
        activity,
        damage=trial,
        damage_eligible_points=np.array([True, False]),
        params=params,
        release=np.array([16.0, 0.0]),
        jacobian=J,
        degradation=1 - trial.D,
    )
    assert proposal.damage is not None
    np.testing.assert_array_equal(proposal.damage.D, [1, 0])
    np.testing.assert_array_equal(proposal.damage.dD, [1, 0])
    np.testing.assert_allclose(trial.D, [1 - intact, 0], rtol=1e-14)
    state.commit(proposal, activity)
    np.testing.assert_allclose(state.temperature, [303, 306], rtol=0, atol=1e-10)
    # Cell 1 receives 8 + 4 per reference volume. Cell 2 has only
    # reversible exchange. Removing each cell transfers its signed energy.
    exchange = 2 * (4 * 6 - 306 * caloric_entropy)
    remaining = np.array([0.0, 1.0])
    state.remove_activity(activity, remaining)
    # The removed hot point must stay inactive even with no damage trial.
    state.commit(state.prepare(remaining, jacobian=J, degradation=np.ones(2)), remaining)
    np.testing.assert_array_equal(state.degradation, [0, 1])
    np.testing.assert_allclose(
        state.account(remaining), [18, exchange, 18, 12 * intact, 1, exchange], rtol=1e-10
    )
    with pytest.raises(ValueError, match="cannot increase activity"):
        state.remove_activity(remaining, activity)
    state.remove_activity(remaining, zero)
    np.testing.assert_allclose(
        state.account(zero), [18, 0, 18 + exchange, 12 * intact, 1, exchange], rtol=1e-10
    )


def test_jc_cap_crossing(material: kernels.ConstitutiveKernels) -> None:
    # Flow stress 1 + 6 min(ep,2)^n. The last increment is smaller
    # than one spacing at ep=1 but still contributes work.
    tiny = 2.0**-60
    ep = np.array([0, 0, 0, 1, 2, 3, 1], dtype=float)
    dep = np.array([1, 1, 1, 2, 1, 0, tiny])
    n = np.array([0.5, 1, 2, 2, 2, 2, 2])
    cap = np.full_like(ep, 2)
    B = np.full_like(ep, 6)
    args = None, np.ones_like(ep), B, n, np.zeros_like(ep), cap
    np.testing.assert_array_equal(material.jc_sigma(ep, *args), [1, 1, 1, 7, 25, 25, 7])
    np.testing.assert_array_equal(material.jc_dsigma(ep, B, n, cap), [np.inf, 6, 0, 12, 0, 0, 12])
    # From 1 to 3, the integral is [s + 2s³] from 1 to 2, then 25.
    work = material.jc_plastic_work(ep, dep, *args)
    np.testing.assert_allclose(work, [5, 4, 3, 40, 25, 0, 7 * tiny], rtol=2e-15, atol=0)


def test_jc_cubic_range(material: kernels.ConstitutiveKernels) -> None:
    # x³ underflows or overflows. Rate hardening by 2^800 or softening
    # by 1 - (1/2)^(2^-800) brings both products back into range.
    x = np.array([2.0**-400, 2.0**400])
    B = np.ones(2)
    n = np.full(2, 3.0)
    cap = 2 * x
    C = np.array([2.0**800, 0.0])
    m = np.array([1.0, 2.0**-800])
    args = np.ones(2), np.zeros(2), B, n, C, cap, m, np.array([0.0, 0.5])
    stress = x * [1, np.log(2)]
    np.testing.assert_allclose(material.jc_dsigma(x, B, n, cap), 3 * x**2, rtol=1e-14, atol=0)
    np.testing.assert_allclose(material.jc_sigma(x, *args), stress, rtol=5e-13, atol=0)
    # Integrate the cubic from x to 2x and the plateau from 2x to 3x.
    with np.errstate(all="raise"):
        work = material.jc_plastic_work(x, 2 * x, *args)
    np.testing.assert_allclose(work, (15 / 4 + 8) * x * stress, rtol=5e-13, atol=0)


def test_jc_extreme_factors(material: kernels.ConstitutiveKernels) -> None:
    # The first rate factor overflows. The second thermal factor
    # rounds to zero. Both final strengths are normal binary64 values.
    ep = np.ones(2)
    coeff = np.array([2.0**-1023, 2.0**1022])
    C = np.array([2.0**1022, 0.0])
    m = np.array([1.0, 2.0**-1022])
    theta = np.array([0.5, np.nextafter(1.0, 0.0)])
    args = np.array([4.0, 0.0]), coeff, coeff, ep, C, np.full(2, np.inf), m, theta
    stress = np.array([2.0, 2.0**-52])
    np.testing.assert_allclose(material.jc_sigma(ep, *args), stress, rtol=2e-15, atol=0)
    dep = np.full(2, 2.0**-60)
    with np.errstate(all="raise"):
        work = material.jc_plastic_work(ep, dep, *args)
    np.testing.assert_allclose(work, dep * stress, rtol=5e-13, atol=0)


def test_jc_work_strain_ratios(material: kernels.ConstitutiveKernels) -> None:
    # For B s² the work is B dep (ep² + ep dep + dep²/3). The first
    # two ratios dep/ep overflow and underflow, but their work is finite.
    ep = np.array([2.0**-1022, 2.0**600, 0, 0, np.nan, 1])
    dep = np.array([2.0**400, 2.0**-600, 2.0**400, 2.0**-400, 1, np.nan])
    B = np.array([2.0**-600, 2.0**-800, 1, 1, 1, 1])
    zero = np.zeros_like(ep)
    with np.errstate(all="raise"):
        work = material.jc_plastic_work(
            ep, dep, None, zero, B, np.full_like(ep, 2), zero, np.full_like(ep, np.inf)
        )
    # True overflow, underflow and invalid inputs remain distinguishable.
    expected = [2.0**600 / 3, 2.0**-200, np.inf, 0.0, np.nan, np.nan]
    np.testing.assert_allclose(work, expected, rtol=5e-13, atol=0, equal_nan=True)


def test_spectral_maps_and_reflection(material: kernels.ConstitutiveKernels) -> None:
    basis = np.eye(3)[[1, 2, 0]][None]
    F = basis @ np.diag([4.0, 2.0, -1.0])
    R, s, J, U, Vt = material.polar3(F)
    np.testing.assert_allclose(R, basis, atol=2e-14)
    np.testing.assert_allclose(J, [-8.0])
    np.testing.assert_allclose(s, [[4.0, 2.0, 1.0]])
    for left, stretch, right in ((U, s, Vt), material.svd3(F)):
        np.testing.assert_allclose((left * stretch[:, None, :]) @ right, F, atol=2e-14)
    for kernel in (material.polar3, material.svd3):
        with pytest.raises(np.linalg.LinAlgError):
            kernel(np.full_like(F, np.nan))

    # Positive stretches cycle the principal values y,z,x. The metric
    # scales with J^(-2/3), Cauchy stress with J^(-1).
    J = np.array([8.0])
    metric = material.mult_trial_metric(basis @ np.diag(s[0]), np.diag([2.0, 3.0, 5.0])[None], J)
    stress = material.mult_assemble_stress(basis, np.array([[8.0, 16.0, 24.0]]), J)
    np.testing.assert_allclose(metric, np.diag([3.0, 1.25, 8.0])[None], atol=1e-14)
    np.testing.assert_allclose(stress, np.diag([2.0, 3.0, 1.0])[None], atol=1e-14)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("jc_sigma", "equation/rounding"),
        ("eigh3", "decomposition"),
        ("rotation_increment", "product bound"),
        ("mult_trial_metric", "tensor equation"),
        ("element_mean", "weighted-mean"),
        ("jc_ln_rate", "logarithmic identity"),
    ],
)
def test_native_qualification_refuses_finite_bias(
    name: str, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib import import_module

    ext = import_module(kernels._CPP_MODULE)
    original = getattr(ext, name)

    def biased(*args: object) -> object:
        result = original(*args)
        values = result[0] if name == "eigh3" else result
        # Bias a nonzero, finite output without changing its layout.
        valid = np.flatnonzero(np.isfinite(values) & (values != 0))
        values.flat[valid[0]] *= 0.5
        return result

    monkeypatch.setattr(ext, name, biased)
    with pytest.raises(RuntimeError, match=reason):
        kernels._mathematical_self_test(ext)


def test_material_point_layout_and_bounds() -> None:
    from dataclasses import replace

    from imppy.constitutive.johnson_cook import JcGpParams, eqp_calib_of, eqp_cap_of
    from imppy.constitutive.material import J2Material

    cap, source = eqp_cap_of({"eqp_hardening_cap": None}, 0.1)
    assert source == "card-unbounded" and cap == np.inf
    assert eqp_calib_of({}, cap, source) == (np.inf, "undeclared")
    with pytest.raises(ValueError, match="eqp_hardening_cap"):
        eqp_calib_of({}, 0.0, "card")

    one, zero = np.ones(2), np.zeros(2)
    strength = JcGpParams(one, one, one, zero, one, one, np.array([0.1, cap]), one)
    law = J2Material(kernels.python_kernels(), one, one, strength, 0.3, 0.1)
    np.testing.assert_allclose(law.yield_stress(one, theta_star=0.5 * one), [0.55, 1.0])
    with pytest.raises(ValueError, match="finite and positive"):
        replace(law, mu=zero)
    with pytest.raises(ValueError, match="moduli"):
        replace(law, kappa=one[:1])
    with pytest.raises(ValueError, match="j_min"):
        replace(law, j_min=0.3)
    for key, values in (
        ("A", one[:1]),
        ("n", zero),
        ("C", -one),
        ("eqp_cap", one[:1]),
        ("eqp_cap", -one),
    ):
        with pytest.raises(ValueError, match=f"strength.{key}"):
            replace(law, strength=replace(strength, **{key: values}))
    for theta in (one[:1], -one, [0.0, np.nan]):
        with pytest.raises(ValueError, match="theta_star"):
            law.yield_stress(one, theta_star=theta)
    with pytest.raises(ValueError, match="yield inputs"):
        law.yield_stress(one, ln_rate=zero[:1])

    mask = one.astype(bool)
    for dt, active, error in ((0.0, mask, "dt"), (1.0, mask[:1], "active"), (1.0, mask, "stress")):
        with pytest.raises(ValueError, match=error):
            law.hypo_trial(np.zeros((2, 6)), zero, zero, mask, active, dt=dt, use_rate=False)
    with pytest.raises(ValueError, match="multiplicative"):
        law.multiplicative_trial(
            np.eye(3), np.eye(3), zero, mask, dt=1.0, use_rate=False, volumetric_j=one
        )


def test_uniform_shear_at_material_hourglass_points(material: kernels.ConstitutiveKernels) -> None:
    from imppy.constitutive.johnson_cook import JcGpParams
    from imppy.constitutive.material import J2Material
    from imppy.fem import material_hourglass_points as mh

    # Cell 0 stays elastic. Cell 1 returns to the perfect-plastic cylinder.
    one, zero = np.ones(2), np.zeros(2)
    strength = JcGpParams(one, zero, one, zero, zero, one, one, one)
    shear, bulk = np.array([4.0, 10.0]), 30 * one
    law = mh.hourglass_point_material(J2Material(material, shear, bulk, strength, 0.3, 0.1))
    initiation = dict(
        D1=0.5,
        D2=0.0,
        D3=1.0,
        D4=0.0,
        D5=0.0,
        epsdot0=1.0,
        rate_law="johnson-cook-1985-clamped",
        convention="abaqus",
    )
    cards = {"solid": dict(jc_damage=initiation, damage_evolution=dict(G_f=2.0))}
    inputs = mh.damage_setup(["solid"] * 2, cards, np.array([1.0, 8.0]), law.strength)
    np.testing.assert_array_equal(inputs["params"].h_e, [1.0] * 8 + [2.0] * 8)
    np.testing.assert_array_equal(inputs["params"].D3, -1.0)
    state = {key: np.zeros((2, 8)) for key in ("pf", "eqp", "D", "omega")}
    state["s"] = np.zeros((2, 8, 6))
    strain = np.zeros((2, 6))
    strain[:, 3] = 0.1
    mask = np.ones(16, bool)
    data: mh.PointDamage = dict(
        params=inputs["params"],
        weights=inputs["weights"],
        blocks=inputs["blocks"],
        J=one,
        lanes=mask,
    )

    def trial() -> mh.PointResult:
        return mh.step(
            law,
            state,
            strain,
            np.zeros((2, 12)),
            np.ones((2, 3)),
            zero,
            bulk,
            dt=1.0,
            use_rate=False,
            allow=mask,
            active=mask,
            damage=data,
        )

    result = trial()
    np.testing.assert_allclose(result["d_eps"], np.repeat(strain[:, None], 8, axis=1), atol=1e-15)
    stress = np.zeros((2, 6))
    stress[:, 3] = [0.4, 1 / np.sqrt(3.0)]
    np.testing.assert_allclose(result["sigma"], np.repeat(stress[:, None], 8, axis=1), atol=1e-14)
    ep = (np.sqrt(3.0) - 1) / 30
    np.testing.assert_allclose(result["state"]["omega"], np.array([[0.0] * 8, [ep / 0.5] * 8]))
    assert all(not x.any() for x in state.values())
    state["pf"][1, 5] = np.nan
    with pytest.raises(RuntimeError, match=r"non-finite point stress on cells \[1\]"):
        trial()


@pytest.mark.parametrize("reason", ["invalid shape", "positive infinity", "clamped nonpositive"])
def test_rate_qualification_requires_domain_limits(
    reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib import import_module

    ext = import_module(kernels._CPP_MODULE)
    original = ext.jc_ln_rate

    def corrupt(increments: npt.NDArray[np.float64], *args: object) -> object:
        values = original(increments, *args)
        if reason == "invalid shape":
            return values[:, None]
        if reason == "positive infinity":
            values[np.isposinf(increments)] = np.finfo(float).max
        else:
            values[increments <= 0.0] = 1.0
        return values

    monkeypatch.setattr(ext, "jc_ln_rate", corrupt)
    with pytest.raises(RuntimeError, match=reason):
        kernels._mathematical_self_test(ext)
