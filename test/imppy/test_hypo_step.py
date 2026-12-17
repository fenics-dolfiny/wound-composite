"""Native hypoelastic updates, diagnostic ordering and recovery."""

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from _material_fixture import hypo_inputs, material_cells
from _mesh_fixture import configuration

from imppy.constitutive.damage import RATE_LOG, RATE_POWER, RATE_RAW
from imppy.constitutive.kernels import _HypoStepLayout as Layout
from imppy.constitutive.kernels import cpp_kernels
from imppy.fem.fields import as_array
from imppy.fem.material import MaterialStateAdapter

_Step = Callable[..., tuple[Any, ...]]


@pytest.fixture(params=[1, 4], ids=["serial", "threaded"])
def step(request: pytest.FixtureRequest) -> _Step:
    # At least 1024 points for the local OpenMP path.
    kernel = cpp_kernels(request.param).hypo_step
    assert kernel is not None
    return kernel


def test_history_alias_checks_precede_writes() -> None:
    step = cpp_kernels(1).hypo_step
    assert step is not None
    args, (pressure, seq, *rest) = hypo_inputs(8, shear=0.2, trace=np.ones(8))
    # A reversed input aliases history even when the kernel reads a copy.
    for field in ({"seq": pressure}, {"trace": seq}, {"trace": seq[::-1]}):
        with pytest.raises(ValueError, match="overlap"):
            step(**(args | field))
    np.testing.assert_array_equal([pressure, seq, *rest], 0)
    # A disjoint view with the same stride is valid.
    result = step(**(args | {"trace": np.arange(8.0)[::-1]}))
    assert result[0] == 0, result[1]
    np.testing.assert_array_equal(pressure, 10 * np.arange(8.0)[::-1])


@pytest.mark.parametrize(
    ("direct", "status", "reason"),
    [
        (True, 1, "invalid cell weights"),
        (False, 1, "positive total weight"),
        (False, 2, "normalized products"),
    ],
)
def test_invalid_volume_mean_preserves_history(
    step: _Step, direct: bool, status: int, reason: str
) -> None:
    size = 1024
    trace = np.ones(size)
    weights = np.ones(size)
    weights[900:902] = 0
    if status == 2:
        # The first bad cell has positive weights, but the ratio
        # underflows. This error must precede the later zero total.
        weights[256:258] = [1e-250, 1e250]
        trace[256] = 1e-150
    args, history = hypo_inputs(size, shear=0.2, trace=None if direct else trace, points_per_cell=2)
    history[2].fill(0.125)
    args.update(mgp_diag=weights, cell_increment=np.zeros(size // 2) if direct else None)
    result = step(**args)
    assert result[0] == status and reason in result[1]
    assert result[5:] == (None,) * 6
    for i, field in enumerate(history):
        np.testing.assert_array_equal(field, 0.125 if i == 2 else 0)


def test_overflow_samples_follow_point_order(step: _Step) -> None:
    # A bad trace is discarded before projection. A finite trace
    # can still overflow when multiplied by the bulk modulus.
    trace = np.zeros(2048)
    trace[[54, 1600]] = [np.nan, np.inf]
    points = [31, 512, 518, 900, 1100, 1700, 2000]
    trace[points] = np.linspace(2e307, 7e307, len(points))
    args, (pressure, *_) = hypo_inputs(trace.size, shear=0, trace=trace)
    result = step(**args)
    status, message, counts, values = result[:4]
    assert status == 0, message
    assert counts[Layout.header] == (0, 2, 54, 0, len(points))
    assert counts[Layout.p_count] == len(points)
    limit = Layout.sample_limit
    first = points[:limit]
    for offset in (Layout.incr_idx, Layout.p_idx):
        assert counts[offset : offset + limit] == tuple(first)
    for offset in (Layout.incr_trd, Layout.p_trd):
        np.testing.assert_array_equal(values[offset : offset + limit], trace[first])
    for offset in (Layout.incr_K, Layout.p_K):
        assert values[offset : offset + limit] == (10,) * limit
    assert values[Layout.p_before : Layout.p_trd] == (0,) * limit
    np.testing.assert_array_equal(pressure, 0)


def test_failed_return_keeps_trial_pressure_and_equivalent_only(step: _Step) -> None:
    size = 1024
    activity = np.ones(size)
    activity[-1] = 0
    trace = np.zeros(size)
    trace[[1, -2]] = [0.125, -0.25]

    # q(g) = q_trial - 15g. For q_trial = 1.5, even the smallest
    # positive binary64 g gives 1 + 2g**0.001 > 1.94. At g = 0
    # yield is 1, so no representable increment meets tolerance.
    # The point between the failures has the exact solution g = 1.
    expected = np.full(size, math.sqrt(3) * 0.125)
    points = [1, 513, 1022]
    expected[points] = [1.5, 18, 1.5]
    expected[-1] = 0
    shear = np.zeros(size)
    shear[points] = (expected[points] / math.sqrt(3) - 0.125) / 10

    args, (p, seq, eqp, *stress) = hypo_inputs(size, shear=shear, trace=trace)
    stress[3].fill(0.125)
    args.update(B=np.full(size, 2.0), n=np.full(size, 0.001), cell_activity=activity)
    result = step(**args)
    status, message, counts, _, max_dep, *outputs = result
    assert status == 3 and "J2 consistency solve failed on 2 lane(s)" in message
    assert "final residual" in message
    assert outputs == [None] * 6
    assert counts[Layout.header] == (2, 0, -1, 1, 0)
    assert counts[Layout.return_and_damage][3] == 3
    assert max_dep == pytest.approx(1.0, rel=2e-10)
    np.testing.assert_array_equal(p, np.maximum(10 * trace, -1))
    np.testing.assert_allclose(seq, expected, rtol=2e-15)
    np.testing.assert_array_equal(eqp, 0)
    for k, component in enumerate(stress):
        np.testing.assert_array_equal(component, 0.125 * activity if k == 3 else 0)


def test_nonfinite_return_reports_flow_ordinal_and_point(step: _Step) -> None:
    size = 1024
    shear = np.zeros(size)
    shear[[2, 300, 512]] = 0.2
    shear[[514, 900]] = [2.0**1019, 2.0**1018]
    # Perfect plasticity gives g = (10 sqrt(3) shear - 1) / 15.
    # Only the last two increments overflow the accumulated strain.
    # The fourth flowing point is the first such case, at index 514.
    args, (_, _, eqp, *_) = hypo_inputs(size, shear=shear, trace=np.zeros(size))
    eqp.fill(np.finfo(float).max)
    result = step(**args)
    status, message, counts, values = result[:4]
    assert status == 0, message
    flow, radial, ordinal, point, *events = counts[Layout.return_and_damage][3:11]
    assert (flow, radial, ordinal, point) == (5, 2, 3, 514)
    assert events == [0, -1, 2, 514]  # count and first for scale and strain
    q = math.sqrt(3) * (10 * shear[514])
    assert values[Layout.radial_seq] == pytest.approx(q, rel=2e-15)
    expected = np.full(size, np.finfo(float).max)
    expected[[514, 900]] = 1e3
    np.testing.assert_array_equal(eqp, expected)


@pytest.mark.parametrize("law", [RATE_LOG, RATE_RAW, RATE_POWER])
def test_hypo_damage_diagnostics(step: _Step, law: int) -> None:
    n = 1026  # Include a partial final range in the threaded step.
    one, zero = np.ones(n), np.zeros(n)
    enabled = np.arange(n) % 5 != 1
    dep = np.linspace(0.75, 0.025, n)
    dep[::3] = 0.0
    # Unit yield stress and shear modulus give q_trial = 1 + 3 dep.
    shear = np.where(dep > 0, (1 + 3 * dep) / np.sqrt(12), 0)
    trace = np.linspace(-0.2, 0.2, n)
    J = np.exp(trace)
    ep_old = np.linspace(0.01, 0.1, n)
    args, (_, _, eqp, *_) = hypo_inputs(n, shear=shear, trace=trace)
    eqp[:] = ep_old
    strength = (one, zero, one, zero)  # A, B, n, C
    reference = one / 8
    initiation = (0.1 * one, zero, zero, one, zero, reference, np.full(n, law))
    damage = (enabled, zero, zero, *initiation, one, 20 * one, *strength, one, one, True)
    args.update(
        kappa=2 * one, mu=one, J=J, epsdot0=reference, use_rate=True, damage=damage, D_work=zero
    )
    result = step(**args)
    assert result[0] == 0, result[1]
    np.testing.assert_allclose(eqp, ep_old + dep, rtol=2e-14)

    # Only the raw log gives nonpositive failure strains at low rates.
    ratio = dep / reference
    raw = np.log(np.where(dep > 0, ratio, 1.0))
    log_rate = np.maximum(raw, 0)
    factors = {RATE_LOG: 1 + log_rate, RATE_RAW: 1 + raw, RATE_POWER: 1 + ratio}
    limit = 0.1 * factors[law]
    selected = enabled & (dep > 0)
    invalid = selected & (limit <= 0)
    crossing = np.where(selected & ~invalid, limit, np.inf)
    # Unit strength makes the post-initiation work equal to the strain
    # beyond the crossing. Deletion truncates the tail at 99% damage.
    intact = np.exp(-20 * J * np.maximum(dep - crossing, 0))
    complete = intact <= 0.01
    expected = np.where(complete, 1.0, 1 - intact)
    omega, damage_trial, increment, truncated, bad = result[9]
    np.testing.assert_array_equal(bad, invalid)
    np.testing.assert_allclose(omega, np.minimum(dep / crossing, 1), rtol=2e-14)
    np.testing.assert_allclose(damage_trial, expected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(increment, expected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(truncated, np.where(complete, intact / 20, 0), atol=1e-17, rtol=0)

    idx = np.flatnonzero(selected)
    assert result[2][-2:] == (idx.size, int(invalid.any()))
    if not invalid.any():
        assert result[10] is None
        return
    # The replay must own all selected rows, including healthy points.
    np.asarray(args["scratch_d"]).fill(np.nan)
    np.asarray(args["scratch_l"]).fill(-1)
    points, *rows = result[10]
    np.testing.assert_array_equal(points, idx, strict=True)
    for row, field in zip(rows, (dep, ep_old, one, 2 * trace, J, log_rate), strict=True):
        np.testing.assert_allclose(row, field[idx], atol=2e-14, rtol=2e-14)


def test_fused_damage_refusal_restores_accepted_history() -> None:
    cfg = configuration(
        kernels=dict(use_cpp=True), limits=dict(enable_damage=True), output=dict(plastic_cells=True)
    )
    # Synthetic failure strain exp(-p/q) - 1/2 is positive in simple shear
    # and negative at sufficient tension. Both meshes stay valid.
    plate = replace(cfg.properties.plate, jc_D1=-0.5, jc_D2=1.0, jc_D3=-1.0, jc_D4=0.0)
    cfg = replace(cfg, properties=replace(cfg.properties, plate=plate))
    x, geometry = material_cells()
    kernels = cpp_kernels(1)
    returned: list[npt.NDArray[np.float64]] = []

    def observe(*args: Any, **kwargs: Any) -> Any:
        assert kernels.hypo_step is not None
        result = kernels.hypo_step(*args, **kwargs)
        returned.append(as_array(owner.history.eqp.vec).copy())
        return result

    observed = replace(kernels, hypo_step=observe)
    owner = MaterialStateAdapter.build(cfg, geometry, [0], kernels=observed)
    clean = MaterialStateAdapter.build(cfg, geometry, [0], kernels=kernels)
    dt = 1e-6
    shear = np.zeros_like(x)
    shear[:, 0] = 0.05 * x[:, 1]

    def load(material: MaterialStateAdapter, step: int, tension: float = 0.0) -> None:
        increment = shear + tension * x
        as_array(material.runtime.displacement.vec)[:] = (step * shear + increment).T.ravel()
        as_array(material.runtime.velocity.vec)[:] = (increment / dt).T.ravel()

    def state(material: MaterialStateAdapter) -> dict[str, Any]:
        image = material.snapshot()
        keys = ("arrays", "memory", "trial", "energy_transfers", "plastic_points", "point_work")
        return {key: image[key] for key in keys}

    # Advance through both startup calls with nonzero plastic history.
    for step in range(2):
        for material in (owner, clean):
            load(material, step)
            material.advance(dt)
            material.accept(step=step, time=step * dt)
    load(owner, 2, tension=0.05)
    before = state(owner)
    accepted = before["arrays"]["history.eqp"]
    assert np.all(accepted > 0)
    with pytest.raises(FloatingPointError, match=r"damage domain: .*failure strain"):
        owner.advance(dt)
    assert len(returned) == 1 and np.all(returned[0] > accepted)
    np.testing.assert_equal(state(owner), before)

    for material in (owner, clean):
        load(material, 2)
        assert material.advance(dt) > 0
        material.accept(step=2, time=2 * dt)
    assert len(returned) == 2
    np.testing.assert_equal(state(owner), state(clean))
