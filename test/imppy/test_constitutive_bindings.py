"""Numerical range and input contracts of native material operators."""

import math
from importlib import import_module
from types import ModuleType

import numpy as np
import pytest
from _material_fixture import hypo_inputs, multiplicative_inputs
from _mesh_fixture import gmsh_hex_vertices

from imppy.constitutive.kernels import cpp_kernels


@pytest.fixture(scope="module")
def native() -> ModuleType:
    cpp_kernels(1)
    extension = import_module("imppy.constitutive.cpp._constitutive_cpp")
    assert extension.get_threads() == 1
    return extension


def test_svd_scaling_and_final_sweep(native: ModuleType) -> None:
    # One 45 degree rotation orthogonalizes the first two columns.
    # Mix scales in a block of four and a scalar tail. The determinant
    # and every singular value are representable at every scale.
    matrix = np.array([[2.0, 2.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    scale = np.exp2([-250.0, 250.0, 0.0, 151.0, -151.0])
    batch = matrix * scale[:, None, None]
    root = math.sqrt(2)
    expected = scale[:, None] * [2 * root, root, 1]
    rotation, stretches, determinant, _, _ = native.polar3(batch, sweeps=1)
    np.testing.assert_allclose(stretches, expected, rtol=2e-15, atol=0)
    np.testing.assert_allclose(rotation, batch / expected[:, :, None], rtol=2e-15, atol=0)
    np.testing.assert_allclose(determinant, 4 * scale**3, rtol=2e-15, atol=0)
    left, values, right = native.svd3(batch, sweeps=1)
    np.testing.assert_allclose(values, expected, rtol=2e-15, atol=0)
    np.testing.assert_allclose((left * values[:, None]) @ right, batch, rtol=2e-15, atol=0)
    with pytest.raises(ValueError, match="v_start"):
        native.polar3(batch, v_start=right[:-1])
    with pytest.raises(ValueError, match="did not converge"):
        native.svd3(np.triu(np.ones((1, 3, 3))), sweeps=1)


def test_element_partitions_and_failure_counts(native: ModuleType) -> None:
    values, weights = np.array([4.0, 3.0, 1.0]), np.array([1.0, 0.0, 0.0])
    offsets, counts = [0, 1, 3], [1, 2]
    for edges, sizes, reason in (
        (offsets, [3], "offsets"),
        ([1, 2, 3], counts, "cover every point"),
        (offsets, [2, 1], "block lengths"),
    ):
        with pytest.raises(ValueError, match=reason):
            native.element_mean(values, weights, edges, sizes)
    for mean, tail in ((native.element_mean, ()), (native.element_mean_J, (0.25,))):
        with pytest.raises(ValueError, match="element 1 has zero total weight"):
            mean(values, weights, offsets, counts, *tail)

    failed = [False, True, False]
    failure = native.damage_element_failure
    np.testing.assert_array_equal(failure(failed, offsets, counts), [False, False])
    np.testing.assert_array_equal(failure(failed, offsets, counts, np.array([1, 1])), [False, True])
    for threshold, reason in (
        (np.ones(2), "int64"),
        (np.array([1]), "one threshold"),
        (np.array([1, 3]), "outside actual GP count"),
    ):
        with pytest.raises(ValueError, match=reason):
            failure(failed, offsets, counts, threshold)


def test_activity_masks_use_the_correct_partition(native: ModuleType) -> None:
    offsets = [0, 1, 3]
    eqp, limit = np.ones(3), np.full(3, 0.5)
    crossing = native.eqp_crossing
    assert crossing(eqp, limit, [0.0, 1.0], None, offsets) == 1
    assert crossing(eqp, limit, None, [False, False, True], offsets) == 2
    for cells, mask, reason in (
        ([0, 1], [True] * 3, "exactly one"),
        ([0, 1, 1], None, "cell activity"),
        (None, [True, False], "mask"),
    ):
        with pytest.raises(ValueError, match=reason):
            crossing(eqp, limit, cells, mask, offsets)
    with pytest.raises(ValueError, match="enabled"):
        native.material_increment(
            np.tile(np.eye(3), (3, 1, 1)), None, eqp, offsets, [1, 2], [True, False], "gn"
        )


def test_bad_hypo_inputs_preserve_history(native: ModuleType) -> None:
    args, history = hypo_inputs(2, shear=0.1, trace=np.ones(2), points_per_cell=2)
    for override, reason in (
        (dict(rate="unknown"), "objective stress rate"),
        (dict(trace=None), "trace or a cell increment"),
        (dict(cell_increment=[0.0], L=np.eye(3)[None]), "objective rotation"),
        (dict(cell_increment=[0.0, 0.0]), "one value per element"),
        (dict(point_activity=np.ones(2)), "exactly one"),
    ):
        with pytest.raises(ValueError, match=reason):
            native.hypo_step(**(args | override))
    np.testing.assert_array_equal(history, 0.0)


def test_rate_dependent_return_below_normal_range(native: ModuleType) -> None:
    # dt*rate0 = 2^-1200 underflows. Set the trial stress so g=1
    # solves q0-A*g = A*(1+C*log(g/(dt*rate0))). Its rate tangent
    # A*C/g is subnormal at the root.
    strength = 2.0**-1022
    dt, c = 2.0**-600, 1 / 16
    trial = strength * (2 + 1200 * math.log(2) * c)
    law = [strength], [0], [1], [c], [2], [dt]
    state = [trial], [strength], [trial / strength], [0], [strength]
    result = native.solve_j2_linear(*state, dt, *law, use_rate=True, g_offset=None)
    np.testing.assert_allclose(result, [1.0], rtol=1e-8, atol=0)
    with pytest.raises(ValueError, match="work integral"):
        native.jc_plastic_work([0], [1], None, [1], [1], [-1], [0], [2])


def test_plastic_release_near_identity() -> None:
    # Isochoric extension through log strain a with a quarter turn.
    # Return to b under perfect plasticity. For these two equal
    # transverse stretches the energy factors as
    # mu/2 * (exp(a)-1)^2 * (1+2*exp(-a)).
    data = multiplicative_inputs(2, tensors=True, release=True)
    a, b = np.array([2.0**-16, 0.01]), 2.0**-17
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    stretches = np.exp(a[:, None] * [1, -0.5, -0.5])
    data.update(F=turn * stretches[:, None], use_rate=False, J_vol=None)
    jc, mu = data["jc"], data["mu"]
    jc.B.fill(0)
    jc.A[:] = mu * (math.expm1(2 * b) - math.expm1(-b))
    update = cpp_kernels(1).multiplicative_update
    trial = 0.5 * mu * np.expm1(a) ** 2 * (1 + 2 * np.exp(-a))
    final = 0.5 * mu * math.expm1(b) ** 2 * (1 + 2 * math.exp(-b))
    eigenpairs = stretches**2, np.tile(turn.astype(float), (2, 1, 1))
    for supplied in (None, eigenpairs):
        result = update(**data, _eig=supplied)
        assert result.release_pl is not None
        np.testing.assert_array_equal(result.idx_pl, [0, 1])
        np.testing.assert_allclose(result.dep_pl, a - b, rtol=1e-9, atol=0)
        np.testing.assert_allclose(result.release_pl, trial - final, rtol=1e-9, atol=0)
    for override, reason in (
        (dict(mu=np.zeros(2)), "moduli"),
        (dict(dt=0.0), "dt"),
        (dict(theta_star=np.array([0.0, 1.1])), "theta_star"),
    ):
        with pytest.raises(ValueError, match=reason):
            update(**(data | override))


def test_table_force_limits(native: ModuleType) -> None:
    # At the center of the unit cube, dN/dx = +/- 1/4.
    grad = (2 * gmsh_hex_vertices() - 1)[None] / 4
    one, eye = np.ones(1), np.eye(3)[None]
    args = np.arange(8)[None], np.array([0, 1]), grad, one, one
    scatter = native.table_piola_scatter
    actual = scatter(*args, eye, 8)
    np.testing.assert_array_equal(actual.reshape(3, 8), grad[0].T)
    for piola, nv, reason in (
        (eye, 2**62, "unrepresentable"),
        (eye.astype(np.float32), 8, "exact dtype"),
        (eye[:, :, ::-1], 8, "aligned"),
        (np.full_like(eye, np.nan), 8, "Piola stress"),
    ):
        with pytest.raises(ValueError, match=reason):
            scatter(*args, piola, nv)
    with pytest.raises(FloatingPointError, match="internal force is unrepresentable"):
        scatter(*args[:3], 16 * one, one, eye * 2.0**1023, 8)
    for damage, mean, reason in ((one, None, "together"), (-one, one, "existing material")):
        with pytest.raises(ValueError, match=reason):
            native.table_internal_force(*args, eye, *([one] * 7), damage, mean, None, 8)


def test_stress_and_rotation_reject_unaligned_outputs(native: ModuleType) -> None:
    eye = np.eye(3)[None]
    raw = bytearray(9 * 8 + 1)
    misaligned = np.ndarray(eye.shape, dtype=np.float64, buffer=raw, offset=1)
    for out, reason in ((eye.astype(np.float32), "float64"), (misaligned, "aligned")):
        with pytest.raises(ValueError, match=reason):
            native.rotation_increment(eye, eye, out)
    with pytest.raises(ValueError, match="aligned"):
        native.trial_stress(
            np.zeros((6, 1)), eye, [1], 1, [1], rate="gn", out=misaligned.ravel()[:6, None]
        )
    assert not any(raw)


def test_thermal_response_across_source_scales(native: ModuleType) -> None:
    # No thermal expansion. A source Q simply raises T by Q/C. Cover
    # both a small perturbation and a jump across a factor of two.
    one, zero = np.ones(2), np.zeros(2)
    heat = np.array([2.0**-18, 6.0])
    advance = native.thermoelastic_advance
    state = one, [0, 2], one, one, one, one, one
    response = advance(one, 2 * one, zero, one, *state, heat, 0.25, True)
    np.testing.assert_allclose(response[:, 0], 1 + heat / 2, rtol=2e-15)
    np.testing.assert_allclose(response[:, 7], heat, rtol=2e-15)
    # At T=J=1 the entropy derivative is 1-9*K*alpha^2, which rounds
    # to one. The correction (3*K*alpha)^2 fits even when K^2 overflows.
    alpha, bulk = 2.0**-400 * one, 2.0**600 * one
    response = advance(one, one, alpha, bulk, *state, zero, 0.25, True)
    np.testing.assert_array_equal(response[:, -1], 9 * 2.0**400)


def test_thermal_layout_and_capacity_checks(native: ModuleType) -> None:
    one, zero = np.ones(1), np.zeros(1)
    advance = native.thermoelastic_advance
    material = one, one, zero, one, one
    state = one, one, one, one, one, zero
    for offsets in (np.array([], np.int64), [1, 1], [0, 0, 1]):
        with pytest.raises(ValueError, match="thermal offsets"):
            advance(*material, offsets, *state, 0.25, True)
    with pytest.raises(ValueError, match="compression floor"):
        advance(*material, [0, 1], *state, 1.0, True)
    with pytest.raises(ValueError, match="compression floor"):
        native.hypo_thermal_volume(one, one, one, 0.0)
    for capacity, alpha, j, reason in (
        (zero, zero, one, "material cell"),
        (one, zero, zero, "Jacobian"),
        (one, one, 0.5 * one, "entropy diagonal"),
        (one, one, one, "coupled heat capacity"),
        (one, 2.0**-600 * one, one, "lost entropy inverse product"),
    ):
        with pytest.raises(RuntimeError, match=reason):
            advance(one, capacity, alpha, one, one, [0, 1], one, j, one, j, one, zero, 0.25, True)
