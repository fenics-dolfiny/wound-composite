"""Known solutions and failure checks for mass-metric projection."""

import math
from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest
from _mesh_fixture import configuration, gmsh_hex_vertices

from imppy.fem.colour_transport import ColourGroups, ColourTransport, build_colour_routes
from imppy.fem.fields import PhysicalExchange
from imppy.regncontrol import cell_impulse, global_impulse, kernels


@pytest.fixture(scope="module", params=["python", "native"])
def operator(request: pytest.FixtureRequest) -> kernels.RegnControlKernels:
    # Skip the optional coarse solve to exercise matrix-free recovery.
    bundle = kernels.python_kernels() if request.param == "python" else kernels.cpp_kernels(1)
    assert (bundle.prepare_impulse is not None) == (request.param == "native")
    return replace(bundle, coarse_projection=None)


def test_colour_routes_reject_unsorted_unsigned_maps() -> None:
    # The descending pair must not look like a positive unsigned step.
    with pytest.raises(ValueError, match="unique and sorted"):
        build_colour_routes([(3,)], [0], [0], [np.array([2, 0, 1, 3], np.uint8)])
    with pytest.raises(ValueError, match="share a vertex"):
        build_colour_routes([(0, 1), (1, 2)], [0, 0], [0, 0], [np.arange(3)])
    with pytest.raises(ValueError, match="lacks its physical support"):
        build_colour_routes([(0, 1)], [0], [0], [np.array([0, 2])])


def test_colour_rows_require_disjoint_complete_support() -> None:
    prepare = kernels.cpp_kernels(1).prepare_impulse
    assert prepare is not None
    packed = kernels.pack_impulse_rows(
        [(np.array([i]), np.array([[1.0, 0.0, 0.0]]), 1.0, 0.0) for i in range(2)]
    )
    groups = ColourGroups([np.array([0, 1])], np.array([0]))
    owners = np.arange(2)
    work = prepare(packed, np.ones(6), owners, 2, groups, np.ones(2), np.ones(2), 1e-8)
    with closing(PhysicalExchange(None, owners, [0, 0])) as exchange:
        plan = ColourTransport(exchange, {}, owners[:, None], np.array([0, 0]))
        assert plan.for_rows(packed, owners, groups, work, type(work)) is not None
        assert plan.for_rows(packed, owners[::-1], groups, work, type(work)) is None
        duplicate = ColourGroups([np.array([1, 1])], np.array([0]))
        assert plan.for_rows(packed, owners, duplicate, work, type(work)) is None
        # A backwards offset must disable the fast path before repeat()
        # expands the point-to-cell map.
        offsets: np.ndarray = np.array([0, 255, 2], np.uint8)
        assert plan.for_rows((offsets, *packed[1:]), owners, groups, work, type(work)) is None


def _chain(
    operator: kernels.RegnControlKernels, budget: int, velocity: npt.NDArray[np.float64]
) -> cell_impulse.ImpulseProjection:
    # The first four entries are x velocities. y and z are unconstrained.
    inverse = np.ones(12)
    inverse[:4] = [1.0, 0.5, 1.0, 2.0]
    rows = [
        (
            np.array([i, i + 1], dtype=np.int64),
            np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
            float(inverse[i] + inverse[i + 1]),
            target,
        )
        for i, target in enumerate((0.5, 0.25, 0.5))
    ]
    cfg = configuration(solvers=dict(pgs_dc_max_sweeps=budget, pgs_dc_relaxation=1.0))
    return cell_impulse.project_impulses(
        velocity, inverse, rows, [0, 1, 2], dt=1.0, cfg=cfg, kernels=operator
    )


def test_recovery_budget_and_retry(operator: kernels.RegnControlKernels) -> None:
    # For differences v_i - v_(i+1) >= (1/2,1/4,1/2), choose all three
    # constraints tight. With masses (1,2,1,1/2), the required momentum
    # change is (2,1,-2,-1) = G.T @ (2,3,1). Positive multipliers prove
    # optimality of the feasible velocity for this strictly convex problem.
    initial = np.r_[[-1.0, 0.0, 2.25, 1.75], np.arange(8.0)]
    velocity = initial.copy()
    with patch.object(
        global_impulse, "refine_projection", wraps=global_impulse.refine_projection
    ) as refine:
        failed = _chain(operator, 2, velocity)
        refine.assert_called_once()
        assert (refine.call_args.kwargs["workspace"] is None) == (operator.prepare_impulse is None)
        assert failed.failure == "DC_PGS_NONCONVERGED"
        assert failed.sweeps == 4  # two local sweeps, a cold sweep and one search direction
        assert failed.residual > 0
        np.testing.assert_array_equal(velocity, initial)

        refine.reset_mock()
        result = _chain(operator, 3, velocity)
        refine.assert_called_once()
    assert result.failure is None and result.sweeps == 6
    np.testing.assert_allclose(velocity[:4], [1.0, 0.5, 0.25, -0.25], rtol=0, atol=2e-14)
    np.testing.assert_array_equal(velocity[4:], initial[4:])
    np.testing.assert_allclose(result.multipliers, [2.0, 3.0, 1.0], rtol=0, atol=2e-14)
    momentum_change = (velocity[:4] - initial[:4]) * [1.0, 2.0, 1.0, 0.5]
    np.testing.assert_allclose(momentum_change, [2.0, 1.0, -2.0, -1.0], rtol=0, atol=2e-14)
    assert max(result.primal, result.complementarity, result.residual) < 1e-13


def test_recovery_exception_restores_velocity(operator: kernels.RegnControlKernels) -> None:
    initial = np.r_[[-1.0, 0.0, 2.25, 1.75], np.arange(8.0)]
    velocity = initial.copy()
    with patch.object(
        global_impulse, "refine_projection", side_effect=FloatingPointError("bad curvature")
    ) as refine:
        failed = _chain(operator, 3, velocity)
    refine.assert_called_once()
    assert failed.failure is not None and "DC_SOLVE_FAILURE" in failed.failure
    assert "bad curvature" in failed.failure
    np.testing.assert_array_equal(velocity, initial)


def _refine_one_node(
    gradients: npt.NDArray[np.float64],
    targets: list[float],
    lam: npt.NDArray[np.float64],
    budget: int,
) -> tuple[npt.NDArray[np.float64], bool, float, float, float]:
    packed = kernels.pack_impulse_rows(
        [(np.array([0]), g[None], float(g @ g), b) for g, b in zip(gradients, targets, strict=True)]
    )
    bundle = kernels.python_kernels()
    velocity = gradients.T @ lam
    tol = np.full(len(lam), 1e-13)
    check = bundle.impulse_check(packed, velocity, lam, tol, tol, 0.0)
    assert not check[0]
    ok, used, primal, comp, residual = global_impulse.refine_projection(
        packed,
        velocity,
        np.ones(3),
        lam,
        workspace=None,
        kernels=bundle,
        atol_lam=tol,
        atol_phi=tol,
        rtol=0.0,
        parallel=None,
        budget=budget,
        previous_check=check,
    )
    assert 1 < used <= budget
    return velocity, ok, primal, comp, residual


def test_projection_subnormal_blocker() -> None:
    # v_x + v_y >= 20 alone requires ||v||² >= 200. The minimizer
    # (10, 10, 0) satisfies both other rows. At the first pivot the
    # ratio for the tight first row rounds to zero.
    tiny = math.ulp(0.0)
    gradients = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    lam = np.array([tiny, 0.0, 0.0])
    velocity, ok, primal, comp, residual = _refine_one_node(gradients, [tiny, 20.0, 5.0], lam, 12)
    assert ok and max(primal, comp, residual) < 1e-12
    np.testing.assert_allclose(velocity, [10.0, 10.0, 0.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(lam, [0.0, 10.0, 0.0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("opposing", [False, True])
def test_projection_on_parallel_rows(opposing: bool) -> None:
    # Same direction gives a redundant lower bound. Opposite directions
    # require v >= 1 and v <= -1, with no possible feasible velocity.
    direction = -1.0 if opposing else 1.0
    target = 1.0 if opposing else 0.25
    gradients = np.array([[1.0, 0.0, 0.0], [direction, 0.0, 0.0]])
    # Start on the weaker constraint, or at zero in the infeasible case.
    lam = np.array([0.0, 0.0 if opposing else target])
    velocity, ok, primal, comp, residual = _refine_one_node(gradients, [1.0, target], lam, 8)
    if opposing:
        assert not ok and primal >= 1 and residual > 0
        np.testing.assert_array_equal(velocity, 0.0)
    else:
        assert ok and max(primal, comp, residual) < 1e-12
        np.testing.assert_allclose(lam, [1.0, 0.0], rtol=0, atol=1e-13)
        np.testing.assert_allclose(velocity, [1.0, 0.0, 0.0], rtol=0, atol=1e-13)


@pytest.mark.parametrize("corners", [[0, 1, 3, 4], [0, 1, 3, 4, 5, 7], list(range(8))])
def test_affine_cell_derivatives(operator: kernels.RegnControlKernels, corners: list[int]) -> None:
    # Sum_a grad_a(J) tensor X_a is cof(F), even at a flat trial.
    # This identity follows by varying all nodes by dF @ X_a.
    ref = np.tile(gmsh_hex_vertices()[corners], (4, 1, 1))
    heights = np.array([0.0, -0.5, 0.25, 2.0])
    current = ref * np.column_stack((np.full(4, 2.0), np.full(4, 3.0), heights))[:, None, :]
    points = np.full((4, 3), 0.125)
    jacobian = operator.cell_jacobians
    ratio, grad = jacobian(ref, current, points)
    np.testing.assert_allclose(ratio, 6 * heights, atol=1e-14)
    cofactors = np.array([np.diag([3 * h, 2 * h, 6.0]) for h in heights])
    np.testing.assert_allclose(grad.transpose(0, 2, 1) @ ref, cofactors, atol=1e-14)
    np.testing.assert_allclose(grad.sum(axis=1), 0, atol=1e-14)
    if operator.prepare_impulse is None:
        with patch.object(cell_impulse, "_cell_jacobians_batched", side_effect=MemoryError):
            scalar = jacobian(ref, current, points)
        np.testing.assert_allclose(scalar[1], grad, atol=1e-14)
    for points_bad in (points[:-1], np.full_like(points, np.nan)):
        with pytest.raises(ValueError, match=r"shape|nonfinite|invalid cell point geometry"):
            jacobian(ref, current, points_bad)
    with pytest.raises(ValueError, match=r"outside|invalid cell point geometry"):
        jacobian(ref, current, np.full_like(points, 2.0))
    with pytest.raises(ValueError, match="singular"):
        jacobian(current, current, points)


def test_projection_rejects_aliased_storage(operator: kernels.RegnControlKernels) -> None:
    x = np.arange(6, dtype=np.float64)
    rows = kernels.PackedImpulseRows(
        np.array([0, 1]), np.array([0]), np.array([[1.0, 0.0, 0.0]]), np.ones(1), np.ones(1)
    )
    for v, inv, packed in (
        (x[::-1], np.ones(6), rows),
        (x, x.view(), rows),
        (x, np.ones(6), replace(rows, target=x[:1])),
    ):
        with pytest.raises(ValueError, match=r"overlap|C-order"):
            cell_impulse.project_impulses(
                v, inv, packed, [0], dt=1, cfg=configuration(), kernels=operator
            )
        np.testing.assert_array_equal(x, np.arange(6.0))


def test_dual_guess_survives_only_unchanged_constraints() -> None:
    # Two base rows, two extra rows. Append one of each and change
    # only the second old extra target. New rows must start at zero.
    old = (np.array([2.0, 3.0, 4.0, 5.0]), np.arange(4.0), 2)
    target = np.array([0.0, 1.0, 10.0, 2.0, 30.0, 40.0])
    mapped = cell_impulse._map_accepted_multipliers(old, target, 3)
    assert mapped is not None
    np.testing.assert_array_equal(mapped, [2, 3, 0, 4, 0, 0])
    assert not np.shares_memory(old[0], mapped)
    target[0] = 1.0
    assert cell_impulse._map_accepted_multipliers(old, target, 3) is None


def test_corner_barrier_reference_filter_and_tangent() -> None:
    from imppy.regncontrol import distortion_control as dc

    cfg = configuration(distortion=dict(dc_mode="impulse", dc_bodies="plate", corner_force=True))
    threshold = cfg.distortion.dc_r
    a = np.array([[0, 0, 1.0], [0, 0, threshold], [0, 0, -1.0], [0, 0, 1.0]])
    b = np.zeros_like(a)
    d, e = b + np.eye(3)[0], b + np.eye(3)[1]
    cells = np.arange(4, dtype=np.int64)
    labels = np.array([0, 0, 0, 1], dtype=np.int32)
    vertices = np.arange(16, dtype=np.int64).reshape(4, 4)
    va, vb, vd, ve = vertices.T

    def arm(corner: npt.NDArray[np.float64], edge: npt.NDArray[np.float64]) -> tuple:
        return dc.arm_corner_force_pairs(
            cfg=cfg,
            pel=cells,
            va=va,
            vb=vb,
            vd=vd,
            ve=ve,
            L0=np.ones(4),
            Xa=corner,
            Xb=b,
            Xd=d,
            Xe=edge,
            elmat=labels,
            n_elsel=4,
        )

    armed = arm(a, e)
    np.testing.assert_array_equal(armed[0], [0, 2])
    np.testing.assert_array_equal(np.column_stack(armed[1:5]), vertices[[0, 2]])
    np.testing.assert_array_equal(armed[-1], [1, -1])
    for corner, edge, reason in ((b, e, "flat reference"), (a, d, "degenerate reference")):
        with pytest.raises(RuntimeError, match=reason):
            arm(corner, edge)

    # At activation over vertex b, only a and b move the normal gap
    # to first order. Each nonzero row has entries +K and -K.
    def rows(height: float, *, active: bool = False) -> tuple:
        return dc._corner_force_geometry_exact_rows(
            cfg, a[0] * height, b[0], d[0], e[0], 1, 1, 3, active_side=active
        )

    np.testing.assert_array_equal(rows(threshold)[0], np.zeros(4))
    np.testing.assert_array_equal(rows(threshold, active=True)[0], [6, 6, 0, 0])
    bound, kink = rows(threshold / 1024)
    assert kink and np.isfinite(bound).all() and bound[0] >= 6 * 1024**2
    assert rows(np.nan) == (None, True)
    assert dc._corner_force_geometry_exact_rows(cfg, a[0], b[0], e[0], e[0], 1, 1, 3) == (
        None,
        True,
    )


def test_fixed_operator_owns_coefficients() -> None:
    packed = kernels.pack_impulse_rows(
        [(np.arange(2), np.array([[2.0, 1.0, 0.0], [-2.0, -1.0, 0.0]]), 10.0, 2.0)]
    )
    with pytest.raises(ValueError, match="invalid global"):
        kernels.python_global_impulse_workspace(packed, -np.ones(6))
    op = kernels.python_global_impulse_workspace(packed, np.ones(6))
    packed[2][:] = 0
    v = np.arange(6, dtype=np.float64)
    out = np.empty(1)
    op.row_product(v, out)
    np.testing.assert_array_equal(out, [-3.0])
    op.gradient(v, out)
    np.testing.assert_array_equal(out, [-5.0])
    with pytest.raises(ValueError, match="disjoint"):
        op.gradient(v, v[:1])
    with pytest.raises(ValueError, match="aligned"):
        op.row_product(v[::-1], out)
    np.testing.assert_array_equal(v, np.arange(6.0))


@pytest.mark.parametrize(
    "stage",
    [
        "_sweep_component_offsets",
        "memoryview",
        "np.multiply",
        "_row_products_uniform",
    ],
)
def test_sweep_scratch_exhaustion(stage: str) -> None:
    # Each row requires v_x - v_y >= 2. Unit masses split the
    # correction equally between the two components at each node.
    bundle = kernels.python_kernels()
    n = 8
    packed = kernels.pack_impulse_rows(
        [(np.array([i]), np.array([[1.0, -1.0, 0.0]]), 2.0, 2.0) for i in range(n)]
    )
    v, lam = np.zeros(3 * n), np.zeros(n)
    tol = np.full(n, 1e-14)
    sweep = bundle.impulse_sweep
    with pytest.raises(ValueError, match="relaxation"):
        sweep(packed, range(n), v, np.ones_like(v), lam, 2.0)
    with patch(
        "imppy.regncontrol.kernels." + stage, side_effect=MemoryError, create=stage == "memoryview"
    ) as fault:
        sweep(packed, range(n), v, np.ones_like(v), lam)
        result = bundle.impulse_check(packed, v, lam, tol, tol, 0.0)
    assert fault.called
    np.testing.assert_array_equal(v, np.repeat([1.0, -1.0, 0.0], n))
    np.testing.assert_array_equal(lam, 1.0)
    assert result == (True, 0.0, 0.0, 0.0)


def test_masked_kick_requires_disjoint_vectors(operator: kernels.RegnControlKernels) -> None:
    v = np.arange(6, dtype=np.float64)
    mask = v % 2 == 0
    a = np.full_like(v, 4.0)
    kick = operator.velocity_kick
    for bad in (v, a[:-1], a[::-1]):
        with pytest.raises(
            (ValueError, TypeError), match=r"overlap|shape|C-order|incompatible function arguments"
        ):
            kick(v, bad, mask, 0.5)
        np.testing.assert_array_equal(v, np.arange(6.0))
    kick(v, a, mask, 0.5)
    np.testing.assert_array_equal(v, [2.0, 0.0, 4.0, 0.0, 6.0, 0.0])


def test_correlated_impulse_pair_has_an_interior_solution(
    operator: kernels.RegnControlKernels,
) -> None:
    # Unit mass, x >= 1 and x + y/4 >= 33/32. Both inequalities bind
    # at the closest point (1, 1/8), with multipliers (1/2, 1/2).
    rows = kernels.pack_impulse_rows(
        [
            (np.array([0]), np.array([[1.0, 0.0, 0.0]]), 1.0, 1.0),
            (np.array([0]), np.array([[1.0, 0.25, 0.0]]), 17 / 16, 33 / 32),
        ]
    )
    v, lam = np.zeros(3), np.zeros(2)
    tol = np.full(2, 1e-14)
    operator.impulse_pair_sweep(rows, range(2), np.zeros(2, np.int64), 1, v, np.ones(3), lam)
    np.testing.assert_allclose(v, [1.0, 0.125, 0.0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(lam, 0.5, rtol=0, atol=1e-14)
    assert operator.impulse_check(rows, v, lam, tol, tol, 0.0)[0]


@pytest.mark.parametrize("mixed", [False, True])
def test_row_screening_and_correction(operator: kernels.RegnControlKernels, mixed: bool) -> None:
    n = 8
    rows = [(np.array([i]), np.array([[1.0, 0.0, 0.0]]), 1.0, 1.0) for i in range(n)]
    if mixed:
        rows[0] = (np.array([0, 8]), np.array([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]), 0.5, 1.0)
    packed = kernels.pack_impulse_rows(rows)
    v, lam = np.zeros(3 * (n + 1)), np.zeros(n)
    preflight = operator.impulse_preflight
    eps = np.finfo(float).eps
    v[6] = np.nan
    ok, ap, al = preflight(packed, v, 0.5, 1e-14, 4.0, eps)
    assert not ok
    v.fill(0.0)
    packed[3][6] = 0.0
    assert not preflight(packed, v, 0.5, 1e-14, 4.0, eps)[0]
    packed[3][6] = 1.0
    ok, ap, al = preflight(packed, v, 0.5, 1e-14, 4.0, eps)
    assert ok
    np.testing.assert_array_equal(ap, 2e-14)
    np.testing.assert_array_equal(al, ap / packed[3])
    if operator.name == "python":
        with patch.object(kernels, "_preflight_batched", side_effect=MemoryError):
            valid, rates, multipliers = preflight(packed, v, 0.5, 1e-14, 4.0, eps)
        assert valid
        np.testing.assert_array_equal((rates, multipliers), (ap, al))
    operator.impulse_sweep(packed, range(n), v, np.ones_like(v), lam)
    np.testing.assert_array_equal(v[:n], 1.0)
    assert v[n] == float(mixed)
    np.testing.assert_array_equal(lam, 1.0 / packed[3])
    expected = (True, 0.0, 0.0, 0.0)
    assert operator.impulse_check(packed, v, lam, al, ap, 0.0) == expected
    if operator.name == "python":
        # Both fallback paths must preserve the residuals.
        with np.errstate(over="raise"):
            assert operator.impulse_check(packed, v, lam, al, ap, 0.0) == expected
        with patch.object(kernels, "_row_products_uniform", return_value=None):
            assert operator.impulse_check(packed, v, lam, al, ap, 0.0) == expected
    packed[3][6] = 0.0
    assert not operator.impulse_check(packed, v, lam, al, ap, 0.0)[0]


def test_invalid_or_unrepresentable_projection_residuals() -> None:
    from imppy.regncontrol import pgs

    # A finite row can overflow during division, projection or tolerance
    # scaling. No such row may turn a failed solve into a valid one.
    huge = 1.5e308
    for multiplier, rate, diagonal, rtol in (
        (0.0, np.nan, 1.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (0.0, huge, 0.5, 0.0),
        (huge, -huge, 1.0, 0.0),
        (huge, 0.0, 1.0, 2.0),
    ):
        ok, residual, _ = pgs.pgs_row_ok(multiplier, rate, diagonal, 0.0, 0.0, rtol=rtol)
        assert not ok
        if not rtol:
            assert residual == np.inf
        data = np.asarray([multiplier, rate, diagonal, 0.0, 0.0], float)[:, None]
        with np.errstate(over="warn", divide="warn", invalid="warn", under="ignore"):
            assert pgs._pgs_rows_ok(*data, rtol=rtol) is None
