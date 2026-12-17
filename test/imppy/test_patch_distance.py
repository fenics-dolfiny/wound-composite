"""Known distances, normals and derivatives on small surface pairs."""

from types import ModuleType
from unittest import mock

import numpy as np
import numpy.typing as npt
import pytest

from imppy.contact import geometry
from imppy.contact.kernels import ContactKernels, python_kernels
from imppy.contact.patch_distance import Indeterminate, InvalidPatch, patch_distance
from imppy.contact.search import fast_quad_closest_eval

SQUARE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
TRIANGLE = SQUARE[[0, 1, 3]]


@pytest.mark.parametrize("scale", [2.0**-40, 1.0, 2.0**40])
@pytest.mark.parametrize("swap", [False, True])
def test_vertex_above_face(scale: float, swap: bool) -> None:
    # The raised triangle has one lowest vertex, strictly over the square.
    upper = np.array([[0.25, 0.5, 2.0], [1.0, 0.5, 3.0], [0.25, 1.0, 3.0]])
    offset = np.array([4.0, -5.0, 2.0])
    a, b = (scale * (x + offset) for x in (SQUARE, upper))
    if swap:
        a, b = b, a
    result = patch_distance(a, b, atol=0.0, rtol=1e-10)
    assert result.certified and result.lower <= 2.0 * scale <= result.upper
    assert result.upper - result.lower <= 1e-10 * result.upper
    np.testing.assert_allclose(result.weights_a @ a, result.point_a, rtol=1e-13)
    np.testing.assert_allclose(result.weights_b @ b, result.point_b, rtol=1e-13)
    face_weights = np.array([0.375, 0.125, 0.125, 0.375])
    vertex_weights = np.array([1.0, 0.0, 0.0])
    w1, w2 = (vertex_weights, face_weights) if swap else (face_weights, vertex_weights)
    np.testing.assert_allclose(result.weights_a, w1, atol=1e-13)
    np.testing.assert_allclose(result.weights_b, w2, atol=1e-13)
    assert result.regular_branch and result.gradient is not None and result.hessian is not None
    normal = np.array([0.0, 0.0, 1.0 if swap else -1.0])
    np.testing.assert_allclose(result.gradient, np.outer(np.r_[w1, -w2], normal), atol=1e-12)
    # A common translation leaves the distance and its gradient unchanged.
    np.testing.assert_allclose(scale * result.hessian @ np.tile(np.eye(3), (7, 1)), 0.0, atol=2e-13)
    # Lateral motion shifts the normal reaction between corners.
    motion = np.zeros_like(result.gradient)
    motion[0 if swap else 4, 0] = 1.0
    expected = np.zeros_like(motion)
    start = 3 if swap else 0
    expected[start : start + 4, 2] = [0.5, -0.5, -0.5, 0.5]
    np.testing.assert_allclose(
        scale * result.hessian @ motion.ravel(), expected.ravel(), atol=2e-12
    )


def test_parallel_patches_have_nonunique_minimizers() -> None:
    other = SQUARE + np.array([0.125, 0.125, 1.0])
    with mock.patch("numpy.linalg.solve", side_effect=np.linalg.LinAlgError) as solve:
        result = patch_distance(SQUARE, other, derivatives=False)
    assert solve.called
    assert result.certified and result.lower <= 1 <= result.upper
    assert result.gradient is None
    ordinary = patch_distance(SQUARE, other)
    assert ordinary.lower <= 1 <= ordinary.upper
    assert not ordinary.regular_branch and ordinary.hessian is None


def test_patch_distance_input_limits() -> None:
    for invalid in (1j * TRIANGLE, np.full((3, 3), "x"), np.zeros((3, 3)), np.ones((3, 3))):
        with pytest.raises(InvalidPatch):
            patch_distance(invalid, invalid)
    with pytest.raises(ValueError, match="tolerances"):
        patch_distance(TRIANGLE, SQUARE, rtol=0, atol=0)
    with pytest.raises(ValueError, match="node budget"):
        patch_distance(TRIANGLE, SQUARE, max_nodes=0)


def test_touching_patches_have_no_distance_normal() -> None:
    result = patch_distance(TRIANGLE, TRIANGLE.copy())
    assert result.certified and result.lower == 0 and result.upper <= 1e-10
    assert result.gradient is None and result.hessian is None
    assert not result.regular_branch


@pytest.mark.parametrize("limit", [{"max_nodes": 1}, {"max_depth": 0}, {"max_nodes": 4}])
def test_subdivision_has_a_bounded_failure(limit: dict[str, int]) -> None:
    saddle = SQUARE.copy()
    saddle[:, 2] = [0.0, 1.0, 0.0, 1.0]
    top = TRIANGLE * 0.125 + [0.375, 0.375, 1.5]
    with pytest.raises(Indeterminate) as exc:
        patch_distance(
            saddle,
            top,
            atol=1e-12,
            rtol=0,
            max_nodes=limit.get("max_nodes", 32),
            max_depth=limit.get("max_depth", 12),
        )
    result = exc.value.result
    assert result is not None and not result.certified
    assert 0 < result.lower < result.upper and result.nodes <= limit.get("max_nodes", 1)


@pytest.mark.parametrize(
    "invalid", [np.empty((0, 3)), np.full((3, 3), np.nan), np.zeros((3, 3)), SQUARE[[0, 1, 3, 2]]]
)
def test_invalid_patch(invalid: npt.NDArray[np.float64]) -> None:
    with pytest.raises(InvalidPatch):
        patch_distance(SQUARE, invalid)


def test_warped_patch_bounds(contact_ops: ContactKernels) -> None:
    u, v = 2 * SQUARE[:, :2].T - 1
    patch = np.column_stack((u, v, 0.5 * u * v))
    # For query (0,0,h), the diagonal minima of half the Hessian are
    # one and the largest absolute off-diagonal is (h+1)/2. The first
    # height requires a tight proof. At h=3 the centre is a saddle.
    h = 1 - 2.0**-37
    queries = np.array([[0.0, 0.0, h], [0.0, 0.0, 3.0]])
    patches = np.stack([patch, patch])
    np.testing.assert_array_equal(contact_ops.convex_on_patches(patches, queries), [True, False])

    # For t=|uv|, d² >= 2t + (t/2 - h)². The minimum over [0,1]
    # occurs at u=v=0 for the first query and u=v=±1 for the second.
    exact = np.array([h * h, 33 / 4])
    coarse = contact_ops.patch_lower_bound(patches, queries, 0)
    refined = contact_ops.patch_lower_bound(patches, queries, 1)
    assert np.all(coarse < refined) and np.all(refined <= exact)
    face = [0, 1, 2, 3], patch, [0.0, 0.0, 1.0]
    for query, answer in zip(queries, exact, strict=True):
        _, weights, _, point, gap, dip, d2, _ = contact_ops.face_closest_eval(*face, query)
        assert point is not None
        np.testing.assert_allclose(weights @ patch, point, rtol=0, atol=1e-13)
        delta = point - query
        np.testing.assert_allclose([d2, delta @ delta, gap**2 + dip**2], answer, rtol=1e-13, atol=0)
    # A closer competitor excludes the saddle patch from selection.
    _, weights, _, point, _, _, d2, _ = contact_ops.face_closest_eval(
        *face, queries[1], d2_hint=1.0
    )
    assert point is None and d2 == np.inf and not weights.any()


def test_warped_quad_projection(contact_ops: ContactKernels) -> None:
    u, v = 2 * SQUARE[:, :2].T - 1
    patch = np.column_stack((u, v, 0.5 * u * v))
    # For query = foot + normal/8, moving by (s,t) in parameter space
    # increases d² by s² + t² + (delta z)² - s*t/8. The minimum is unique.
    uv = (0.21, 0.37)  # Off the seed grid and the dyadic subdivision grid.
    foot = np.array([*uv, 0.03885])
    normal = np.array([-0.185, -0.105, 1.0])
    query = foot + normal / 8
    length = np.linalg.norm(normal)
    for scale in (1.0, 2.0**-300, 2.0**300):
        points, x = scale * patch, scale * query
        for local in (False, True):
            _, weights, n, p, gap, dip, d2, params = contact_ops.face_closest_eval(
                [0, 1, 2, 3], points, [0.0, 0.0, -1.0], x, xi_eta0=(0.23, 0.39), local_only=local
            )
            np.testing.assert_allclose(params, uv, rtol=0, atol=2e-9)
            expected = [0.124425, 0.190575, 0.414425, 0.270575]
            np.testing.assert_allclose(weights, expected, rtol=0, atol=2e-9)
            np.testing.assert_allclose(p / scale, foot, rtol=0, atol=2e-9)
            np.testing.assert_allclose(n, -normal / length, rtol=0, atol=2e-9)
            assert gap / scale == pytest.approx(-length / 8, rel=1e-13)
            assert dip / scale < 1e-8
            assert d2 / scale**2 == pytest.approx((length / 8) ** 2, rel=1e-13)
    # Exhaust the free iteration budget and distinguish a distant restart.
    for local, status in ((False, "convex"), (True, "basin_switch")):
        a, b, _, _, ok, outcome = contact_ops.bilinear_quad_eval_3d(
            SQUARE, np.array([0.875, 0.5, 0.25]), max_it=0, local_only=local
        )
        assert ok and outcome == status
        np.testing.assert_allclose([a, b], [0.75, 0.0], rtol=0, atol=1e-13)


def test_unordered_quad_projection(contact_ops: ContactKernels) -> None:
    closest = contact_ops.face_closest_eval
    ids = [0, 2, 1, 3]
    for axis in (0, 1):
        patch = np.roll(SQUARE, axis, axis=1)
        outward = np.roll([0.0, 0.0, -1.0], axis)
        for x in (1.0, 1.5):
            query = np.roll([x, 0.75, 0.25], axis)
            order, weights, normal, point, gap, dip, d2, _ = closest(
                ids, patch[ids], outward, query, assume_ordered=False
            )
            assert sorted(order) == [0, 1, 2, 3]
            assert order[2] == (order[0] + 2) % 4  # Opposite corners stay opposite.
            np.testing.assert_allclose(weights, np.array([0.0, 0.25, 0.75, 0.0])[order], atol=1e-14)
            np.testing.assert_allclose(normal, outward, atol=1e-14)
            np.testing.assert_allclose(point, np.roll([1.0, 0.75, 0.0], axis), atol=1e-14)
            np.testing.assert_allclose(
                [gap, dip, d2], [-0.25, x - 1, 0.25**2 + (x - 1) ** 2], atol=1e-14
            )


def test_batched_closest_points() -> None:
    queries = np.array([[0.25, 0.5, 0.5], [1.5, 0.75, 0.25], [-1.0, -2.0, 1.0]])
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    weights, gap, dip, d2, parameters, inside, outward, retry = fast_quad_closest_eval(
        np.stack([SQUARE] * 3), normals, queries, np.zeros(3), np.zeros(3)
    )
    expected = np.array([[0.25, 0.5, 0.0], [1.0, 0.75, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(weights @ SQUARE, expected, atol=1e-14)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    np.testing.assert_allclose(parameters, 2 * expected[:, :2] - 1)
    np.testing.assert_allclose(outward, normals)
    np.testing.assert_allclose(gap, [0.5, -0.25, 1.0])
    np.testing.assert_allclose(dip, [0.0, 0.5, np.sqrt(5.0)])
    np.testing.assert_allclose(d2, [0.25, 0.3125, 6.0])
    np.testing.assert_array_equal(inside, [True, False, False])
    assert not retry.any()


def test_reverse_refinement_retains_history_and_records_pruning() -> None:
    from imppy.contact.nts import ReverseFaceGeometry, isolated_geometry_stats
    from imppy.contact.reverse import ReverseProjectionWorkspace
    from imppy.contact.state import HistoryMap

    # Three parallel squares. The farthest carries history, leaving only
    # the middle square eligible for pruning against the closest one.
    patches = np.stack([SQUARE + np.array([0, 0, z]) for z in (0, 2, 4)])
    vertices = np.arange(12, dtype=np.int64).reshape(3, 4)
    indices = np.arange(3, dtype=np.int64)
    geometry = ReverseFaceGeometry(indices, vertices, patches, patches.min(1), patches.max(1))
    point = np.array([[0.25, 0.5, 0.5]])
    window = ReverseProjectionWorkspace(
        patches.reshape(-1, 3),
        vertices.tolist(),
        indices,
        np.tile([0.0, 0.0, 1.0], (3, 1)),
        point,
        indices[None],
        geometry,
        python_kernels(),
        1,
        3,
    )
    status, bounds = np.ones(3, dtype=np.int64), np.full(3, np.nan)

    def refine() -> None:
        window.quads(window.C, point)
        window.refine_flagged(
            indices,
            complete=False,
            nodes=np.array([5]),
            previous_faces=HistoryMap({5: 2}),
            rejected=np.zeros((1, 3), bool),
            use_filtered=np.array([False]),
            use_plain=np.array([True]),
            witness=(status, bounds),
        )

    isolated_geometry_stats(refine)
    np.testing.assert_array_equal(status, [1, 0, 1])
    assert 0.25 < bounds[1] <= 2.25
    np.testing.assert_allclose(window.d2_flat, [0.25, np.inf, 12.25])
    for i in (0, 2):
        np.testing.assert_allclose(window.weights(0, i) @ patches[i], [0.25, 0.5, 2 * i])


def test_reverse_indexed_geometry_limits() -> None:
    from imppy.contact.reverse import centroid_candidates, reverse_quad_eval

    point = np.array([[0.5, 0.5, 0.25]])
    normals = np.array([[0.0, 0.0, 1.0]])
    order = np.array([0], dtype=np.int64)
    empty = centroid_candidates(point, point[:0], normals[:0], order[:0], 1)
    assert all(a.shape == (1, 0) for a in empty)
    for centers, normal, ids in (
        (point.ravel(), normals, order),
        (point, normals[:0], order),
        (point, normals, order[:0]),
        (point * np.nan, normals, order),
    ):
        with pytest.raises(ValueError):
            centroid_candidates(point, centers, normal, ids, 1)

    quad = SQUARE[None]
    rows = order[None]
    skipped = reverse_quad_eval(rows, order - 1, quad, normals, point)
    assert all(len(a) == 0 for a in skipped)
    for candidates, patches in ((rows.ravel(), quad), (rows, quad[:, :3]), (rows + 1, quad)):
        with pytest.raises(ValueError):
            reverse_quad_eval(candidates, order, patches, normals, point)


def test_reverse_search_rechecks_updated_minimum() -> None:
    from imppy.contact.search import certify_flagged_lanes

    # Filtered row, plain row, inactive row. The second lane starts out
    # worse than 1, but must be retried after the first rises to 4.
    distances = np.array([1.0, 3.0, 0.1, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0])
    rejected = np.tile([False, False, True], (3, 1))
    solved: list[int] = []
    pruned: list[int] = []

    def refine(index: int) -> None:
        solved.append(index)
        distances[index] = 4.0 if index == 0 else 2.0

    def check(indices: list[int], lower: list[float]) -> tuple[int, int]:
        return certify_flagged_lanes(
            np.array(indices),
            np.array(lower),
            distances,
            rejected,
            np.array([True, False, False]),
            np.array([False, True, False]),
            3,
            refine,
            pruned=pruned,
        )

    assert check([], []) == (0, 0)
    assert check([0, 1, 2, 4, 5, 6], [0, 1.5, 0, 2, 1, 0]) == (1, 3)
    assert solved == [0, 1, 5] and pruned == [4]
    np.testing.assert_array_equal(distances, [4, 2, 0.1, 2, np.inf, 2, 6, 7, 8])


def test_tracked_face_hysteresis_and_rejection() -> None:
    from imppy.contact.search import forward_select_hybrid

    # Face 1 is closer but within the retention margin. Face 2 is
    # outside its own tracking radius. Face 3 has no valid solution.
    exact = [1.0, 0.95, 0.5, np.inf]
    for margin, winner in ((0.1, 0), (0.0, 1)):
        pos, d2, record, stats = forward_select_hybrid(
            [7, 8, 9, 10],
            [0.1] * 4,
            [0.0] * 4,
            [2, 2, 0.25, 2],
            7,
            margin,
            lambda i, _: (exact[i], (i,)),
            witness=True,
        )
        assert (pos, d2, record) == (winner, exact[winner], (winner,))
        assert stats["hyst_kept"] == (3 if winner == 0 else 0)
        assert stats["far_nearer"] == 3 and stats["far_skip"] == 1
        assert stats["violation"] == (2 if winner == 0 else 1)

    # A geometric lower bound can skip the third face, but cannot
    # establish that its actual distance beats the winner.
    visited: list[int] = []

    def evaluate(i: int, upper: float) -> tuple[float, tuple[int]]:
        visited.append(i)
        return exact[i], (i,)

    pos, _, _, stats = forward_select_hybrid(
        [7, 8, 9],
        [None] * 3,
        [None] * 3,
        [2.0, 2.0, 0.25],
        7,
        0.1,
        evaluate,
        eval_lower=lambda i: [0.0, 0.0, 0.4][i],
        witness=True,
    )
    assert pos == 0 and visited == [0, 1] and stats["far_nearer"] == 1 and stats["far_skip"] == 1

    # Without certified bounds even poor predictions cannot omit a
    # face. Ties follow candidate order regardless of visiting order.
    pos, _, _, stats = forward_select_hybrid(
        [7, 8, 9],
        [10, 0, None],
        [None] * 3,
        None,
        -1,
        0,
        lambda i, _: (1, (i,)),
        lane_lower=[None, None, 2],
    )
    assert pos == 0 and stats["scalar"] == 3
    # Absence of both an estimate and a lower bound cannot skip a row.
    pos, _, _, stats = forward_select_hybrid(
        [7, 8], [None, 1.0], [None, None], None, -1, 0.0, lambda i, _: (float(i), (i,))
    )
    assert pos == 0 and stats["scalar"] == 2


def test_forward_bounds_fail_open() -> None:
    from imppy.contact.search import _forward_box_lower, _forward_feasible_upper, fwd_lane_bound

    # The estimate has distance-squared units and stays positive
    # at coincidence. Disabling proof arithmetic prevents pruning.
    distances = np.array([0.0, 0.25, 1.0])
    length = np.ones(3)
    error = fwd_lane_bound(distances, length)
    assert np.all(error > 0)
    np.testing.assert_array_equal(fwd_lane_bound(4 * distances, 2 * length), 4 * error)
    with mock.patch("imppy.contact.search._cp_support_arithmetic", return_value=False):
        assert _forward_box_lower(TRIANGLE, np.ones(3)) == 0
        assert _forward_feasible_upper(TRIANGLE, np.ones(3), 1.0, ()) == np.inf
    assert _forward_box_lower(TRIANGLE, np.full(3, np.nan)) == 0
    # If even the squared distance cannot be represented, no face
    # may be excluded by either bound.
    for a in (5e153, 1e200, 1e308):
        query = np.full(3, -a)
        points = TRIANGLE + a
        assert _forward_box_lower(points, query) == 0
        assert _forward_feasible_upper(points, query, np.inf, ()) == np.inf


def test_exterior_projection_from_wrong_edge(contact_ops: ContactKernels) -> None:
    x = np.array([1.25, 0.75, -1.0])
    assert contact_ops.convex_on_patch(SQUARE, x)
    seed = contact_ops.edge_param([0.75, 0.0, 0.0, 0.25])
    assert not contact_ops.projected_kkt(SQUARE, x, *seed)
    u, v, ok = contact_ops.convex_exterior_repair(SQUARE, x, *seed)
    assert ok and contact_ops.projected_kkt(SQUARE, x, u, v)
    np.testing.assert_allclose([u, v], [1.0, 0.5], atol=1e-14)
    point, normal = contact_ops.surface_point(SQUARE, u, v)
    np.testing.assert_allclose([point, normal], [[1.0, 0.75, 0.0], [0.0, 0.0, 1.0]], atol=1e-14)
    # The squared-distance Hessian on the unit square is I/2
    # in natural coordinates. Each edge has one free direction.
    for axis in (0, 1):
        eigenvalue, direction, trace = contact_ops.free_hessian_min(
            SQUARE, x, u, v, axis == 1, axis == 0
        )
        np.testing.assert_array_equal(direction, np.eye(2)[axis])
        assert (eigenvalue, trace) == (0.5, 1.0)


def test_native_quad_input_shapes(native_contact: ModuleType) -> None:
    # Refusing a triangle before solving must leave statistics intact.
    point = np.array([0.25, 0.75, 0.5])
    stats = geometry._CP_STATS.copy()
    for solve, seed in (
        (native_contact.quad_closest_robust, ()),
        (native_contact.bilinear_quad_eval_3d, ()),
        (native_contact.convex_exterior_repair, (0.0, 1.0)),
    ):
        with pytest.raises(ValueError, match="expected shape"):
            solve(TRIANGLE, point, *seed, stats=stats)
        assert stats == geometry._CP_STATS
    # One normal may be shared. Queries and parameter vectors with a
    # leading batch dimension must have one row per patch.
    batch = native_contact.quad_closest_eval_batched
    faces = np.stack([SQUARE, SQUARE])
    for patches, query, xi, field in (
        (faces[:, :3], point, [0, 0], "Q:"),
        (faces, point[None], [0, 0], "X:"),
        (faces, point, [0], "xi, eta"),
    ):
        with pytest.raises(ValueError, match=field):
            batch(patches, [0, 0, 1], query, xi, [0, 0])


@pytest.mark.parametrize(
    ("xy", "closest"),
    [
        ((-0.25, 0.5), (0.0, 0.5)),
        ((0.5, -0.25), (0.5, 0.0)),
        ((0.75, 0.75), (0.5, 0.5)),
        ((-0.25, 1.25), (0.0, 1.0)),
        ((0.25, 0.25), (0.25, 0.25)),
    ],
)
def test_triangular_support(xy: tuple[float, float], closest: tuple[float, float]) -> None:
    # Rise dominates lateral motion, so the first vertex is closest.
    other = np.array([[0.0, 0.0, 0.0], [0.125, 0.0, 1.0], [0.0, 0.125, 1.0]]) + np.array([*xy, 1.0])
    result = patch_distance(TRIANGLE, other, atol=1e-12, rtol=0, max_nodes=128)
    gap = np.array([*closest, 0.0]) - other[0]
    distance = np.linalg.norm(gap)
    assert result.certified and result.lower <= distance <= result.upper
    assert result.regular_branch and result.gradient is not None
    np.testing.assert_allclose(result.point_a, [*closest, 0.0], atol=1e-13)
    np.testing.assert_allclose(result.gradient[3], -gap / distance, atol=1e-13)


def test_patch_rescaling_brackets_subnormal_coordinates() -> None:
    from imppy.contact.patch_distance import _ldexp_interval

    tiny = np.nextafter(0.0, 1.0)
    lo, hi = _ldexp_interval([tiny, -tiny, 2 * tiny], -1)
    assert lo[0] <= 0 < hi[0] and lo[1] < 0 <= hi[1]
    assert lo[2] == hi[2] == tiny
    for invalid in (np.nan, 1j, np.finfo(float).max):
        with pytest.raises(InvalidPatch):
            _ldexp_interval(invalid, 1)


def test_exact_support_separates_adjacent_floats() -> None:
    from imppy.contact.membership import selected_patch_contains_exact as contains

    # z = x*y on the bilinear patch. Certify the same point through
    # shape weights, natural coordinates and inversion in either order.
    surface = SQUARE.copy()
    surface[2, 2] = 1.0
    point = np.array([0.25, 0.5, 0.125])
    guess = np.zeros(4)
    assert contains(surface, point, np.array([3.0, 1.0, 1.0, 3.0]))
    assert contains(surface, point, guess, (-0.5, 0.0))
    assert not contains(surface, point, guess, (0.0, np.nan))
    assert not contains(surface, point, -np.ones(4))
    for patch in (surface, surface[::-1]):
        assert contains(patch, point, guess)
        for z in (0.0, 1.0):
            off = point.copy()
            off[2] = np.nextafter(point[2], z)
            assert not contains(patch, off, guess)
    assert contains(TRIANGLE, np.array([0.5, 0.5, 0.0]), guess[:3])
    assert not contains(TRIANGLE, np.array([0.5, 0.75, 0.0]), guess[:3])
    assert not contains(SQUARE[[0, 2, 1, 3]], np.zeros(3), guess)


def test_wedge_inclusion_requires_cell_validity() -> None:
    from imppy.contact.membership import IMAGE, INDETERMINATE, INSIDE, OUTSIDE, classify_cell

    # Shear in z. In reference coordinates, u=x-z/2 and v=y.
    vertices = np.vstack((TRIANGLE, TRIANGLE + np.array([0.5, 0.0, 1.0])))
    p = (0.5, 0.25, 0.5)
    assert classify_cell(p, vertices)[0] == INSIDE
    assert classify_cell((1.0, 0.5, 0.5), vertices)[0] == OUTSIDE
    code, _, cause = classify_cell(p, vertices, certify_inside=False)
    assert (code, cause) == (INDETERMINATE, IMAGE)


@mock.patch.dict(geometry._CP_STATS)
def test_quadrilateral_distance_encloses_extreme_scales(contact_ops: ContactKernels) -> None:
    from imppy.contact.geometry import _cp_feasible_value

    # (u,v) = (-1/2,1/2) lies directly below the query. A dyadic
    # distance makes its square exact even outside the fast range.
    x = np.array([0.25, 0.75, 0.5])
    certify = contact_ops.certify_global
    for scale in (2.0**-480, 1.0, 2.0**480):
        squared = 0.25 * scale**2
        bound = _cp_feasible_value(scale * SQUARE, scale * x, -0.5, 0.5, squared)
        assert bound is not None and 0 < bound[0] <= squared <= bound[1] < 2 * squared
        ok, value, u, v, _ = certify(scale * SQUARE, scale * x, squared, -0.5, 0.5)
        assert ok and (value, u, v) == (squared, -0.5, 0.5)
    # An even larger height still has an exact foot but no finite d².
    before = geometry._CP_STATS["unverified"]
    with np.errstate(over="ignore"):
        result = contact_ops.bilinear_quad_eval_3d(SQUARE, np.array([0.25, 0.75, 2.0**520]))
    assert result[-2:] == (False, "unverified")
    assert geometry._CP_STATS["unverified"] == before + 1
    for u, value in ((1.1, 0.0), (0.0, -0.1), (np.nan, 0.1)):
        assert _cp_feasible_value(SQUARE, x, u, 0, value) is None
        assert not certify(SQUARE, x, value, u, 0)[0]
    assert _cp_feasible_value(SQUARE, x * np.nan, 0, 0, 1) is None
    assert not certify(SQUARE, x * np.nan, 1, 0, 0)[0]
    with pytest.raises(IndexError, match="two sample points"):
        contact_ops.quad_closest_robust(SQUARE, x, grid=1)
    assert not certify(SQUARE, x, 0.25, -0.5, 0.5, max_boxes=0)[0]
    for box in ([[0, 1]], [[-2, 1, 0, 1]], [[0, 1, 1, 0]]):
        assert not certify(SQUARE, x, 0.25, -0.5, 0.5, boxes0=box)[0]


def test_candidate_geometry_and_balanced_pair(contact_ops: ContactKernels) -> None:
    x, y, z = np.eye(3)
    weights = np.array([0.5, 0.25, 0.125, 0.125])
    ids = np.arange(4, dtype=np.int64)
    point = weights @ SQUARE
    candidate = contact_ops.candidate_geometry(weights, ids, 3 * z, SQUARE, iter([0.5]))
    assert candidate is not None
    np.testing.assert_array_equal(candidate, [point, z])
    np.testing.assert_array_equal(contact_ops.slip_transport(x, z, x), -z)
    force = contact_ops.pair_force_map(4, ids, weights, 8 * y)
    np.testing.assert_array_equal(np.sum(list(force.values()), axis=0), np.zeros(3))
    assert contact_ops.nodal_work(force, np.vstack((SQUARE, point))) == 0
    # Invalid support invalidates the material point and its candidate.
    for values, coords in (
        (np.array(["bad"] * 4), SQUARE),
        (np.array([2.0, -1.0, 0.0, 0.0]), SQUARE),
        (weights, SQUARE.T),
        (weights, np.full((4, 3), "bad")),
    ):
        assert contact_ops.pair_material_point(values, ids.tolist(), coords) is None
        assert contact_ops.candidate_geometry(values, ids, z, coords) is None
    for indices in (ids.astype(bool), ids.astype(str), ids + 0.5, ids - 1):
        assert contact_ops.candidate_geometry(weights, indices, z, SQUARE) is None
    for normal in (z[:2], np.zeros(3), np.full(3, np.nan)):
        assert contact_ops.candidate_geometry(weights, ids, normal, SQUARE) is None
    for extra in (np.nan, np.inf, 10**400):
        assert contact_ops.candidate_geometry(weights, ids, z, SQUARE, iter([0, extra, 1])) is None


def test_batched_search_validates_before_publication(contact_ops: ContactKernels) -> None:
    select = contact_ops.select_hybrid_batched
    evidence = np.full((1, 2), -99, dtype=np.int64)
    rows = dict(
        pts_flat=SQUARE,
        cand_off=[0, 4],
        normals=[[0, 0, 1.0]],
        node_off=[0, 1],
        cands=[3],
        lane_d2=[np.nan],
        lane_delta=[0],
        me_cand=None,
        hyst_face=[-1],
        hyst=0.0,
        X=[[0.5, 0.5, 1.0]],
        xi_eta0=[[0, 0]],
        has_xieta0=[False],
        evidence=evidence,
    )
    for key, value, reason in (
        ("pts_flat", SQUARE[:, :2], "pts_flat"),
        ("normals", [0, 0, 1], "normals"),
        ("X", [0, 0, 1], "X:"),
        ("xi_eta0", [0, 0], "xi_eta0"),
        ("node_off", [1], "offsets"),
        ("node_off", [0, 2], "node_off"),
        ("cand_off", [-1, 3], "cand_off"),
        ("has_xieta0", [], "has_xieta0"),
        ("lane_d2", [], "lane_d2"),
        ("me_cand", [], "me_cand"),
        ("lane_lower", [], "lane_lower"),
        ("enabled", [], "enabled"),
        ("evidence", evidence[:, :1], "evidence"),
        ("evidence", evidence.astype(np.int32), "evidence"),
    ):
        with pytest.raises(ValueError, match=reason):
            select(**(rows | {key: value}))
        np.testing.assert_array_equal(evidence, -99)
    if contact_ops.name == "cpp":
        # Native unsigned inputs must fit the signed index range.
        for key, invalid, reason in (
            ("cands", np.array([2**63], np.uint64), "exceeds"),
            ("cands", [[3]], "one-dimensional"),
            ("has_xieta0", [[False]], "one dimensional"),
            ("evidence", np.ndarray((1, 2), np.int64, bytearray(17), offset=1), "aligned"),
        ):
            with pytest.raises(ValueError, match=reason):
                select(**(rows | {key: invalid}))
            np.testing.assert_array_equal(evidence, -99)
        rows["cands"] = np.array([3], dtype=np.uint64)
    result = select(**rows)
    bounded = select(**rows, lane_lower=[0.0], enabled=[True])
    np.testing.assert_array_equal(bounded[2], result[2])
    assert result[0][0] == 0 and result[1][0] == 1
    np.testing.assert_allclose(result[2], np.full(4, 0.25), atol=1e-14)
    np.testing.assert_array_equal(evidence, 0)


def test_wrong_edge_repaired_in_face_coordinates() -> None:
    point = np.array([1.25, 0.75, -1.0])
    wrong_edge = (np.array([0.0, 0.25, 0.0]), np.array([0.75, 0.0, 0.0, 0.25]))
    # Keep the distance certificate intact. Corrupt only the subsequent
    # edge proposal, before the final constrained optimality check.
    projection = geometry.bilinear_quad_eval_3d(SQUARE, point)
    assert projection[-1] == "convex"
    with (
        mock.patch.object(geometry, "bilinear_quad_eval_3d", return_value=projection),
        mock.patch.object(
            geometry, "_contact_closest_on_edges_3d", return_value=wrong_edge
        ) as edge,
    ):
        result = geometry.face_closest_eval(range(4), SQUARE, [0.0, 0.0, -1.0], point)
    assert edge.called
    _, weights, normal, closest, gap, lateral, d2, uv = result
    assert closest is not None and uv is not None
    np.testing.assert_allclose(weights, [0.0, 0.25, 0.75, 0.0], atol=1e-14)
    np.testing.assert_allclose(normal, [0.0, 0.0, -1.0])
    np.testing.assert_allclose(closest, [1.0, 0.75, 0.0])
    np.testing.assert_allclose([gap, lateral, d2], [1.0, 0.25, 1.0625])
    np.testing.assert_allclose(uv, [1.0, 0.5])


def test_pruning_requires_finite_margin() -> None:
    hint = geometry.competitor_prune_hint
    origin = np.zeros(3)
    bad = np.full(3, np.nan)
    for shift in (0.0, 2.0**45):
        bound = hint(1.0, SQUARE + shift, origin + shift)
        assert bound is not None and bound > 1.0
    assert hint(1.0, SQUARE, bad) is None
    assert hint(1.0, np.full_like(SQUARE, np.inf), origin) is None
    assert hint(1.0, np.zeros_like(SQUARE), origin) is None
    assert hint(np.finfo(float).max, SQUARE, origin) is None


def test_quad_certificate_rejects_bad_witnesses() -> None:
    point = np.array([0.5, 0.5, 1.0])
    certify = geometry._cp_distance_tier_certified
    assert certify(SQUARE, point, 0.0, 0.0, 1.0, 1e-12)
    for u, r2 in ((1.01, 1.0), (0.0, 0.25), (0.5, 1.0625), (0.0, np.inf)):
        assert not certify(SQUARE, point, u, 0.0, r2, 1e-12)
    for face in (np.full_like(SQUARE, np.inf), np.zeros_like(SQUARE)):
        assert not geometry._cp_convexity_certified(face, point)
        assert not certify(face, point, 0.0, 0.0, 1.0, 1e-12)
    with mock.patch.object(geometry, "_cp_support_arithmetic", return_value=False):
        assert not geometry._cp_convexity_certified(SQUARE, point)
        assert not certify(SQUARE, point, 0.0, 0.0, 1.0, 1e-12)


def test_triangle_shared_edge_interpolation(native_contact: ModuleType) -> None:
    weights = np.array([1.0, 3.0, 0.0])
    for sign in (1, -1):
        p = geometry.triangle_material_point(TRIANGLE[::sign], weights[::sign])
        np.testing.assert_array_equal(p, [0.75, 0.0, 0.0])
    with pytest.raises(ValueError, match="positive finite"):
        geometry.triangle_material_point(TRIANGLE, np.zeros(3))
    # The reflected parameter 1-(1-t) loses bits for t=0.1. Both
    # orientations must assign identical weights to physical vertices.
    project = native_contact.closest_on_edges_3d
    for sign in (1, -1):
        foot, w = project(TRIANGLE[::sign], [0.1, -0.5, 0.25])
        np.testing.assert_array_equal(w[::sign], [0.9, 0.1, 0.0])
        np.testing.assert_array_equal(foot, [0.1, 0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        project(TRIANGLE, [0, np.inf, 0])


@mock.patch.dict(geometry._CP_STATS)
def test_saddle_pair_requires_a_global_distance_bound(
    native_contact: ModuleType, contact_ops: ContactKernels
) -> None:
    u, v = 2 * SQUARE[:, :2].T - 1
    face = np.column_stack((u, v, u * v))
    query = np.array([0.0, 0.0, 1.5])
    # d² - 2 = (u-v)² + (uv-1/2)². Two off-grid minima give
    # distance sqrt(2). The stationary centre has d²=9/4.
    for offset in (np.zeros(3), np.array([2.0**20, -8.0, 4.0])):
        for bound in (
            geometry._cp_biquadratic_bernstein_min,
            native_contact.biquadratic_bernstein_min,
        ):
            lower, upper = bound((face + offset)[None], query + offset)
            assert lower[0] <= 2.0 and upper[0] == 2.25
    certify = contact_ops.certify_global
    assert not certify(face, query, 0.0, 0.0, 0.0)[0]
    assert not certify(face, query, 2.25, 0.0, 0.0, max_levels=1)[0]
    # Even a correct local minimum cannot be certified without boxes.
    solve = contact_ops.quad_closest_robust
    assert not solve(face, query, cert_max_boxes=0)[3]
    xi, eta, d2, ok = solve(face, query)
    assert ok and d2 == pytest.approx(2, abs=1e-14)
    assert xi * eta == pytest.approx(0.5, abs=1e-7)
    a, b, d2, ok = solve(face, query, grid=3, max_it=0)
    assert d2 == pytest.approx(2 + (a - b) ** 2 + (a * b - 0.5) ** 2, abs=1e-13)
    if ok:
        assert d2 == pytest.approx(2, abs=1e-7)
    # A local derivative probe can stay at the stationary centre.
    # Global search must escape it unless a closer face wins.
    evaluate = contact_ops.bilinear_quad_eval_3d
    _, _, point, _, ok, outcome = evaluate(face, query, local_only=True)
    assert ok and outcome == "local"
    np.testing.assert_array_equal(point, 0)
    assert evaluate(face, query, d2_hint=1.0)[-1] == "pruned"
    _, _, point, _, ok, outcome = evaluate(face, query)
    assert ok and outcome == "certified"
    assert np.sum((query - point) ** 2) == pytest.approx(2, abs=1e-14)


def test_polygon_normals_require_ordered_surface_support(native_contact: ModuleType) -> None:
    # Insert a midpoint on the first edge, then reverse orientation.
    face = np.insert(SQUARE, 1, (SQUARE[0] + SQUARE[1]) / 2, axis=0)
    normals = geometry.polygon_normals_newell(np.stack([face, face[::-1]]))
    np.testing.assert_array_equal(normals, [[0, 0, 1], [0, 0, -1]])
    # The PCA sign is arbitrary. The order must traverse the boundary
    # in the direction selected by that sign, including the midpoint.
    shuffled = np.array([3, 0, 4, 2, 1])
    order, normal = native_contact.face_vertex_order(face[shuffled])
    loop = shuffled[order]
    np.testing.assert_array_equal(np.abs(normal), [0, 0, 1])
    np.testing.assert_array_equal((np.roll(loop, -1) - loop) % 5, normal[2] % 5)
    with pytest.raises(ValueError, match="faces"):
        geometry.polygon_normals_newell(face)
    assert geometry._newell_normal_area(face[:2]) is None
    assert np.isnan(geometry.cell_volume(face))
    # A missing plane must not produce an invalid tangent basis.
    np.testing.assert_array_equal(geometry.plane_normal_pca(face[:2]), [0, 0, 1])
    with mock.patch.object(np.linalg, "svd", side_effect=np.linalg.LinAlgError):
        np.testing.assert_array_equal(geometry.plane_normal_pca(face), [0, 0, 1])
    t1, t2 = geometry.tangent_basis_from_normal(np.zeros(3))
    np.testing.assert_allclose(np.cross(t1, t2), [0, 0, 1])


def test_batched_projection_across_a_patch_edge(contact_ops: ContactKernels) -> None:
    n = contact_ops.cross3(SQUARE[1], SQUARE[3])
    np.testing.assert_array_equal(n, [0, 0, 1])
    assert contact_ops.norm3(n) == 1
    x = np.array([[0.25, 0.5, 0.25], [1.5, 0.5, 0.25]])
    faces = np.stack([SQUARE, SQUARE])
    w, gap, dip, d2, uv, inside, normals, retry = contact_ops.quad_closest_eval(
        faces, np.stack([n, n]), x, np.zeros(2), np.zeros(2)
    )
    np.testing.assert_allclose(w @ SQUARE, [[0.25, 0.5, 0], [1, 0.5, 0]])
    np.testing.assert_allclose(uv, [[-0.5, 0.0], [1.0, 0.0]], atol=1e-14)
    np.testing.assert_array_equal(inside, [True, False])
    np.testing.assert_array_equal(normals, [n, n])
    np.testing.assert_allclose(gap, 0.25)
    np.testing.assert_allclose(dip, [0, 0.5], atol=1e-14)
    np.testing.assert_allclose(d2, [1 / 16, 5 / 16])
    assert not retry.any()
    with pytest.raises(TypeError):
        contact_ops.patch_lower_bound(faces, x, -1)


def test_tiny_quad_batch_retains_normals_for_retry(contact_ops: ContactKernels) -> None:
    # In the yz plane the squared area underflows, but the normal
    # and signed distances at both the centre and edge still exist.
    scale = 2.0**-300
    face = scale * np.roll(SQUARE, 1, axis=1)
    queries = scale * np.array([[0.25, 0.5, 0.5], [-0.25, 1.5, 0.5]])
    _, gap, _, d2, uv, inside, normals, retry = contact_ops.quad_closest_eval(
        np.stack([face, face]), np.zeros((2, 3)), queries, np.array([0.0, 1.5]), np.zeros(2)
    )
    assert retry.all()
    np.testing.assert_array_equal(inside, [True, False])
    np.testing.assert_array_equal(uv, [[0, 0], [1, 0]])
    np.testing.assert_array_equal(normals, [[1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(gap / scale, [0.25, -0.25])
    np.testing.assert_array_equal(d2 / scale**2, [1 / 16, 5 / 16])
