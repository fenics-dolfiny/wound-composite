"""Check sparse impulse proposals against the physical operator."""

from unittest.mock import Mock, patch

import numpy as np
import pytest
from _coarse_fixture import DUAL, FINAL, INITIAL, projection

from imppy.mpi.execution import CoarseProjectionService
from imppy.regncontrol import coarse_impulse as coarse


@pytest.mark.parametrize("fills", [False, True], ids=["python", "native"])
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "previous"])
def test_coarse_projection(fills: bool, warm: bool) -> None:
    args = projection()
    service = args["solve_coarse"]
    if service is None:
        pytest.skip("isolated native coarse worker unavailable")
    assert isinstance(service, CoarseProjectionService)
    if not fills:
        args["labels_fill"] = args["csr_fill"] = None
    if warm:
        args["previous_velocity"] = (INITIAL + FINAL) / 2
    saved = [a.copy() for a in args["packed"]]
    with patch.object(service, "batch", wraps=service.batch) as batch:
        answer = coarse.try_projection(**args)
    assert isinstance(answer, tuple)
    velocity, multipliers, check, work = answer
    assert check[0] and 0 < work <= 200
    np.testing.assert_allclose(velocity, FINAL, rtol=0.0, atol=2.0e-9)
    np.testing.assert_allclose(multipliers, DUAL, rtol=0.0, atol=2.0e-9)
    np.testing.assert_array_equal(args["initial"], INITIAL)
    for old, new in zip(saved, args["packed"], strict=True):
        np.testing.assert_array_equal(old, new)
    batch.assert_called_once()
    x, y = batch.call_args.args[0]
    # Rows are normalized after scaling columns by inverse square-root
    # mass. The pinned y0 contributes to the residual, never a free DOF.
    a = np.sqrt(0.75)
    np.testing.assert_array_equal(x[0], [0, 2, 4])
    np.testing.assert_array_equal(x[1], [0, 1, 1, 2])
    np.testing.assert_allclose(x[2], [a, -0.5, 0.5, -a], rtol=0.0, atol=1.0e-15)
    np.testing.assert_array_equal(x[4], [1.75, 0.5])
    np.testing.assert_array_equal(y[0], [0, 1])
    np.testing.assert_array_equal(y[1], [0])
    np.testing.assert_array_equal(y[2], [1.0])
    np.testing.assert_array_equal(y[4], [1.0])
    if warm:
        # The optimizer sees sqrt(M) times the velocity increment.
        np.testing.assert_allclose(x[8], [a, -0.25, -a / 2], rtol=0.0, atol=1.0e-15)
        np.testing.assert_array_equal(y[8], [0.5])
        np.testing.assert_array_equal(args["previous_velocity"], (INITIAL + FINAL) / 2)
    else:
        assert len(x) == len(y) == 8


def _check_reply(batched: bool, flag: object, work: object) -> None:
    """Distinguish explicit refusal from malformed metadata."""
    args = projection()
    x, y = np.array([2.0, 1.0]), np.ones(1)
    refused = flag is False
    single = Mock(side_effect=[(True, x, 3), (flag, None if refused else y, work)])
    batch = Mock(return_value=(False, (), ()) if refused else (flag, (x, y), (3, work)))
    args["solve_coarse"] = CoarseProjectionService(
        single, Mock(), batch if batched else None, workspace_bytes=64 * 1024**2
    )
    if refused:
        assert coarse.try_projection(**args) is None
    else:
        with pytest.raises(ValueError, match="invalid bounded coarse"):
            coarse.try_projection(**args)
    assert single.call_count == (0 if batched else 2)
    assert batch.call_count == int(batched)
    np.testing.assert_array_equal(args["initial"], INITIAL)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    ("flag", "work"),
    [
        ("false", 1),
        (np.nan, 1),
        (1, 1),
        (True, True),
        (True, np.timedelta64(2, "ns")),
        (True, -0.5),
        (True, 100.99),
        (True, "9"),
        (True, -1),
        (True, 101),
    ],
)
def test_malformed_proposal_metadata(batched: bool, flag: object, work: object) -> None:
    # Even an exact candidate requires a valid status and iteration count.
    _check_reply(batched, flag, work)


def test_numpy_proposal_counts_at_both_limits() -> None:
    args = projection()
    replies = [
        (np.bool_(True), np.array([2.0, 1.0]), np.int64(100)),
        (True, np.ones(1), np.uint64(0)),
    ]
    args["solve_coarse"] = Mock(side_effect=replies)
    answer = coarse.try_projection(**args)
    assert isinstance(answer, tuple) and answer[2][0] and answer[3] == 100
    np.testing.assert_array_equal(answer[0], FINAL)
    np.testing.assert_array_equal(answer[1], DUAL)


@pytest.mark.parametrize(
    "values",
    [np.array([-1.0]), np.array([np.nan]), np.array([np.inf]), np.ones(2), np.ones(1, np.float32)],
)
def test_bad_multipliers(values: np.ndarray) -> None:
    args = projection()
    args["solve_coarse"] = Mock(side_effect=[(True, np.array([2.0, 1.0]), 1), (True, values, 1)])
    with pytest.raises(ValueError, match="invalid bounded coarse multiplier"):
        coarse.try_projection(**args)
    np.testing.assert_array_equal(args["initial"], INITIAL)


@pytest.mark.parametrize("batched", [False, True])
def test_component_refusal_is_final(batched: bool) -> None:
    _check_reply(batched, False, 0)


@pytest.mark.parametrize("reply", [(True,), (True, (), (1, 2)), (True, (None, None), (1,))])
def test_incomplete_batch(reply: tuple[object, ...]) -> None:
    args = projection()
    batch = Mock(return_value=reply)
    args["solve_coarse"] = CoarseProjectionService(
        Mock(), Mock(), batch, workspace_bytes=64 * 1024**2
    )
    with pytest.raises(ValueError, match="invalid bounded coarse batch result"):
        coarse.try_projection(**args)
    batch.assert_called_once()
    np.testing.assert_array_equal(args["initial"], INITIAL)


def test_wrong_multipliers_fail_the_original_constraints() -> None:
    # Zero multipliers have valid types and signs. They leave the
    # original velocities unchanged and all three rows violated.
    args = projection()
    args["solve_coarse"] = Mock(side_effect=[(True, np.zeros(2), 2), (True, np.zeros(1), 5)])
    answer = coarse.try_projection(**args)
    assert isinstance(answer, tuple)
    velocity, lam, check, work = answer
    assert not check[0] and check[1] > 0 and work == 7
    np.testing.assert_array_equal(velocity, INITIAL)
    np.testing.assert_array_equal(lam, np.zeros(3))
    assert not np.shares_memory(velocity, args["initial"])


@pytest.mark.parametrize("limit", [1, 8000, 13 * 1024])
def test_start_budget_before_any_optimizer(limit: int) -> None:
    args = projection()
    solve = Mock(side_effect=[(True, np.array([2.0, 1.0]), 1), (True, np.ones(1), 1)])
    args["solve_coarse"] = solve
    # Tiny limits exercise the initial count and payload checks. At
    # 13 KiB the cold solve fits but its optional start still does not.
    with patch.object(coarse, "_MAX_BYTES", limit):
        warm = args.copy()
        warm["previous_velocity"] = FINAL
        assert coarse.try_projection(**warm) is coarse._COLD_REQUIRED
        solve.assert_not_called()
        cold = coarse.try_projection(**args)
        if limit < 13 * 1024:
            assert cold is None
            solve.assert_not_called()
        else:
            assert isinstance(cold, tuple) and cold[2][0]
            np.testing.assert_array_equal(cold[0], FINAL)
            assert solve.call_count == 2


@pytest.mark.parametrize("previous", [np.zeros(6), np.zeros(9, np.float32), np.full(9, np.nan)])
def test_bad_previous_velocity(previous: np.ndarray) -> None:
    args = projection()
    solve = Mock()
    args["solve_coarse"] = solve
    args["previous_velocity"] = previous
    with pytest.raises(ValueError, match="previous physical iterate"):
        coarse.try_projection(**args)
    solve.assert_not_called()


def test_coarse_preflight_precedes_optimizer() -> None:
    args = projection()
    solve = Mock()
    args["solve_coarse"] = None
    assert coarse.try_projection(**args) is None
    args["solve_coarse"] = solve
    args["current_iterate"] = (FINAL, DUAL)
    assert coarse.try_projection(**args) is coarse._COLD_REQUIRED
    del args["current_iterate"]
    bad = args.copy()
    bad["inverse_mass"] = args["inverse_mass"][:-1]
    with pytest.raises(ValueError, match="vector shape"):
        coarse.try_projection(**bad)
    bad = args.copy()
    bad["initial"] = np.full_like(INITIAL, np.nan)
    with pytest.raises(ValueError, match="finite coarse physical input"):
        coarse.try_projection(**bad)
    off, ids, g, d, t = args["packed"]
    for offsets, vertices, error in ((off[:-1], ids, "offsets"), (off, -ids, "support")):
        bad = args.copy()
        bad["packed"] = (offsets, vertices, g, d, t)
        with pytest.raises(ValueError, match=error):
            coarse.try_projection(**bad)
    solve.assert_not_called()


def test_single_coarse_row_and_unrepresentable_start() -> None:
    from functools import partial

    # One row, one point, one free component. Only the optional
    # velocity correction exceeds the range of float64.
    ids = np.array([0, 1, 7, 7, 0])
    counts = np.array([[1, 1, 1, 0]])
    row = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1e308, 0.0, 0.0])
    solve = Mock(return_value=(True, np.ones(1), 1))
    project = partial(coarse._coordinator, counts=counts, retained=0, solve=solve, budget=2)
    empty = project(ids[:0], row[:0], counts=np.zeros_like(counts))
    assert isinstance(empty, tuple) and empty[0].size == empty[1] == 0
    with pytest.raises(ValueError, match="packet length"):
        project(ids, np.r_[row, 1.0])
    with pytest.raises(ValueError, match="metric authority"):
        project(np.array([0, 1, 8, 7, 0]), row)
    with pytest.raises(ValueError, match="CSR extent"):
        project(ids, row, csr_fill=Mock(return_value=2))
    pinned = row.copy()
    pinned[7] = 0
    assert project(ids, pinned) is None
    pinned[4] = -1.0
    zero = project(ids, pinned)
    assert isinstance(zero, tuple) and zero[1] == 0
    np.testing.assert_array_equal(zero[0], [0.0])
    solve.assert_not_called()
    warm = np.r_[row, 1e308, 0.0, 0.0]
    result = project(ids, warm, previous=True)
    assert isinstance(result, tuple) and result[1] == 1
    np.testing.assert_array_equal(result[0], [1.0])
    solve.assert_called_once()
    assert len(solve.call_args.args) == 8
    with pytest.raises(ValueError, match="paired proposal"):
        project(ids, np.r_[warm, 0.0], paired=True)
    solve.assert_called_once()
    tiny = row.copy()
    tiny[3] = np.finfo(float).tiny
    with np.errstate(over="ignore"):
        tiny[0] = 10.0
        with pytest.raises(FloatingPointError, match="whitened"):
            project(ids, tiny)
        tiny[0] = tiny[3]
        solve.return_value = (True, np.array([8.0]), 1)
        with pytest.raises(FloatingPointError, match="unscaled"):
            project(ids, tiny)


def test_warm_batch_fallback_keeps_components_together() -> None:
    args = projection()
    args["previous_velocity"] = (INITIAL + FINAL) / 2
    single = Mock(side_effect=AssertionError("warm batch split into separate solves"))
    batch = Mock(return_value=(True, (np.array([2.0, 1.0]), np.ones(1)), (3, 1)))
    service = CoarseProjectionService(single, single, workspace_bytes=64 * 1024**2)
    args["solve_coarse"] = service
    assert coarse.try_projection(**args) is coarse._COLD_REQUIRED
    service.batch = batch
    with patch.object(coarse.mmap, "PAGESIZE", 0):
        assert coarse.try_projection(**args) is coarse._COLD_REQUIRED
    batch.assert_not_called()
    # The fallback scan must recover both independent components.
    with patch.object(coarse.np, "take", side_effect=MemoryError) as grouping:
        answer = coarse.try_projection(**args)
    grouping.assert_called_once()
    batch.assert_called_once()
    assert isinstance(answer, tuple) and answer[2][0] and answer[3] == 4
    np.testing.assert_array_equal(answer[0], FINAL)
    np.testing.assert_array_equal(answer[1], DUAL)
    np.testing.assert_array_equal(args["initial"], INITIAL)
