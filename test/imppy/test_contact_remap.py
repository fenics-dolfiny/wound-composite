"""Renumber contact history by physical node and opposing face."""

from functools import partial
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from imppy.contact.kernels import ContactKernels, cpp_kernels, python_kernels
from imppy.contact.law import release_node_slip, transfer_pair_history
from imppy.contact.nts import DeletionContext, deletion_release, remap_role_histories
from imppy.contact.state import ContactState, ContactStepAccum, OnsetObservation, PairHistoryMap
from imppy.contact.surface import build_face_adjacency


def test_active_balance_never_raises_the_worker_peak() -> None:
    from imppy.contact.distributed import balance

    # Moving two active rows from worker 1 would overload worker 2.
    # Return its cold row first, then one tracker. Rank 0 stays empty.
    counts = np.array([[0, 0, 0], [0, 0, 4], [1, 3, 0]])
    packets = np.stack([balance.summary_packet((row, np.zeros((3, 3)))) for row in counts])
    summaries = balance.unpack_summaries(packets)
    moves = balance.transfer_quotas(summaries, active_first=True)
    assert moves == [(1, 2, 2, 2), (2, 1, 0, 1), (2, 1, 1, 1)]
    for donor, receiver, kind, count in moves:
        counts[donor, kind] -= count
        counts[receiver, kind] += count
    np.testing.assert_array_equal(counts.sum(axis=1), [0, 4, 4])
    assert not balance.transfer_quotas(
        [(row, np.zeros((3, 3))) for row in counts], active_first=True
    )
    with pytest.raises(ValueError, match="layout"):
        balance.unpack_summaries(packets[:, :-1])
    with pytest.raises(ValueError, match="summaries"):
        balance.transfer_quotas(summaries[1:])


def test_empty_query_rows_survive_compaction() -> None:
    from imppy.contact.spatial import CandidatePool, CandidateRows, owner_groups

    pool = CandidatePool.from_blocks(
        {2: [np.array([6, 8]), np.array([3])], 5: [], 8: [np.array([9])]}
    )
    nodes = np.array([1, 2, 5, 6, 8])
    rows = CandidateRows.compact(pool.nodes, pool.offsets, pool.faces, nodes)
    np.testing.assert_array_equal(rows.offsets, [0, 0, 3, 3, 3, 4])
    np.testing.assert_array_equal(rows.faces, [6, 8, 3, 9])
    for invalid in ([2, 5, 5], [2, 8, 5], [2, 5, 7]):
        with pytest.raises(ValueError, match="compact order"):
            CandidateRows.compact(np.array(invalid), pool.offsets, pool.faces, nodes)
    with pytest.raises(ValueError, match="connectivity"):
        owner_groups(pool.faces, np.array([4, 4]))
    with pytest.raises(RuntimeError, match="1 owner"):
        owner_groups(np.tile(pool.faces[:3], 2), np.array([3, 3]))


@pytest.mark.parametrize("native", [False, True])
def test_release_requires_loss_of_material_support(native: bool) -> None:
    # The unit tetrahedron occupies x + y + z <= 1 in the first octant.
    # A point inside its bounding box can still be outside the material.
    tet = np.vstack((np.zeros(3), np.eye(3)))
    adj = build_face_adjacency([], [], [[0, 1, 2, 3]], [0], tet)
    inside = np.vstack((tet, [0.125] * 3))
    outside = np.vstack((tet, [0.75] * 3))
    boundary = np.vstack((tet, [0.0, 0.25, 0.25]))

    if native:
        from importlib import import_module

        from imppy.contact.operator import _deletion_inputs
        from imppy.contact.record import _RELEASE_LANE_CODE

        cpp_kernels(1)
        probe = import_module("imppy.contact.cpp._contact_cpp").deletion_release_probe

    bodies = np.array([0, 0, 0, 0, 1], dtype=np.int64)
    parts = (None, "delayed", "undecided", "firm", "unevaluated")

    def check(
        previous: np.ndarray | None,
        expected: str,
        reason: str | None = None,
        *,
        live: bool = True,
        deleted: bool = False,
        lane: str = "overlap",
        face: int = 0,
        current: np.ndarray = outside,
    ) -> None:
        ids = np.array([0] if deleted else [], dtype=np.int64)
        if native:
            cells = _deletion_inputs(adj, ids, bodies)
            old = np.empty(0) if previous is None else previous
            result = probe(cells, [live], old, current, 4, _RELEASE_LANE_CODE[lane], face)
            assert result == (_RELEASE_LANE_CODE[expected], parts.index(reason))
        else:
            ctx = DeletionContext(adj, [live], ids, previous, current, bodies)
            assert deletion_release(ctx, 4, lane, face) == (expected, reason)

    check(None, "overlap", "unevaluated")
    check(np.vstack((tet, [np.nan] * 3)), "overlap", "unevaluated")
    check(outside, "overlap", "delayed")
    check(boundary, "overlap", "undecided")
    check(inside, "overlap", "firm")
    check(inside, "overlap", "firm", deleted=True)
    check(inside, "deletion", live=False, deleted=True)
    check(inside, "transfer_loaded", live=False, deleted=True, lane="transfer_loaded")
    check(inside, "deletion", live=False, deleted=True, lane="transfer_loaded", face=-1)
    check(outside, "transfer_loaded", lane="transfer_loaded", face=-1, current=boundary)


def _pair(state: ContactState, node: int, face: int) -> None:
    weights = np.full(4, 0.25)
    vertices = np.arange(2, 6, dtype=np.int64)
    state.gap_prev[node] = OnsetObservation(4, 0.125, face, weights, vertices)
    for channel, value in {
        "face": face,
        "w": weights,
        "verts": vertices,
        "Kn": 8.0,
        "g0": 0.0,
        "g": 0.5,
        "fn_prev": 4.0,
        "E": 1.0,
        "last_active": 5,
        "last_active_t": 0.5,
    }.items():
        state.engage[channel][node] = value
    state.normal_force_prev[node] = {node: np.array([0.0, 0.0, 4.0])}
    _stick(state, node, face, 0.25)


def _stick(state: ContactState, node: int, face: int, slip: float) -> None:
    key = node, face
    state.slip_history[key] = np.array([slip, 0.0, 0.0])
    state.slip_normal[key] = np.array([0.0, 0.0, 1.0])
    state.slip_frame[key] = (np.arange(2, 6, dtype=np.int64), np.eye(3))
    state.slip_stored_E[key] = 2 * slip**2
    state.ft_nodal_prev[key] = {node: np.array([-4 * slip, 0.0, 0.0])}


def _channels(state: ContactState) -> tuple[PairHistoryMap, ...]:
    return (
        state.slip_history,
        state.slip_normal,
        state.slip_frame,
        state.slip_stored_E,
        state.ft_nodal_prev,
    )


def test_native_deletion_rolls_back_both_springs() -> None:
    from imppy.contact.operator import apply_topology_change

    state = ContactState(kin_planes=[None])
    _pair(state, 0, 0)
    _stick(state, 1, 0, 0.5)  # Independent spring without a normal episode.
    totals = ContactStepAccum()
    events = dict(pairs_closed=0, keys_remapped=0)
    rows: list[tuple[float, ...]] = []
    remove = partial(
        apply_topology_change,
        cpp_kernels(1),
        state,
        np.array([-1]),
        [],
        np.zeros((6, 3)),
        6,
        totals,
        events,
        role=True,
        forward=False,
        reverse=False,
        record=rows,
        deleted_masters=True,
    )
    # The orphan is priced after the first pair has already been closed.
    for node, energy in ((0, 0.125), (1, 0.5)):
        state.slip_stored_E[node, 0] = -1.0
        with pytest.raises(ValueError, match="finite nonnegative stored energies"):
            remove()
        assert state.engage["E"][0] == 1 and 0 in state.normal_force_prev
        assert all(set(channel) == {(0, 0), (1, 0)} for channel in _channels(state))
        assert not rows and totals == ContactStepAccum() and events["pairs_closed"] == 0
        state.slip_stored_E[node, 0] = energy

    for _ in range(2):
        remove()
        assert len(rows) == events["pairs_closed"] == totals.sep_events == 1
        assert totals.deletion_E == totals.sep_E + totals.released_Et == 1.625
        assert not state.engage["face"] and not state.normal_force_prev
        assert all(not channel for channel in _channels(state))


def test_native_handoff_needs_certified_outside() -> None:
    from _contact_fixture import contact_parameters

    from imppy.contact.membership import INDETERMINATE, INSIDE, OUTSIDE

    state = ContactState(kin_planes=[None])
    _pair(state, 0, -1)
    sides = np.full(6, OUTSIDE, dtype=np.int32)
    request = dict(
        reverse=False,
        physical=False,
        body_side=sides,
        nodes=[],
        selected={},
        areas=np.zeros(6),
        neighbor_offsets=[0],
        neighbor_indices=[],
    )
    step = cpp_kernels(1).contact_step
    assert step is not None
    x = np.array(
        [[0.5, 0.5, -0.5], [0, 0, -1], [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float
    )
    du = np.zeros_like(x)
    params = contact_parameters(step=6, time=0.6, record=True)
    evaluate = partial(step, [request], state, params, x, np.zeros(18), du, np.ones(6))
    del state.engage["Kn"][0]
    with pytest.raises(ValueError, match="invalid body episode"):
        evaluate()
    state.engage["Kn"][0] = 8.0
    du[0, 0] = 0.125
    with pytest.raises(ValueError, match="zero-displacement"):
        evaluate()
    du.fill(0)
    for side, reason in ((INDETERMINATE, "unresolved"), (INSIDE, "lacks an admitted")):
        sides[0] = side
        with pytest.raises(RuntimeError, match=reason):
            evaluate()
        assert state.engage["E"][0] == 1 and state.slip_stored_E[0, -1] == 0.125

    sides[0] = OUTSIDE
    result = evaluate()
    assert result["_acc"].deletion_E == 1.125
    np.testing.assert_array_equal(
        result["_record"]["release"], [[6, 0, 0, -1, 2, 3, 4, 5, 0.5, 0, 4, 5, 0.5, 5]]
    )
    np.testing.assert_array_equal(result["_record"]["frelease"][0, :5], [6, 0, 0, 5, 0.5])
    assert not state.engage["face"] and all(not channel for channel in _channels(state))
    assert evaluate()["_acc"].deletion_E == 0


def _remap(state: ContactState, totals: ContactStepAccum, events: dict[str, int]) -> partial[int]:
    """Keep the same state and counters across steps."""
    return partial(remap_role_histories, state, acc=totals, kernels=python_kernels(), ev=events)


def test_swap_preserves_colliding_keys_and_other_role() -> None:
    state = ContactState(kin_planes=[None])
    _pair(state, 0, 0)
    _pair(state, 1, 1)
    _stick(state, 0, 1, 0.5)
    # Node 1 belongs to a different role with a distinct face index space.
    totals = ContactStepAccum()
    events = dict(pairs_closed=0, keys_remapped=0)
    swap = np.array([1, 0], dtype=np.int64)
    remap = _remap(state, totals, events)
    for first in (1, 0):
        assert remap(swap, np.zeros((6, 3)), step=6, nodes=[0]) == 0
        assert dict(state.engage["face"]) == {0: first, 1: 1}
        assert state.gap_prev[0].face == first and state.gap_prev[1].face == 1
        assert state.gap_prev[0].step == 4 and state.gap_prev[0].signed_gap == 0.125
        expected = {(0, first): 0.25, (0, 1 - first): 0.5, (1, 1): 0.25}
        for channel in _channels(state):
            assert set(channel) == expected.keys()
        for key, slip in expected.items():
            np.testing.assert_array_equal(state.slip_history[key], [slip, 0.0, 0.0])
            np.testing.assert_array_equal(state.ft_nodal_prev[key][key[0]], [-4 * slip, 0.0, 0.0])
            assert state.slip_stored_E[key] == 2 * slip**2
    assert events == dict(pairs_closed=0, keys_remapped=20)
    assert totals == ContactStepAccum()


@pytest.mark.parametrize("deleted_slave", [False, True])
def test_deleted_master_handoff_requires_live_node_and_fixed_endpoint(deleted_slave: bool) -> None:
    state = ContactState(kin_planes=[None])
    _pair(state, 0, 0)
    totals = ContactStepAccum()
    events = dict(pairs_closed=0, keys_remapped=0)
    mapping = np.array([-1], dtype=np.int64)
    motion = np.zeros((6, 3))
    rows: list[tuple[float, ...]] = []

    remap = partial(
        _remap(state, totals, events),
        mapping,
        motion,
        step=6,
        defer_body=True,
        deleted_masters=True,
        deleted_slaves=[0] if deleted_slave else [],
        record=rows,
    )
    motion[0, 2] = 0.125
    with pytest.raises(ValueError, match="zero-displacement"):
        remap()
    assert state.engage["face"][0] == 0 and 0 in state.gap_prev
    assert not rows and totals == ContactStepAccum()
    motion.fill(0.0)
    assert remap() == int(deleted_slave)
    assert not state.gap_prev
    if deleted_slave:
        assert len(rows) == 1 and rows[0][:4] == (6.0, 0.0, 0.0, 0.0)
        assert not state.engage["face"] and not state.normal_force_prev
        assert all(not channel for channel in _channels(state))
        assert totals.deletion_E == 1.125 and totals.sep_events == 1
        assert remap() == 0 and totals.deletion_E == 1.125
    else:
        # No deleted face may remain a search hint during the handoff.
        assert not rows and totals == ContactStepAccum()
        assert state.engage["face"][0] == -1
        assert state.engage["E"][0] == 1.0 and state.engage["Kn"][0] == 8.0
        assert all(set(channel) == {(0, -1)} for channel in _channels(state))
        assert state.slip_stored_E[0, -1] == 0.125


@pytest.mark.parametrize("route", ["reset", "handoff", "occupied"])
def test_spring_transfer_and_release(route: str) -> None:
    state = ContactState(kin_planes=[None])
    pending = route == "handoff"
    occupied = route == "occupied"
    # After a reset the strongest spring wins. An explicit handoff or
    # an occupied destination takes precedence over that energy ordering.
    source, other = (-1 if pending else 2), (4 if occupied else 3)
    _stick(state, 0, other, -0.5 if pending else -0.25)
    _stick(state, 0, source, 0.25 if pending else 0.5)
    _stick(state, 1, source, 0.75)
    survivor = other if occupied else source
    saved = [m[0, survivor] for m in _channels(state)]
    totals = ContactStepAccum()
    motion = np.zeros((6, 3))
    if not pending:
        motion[0, 0] = 0.125
    kernels = python_kernels()
    tracker = source if occupied else -1
    recovered = transfer_pair_history(
        state, 0, tracker, 4, totals, motion, kernels, body_transfer=pending, removal_event=pending
    )
    assert recovered == source
    for channel, value in zip(_channels(state), saved, strict=True):
        assert set(channel) == {(0, 4), (1, source)}
        np.testing.assert_equal(channel[0, 4], value)
    assert totals.released_Et == (0.5 if pending or occupied else 0.125)
    assert totals.deletion_E == (0.5 if pending else 0.0)

    # K_t = 4. Two springs store 5/8 J. Motion gives signed half-work
    # +1/8 and -1/16 J. A removal event has zero displacement.
    for _ in range(2):
        release_node_slip(state, 0, totals, motion, kernels, removal_event=pending)
        assert all(set(channel) == {(1, source)} for channel in _channels(state))
        assert totals.released_Et == 0.625
        assert totals.deletion_E == (0.625 if pending else 0.0)
        assert totals.weight_remark_t == totals.weight_remark == (0.0 if pending else 0.0625)
        gross = 0.0 if pending else 0.1875
        assert totals.weight_gross_t == totals.weight_gross == totals.trunc_abs == gross


def test_failed_release_preserves_the_spring() -> None:
    state = ContactState(kin_planes=[None])
    _stick(state, 0, -1, 0.25)
    totals = ContactStepAccum()
    motion = np.zeros((6, 3))
    kernels = python_kernels()
    # Face -1 cannot transfer until a body handoff is pending.
    transfer = partial(transfer_pair_history, state, 0, -1, 2, totals, motion, kernels)
    transfer()
    assert set(state.slip_history) == {(0, -1)}
    transfer(body_transfer=True)
    with pytest.raises(RuntimeError, match="handoff"):
        transfer(body_transfer=True)
    state.slip_stored_E[0, 2] = np.nan
    with pytest.raises(ValueError, match="invalid removed tangential storage"):
        release_node_slip(state, 0, totals, motion, kernels, removal_event=True)
    assert all(set(channel) == {(0, 2)} for channel in _channels(state))
    assert totals == ContactStepAccum()


@pytest.mark.parametrize("removed", [False, True])
def test_dormant_stick_release_is_charged_once(removed: bool) -> None:
    state = ContactState(kin_planes=[None])
    _stick(state, 0, 0, 0.25)
    totals = ContactStepAccum()
    events = dict(pairs_closed=0, keys_remapped=0)
    remap = _remap(state, totals, events)
    for step in (6, 7):
        remap(np.array([-1], dtype=np.int64), np.zeros((6, 3)), step=step, deleted_masters=removed)
        assert all(not channel for channel in _channels(state))
        assert totals.released_Et == 0.125 and totals.sep_events == 0
        assert totals.deletion_E == (0.125 if removed else 0.0)


@pytest.mark.parametrize("invalid", [-1.0, np.nan, np.inf])
def test_invalid_stick_energy_refuses_deletion(invalid: float) -> None:
    state = ContactState(kin_planes=[None])
    _stick(state, 0, 0, 0.25)
    state.slip_stored_E[0, 0] = invalid
    remap = _remap(state, ContactStepAccum(), dict(pairs_closed=0, keys_remapped=0))
    with pytest.raises(ValueError, match="finite nonnegative stored energies"):
        remap(np.array([-1], dtype=np.int64), np.zeros((6, 3)), step=6, deleted_masters=True)


def test_record_topology_and_cached_force(tmp_path: Path) -> None:
    from imppy.contact.record import FW_CAPTURED, FW_FACE_SWITCH, NODE_FIELDS, WIDTH, ContactRecord

    sink = ContactRecord(str(tmp_path), 0)
    local = {kind: np.zeros((0, WIDTH[kind])) for kind in ("reject", "admit", "release")}
    local["pair"] = np.array([[2, 0, 0, 1, 1, 2, 3, -1, 0, 1, 2, 3, 0.5, 1]], dtype=float)
    local["fselect"] = np.zeros((1, WIDTH["fselect"]))
    local["fselect"][0, :4] = [2, 0, 0, FW_FACE_SWITCH]
    rows = sink.translate(local, nodes=[8, 7, 4, 5], faces=[10, 11])
    pair, cell = rows["pair"], (4, 5, 7, 9)
    np.testing.assert_array_equal(pair[0, 1:8], [8, 0, 11, 7, 4, 5, -1])
    assert not np.shares_memory(pair, local["pair"])
    with pytest.raises(ValueError, match="zero duration"):
        sink.consume(2, 1.0, 0.5, rows, phase="topology_motion")
    with pytest.raises(ValueError, match="not been recorded"):
        sink.accumulate_endpoint_force(0.5, pair)
    sink.fw_quota["face_switch"] = 1
    sink.consume(2, 1.0, 0.0, rows, cell_keys=[cell], phase="topology_event")
    for dt in (-1.0, np.nan):
        with pytest.raises(ValueError, match="duration"):
            sink.accumulate_endpoint_force(dt, pair)
    with pytest.raises(ValueError, match="keys"):
        sink.accumulate_endpoint_force(0.5, pair, cell_keys=[])
    with pytest.raises(ValueError, match="owner cell"):
        sink.accumulate_endpoint_force(0.5, pair, cell_keys=[(99,)])
    sink.accumulate_endpoint_force(0.5, pair, cell_keys=[cell])
    sink.deletions(1.0, 2, [cell], np.array([3]))
    report = sink.arrays()
    fields = dict(zip(NODE_FIELDS, report["node_acc"][0], strict=True))
    assert fields["enforced_n"] == 1 and fields["traction_max"] == 6
    assert fields["impulse_n"] == 1.5 and fields["impulse_t"] == 0.5
    assert report["node_traction_hist"].sum() == report["cell_acc"][0, 2] == 1.5
    np.testing.assert_array_equal(report["deletion"][0], [1, 2, 4, 3, *cell, -1, -1, -1, -1])

    # The explicit capture survives exhaustion of the face-switch quota.
    rows["fselect"][0, 3] = FW_FACE_SWITCH | FW_CAPTURED
    sink.consume(2, 1.0, 0.0, rows)
    saved = sink.arrays()
    np.testing.assert_array_equal(saved["fselect_kept_by"], [0, 1])
    np.testing.assert_array_equal(saved["fselect_join"], [1, 1])
    assert sink.fw_overflow["face_switch"] == sink.fw_dropped["face_switch"] == 1


def test_nodal_contact_fields_are_replaced() -> None:
    from imppy.contact.record import fill_nodal_visualization
    from imppy.fem.fields import ArrayField

    pen, mask, reaction = (ArrayField(np.full(n, np.nan)) for n in (5, 5, 15))
    forward = [
        (0, 0, 0.5, np.ones(3), [1, 2], np.array([1.0, 0.0]), 1.0, np.array([1.0, 2.0, 3.0]))
    ]
    reverse = [(0, 0, 0.25, np.array([0.0, -3.0, 1.0])), (4, 0, 0.125, np.ones(3))]
    fill_nodal_visualization(pen, mask, reaction, forward, reverse, [[1, 3]], stride=5)
    np.testing.assert_array_equal(mask.vec.NumPy(), [1, 1, 0, 1, 1])
    np.testing.assert_array_equal(pen.vec.NumPy(), [0.5, 0, 0, 0, 0.125])
    xyz = reaction.vec.NumPy().reshape(3, 5)
    np.testing.assert_array_equal(xyz[:, 0], [1, -1, 4])
    np.testing.assert_array_equal(xyz.sum(axis=1), [2, 0, 5])
    fill_nodal_visualization(pen, mask, reaction, [], [], [], stride=5)
    assert not any(field.vec.NumPy().any() for field in (pen, mask, reaction))


def test_spatial_index_inclusive_queries(contact_ops: ContactKernels) -> None:
    # More than two leaves, permuted box IDs, shared endpoints and
    # zero-width boxes along one axis. Compare with an exhaustive scan.
    lower = np.zeros((47, 3))
    lower[:, 0] = (13 * np.arange(len(lower))) % 47
    upper = lower + np.array([3, 0, 1])
    points = np.array([[10.0, 0, 1], [41.5, 0, 0], [30, 1, 0], [-1, 0, 0], [0, 0, 0]])
    rows = [np.flatnonzero(((lower <= q) & (q <= upper)).all(axis=1)) for q in points]
    index = contact_ops.aabb_index(lower, upper)
    offsets, ids = index.query(points)
    np.testing.assert_array_equal(offsets, np.cumsum([0, *map(len, rows)]))
    np.testing.assert_array_equal(ids, np.concatenate(rows))
    empty = contact_ops.aabb_index(lower[:0], upper[:0])
    np.testing.assert_array_equal(empty.query(points)[0], np.zeros(len(points) + 1))
    with pytest.raises(ValueError):
        contact_ops.aabb_index(upper, lower)
    with pytest.raises(FloatingPointError, match="non-finite contact query"):
        index.query(np.full((1, 3), np.nan))


def test_history_faces_do_not_expand_candidate_rows(contact_ops: ContactKernels) -> None:
    faces = np.array([82, 45, 99, 60], np.int64)
    support, ids = contact_ops.pack_candidate_reply(np.array([2, 0, 2, 2]), np.array([1]), faces)
    np.testing.assert_array_equal(support, [0, 1, 2])
    np.testing.assert_array_equal(ids, [99, 82, 99, 99])
    offsets = np.array([0, 3, 3, 4], np.int64)
    compact, rows = contact_ops.remap_candidates(offsets, ids, faces)
    np.testing.assert_array_equal(compact, [0, 2, 2, 3])
    np.testing.assert_array_equal(rows, [0, 2, 2])
    for starts, table in (
        ([0, 3, 2, 4], faces),
        (offsets, faces[:2]),
        (offsets, np.zeros_like(faces)),
    ):
        with pytest.raises(ValueError):
            contact_ops.remap_candidates(np.asarray(starts), ids, table)
    with pytest.raises(ValueError, match="history row out of range"):
        contact_ops.pack_candidate_reply(np.array([1]), np.array([-1]), faces)


def test_current_face_geometry_uses_last_reply() -> None:
    from imppy.contact.spatial import FaceGeometryBatch

    empty = FaceGeometryBatch.from_blocks([]).feature_rows([], required=True)
    assert empty is not None and empty.shape == (0, 4, 16)
    xyz = np.eye(3)
    block = (np.array([9, 3, 9]), xyz, -xyz, np.array([2.0, 4.0, 8.0]), np.zeros(3, bool))
    plain = FaceGeometryBatch.from_blocks([block])
    assert plain[9][2] == 8 and plain.feature_rows([9]) is None
    with pytest.raises(ValueError, match="missing owner"):
        plain.feature_rows([3], required=True)
    with pytest.raises(ValueError, match="no current geometry"):
        plain.take([4])
    enhanced = (*block, np.arange(192.0).reshape(3, 4, 16))
    with pytest.raises(ValueError, match="mixed"):
        FaceGeometryBatch.from_blocks([block, enhanced])
    batch = FaceGeometryBatch.from_blocks([enhanced])
    np.testing.assert_array_equal(batch.take([9, 3])[0], xyz[[2, 1]])
    np.testing.assert_array_equal(batch.feature_rows([3, 9]), enhanced[-1][[1, 2]])


def test_reversed_edge_interpolates_same_normal() -> None:
    from imppy.contact.features import feature_normal, reorder_feature_fields

    loop = [4, 7, 2, 1]
    fields = np.arange(64, dtype=float).reshape(4, 16)
    fields[:, 15] = 2
    fields[0, 3:15] = [1, 0, 0, 0, 1, 0] * 2
    target = loop[::-1]
    reverse = reorder_feature_fields(loop, target, fields)
    np.testing.assert_array_equal(reverse[:, :3], fields[::-1, :3])
    normal = feature_normal(reverse, [0.0, 0.0, 0.25, 0.75])
    assert normal is not None
    np.testing.assert_allclose(normal, np.array([3, 1, 0]) / np.sqrt(10))
    np.testing.assert_array_equal(reorder_feature_fields(target, loop, reverse), fields)
    rotated = loop[1:] + loop[:1]
    np.testing.assert_array_equal(
        reorder_feature_fields(loop, rotated, fields), np.roll(fields, -1, axis=0)
    )
    with pytest.raises(ValueError, match="cyclic"):
        reorder_feature_fields(loop, [4, 2, 7, 1], fields)
    with pytest.raises(ValueError, match="mismatch"):
        reorder_feature_fields(loop, loop[:-1], fields)


def test_reverse_search_retains_ties_and_previous_support(contact_ops: ContactKernels) -> None:
    from imppy.contact.reverse import conservative_candidates

    # Faces 0 and 1 tie. Face 2 extends to the point despite its
    # distant centre. Face 3 is held by history, and 4 can be pruned.
    centers = np.zeros((5, 3))
    centers[:, 0] = [1, -1, 4, 8, -8]
    half = np.zeros_like(centers)
    half[:, 1:] = 0.125
    half[2, 0] = 4
    normals = np.tile([0.0, 0.0, 1.0], (5, 1))
    order = np.array([17, 11, 45, 33, 22], dtype=np.int64)
    select = partial(
        conservative_candidates,
        np.zeros((2, 3)),
        centers,
        normals,
        order,
        centers - half,
        centers + half,
        entries=[None, normals[0]],
        previous=[33, -1],
        centroid_selector=contact_ops.centroid_candidates,
    )
    bounded, held = select(1)
    np.testing.assert_array_equal(bounded, [1, 0, 3, 2])
    np.testing.assert_array_equal(held, np.argsort(order))
    np.testing.assert_array_equal(select(0), [held, held])


def test_native_pair_updates_are_atomic(native_contact: ModuleType) -> None:
    state = ContactState(kin_planes=[None])
    _pair(state, 0, 3)
    coords = np.arange(18.0).reshape(6, 3)
    state.prev_coords[0] = coords
    store = native_contact.NativeHistoryStore(state, OnsetObservation)
    generation = store.generation
    for changes, reason in (
        (dict(prev_coords=-coords, prev_damp_force=np.ones(17)), "endpoint layout"),
        (dict(slip_stored_E={}, slip_frame={(0, 3): ([2, 3], np.eye(3))}), "material frame"),
        (
            dict(
                slip_stored_E={},
                last_master_face=np.zeros(6, int),
                last_master_xieta=np.zeros((5, 2)),
            ),
            "tracker shapes",
        ),
    ):
        with pytest.raises(ValueError, match=reason):
            store.update_channels(changes)
    for target, reason in ((0, "injective"), (6, "out of range")):
        with pytest.raises(ValueError, match=reason):
            store.remap({0: 0, 1: target}, {3: 2}, 6)
    assert store.generation == generation
    np.testing.assert_array_equal(store.channel("prev_coords"), coords)
    assert store.channel("slip_stored_E") == {(0, 3): 0.125}
    # A complete retry must carry the spring and its original face weights.
    store.remap({i: 5 - i for i in range(6)}, {3: 2}, 6)
    assert store.channel("slip_stored_E") == {(5, 2): 0.125}
    obs = store.channel("gap_prev")[5]
    assert (obs.step, obs.face, obs.signed_gap) == (4, 2, 0.125)
    np.testing.assert_array_equal(obs.vertices, [3, 2, 1, 0])
    np.testing.assert_array_equal(obs.weights, 0.25)


@pytest.mark.parametrize("native", [False, True])
def test_dense_history_relabel_preserves_damping(native: bool) -> None:
    from importlib import import_module

    from imppy.contact.state import history_support, native_history, remap_contact_state

    state = ContactState(kin_planes=[None])
    _pair(state, 0, 3)
    # Node 1 has damping history but carries no spring.
    force = np.zeros((3, 6))
    force[:, 1] = [1.0, 2.0, 3.0]
    state.prev_damp_force[0] = force.ravel()
    if native:
        cpp_kernels()
        native_history(state, import_module("imppy.contact.cpp._contact_cpp"))
    faces = {3: 5}
    nodes = {i: 6 - i for i in range(6)}
    with pytest.raises(ValueError, match="node count"):
        history_support(state, 5)
    for invalid in ({**nodes, 1: 6}, {**nodes, 1: -1}, {**nodes, 1: 7}):
        with pytest.raises(ValueError):
            remap_contact_state(state, invalid, faces, 7, None)
    with pytest.raises(ValueError, match="previous coordinates"):
        remap_contact_state(state, nodes, faces, 7, np.zeros((6, 3)))
    assert history_support(state, 6) == ({3}, set(range(6)))
    coords = np.arange(21, dtype=float).reshape(7, 3)
    remap_contact_state(state, nodes, faces, 7, coords)
    assert history_support(state, 7) == ({5}, set(range(1, 7)))
    assert state.engage["face"][6] == 5 and state.slip_stored_E[6, 5] == 0.125
    np.testing.assert_array_equal(
        state.prev_damp_force[0].reshape(3, 7), np.pad(force[:, ::-1], ((0, 0), (1, 0)))
    )


def test_tangential_load_survives_normal_unloading() -> None:
    from imppy.contact.state import history_support, nodal_episode_loaded, remap_contact_state

    state = ContactState(kin_planes=[None])
    _pair(state, 0, 3)
    state.engage["E"][0] = state.engage["fn_prev"][0] = 0.0
    state.normal_force_prev.clear()
    assert nodal_episode_loaded(state, 0)
    # Squared energy can underflow while the spring still carries force.
    _stick(state, 0, 3, 2.0**-600)
    assert state.slip_stored_E[0, 3] == 0 and nodal_episode_loaded(state, 0)
    _stick(state, 0, 3, 0.0)
    assert not nodal_episode_loaded(state, 0)

    nodes = {i: i for i in range(6)}
    for channel, invalid, message in (
        (state.prev_damp_force, np.zeros(5), "component-major"),
        (state.last_master_face, np.zeros(6, dtype=np.int32), "tracker shapes"),
    ):
        channel[0] = invalid
        with pytest.raises(ValueError, match=message):
            remap_contact_state(state, nodes, {3: 4}, 6, None)
        assert state.engage["face"][0] == 3
        channel[0] = None
    state.slip_stored_E[0, -1] = 1.0
    with pytest.raises(ValueError, match="handoff"):
        history_support(state)


def test_release_cause_and_forward_counts(tmp_path: Path) -> None:
    from imppy.contact.record import WIDTH, ContactRecord

    sink = ContactRecord(str(tmp_path), 0)
    rows = {
        kind: np.zeros((int(kind not in ("pair", "admit")), WIDTH[kind]))
        for kind in ("pair", "admit", "reject", "release", "frelease", "fcensus")
    }
    rows["reject"][0, :4] = [1, 8, 0, 7]
    rows["release"][0, :2] = [1, 8]
    rows["frelease"][0, :2] = [1, 8]
    sink.consume(1, 1.0, 1.0, sink.translate(rows))
    assert sink.release_cause[0][0, 2] == 7
    summary = sink.forward_witness()
    assert summary["census_rows"] == summary["frelease_rows"] == 1
    assert summary["frelease_key_mismatches"] == 0

    # Erosion is recorded only once. Do not assign a stale cause to
    # a later release. Mismatched release identities must be visible.
    for row in rows.values():
        row[:, 0] = 2.0
    rows["frelease"][0, 1] = 9
    sink.consume(2, 2.0, 1.0, sink.translate(rows))
    assert sink.release_cause[1][0, 2] == -1
    assert sink.forward_witness()["frelease_key_mismatches"] == 2


def test_compact_entry_normals_follow_current_coordinates() -> None:
    from imppy.contact.distributed.entries import (
        CompactEntryGeometry,
        EntryFace,
        SlaveEntries,
        validate_entry_metadata,
    )

    points = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    vertices = (17, 2, 8)
    hosts = (0, 1, 1)
    normal = (0.0, 0.0, 1.0)
    entries = SlaveEntries(
        {17: [(0.5, normal), (0.5, normal), (0.0, None)]},
        {17: [EntryFace(vertices, hosts, points, sign) for sign in (1, -1)] + [None]},
    )
    with pytest.raises(ValueError, match="ownership"):
        validate_entry_metadata(entries, {**entries.metadata, 17: (1, points[0])})
    compact = CompactEntryGeometry.build(entries, {17: 1, 2: 2, 8: 0})
    assert len(compact.loops) == 1
    xyz = np.array(points)[[2, 0, 1]]
    before = compact.current_normals(xyz)
    xyz[0, :] = normal
    np.testing.assert_array_equal(compact.current_normals(xyz), [[0, -1, 0], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(before, [[0, 0, 1], [0, 0, -1], [0, 0, 0]])


def test_peer_entry_requires_one_complete_face() -> None:
    from imppy.contact.distributed.entries import EntryFace, pack_entry, unpack_entries

    face = EntryFace((2, 3, 7), (0, 1, 1), tuple(map(tuple, np.eye(3))))
    ids: list[tuple[int, ...]] = []
    values: list[tuple[float, ...]] = []
    normal = (0.0, 0.0, 1.0)
    pack_entry(ids, values, 2, 1, 0.5, normal, face)
    pack_entry(ids, values, 2, 0, 0.0, None, None)
    labels = np.array(ids, dtype=np.int64)
    data = np.array(values)
    result = unpack_entries(labels[::-1], data[::-1])
    assert result[2] == [(0, 0.0, 0.0, 0.0, None, None), (1, 0.0, 0.0, 0.5, normal, face)]
    for rows, reason in (
        ([1, 2, 3], "no header"),
        ([0, 0], "duplicate"),
        ([0, 1, 1], "vertex slot"),
        ([0, 1, 3], "incomplete"),
    ):
        with pytest.raises(ValueError, match=reason):
            unpack_entries(labels[rows], data[rows])
    with pytest.raises(ValueError, match="length mismatch"):
        unpack_entries(labels, data[:-1])
    for sign, reason in ((0, "unoriented"), (-1, "incomplete")):
        labels[0, -1] = sign
        with pytest.raises(ValueError, match=reason):
            unpack_entries(labels, data)


def test_query_packets_keep_integer_identities() -> None:
    from imppy.contact.distributed.transport import ForwardQueryPackets, TopologyQueryPackets

    ids = np.array([2**53 + 1, 2**63 - 1], dtype=np.int64)
    x = np.arange(6, dtype=np.float64).reshape(2, 3)
    query = ids, x, ids[::-1]
    packet = TopologyQueryPackets.encode((*query, (42, ids)))
    nodes, points, history, (generation, known) = TopologyQueryPackets.decode(packet)
    assert generation == 42
    for actual, expected in zip((nodes, points, history, known), (*query, ids), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    for codec, raw in (
        (ForwardQueryPackets, ForwardQueryPackets.encode(query)),
        (TopologyQueryPackets, packet),
    ):
        with pytest.raises(ValueError, match="byte vector"):
            codec.decode(raw[::2])
        with pytest.raises(ValueError, match="header or length"):
            codec.decode(raw[:-1])
    with pytest.raises(ValueError, match="array shape"):
        ForwardQueryPackets.encode((ids, x.T, ids))
    with pytest.raises(ValueError, match="signed-64"):
        ForwardQueryPackets.encode((ids, x, [2**63]))
    with pytest.raises(ValueError, match="inventory"):
        TopologyQueryPackets.encode((*query, (-1, ids)))
    packet[-8:] = 255
    with pytest.raises(ValueError, match="face identity"):
        TopologyQueryPackets.decode(packet)


def test_migration_distinguishes_signed_zero_and_layout() -> None:
    from imppy.contact.distributed.solver import _same_bits

    history = np.array([np.float32(-0.0), "shared"], dtype=object)
    assert _same_bits(history, history.copy())
    assert not _same_bits(history, history[None])
    assert not _same_bits(history, history[:1])
    assert not _same_bits(history, np.array([np.float32(0.0), "shared"], dtype=object))
    assert not _same_bits(np.ones(1), np.ones(1, dtype=np.float32))
