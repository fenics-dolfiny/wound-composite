"""Rank-local timings for material-removal transactions.

The public debug.event_timers=N option allocates fixed-capacity arrays on
each rank. The agreed removal decision in
CellTransactions.commit_constitutive_step starts an event with the same
index on every rank. Each event records its step, kind and outcome,
phase-end timestamps, local work and trailing collective agreement time.
Counters describe deletion, exposed/removed faces, surface reordering, task
routing and generation-2 garbage collections. Contact metrics record
cumulative-counter differences around the begin and finish evaluations.

Only the first N events are retained; dropped counts later events.
Aggregate counts and timings also cover transaction scopes without removal.
Scopes closed before their decision increment undecided. These are
transaction counts, not accepted-step or deleted-cell counts. Outcomes
distinguish committed, rolled back, failed and still-open events.

Timing arrays are allocated once. Labels are registered on first use up to
LABEL_CAPACITY, then mapped to 'other'; hooks can create Python
temporaries. Collective call order keeps event indices and phase labels
rank-uniform. Archive metadata names their axes, allowing records to be
joined by label. Scopes can overlap and do not partition the whole loop
time.

Hooks return when ACTIVE is None, the default. collective_phase reads no
clock while recording is false (between transactions or in dropped events).
This module changes no solver value and performs no communication.
Timestamps use monotonic perf_counter_ns nanoseconds, without synchronized
origins across nodes. write() publishes event_timers_rank<RRR>.npz beside
the monitor at finalization; contact time metrics in the archive use
seconds.
"""

from __future__ import annotations

import gc
import json
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TypedDict

    from imppy.contact.distributed.solver import DistributedContact, DistributedContactStats

    class _TimingArchive(TypedDict):
        metadata: npt.NDArray[np.str_]
        event_headers: npt.NDArray[np.int64]
        phase_end_times_ns: npt.NDArray[np.int64]
        phase_timings: npt.NDArray[np.int64]
        event_counters: npt.NDArray[np.int64]
        contact_metrics: npt.NDArray[np.float64]
        nonremoval_phase_timings: npt.NDArray[np.int64]
        hook_calls: npt.NDArray[np.int64]


# Phase-end timestamps in transaction order. An unreached slot remains
# zero.
PHASE_END_NAMES = (
    "decision",
    "snapshot",
    "material commit",
    "begin evaluate",
    "begin capture",
    "begin pair work",
    "begin",
    "energy transfers",
    "removed energy calculation",
    "counts",
    "relump",
    "refresh handoff",
    "refresh engine",
    "refresh contact accounting",
    "refresh",
    "finish evaluate",
    "finish work",
    "finish",
    "prepass",
    "counters",
    "deletion set",
    "energy snapshot",
    "close",
)
# Rank-uniform (replicated) causes, then rank-local ones (local_deleted,
# task_rows_routed, slaves_held, migrated_away, gen2_passes).
EVENT_COUNTER_NAMES = (
    "n_deleted",
    "n_collapsed",
    "n_geometric",
    "n_fold",
    "n_collapsed_bullet",
    "material_hg_damage_deleted_cell_count",
    "plate_removed",
    "plate_exposed",
    "bullet_removed",
    "bullet_exposed",
    "reorder_flip",
    "task_routes_full",
    "task_routes_patched",
    "task_rows_routed",
    "local_deleted",
    "slaves_held",
    "migrated_away",
    "gen2_passes",
)
STAT_FIELDS = (
    "wrapper_marshal_seconds",
    "wrapper_publish_seconds",
    "staging_seconds",
    "search_seconds",
    "law_seconds",
    "exchange_seconds",
    "mpi_seconds",
    "phase_work_seconds",
    "reply_seconds",
    "reply_consume_seconds",
    "boundary_view_seconds",
    "boundary_export_seconds",
)
CONTACT_METRIC_NAMES = tuple(
    f"{which}.{name}" for which in ("begin", "finish") for name in STAT_FIELDS
)
ROUTE_FIELDS = ("task_routes_full", "task_routes_patched", "task_rows_routed")
LABEL_CAPACITY = 96
OTHER = LABEL_CAPACITY  # the last phase slot
EVENT_HEADER_FIELDS = ("step", "outcome", "kind", "start_time_ns")
# OPEN: the transaction raised past its own handlers (a publication
# failure, which the driver does not survive)
OUTCOME_OPEN, OUTCOME_COMMIT, OUTCOME_ROLLBACK, OUTCOME_FAILED = -1, 0, 1, 2
KIND_DELETION = 0
IDLE, PENDING, EVENT, ORDINARY = 0, 1, 2, 3
HOOKS = ("phase", "mark", "cause", "stat", "scope")

_MARK = {name: i for i, name in enumerate(PHASE_END_NAMES)}
_CAUSE = {name: i for i, name in enumerate(EVENT_COUNTER_NAMES)}
_STAT = {name: i for i, name in enumerate(CONTACT_METRIC_NAMES)}
_ROUTE = tuple(_CAUSE[name] for name in ROUTE_FIELDS)

ACTIVE = None  # the rank's EventTimers, or None (off)


def install(timers: EventTimers | None) -> None:
    """Select the hook sites' timing arrays; None switches timing off."""
    global ACTIVE
    ACTIVE = timers


def _gen2() -> int:
    return int(gc.get_stats()[2]["collections"])


def _reorder_count(engine: DistributedContact) -> int:
    surface = getattr(engine, "surface", None)
    return sum(1 for flag in getattr(surface, "reordered", ()) if flag)


class EventTimers:
    """One rank's preallocated timing arrays, at most `capacity` events."""

    __slots__ = (
        "_gen2_open",
        "_index",
        "_reorder_before",
        "_route_before",
        "_stat_before",
        "_t_start",
        "capacity",
        "contact_metrics",
        "dropped",
        "event_counters",
        "event_headers",
        "events",
        "hooks",
        "k",
        "nonremoval_elapsed_ns",
        "nonremoval_phase_timings",
        "nonremoval_step_count",
        "pending",
        "phase_end_times_ns",
        "phase_timing_labels",
        "phase_timings",
        "rank",
        "recording",
        "state",
        "undecided",
    )

    def __init__(self, capacity: int, *, rank: int = 0) -> None:
        if type(capacity) is bool or not isinstance(capacity, (int, np.integer)) or capacity < 1:
            raise ValueError(f"event timer capacity must be an integer >= 1, got {capacity!r}")
        n, p = int(capacity), LABEL_CAPACITY + 1
        self.capacity, self.rank = n, int(rank)
        self.event_headers = np.zeros((n, len(EVENT_HEADER_FIELDS)), np.int64)
        self.phase_end_times_ns = np.zeros((n, len(PHASE_END_NAMES)), np.int64)
        self.phase_timings = np.zeros((n, p, 3), np.int64)
        self.event_counters = np.zeros((n, len(EVENT_COUNTER_NAMES)), np.int64)
        self.contact_metrics = np.zeros((n, len(CONTACT_METRIC_NAMES)), np.float64)
        self.pending = np.zeros((p, 3), np.int64)
        self.nonremoval_phase_timings = np.zeros((p, 3), np.int64)
        self.nonremoval_step_count = 0
        self.nonremoval_elapsed_ns = 0
        self.undecided = 0  # scopes closed before their decision (a failed decision phase)
        self.hooks = np.zeros(len(HOOKS), np.int64)
        self.state, self.recording, self.k, self.events, self.dropped = IDLE, False, -1, 0, 0
        self.phase_timing_labels: list[
            str
        ] = []  # first-seen phase labels (bounded by LABEL_CAPACITY)
        self._index: dict[str, int] = {}
        self._t_start = 0
        self._gen2_open = 0
        self._stat_before = np.zeros(len(STAT_FIELDS), np.float64)
        self._route_before = np.zeros(len(ROUTE_FIELDS), np.int64)
        self._reorder_before = 0

    # ---------------------------------- scopes (imppy/fem/transactions.py)
    def begin_step(self, step: int) -> None:
        """Begin a step: phase timings stay pending until the decision."""
        self.hooks[4] += 1
        self.pending[:] = 0
        self.state, self.recording, self.k = PENDING, True, -1
        self._t_start = time.perf_counter_ns()

    def decide(self, in_flight: bool, step: int, kind: int = KIND_DELETION) -> None:
        """Record the agreed decision: an event or a nonremoval commit."""
        self.hooks[4] += 1
        now = time.perf_counter_ns()
        if in_flight:
            self.state = EVENT
            if self.events < self.capacity:
                k = self.k = self.events
                self.events += 1
                self.event_headers[k] = (step, OUTCOME_OPEN, kind, self._t_start)
                self.phase_timings[k] = self.pending
                self.phase_end_times_ns[k, 0] = now
                self._gen2_open = _gen2()
            else:
                self.k = -1
                self.dropped += 1
                self.recording = False
        else:
            self.state = ORDINARY
            self.k = -1
            self.nonremoval_phase_timings += self.pending

    def close(self, outcome: int) -> None:
        """Record the 'close' mark and outcome, or the nonremoval time."""
        self.hooks[4] += 1
        now = time.perf_counter_ns()
        if self.state == EVENT and self.k >= 0:
            k = self.k
            self.phase_end_times_ns[k, _MARK["close"]] = now
            self.event_headers[k, 1] = outcome
            self.event_counters[k, _CAUSE["gen2_passes"]] = _gen2() - self._gen2_open
        elif self.state == ORDINARY:
            self.nonremoval_step_count += 1
            self.nonremoval_elapsed_ns += now - self._t_start
        elif self.state == PENDING:
            self.undecided += 1
        self.state, self.recording, self.k = IDLE, False, -1

    # ----------------------------------------------------- inside an event
    def mark(self, name: str) -> None:
        if self.state == EVENT and self.k >= 0:
            self.hooks[1] += 1
            self.phase_end_times_ns[self.k, _MARK[name]] = time.perf_counter_ns()

    def cause(self, name: str, value: int) -> None:
        if self.state == EVENT and self.k >= 0:
            self.hooks[2] += 1
            self.event_counters[self.k, _CAUSE[name]] = int(value)

    def surface_info(self, info: dict[str, tuple[int, ...]]) -> None:
        """Add the refresh's per-body removed and exposed face counts."""
        if self.state == EVENT and self.k >= 0 and info:
            self.hooks[2] += 1
            for body in ("plate", "bullet"):
                row = info.get(body)
                if row is not None:
                    self.event_counters[self.k, _CAUSE[body + "_removed"]] += int(row[0])
                    self.event_counters[self.k, _CAUSE[body + "_exposed"]] += int(row[1])

    def stats_open(self, engine_stats: DistributedContactStats | None) -> None:
        """Read the engine's cumulative statistics before an evaluation."""
        if self.state == EVENT and self.k >= 0 and engine_stats is not None:
            self.hooks[3] += 1
            for i, name in enumerate(STAT_FIELDS):
                self._stat_before[i] = float(getattr(engine_stats, name, 0.0) or 0.0)

    def stats_close(self, engine_stats: DistributedContactStats | None, which: str) -> None:
        """Add the deltas to the event's 'begin.*' or 'finish.*' slots."""
        if self.state == EVENT and self.k >= 0 and engine_stats is not None:
            self.hooks[3] += 1
            base = _STAT[f"{which}.{STAT_FIELDS[0]}"]
            for i, name in enumerate(STAT_FIELDS):
                self.contact_metrics[self.k, base + i] += (
                    float(getattr(engine_stats, name, 0.0) or 0.0) - self._stat_before[i]
                )

    def refresh_open(self, engine: DistributedContact) -> None:
        """Read the route counters and reorder flags before the refresh."""
        if self.state == EVENT and self.k >= 0 and engine is not None:
            self.hooks[3] += 1
            contact_metrics = getattr(engine, "stats", None)
            for i, name in enumerate(ROUTE_FIELDS):
                self._route_before[i] = int(getattr(contact_metrics, name, 0) or 0)
            self._reorder_before = _reorder_count(engine)

    def refresh_close(self, engine: DistributedContact) -> None:
        """Record the route deltas, reorder flip and task custody held."""
        if self.state == EVENT and self.k >= 0 and engine is not None:
            self.hooks[3] += 1
            k, contact_metrics = self.k, getattr(engine, "stats", None)
            for i, name in enumerate(ROUTE_FIELDS):
                self.event_counters[k, _ROUTE[i]] += (
                    int(getattr(contact_metrics, name, 0) or 0) - self._route_before[i]
                )
            self.event_counters[k, _CAUSE["reorder_flip"]] += int(
                _reorder_count(engine) != self._reorder_before
            )
            self.event_counters[k, _CAUSE["slaves_held"]] = len(
                getattr(engine, "task_metadata", None) or ()
            )
            self.event_counters[k, _CAUSE["migrated_away"]] = len(
                getattr(engine, "home_overrides", None) or ()
            )

    # --------------------------- imppy/mpi/distributed.py collective_phase
    def phase(self, label: str, t0: int, t1: int, t2: int) -> None:
        """Record a finished collective phase: work t0..t1, wait t1..t2."""
        if not self.recording:
            return
        self.hooks[0] += 1
        idx = self._index.get(label)
        if idx is None:
            if len(self.phase_timing_labels) < LABEL_CAPACITY:
                idx = self._index[label] = len(self.phase_timing_labels)
                self.phase_timing_labels.append(label)
            else:
                idx = OTHER
        state = self.state
        row = (
            self.pending
            if state == PENDING
            else self.phase_timings[self.k]
            if state == EVENT
            else self.nonremoval_phase_timings
        )[idx]
        row[0] += 1
        row[1] += t1 - t0
        row[2] += t2 - t1

    # -------------------------------------------------------------- output
    def payload(self) -> _TimingArchive:
        n = self.events
        metadata = dict(
            schema=4,
            rank=self.rank,
            capacity=self.capacity,
            events=n,
            dropped=self.dropped,
            nonremoval_step_count=self.nonremoval_step_count,
            nonremoval_elapsed_ns=self.nonremoval_elapsed_ns,
            undecided=self.undecided,
            label_capacity=LABEL_CAPACITY,
            phase_end_names=list(PHASE_END_NAMES),
            counter_names=list(EVENT_COUNTER_NAMES),
            contact_metric_names=list(CONTACT_METRIC_NAMES),
            event_header_fields=list(EVENT_HEADER_FIELDS),
            hooks=list(HOOKS),
            phase_timing_labels=[*self.phase_timing_labels, "other"],
            phase_timing_components=["call_count", "local_work_ns", "collective_wait_ns"],
            kinds=dict(deletion=KIND_DELETION),
            outcomes=dict(
                open=OUTCOME_OPEN,
                commit=OUTCOME_COMMIT,
                rollback=OUTCOME_ROLLBACK,
                failed=OUTCOME_FAILED,
            ),
        )
        rows = np.r_[0 : len(self.phase_timing_labels), OTHER]  # the used label slots, then 'other'
        return dict(
            metadata=np.array(json.dumps(metadata)),
            event_headers=self.event_headers[:n],
            phase_end_times_ns=self.phase_end_times_ns[:n],
            phase_timings=self.phase_timings[:n][:, rows],
            event_counters=self.event_counters[:n],
            contact_metrics=self.contact_metrics[:n],
            nonremoval_phase_timings=self.nonremoval_phase_timings[rows],
            hook_calls=self.hooks.copy(),
        )

    def write(self, path: Path) -> int:
        """Write the npz rank-locally after the loop, outside collectives.

        Returns the write's own wall in ns.
        """
        t0 = time.perf_counter_ns()
        np.savez(path, **self.payload())
        return time.perf_counter_ns() - t0


def read(path: Path | str) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
    """Read the npz as (metadata dict, arrays dict) (analysis, tests)."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files if name != "metadata"}
        metadata = json.loads(str(data["metadata"]))
    return metadata, arrays
