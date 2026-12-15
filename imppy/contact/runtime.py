"""Contact evaluation, accepted history and energy-accounting lifecycle.

All fields reference existing per-run owners. DistributedContact retains
sparse MPI transport/history ownership. Methods entering that engine or a
distributed agreement are collective, including on empty owners; local
preparation, field access and bookkeeping methods do not communicate.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import numpy.typing as npt

from imppy.config import contact_ceiling_factor, uses_assembled_contact_step
from imppy.contact import ACTIVITY_FLOOR
from imppy.contact.carea import ExteriorFaces
from imppy.contact.features import CONTACT_FEATURE_INVALID, ContactFeatureRefused
from imppy.contact.nts import (
    RIM_FLOATS,
    RIM_MAXIMA,
    compute_node_to_segment_contact,
    isolated_geometry_stats,
    rebuild_eroded_surface,
)
from imppy.contact.setup import require_nodal_contact
from imppy.contact.tangent import CONTACT_FRICTION_TRANSPORT_UNRESOLVED
from imppy.fem.fields import as_array
from imppy.mpi import distributed as ds
from imppy.regncontrol.stability import PrepassBound, StepTransitions
from imppy.reporting import (
    event_timers as _event_timers,
)  # output-only per-event timers; ACTIVE None = off

if TYPE_CHECKING:
    from fractions import Fraction
    from types import SimpleNamespace

    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.constitutive.energy import EnergyTransfers
    from imppy.contact.distributed.solver import ContactPartition, DistributedContact
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.record import ContactRecord
    from imppy.contact.setup import ContactSetup, ContactTopology
    from imppy.contact.state import ContactState
    from imppy.contact.topology import (
        BookedContactEndpoint,
        ContactSnapshot,
        ContactTopologyInterval,
    )
    from imppy.contact.work import ContactAccounting
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import ArrayVector, NodalField
    from imppy.mpi.parallel import PhysicalVector
    from imppy.tools.contact_capture_runtime import CaptureObserver

    _PendingRecord = tuple[
        int,
        dict[str, npt.NDArray[np.float64]],
        Callable[[npt.NDArray[np.int64]], npt.NDArray[np.float64]] | None,
        list[tuple[int, ...] | None] | None,
    ]
    _PendingWitness = tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], dict[str, Any]]
    _RecordPayload = tuple[
        int,
        float,
        float,
        bool,
        _PendingRecord | None,
        _PendingWitness | None,
        tuple[int, dict[str, Any], bytes] | None,
        str | None,
    ]
    _Publication = _RecordPayload | tuple[Literal["residue_dump"], str, str]


class GeometryCounters(NamedTuple):
    """Live counter handles shared by Python and C++ geometry adapters."""

    closest_point: dict
    fd_stencil: dict


@dataclass(frozen=True, slots=True)
class InactiveSetup:
    """Reference lengths and coordinates needed without a contact law."""

    n_verts: int
    ref_coords: npt.NDArray[np.float64]
    h_min: float
    h_contact: float
    d_kin: float


@dataclass
class InactiveTopology:
    """No surface to refresh or include in a contact snapshot."""

    adjacency: None = None
    master_el_verts: tuple[()] = ()


@dataclass(slots=True)
class ContactRuntime:
    cfg: Config
    setup: ContactSetup | InactiveSetup
    topo: ContactTopology | InactiveTopology
    state: ContactState
    cells: CellActivity
    kernels: ContactKernels | None
    displacement: NodalField
    velocity: NodalField
    vel_half: PhysicalVector
    force: ArrayVector
    history_force: ArrayVector
    mass: npt.NDArray[np.float64]
    visualization: SimpleNamespace
    accounting: ContactAccounting
    energy_transfers: EnergyTransfers
    transitions: StepTransitions
    engine: DistributedContact | None = None
    distributed_counts: dict[str, Any] | None = None
    event_sink: Callable[..., Any] | None = None
    initial_energy: float = 0.0
    failure: dict | None = None
    # the FEM transaction's deletion hand-off: (step, the cells deleted at
    # that step's commit, the last live evaluation's step when noted);
    # consumed by the evaluations of step + 1 (their prepass and the live
    # / terminal one) as their deleted_cells. Snapshotted / restored by the
    # transaction (a rolled-back deletion clears it); no checkpoint
    # / restart path exists.
    deletion_note: tuple[int, npt.NDArray[np.int64], int | None] | None = None
    last_evaluated_step: int | None = None
    # Reverse body-membership slots 0..4: grazing winners tested, admitted
    # by membership, then law outcomes (admitted, deep rejection, other
    # rejection).
    membership_cum: list = field(
        default_factory=lambda: [0, 0, 0, 0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    )
    # Slot 5: maximum depth. Slots 6..8: certified
    # inside/outside/indeterminate; 9..11: indeterminate causes (invalid
    # cell, band, budget); 12: invalid cells summed; 13: maximum boxes in
    # one query; 14: total boxes processed.
    inside_nearest_cum: list = field(default_factory=lambda: [0] * 8)  # the inside-nearest rule
    forward_query_cum: list = field(default_factory=lambda: [0] * 4)  # the forward query decision
    forward_query_measured: bool = True
    # Packed current side/shadow evidence; reserved internal slots remain
    # zero. Report fields use explicit slot maps. Published only when every
    # booked evaluation measured it (MPI: None).
    rim_cum: dict = field(
        default_factory=lambda: {
            p: [0, 0, 0, 0.0, 0, 0.0, 0, 0, 0] + [0] * 9 + [0, 0, 0.0, 0, 0]
            for p in ("forward", "reverse")
        }
    )
    rim_measured: bool = True
    membership_measured: bool = (
        False  # a booked evaluation carried the certified membership (never under MPI)
    )
    # Contact event-record sink (record.py; public
    # debug.contact_diagnostics) and the live evaluation's rows, taken out
    # of the diagnostics before any booking or reduction and consumed when
    # the step is booked
    record: ContactRecord | None = None
    _pending_record: _PendingRecord | None = None
    # Master coordinates and the selection snapshot, when requested.
    _pending_witness: _PendingWitness | None = None
    _cell_keys: dict = field(default_factory=dict)
    # The optional forensic observer owns its plans, logs and staged dump
    # arrays.
    capture_observer: CaptureObserver | None = None
    # Functional handoff between a committed topology event and its next
    # live force call. Allocated only at an event; never an additional
    # history owner.
    _topology_endpoint: BookedContactEndpoint | None = None
    _topology_motion: ContactTopologyInterval | None = None
    _topology_publications: list[_Publication] | None = None

    def __post_init__(self) -> None:
        if self.capture_observer is None and getattr(
            getattr(self.cfg, "output", None), "capture", None
        ):
            from imppy.tools.contact_capture_runtime import CaptureObserver

            self.capture_observer = CaptureObserver(self)

    @contextmanager
    def failure_boundary(self, *, phase: str, step: int, time: float) -> Iterator[None]:
        """Record known contact refusals, after the engine's MPI agreement.

        This is not an agreement around rank-local work. Distributed
        evaluate already raises on every rank; its RuntimeError retains the
        owner-rank messages. Unknown errors propagate. A caught refusal
        requires the caller to stop without publishing a force or flushing
        incomplete contact work. No previous-step constitutive rollback is
        implied.
        """
        if self.failure is not None:
            raise RuntimeError("contact execution attempted after a recorded failure")

        def record(exc: Exception, kind: str) -> None:
            self.failure = dict(
                kind=kind,
                phase=phase,
                step=int(step),
                time=float(time),
                exception=type(exc).__name__,
                detail=str(exc),
                accounting_complete=False,
            )

        try:
            yield
        except ContactFeatureRefused as exc:
            # Rank-local, Python or native: pybind registers the C++
            # refusal as this same class, so one clause takes both and no
            # wording can break it.
            record(exc, CONTACT_FEATURE_INVALID)
        except (ValueError, RuntimeError) as exc:
            # Across ranks the type cannot survive:
            # ContactCommunication::phase reduces a failure to its what()
            # text and fail() rethrows the concatenation as a plain
            # runtime_error. The token is what is left to recognise, and it
            # is the same constant the record below is keyed on -- an
            # output label promoted to an input contract, not a second
            # spelling of it.
            if CONTACT_FEATURE_INVALID in str(exc):
                record(exc, CONTACT_FEATURE_INVALID)
            elif f"[{CONTACT_FRICTION_TRANSPORT_UNRESOLVED}]" in str(exc):
                record(exc, CONTACT_FRICTION_TRANSPORT_UNRESOLVED)
            else:
                raise

    @property
    def failure_run_status(self) -> str:
        """Terminal label for optional callers of failure_boundary.

        The CLI does not use this optional helper; propagated contact
        errors end as ABORTED_ERROR, as do the recorded refusal kinds here.
        """
        if self.failure is None:
            raise RuntimeError("contact has no recorded failure")
        return {
            CONTACT_FEATURE_INVALID: "ABORTED_ERROR",
            CONTACT_FRICTION_TRANSPORT_UNRESOLVED: "ABORTED_ERROR",
        }[self.failure["kind"]]

    def trace_event(self, diag: dict[str, Any], *, phase: str, step: int, time: float) -> None:
        if self.cfg.debug.contact_event_trace and self.event_sink is not None:
            self.event_sink(self.accounting.event_line(diag, phase=phase, step=step, time=time))

    @staticmethod
    def geometry_counters() -> GeometryCounters:
        """Expose evidence without copying, resetting or reducing it."""
        from imppy.contact import geometry

        return GeometryCounters(geometry._CP_STATS, geometry._FD_STATS)

    @staticmethod
    def build_engine(
        cfg: Config,
        comm: Intracomm | None,
        partition: ContactPartition,
        kernels: ContactKernels,
        state: ContactState,
    ) -> DistributedContact | None:
        if comm is None:
            return None
        from imppy.contact.distributed.solver import DistributedContact

        engine = DistributedContact(cfg, comm, partition, kernels, state)
        print(
            f"[distributed] contact partitioned: {partition.global_faces} master faces, "
            f"{partition.global_slaves} owned slaves; bounded queries and sparse ghosts"
        )
        if getattr(engine, "nodal_geometry_supported", False):
            print(
                "[distributed] nodal contact: current nearest boundary, excluded-face "
                "evidence and positive-material "
                "union side are resolved by their physical owners; episode stiffness "
                "follows task custody; "
                "detailed serial membership counters remain unmeasured"
            )
        elif partition.setup.reverse_pass:
            # the compact topology carries no reverse_cells: no certified
            # membership in this run
            print(
                "[distributed] contact membership UNAVAILABLE (reverse_cells not "
                "routed): grazing admission and "
                "the inside-nearest rule do not act; detailed serial membership evidence "
                "is unavailable"
            )
        return engine

    def active_inputs(self) -> tuple[ContactSetup, ContactTopology, ContactKernels]:
        """Get the contact-specific data omitted by contact-free runs."""
        if (
            self.kernels is None
            or isinstance(self.setup, InactiveSetup)
            or isinstance(self.topo, InactiveTopology)
        ):
            raise RuntimeError("contact evaluation requires an active surface and kernels")
        return self.setup, self.topo, self.kernels

    def prepare_step(self, step: int) -> None:
        """Check the nodal contract and mirror the half-step velocity."""
        require_nodal_contact(self.cfg)
        self.velocity.vec.data = self.vel_half

    def publish_step(self, diag: dict) -> None:
        """Mark a live trial and publish its evidence; book no work yet."""
        if self.engine is not None:
            self.distributed_counts["trial_call"] = 1  # type: ignore[index]
        self.state.rev_reset_flag[0] = False
        self.publish(diag)

    def accept_step(self) -> None:
        """Call this from the driver only after accepting the increment."""
        if self.engine is not None:
            self.distributed_counts["trial_call"] = 0  # type: ignore[index]

    def _take_record(self, step: int, diag: dict[str, Any]) -> None:
        """Remove the rank-local record; stage it in global numbering."""
        rows = diag.pop("_record", None)
        self._pending_witness = None
        if self.engine is not None:
            rows = getattr(self.engine, "record_rows", None) if rows is None else rows
            self.engine.record_rows = None
        if self.record is None or rows is None:
            self._pending_record = None
            return
        from imppy.contact.record import WIDTH, ContactRecord

        pair = np.asarray(rows["pair"], dtype=float).reshape(-1, WIDTH["pair"])
        if self.engine is not None:
            nodes = np.asarray(self.engine.nodes, dtype=np.int64)
            faces = self.engine.faces
            staged = ContactRecord.translate(
                rows, nodes, np.asarray([f.number for f in faces], dtype=np.int64)
            )
            cache = self._cell_keys  # a face number's owner key never changes

            def cell_key(f: float) -> tuple[int, ...]:
                face = faces[int(f)]
                key = cache.get(face.number)
                if key is None:
                    key = cache[face.number] = tuple(sorted(int(v) for v in face.owner_vertices))
                return key

            keys: list[tuple[int, ...] | None] | None = [
                cell_key(f) if (p == 0.0 and f >= 0) else None
                for f, p in zip(pair[:, 3], pair[:, 2])
            ]
            metadata = self.engine.metadata
            nan3 = (np.nan, np.nan, np.nan)

            def reference(ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
                return np.asarray(
                    [metadata[int(g)][1] if int(g) in metadata else nan3 for g in ids], dtype=float
                ).reshape(-1, 3)
        else:
            staged = ContactRecord.translate(rows)
            setup, topo, _ = self.active_inputs()
            adj, owners = topo.adjacency, topo.owner_el_plate[0]
            keys = (
                [
                    tuple(sorted(int(v) for v in adj.el_verts[int(owners[int(f)])]))
                    if (p == 0.0 and f >= 0)
                    else None
                    for f, p in zip(pair[:, 3], pair[:, 2])
                ]
                if (adj is not None and owners is not None)
                else None
            )
            ref = setup.ref_coords

            def reference(ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
                return np.asarray(ref, dtype=float)[np.asarray(ids, dtype=np.int64)]

            self._pending_witness = self._stage_witness(step, staged, setup, topo, self.record)
        self._pending_record = (int(step), staged, reference, keys)

    @staticmethod
    def _padded(loops: Iterable[Sequence[int]] | None) -> npt.NDArray[np.int64]:
        """Loops as a -1 padded int array of their own maximum width."""
        if loops is None:
            return np.zeros((0, 4), np.int64)
        rows = [list(map(int, loop)) for loop in loops]
        width = max((len(row) for row in rows), default=4)
        return np.asarray(
            [row + [-1] * (width - len(row)) for row in rows],
            dtype=np.int64,
        ).reshape(-1, width)

    def _stage_witness(
        self,
        step: int,
        staged: dict[str, npt.NDArray[np.float64]],
        setup: ContactSetup,
        topo: ContactTopology,
        record: ContactRecord,
    ) -> _PendingWitness | None:
        """Return the master-body coordinates and any snapshot payload.

        Published when the evaluation is consumed; dropped with a rejected
        one. Reporting only: reads the topology, the displacement and the
        rows, writes nothing the solver reads.
        """
        if not setup.reverse_pass or "select" not in staged:
            return None
        n = int(setup.n_verts)
        u = as_array(self.displacement.vec)
        ref = np.asarray(setup.ref_coords, dtype=float)
        nn = ref.shape[0]
        master = record.master_ids(topo)
        # Validated FEM fields are component-major with stride n; master is
        # an integer row array. Advanced indexing owns these staging rows.
        x = ref[master]
        x[:, 0] += u[:nn][master]
        x[:, 1] += u[n : n + nn][master]
        x[:, 2] += u[2 * n : 2 * n + nn][master]
        payload = record.triggers(staged, step)
        if np.any(payload["classes"]):
            cells = getattr(topo, "reverse_cells", None)
            activity = getattr(self.cells, "array", None) if self.cfg.active_cells_mutable else None
            surfaces = getattr(topo, "feature_surfaces", None)
            owners = getattr(topo, "feature_owners", None)
            faces = [list(map(int, loop)) for loop in topo.bullet_master_el_verts]
            width = max((len(f) for f in faces), default=4)
            payload.update(
                faces=np.asarray(
                    [f + [-1] * (width - len(f)) for f in faces], dtype=np.int64
                ).reshape(-1, width),
                feature_loops=ContactRuntime._padded(surfaces[1] if surfaces is not None else None),
                feature_owners=(
                    np.asarray(owners[1], dtype=np.int64)
                    if owners is not None and owners[1] is not None
                    else np.zeros(0, np.int64)
                ),
                cell_ids=(
                    np.asarray(cells[0], dtype=np.int64)
                    if cells is not None
                    else np.zeros(0, np.int64)
                ),
                cell_vertices=(
                    np.asarray(cells[1], dtype=np.int64)
                    if cells is not None
                    else np.zeros((0, 8), np.int64)
                ),
                cell_nvert=(
                    np.asarray(cells[2], dtype=np.int64)
                    if cells is not None
                    else np.zeros(0, np.int64)
                ),
                cell_activity=(
                    np.asarray(activity, dtype=float)[np.asarray(cells[0], dtype=np.int64)]
                    if (cells is not None and activity is not None)
                    else np.zeros(0)
                ),
                master_reference=ref[master],
                parameters=np.asarray(
                    [
                        setup.h_contact,
                        setup.h_min,
                        self.cfg.contact.rev_topk,
                        self.cfg.contact.face_hysteresis,
                        self.cfg.contact.quad_degeneracy_eps,
                        ACTIVITY_FLOOR,
                        float(topo.one_body),
                    ],
                    dtype=float,
                ),
            )  # the contract
        return master, x, payload

    def _consume_record(
        self, step: int, time: float, dt: float, terminal: bool = False, phase: str | None = None
    ) -> None:
        pending, self._pending_record = self._pending_record, None
        witness, self._pending_witness = self._pending_witness, None
        observer = self.capture_observer
        capture = None if observer is None else observer.take_pending()
        payload = (step, time, dt, terminal, pending, witness, capture, phase)
        publications = getattr(self, "_topology_publications", None)
        if publications is not None:
            publications.append(payload)
            return
        ContactRuntime._publish_record(self, payload)

    def _publish_record(self, payload: _RecordPayload) -> None:
        step, time, dt, terminal, pending, witness, capture, phase = payload
        observer = self.capture_observer
        recorded = False
        if self.record is not None and pending is not None and pending[0] == int(step):
            self.record.consume(
                step,
                time,
                dt,
                pending[1],
                reference=pending[2],
                cell_keys=pending[3],
                terminal=terminal,
                **({} if phase is None else {"phase": phase}),
            )
            recorded = True
            if witness is not None:
                self.record.witness_coordinates(step, time, *witness)
        if observer is not None:
            observer.consume(step, capture, recorded=recorded, terminal=terminal)

    @property
    def capture_log(self) -> dict[str, Any] | None:
        """Return forensic status only; no log without an observer."""
        return None if self.capture_observer is None else self.capture_observer.capture_log

    def capture_status(self) -> dict[str, Any] | None:
        return None if self.capture_observer is None else self.capture_observer.status()

    def _book_membership(self, diag: dict[str, Any]) -> None:
        """Book the membership counters of one accepted evaluation.

        Booked for every accepted step AND for the terminal evaluation. The
        forward query decision is booked first, in every role: published
        only when every booked evaluation measured it (MPI publishes None
        or no key; an unmeasured value is never booked as zero).
        """
        if diag.get("forward_query") is None:
            self.forward_query_measured = False
        else:
            for k, v in enumerate(diag["forward_query"]):  # the forward query decision, summed
                self.forward_query_cum[k] += int(v)
        if diag.get("rim") is None:  # the rim rule, as the forward query
            self.rim_measured = False
        else:
            for p in ("forward", "reverse"):
                cum = self.rim_cum[p]
                for k, v in enumerate(diag["rim"][p]):
                    value = float(v) if k in RIM_FLOATS else int(v)
                    cum[k] = max(cum[k], value) if k in RIM_MAXIMA else cum[k] + value
        if "membership" not in diag:
            return
        self.membership_measured = True
        m = diag["membership"]
        for k in range(5):
            self.membership_cum[k] += int(m[k])
        self.membership_cum[5] = max(self.membership_cum[5], float(m[5]))
        for k in range(6, 13):
            self.membership_cum[k] += int(m[k])
        self.membership_cum[13] = max(self.membership_cum[13], int(m[13]))
        self.membership_cum[14] += int(m[14])  # boxes processed
        for k, v in enumerate(diag.get("inside_nearest", ())):  # the inside-nearest rule, summed
            self.inside_nearest_cum[k] += int(v)

    def book_step(
        self,
        dt: float,
        *,
        step: int,
        time: float,
        initial_energy: float,
        n_deleted: int,
        diag: dict,
    ) -> None:
        if diag.get("_topology_reuse", False):
            pending, self._pending_record = self._pending_record, None
            if self.record is not None and pending is not None:
                if pending[0] != int(step):
                    raise RuntimeError("topology force-duration record has a different clock")
                self.record.accumulate_endpoint_force(dt, pending[1]["pair"], cell_keys=pending[3])
            self.initial_energy = initial_energy
            return
        self._consume_record(step, time, dt)  # the accepted live evaluation's record
        self._book_membership(diag)
        self.accounting.book_step(
            diag,
            cfg=self.cfg,
            energy_transfers=self.energy_transfers,
            dt=dt,
            step=step,
            time=time,
            initial_energy=initial_energy,
            h_contact=self.setup.h_contact,
            master_faces=len(self.topo.master_el_verts),
            n_deleted=n_deleted,
        )
        self.initial_energy = initial_energy
        self.trace_event(diag, phase="endpoint", step=step, time=time)

    def note_deletion(self, step: int, cells: npt.ArrayLike) -> None:
        """Note a hard deletion: the ONE entry of the deletion hand-off.

        Kept as (step, sorted cell ids, the last live evaluation's step).
        """
        self.deletion_note = (
            int(step),
            np.unique(np.asarray(cells, dtype=np.int64)),
            self.last_evaluated_step,
        )

    def deleted_cells_for(self, step: int) -> npt.NDArray[np.int64] | None:
        """Return the deleted_cells of an evaluation of `step`.

        An active split-motion token can instead own the completed old
        evaluation at this same endpoint. None without the adjacency or
        under MPI (the lane not evaluated).
        """
        if self.engine is not None or self.topo.adjacency is None:
            return None
        note = self.deletion_note
        if note is not None and note[0] == int(step) - 1:
            if note[2] == note[0]:
                return note[1]
            # A split transaction first completes the old boundary at this
            # endpoint. Its active motion token owns that deliberate
            # advance; a future/stale note alone cannot authorize
            # removed-cell evidence.
            motion = self._topology_motion
            if (
                motion is not None
                and motion.step == int(step)
                and note[2] == int(step)
                and self.last_evaluated_step == int(step)
            ):
                return note[1]
        return np.zeros(0, dtype=np.int64)

    def evaluate(
        self, dt: float, *, do_viz: bool, step: int, time: float, removal_event: bool = False
    ) -> dict[str, Any]:
        """Evaluate the selected role, one history owner per slave."""
        endpoint = self._topology_endpoint
        if endpoint is not None:
            comm = self.engine.comm if self.engine is not None else None
            with ds.collective_phase(comm, "contact topology endpoint reuse"):
                if not math.isfinite(float(dt)) or float(dt) <= 0.0:
                    raise ValueError("contact topology reuse requires a positive finite interval")
                if int(step) != endpoint.step or float(time) != endpoint.time:
                    raise RuntimeError("unconsumed contact topology endpoint has a different clock")
                cached = copy.deepcopy(endpoint.diag)
            if self._topology_has_moved():
                raise RuntimeError("contact geometry moved before consuming its topology endpoint")
            self._topology_endpoint = None
            self._pending_record = endpoint.record
            return cached
        viz = self.visualization
        if self.engine is not None:
            diag = self.engine.evaluate(
                self.displacement,
                self.velocity,
                dt,
                do_viz=do_viz,
                force_vec=self.force,
                history_force_vec=self.history_force,
                penH1=viz.penH1,
                maskH1=viz.maskH1,
                reactH1=viz.reactH1,
                mlump_arr=self.mass,
                step=step,
                t_now=time,
                report=print,
                cell_activity=self.cells.array,
                removal_event=removal_event,
            )
            counts: dict[str, Any] = self.distributed_counts  # type: ignore[assignment]
            counts["contact_steps"] += 1
            counts["contact_active_max"] = max(
                counts["contact_active_max"], self.engine.last_active
            )
            counts["contact_force_abs_sum"] += self.engine.last_force_abs
            self._take_record(step, diag)
            return diag
        setup, topo, kernels = self.active_inputs()
        deleted = self.deleted_cells_for(step)  # the deletion hand-off of the commit of step - 1
        observer = self.capture_observer
        pre = None if observer is None else observer.before(step, time, dt, do_viz, deleted)
        # None unless a capture step
        diag = compute_node_to_segment_contact(
            self.displacement,
            self.velocity,
            dt,
            do_viz=do_viz,
            cfg=self.cfg,
            setup=setup,
            state=self.state,
            topo=topo,
            cells=self.cells,
            force_vec=self.force,
            history_force_vec=self.history_force,
            penH1=viz.penH1,
            maskH1=viz.maskH1,
            reactH1=viz.reactH1,
            mlump_arr=self.mass,
            step=step,
            kernels=kernels,
            t_now=time,
            report=print,
            capture=None if pre is None else pre["nodes"],
            deleted_cells=deleted,
            body_handoff=self._topology_motion is not None,
            removal_event=removal_event,
            residue_sink=(
                self._stage_residue_dump
                if self._topology_publications is not None
                and self.cfg.debug.residue_dump_step == step
                else None
            ),
        )
        self.last_evaluated_step = int(step)
        boundary = diag.pop("_capture", None)
        raw = (
            {k: np.array(v, dtype=float) for k, v in diag["_record"].items()}
            if (pre is not None and "_record" in diag)
            else None
        )
        self._take_record(step, diag)
        if observer is not None:
            observer.after(step, pre, boundary, raw)
        return diag

    def supports_retiming(self) -> bool:
        """Test for the admitted endpoint law; no MPI configuration bypass.

        The distributed owner enables its replicated capability only after
        its nodal history/law/routing contract has been qualified. Global
        and frozen modes keep their established timestep behavior.
        """
        return getattr(self.cfg.contact, "kn_mode", None) == "nodal" and (
            self.engine is None
            or (
                getattr(self.engine, "nodal_retime_supported", False)
                and getattr(self.engine, "comm", None) is not None
            )
        )

    def retime_evaluation(
        self, diag: dict[str, Any], *, old_dt: float, new_dt: float, step: int
    ) -> None:
        """Reduce an unbooked admitted evaluation's prospective interval.

        Current nodal search, forces, frozen Kn, offsets and slip depend on
        the completed displacement and endpoint velocity, not offered dt.
        Only power normalization and pending sampling metadata use offered
        dt. Retiming these before publication/booking avoids a second
        history advance or search. MPI stages its rank-local reporting
        copies and agrees before any rank publishes; global friction energy
        is normalized exactly once, never summed again. Unmeasured channels
        remain unmeasured. A future rate-dependent law requires a different
        contract.
        """
        comm = getattr(self.engine, "comm", None)
        with ds.collective_phase(
            comm, "contact prospective-interval retiming", max_count=4
        ) as agreed:
            if not ContactRuntime.supports_retiming(self):
                raise RuntimeError("contact retiming requires the admitted endpoint nodal law")
            old_dt, new_dt = float(old_dt), float(new_dt)
            if not (math.isfinite(old_dt) and math.isfinite(new_dt) and 0.0 < new_dt <= old_dt):
                raise ValueError(
                    "contact retiming requires finite positive nonincreasing increments"
                )
            # One existing phase MAX carries both failure and exact
            # agreement of the two replicated floating intervals. No
            # node/face IDs travel as floating evidence. All staging is
            # private until after agreement.
            agreed[:] = (old_dt, -old_dt, new_dt, -new_dt)
            staged = (
                None
                if old_dt == new_dt
                else ContactRuntime._stage_retime_evaluation(self, diag, new_dt=new_dt, step=step)
            )
        if agreed[0] != -agreed[1] or agreed[2] != -agreed[3]:
            raise RuntimeError("contact retiming increments disagree across ranks")
        if staged is None:
            return
        power, pending_capture = staged
        diag["fric_power"] = power
        observer = getattr(self, "capture_observer", None)
        if observer is not None:
            observer._pending_capture = pending_capture

    def _stage_retime_evaluation(
        self, diag: dict[str, Any], *, new_dt: float, step: int
    ) -> tuple[float, tuple[int, dict[str, Any], bytes] | None]:
        # Stage every changed output first. No physical/history owner
        # changes.
        power = float(diag["fric_dD_sum"]) / new_dt
        if not math.isfinite(power):
            raise FloatingPointError("non-finite retimed friction power")
        if self._pending_record is not None and self._pending_record[0] != int(step):
            raise RuntimeError("retiming a different step contact record")

        observer = getattr(self, "capture_observer", None)
        pending = None if observer is None else observer.stage_retime(new_dt, step)
        return power, pending

    def exterior_faces(self) -> ExteriorFaces | None:
        """Return the bodies' REFERENCE exterior faces held on this rank.

        Setup data only, no collective; None when no table can be built (no
        contact topology; under MPI without element deletion, whose
        distributed surface is never built).
        """
        if self.engine is not None:
            surface = getattr(self.engine, "surface", None)
            if surface is None:
                return None
            sides = [side for side in surface.part.sides if side.other_element < 0]
            return ExteriorFaces.build(
                [[surface.local_of[int(v)] for v in side.vertices] for side in sides],
                [side.element for side in sides],
                [side.body for side in sides],
            )
        if self.topo is None or isinstance(self.topo, InactiveTopology):
            return None
        adj = self.topo.adjacency
        if adj is not None:
            ext = np.flatnonzero(adj.owners[:, 1] < 0)
            return ExteriorFaces.build(
                [adj.loops[f][0] for f in ext], adj.owners[ext, 0], adj.body[ext]
            )
        plate, bullet = list(self.topo.master_el_verts), list(self.topo.bullet_surf_faces)
        return ExteriorFaces.build(
            plate + bullet,
            np.r_[self.topo.owner_el_plate[0], self.topo.owner_el_bsurf[0]],
            [0] * len(plate) + [1] * len(bullet),
        )

    def reference_coords(self) -> npt.NDArray[np.float64]:
        """Return this rank's local reference vertex coordinates."""
        return (
            self.engine.part.setup.ref_coords if self.engine is not None else self.setup.ref_coords
        )

    def refresh_surface(self, *, step: int, report: Callable[..., Any], time: float = 0.0) -> bool:
        """Refresh the active contact surface after elements were deleted.

        Pairs on removed faces close by default, booking the completed
        interval as a step closure does. During a supported topology-motion
        transaction, an open body episode on a deleted master is carried to
        the following fixed-endpoint event: certified current INSIDE plus
        admitted nearest boundary continues it; OUTSIDE closes it;
        unresolved custody refuses. Silent when no face changed.
        """
        if self.topo.adjacency is None and not (
            (self.engine is not None) and self.engine.surface is not None
        ):
            return False
        _ua = as_array(self.displacement.vec)
        comm = self.engine.comm if self.engine is not None else None
        motion = self._topology_motion
        defer_body = motion is not None
        with ds.collective_phase(comm, "contact body episode handoff", max_count=2) as agreed:
            agreed[:] = (float(defer_body), float(not defer_body))
            if motion is not None:
                if (
                    not self.supports_topology_split()
                    or motion.step != int(step)
                    or motion.time != float(time)
                ):
                    raise RuntimeError("body episode handoff needs its completed topology token")
        if agreed[0] and agreed[1]:
            raise RuntimeError("body episode handoff token differs across ranks")
        if defer_body and self._topology_has_moved():
            raise RuntimeError("body episode handoff needs the completed fixed topology endpoint")
        _ev = _event_timers.ACTIVE
        if _ev is not None:
            _ev.mark("refresh handoff")
        if self.engine is not None:
            # The distributed runtime owns its local/ghost coordinates and
            # checks displacement inside its collective phases. No serial
            # scratch here.
            if _ev is not None:
                _ev.refresh_open(self.engine)
            acc, info = self.engine.refresh_surface(
                self.cells.array, _ua, step=step, defer_body=defer_body
            )
            if _ev is not None:
                _ev.refresh_close(self.engine)
        else:
            setup, topo, kernels = self.active_inputs()
            _nn = setup.ref_coords.shape[0]
            _xc = setup.ref_coords.copy()
            _xc[:, 0] += _ua[:_nn]
            _xc[:, 1] += _ua[setup.n_verts : setup.n_verts + _nn]
            _xc[:, 2] += _ua[2 * setup.n_verts : 2 * setup.n_verts + _nn]
            _prev = self.state.prev_coords[0]
            _du = (_xc - _prev) if _prev is not None else np.zeros_like(_xc)
            if not np.all(np.isfinite(_du)):
                raise FloatingPointError(
                    "eroding surface: non-finite completed-interval displacement"
                )
            _rows: list[tuple[float, ...]] | None = (
                [] if self.record is not None else None
            )  # the lifecycle rows (serial)
            acc, info = rebuild_eroded_surface(
                self.cfg,
                topo,
                setup,
                self.state,
                self.cells.array,
                _xc,
                _du,
                kernels=kernels,
                step=step,
                record=_rows,
                defer_body=defer_body,
                previous_coordinates=_prev,
            )
            if _rows and self.record is not None:
                self.record.lifecycle(_rows)
        if _ev is not None:
            _ev.mark("refresh engine")
        if info is None:
            return False
        if acc is None:
            raise RuntimeError("contact surface changed without a work account")
        if _ev is not None:
            _ev.surface_info(info)
        # Distributed deletion-transfer values are checked locally for
        # finiteness and nonnegativity before reduction; this is not a
        # released-Et subset check.
        diag = self.accounting.book_surface(
            acc,
            energy_transfers=self.energy_transfers,
            step=step,
            time=time,
            initial_energy=self.initial_energy,
            reduced=self.engine is not None,
            deletion_closures=True,
        )
        if _ev is not None:
            _ev.mark("refresh contact accounting")
        self.trace_event(diag, phase="topology", step=step, time=time)
        surface_changes = ", ".join(
            f"{k}: -{int(v[0])} faces, +{int(v[1])} exposed, {int(v[2])} active"
            for k, v in info.items()
        )
        report(
            f"[Contact surface] step {int(step)}: {surface_changes}; energetic normal closures "
            f"{int(acc.sep_events)}, released E {acc.sep_E + acc.released_E:.3e} J, "
            f"E_t {acc.released_Et:.3e} J"
        )
        return True

    def prepass(
        self,
        *,
        step: int,
        time: float,
        dt_step: float,
        monitor: Callable[..., Any],
        endpoint_time: float | None = None,
        endpoint_step: int | None = None,
    ) -> None:
        """Bound the next increment after a rebuild, not advancing history.

        Evaluate a prepared state copy at the committed geometry, next step
        index and prospective half-step velocity. Pair oscillators,
        assembled shared-node rows and geometry tangents feed
        ``transitions.prepass``. Worst-case stiffness makes that bound
        independent of tangential history; the grace window uses physical
        time, while dt normalizes power only.

        Scratch forces isolate the physical histories, and geometry
        counters are restored after the call. Restore the velocity mirror
        even on failure; stage the monitor row with the transaction.
        """
        endpoint_time = time + dt_step if endpoint_time is None else endpoint_time
        endpoint_step = step + 1 if endpoint_step is None else endpoint_step
        st = copy.deepcopy(self.state)
        f_s = self.force.CreateVector()  # fresh scratch: the routine zeroes them itself
        h_s = self.history_force.CreateVector()
        v_keep = self.velocity.vec.CreateVector()
        v_keep.data = self.velocity.vec
        _dropped: list[str] = []  # the speculative call's messages are never published
        try:
            require_nodal_contact(self.cfg)
            self.velocity.vec.data = self.vel_half
            if self.engine is not None:
                engine = self.engine.speculative_copy(st)
                diag: dict[str, Any] = isolated_geometry_stats(
                    lambda: engine.evaluate(
                        self.displacement,
                        self.velocity,
                        dt_step,
                        do_viz=False,
                        force_vec=f_s,
                        history_force_vec=h_s,
                        penH1=None,
                        maskH1=None,
                        reactH1=None,
                        mlump_arr=self.mass,
                        step=endpoint_step,
                        t_now=endpoint_time,
                        speculative=True,
                        report=_dropped.append,
                        cell_activity=self.cells.array,
                    )
                )
                self.engine.record_prepass(engine)
            else:
                setup, topo, kernels = self.active_inputs()
                diag = isolated_geometry_stats(
                    lambda: compute_node_to_segment_contact(
                        self.displacement,
                        self.velocity,
                        dt_step,
                        do_viz=False,
                        cfg=self.cfg,
                        setup=setup,
                        state=st,
                        topo=topo,
                        cells=self.cells,
                        force_vec=f_s,
                        history_force_vec=h_s,
                        penH1=None,
                        maskH1=None,
                        reactH1=None,
                        mlump_arr=self.mass,
                        step=endpoint_step,
                        kernels=kernels,
                        t_now=endpoint_time,
                        speculative=True,
                        report=_dropped.append,
                        deleted_cells=self.deleted_cells_for(endpoint_step),
                    )
                )  # the same lane; a copy: never booked
        finally:
            self.velocity.vec.data = v_keep
        dt_pair = float(diag.get("dt_pair_min", 1e9))
        # One prepass per increment: the next selection consumes this
        # record. Records with different masses cannot be merged. Refuse a
        # duplicate inside the transaction so the accepted state can be
        # restored. Store contact rows, not a scalar mixed with the
        # previous live CORNER_FORCE operator. That operator may still
        # contain freshly deleted elements.
        comm = self.engine.comm if self.engine is not None else None
        with ds.collective_phase(comm, "contact prepass snapshot"):
            if self.transitions.prepass is not None:
                raise RuntimeError(
                    "a second contact prepass in one increment: the record already holds one"
                )
            record = PrepassBound(dt_pair, diag.get("knode_acc"), self.mass, diag.get("cnode_acc"))  # type: ignore[arg-type]
        self.transitions.prepass = record
        pair_label = "critical_contact_step" if uses_assembled_contact_step(self.cfg) else "cap"
        pair_value = (
            dt_pair
            if uses_assembled_contact_step(self.cfg)
            else contact_ceiling_factor(self.cfg) * dt_pair
        )
        monitor(
            f"# PREPASS t={endpoint_time:.6e} step={endpoint_step} dt_pair_min={dt_pair:.6e} "
            f"{pair_label}={pair_value:.6e} "
            "constraint_rows=deferred "
            f"pairs={int(diag.get('n_active', 0))}\n"
        )

    def publish(self, diag: dict[str, Any]) -> None:
        """Record a live/endpoint diagnostic, booking no interval twice."""
        self.accounting.last_diag.update(diag)
        if diag.get("_topology_reuse", False):
            return
        self.accounting.contact_geom_stats["fd_fail"] += int(diag.get("n_geom_fd_fail", 0))
        self.accounting.contact_geom_stats["row_max"] = max(
            self.accounting.contact_geom_stats["row_max"], float(diag.get("geom_fd_row_max", 0.0))
        )

    def supports_topology_split(self) -> bool:
        """Test for a qualified displacement-driven nodal event, no damper.

        A velocity-dependent event needs the coupled mass/kick centering
        contract first.
        """
        contact = getattr(self.cfg, "contact", None)
        return (
            (contact is not None)
            and all(
                getattr(self, name, None) is not None
                for name in (
                    "setup",
                    "topo",
                    "state",
                    "cells",
                    "kernels",
                    "displacement",
                    "velocity",
                    "vel_half",
                    "force",
                    "history_force",
                    "mass",
                    "accounting",
                    "energy_transfers",
                )
            )
            and getattr(contact, "kn_mode", None) == "nodal"
            and getattr(contact, "damping_ratio", None) == 0.0
        )

    def topology_snapshot(self) -> ContactSnapshot:
        from .topology import snapshot_runtime

        return snapshot_runtime(self)

    def restore_topology_snapshot(self, snapshot: ContactSnapshot) -> None:
        from .topology import restore_runtime

        restore_runtime(self, snapshot)

    def publish_topology_records(self) -> None:
        """Publish observations only after the transaction commits."""
        pending, self._topology_publications = self._topology_publications, None
        for payload in pending or ():
            if payload[0] == "residue_dump":
                with open(payload[1], "w") as stream:
                    stream.write(payload[2])
            else:
                self._publish_record(payload)

    def _stage_residue_dump(self, path: str, text: str) -> None:
        if self._topology_publications is None:
            raise RuntimeError("contact residue staging requires an open topology interval")
        self._topology_publications.append(("residue_dump", path, text))

    def _topology_has_moved(self) -> bool:
        if self.engine is not None:
            return self.engine.has_moved(as_array(self.displacement.vec))
        previous = self.state.prev_coords[0]
        if previous is None:
            return False
        current = self.setup.ref_coords + as_array(self.displacement.vec).reshape(3, -1).T
        if not np.all(np.isfinite(current)):
            raise FloatingPointError("non-finite contact topology coordinates")
        return bool(np.any(current != previous))

    def _book_topology_endpoint(
        self, diag: dict[str, Any], *, step: int, time: float, phase: str
    ) -> None:
        self.publish(diag)
        self.accounting.book_terminal(
            diag,
            energy_transfers=self.energy_transfers,
            step=step,
            time=time,
            initial_energy=self.initial_energy,
            h_contact=self.setup.h_contact,
            report=False,
        )
        self._book_membership(diag)
        # These stage records preserve births/releases and geometric
        # evidence. No physical interval is assigned until the cached live
        # force is used.
        self._consume_record(step, time, 0.0, phase=phase)

    def begin_topology_motion(
        self,
        *,
        endpoint_step: int,
        endpoint_time: float,
        completed_dt: float,
        capture: Callable[..., Any] | None = None,
        joint_removal: npt.NDArray[np.bool_] | None = None,
    ) -> ContactTopologyInterval:
        """Stage a centered topology motion or an approved removal joint.

        Centered events complete motion on the old boundary. A geometric
        joint instead carries the valid left spring budget and
        complete-pair work to the post-removal endpoint; no old-boundary
        right force is fabricated. CellTransactions owns rollback of both
        contracts. No velocity kick occurs here, and a second event at one
        endpoint consumes no interval.
        """
        from .topology import ContactTopologyInterval, CoupledRemovalState, pair_force_work

        comm = self.engine.comm if self.engine is not None else None
        with ds.collective_phase(comm, "contact topology motion staging"):
            if not self.supports_topology_split() or self._topology_motion is not None:
                raise RuntimeError("unsupported or nested contact topology motion")
            if not math.isfinite(float(endpoint_time)):
                raise ValueError("non-finite contact topology clock")
            dt = float(completed_dt)
            if not math.isfinite(dt) or dt < 0.0:
                raise ValueError("invalid completed topology interval")
            joint = None
            if joint_removal is not None:
                before = np.asarray(self.cells.array > 0.0, dtype=bool)
                approved = np.asarray(joint_removal)
                if approved.dtype != np.dtype(bool) or approved.shape != before.shape:
                    raise ValueError("joint removal needs the approved local cell mask")
                before, approved = before.copy(), (approved & before).copy()
                before.flags.writeable = approved.flags.writeable = False
                joint = (before, approved)
            coordinates = self.reference_coords() + as_array(self.displacement.vec).reshape(3, -1).T
            previous = (
                self.engine.previous_mesh_coords
                if self.engine is not None
                else self.state.prev_coords[0]
            )
            delta = np.zeros_like(coordinates) if previous is None else coordinates - previous
            if not np.all(np.isfinite(delta)):
                raise FloatingPointError("non-finite topology displacement")
            # The uncoupled mixed-boundary quadrature and geometric-joint
            # endpoint SUM consume this detached layout. Coupled events
            # retain the whole-RHS EventKick.
            increment = delta.T.copy().ravel() if capture is None or joint is not None else None
        if joint is not None and increment is not None:
            # There is no admissible old right endpoint when a cell folds
            # in the completed interval. Carried spring history and
            # per-pair passive-transfer caps supply the storage budget. The
            # token's left_storage scalar is provenance, not an evaluated
            # old force or cap. The token owns the omitted interval work,
            # charged exactly once after the actual approved boundary
            # removal has been checked.
            work: tuple[tuple[int, int, Fraction], ...] | None = pair_force_work(self, increment)
            with ds.collective_phase(comm, "joint removal history staging"):
                boundary = None if self.engine is None else self.engine._native_boundary
                if self.engine is not None and boundary is None:
                    raise RuntimeError("joint removal requires an initialized contact controller")
                if self._topology_endpoint is not None:
                    raise RuntimeError("joint removal has an unconsumed topology endpoint")
                if previous is None:
                    raise RuntimeError("joint removal needs the valid left contact endpoint")
                left = np.asarray(previous).copy()
                left.flags.writeable = False
                energy = float(self.accounting.last_diag.get("stored_contact_energy", 0.0))
                if not math.isfinite(energy) or energy < 0.0:
                    raise FloatingPointError("joint removal needs finite nonnegative left storage")
                removal = CoupledRemovalState(*joint, left, energy)
                increment.flags.writeable = False
                pending: list[_Publication] = []
                next_coordinates = coordinates.copy()
                motion = ContactTopologyInterval(
                    int(endpoint_step),
                    float(endpoint_time),
                    dt,
                    increment,
                    as_array(self.history_force).copy(),
                    work,
                    None,
                    self.deletion_note,
                    removal,
                )
            if self.engine is not None and boundary is not None:
                from dataclasses import replace

                controller = boundary.controller.joint_removal_endpoint(coordinates)
                with ds.collective_phase(comm, "joint removal controller publication"):
                    next_boundary = replace(boundary, controller=controller)
                # No rank publishes a new owner or opens a queue until
                # every rank has staged its replacement successfully.
                self.engine._native_boundary = next_boundary
                self.engine.previous_mesh_coords = next_coordinates
            else:
                self.state.prev_coords[0] = next_coordinates
            self._topology_publications = pending
            self._topology_motion = motion
            return motion
        del coordinates, delta
        moved = self._topology_has_moved()
        with ds.collective_phase(comm, "contact topology motion preparation"):
            self._topology_publications = []
            if self._topology_endpoint is not None:
                endpoint = self._topology_endpoint
                if (
                    moved
                    or endpoint.step != int(endpoint_step)
                    or endpoint.time != float(endpoint_time)
                ):
                    raise RuntimeError("topology endpoint superseded before consumption")
                self._topology_endpoint = None
            if moved:
                self.prepare_step(endpoint_step)
        _ev = _event_timers.ACTIVE
        if moved:
            if _ev is not None:
                _ev.stats_open(getattr(self.engine, "stats", None))
            diag = self.evaluate(
                max(dt, 1e-30), do_viz=False, step=endpoint_step, time=endpoint_time
            )
            if _ev is not None:
                _ev.stats_close(getattr(self.engine, "stats", None), "begin")
                _ev.mark("begin evaluate")
        with ds.collective_phase(comm, "contact topology completed motion"):
            if moved:
                self._book_topology_endpoint(
                    diag, step=endpoint_step, time=endpoint_time, phase="topology_motion"
                )
            force_minus = as_array(self.history_force).copy() if capture is None else None
        # A coupled old-force half-kick uses the old boundary over this
        # half interval; mixed-boundary Q/G do not describe that
        # integrator.
        kick = (
            None
            if capture is None
            else capture(
                step=endpoint_step,
                time=endpoint_time,
                dt=dt,
                contact_rows=(diag.get("knode_acc"), diag.get("cnode_acc")) if moved else None,
            )
        )
        if _ev is not None and capture is not None:
            _ev.mark("begin capture")
        with ds.collective_phase(comm, "contact topology force authority"):
            if capture is not None:
                from imppy.regncontrol.runtime import EventKick

                if (
                    not isinstance(kick, EventKick)
                    or kick.step != int(endpoint_step)
                    or kick.time != float(endpoint_time)
                    or kick.dt != dt
                ):
                    raise RuntimeError("coupled topology handoff lacks its whole-force receipt")
        work = pair_force_work(self, increment) if kick is None else None  # type: ignore[arg-type]
        if _ev is not None and kick is None:
            _ev.mark("begin pair work")
        with ds.collective_phase(comm, "contact topology motion receipt"):
            motion = ContactTopologyInterval(
                int(endpoint_step),
                float(endpoint_time),
                dt,
                increment,
                force_minus,
                work,
                kick,
                self.deletion_note,
            )
        self._topology_motion = motion
        return motion

    def finish_topology_motion(
        self,
        motion: ContactTopologyInterval,
        *,
        endpoint_step: int,
        endpoint_time: float,
        completed_dt: float,
        monitor: Callable[..., Any],
    ) -> PrepassBound:
        """Evaluate the exposed boundary and close its event, exactly once.

        A new hard-deletion receipt activates the irreversible offset
        transfer and joint normal/tangential spring loss. The raw signed
        event remarks remain visible; only their unexplained remainder
        enters numerical gross. Other topology changes retain their
        existing event accounting. Zero-motion transport/return is never
        physical sliding friction. A coupled split kick retains the old
        force over the preceding half. Other callers use the mixed-boundary
        endpoint force, retaining its signed work correction and absolute
        pair-work check. Geometric joints use the ordinary new-force kick:
        their zero-motion passive transfer consumes the left spring budget,
        and the separately charged absorbed left/new trapezoid completes
        the joint work identity.
        """
        from .accounting import reclassify_topology_return
        from .topology import (
            BookedContactEndpoint,
            local_material_removal,
            pair_force_work,
            pair_joint_work,
            pair_quadrature_gross,
            positive_sum_bound,
            quadrature_work,
        )

        comm = self.engine.comm if self.engine is not None else None
        with ds.collective_phase(
            comm, "contact topology event preparation", max_count=1
        ) as actual_removal:
            if (
                motion is None
                or motion is not self._topology_motion
                or motion.step != int(endpoint_step)
                or motion.time != float(endpoint_time)
                or motion.dt != float(completed_dt)
            ):
                raise RuntimeError("contact topology motion token or clock mismatch")
            self.prepare_step(endpoint_step)
            dt = max(float(completed_dt), 1e-30)
            actual_removal[0] = local_material_removal(
                motion,
                self.deletion_note,
                self.cells,
                step=endpoint_step,
                serial=self.engine is None,
            )
        if motion.joint_removal is not None and not actual_removal[0]:
            raise RuntimeError("joint removal needs an actual globally confirmed material deletion")
        # The next live call reuses this endpoint, including any requested
        # VTK fields. The token authorizes this deliberate second zero-X
        # stage; ordinary repeated calls retain their existing
        # double-advance warning.
        warned = self.state.recall_warned[0]
        self.state.recall_warned[0] = True
        _ev = _event_timers.ACTIVE
        if _ev is not None:
            _ev.stats_open(getattr(self.engine, "stats", None))
        try:
            diag = self.evaluate(
                dt,
                do_viz=bool(getattr(self.cfg.output, "vtk", False)),
                step=endpoint_step,
                time=endpoint_time,
                removal_event=bool(actual_removal[0]),
            )
        finally:
            self.state.recall_warned[0] = warned
        if _ev is not None:
            _ev.stats_close(getattr(self.engine, "stats", None), "finish")
            _ev.mark("finish evaluate")
        if motion.kick is None:
            post_work = pair_force_work(self, motion.increment)  # type: ignore[arg-type]
            if motion.joint_removal is None:
                local_pair_gross = pair_quadrature_gross(self, motion.pair_work, post_work)  # type: ignore[arg-type]
            else:
                _, local_pair_gross = pair_joint_work(self, motion.pair_work, post_work)  # type: ignore[arg-type]
            if _ev is not None:
                _ev.mark("finish work")
        with ds.collective_phase(comm, "contact topology force quadrature"):
            reclassify_topology_return(diag)
            post_record = self._pending_record
            self._book_topology_endpoint(
                diag, step=endpoint_step, time=endpoint_time, phase="topology_event"
            )
            if motion.kick is None:
                # The actual assembled force prices signed work. Geometric
                # joints use the endpoint sum; ordinary motion uses their
                # difference.
                owned = None if self.engine is None else self.engine.part.mesh.owned_vertices
                local = quadrature_work(
                    motion.force_minus,  # type: ignore[arg-type]
                    as_array(self.history_force),
                    motion.increment,  # type: ignore[arg-type]
                    owned=owned,
                    sum_endpoints=motion.joint_removal is not None,
                )
        quadrature = 0.0  # no mixed-boundary work is applied by the split kick
        if motion.kick is None:
            quadrature, pair_gross = map(
                float, ds.reduce_sum(comm, np.asarray([local, local_pair_gross]))
            )
        with ds.collective_phase(comm, "contact topology endpoint publication"):
            if motion.kick is None:
                pair_gross = positive_sum_bound(pair_gross, 1 if comm is None else comm.size)
                self.accounting.book_topology_quadrature(
                    quadrature,
                    pair_gross=pair_gross,
                    energy_transfers=self.energy_transfers,
                    step=endpoint_step,
                    time=endpoint_time,
                    initial_energy=self.initial_energy,
                    stored=float(diag.get("stored_contact_energy", 0.0)),
                )
            bound = PrepassBound(
                float(diag.get("dt_pair_min", 1e9)),
                diag.get("knode_acc"),  # type: ignore[arg-type]
                self.mass,
                diag.get("cnode_acc"),
            )
            self._topology_endpoint = BookedContactEndpoint.after_booking(
                endpoint_step, endpoint_time, diag, post_record
            )
        self._topology_motion = None
        monitor(
            f"# CONTACT_TOPOLOGY t={endpoint_time:.9e} step={endpoint_step} "
            f"quadrature_J={quadrature:.9e} dt_pair_min={bound.dt_pair_min:.9e} "
            f"joint_motion_removal={int(motion.joint_removal is not None)}\n"
        )
        return bound

    def complete_endpoint(
        self, dt_prev: float, *, step: int, time: float, initial_energy: float
    ) -> dict[str, Any] | None:
        """Consume the accepted displacement; no kick, power or impulse.

        Caller must establish a committed state. Distributed movement is
        globally agreed by the engine; a local slave count never gates this
        call.
        """
        if self.engine is not None:
            _contact_endpoint_moved = self.engine.has_moved(as_array(self.displacement.vec))
        elif self.state.prev_coords[0] is not None:
            _xc_end = (
                self.setup.ref_coords
                + as_array(self.displacement.vec).reshape(3, self.setup.n_verts).T
            )
            _du_end = _xc_end - self.state.prev_coords[0]
            _contact_endpoint_moved = bool(np.all(np.isfinite(_du_end)) and np.any(_du_end != 0.0))
        else:
            _contact_endpoint_moved = False
        if _contact_endpoint_moved:
            self.velocity.vec.data = self.vel_half
            _contact_end = self.evaluate(max(dt_prev, 1e-30), do_viz=False, step=step, time=time)
            if self.engine is not None:
                self.distributed_counts["endpoint_call"] = 1  # type: ignore[index]
            self.publish(_contact_end)
            self.accounting.book_terminal(
                _contact_end,
                energy_transfers=self.energy_transfers,
                step=step,
                time=time,
                initial_energy=initial_energy,
                h_contact=self.setup.h_contact,
            )
            self._book_membership(_contact_end)
            # the terminal evaluation's rows are booked like a step's:
            # book_terminal books its evidence (_book_evidence: the deact
            # lanes, switch, rev_rejected_by, offset_max) into run_status;
            # labelled terminal, not retried
            self._consume_record(step, time, max(dt_prev, 1e-30), terminal=True)
            self.trace_event(_contact_end, phase="terminal", step=step, time=time)
            return _contact_end
        return None
