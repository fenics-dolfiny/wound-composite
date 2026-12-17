"""Contact topology: boundary publishing, endpoint handoff, local rollback.

CellTransactions separately snapshots physical contact history, topology,
accounting and native controllers. These helpers complement that snapshot
with published arrays, runtime counters and optional, not-yet-published
observations. Work receipts route only event scalars and fresh displacement
fields. Rollback snapshots never copy a communicator or file handle.
Boundary publishers update existing containers; their caller owns
pair-history changes and work booking.
"""

import copy
import math
import operator
from collections.abc import Callable, Iterator, Set
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
import numpy.typing as npt

from imppy.contact.record import append_surface_lifecycle
from imppy.contact.surface import element_centres, face_share_arrays, owner_arrays
from imppy.fem.fields import as_array
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from imppy.contact.distributed.solver import DistributedContact
    from imppy.contact.membership import TopologyCells
    from imppy.contact.record import ContactRecord
    from imppy.contact.runtime import ContactRuntime
    from imppy.contact.setup import ContactSetup, ContactTopology
    from imppy.contact.state import ContactState
    from imppy.contact.surface import ActiveSurface, FaceAdjacency
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import ArrayVector
    from imppy.regncontrol.runtime import EventKick
    from imppy.tools.contact_capture_runtime import CaptureObserver

_BODY_CELL_TOPOLOGY: "list[tuple[FaceAdjacency, TopologyCells] | None]" = [None, None]


def update_physical_boundary(topo: "ContactTopology", boundary: "ActiveSurface", body: int) -> bool:
    """Publish physical loops/owners and invalidate their feature cache."""
    if boundary.physical_loops != topo.feature_surfaces[body]:
        topo.feature_surfaces[body] = boundary.physical_loops
        topo.feature_owners[body] = boundary.physical_owner
        topo.feature_cache.clear()
        return True
    return False


def publish_rebuilt_surface(
    topo: "ContactTopology",
    setup: "ContactSetup",
    boundary: "ActiveSurface",
    adjacency: "FaceAdjacency",
    *,
    body: int,
    added: npt.NDArray[np.int64],
    step: int,
    record: list[Any] | None = None,
    history_rows: list[tuple[float, ...]] | None = None,
    slave_zone: Set[int] | None = None,
) -> None:
    """Publish a body's selected boundary after history changes complete.

    Body 0 is the plate (forward master/reverse slave); body 1 is the
    projectile. Role-specific face tables remain explicit. Slave
    membership, lifecycle rows and reference measures share one ordered
    update, retaining container aliases and any orphan's frozen area. The
    caller has already checked removed owners.
    """
    if record is not None and history_rows is None:
        raise ValueError("surface lifecycle recording requires a history row list")
    if body == 0:
        topo.master_el_verts[:] = [list(loop) for loop in boundary.loops]
        topo.master_el_verts_ord[0] = [list(loop) for loop in boundary.loops]
        topo.master_neighbors[0] = None
        topo.master_ring_ordered[0] = None
        topo.fast_static[0] = None
        topo.face_connectivity[0] = None
        topo.owner_plate[0] = owner_arrays(boundary.loops, boundary.owner, adjacency.el_verts)
        topo.owner_el_plate[0] = np.asarray(boundary.owner, dtype=np.int64)
        topo.face_shares_plate[0] = face_share_arrays(
            boundary.loops,
            setup.ref_coords,
            oriented=True,
            owner_centre=element_centres(boundary.owner, adjacency.el_verts, setup.ref_coords),
            immutable=True,
        )
        nodes = topo.plate_slave_nodes
        has_slaves = setup.reverse_pass
    elif body == 1:
        topo.bullet_surf_faces[:] = [list(loop) for loop in boundary.loops]
        topo.bullet_master_el_verts[:] = (
            [list(loop) for loop in boundary.loops] if setup.reverse_search else []
        )
        topo.fast_static[0] = None
        topo.face_connectivity[1] = None
        topo.owner_bullet[0] = (
            owner_arrays(boundary.loops, boundary.owner, adjacency.el_verts)
            if setup.reverse_search
            else (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
            )
        )
        topo.owner_el_bullet[0] = (
            np.asarray(boundary.owner, dtype=np.int64)
            if setup.reverse_search
            else np.zeros(0, dtype=np.int64)
        )
        topo.owner_el_bsurf[0] = np.asarray(boundary.owner, dtype=np.int64)
        topo.face_shares_bullet[0] = face_share_arrays(
            boundary.loops,
            setup.ref_coords,
            oriented=True,
            owner_centre=element_centres(boundary.owner, adjacency.el_verts, setup.ref_coords),
            immutable=True,
        )
        nodes = topo.slave_nodes
        has_slaves = setup.forward_pass
    else:
        raise ValueError("surface publication requires plate body 0 or projectile body 1")
    retained = topo.retained_slaves[body]
    previous = set(int(node) for node in nodes) if record is not None else None
    nodes[:] = sorted(
        set(int(node) for node in boundary.nodes if slave_zone is None or int(node) in slave_zone)
        | set(retained)
    )
    if record is not None:
        assert history_rows is not None and previous is not None
        append_surface_lifecycle(
            record,
            history_rows,
            step,
            pair_pass=body,
            slave_pass=1 - body,
            current_slaves=nodes if has_slaves else None,
            previous_slaves=previous,
            added_faces=added,
            loops=boundary.loops,
        )
    areas = topo.plate_slave_trib_area if body == 0 else topo.slave_trib_area
    areas.clear()
    areas.update(
        {
            int(node): float(area)
            for node, area in boundary.trib_area.items()
            if slave_zone is None or int(node) in slave_zone
        }
    )
    areas.update({node: area for node, (area, _) in retained.items()})
    reference = topo.A_ref_plate if body == 0 else topo.A_ref_bullet
    reference[:] = 0.0
    for node, area in boundary.trib_area.items():
        if slave_zone is None or int(node) in slave_zone:
            reference[int(node)] = float(area)
    for node, (area, _) in retained.items():
        reference[node] = area


def body_membership_cells(topo: "ContactTopology", body: int) -> "TopologyCells | None":
    """Complete immutable cell rows of one body, cached per adjacency.

    Contact-face eligibility cannot define this domain: excluded boundary
    faces and interior cells still carry material. Activity is applied by
    the current membership query, independently of this topology cache.
    """
    adjacency = topo.adjacency
    if adjacency is None:
        return topo.reverse_cells if body == 1 else None
    cached = _BODY_CELL_TOPOLOGY[body]
    if cached is None or cached[0] is not adjacency:
        ids = np.flatnonzero(np.asarray(adjacency.el_body) == body)
        vertices = np.full((len(ids), 8), -1, dtype=np.int64)
        counts = np.empty(len(ids), dtype=np.int32)
        for row, element in enumerate(ids):
            corners = adjacency.el_verts[element]
            vertices[row, : len(corners)] = corners
            counts[row] = len(corners)
        for values in (ids, vertices, counts):
            values.setflags(write=False)
        _BODY_CELL_TOPOLOGY[body] = cached = (adjacency, (ids, vertices, counts))
    return cached[1]


@dataclass(frozen=True, slots=True)
class BookedContactEndpoint:
    """Already-accounted endpoint; incremental work is zeroed for reuse."""

    step: int
    time: float
    diag: dict
    record: (
        tuple[int, dict[str, npt.NDArray[np.float64]], None, list[tuple[int, ...] | None] | None]
        | None
    ) = None

    @classmethod
    def after_booking(
        cls,
        step: int,
        time: float,
        diag: dict[str, float],
        post_record: tuple[
            int,
            dict[str, npt.NDArray[np.float64]],
            Callable[[npt.NDArray[np.int64]], npt.NDArray[np.float64]] | None,
            list[tuple[int, ...] | None] | None,
        ]
        | None,
    ) -> "BookedContactEndpoint":
        """Detach diagnostics for reuse; keep borrowed force-pair rows."""
        cached = copy.deepcopy(diag)
        for key in (
            "released_E",
            "released_Et",
            "area_remark",
            "weight_remark",
            "weight_n_remark",
            "weight_t_remark",
            "onset_weight",
            "fric_power",
            "fric_dD_sum",
            "damp_power",
            "damp_work",
        ):
            cached[key] = 0.0
        cached["_topology_reuse"] = True
        force_record = (
            None
            if post_record is None
            else (post_record[0], {"pair": post_record[1]["pair"]}, None, post_record[3])
        )
        return cls(int(step), float(time), cached, force_record)


@dataclass(frozen=True, slots=True)
class CoupledRemovalState:
    """Approved cell removal and its left contact endpoint, not a joint."""

    before: np.ndarray
    approved: np.ndarray
    left_coordinates: np.ndarray
    left_storage: float  # provenance; individual passive-transfer caps remain the storage authority


@dataclass(frozen=True, slots=True)
class ContactTopologyInterval:
    """Completed-interval operands consumed by a boundary change."""

    step: int
    time: float
    dt: float
    increment: np.ndarray | None  # uncoupled quadrature or geometric-joint endpoint SUM
    force_minus: np.ndarray | None
    pair_work: tuple | None = None
    kick: "EventKick | None" = None
    deletion_before: tuple[int, npt.NDArray[np.int64], int | None] | None = (
        None  # old hard-deletion receipt, to reject same-clock reuse
    )
    joint_removal: CoupledRemovalState | None = None


def local_material_removal(
    motion: "ContactTopologyInterval",
    note: tuple[int, npt.NDArray[np.int64], int | None] | None,
    cells: "CellActivity",
    *,
    step: int,
    serial: bool,
) -> float:
    """Check approved removal and return its local 0/1 agreement value.

    Identity distinguishes a fresh receipt from an earlier same-clock
    event. MPI receipt indices retain their producer numbering; native
    domains check them.
    """
    if motion.joint_removal is not None:
        before, approved = motion.joint_removal.before, motion.joint_removal.approved
        after = cells.array > 0.0
        if (
            before.shape != after.shape
            or np.any(after & ~before)
            or not np.array_equal(before & ~after, approved)
        ):
            raise RuntimeError("joint removal differs from its approved material deletion")
    if note is not None and note is not motion.deletion_before:
        if note[0] != int(step) - 1 or (serial and note[2] not in (note[0], int(step))):
            raise RuntimeError("material removal receipt has a different completed clock")
        removed = note[1]
        if serial and (
            np.any(removed < 0)
            or np.any(removed >= len(cells.array))
            or np.any(cells.array[removed] != 0.0)
        ):
            raise RuntimeError("material removal receipt contains a present cell")
        return float(len(removed) > 0)
    return 0.0


def _relative_work(
    rows: list[tuple[int, npt.NDArray[np.float64]]],
    displacement: npt.NDArray[np.float64],
    source: int,
) -> Fraction:
    """Exact represented-input -F.D/2 about a translating source origin.

    Keep original normal/tangent components separate until contraction.
    Even finite rounded half-works can hide a small force change at
    subtraction. This dyadic arithmetic is confined to actual topology
    handoffs.
    """
    anchor = displacement[source]
    return sum(
        (
            -(Fraction(float(f)) / 2) * (Fraction(float(d)) - Fraction(float(a)))
            for node, force in rows
            for f, d, a in zip(force, displacement[node], anchor)
        ),
        Fraction(0),
    )


def pair_force_work(
    runtime: "ContactRuntime", increment: npt.ArrayLike
) -> tuple[tuple[int, int, Fraction], ...]:
    """Return event-private work by physical source before history erasure.

    Complete normal and tangential maps include the spin-anchor reactions.
    Each endpoint owns its compact numbering. Only sparse displacement
    fields are fetched, and only at an actual topology handoff; ordinary
    calls do no work here. Returned scalars own their storage, unlike
    borrowed fetch rows.
    """
    engine = runtime.engine
    comm = None if engine is None else engine.comm
    with ds.collective_phase(comm, "topology pair force maps"):
        delta = np.asarray(increment)
        if (
            np.iscomplexobj(delta)
            or delta.dtype != np.dtype(float)
            or delta.ndim != 1
            or delta.size % 3
            or not np.all(np.isfinite(delta))
        ):
            raise ValueError("pair quadrature requires finite component-major displacement")
        n = delta.size // 3
        if engine is None:
            nodes = np.arange(n, dtype=np.int64)
            hosts = np.zeros(n, dtype=np.int64)
        else:
            if n != len(engine.part.mesh.vertex_ids):
                raise ValueError("pair quadrature displacement differs from physical partition")
            nodes = engine.nodes
            hosts = np.asarray(
                [operator.index(engine.metadata[int(g)][0]) for g in nodes], dtype=np.int64
            )
        count = len(nodes)
        pairs: dict[int, list[tuple[int, npt.NDArray[np.float64]]]] = {}

        def index(value: int) -> int:
            value = operator.index(value)
            if not 0 <= value < count:
                raise ValueError("pair quadrature force map has an invalid compact node")
            return value

        def append(source: int, mapping: dict[int, npt.NDArray[np.float64]]) -> None:
            source = index(source)
            rows = pairs.setdefault(source, [])
            for node, raw in mapping.items():
                force = np.asarray(raw)
                if (
                    force.shape != (3,)
                    or force.dtype != np.dtype(float)
                    or not np.all(np.isfinite(force))
                ):
                    raise ValueError("pair quadrature needs finite three-component forces")
                rows.append((index(node), force))

        for source, mapping in runtime.state.normal_force_prev.items():
            append(source, mapping)
        for (source, _face), mapping in runtime.state.ft_nodal_prev.items():
            append(source, mapping)
    local = delta.reshape(3, n).T
    if engine is None:
        displacement = local
    else:
        # The existing owner route admits all ranks and packs fresh fields.
        # Do not put an enclosing local failure phase around a collective.
        displacement = engine._fetch_fields(nodes, hosts, local, phase="features")
    with ds.collective_phase(comm, "topology pair work contraction"):
        return tuple(
            (int(nodes[source]), int(hosts[source]), _relative_work(rows, displacement, source))
            for source, rows in sorted(pairs.items())
        )


def _pair_work_totals(
    runtime: "ContactRuntime",
    before: tuple[tuple[int, int, Fraction], ...],
    after: tuple[tuple[int, int, Fraction], ...],
    *,
    joint: bool = False,
) -> tuple[float, ...]:
    """Signed and absolute complete-pair work after physical-owner routing.

    The physical source identity survives face changes and task migration.
    Old/new phase counts detect duplicate custody, including on an empty
    root. Component and action/reaction work cancel before the absolute
    value.
    """
    engine = runtime.engine
    comm = None if engine is None else engine.comm
    with ds.collective_phase(comm, "topology pair owner preparation"):
        if before is None:
            raise RuntimeError("topology motion has no pair-work receipt")
        batches: list[list[tuple[int, int, Fraction]]] = [
            [] for _ in range(1 if comm is None else comm.size)
        ]
        seen = set()
        for phase, collection in enumerate((before, after)):
            for source, host, work in collection:
                source, host = operator.index(source), operator.index(host)
                if (
                    source < 0
                    or host < 0
                    or host >= (1 if comm is None else comm.size)
                    or not isinstance(work, Fraction)
                ):
                    raise ValueError("invalid topology pair-work receipt")
                if (source, phase) in seen:
                    raise ValueError("duplicate topology pair custody")
                seen.add((source, phase))
                batches[host].append((source, phase, work))
    if comm is not None:
        # The old and new task custodians need not coincide. Sparse exact
        # scalar receipts meet at the physical FEM owner, including when
        # the coordinator has no geometry. No global force/coordinate
        # gather.
        batches = comm.alltoall(batches)
        ds.COMMUNICATION.mpi["alltoall"] += 1
    with ds.collective_phase(comm, "topology pair owner contraction"):
        exact: dict[int, list[Fraction]]
        exact, received = {}, set()
        for batch in batches:
            for source, phase, work in batch:
                if engine is not None:
                    local = engine.local_of.get(source)
                    if local is None or not engine.part.mesh.owned_vertices[local]:
                        raise ValueError("topology pair receipt reached a non-owner")
                elif source >= runtime.setup.n_verts:
                    raise ValueError("topology pair receipt has no physical source")
                if (source, phase) in received:
                    raise ValueError("duplicate topology pair custody")
                received.add((source, phase))
                row = exact.setdefault(source, [Fraction(0), Fraction(0)])
                row[phase] = work
        terms = [row[1] + row[0] if joint else row[1] - row[0] for row in exact.values()]
        signed = sum(terms, Fraction(0))
        gross = sum(map(abs, terms), Fraction(0))
        try:
            result = float(gross)
            value = float(signed)
        except OverflowError as exc:
            raise FloatingPointError("topology pair gross exceeds finite range") from exc
        if Fraction(result) < gross:
            result = math.nextafter(result, math.inf)
        if not math.isfinite(result) or not math.isfinite(value):
            raise FloatingPointError("non-finite topology pair gross")
        return value, result


def pair_quadrature_gross(
    runtime: "ContactRuntime",
    before: tuple[tuple[int, int, Fraction], ...],
    after: tuple[tuple[int, int, Fraction], ...],
) -> float:
    """Sum |w_plus-w_minus| for the non-joint mixed-boundary quadrature."""
    return _pair_work_totals(runtime, before, after)[1]


def pair_joint_work(
    runtime: "ContactRuntime",
    before: tuple[tuple[int, int, Fraction], ...],
    after: tuple[tuple[int, int, Fraction], ...],
) -> tuple[float, ...]:
    """Relative complete-pair endpoint SUM and its objective gross metric.

    Source-relative action/reaction and frame-anchor work is combined
    before absolute values. Its signed audit value omits represented
    net-force roundoff under common translation; the actual assembled
    endpoint SUM in quadrature_work supplies the separate signed energy
    authority.
    """
    return _pair_work_totals(runtime, before, after, joint=True)


def positive_sum_bound(value: float, count: int) -> float:
    """Outward bound after an IEEE SUM of nonnegative owner receipts.

    Any reduction tree has at most count-1 additions per leaf. Its retained
    coefficient is at least 1-(count-1)*2**-53. This denominator is exactly
    representable; the next float encloses the division's rounding.
    Positive subnormal sums are exact multiples of the smallest stored
    value.
    """
    count = operator.index(count)
    if not 1 <= count <= 2**53 or not math.isfinite(value) or value < 0.0:
        raise ValueError("invalid nonnegative topology work reduction")
    if value == 0.0 or count == 1:
        return value
    result = math.nextafter(value / (1.0 - (count - 1) * 2.0**-53), math.inf)
    if not math.isfinite(result):
        raise FloatingPointError("topology work bound exceeds finite range")
    return result


def quadrature_work(
    before: npt.NDArray[np.float64],
    after: npt.NDArray[np.float64],
    increment: npt.NDArray[np.float64],
    *,
    owned: npt.ArrayLike | None = None,
    sum_endpoints: bool = False,
) -> float:
    """Finite owned work: difference quadrature, or the joint endpoint SUM.

    Preserve the ordinary difference/product followed by fsum. Exceptional
    range replay uses the original finite operands, including when a tiny
    intermediate underflows before the final work becomes representable. An
    unrepresentable local result refuses; MPI callers own subsequent
    failure agreement and signed scalar reduction. A correction magnitude
    belongs after the global reduction, not before cancellation of balanced
    force work across components or physical owners.
    """
    values = (before, after, increment)
    if any(np.iscomplexobj(value) for value in values):
        raise ValueError("topology quadrature requires real vectors")
    try:
        first, last, delta = (np.asarray(value, dtype=float) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("topology quadrature requires real vectors") from exc
    if first.ndim != 1 or last.shape != first.shape or delta.shape != first.shape or first.size % 3:
        raise ValueError("topology quadrature component-major vector layout differs")
    if not all(np.all(np.isfinite(value)) for value in (first, last, delta)):
        raise FloatingPointError("non-finite topology quadrature input")
    nv = first.size // 3
    if owned is not None:
        mask = np.asarray(owned)
        if mask.shape != (nv,) or mask.dtype != np.dtype(bool):
            raise ValueError("topology quadrature requires a boolean vertex ownership mask")
        first, last, delta = (
            value.reshape(3, nv)[:, mask].ravel() for value in (first, last, delta)
        )
    try:
        with np.errstate(over="ignore", invalid="ignore", under="raise"):
            terms = (-0.5 * (last + first if sum_endpoints else last - first)) * delta
    except FloatingPointError:
        terms = None
    if terms is not None and np.all(np.isfinite(terms)):
        try:
            result = math.fsum(map(float, terms))
        except (OverflowError, ValueError):
            result = math.nan
        if math.isfinite(result):
            return result
    exact = Fraction(0)
    for a, b, d in zip(first, last, delta):
        term = (
            (
                (-Fraction(float(a)) - Fraction(float(b)))
                if sum_endpoints
                else (Fraction(float(a)) - Fraction(float(b)))
            )
            * Fraction(float(d))
            / 2
        )
        exact += term
    try:
        result = float(exact)
    except OverflowError as exc:
        raise FloatingPointError("topology quadrature exceeds finite local range") from exc
    if not math.isfinite(result):
        raise FloatingPointError("topology quadrature exceeds finite local range")
    return result


_VALUES = (
    "last_evaluated_step",
    "failure",
    "initial_energy",
    "deletion_note",
    "membership_cum",
    "inside_nearest_cum",
    "forward_query_cum",
    "forward_query_measured",
    "rim_cum",
    "rim_measured",
    "membership_measured",
    "distributed_counts",
    "_pending_record",
    "_pending_witness",
    "_cell_keys",
    "_topology_endpoint",
    "_topology_motion",
    "_topology_publications",
)


def _restore_value(current: object, value: object) -> object:
    """Restore compatible containers in place and replace other values."""
    if isinstance(current, dict) and isinstance(value, dict):
        for key in tuple(current):
            if key not in value:
                del current[key]
        for key, item in value.items():
            current[key] = _restore_value(current.get(key), item)
        return current
    if isinstance(current, list) and isinstance(value, list):
        shared = min(len(current), len(value))
        for index in range(shared):
            current[index] = _restore_value(current[index], value[index])
        current[shared:] = value[shared:]
        return current
    if isinstance(current, set) and isinstance(value, set):
        current.clear()
        current.update(value)
        return current
    if (
        isinstance(current, np.ndarray)
        and isinstance(value, np.ndarray)
        and current.shape == value.shape
        and current.dtype == value.dtype
    ):
        current[...] = value
        return current
    return value


def _observer_slots(observer: "CaptureObserver") -> Iterator[str]:
    for cls in type(observer).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name not in ("runtime", "__dict__", "__weakref__") and hasattr(observer, name):
                yield name


class ContactSnapshot(TypedDict):
    """Reusable before-images paired with their live owners."""

    arrays: list[tuple["ArrayVector", npt.NDArray[np.float64], str | None]]
    values: dict[str, object]
    absent: tuple[str, ...]
    record: tuple["ContactRecord | None", dict[str, object] | None]
    observer: tuple["CaptureObserver | None", dict[str, object] | None]
    engine_record: tuple["DistributedContact | None", dict[str, object] | None]
    geometry: tuple[tuple[dict[str, float], dict[str, float]], ...]


def snapshot_runtime(runtime: "ContactRuntime") -> ContactSnapshot:
    """Snapshot local event side effects, keeping live owner handles."""
    vectors = []
    for vector in (
        getattr(runtime, "force", None),
        getattr(runtime, "history_force", None),
        getattr(getattr(runtime, "velocity", None), "vec", None),
    ):
        if vector is not None:
            vectors.append(vector)
    viz = getattr(runtime, "visualization", None)
    for name in ("penH1", "maskH1", "reactH1"):
        field = getattr(viz, name, None)
        if field is not None:
            vectors.append(field.vec)
    arrays = []
    for vector in vectors:
        status = vector.GetParallelStatus() if hasattr(vector, "GetParallelStatus") else None
        arrays.append((vector, as_array(vector).copy(), status))
    values = copy.deepcopy(
        {name: getattr(runtime, name) for name in _VALUES if hasattr(runtime, name)}
    )
    record = getattr(runtime, "record", None)
    observer = getattr(runtime, "capture_observer", None)
    engine = getattr(runtime, "engine", None)
    counters = runtime.geometry_counters() if hasattr(runtime, "geometry_counters") else ()
    return dict(
        arrays=arrays,
        values=values,
        absent=tuple(name for name in _VALUES if not hasattr(runtime, name)),
        record=(record, None if record is None else copy.deepcopy(record.__dict__)),
        observer=(
            observer,
            None
            if observer is None
            else copy.deepcopy(
                {name: getattr(observer, name) for name in _observer_slots(observer)}
            ),
        ),
        engine_record=(
            engine,
            None if engine is None else copy.deepcopy(getattr(engine, "record_rows", None)),
        ),
        geometry=tuple((counter, copy.deepcopy(counter)) for counter in counters),
    )


def restore_runtime(runtime: "ContactRuntime", snapshot: ContactSnapshot) -> None:
    """Restore an event snapshot locally; it remains reusable."""
    for vector, saved, status in snapshot["arrays"]:
        as_array(vector)[:] = saved
        if status is not None:
            if not hasattr(vector, "SetParallelStatus"):
                raise TypeError("vector cannot restore its saved parallel status")
            vector.SetParallelStatus(status)
    for name, value in copy.deepcopy(snapshot["values"]).items():
        setattr(runtime, name, _restore_value(getattr(runtime, name, None), value))
    for name in snapshot["absent"]:
        if hasattr(runtime, name):
            delattr(runtime, name)
    record, record_values = snapshot["record"]
    runtime.record = record
    if record is not None:
        _restore_value(record.__dict__, copy.deepcopy(record_values))
    observer, observer_values = snapshot["observer"]
    runtime.capture_observer = observer
    if observer is not None:
        if observer_values is None:
            raise ValueError("contact snapshot lacks capture observer state")
        for name, value in copy.deepcopy(observer_values).items():
            setattr(observer, name, _restore_value(getattr(observer, name, None), value))
    engine, rows = snapshot["engine_record"]
    if engine is not None:
        engine.record_rows = copy.deepcopy(rows)
    for counter, values in snapshot["geometry"]:
        counter.clear()
        counter.update(copy.deepcopy(values))


def body_episode_sides(
    state: "ContactState",
    topo: "ContactTopology",
    setup: "ContactSetup",
    displacement: npt.ArrayLike,
    activity: npt.NDArray[np.float64],
) -> npt.NDArray[np.int32] | None:
    """Return positive-material membership for a transaction-local handoff.

    Only the zero-X event calls this helper. No facet, previous closest
    point or birth placeholder substitutes for a certified body verdict.
    """
    from .membership import live_master_cells

    pending = [int(n) for n, face in state.engage["face"].items() if int(face) == -1]
    if not pending:
        return None
    if topo.adjacency is None or activity is None:
        raise RuntimeError("body episode handoff needs its complete current material cells")
    current = setup.ref_coords + np.asarray(displacement).reshape(3, -1).T
    previous = state.prev_coords[0]
    if previous is None or not np.array_equal(current, previous):
        raise RuntimeError("body episode handoff must consume a zero-displacement endpoint")
    adjacency = topo.adjacency
    rows = np.full((adjacency.n_el, 8), -1, dtype=np.int64)
    counts = np.empty(adjacency.n_el, dtype=np.int64)
    for element, vertices in enumerate(adjacency.el_verts):
        rows[element, : len(vertices)] = vertices
        counts[element] = len(vertices)
    bullet = set(topo.bullet_verts_all)
    result = np.full(setup.n_verts, -1, dtype=np.intc)
    for body in (0, 1):
        nodes = [n for n in pending if (0 if n in bullet else 1) == body]
        if not nodes:
            continue
        ids = np.flatnonzero(np.asarray(adjacency.el_body) == body)
        cells = live_master_cells(
            current, (ids, rows[ids], counts[ids]), activity, setup.ref_coords
        )
        for node in nodes:
            result[node] = cells.classify(current[node], count=False)
    return result
