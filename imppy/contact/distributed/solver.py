"""Owned contact surfaces, sparse ghosts, one physical history per slave.

The root's meshing copy is used only to scatter immutable partition
records. Ordinary exchanges use sparse ghosts following candidate overlap
and history support. An inconsistent reverse side requests an exceptional,
detached gather of the live master endpoint to prove its exposed boundary
before retrying. Neither this proof nor ordinary exchanges gather a global
force vector. Master-face geometry belongs to the volume-element owner;
each slave and its entire ContactState belong to its current contact task
host, which may change under balancing and fetches fields from physical
vertex owners. The fixed HOME custodian aggregates reference measures. The
native controller streams bounded candidate batches and owns geometry,
contact history and the pair law.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact import ACTIVITY_FLOOR
from imppy.contact.distributed.entries import (
    EntryFace,
    SlaveEntries,
    entry_faces,
)
from imppy.contact.distributed.surface import (
    ContactFace,
    DistributedSurface,
    FeaturePartition,
    SurfacePartition,
    build_feature_partitions,
    build_surface_partitions,
)
from imppy.contact.distributed.transport import OwnerExchange, PeerSearchExchange
from imppy.contact.nts import close_and_drop_pair, ensure_master_contact_cache, remap_role_histories
from imppy.contact.setup import (
    ContactSetup,
    build_contact_setup,
    build_contact_topology,
    contact_entry_kinds,
    contact_topology_digest,
)
from imppy.contact.state import (
    MAXIMUM_FIELDS,
    ContactState,
    ContactStepAccum,
    existing_native_history,
)
from imppy.contact.work import transfer_bound
from imppy.fem.partition import MeshPartition
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.contact.distributed.native import NativeContactBoundary, NativeController
    from imppy.contact.distributed.surface import OwnerDampingEndpoint
    from imppy.contact.distributed.volume import NodeVolume, VolumeTable
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.setup import EntryKinds
    from imppy.fem.fields import ArrayField, ArrayVector, NodalField
    from imppy.fem.partition import MeshOwnership
    from imppy.fem.topology import TopologyView
    from imppy.mpi.parallel import OwnerPublication, PhysicalVector


@dataclass(frozen=True, slots=True)
class ContactPartition:
    """Mesh-derived local contact data, not user configuration."""

    setup: ContactSetup
    mesh: MeshPartition
    faces: tuple
    slave_areas: dict
    assigned_slave_areas: dict
    assigned_slave_metadata: dict
    plate_nodes: np.ndarray
    bullet_nodes: np.ndarray
    global_faces: int
    global_slaves: int
    topology_sha256: str
    surface: SurfacePartition | None = None
    features: FeaturePartition | None = None
    # the slaves' entry tables {global node: [(share, outward normal
    # | None), ...]} -- the mesh rank's slaves and the custodian's
    # (assigned) ones; replace-only, like the areas they accompany
    slave_entries: SlaveEntries | None = None
    assigned_slave_entries: SlaveEntries | None = None
    entry_kinds: EntryKinds | None = None  # Serial table counts beside the digest.
    slave_volume: VolumeTable | None = None  # fixed HOME's potential incident-cell star
    assigned_slave_volume: VolumeTable | None = (
        None  # current custody, replaced on rebuild/migration
    )
    master_cells: tuple = ()  # every locally owned master-body reference cell
    nodal_startup: tuple | None = (
        None  # immutable arrays: owned local rows,Dmax,carried K,tau; startup only
    )


@dataclass(slots=True)
class DistributedContactStats:
    """Rank-local counters; summary reductions never carry geometry."""

    calls: int = 0
    query_points_peak: int = 0
    ghost_faces_peak: int = 0
    ghost_vertices_peak: int = 0
    active_peak: int = 0
    tracked_calls: int = 0
    fallback_calls: int = 0
    fallback_queries: int = 0
    history_refreshes: int = 0
    history_geometry_bytes: int = 0
    field_bytes: int = 0
    routing_bytes: int = 0
    received_bytes: int = 0
    peer_messages: int = 0
    search_windows: int = 0
    search_count_exchanges: int = 0
    search_payloads_sent: int = 0
    search_payloads_received: int = 0
    search_bytes_sent: int = 0
    search_bytes_received: int = 0
    search_buffer_bytes_peak: int = 0
    search_peers_peak: int = 0
    plan_builds: int = 0
    plan_reuses: int = 0
    buffer_allocations: int = 0
    compact_builds: int = 0
    compact_reuses: int = 0
    search_seconds: float = 0.0
    exchange_seconds: float = 0.0
    law_seconds: float = 0.0
    geometry_bound_reuse_count: int = 0  # owner-cell verdicts reused within their motion margin
    geometry_bound_recalculation_count: int = 0  # owner-cell verdicts re-verified
    geometry_bound_reset_count: int = 0  # certificate caches rebound to new immutable tables
    assembly_seconds: float = 0.0
    tracked_compute_seconds: float = (
        0.0  # this rank's tracked-selection kernel alone, no collective inside
    )
    law_compute_seconds: float = 0.0  # this rank's law kernel alone
    mpi_seconds: float = 0.0  # this rank's wall seconds inside the transaction's MPI calls
    precompute_seconds: float = 0.0  # owner precompute + certificates + geometry packing, this rank
    compact_seconds: float = 0.0  # compact view builds
    fields_seconds: float = 0.0  # compact field preparation
    retain_seconds: float = 0.0  # retained topology maintenance
    features_seconds: float = 0.0  # owner-geometry phase: the owner features (forward and reverse)
    history_prepare_seconds: float = (
        0.0  # owner-geometry phase: the retained history support + its route decision
    )
    slave_prepare_seconds: float = 0.0  # owner-geometry phase: the slave field buffers
    reply_seconds: float = 0.0  # answering peers' search queries
    reply_consume_seconds: float = 0.0  # decoding and merging the replies received
    reply_regions: int = 0  # threaded owner-reply answer regions (reply threads > 1)
    reply_team_peak: int = 0  # largest OpenMP team observed in them
    reply_team_short: int = 0  # regions whose team was smaller than the requested reply threads
    reply_fp_mismatch: int = (
        0  # reply workers whose floating-point environment was reset to the master's
    )
    lend_windows: int = 0  # agreed lending windows (W_lend), equal on every rank
    lending: dict = field(
        default_factory=dict
    )  # accepted snapshots; native reports read process totals live
    staging_seconds: float = 0.0  # the trial history copy per evaluation
    boundary_prepare_seconds: float = 0.0  # output boundary: history compaction
    boundary_export_seconds: float = 0.0  # output boundary: the result export
    boundary_view_seconds: float = 0.0  # output boundary: the view export on a new generation
    wrapper_marshal_seconds: float = 0.0  # the Python wrapper before the native call
    wrapper_publish_seconds: float = (
        0.0  # the Python wrapper after it (publication, scatter, stats)
    )
    phase_work_seconds: float = 0.0  # this rank's own work inside the transaction's phase lambdas
    wrapper_seconds: float = (
        0.0  # the Python wrapper around the native call (marshalling, publication)
    )
    phase_work_by_label: dict = field(
        default_factory=dict
    )  # own work inside phase lambdas, per phase label (cumulative)
    law_stage_seconds: list = field(
        default_factory=list
    )  # operator clocks: preparation, owner, selection+features, engine, endpoint
    law_candidates: int = 0  # candidates handed to the law engine, summed over evaluations
    prepass_calls: int = 0
    prepass_seconds: float = 0.0
    migration_calls: int = 0
    migrated_slaves: int = 0
    migration_seconds: float = 0.0
    balance_checks: int = 0
    balance_seconds: float = 0.0
    local_active: int = 0
    balance_active_peak: int = 0
    balance_skips: int = 0
    # surface refreshes after the first migration only (before it no slave
    # is routed): those that forwarded every migrated slave, those that
    # forwarded only the changed ones, and this home's changed rows
    task_routes_full: int = 0
    task_routes_patched: int = 0
    task_rows_routed: int = 0
    # Patched routes whose agreed exchange lane sent changed rows.
    task_routes_exchanged: int = 0
    # the surface refreshes by path: full (the first, every `reordered`
    # flip, a requested or a record-less one) or incremental; the slave
    # nodes this HOME re-summed on the incremental ones (one home per node,
    # so their sum over ranks counts distinct nodes).
    surface_refreshes_full: int = 0
    surface_refreshes_incremental: int = 0
    surface_touched_nodes: int = 0
    # Reporting only: native controller replacements by path, with native
    # wall seconds of each path, including input preparation and
    # completed-view publication.
    controller_updates: int = 0
    controller_update_seconds: float = 0.0
    controller_rebuilds: int = 0
    controller_rebuild_seconds: float = 0.0


def _same_bits(a: object, b: object) -> bool:
    """Check exact equality of nested task records: floats by their bits.

    Used as a change detector, it may only err towards 'different'. An
    array never reaches an array-valued `==`: the rows surface.refresh
    decodes are floats and tuples (oriented entries) or None (orphan
    supports), but a row built elsewhere may carry a NumPy normal or
    reference point, and `and`/`all` over an array result would raise.
    """
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (
            isinstance(a, np.ndarray)
            and isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and a.shape == b.shape
        ):
            return False
        if a.dtype.hasobject:  # object cells: their own values, never their pointers
            return all(map(_same_bits, a.ravel().tolist(), b.ravel().tolist()))
        return a.tobytes() == b.tobytes()
    if isinstance(a, float) or isinstance(b, float):
        return (
            isinstance(a, float)
            and isinstance(b, float)
            and a == b
            and (a != 0.0 or math.copysign(1.0, a) == math.copysign(1.0, b))
        )
    if isinstance(a, np.generic):
        return isinstance(b, np.generic) and type(a) is type(b) and a.tobytes() == b.tobytes()
    if isinstance(a, (tuple, list)):
        return (
            isinstance(b, (tuple, list))
            and type(a) is type(b)
            and len(a) == len(b)
            and all(map(_same_bits, a, b))
        )
    if isinstance(a, EntryFace) or isinstance(b, EntryFace):
        return (
            isinstance(a, EntryFace)
            and isinstance(b, EntryFace)
            and a.sign == b.sign
            and a.vertices == b.vertices
            and a.hosts == b.hosts
            and _same_bits(a.reference, b.reference)
        )
    return type(a) is type(b) and a == b


_MASK64 = (1 << 64) - 1
_DIGEST_MODULUS = 1 << 32


def _mix64(x: int) -> int:
    """Apply the MurmurHash3 64-bit finalizer, a bijection of [0, 2^64)."""
    x &= _MASK64
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & _MASK64
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & _MASK64
    return x ^ (x >> 33)


def _custody_hash(node: int, home: int, host: int) -> int:
    """Return h(g, H, T) mod 2^32 of one migrated custody pair."""
    return _mix64(_mix64(_mix64(int(node)) ^ int(home)) ^ int(host)) % _DIGEST_MODULUS


def _custody_digest(
    rank: int,
    home_areas: dict[int, float],
    overrides: dict[int, int],
    task_areas: dict[int, float],
    task_homes: dict[int, int],
) -> int:
    """Return this rank's lane of the custody digest, in [0, 2^32).

    + h(g, rank, T) for each slave g of this refresh's HOME measures that
    migrated (T = its override != rank);
    - h(g, H, rank) for each slave g of this rank's TASK tables held for
    another home (H = task_homes[g] != rank). The full route re-validated
    this custody at every refresh as a side effect (its receipts); the
    patched route re-sends only changed rows and so relies on it. Sum over
    ranks = (sum of the homes' hashes - sum of the hosts' hashes) mod 2^32:
    0 when every home's migrated set is exactly what its hosts hold under
    that home, nonzero for any mismatch unless the hashes collide (about
    2^-32). Each lane is reduced mod 2^32 before the SUM, so the float64
    reduction (imppy/mpi/distributed.py _allreduce) adds comm.size integers
    below 2^32: exact below 2^21 ranks. A held slave without a recorded
    home counts as this rank's own, as in _patched_task_tables.
    """
    total = 0
    for g in home_areas:
        host = overrides.get(g, rank)
        if host != rank:
            total += _custody_hash(g, rank, host)
    for g in task_areas:
        home = task_homes.get(g, rank)
        if home != rank:
            total -= _custody_hash(g, home, rank)
    return total % _DIGEST_MODULUS


def partition_slaves(
    nodes: list[int] | npt.NDArray[np.int64], reference: npt.NDArray[np.float64], workers: int
) -> list[npt.NDArray[np.int64]]:
    """Return balanced spatial blocks in the transverse (x,y) plane.

    Keeping columns together distributes the impact footprint even when the
    disconnected bullet's volume belongs to one mesh worker. Round-robin
    node assignment would interleave every footprint and replicate
    candidate halos. This setup-only recursive bisection stores no runtime
    ownership directory.
    """
    nodes = np.asarray(nodes, dtype=np.int64)
    if workers < 1:
        raise ValueError("contact partition needs at least one worker")
    result = []

    def split(ids: npt.NDArray[np.int64], count: int) -> None:
        if count == 1:
            result.append(ids)
            return
        axis = int(np.argmax(np.ptp(reference[ids, :2], axis=0))) if ids.size else 0
        order = np.lexsort((ids, reference[ids, 1 - axis], reference[ids, axis]))
        first = count // 2
        middle = len(ids) * first // count
        split(ids[order[:middle]], first)
        split(ids[order[middle:]], count - first)

    split(nodes, workers)
    return result


def build_contact_partitions(
    cfg: Config,
    whole_mesh: TopologyView,
    ownership: MeshOwnership,
    partitions: list[MeshPartition],
    *,
    h_min: float,
    boundary_region: str,
    volume_region: str,
) -> list[ContactPartition]:
    """Build root-only contact payloads on verified FEM ownership maps.

    No communication, FEM assembly or volume colouring occurs here. Mesh
    and contact records are attached to the same scatter by MeshPartition.
    """
    BND, VOL = boundary_region, volume_region
    setup = build_contact_setup(
        cfg, whole_mesh, BND, h_min, reference=ownership.reference_coordinates, volume_region=VOL
    )
    if cfg.debug.opposite_overlap:
        raise ValueError("partitioned contact requires debug.opposite_overlap=false")
    bullet = np.asarray(
        sorted(
            {
                v.nr
                for e in whole_mesh.Elements(VOL)
                if cfg.body_by_material[e.mat] == 1
                for v in e.vertices
            }
        ),
        dtype=np.int64,
    )
    topo = build_contact_topology(cfg, whole_mesh, BND, VOL, setup.ref_coords, bullet, setup=setup)
    digest = contact_topology_digest(setup, topo)
    kinds = contact_entry_kinds(topo)  # partition diagnostic metadata
    ensure_master_contact_cache(topo, setup, ContactState(kin_planes=[None]))
    maps, element_maps = ownership.vertices, ownership.elements
    hosts, element_hosts = ownership.vertex_owners, ownership.element_owners
    master_loops = (
        topo.bullet_master_el_verts if setup.reverse_pass else topo.master_el_verts_ord[0]
    )
    master_elements = topo.owner_el_bullet[0] if setup.reverse_pass else topo.owner_el_plate[0]
    idx, _, counts = topo.owner_bullet[0] if setup.reverse_pass else topo.owner_plate[0]
    # Canonical edge rings, independent of the selected NTS role.
    edges = [
        {tuple(sorted((a, b))) for a, b in zip(row, row[1:] + row[:1])} for row in master_loops
    ]
    edge_faces: dict[tuple[int, ...], set[int]] = {}
    for i, row in enumerate(edges):
        for edge in row:
            edge_faces.setdefault(edge, set()).add(i)
    neighbors = [set().union(*(edge_faces[e] for e in row)) - {i} for i, row in enumerate(edges)]
    offsets = np.concatenate(([0], np.cumsum(counts)))
    rank_faces: list[list[ContactFace]] = [[] for _ in partitions]
    face_ids = (
        [topo.adjacency.key_index[tuple(sorted(v))] for v in master_loops]
        if topo.adjacency is not None
        else list(range(len(master_loops)))
    )
    for i, vertices in enumerate(master_loops):
        face = ContactFace(
            face_ids[i],
            tuple(int(v) for v in vertices),
            tuple(int(v) for v in idx[offsets[i] : offsets[i + 1]]),
            tuple(face_ids[j] for j in sorted(neighbors[i])),
            i,
        )
        rank_faces[int(element_hosts[master_elements[i]])].append(face)
    plate_set, bullet_set = set(int(n) for n in topo.plate_verts_arr), set(int(n) for n in bullet)
    rank_slaves: list[dict[int, float]] = [{} for _ in partitions]
    assigned: list[dict[int, float]] = [{} for _ in partitions]
    slave_areas = topo.plate_slave_trib_area if setup.reverse_pass else topo.slave_trib_area
    slave_body = topo.plate_verts_arr if setup.reverse_pass else bullet
    for n, a in slave_areas.items():
        rank_slaves[int(hosts[n])][int(n)] = float(a)
    assignments = [
        np.zeros(0, dtype=np.int64),
        *partition_slaves(
            slave_body if cfg.active_cells_mutable else sorted(slave_areas),
            setup.ref_coords,
            len(partitions) - 1,
        ),
    ]
    for rank, ids in enumerate(assignments):
        assigned[rank] = {
            int(n): float(slave_areas[int(n)]) for n in sorted(ids) if int(n) in slave_areas
        }
    volume = None
    if getattr(cfg.contact, "kn_mode", "global") == "nodal":
        from imppy.contact.distributed.volume import (
            build_volume_partitions,
            master_volume_descriptor,
        )

        adjacency = topo.adjacency
        if adjacency is None:
            from imppy.contact.setup import face_adjacency_from_mesh

            adjacency = face_adjacency_from_mesh(
                whole_mesh, VOL, setup.ref_coords, body_by_material=cfg.body_by_material
            )
        volume = build_volume_partitions(
            cfg,
            topo,
            adjacency,
            element_hosts,
            assignments,
            element_maps,
            reference=setup.ref_coords,
            reverse=setup.reverse_pass,
        )
        nodal_face_ids = [adjacency.key_index[tuple(sorted(loop))] for loop in master_loops]
        for rank, faces in enumerate(rank_faces):
            rank_faces[rank] = [
                replace(
                    face,
                    number=nodal_face_ids[face.order],
                    neighbors=tuple(nodal_face_ids[j] for j in sorted(neighbors[face.order])),
                    nodal_owner=master_volume_descriptor(
                        volume.cells[int(master_elements[face.order])], face.vertices
                    ),
                )
                for face in faces
            ]
    # each slave's entries straight from the serial table (the same bits;
    # CSR order)
    _table = topo.face_shares_plate[0] if setup.reverse_pass else topo.face_shares_bullet[0]
    faces_by_id = {}
    for k in range(len(_table.shares)):
        if not _table.oriented[k]:
            continue
        face_id = int(_table.faces[k])
        if face_id not in faces_by_id:
            loop = tuple(
                int(v)
                for v in _table.verts[_table.loop_ptr[face_id] : _table.loop_ptr[face_id + 1]]
            )
            faces_by_id[face_id] = EntryFace(
                loop,
                tuple(int(hosts[v]) for v in loop),
                tuple(tuple(float(x) for x in setup.ref_coords[v]) for v in loop),
            )

    def _entries_of(nodes: dict[int, float]) -> SlaveEntries:
        rows, geometry = {}, {}
        for n in nodes:
            lo, hi = int(_table.node_ptr[n]), int(_table.node_ptr[n + 1])
            indices = _table.node_entries[lo:hi]
            rows[n] = [
                (
                    float(_table.shares[k]),
                    tuple(float(x) for x in _table.normals[k]) if _table.oriented[k] else None,
                )
                for k in indices
            ]
            geometry[n] = tuple(
                replace(faces_by_id[int(_table.faces[k])], sign=int(_table.signs[k]))
                if _table.oriented[k]
                else None
                for k in indices
            )
        return SlaveEntries(rows, geometry)

    surface_parts = (
        build_surface_partitions(
            topo, setup, maps, element_maps, element_hosts, hosts, assignments, volume=volume
        )
        if cfg.active_cells_mutable
        else None
    )
    feature_parts = build_feature_partitions(
        topo, setup, rank_faces, surface_parts, hosts, element_hosts, volume=volume
    )
    if surface_parts is not None:
        surface_parts = [replace(p, features=f) for p, f in zip(surface_parts, feature_parts)]
    payloads = []
    for rank, vmap in enumerate(maps):
        ref = partitions[rank].reference.coordinates
        pnodes = np.asarray([i for i, g in enumerate(vmap) if int(g) in plate_set], dtype=np.int64)
        bnodes = np.asarray([i for i, g in enumerate(vmap) if int(g) in bullet_set], dtype=np.int64)
        local_setup = replace(
            setup,
            n_verts=len(vmap),
            ref_coords=ref,
            global_n_verts=partitions[rank].global_vertices,
        )
        nodal_startup = None
        if volume is not None:
            from imppy.contact.distributed.volume import _immutable

            layer = topo.layer_stiffness[0]
            K, tau = (
                (layer.plate_K, layer.plate_tau)
                if setup.reverse_pass
                else (layer.bullet_K, layer.bullet_tau)
            )
            rows = np.fromiter(
                (
                    i
                    for i, g in enumerate(vmap)
                    if partitions[rank].owned_vertices[i]
                    and int(g) in slave_areas
                    and slave_areas[int(g)] > 0.0
                ),
                dtype=np.int64,
            )
            global_rows = vmap[rows]
            nodal_startup = (
                _immutable(rows, np.int64),
                _immutable(layer.node_Dmax[global_rows], float),
                _immutable(K[global_rows], float),
                _immutable(tau[global_rows], float),
            )
        payloads.append(
            ContactPartition(
                local_setup,
                partitions[rank],
                tuple(rank_faces[rank]),
                rank_slaves[rank],
                assigned[rank],
                {g: (int(hosts[g]), setup.ref_coords[g]) for g in assigned[rank]},
                pnodes,
                bnodes,
                len(master_loops),
                len(slave_areas),
                digest,
                None if surface_parts is None else surface_parts[rank],
                feature_parts[rank],
                _entries_of(rank_slaves[rank]),
                _entries_of(assigned[rank]),
                kinds,
                None if volume is None else volume.home[rank],
                None if volume is None else volume.home[rank].select(assigned[rank]),
                () if volume is None else volume.master_cells[rank],
                nodal_startup,
            )
        )
    return payloads


class DistributedContact:
    """Own communication plans and compact contact state for one mesh rank.

    The query batch size comes from ParallelConfig. Changing it must not
    change the candidate ordering or the resulting physical law.
    """

    _view_source: NativeController | None

    @property
    def nodal_geometry_supported(self) -> bool:
        """Return whether the native nodal controller carries geometry."""
        return self.cfg.contact.kn_mode == "nodal" and self.kernels.distributed_contact is not None

    nodal_retime_supported = nodal_geometry_supported

    def _view_parts(
        self,
    ) -> tuple[npt.NDArray[np.int64], tuple[ContactFace, ...], dict[int, tuple[Any, ...]]]:
        """Return the view records, or an empty view before publication."""
        return getattr(self, "_view_records", None) or (np.zeros(0, dtype=np.int64), (), {})

    def _materialize_view(
        self,
    ) -> tuple[npt.NDArray[np.int64], tuple[ContactFace, ...], dict[int, tuple[Any, ...]]]:
        source: NativeController | None = getattr(self, "_view_source", None)
        if source is not None:
            raw = source.view_records()
            self._view_source = None
            self._view_records = (
                raw["nodes"],
                tuple(ContactFace.from_record(record) for record in raw["faces"]),
                {
                    node: (host, np.asarray(reference))
                    for node, (host, reference) in raw["metadata"].items()
                },
            )
        return self._view_parts()

    def view_changed(self, controller: NativeController) -> None:
        """Record that the native view moved to a new generation."""
        self._view_source = controller

    @property
    def nodes(self) -> npt.NDArray[np.int64]:
        return self._materialize_view()[0]

    @nodes.setter
    def nodes(self, value: npt.NDArray[np.int64]) -> None:
        _, faces, metadata = self._view_parts()
        self._view_source = None
        self._view_records = (value, faces, metadata)

    @property
    def faces(self) -> tuple[ContactFace, ...]:
        return self._materialize_view()[1]

    @faces.setter
    def faces(self, value: tuple[ContactFace, ...]) -> None:
        nodes, _, metadata = self._view_parts()
        self._view_source = None
        self._view_records = (nodes, value, metadata)

    @property
    def metadata(self) -> dict[int, tuple[int, npt.NDArray[np.float64]]]:
        return self._materialize_view()[2]

    @metadata.setter
    def metadata(self, value: dict[int, tuple[int, npt.NDArray[np.float64]]]) -> None:
        nodes, faces, _ = self._view_parts()
        self._view_source = None
        self._view_records = (nodes, faces, value)

    def __init__(
        self,
        cfg: Config,
        comm: Intracomm,
        partition: ContactPartition,
        kernels: ContactKernels,
        state: ContactState,
    ) -> None:
        from imppy.contact.setup import require_nodal_contact

        require_nodal_contact(cfg)
        self.cfg, self.comm, self.part, self.kernels, self.state = (
            cfg,
            comm,
            partition,
            kernels,
            state,
        )
        self.stats = DistributedContactStats()
        self.local_of = {int(g): i for i, g in enumerate(partition.mesh.vertex_ids)}
        # Only the branch without a native controller reads this history
        # lookup.
        self.face_of = (
            {f.number: i for i, f in enumerate(partition.faces)}
            if kernels.distributed_contact is None
            else None
        )
        self.previous_mesh_coords: npt.NDArray[np.float64] | None = None
        # the native view's records (nodes, faces, metadata) materialize on
        # first use: the native controller exports them on request, keyed
        # by the view generation the driver holds; the eager export rebuilt
        # thousands of Python records on every view change while only the
        # reconfiguration, lifecycle and erosion paths read them
        self._view_source = None  # Set by view_changed until the next materialization.
        self.owner_damping_endpoint: OwnerDampingEndpoint | None = None
        self._view_records = (
            np.zeros(0, dtype=np.int64),
            (),
            {},
        )  # nodes, faces, metadata (global node id -> (physical owner, reference coordinate))
        # The native view whose nodes/faces/metadata these are (0: none
        # held): it travels with the tables through snapshot/restore and
        # every replacement, so an evaluation never advertises a view it
        # does not hold.
        self._view_generation = 0
        self.last_force_abs = 0.0
        # Rank-local diagnostic rows from the last evaluation.
        self.record_rows: dict[str, object] | None = None
        self.last_bullet_force_z = 0.0
        self.last_active = 0
        self.balance_ready = False
        self.damp_stats = {"injection_events": 0, "injection_energy": 0.0, "min_work": 0.0}
        self._stiffness_vector: PhysicalVector | None = None
        self._compact_topology = None
        self._compact_setup = None
        self.surface = (
            DistributedSurface(
                comm,
                partition.surface,
                partition.mesh.vertex_ids,
                partition.faces,
                expose_interior=bool(
                    getattr(getattr(cfg, "contact", None), "expose_interior", True)
                ),
                # the custodian's slaves (the same `assignments` build both
                # custody maps) and the orphan policy: a slave leaves
                # contact only with its mass
                initial_areas=partition.assigned_slave_areas,
                retain_orphans=getattr(getattr(cfg, "limits", None), "orphan_node_policy", "retain")
                == "retain",
            )
            if partition.surface is not None
            else None
        )
        self.effective_slave_areas = dict(partition.assigned_slave_areas)
        # Immutable home custodians aggregate mutable surface shares. Only
        # migrated identities acquire a sparse home -> current-task
        # override.
        self.task_metadata = dict(partition.assigned_slave_metadata)
        self.task_homes = {g: comm.rank for g in self.task_metadata}
        self._home_metadata = (
            partition.surface.assigned_metadata
            if partition.surface is not None
            else partition.assigned_slave_metadata
        )
        self.home_overrides: dict[int, int] = {}
        self.migration_routes_active = False
        # this home's tables of the last surface refresh (areas, effective
        # measures, entry tables, potential volume table): what the current
        # task host of each of its slaves holds. None until the first
        # refresh, whose route is the full one. Replace-only, snapshotted
        # by reference with the custody maps.
        self._route_record: (
            tuple[dict[int, float], dict[int, float], SlaveEntries, VolumeTable | None] | None
        ) = None
        self.surface_events = {
            "rebuilds": 0,
            "faces_removed": 0,
            "faces_exposed": 0,
            "physical_changes": 0,
            "pairs_closed": 0,
            "keys_remapped": 0,
            "released_E": 0.0,
            "released_Et": 0.0,
            "orphan_nodes_in_contact": 0,
        }
        self._native_boundary: NativeContactBoundary | None = None
        self._reset_exchanges()

    def _reset_exchanges(self) -> None:
        """Discard derived routes/scratch, never state or communicators."""
        self._search_topology: dict[int, Any] = {}
        self._peer_exchange: PeerSearchExchange | None = None
        self._field_exchanges: dict[str, OwnerExchange] = {}
        self._publication_plan: OwnerPublication | None = None
        self._publication_vectors: tuple[PhysicalVector, ...] | None = None

    def _search_exchange(self) -> PeerSearchExchange:
        """Return one transport per collective lifecycle."""
        exchange: PeerSearchExchange | None = getattr(self, "_peer_exchange", None)
        if exchange is None:
            exchange = PeerSearchExchange(
                self.comm, self.cfg.parallel.contact_peer_window, self.stats
            )
            self._peer_exchange = exchange
        return exchange

    # One ordered inventory for full and deletion snapshots. Ownership maps
    # and the route record are replace-only, like the partition they
    # describe; a snapshot must not deep-copy a potential slave volume
    # every timestep.
    _SNAPSHOT_NAMES = (
        "part",
        "face_of",
        "previous_mesh_coords",
        "nodes",
        "faces",
        "metadata",
        "_view_generation",
        "last_force_abs",
        "last_bullet_force_z",
        "last_active",
        "damp_stats",
        "_compact_topology",
        "_compact_setup",
        "stats",
        "effective_slave_areas",
        "surface_events",
        "task_metadata",
        "task_homes",
        "home_overrides",
        "migration_routes_active",
        "owner_damping_endpoint",
        "balance_ready",
        "_route_record",
    )
    _SNAPSHOT_IMMUTABLE = frozenset(
        {"part", "task_metadata", "task_homes", "home_overrides", "_route_record"}
    )
    _SNAPSHOT_VIEW = ("nodes", "faces", "metadata")
    # What transaction_snapshot() holds by reference beyond
    # _SNAPSHOT_IMMUTABLE: objects every writer only REBINDS between a
    # transaction's snapshot and its commit or restore (face_of
    # / effective_slave_areas at the publication and the migration;
    # previous_mesh_coords, a read-only native view, and
    # owner_damping_endpoint at each evaluation), the materialised view
    # records (a tuple rebound by the view setters) and the surface's seven
    # tables (rebound by every refresh).
    TRANSACTION_BORROWED = (
        "face_of",
        "previous_mesh_coords",
        "effective_slave_areas",
        "owner_damping_endpoint",
        "_view_records",
        "surface_state",
    )

    def snapshot(self) -> dict[str, Any]:
        """Snapshot transaction state, never communicators/FEM vectors."""
        return self._snapshot(transaction=False)

    def transaction_snapshot(
        self,
    ) -> dict[
        str,
        ContactPartition
        | npt.NDArray[np.float64]
        | tuple[npt.NDArray[np.int64], tuple[Any, ...], dict[Any, Any]]
        | None,
    ]:
        """Return the deletion snapshot: TRANSACTION_BORROWED by reference.

        The view is materialised as snapshot()'s getters do and its records
        are held by reference with no pending source. Every key is a real
        attribute name, so restore() needs no change (its generic loop sets
        each one back); the three view names are replaced by _view_records
        and _view_source.
        """
        return self._snapshot(transaction=True)

    def _snapshot(self, *, transaction: bool) -> dict[str, Any]:
        """Capture the shared rollback schema with two copy policies."""
        # A deletion snapshot replaces the three materialized-view keys
        # with their shared record. Full snapshots still visit the getters
        # in order.
        records = self._materialize_view() if transaction else None
        result: dict[str, Any] = {}
        for n in self._SNAPSHOT_NAMES:
            if transaction and n in self._SNAPSHOT_VIEW:
                if n == self._SNAPSHOT_VIEW[0]:
                    result["_view_records"], result["_view_source"] = records, None
                continue
            value = getattr(self, n)
            borrowed = n in self._SNAPSHOT_IMMUTABLE or (
                transaction and n in self.TRANSACTION_BORROWED
            )
            result[n] = value if borrowed else copy.deepcopy(value)
        surface_state = (
            None
            if self.surface is None
            else (
                self.surface.activity,
                self.surface.live_faces,
                self.surface.reordered,
                self.surface.feature_loops,
                self.surface.feature_owner_of,
                self.surface.feature_numbers,
                self.surface.feature_hosts,
            )
        )
        result["surface_state"] = (
            surface_state if transaction or surface_state is None else copy.deepcopy(surface_state)
        )
        # Replace-only refresh records are held by reference in both modes.
        result["surface_orphans"] = (
            None if self.surface is None else (self.surface.last_area, self.surface.retained)
        )
        result["surface_volume"] = (
            None
            if self.surface is None
            else (
                self.surface.home_volume,
                self.surface.master_activity,
                self.surface.master_boundary,
            )
        )
        result["surface_incremental"] = None if self.surface is None else self.surface.incremental
        result["_native_boundary"] = (
            None if self._native_boundary is None else self._native_boundary.fork()
        )
        return result

    def restore(self, snapshot: dict[str, Any]) -> None:
        for name, value in snapshot.items():
            if name == "_native_boundary":
                self._native_boundary = None if value is None else value.fork()
            elif name not in (
                "surface_state",
                "surface_orphans",
                "surface_volume",
                "surface_incremental",
            ):
                setattr(self, name, value)
        if self.surface is not None:
            (
                self.surface.activity,
                self.surface.live_faces,
                self.surface.reordered,
                self.surface.feature_loops,
                self.surface.feature_owner_of,
                self.surface.feature_numbers,
                self.surface.feature_hosts,
            ) = snapshot["surface_state"]
            self.surface.last_area, self.surface.retained = snapshot["surface_orphans"]
            # the record that describes the restored tables (none in an
            # older snapshot: the next refresh then takes the full path)
            self.surface.incremental = snapshot.get("surface_incremental")
            (
                self.surface.home_volume,
                self.surface.master_activity,
                self.surface.master_boundary,
            ) = snapshot["surface_volume"]
            self.surface.reset_exchange()
        self._stiffness_vector = None
        self._reset_exchanges()

    def speculative_copy(self, state: ContactState) -> DistributedContact:
        clone = copy.copy(self)
        clone.surface = copy.copy(self.surface)
        image = self.snapshot()
        # This fresh image is consumed once. Its controller is already
        # detached; ordinary restore() forks it again so reusable snapshots
        # stay isolated.
        clone._native_boundary = image.pop("_native_boundary")
        clone.restore(image)
        clone.state = state
        clone._field_exchanges = {
            name: exchange.fork() for name, exchange in self._field_exchanges.items()
        }
        if self._peer_exchange is not None:
            clone._peer_exchange = self._peer_exchange.fork(clone.stats)
        if clone.surface is not None:
            clone.surface.interface_exchange = clone.surface.interface_exchange.fork()
        return clone

    def record_prepass(self, clone: DistributedContact) -> None:
        """Count actual speculative traffic/time, not physical events."""
        for name in (
            "received_bytes",
            "field_bytes",
            "routing_bytes",
            "peer_messages",
            "plan_builds",
            "plan_reuses",
            "buffer_allocations",
            "search_windows",
            "search_count_exchanges",
            "search_payloads_sent",
            "search_payloads_received",
            "search_bytes_sent",
            "search_bytes_received",
            "tracked_calls",
            "fallback_calls",
            "fallback_queries",
            "history_refreshes",
            "history_geometry_bytes",
            "compact_builds",
            "compact_reuses",
            "reply_regions",
            "reply_team_short",
            "reply_fp_mismatch",
            "lend_windows",
        ):
            setattr(self.stats, name, getattr(clone.stats, name))
        self.stats.lending = dict(
            clone.stats.lending
        )  # accepted snapshots; native lending totals are read at reporting
        for name in (
            "query_points_peak",
            "ghost_faces_peak",
            "ghost_vertices_peak",
            "search_buffer_bytes_peak",
            "search_peers_peak",
            "reply_team_peak",
        ):
            setattr(self.stats, name, max(getattr(self.stats, name), getattr(clone.stats, name)))
        self.stats.prepass_calls += 1
        self.stats.prepass_seconds += sum(
            getattr(clone.stats, n) - getattr(self.stats, n)
            for n in ("search_seconds", "exchange_seconds", "law_seconds", "assembly_seconds")
        )

    def migrate_slaves(self, destinations: dict[int, int]) -> bool:
        """Transfer selected tasks at one contact endpoint, collectively.

        No FEM fields, face ownership or physical values change. Everything
        is staged privately until every worker validates receipt and home
        routing. The surrounding solver transaction snapshots these
        assignments too. Empty ranks enter the same bounded phases and
        never receive tasks.
        """
        if self.kernels.distributed_contact is not None:
            from imppy.contact.distributed.native import NativeContactBoundary

            return NativeContactBoundary.migrate(self, destinations)
        from imppy.contact.distributed.migration import (
            HistoryPacking,
            merge_histories,
            pack_history,
            publish_state,
        )

        started = time.perf_counter()
        comm = self.comm
        with ds.collective_phase(comm, "contact migration plan", max_count=1) as rounds:
            destinations = dict(destinations)
            if any(
                type(g) is not int
                or g not in self.part.assigned_slave_areas
                or type(r) is not int
                or not 0 < r < comm.size
                for g, r in destinations.items()
            ):
                raise ValueError(
                    "contact migration requires locally owned slaves and worker destinations"
                )
            destinations = {g: r for g, r in destinations.items() if r != comm.rank}
            tasks: list[list[int]]
            updates: list[list[tuple[int, ...]]]
            tasks, updates = [[] for _ in range(comm.size)], [[] for _ in range(comm.size)]
            for g, peer in sorted(destinations.items()):
                tasks[peer].append(g)
                updates[self.task_homes[g]].append((g, comm.rank, peer))
            batch = self.cfg.parallel.contact_query_batch
            rounds[0] = max(
                (max(len(a), len(b)) + batch - 1) // batch for a, b in zip(tasks, updates)
            )
            packing = HistoryPacking(self) if destinations else None
        if not rounds[0]:
            return False
        incoming, home_updates = [], []

        def receive(packet: tuple[Any, ...]) -> None:
            transfer, changes = packet
            if transfer is not None:
                if comm.rank == 0:
                    raise ValueError("contact migration sent a task to the empty coordinator")
                incoming.append(transfer)
            home_updates.extend(changes)

        for index in range(int(rounds[0])):

            def request(peer: int) -> tuple[Any, ...] | None:
                ids = tasks[peer][index * batch : (index + 1) * batch]
                changes = updates[peer][index * batch : (index + 1) * batch]
                return (
                    (pack_history(self, ids, packing=packing) if ids else None, changes)
                    if ids or changes
                    else None
                )

            self._search_exchange().roundtrip(
                request, receive, lambda unused: None, label="contact history migration"
            )
        with ds.collective_phase(comm, "contact migration commit"):
            changed = bool(destinations or incoming)
            staged, state = merge_histories(self, destinations, incoming) if changed else ({}, None)
            overrides, seen = dict(self.home_overrides), set()
            for g, old, new in home_updates:
                if g in seen or g not in self._home_metadata or overrides.get(g, comm.rank) != old:
                    raise ValueError("contact migration has inconsistent home custody")
                seen.add(g)
                if new == comm.rank:
                    overrides.pop(g, None)
                else:
                    overrides[g] = new
        # No user callbacks or communication after publication begins.
        if state is not None:
            publish_state(self.state, state)
        for name, value in staged.items():
            setattr(self, name, value)
        self.home_overrides = overrides
        self.migration_routes_active = True
        self.balance_ready = False  # old per-rank activity counts precede this custody change
        # Physical face ownership/reference did not change. Retain owner
        # geometry indices, known topology and reference certificates.
        # Request routes detect changed inventories collectively at the
        # next fetch. A rank participating only in the agreement/home
        # directory keeps its live numbering, histories and compact caches.
        # Other ranks' migration still invalidates shared routes through
        # their ordinary global check.
        if changed:
            self._compact_setup = None
        self.stats.migration_calls += 1
        self.stats.migrated_slaves += len(destinations)
        self.stats.migration_seconds += time.perf_counter() - started
        return True

    def rebalance_slaves(self) -> bool:
        """Balance work classes collectively, never FEM ownership."""
        from imppy.contact.distributed.balance import (
            select_transfers,
            summary_packet,
            task_classes,
            task_summary,
            transfer_quotas,
            unpack_summaries,
        )

        started = time.perf_counter()
        # The completed diagnostic MAX already provides this evidence. If
        # active work has attained its integer lower bound, migration
        # cannot lower its critical-path count. Do not move cold/track-only
        # tasks just to prettify secondary counts, or add a scheduling
        # collective here.
        self.stats.balance_checks += 1
        # Zero active work has the same lower bound (zero). Searching for a
        # prettier cold/tracker partition before contact, or after
        # separation, cannot improve the active law and needlessly rebuilds
        # ghost routes.
        if self.stats.balance_active_peak <= (self.last_active + self.comm.size - 2) // (
            self.comm.size - 1
        ):
            self.stats.balance_skips += 1
            self.stats.balance_seconds += time.perf_counter() - started
            return False
        with ds.collective_phase(self.comm, "contact balance summary"):
            classes = task_classes(self)
            summary = task_summary(self, classes)
            packet = summary_packet(summary)
            received = np.empty((self.comm.size, 96), dtype=np.uint8)
        self.comm.Allgather(packet, received)
        ds.COMMUNICATION.mpi["Allgather"] += 1
        self.stats.received_bytes += (self.comm.size - 1) * packet.nbytes
        with ds.collective_phase(self.comm, "contact balance selection"):
            summaries = unpack_summaries(received)
            # Balance active law work without equalizing unrelated
            # secondary classes. Their only constraint is to preserve the
            # previous peak total task count, preventing slow cold/tracker
            # accumulation.
            quotas = transfer_quotas(summaries, active_first=True)
            destinations = select_transfers(self, classes, summaries, quotas)
        changed = self.migrate_slaves(destinations) if quotas else False
        self.stats.balance_seconds += time.perf_counter() - started
        return changed

    def _route_surface_areas(
        self, areas: dict[int, float], effective: dict[int, float], entries: SlaveEntries
    ) -> tuple[dict[int, float], dict[int, float], SlaveEntries]:
        """Forward home-aggregated shares only for migrated slaves."""
        from imppy.contact.distributed.transport import exchange_arrays

        if not self.migration_routes_active:
            return areas, effective, entries
        from imppy.contact.distributed.migration import route_slave_entries

        routed_entries = route_slave_entries(
            self.comm,
            entries,
            {g: self.home_overrides.get(g, self.comm.rank) for g in areas},
            self.stats,
        )
        with ds.collective_phase(self.comm, "contact migrated surface packing"):
            ids: list[list[int]]
            values: list[list[tuple[float, ...]]]
            ids, values = [[] for _ in range(self.comm.size)], [[] for _ in range(self.comm.size)]
            retained, supported = {}, {}
            for g, area in areas.items():
                peer = self.home_overrides.get(g, self.comm.rank)
                if peer == self.comm.rank:
                    retained[g], supported[g] = area, effective[g]
                else:
                    ids[peer].append(g)
                    values[peer].append((area, effective[g]))
        incoming_ids = exchange_arrays(self.comm, ids, integer=True, stats=self.stats)
        incoming_values = exchange_arrays(self.comm, values, width=2, stats=self.stats)
        with ds.collective_phase(self.comm, "contact migrated surface receipt"):
            for source, (ii, vv) in enumerate(zip(incoming_ids, incoming_values)):
                if len(ii) != len(vv):
                    raise ValueError("migrated contact surface packet length mismatch")
                for node, (area, support) in zip(ii.ravel(), vv):
                    g = int(node)
                    if g in retained or self.task_homes.get(g) != source:
                        raise ValueError(
                            "migrated contact surface has duplicate or incorrect custody"
                        )
                    retained[g], supported[g] = float(area), float(support)
            if any(
                g not in self.task_metadata
                and (g not in self._home_metadata or g in self.home_overrides)
                for g in retained
            ):
                raise ValueError("contact surface arrived without its task metadata")
            if routed_entries is None or set(routed_entries) != set(retained):
                raise ValueError(
                    "contact entry tables and slave measures disagree after the surface route"
                )
        return retained, supported, routed_entries

    def _routed_task_tables(
        self,
        areas: dict[int, float],
        effective: dict[int, float],
        entries: SlaveEntries,
        home_volume: VolumeTable | None,
    ) -> tuple[dict[int, float], dict[int, float], SlaveEntries, VolumeTable | None]:
        """Route migrated slaves' rows to their task hosts (full route)."""
        assigned_volume = None if home_volume is None else home_volume.select(areas)
        if assigned_volume is not None and self.migration_routes_active:
            from imppy.contact.distributed.volume import route_slave_volume

            assigned_volume = route_slave_volume(
                self.comm,
                assigned_volume,
                {g: self.home_overrides.get(g, self.comm.rank) for g in assigned_volume},
                self.stats,
            )
        areas, effective, entries = self._route_surface_areas(areas, effective, entries)
        return areas, effective, entries, assigned_volume

    def _task_tables(
        self,
        areas: dict[int, float],
        effective: dict[int, float],
        entries: SlaveEntries,
        home_volume: VolumeTable | None,
        *,
        flipped: bool,
    ) -> tuple[dict[int, float], dict[int, float], SlaveEntries, VolumeTable | None]:
        """Map this refresh's HOME tables to this custodian's task tables.

        The full route (_routed_task_tables) forwards every migrated slave
        at every refresh, although a deletion changes the rows of a few
        nodes only. A home that holds the tables of its previous refresh
        (_route_record) forwards instead the migrated slaves whose area,
        effective measure, entry rows/faces (bit for bit) or volume row
        (object identity: NodeVolume.with_activity returns the row itself
        when its cells kept their activity) changed. Each task host already
        holds the previous refresh's rows of the others -- received then,
        or carried by a later migration -- and rebuilds its tables in the
        full route's order. No value is recomputed: a home sums shares in
        entry-source order, a host copies. Every rank agrees the route
        before entering one (one MAX: full / changed rows / none). The full
        route stays at the first refresh, on a body's `reordered` flip
        (entry sources and share order change), when a migrated slave
        enters or leaves a home's measures, and without entry or volume
        tables. A host whose rows are all the held ones keeps its
        VolumeTable object, and with it the generation-local native inputs.
        Surface publication checks the custody digest before binding the
        new partition.
        """
        tables = None
        if not self.migration_routes_active:
            # No slave ever moved: the home tables are the task tables.
            # Keep the held volume generation.
            tables = (areas, effective, entries, self._held_volume(areas, home_volume))
        else:
            with ds.collective_phase(
                self.comm, "contact task route decision", max_count=2
            ) as agreed:
                changed = self._changed_tasks(areas, effective, entries, home_volume, flipped)
                agreed[:] = (float(changed is None), float(bool(changed)))
            if not agreed[0]:
                # A global cache hit requires every rank to have both.
                assert home_volume is not None and changed is not None
                tables = self._patched_task_tables(
                    areas, effective, entries, home_volume, changed, bool(agreed[1])
                )
                self.stats.task_routes_patched += 1
                self.stats.task_routes_exchanged += int(bool(agreed[1]))
                self.stats.task_rows_routed += len(changed)
            else:
                self.stats.task_routes_full += 1
        if tables is None:
            return self._routed_task_tables(areas, effective, entries, home_volume)
        return tables

    def _held_volume(
        self, areas: dict[int, float], home_volume: VolumeTable | None
    ) -> VolumeTable | None:
        """Reuse the held table if it has these rows, else select them."""
        if home_volume is None:
            return None
        held: VolumeTable | None = getattr(self.part, "assigned_slave_volume", None)
        if (
            held is not None
            and len(held) == len(areas)
            and all(held.get(g) is home_volume[g] for g in areas)
        ):
            return held
        return home_volume.select(areas)

    def _changed_tasks(
        self,
        areas: dict[int, float],
        effective: dict[int, float],
        entries: SlaveEntries,
        home_volume: VolumeTable | None,
        flipped: bool,
    ) -> list[int] | None:
        """Return the migrated slaves with changed forwarded rows, or None.

        Local work inside the route decision phase.
        """
        record = getattr(self, "_route_record", None)
        if (
            record is None
            or flipped
            or entries is None
            or home_volume is None
            or getattr(self.part, "assigned_slave_entries", None) is None
            or getattr(self.part, "assigned_slave_volume", None) is None
        ):
            return None
        last_areas, last_effective, last_entries, last_volume = record
        if last_entries is None or last_volume is None:
            return None
        rank, overrides = self.comm.rank, self.home_overrides
        # Under limits.orphan_node_policy 'retain' a home never loses a
        # measure; otherwise a lost migrated slave must leave its host's
        # tables, which only the full route does.
        if any(overrides.get(g, rank) != rank for g in last_areas.keys() - areas.keys()):
            return None
        changed = []
        for g in areas:
            if overrides.get(g, rank) == rank:
                continue
            if g not in last_areas:
                return None
            if not (
                _same_bits(areas[g], last_areas[g])
                and _same_bits(effective[g], last_effective[g])
                and home_volume[g] is last_volume[g]
                and _same_bits(entries[g], last_entries[g])
                and _same_bits(entry_faces(entries, g), entry_faces(last_entries, g))
            ):
                changed.append(g)
        return changed

    def _patched_task_tables(
        self,
        areas: dict[int, float],
        effective: dict[int, float],
        entries: SlaveEntries,
        home_volume: VolumeTable,
        changed: list[int],
        exchange: bool,
    ) -> tuple[dict[int, float], dict[int, float], SlaveEntries, VolumeTable]:
        """Build the full route's task tables, forwarding only `changed`.

        With `exchange` every rank enters the full route's own calls, in
        its order, on the changed rows; without, no rank has any.
        """
        from imppy.contact.distributed.volume import VolumeTable, route_slave_volume

        rank = self.comm.rank
        got_volume: Mapping[int, NodeVolume] | None
        if exchange:
            got_volume = route_slave_volume(
                self.comm,
                home_volume.select(changed),
                {g: self.home_overrides[g] for g in changed},
                self.stats,
            )
            got_areas, got_effective, got_entries = self._route_surface_areas(
                {g: areas[g] for g in changed},
                {g: effective[g] for g in changed},
                entries.subset(changed),
            )
        else:
            got_volume, got_areas, got_effective, got_entries = {}, {}, {}, SlaveEntries()
        with ds.collective_phase(self.comm, "contact task route patch"):
            held_areas, held_effective = self.part.assigned_slave_areas, self.effective_slave_areas
            held_entries, held_volume = (
                self.part.assigned_slave_entries,
                self.part.assigned_slave_volume,
            )
            if held_entries is None or held_volume is None or got_volume is None:
                raise ValueError("contact route patch requires entry and volume tables")
            incoming: dict[int, list[int]] = {}
            for g in held_areas:
                # HEAD's semantics (_route_surface_areas,
                # exposed_task_metadata): a held slave without a recorded
                # home is this rank's own; the custody digest counts it the
                # same way
                source = self.task_homes.get(g, rank)
                if source != rank:
                    incoming.setdefault(source, []).append(g)
            held = {g for nodes in incoming.values() for g in nodes}
            if not got_areas.keys() <= held or set(got_volume) != set(got_areas):
                raise ValueError(
                    "a patched contact task route delivered a slave this custodian does not hold"
                )
            # The full route's order: this home's own tasks in home order,
            # then each source home's (ascending rank), in that home's
            # (ascending node) order.
            task_areas, task_effective, rows, faces, volume = {}, {}, {}, {}, {}
            for g in areas:
                if self.home_overrides.get(g, rank) == rank:
                    task_areas[g], task_effective[g] = areas[g], effective[g]
                    rows[g], faces[g], volume[g] = (
                        list(entries[g]),
                        entry_faces(entries, g),
                        home_volume[g],
                    )
            for source in sorted(incoming):
                for g in sorted(incoming[source]):
                    if g in got_areas:
                        task_areas[g], task_effective[g] = got_areas[g], got_effective[g]
                        rows[g], faces[g], volume[g] = (
                            got_entries[g],
                            entry_faces(got_entries, g),
                            got_volume[g],
                        )
                    else:
                        task_areas[g], task_effective[g] = held_areas[g], held_effective[g]
                        rows[g], faces[g] = list(held_entries[g]), entry_faces(held_entries, g)
                        volume[g] = held_volume[g]
            if any(
                g not in self.task_metadata
                and (g not in self._home_metadata or g in self.home_overrides)
                for g in task_areas
            ):
                raise ValueError("contact surface arrived without its task metadata")
            task_entries = SlaveEntries(sorted(rows.items()), faces)
            kept = len(volume) == len(held_volume) and all(
                held_volume.get(g) is row for g, row in volume.items()
            )
            task_volume = held_volume if kept else VolumeTable(volume)
        return task_areas, task_effective, task_entries, task_volume

    def refresh_surface(
        self,
        activity: npt.NDArray[np.float64],
        displacement: npt.ArrayLike,
        *,
        step: int,
        defer_body: bool = False,
    ) -> tuple[ContactStepAccum | None, dict[str, Any] | None]:
        """Expose faces and close lost support at the accepted endpoint.

        One contact owner keeps every possible slave's history. Only its
        existing ghost face IDs are queried for survival; no global live
        mask. The caller owns energy-transfer booking and the surrounding
        rollback transaction.
        """
        if self.surface is None:
            return None, None
        p = self.part
        reordered = tuple(getattr(self.surface, "reordered", ()))
        faces, areas, effective, delta, entries = self.surface.refresh(
            activity, ACTIVITY_FLOOR + 1e-8, self.stats
        )
        home_volume = self.surface.home_volume
        # this refresh's HOME tables: published below as the record of what
        # every task host holds
        home: tuple[dict[int, float], dict[int, float], SlaveEntries, VolumeTable | None] = (
            areas,
            effective,
            entries,
            home_volume,
        )
        areas, effective, entries, assigned_volume = self._task_tables(
            *home, flipped=tuple(getattr(self.surface, "reordered", ())) != reordered
        )
        from imppy.contact.distributed.migration import exposed_task_metadata

        with ds.collective_phase(self.comm, "surface metadata preparation"):
            self.task_metadata, self.task_homes = exposed_task_metadata(
                self.task_metadata, self.task_homes, self._home_metadata, areas, self.comm.rank
            )
            info = {
                body: tuple(int(v) for v in row)
                for body, row in zip(("plate", "bullet"), delta)
                if row[0] or row[1]
            }
            features = (
                replace(
                    p.features,
                    loops=self.surface.feature_loops,
                    owner_of=self.surface.feature_owner_of,
                    face_numbers=self.surface.feature_numbers,
                    face_hosts=self.surface.feature_hosts,
                )
                if p.features is not None
                else None
            )
            slave_metadata = {g: self.task_metadata[g] for g in areas}
            n_faces = int(delta[int(p.setup.reverse_pass), 2])
            if self.comm.size >= 1 << 21:
                raise ValueError(
                    "the contact custody digest is exact in the float64 SUM below 2^21 ranks"
                )
            counts = np.asarray(
                [
                    len(areas),
                    len(self.surface.retained),
                    _custody_digest(
                        self.comm.rank, home[0], self.home_overrides, areas, self.task_homes
                    ),
                ],
                dtype=np.int64,
            )
        # one SUM: the task slaves, the retained orphans -- each held by
        # exactly one home custodian -- and the custody digest lanes, each
        # below 2^32
        counts = ds.reduce_sum(self.comm, counts)
        n_slaves = int(counts[0])
        self.surface_events["orphan_nodes_in_contact"] = int(
            counts[1]
        )  # a gauge, the same on every rank
        with ds.collective_phase(self.comm, "surface metadata publication"):
            # the reduced digest is the same on every rank: a nonzero one
            # refuses on all, before publication
            if int(counts[2]) % _DIGEST_MODULUS:
                raise ValueError(
                    "(B stage 1) contact task custody digest is nonzero: a home's "
                    "migrated slaves and "
                    "what their task hosts hold under that home disagree"
                )
            self.part = replace(
                p,
                faces=faces,
                assigned_slave_areas=areas,
                features=features,
                assigned_slave_metadata=slave_metadata,
                assigned_slave_entries=entries,
                slave_volume=home_volume,
                assigned_slave_volume=assigned_volume,
                global_faces=n_faces,
                global_slaves=n_slaves,
            )
            if self.kernels.distributed_contact is None:
                self.face_of = {f.number: i for i, f in enumerate(faces)}
            self.effective_slave_areas = effective
            self._compact_topology = None
            self._route_record = home
        if not info:
            return None, None
        # Exposed tasks need their first owner-derived endpoint before
        # their histories can move. Recompute work classes on the new
        # surface first; the previous law's per-rank counts are no longer
        # current evidence.
        self.balance_ready = False
        # A newly exposed interface may have a different face owner. Drop
        # requester knowledge on every rank before routing stored support.
        # Geometry/area-only changes leave physical face ownership
        # unchanged.
        self._search_topology = {}
        if self.kernels.distributed_contact is not None:
            from imppy.contact.distributed.native import NativeContactBoundary

            acc = NativeContactBoundary.close_surface(
                self,
                displacement,
                sorted(set(p.assigned_slave_areas) - set(areas)),
                step,
                defer_body=defer_body,
            )
        else:
            live: dict[int, ContactFace] = {}
            needed = tuple(f.number for f in self.faces)

            def live_faces(query: tuple[int, ...]) -> tuple[ContactFace, ...] | None:
                face_of = self.face_of
                if face_of is None:
                    raise RuntimeError("contact surface lookup requires a face index")
                return tuple(faces[face_of[g]] for g in query if g in face_of) or None

            self._search_exchange().roundtrip(
                lambda peer: needed if needed and peer != 0 else None,
                live_faces,
                lambda reply: live.update((f.number, f) for f in reply),
                label="surface history lookup",
            )
            coords = p.setup.ref_coords + np.asarray(displacement).reshape(3, -1).T
            du = (
                np.zeros_like(coords)
                if self.previous_mesh_coords is None
                else coords - self.previous_mesh_coords
            )
            hosts = np.asarray([self.metadata[int(g)][0] for g in self.nodes], dtype=np.int64)
            du_ghost = self._fetch_fields(self.nodes, hosts, du, phase="closure")
            with ds.collective_phase(self.comm, "surface history closure"):
                acc, events = ContactStepAccum(), {"pairs_closed": 0, "keys_remapped": 0}
                o2n = np.asarray(
                    [i if f.number in live else -1 for i, f in enumerate(self.faces)],
                    dtype=np.int64,
                )
                remap_role_histories(
                    self.state,
                    o2n,
                    du_ghost,
                    acc,
                    kernels=self.kernels,
                    step=step,
                    ev=events,
                    deleted_masters=True,
                )
                lmf = self.state.last_master_face[0]
                if lmf is not None:
                    hit = lmf >= 0
                    lmf[hit] = o2n[lmf[hit]]
                    self.state.last_master_xieta[0][lmf < 0] = 0.0
                for node, face in list(self.state.rev_last_face.items()):
                    if o2n[face] < 0:
                        self.state.rev_last_face.pop(node, None)
                        self.state.rev_entry_normal.pop(node, None)
                local_nodes = {int(g): i for i, g in enumerate(self.nodes)}
                for node in sorted(set(p.assigned_slave_areas) - set(areas)):
                    if node in local_nodes:
                        n = local_nodes[node]
                        events["pairs_closed"] += close_and_drop_pair(
                            self.state, n, du_ghost, acc, kernels=self.kernels, step=step
                        )
                        if lmf is not None:
                            lmf[n] = -1
                        self.state.rev_last_face.pop(n, None)
                        self.state.rev_entry_normal.pop(n, None)
                self.faces = tuple(live.get(f.number, f) for f in self.faces)
                # Deletion transfers are checked locally for finite,
                # nonnegative energy before reduction; no released-Et
                # subset bound applies here.
                transfer_bound(acc, deletion_closures=True)
                # the per-event maxima (MAXIMUM_FIELDS:
                # overlap_accepted_max) reduce by MAX
                sum_fields = tuple(
                    f.name for f in dataclass_fields(acc) if f.name not in MAXIMUM_FIELDS
                )
                reduction = ds.MixedReduction(
                    self.comm, len(sum_fields) + len(events), len(MAXIMUM_FIELDS)
                )
                reduction.sums[:] = [getattr(acc, name) for name in sum_fields] + list(
                    events.values()
                )
                reduction.maxima[:] = [getattr(acc, name) for name in MAXIMUM_FIELDS]
            sums, maxima = ds.reduce_mixed(reduction)
            for name, value in zip(sum_fields, sums):
                setattr(acc, name, type(getattr(acc, name))(value))
            for name, value in zip(MAXIMUM_FIELDS, maxima):
                setattr(acc, name, float(value))
            for key, value in zip(events, sums[len(sum_fields) :]):
                self.surface_events[key] = self.surface_events.get(key, 0) + int(value)
        self.surface_events["rebuilds"] += 1
        self.surface_events["faces_removed"] += int(delta[:, 0].sum())
        self.surface_events["faces_exposed"] += int(delta[:, 1].sum())
        self.surface_events["released_E"] += acc.released_E + acc.sep_E
        self.surface_events["released_Et"] += acc.released_Et
        return acc, info

    def has_moved(self, displacement: npt.ArrayLike) -> bool:
        """Agree if the mesh moved, including the empty master rank."""
        if self.previous_mesh_coords is None:
            return False
        coords = self.part.setup.ref_coords + np.asarray(displacement).reshape(3, -1).T
        moved = np.any(
            coords[self.part.mesh.owned_vertices]
            != self.previous_mesh_coords[self.part.mesh.owned_vertices]
        )
        return bool(ds.reduce_max(self.comm, int(moved)))

    def _needed_history(
        self, *, tracker_nodes: npt.NDArray[np.int64] | None = None
    ) -> tuple[set[int], set[int], set[int]]:
        """Read history, damping and tracker support at one sync boundary.

        The shared support walker includes damping already. Native queries
        keep endpoint arrays private; migration's Python view uses the same
        walker.
        """
        from imppy.contact.state import _history_support

        s = self.state
        backend = existing_native_history(s)
        faces, nodes = _history_support(s, backend)
        extra: set[int] = set()
        if backend is not None:
            tracked = backend.tracked(tracker_nodes)
            nodes.update(n for n, _ in tracked)
            faces.update(f for _, f in tracked)
            for _, f in tracked:
                extra.update(self.faces[f].neighbors)
        elif (last_face := s.last_master_face[0]) is not None:
            tracked_nodes = (
                np.nonzero(last_face >= 0)[0]
                if tracker_nodes is None
                else tracker_nodes[last_face[tracker_nodes] >= 0]
            )
            nodes.update(int(n) for n in tracked_nodes)
            # Complete warm-start rings, including faces outside the
            # global-search prism. Neighbor ids are already global and
            # need not be stored on this rank yet.
            for f in last_face[tracked_nodes]:
                faces.add(int(f))
                extra.update(self.faces[int(f)].neighbors)
        mandatory = {self.faces[f].number for f in faces}
        return (mandatory | extra, {int(self.nodes[n]) for n in nodes}, mandatory)

    def _fetch_fields(
        self,
        nodes: npt.NDArray[np.int64],
        hosts: npt.NDArray[np.int64],
        *local_fields: npt.NDArray[np.float64],
        phase: str = "ghosts",
        prepare: Callable[..., Any] | None = None,
        max_values: npt.NDArray[np.float64] | None = None,
    ) -> np.ndarray:
        """Fetch column blocks from physical owners, requested rows only.

        Blocks may be strided views of component-major FEM vectors. Their
        row numbering must match the partition; their widths/order must
        agree on all ranks, including an empty master. The phase selects a
        bounded cache; its result is borrowed until that phase's next
        fetch. No field is cached.
        """
        if phase not in ("slaves", "history", "ghosts", "closure", "features"):
            raise KeyError(phase)
        exchange = self._field_exchanges.get(phase)
        if exchange is None:
            exchange = self._field_exchanges[phase] = OwnerExchange(
                self.comm, self.local_of, self.part.mesh.owned_vertices
            )
        rebuild = getattr(self, "_slave_route_rebuild", None) if phase == "slaves" else None
        result = exchange.fetch_requested(
            nodes,
            hosts,
            *local_fields,
            stats=self.stats,
            rebuild=rebuild,
            prepare=prepare,
            max_values=max_values,
        )
        if phase == "slaves":
            self._slave_route_rebuild = None
        return result

    def evaluate(
        self,
        u_h: NodalField,
        v_h: NodalField,
        dt: float,
        *,
        do_viz: bool,
        force_vec: ArrayVector,
        history_force_vec: ArrayVector,
        penH1: ArrayField | None,
        maskH1: ArrayField | None,
        reactH1: ArrayField | None,
        mlump_arr: npt.NDArray[np.float64],
        step: int,
        t_now: float,
        report: Callable[..., Any] = print,
        speculative: bool = False,
        cell_activity: npt.NDArray[np.float64] | None = None,
        removal_event: bool = False,
    ) -> dict[str, Any]:
        """Run the collective contact call on rank-local physical fields.

        The driver prepares ContactState once before this call, just as for
        serial contact. Ghost relabeling preserves every stateful channel.
        Writes fully cumulated force/viz vectors and returns global scalar
        diagnostics plus owned LOCAL nodal stiffness arrays. The caller's
        do_viz must be rank-uniform (shared output config and step); it
        selects both the return-packet width and the existing visualization
        exchanges.
        """
        interval = self.cfg.parallel.contact_balance_interval
        if interval and not speculative and self.balance_ready and self.stats.calls % interval == 0:
            self.rebalance_slaves()
        if self.kernels.distributed_contact is not None:
            from imppy.contact.distributed.native import NativeContactBoundary

            if self._native_boundary is None:
                self._native_boundary = NativeContactBoundary.build(self)
            return self._native_boundary.evaluate(
                self,
                u_h,
                v_h,
                dt,
                do_viz=do_viz,
                force_vec=force_vec,
                history_force_vec=history_force_vec,
                penH1=penH1,
                maskH1=maskH1,
                reactH1=reactH1,
                mlump_arr=mlump_arr,
                step=step,
                t_now=t_now,
                report=report,
                speculative=speculative,
                cell_activity=cell_activity,
                removal_event=removal_event,
            )
        with ds.collective_phase(self.comm, "contact input preparation"):
            raise ValueError(
                "nodal contact MPI requires the native distributed geometry and volume controller"
            )

    def local_metrics(self) -> dict[str, Any]:
        metrics = {
            "rank": int(self.comm.rank),
            "owned_faces": len(self.part.faces),
            "owned_slaves": len(self.part.assigned_slave_areas),
            **{name: getattr(self.stats, name) for name in self.stats.__dataclass_fields__},
        }
        # This is an explicit observation boundary. Per-evaluation
        # statistics carry only scalars; read the current controller's
        # detailed totals here, including after a fork, rollback or task
        # reconfiguration.
        if self._native_boundary is not None:
            details = self._native_boundary.report_metrics(self)
            for name in ("phase_work_by_label", "law_stage_seconds", "lending"):
                if name in details:
                    value = details[name]
                    metrics[name] = dict(value) if isinstance(value, dict) else list(value)
        return metrics

    def stored_slip_energy(self) -> float:
        return float(ds.reduce_sum(self.comm, sum(self.state.slip_stored_E.values())))
