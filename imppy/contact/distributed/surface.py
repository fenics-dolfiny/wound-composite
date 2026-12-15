"""Partition-local volume faces and the surface exposed by cell deletion.

Partition interfaces and physical-feature halos exchange element activity.
Each surface face lives on its surviving volume owner. A fixed HOME
custodian aggregates each possible slave's reference measures; its pair
history resides on the current task host and migrates with balancing.
Ordinary updates remain distributed. An exceptional exposed-boundary retry
gathers detached live master-body geometry onto all ranks for its proof; it
does not redistribute the runtime mesh.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact.distributed.entries import EntryFace, SlaveEntries, pack_entry, unpack_entries
from imppy.contact.distributed.transport import OwnerExchange, exchange_arrays
from imppy.contact.geometry import polygon_normal_newell, polygon_normals_newell
from imppy.contact.setup import face_edge_neighbors
from imppy.contact.surface import _reference_face_areas, face_area
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.contact.distributed.solver import DistributedContactStats
    from imppy.contact.distributed.volume import (
        ReferenceCell,
        ReferenceFace,
        VolumePartitions,
        VolumeTable,
    )
    from imppy.contact.setup import ContactSetup, ContactTopology
    from imppy.contact.surface import FaceAdjacency


@dataclass(frozen=True, slots=True)
class ContactFace:
    """Stable face identity, owner connectivity and search ordering."""

    number: int
    vertices: tuple
    owner_vertices: tuple
    neighbors: tuple
    order: int = -1
    activity: float = 1.0
    feature_support: tuple = ()  # immutable complete physical patches, global node IDs
    # optional global cell ID, reference V, Dbar(6), layer stiffness per
    # unit area
    nodal_owner: tuple = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "feature_support", tuple(tuple(patch) for patch in self.feature_support)
        )
        owner = tuple(self.nodal_owner)
        if owner:
            if (
                len(owner) != 9
                or isinstance(owner[0], (bool, np.bool_))
                or not isinstance(owner[0], (int, np.integer))
                or owner[0] < 0
                or not np.all(np.isfinite(owner[1:]))
                or owner[1] <= 0.0
                or owner[8] <= 0.0
            ):
                raise ValueError("invalid nodal contact master reference owner")
            owner = (int(owner[0]), *(float(x) for x in owner[1:]))
        object.__setattr__(self, "nodal_owner", owner)

    def __reduce__(
        self,
    ) -> tuple[
        type[ContactFace],
        tuple[
            int,
            tuple[int, ...],
            tuple[int, ...],
            tuple[int, ...],
            int,
            float,
            tuple[tuple[int, ...], ...],
            tuple[float, ...],
        ],
    ]:
        """Serialize the record without repeated dataclass reflection.

        Face topology travels in search replies; coordinates and geometry
        are separate, evaluation-local payloads. The constructor restores
        every field, including activity and canonical order after surface
        rebuilding.
        """
        return (
            type(self),
            (
                self.number,
                self.vertices,
                self.owner_vertices,
                self.neighbors,
                self.order,
                self.activity,
                self.feature_support,
                self.nodal_owner,
            ),
        )

    @classmethod
    def from_record(
        cls,
        record: tuple[
            int, list[int], list[int], list[int], int, float, list[list[int]], tuple[float, ...]
        ],
    ) -> ContactFace:
        """Restore the native record with immutable connectivity."""
        return cls(record[0], *(tuple(vertices) for vertices in record[1:4]), *record[4:])  # type: ignore[call-arg, arg-type]


@dataclass(frozen=True, slots=True)
class SurfaceSide:
    """A volume owner's side of a face; interface faces have two sides."""

    number: int
    element: int
    other_element: int
    other_rank: int
    body: int
    vertices: tuple
    owner_vertices: tuple
    neighbors: tuple
    initial_order: int
    selected: bool
    share: float
    # Reference tributary share and orientation, matching the serial table:
    # before its body's first rebuild the serial setup table's (share,
    # outward normal) of face `initial_order`; after it the rebuilt loop's
    # (adj.loops[f][side]: face_area / count, its Newell normal)
    # -- nts.rebuild_eroded_surface's rule
    entry_share: float = 0.0
    entry_normal: tuple = (0.0, 0.0, 0.0)
    share_live: float = 0.0
    normal_live: tuple = (0.0, 0.0, 0.0)
    entry_faces: tuple = ()
    entry_normals: tuple = ()
    live_face: EntryFace | None = None
    nodal_owner: tuple = ()


@dataclass(frozen=True, slots=True)
class FeatureFace:
    """Potential physical boundary, independent of contact selection."""

    owners: tuple
    hosts: tuple
    loops: tuple
    number: int = -1


@dataclass(frozen=True, slots=True)
class FeaturePartition:
    """One vertex-star halo around owned faces; no global replica."""

    faces: tuple
    metadata: dict
    loops: tuple
    # Per live loop, the element that still owns it -- the evidence that
    # pairs the sides of a contested edge (owner-paired classification). It
    # costs no communication: the owner ids already travel in
    # FeatureFace.owners and the surviving side is already resolved here.
    owner_of: tuple = ()
    face_numbers: tuple = ()
    face_hosts: tuple = ()

    def __post_init__(self) -> None:
        # The two are parallel arrays, so replacing `loops` without
        # `owner_of` would silently pair a contested edge by the owners of
        # other faces. Empty means no owner evidence, which is the
        # shared-feature classification behaviour; anything else must
        # match, and is checked where the mistake is made rather than deep
        # inside the topology.
        if self.owner_of and len(self.owner_of) != len(self.loops):
            raise ValueError("feature halo owners must have one entry per live loop")
        if (self.face_numbers or self.face_hosts) and (
            len(self.face_numbers) != len(self.loops) or len(self.face_hosts) != len(self.loops)
        ):
            raise ValueError("feature owner routes must have one entry per live loop")


@dataclass(frozen=True, slots=True)
class SurfacePartition:
    """Mesh-derived local adjacency, not user configuration."""

    element_ids: np.ndarray
    sides: tuple
    contact_hosts: np.ndarray
    assigned_metadata: dict
    master_body: int = 0
    features: FeaturePartition | None = None
    # HOME's potential unique-cell star; never a global table
    slave_volume: VolumeTable | None = None
    nodal_support: bool = False
    master_cells: tuple = ()


def build_feature_partitions(
    topo: ContactTopology,
    setup: ContactSetup,
    rank_faces: list[list[ContactFace]],
    surface_parts: list[SurfacePartition] | None,
    vertex_hosts: npt.NDArray[np.int64],
    element_hosts: npt.NDArray[np.int64],
    volume: VolumePartitions | None = None,
) -> list[FeaturePartition]:
    """Root-only potential support.

    Runtime changes only its surviving sides.
    """
    body = int(setup.reverse_pass)
    if surface_parts is None:
        templates = [
            FeatureFace((), (), (tuple(loop), None)) for loop in topo.feature_surfaces[body]
        ]
        if volume is not None:
            physical = {}
            for cell in volume.cells.values():
                for face in cell.faces:
                    if face.other_element < 0:
                        physical[tuple(sorted(face.vertices))] = (cell, face)
            templates = [
                FeatureFace(
                    (physical[tuple(sorted(loop))][0].number, -1),
                    (physical[tuple(sorted(loop))][0].host, -1),
                    (tuple(loop), None),
                    physical[tuple(sorted(loop))][1].number,
                )
                for loop in topo.feature_surfaces[body]
            ]
    else:
        adj: FaceAdjacency = topo.adjacency  # type: ignore[assignment]
        templates = [
            FeatureFace(
                tuple(map(int, owners)),
                tuple(int(element_hosts[e]) if e >= 0 else -1 for e in owners),
                adj.loops[f],
                f,
            )
            for f, owners in enumerate(adj.owners)
            if adj.body[f] == body
        ]
    incident: dict[int, set[int]] = {}
    for f, face in enumerate(templates):
        for node in face.loops[0]:
            incident.setdefault(node, set()).add(f)
    result = []
    for rank, selected in enumerate(rank_faces):
        vertices = (
            {
                v
                for s in surface_parts[rank].sides
                if s.body == body and s.selected
                for v in s.vertices
            }
            if surface_parts is not None
            else {v for f in selected for v in f.vertices}
        )
        needed = sorted({f for v in vertices for f in incident[v]})
        faces = tuple(templates[f] for f in needed)
        nodes = sorted({v for f in faces for v in f.loops[0]})
        live = tuple(f for f in faces if not f.owners or f.owners[1] < 0)
        loops = tuple(f.loops[0] for f in live)
        owner_of = tuple(int(f.owners[0]) if f.owners else -1 for f in live)
        result.append(
            FeaturePartition(
                faces,
                {v: (int(vertex_hosts[v]), setup.ref_coords[v]) for v in nodes},
                loops,
                owner_of,
                tuple(f.number for f in live) if volume is not None else (),
                tuple(f.hosts[0] for f in live) if volume is not None else (),
            )
        )
    return result


def _reference_side_geometry(
    adj: FaceAdjacency,
    topo: ContactTopology,
    setup: ContactSetup,
    initial: Sequence[Mapping[tuple[int, ...], int]],
) -> Iterator[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float, float]]:
    """Yield face/side geometry in the caller's unchanged face/owner order.

    Live and startup loops are kept distinct; neither reversal nor rotation
    is replaced by a sign or an assumed area identity.
    """

    def records() -> Iterator[tuple[tuple[int, ...], Sequence[int]]]:
        for f, owners in enumerate(adj.owners):
            body = int(adj.body[f])
            order = initial[body].get(adj.keys[f], -1)
            for side, eid in enumerate(owners):
                if eid < 0:
                    continue
                live = adj.loops[f][side]
                startup = (
                    (
                        topo.master_el_verts_ord[0][order]
                        if body == 0
                        else topo.bullet_surf_faces[order]
                    )
                    if order >= 0
                    else live
                )
                yield live, startup

    source = iter(records())
    while True:
        chunk = []
        for _ in range(4096):
            try:
                chunk.append(next(source))
            except StopIteration:
                break
        if not chunk:
            return
        live, startup = zip(*chunk)
        try:
            live_areas = _reference_face_areas(live, setup.ref_coords)
            startup_areas = live_areas.copy()
            different = [i for i, (a, b) in enumerate(chunk) if tuple(a) != tuple(b)]
            if different:
                startup_areas[different] = _reference_face_areas(
                    [startup[i] for i in different], setup.ref_coords
                )
            normals: list[npt.NDArray[np.float64]] = [None] * len(chunk)  # type: ignore[list-item]
            lengths = np.fromiter(map(len, live), dtype=np.int64, count=len(live))
            for width in np.unique(lengths):
                rows = np.flatnonzero(lengths == width)
                p = setup.ref_coords[np.asarray([live[i] for i in rows], dtype=np.int64)]
                for i, normal in zip(rows, polygon_normals_newell(p)):
                    normals[int(i)] = normal
        except (ValueError, IndexError, TypeError, FloatingPointError):
            # Invalid/unsupported batches follow the original scalar route;
            # no changed fallback axis, area rule or invalid acceptance.
            for current, old in chunk:
                pts = setup.ref_coords[list(current)]
                yield (
                    polygon_normal_newell(pts),
                    pts.mean(axis=0),
                    face_area(pts),
                    face_area(setup.ref_coords[list(old)]),
                )
            continue
        for i, loop in enumerate(live):
            # Original axis-0 mean and fresh allocation, not a batch
            # reduce.
            center = setup.ref_coords[list(loop)].mean(axis=0)
            yield normals[i], center, float(live_areas[i]), float(startup_areas[i])


def build_surface_partitions(
    topo: ContactTopology,
    setup: ContactSetup,
    maps: list[npt.NDArray[np.int64]],
    element_maps: list[npt.NDArray[np.int64]],
    element_hosts: npt.NDArray[np.int64],
    vertex_hosts: npt.NDArray[np.int64],
    assignments: list[npt.NDArray[np.int64]],
    volume: VolumePartitions | None = None,
) -> list[SurfacePartition]:
    """Build setup-only scatter payloads from the temporary serial mesh."""
    adj: FaceAdjacency = topo.adjacency  # type: ignore[assignment]
    initial = [
        {tuple(sorted(v)): i for i, v in enumerate(faces)}
        for faces in (topo.master_el_verts_ord[0], topo.bullet_surf_faces)
    ]
    # Potential EDGE rings match the serial contact tracker (a vertex-only
    # neighbour is not in its search ring). Runtime queries resolve which
    # members actually survive before using a warm-start ring.
    faces = (
        (f, adj.loops[f][0]) for f in range(adj.n_faces) if adj.body[f] == int(setup.reverse_pass)
    )
    rings = {face: tuple(sorted(adjacent)) for face, adjacent in face_edge_neighbors(faces).items()}
    sides: list[list[SurfaceSide]] = [[] for _ in maps]
    local_elements = [{int(g): i for i, g in enumerate(ids)} for ids in element_maps]
    # the serial setup tables' first entry per face: the side's initial
    # (share, normal). A topology without table attribute at all (a
    # hand-built namespace fixture; every production topology carries them)
    # gives its sides their own loop's. An explicitly present table must
    # carry oriented entries; MPI cannot substitute live-loop normals for a
    # missing delivered table.
    names = ("face_shares_plate", "face_shares_bullet")
    tables = tuple(getattr(topo, name)[0] if hasattr(topo, name) else None for name in names)
    for name, table in zip(names, tables):
        if hasattr(topo, name) and (table is None or getattr(table, "normals", None) is None):
            raise ValueError(
                f"contact: the topology's {name} carries no oriented entry table (shares "
                "and normals)"
            )
    first_entry = []
    for table in tables:
        first: dict[int, int] = {}
        if table is not None:
            for k, face in enumerate(np.asarray(table.faces).tolist()):
                first.setdefault(int(face), k)
        first_entry.append(first)
    owner_centers = np.empty((len(adj.el_verts), 3), dtype=float)
    owner_seen = np.zeros(len(adj.el_verts), dtype=bool)
    reference_geometry = _reference_side_geometry(adj, topo, setup, initial)
    for f, owners in enumerate(adj.owners):
        body = int(adj.body[f])
        order = initial[body].get(adj.keys[f], -1)
        selected = owners[1] >= 0 or body == 1 or adj.keys[f] in topo.master_keys_initial  # type: ignore[operator]
        for side, eid in enumerate(owners):
            if eid < 0:
                continue
            other = int(owners[1 - side])
            rank = int(element_hosts[eid])
            # Preserve the serial startup loop, before any rebuilding
            # changes to the adjacency's outward-from-owner loops.
            loop = (
                (topo.master_el_verts_ord[0][order] if body == 0 else topo.bullet_surf_faces[order])
                if order >= 0
                else adj.loops[f][side]
            )
            live = list(adj.loops[f][side])
            n_live, face_center, live_area, startup_area = next(reference_geometry)
            if not owner_seen[eid]:
                owner_centers[eid] = setup.ref_coords[list(adj.el_verts[eid])].mean(axis=0)
                owner_seen[eid] = True
            if float(np.dot(n_live, face_center - owner_centers[eid])) < 0.0:
                raise ValueError(
                    f"contact face {int(f)}: an oriented loop points into its owning volume"
                )
            k0 = first_entry[body].get(order, -1) if order >= 0 else -1
            table = tables[body]
            share_live, normal_live = live_area / len(live), tuple(float(x) for x in n_live)

            def geometry(vertices: list[int] | tuple[int, ...], sign: int = 1) -> EntryFace:
                vertices = tuple(int(v) for v in vertices)
                return EntryFace(
                    vertices,
                    tuple(int(vertex_hosts[v]) for v in vertices),
                    tuple(tuple(float(x) for x in setup.ref_coords[v]) for v in vertices),
                    sign,
                )

            live_face = geometry(live)
            initial_entries = (
                {
                    int(table.verts[k]): k  # type: ignore[union-attr]
                    for k in range(int(table.loop_ptr[order]), int(table.loop_ptr[order + 1]))  # type: ignore[union-attr]
                }
                if k0 >= 0
                else {}
            )
            initial_loop = (
                tuple(
                    int(v)
                    for v in table.verts[table.loop_ptr[order] : table.loop_ptr[order + 1]]  # type: ignore[union-attr]
                )
                if k0 >= 0
                else tuple(live)
            )
            if k0 < 0:
                entry_faces: tuple[EntryFace, ...] | list[EntryFace] = (live_face,) * len(live)
            else:
                # Canonical tuple/scalar geometry is immutable. Reuse it
                # only within this owner side, preserving first-sign
                # validation order.
                by_sign = {1: live_face} if initial_loop == live_face.vertices else {}
                entry_faces = []
                for vertex in live:
                    sign = int(table.signs[initial_entries[vertex]])  # type: ignore[union-attr]
                    if sign not in by_sign:
                        by_sign[sign] = geometry(initial_loop, sign)
                    entry_faces.append(by_sign[sign])
                entry_faces = tuple(entry_faces)
            entry_normals = tuple(
                tuple(float(x) for x in table.normals[initial_entries[v]])  # type: ignore[union-attr]
                if k0 >= 0
                else normal_live
                for v in adj.loops[f][side]
            )
            nodal_owner: tuple[float, ...] = ()
            if volume is not None:
                from imppy.contact.distributed.volume import master_volume_descriptor

                nodal_owner = master_volume_descriptor(volume.cells[int(eid)], adj.loops[f][side])
            sides[rank].append(
                SurfaceSide(
                    f,
                    local_elements[rank][int(eid)],
                    other,
                    int(element_hosts[other]) if other >= 0 else -1,
                    body,
                    tuple(int(v) for v in adj.loops[f][side]),
                    tuple(adj.el_verts[eid]),
                    rings.get(f, ()),
                    order,
                    bool(selected),
                    startup_area / len(loop),
                    float(table.shares[k0]) if k0 >= 0 else share_live,  # type: ignore[union-attr]
                    tuple(float(x) for x in table.normals[k0]) if k0 >= 0 else normal_live,  # type: ignore[union-attr]
                    share_live,
                    normal_live,
                    entry_faces,  # type: ignore[arg-type]
                    entry_normals,
                    live_face,
                    nodal_owner,
                )
            )
    contact_hosts = np.full(setup.n_verts, -1, dtype=np.int64)
    for rank, ids in enumerate(assignments):
        contact_hosts[ids] = rank
    return [
        SurfacePartition(
            np.asarray(element_maps[r], dtype=np.int64),
            tuple(sides[r]),
            contact_hosts[vmap],
            {int(g): (int(vertex_hosts[g]), setup.ref_coords[g]) for g in assignments[r]},
            int(setup.reverse_pass),
            slave_volume=None if volume is None else volume.home[r],
            nodal_support=volume is not None,
            master_cells=() if volume is None else volume.master_cells[r],
        )
        for r, vmap in enumerate(maps)
    ]


@dataclass(frozen=True, slots=True)
class SurfaceRecord:
    """Replace-only result of the last distributed surface refresh.

    Incremental refresh reuses unaffected entries and private unchanged
    tables. Returned measure maps stay independent. Arrays are private
    copies and dictionaries are copied before mutation. Transaction
    snapshots may retain this record by reference.
    """

    threshold: float
    column: (
        np.ndarray
    )  # the fetched remote activities, aligned with query_nodes (a COPY: fetch_fields lends)
    active: np.ndarray  # per partition side: active after the refresh (bool)
    master_faces: dict  # active master side index -> the ContactFace the refresh returned
    master_records: dict  # master cell index -> its master_boundary records (cell, face, own)
    features: tuple  # per potential feature face: None, or (loop, owner, number, host)
    rows_by_source: (
        dict  # HOME: slave node -> {source rank: its decoded rows}, nodes with rows only
    )
    measures: (
        dict  # HOME: slave node -> (area, effective, entry rows, entry faces), nodes with rows only
    )
    areas: dict  # HOME: the returned slave measures (private copy)
    effective: dict  # HOME: the returned effective measures (private copy)
    # HOME: the returned SlaveEntries (replace-only; returned again when
    # nothing touched it)
    entries: SlaveEntries


def _bits(values: npt.ArrayLike) -> npt.NDArray[np.uint64]:
    """Return a float64 array's uint64 bits (sees -0.0 against 0.0)."""
    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


def _count(stats: DistributedContactStats, name: str, value: int = 1) -> None:
    """Advance a refresh counter of DistributedContactStats, if present."""
    if hasattr(stats, name):
        setattr(stats, name, getattr(stats, name) + int(value))


def _master_cell_records(
    cell: ReferenceCell, value_of: Callable[[int], float]
) -> tuple[tuple[ReferenceCell, ReferenceFace, float], ...]:
    """Return one owned master cell's records of volume.master_boundary.

    `value_of` is the full path's cell_activity lookup (the local elements,
    then the fetched remote ones).
    """
    own = value_of(int(cell.number))
    if not math.isfinite(own) or own < 0.0:
        raise ValueError("invalid physical master cell activity")
    if own <= 0.0:
        return ()
    records = []
    for face in cell.faces:
        other = 0.0 if face.other_element < 0 else value_of(int(face.other_element))
        if not math.isfinite(other) or other < 0.0:
            raise ValueError("invalid physical master neighbour activity")
        if other == 0.0:
            records.append((cell, face, own))
    return tuple(records)


def _feature_lists(
    features: Sequence[tuple[tuple[int, ...], int, int, int] | None], nodal_support: bool
) -> tuple[list[tuple[int, ...]], list[int], list[int], list[int]]:
    """Return the four feature lists of per-face results, in face order."""
    live = [result for result in features if result is not None]
    return (
        [r[0] for r in live],
        [r[1] for r in live],
        [r[2] for r in live] if nodal_support else [],
        [r[3] for r in live] if nodal_support else [],
    )


class DistributedSurface:
    """Activity and active-face views on a worker's immutable adjacency."""

    _sides_by_element: dict[int, list[int]]
    _sides_by_other: dict[int, list[int]]
    _sides_by_number: dict[tuple[int, int], list[int]]
    _slave_slots: dict[int, list[tuple[int, int]]]
    _volume_rows_by_cell: dict[int, list[int]]
    _volume_cell_host: dict[int, int]
    _master_index: dict[int, int]
    _master_by_neighbour: dict[int, list[int]]

    def __init__(
        self,
        comm: Intracomm,
        partition: SurfacePartition,
        vertices: npt.NDArray[np.int64],
        initial_faces: tuple[ContactFace, ...],
        *,
        expose_interior: bool = True,
        initial_areas: dict[int, float] | None = None,
        retain_orphans: bool = False,
    ) -> None:
        self.comm, self.part = comm, partition
        # contact.expose_interior: false keeps a side whose reference
        # neighbour died out of the contact set -- the serial
        # active_surface rule (has1: a second owner exists) on the
        # partition, where a reference exterior side is exactly
        # other_element < 0 (an interface side carries its remote
        # neighbour's id)
        self.expose_interior = bool(expose_interior)
        # a slave node leaves the contact set only when its mass leaves the
        # system: under limits.orphan_node_policy 'retain' a slave whose
        # every cell is deleted stays with its last live reference area,
        # frozen. On a custodian that is the slave that lost every share:
        # under exposure a vertex of a live cell lies on a live face
        # (manifold vertex star; cells never revive), so 'no share arrived'
        # == 'no live cell' -- the serial rule (nts._orphan_split) by
        # another route; without exposure the two differ and nothing is
        # kept. last_area (this custodian's slaves -> their area at the
        # last refresh) and retained (orphan -> A_last) are replace-only:
        # bound anew at each refresh, never mutated, so a snapshot holds
        # them by reference.
        self.retain_orphans = bool(retain_orphans) and self.expose_interior
        # under 'retain' a slave's support is its retained mass: every
        # active side's share is effective (the erosion floor does not
        # decide participation; the serial slave_measure(mass_support)
        # rule)
        self.mass_support = bool(retain_orphans)
        self.mass_support |= bool(getattr(partition, "nodal_support", False))
        self.home_volume = getattr(partition, "slave_volume", None)
        self.master_activity = tuple(1.0 for _ in partition.master_cells)
        if partition.nodal_support:
            from imppy.contact.distributed.volume import master_boundary

            self.master_boundary = master_boundary(partition.master_cells)
        else:
            self.master_boundary = ()
        self.last_area = dict(initial_areas or {})
        self.retained: dict[int, float] = {}
        self.local_of = {int(g): i for i, g in enumerate(vertices)}
        self.element_of = {int(g): i for i, g in enumerate(partition.element_ids)}
        self.activity = np.ones(len(partition.element_ids))
        self.reordered = [False, False]
        self.live_faces = [
            {
                s.number
                for s in partition.sides
                if s.body == body and s.other_element < 0 and s.selected
            }
            for body in (0, 1)
        ]
        self.live_faces[partition.master_body] = {f.number for f in initial_faces}
        self.initial_faces = {f.number: f for f in initial_faces}
        self.feature_loops = partition.features.loops if partition.features is not None else ()
        self.feature_owner_of = (
            partition.features.owner_of if partition.features is not None else ()
        )
        self.feature_numbers = (
            partition.features.face_numbers if partition.features is not None else ()
        )
        self.feature_hosts = partition.features.face_hosts if partition.features is not None else ()
        feature_owners = [
            (e, host)
            for f in (partition.features.faces if partition.features is not None else ())
            for e, host in zip(f.owners, f.hosts)
            if e >= 0
        ]
        volume_owners = (
            ()
            if self.home_volume is None
            else tuple(zip(self.home_volume.cell_ids, self.home_volume.cell_hosts))
        )
        queries = [
            np.asarray(
                sorted(
                    {
                        s.other_element
                        for s in partition.sides
                        if s.other_rank == r and r != comm.rank
                    }
                    | {e for e, host in feature_owners if host == r and r != comm.rank}
                    | {int(e) for e, host in volume_owners if host == r and r != comm.rank}
                ),
                dtype=np.int64,
            )
            for r in range(comm.size)
        ]
        self.query_nodes = np.concatenate(queries)
        self.query_hosts = np.repeat(
            np.arange(comm.size, dtype=np.int64), [len(q) for q in queries]
        )
        self.reset_exchange()
        # the static indices of the incremental refresh, and its record
        # (None until a full refresh binds one; held by reference in the
        # transaction snapshot)
        self._build_indices()
        self.incremental: SurfaceRecord | None = None

    def _build_indices(self) -> None:
        """Build static maps from a changed element to dependent outputs.

        Element keys are GLOBAL element ids.
        """
        part = self.part
        element_ids = np.asarray(part.element_ids, dtype=np.int64)
        self._sides_by_element, self._sides_by_other, self._sides_by_number, self._slave_slots = (
            {},
            {},
            {},
            {},
        )
        for k, side in enumerate(part.sides):
            self._sides_by_element.setdefault(int(element_ids[side.element]), []).append(k)
            if side.other_element >= 0:
                self._sides_by_other.setdefault(int(side.other_element), []).append(k)
            self._sides_by_number.setdefault((side.body, side.number), []).append(k)
            if side.body != part.master_body:
                for slot, node in enumerate(side.vertices):
                    self._slave_slots.setdefault(int(node), []).append((k, slot))
        self._query_column = {int(g): j for j, g in enumerate(self.query_nodes)}
        self._volume_rows_by_cell, self._volume_cell_host = {}, {}
        if self.home_volume is not None:
            for node, row in self.home_volume.items():
                for item in row.incidents:
                    self._volume_rows_by_cell.setdefault(int(item.cell.number), []).append(
                        int(node)
                    )
                    self._volume_cell_host[int(item.cell.number)] = int(item.cell.host)
        self._master_index, self._master_by_neighbour = {}, {}
        for c, cell in enumerate(part.master_cells):
            self._master_index[int(cell.number)] = c
            for face in cell.faces:
                if face.other_element >= 0:
                    self._master_by_neighbour.setdefault(int(face.other_element), []).append(c)
        self._features_by_owner: dict[int, list[int]] = {}
        for i, face in enumerate(part.features.faces if part.features is not None else ()):
            for e in face.owners:
                if e >= 0:
                    self._features_by_owner.setdefault(int(e), []).append(i)

    def _record_usable(self, threshold: float) -> bool | np.bool_:
        """Check for a record made with this threshold (bitwise)."""
        record = self.incremental
        return (
            record is not None
            and _bits(np.asarray([record.threshold]))[0] == _bits(np.asarray([threshold]))[0]
        )

    def reset_exchange(self) -> None:
        """Reset locally on rollback; the next refresh agrees a rebuild."""
        self.interface_exchange = OwnerExchange(
            self.comm, self.element_of, np.ones(len(self.part.element_ids), dtype=bool)
        )

    def refresh(
        self,
        activity: npt.ArrayLike,
        threshold: float,
        stats: DistributedContactStats,
        *,
        full: bool = False,
    ) -> tuple[
        tuple[ContactFace, ...],
        dict[int, float],
        dict[int, float],
        npt.NDArray[np.int64] | npt.NDArray[np.float64],
        SlaveEntries,
    ]:
        """Update ownership and slave reference areas, collectively.

        Per-face shares are delivered to the slave's spatial owner and
        summed in canonical face order. Interface activity is exchanged,
        never a global cell mask. Returns owned masters, slave measures,
        and deltas.

        The full path recomputes local ownership and reference measures.
        The incremental path reuses its replace-only record for unchanged
        inputs. Both paths exchange interface activity and share packets in
        the same collective order. Two MAX entries agree whether a full
        rebuild is needed; disagreement is refused in the ownership phase.
        A face-order change rebuilds all shares and measures. full=True
        requests a full refresh regardless of the previous record.
        """
        record = self.incremental
        with ds.collective_phase(self.comm, "surface activity", max_count=2) as lane:
            act = np.asarray(activity, dtype=float)
            if act.shape != self.activity.shape or not np.all(np.isfinite(act)) or np.any(act < 0):
                raise ValueError(
                    "distributed surface activity must be finite, non-negative and element-local"
                )
            needed = bool(full) or not self._record_usable(threshold)
            lane[:] = (float(needed), float(not needed))
        self.interface_exchange.ensure_route(self.query_nodes, self.query_hosts, stats)
        received = self.interface_exchange.fetch_fields(act[:, None], stats=stats)
        with ds.collective_phase(self.comm, "surface ownership"):
            if lane[0] and lane[1]:
                raise RuntimeError("the agreed surface refresh path differs across ranks")
            full_path = bool(lane[0])
            # the record's own copy: fetch_fields lends the exchange's
            # reused result buffer
            column = np.array(received, dtype=float).reshape(-1)
            if full_path:
                remote = {int(g): float(a) for g, a in zip(self.query_nodes, received.ravel())}
                home_volume = self.home_volume
                if home_volume is not None:
                    star_activity = {
                        int(e): (
                            float(act[self.element_of[int(e)]])
                            if int(host) == self.comm.rank
                            else remote[int(e)]
                        )
                        for e, host in zip(home_volume.cell_ids, home_volume.cell_hosts)
                    }
                    home_volume = home_volume.with_activity(star_activity)
                master_activity, master_domain = self.master_activity, self.master_boundary
                master_records: dict[int, list[tuple[ReferenceCell, ReferenceFace, float]]] = {}
                if self.part.nodal_support:
                    from imppy.contact.distributed.volume import master_boundary

                    cell_activity = {int(e): float(act[i]) for e, i in self.element_of.items()}
                    cell_activity.update(remote)
                    master_activity = tuple(
                        cell_activity[cell.number] for cell in self.part.master_cells
                    )
                    master_domain = master_boundary(self.part.master_cells, cell_activity)
                    for row in master_domain:  # The record: the same records, per master cell
                        master_records.setdefault(
                            self._master_index[int(row[0].number)], []
                        ).append(row)
                    master_records = {c: tuple(rows) for c, rows in master_records.items()}  # type: ignore[misc]
                feature_loops, feature_owner_of, feature_numbers, feature_hosts = [], [], [], []
                features: (
                    list[tuple[tuple[int, ...], int, int, int] | None]
                    | tuple[tuple[tuple[int, ...], int, int, int] | None, ...]
                ) = []  # The record: one result per potential face
                for face in self.part.features.faces if self.part.features is not None else ():
                    live: list[bool | np.bool_] | list[set[int]] = [
                        False
                        if e < 0
                        else (act[self.element_of[e]] if host == self.comm.rank else remote[e]) > 0
                        for e, host in zip(face.owners, face.hosts)
                    ]
                    result = None
                    if live[0] != live[1]:
                        side = 0 if live[0] else 1
                        feature_loops.append(face.loops[side])
                        # the element that survived on that side;
                        # live[side] is True, so face.owners[side] is a
                        # real element and never the -1 of an open side.
                        feature_owner_of.append(int(face.owners[side]))
                        if self.part.nodal_support:
                            feature_numbers.append(face.number)
                            feature_hosts.append(face.hosts[side])
                        result = (
                            face.loops[side],
                            int(face.owners[side]),
                            face.number,
                            face.hosts[side],
                        )
                    features.append(result)  # type: ignore[union-attr]
                features = tuple(features)
                active_mask = np.zeros(len(self.part.sides), dtype=bool)
                active = []
                for k, side in enumerate(self.part.sides):
                    other = (
                        0.0
                        if side.other_element < 0
                        else act[self.element_of[side.other_element]]
                        if side.other_rank == self.comm.rank
                        else remote[side.other_element]
                    )
                    if (
                        side.selected
                        and act[side.element] > 0
                        and other == 0
                        and (self.expose_interior or side.other_element < 0)
                    ):
                        active.append(side)
                        active_mask[k] = True
                live = [{s.number for s in active if s.body == body} for body in (0, 1)]
                # the transfer premise, as the serial rebuild asserts it
                # (nts._removed_owners_dead): a face leaves the surface
                # only when its own element becomes inactive
                for side in self.part.sides:
                    if (
                        side.number in self.live_faces[side.body]
                        and side.number not in live[side.body]
                        and act[side.element] > 0
                    ):
                        raise RuntimeError(
                            f"surface face {side.number} left with its owner element alive"
                        )
                changes: tuple[list[int], set[int]] | None = None
            else:
                (
                    home_volume,
                    master_activity,
                    master_domain,
                    master_records,
                    features,
                    active_mask,
                    live,
                    changes,
                ) = self._incremental_ownership(act, column, record)  # type: ignore[arg-type, assignment]
                feature_loops, feature_owner_of, feature_numbers, feature_hosts = _feature_lists(
                    features, self.part.nodal_support
                )
            local_delta = np.asarray(
                [
                    [len(old - new), len(new - old), len(new)]
                    for old, new in zip(self.live_faces, live)
                ],
                dtype=np.int64,
            )
        delta = ds.reduce_sum(self.comm, local_delta)
        with ds.collective_phase(self.comm, "surface slave shares"):
            reordered = [old or bool(row[0] or row[1]) for old, row in zip(self.reordered, delta)]
            # a flip changes every side's order, entry and face: the full
            # shares and measures
            full_shares = full_path or reordered != self.reordered
            self.reordered = reordered
            ids: list[list[tuple[int, ...]]]
            shares: list[list[tuple[float, ...]]]
            ids, shares = [[] for _ in range(self.comm.size)], [[] for _ in range(self.comm.size)]
            if full_shares:
                faces, master_faces = [], {}
                # each share row carries its entry: (share, effective,
                # entry share, normal)
                for k in np.flatnonzero(
                    active_mask
                ).tolist():  # the active sides, in partition order
                    side = self.part.sides[k]
                    order = side.number if self.reordered[side.body] else side.initial_order
                    if side.body == self.part.master_body:
                        face = self._master_face(side, order, act)
                        faces.append(face)
                        master_faces[k] = face
                    else:
                        for slot, node in enumerate(side.vertices):
                            host = int(self.part.contact_hosts[self.local_of[node]])
                            if host <= 0:
                                raise RuntimeError("a slave has no worker contact owner")
                            es, en = (
                                (side.share_live, side.normal_live)
                                if self.reordered[side.body]
                                else (side.entry_share, side.entry_normal)
                            )
                            face = (
                                side.live_face
                                if self.reordered[side.body]
                                else side.entry_faces[slot]
                            )
                            if not self.reordered[side.body]:
                                en = side.entry_normals[slot]
                            support = (
                                side.share
                                if (self.mass_support or act[side.element] >= threshold)
                                else 0.0
                            )
                            pack_entry(
                                ids[host],
                                shares[host],
                                node,
                                order,
                                es,
                                en,
                                face,
                                side.share,
                                support,
                            )
            else:
                faces, master_faces = self._incremental_shares(
                    act,
                    threshold,
                    active_mask,
                    record,  # type: ignore[arg-type]
                    changes,  # type: ignore[arg-type]
                    ids,
                    shares,
                )
        received_ids = exchange_arrays(self.comm, ids, width=6, integer=True, stats=stats)
        received_shares = exchange_arrays(self.comm, shares, width=9, stats=stats)
        with ds.collective_phase(self.comm, "surface reference measures"):
            if full_shares:
                areas, effective, entries, rows_by_source, measures, touched = self._full_measures(
                    received_ids, received_shares
                )
            else:
                areas, effective, entries, rows_by_source, measures, touched = (
                    self._incremental_measures(received_ids, received_shares, record)  # type: ignore[arg-type]
                )
        self.activity = act.copy()
        self.home_volume = home_volume
        self.master_activity, self.master_boundary = master_activity, master_domain
        self.live_faces = live
        self.feature_loops = tuple(feature_loops)
        self.feature_owner_of = tuple(feature_owner_of)
        self.feature_numbers = tuple(feature_numbers)
        self.feature_hosts = tuple(feature_hosts)
        # Keep caller-owned maps separate. An unchanged measure generation
        # may reuse the previous private maps, which no refresh mutates in
        # place.
        stored_areas, stored_effective = (
            (record.areas, record.effective)  # type: ignore[union-attr]
            if not full_shares and not touched
            else (dict(areas), dict(effective))
        )
        self.incremental = SurfaceRecord(
            float(threshold),
            column,
            active_mask,
            master_faces,
            master_records,
            features,
            rows_by_source,
            measures,
            stored_areas,
            stored_effective,
            entries,
        )
        if full_shares:
            _count(stats, "surface_refreshes_full")
        else:
            _count(stats, "surface_refreshes_incremental")
            _count(stats, "surface_touched_nodes", len(touched))
        return tuple(sorted(faces, key=lambda f: f.order)), areas, effective, delta, entries

    # Local refresh stages; communication remains in refresh.
    def _master_face(
        self, side: SurfaceSide, order: int, activity: npt.NDArray[np.float64]
    ) -> ContactFace:
        """Use initial entry geometry until this body's faces reorder."""
        if not self.reordered[side.body] and side.number in self.initial_faces:
            return replace(self.initial_faces[side.number], activity=float(activity[side.element]))
        return ContactFace(
            side.number,
            side.vertices,
            side.owner_vertices,
            side.neighbors,
            order,
            float(activity[side.element]),
            nodal_owner=side.nodal_owner,
        )

    def _full_measures(
        self,
        received_ids: list[npt.NDArray[np.int64]],
        received_shares: list[npt.NDArray[np.float64]],
    ) -> tuple[
        dict[int, float],
        dict[int, float],
        SlaveEntries,
        dict[int, dict[int, tuple[tuple[Any, ...], ...]]],
        dict[
            int,
            tuple[
                float,
                float,
                tuple[tuple[float, tuple[float, ...] | None], ...],
                tuple[EntryFace | None, ...],
            ],
        ],
        Collection[int],
    ]:
        """Decode and sum all sources in canonical node/face order.

        Preserve source rows and pre-orphan measures for later incremental
        updates. Both paths apply the same finalizer inside the caller's
        surface-reference-measures collective phase.
        """
        decoded = [unpack_entries(ii, aa) for ii, aa in zip(received_ids, received_shares)]
        rows = [
            (node, *row)
            for items_of in decoded
            for node, items in items_of.items()
            for row in items
        ]
        areas, effective, entries, geometry = {}, {}, {}, {}  # type: ignore[var-annotated]
        for node, order, area, support, es, en, face in sorted(
            rows, key=lambda row: (row[0], row[1])
        ):
            areas[node] = areas.get(node, 0.0) + area
            effective[node] = effective.get(node, 0.0) + support
            entries.setdefault(node, [])
            geometry.setdefault(node, [])
            if support != 0.0:  # a participating entry in the node measure
                entries[node].append((es, en))
                geometry[node].append(face)
        # The record: each source's decoded rows, and each node's values
        # before the orphans
        rows_by_source: dict[int, dict[int, tuple[tuple[Any, ...], ...]]] = {}
        for source, items_of in enumerate(decoded):
            for node, items in items_of.items():
                if items:
                    rows_by_source.setdefault(node, {})[source] = tuple(items)
        measures = {
            node: (areas[node], effective[node], tuple(entries[node]), tuple(geometry[node]))
            for node in areas
        }
        areas, effective, entries = self._finalize_measures(areas, effective, entries, geometry)
        return areas, effective, entries, rows_by_source, measures, ()

    def _incremental_ownership(
        self, act: npt.NDArray[np.float64], column: npt.NDArray[np.float64], record: SurfaceRecord
    ) -> tuple[
        VolumeTable | None,
        tuple[float, ...],
        tuple[tuple[ReferenceCell, ReferenceFace, float], ...],
        dict[int, tuple[tuple[ReferenceCell, ReferenceFace, float], ...]],
        tuple[tuple[tuple[int, ...], int, int, int] | None, ...],
        npt.NDArray[np.bool_],
        list[set[int]],
        tuple[list[int], set[int]],
    ]:
        """Refresh ownership only where activity dependencies changed.

        Compare local activity with self.activity and fetched remote
        activity with record.column by their stored bits. Recompute
        affected entries with the full-refresh expressions and retain
        unaffected entries from the immutable record or its rebound owner
        attribute.
        """
        part, rank, sides = self.part, self.comm.rank, self.part.sides
        element_ids = part.element_ids
        local = np.flatnonzero(_bits(act) != _bits(self.activity))
        remote = np.flatnonzero(_bits(column) != _bits(record.column))
        binary, value = set(), set()  # GLOBAL element ids: live (> 0) flipped / any bit changed
        for i in local.tolist():
            g = int(element_ids[i])
            value.add(g)
            if (act[i] > 0) != (self.activity[i] > 0):
                binary.add(g)
        for j in remote.tolist():
            g = int(self.query_nodes[j])
            value.add(g)
            if (column[j] > 0) != (record.column[j] > 0):
                binary.add(g)

        def fetched(g: int) -> float:
            return float(column[self._query_column[int(g)]])

        # the home-volume rows: their star cells' binary activity, local or
        # remote
        home_volume = self.home_volume
        if home_volume is not None:
            cells: list[int] | tuple[ReferenceCell, ...] = sorted(
                g for g in binary if g in self._volume_rows_by_cell
            )
            if cells:
                nodes = sorted({n for g in cells for n in self._volume_rows_by_cell[g]})  # type: ignore[index]
                star = {}
                for n in nodes:
                    for item in home_volume[n].incidents:
                        e = int(item.cell.number)
                        if e not in star:
                            star[e] = (
                                float(act[self.element_of[e]])
                                if self._volume_cell_host[e] == rank
                                else fetched(e)
                            )
                rows = {n: home_volume[n].with_activity(star) for n in nodes}
                if any(rows[n] is not home_volume[n] for n in nodes):
                    table = dict(home_volume.items())
                    table.update(rows)
                    home_volume = type(home_volume)(table)
        # master activity (the owned cells' values) and the master boundary
        # (a cell's value, its neighbours' binary)
        master_activity, master_domain = self.master_activity, self.master_boundary
        master_records = record.master_records
        if part.nodal_support:

            def cell_value(
                e: int,
            ) -> float:  # the full path's cell_activity: the local elements, then the fetched
                j = self._query_column.get(e)
                return float(column[j]) if j is not None else float(act[self.element_of[e]])

            cells = part.master_cells
            valued = sorted(self._master_index[g] for g in value if g in self._master_index)
            if valued:
                master_activity = tuple(cell_value(int(cell.number)) for cell in cells)
            recompute = sorted(
                set(valued) | {c for g in binary for c in self._master_by_neighbour.get(g, ())}
            )
            if recompute:
                master_records = dict(master_records)
                for c in recompute:
                    master_records[c] = _master_cell_records(cells[c], cell_value)
                master_domain = tuple(
                    sorted(
                        (row for c in sorted(master_records) for row in master_records[c]),
                        key=lambda row: row[1].number,
                    )
                )
        # the feature faces: both owners' binary activity
        features = record.features
        if part.features is not None:
            recompute = sorted({i for g in binary for i in self._features_by_owner.get(g, ())})
            if recompute:
                features = list(features)  # type: ignore[assignment]
                for i in recompute:
                    features[i] = self._incremental_feature(  # type: ignore[index]
                        part.features.faces[i], act, fetched
                    )
                features = tuple(features)
        # side activeness: the binary activity of the side's element and of
        # its other element
        active = record.active.copy()
        candidates = sorted(
            {k for g in binary for k in self._sides_by_element.get(g, ())}
            | {k for g in binary for k in self._sides_by_other.get(g, ())}
        )
        changed = []
        for k in candidates:
            side = sides[k]
            other = (
                0.0
                if side.other_element < 0
                else act[self.element_of[side.other_element]]
                if side.other_rank == rank
                else fetched(side.other_element)
            )
            now = bool(
                side.selected
                and act[side.element] > 0
                and other == 0
                and (self.expose_interior or side.other_element < 0)
            )
            if now != bool(active[k]):
                active[k] = now
                changed.append(k)
        live = [set(numbers) for numbers in self.live_faces]
        for k in changed:
            side = sides[k]
            if any(active[j] for j in self._sides_by_number[(side.body, side.number)]):
                live[side.body].add(side.number)
            else:
                live[side.body].discard(side.number)
        # the full path's transfer premise, for the faces that left
        for body in (0, 1):
            for number in sorted(self.live_faces[body] - live[body]):
                for j in self._sides_by_number.get((body, number), ()):
                    if act[sides[j].element] > 0:
                        raise RuntimeError(
                            f"surface face {number} left with its owner element alive"
                        )
        return (
            home_volume,
            master_activity,
            master_domain,
            master_records,
            features,
            active,
            live,
            (changed, value),
        )

    def _incremental_feature(
        self, face: FeatureFace, act: npt.NDArray[np.float64], fetched: Callable[[int], float]
    ) -> tuple[tuple[int, ...], int, int, int] | None:
        """Return a feature face (loop, owner, number, host) or None."""
        live = [
            False
            if e < 0
            else (act[self.element_of[e]] if host == self.comm.rank else fetched(e)) > 0
            for e, host in zip(face.owners, face.hosts)
        ]
        if live[0] != live[1]:
            side = 0 if live[0] else 1
            return (face.loops[side], int(face.owners[side]), face.number, face.hosts[side])
        return None

    def _incremental_shares(
        self,
        act: npt.NDArray[np.float64],
        threshold: float,
        active: npt.NDArray[np.bool_],
        record: SurfaceRecord,
        changes: tuple[list[int], set[int]],
        ids: list[list[tuple[int, ...]]],
        shares: list[list[tuple[float, ...]]],
    ) -> tuple[list[ContactFace], dict[int, ContactFace]]:
        """Update slave shares for changed sides only.

        A master face is rebuilt by the full path's expression when its
        side's activeness or its element's value changed; otherwise it is
        the SAME object. Each slave node that a changed side touches is
        re-sent with ALL of this rank's current rows for it (the full
        path's expressions), or with one slot -2 marker when none is left
        (the codec's empty node, as migration.py emits it). A value change
        alone renews a master face (its activity), and a slave side's rows
        only where it moves the support across the threshold (never under
        mass support). Returns the master faces and the record's
        master-face map.
        """
        part, sides = self.part, self.part.sides
        changed, value = changes
        renew = set(changed)
        for g in value:
            for k in self._sides_by_element.get(g, ()):
                if not active[k]:
                    continue
                side = sides[k]
                if side.body == part.master_body or (
                    not self.mass_support
                    and (act[side.element] >= threshold)
                    != (self.activity[side.element] >= threshold)
                ):
                    renew.add(k)
        master_faces = record.master_faces
        touched: set[int] = set()
        for k in sorted(renew):
            side = sides[k]
            if side.body == part.master_body:
                if master_faces is record.master_faces:
                    master_faces = dict(master_faces)
                if active[k]:
                    order = side.number if self.reordered[side.body] else side.initial_order
                    face = self._master_face(side, order, act)
                    master_faces[k] = face
                else:
                    master_faces.pop(k, None)
            else:
                touched.update(int(node) for node in side.vertices)
        for node in sorted(touched):
            host = int(part.contact_hosts[self.local_of[node]])
            if host <= 0:
                raise RuntimeError("a slave has no worker contact owner")
            sent = False
            for k, slot in self._slave_slots.get(node, ()):
                if not active[k]:
                    continue
                side = sides[k]
                order = side.number if self.reordered[side.body] else side.initial_order
                es, en = (
                    (side.share_live, side.normal_live)
                    if self.reordered[side.body]
                    else (side.entry_share, side.entry_normal)
                )
                face = side.live_face if self.reordered[side.body] else side.entry_faces[slot]
                if not self.reordered[side.body]:
                    en = side.entry_normals[slot]
                support = (
                    side.share if (self.mass_support or act[side.element] >= threshold) else 0.0
                )
                pack_entry(ids[host], shares[host], node, order, es, en, face, side.share, support)
                sent = True
            if not sent:
                ids[host].append((node, -1, -2, -1, -1, 0))
                shares[host].append((0.0,) * 9)
        return list(master_faces.values()), master_faces

    def _incremental_measures(
        self,
        received_ids: list[npt.NDArray[np.int64]],
        received_shares: list[npt.NDArray[np.float64]],
        record: SurfaceRecord,
    ) -> tuple[
        dict[int, float],
        dict[int, float],
        SlaveEntries,
        dict[int, dict[int, tuple[tuple[Any, ...], ...]]],
        dict[
            int,
            tuple[
                float,
                float,
                tuple[tuple[float, tuple[float, ...] | None], ...],
                tuple[EntryFace | None, ...],
            ],
        ],
        set[int],
    ]:
        """Update HOME reference measures for touched nodes only.

        A received (node, source) list REPLACES that source's rows of the
        node (an empty one removes them); the inner dicts are copied first
        (the record's are shared with snapshots). Each touched node is
        summed from 0.0 over the rows of every source, in (order, ascending
        source) order: the full path's stable sort by (node, order).
        Untouched nodes keep their values. The dicts are then rebuilt in
        ascending node order and the full path's orphan, custodian and
        entry-table steps applied; a home with no touched node returns its
        last tables.
        """
        rows_by_source = record.rows_by_source
        touched: set[int] = set()
        for source, (ii, aa) in enumerate(zip(received_ids, received_shares)):
            for node, items in unpack_entries(ii, aa).items():
                if not touched:
                    rows_by_source = dict(rows_by_source)
                inner = dict(rows_by_source.get(node, {}))
                if items:
                    inner[source] = tuple(items)
                else:
                    inner.pop(source, None)
                if inner:
                    rows_by_source[node] = inner
                else:
                    rows_by_source.pop(node, None)
                touched.add(node)
        if not touched:
            return (
                dict(record.areas),
                dict(record.effective),
                record.entries,
                record.rows_by_source,
                record.measures,
                touched,
            )
        measures = dict(record.measures)
        for node in sorted(touched):
            inner = rows_by_source.get(node)  # type: ignore[assignment]
            if not inner:
                measures.pop(node, None)
                continue
            merged = sorted(
                (row for source in sorted(inner) for row in inner[source]), key=lambda row: row[0]
            )
            area = support_sum = 0.0
            rows, faces = [], []
            for order, item_area, support, es, en, face in merged:
                area = area + item_area
                support_sum = support_sum + support
                if support != 0.0:
                    rows.append((es, en))
                    faces.append(face)
            measures[node] = (area, support_sum, tuple(rows), tuple(faces))
        areas, effective, entries, geometry = {}, {}, {}, {}
        for node in sorted(measures):
            area, support_sum, rows, faces = measures[node]
            areas[node], effective[node] = area, support_sum
            entries[node], geometry[node] = list(rows), faces
        areas, effective, entries = self._finalize_measures(areas, effective, entries, geometry)
        return areas, effective, entries, rows_by_source, measures, touched

    def _finalize_measures(
        self,
        areas: dict[int, float],
        effective: dict[int, float],
        entries: dict[int, list[tuple[float, tuple[float, ...] | None]]],
        geometry: dict[int, list[EntryFace | None] | tuple[EntryFace | None, ...]],
    ) -> tuple[dict[int, float], dict[int, float], SlaveEntries]:
        """Apply the shared orphan policy and publish HOME measure tables.

        Both refresh paths have finished their ordered sums before
        entering. Last-area and retained maps are replaced, so transaction
        snapshots keep their previous generations. Custody and entry
        validation keep the same publication order, including when either
        check refuses the refresh.
        """
        if self.retain_orphans:
            # Lost live shares become one unoriented support at the last
            # area.
            retained = dict(self.retained)
            retained.update(
                (g, self.last_area[g])
                for g in sorted(set(self.last_area) - set(areas) - set(retained))
            )
            revived = sorted(g for g in retained if g in areas)
            if revived:
                raise RuntimeError(
                    f"retained orphan slaves {revived[:8]} regained a live face: cells never revive"
                )
            if retained:
                areas.update(retained)
                effective.update(retained)
                entries.update((g, [(float(a), None)]) for g, a in retained.items())
                geometry.update((g, [None]) for g in retained)
                areas, effective = dict(sorted(areas.items())), dict(sorted(effective.items()))
            self.retained = retained
        if any(g not in self.part.assigned_metadata for g in areas):
            raise ValueError("surface reference shares arrived without a home custodian")
        self.last_area = dict(areas)
        entries = SlaveEntries(sorted(entries.items()), geometry)
        return areas, effective, entries


# Shared with the native boundary (imppy.contact.distributed.native), which
# must not import the solver.
COUNT_DIAGNOSTICS = frozenset(
    """
sep_events rev_support_rejected rev_rejected_engaged fwd_rejected_engaged switch
opposite_overlap_n candidate_invalid deep_tracked onset_hist onset_nohist
transport_fallback_n regrace_n overlap_accepted_n n_active n_trac_capped n_pen_warn
n_track_reset n_global_path n_geom_fd_fail n_local_skip_far hyb_scalar hyb_batched
hyb_ambiguous hyb_violation n_deep_skip_fwd n_slave_eroded n_bmaster_eroded
n_plate_slave_eroded deact_overlap_n deact_overlap_passive_n deact_unclassified_n
deact_transfer_loaded_n frame_fallback_n
rejected_no_support_fwd rejected_no_support_rev
""".split()
)


@dataclass(frozen=True, slots=True)
class OwnerDampingEndpoint:
    """Nonzero completed damper forces, LOCAL physical-owner numbering."""

    nodes: np.ndarray
    forces: np.ndarray
