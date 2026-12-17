"""Sparse, transactional transfers of complete slave histories.

FEM ownership never changes. Pair histories follow the slave task; damping
endpoints stay at physical vertex owners, independently of task migration.
Run-cumulative counters and externally owned kinematic cells do not
migrate.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact.distributed.entries import SlaveEntries, entry_faces, pack_entry, unpack_entries
from imppy.contact.state import (
    ContactState,
    remap_contact_channels,
    remap_contact_state,
    restore_contact_state,
)
from imppy.contact.work import engage_state_new

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.contact.distributed.solver import DistributedContact, DistributedContactStats
    from imppy.contact.distributed.volume import VolumeTable

PAIR_CHANNELS = ("slip_history", "slip_normal", "slip_frame", "slip_stored_E", "ft_nodal_prev")
NODE_CHANNELS = ("normal_force_prev", "gap_prev", "rev_last_face", "rev_entry_normal")
LOCAL_CHANNELS = frozenset(
    (
        "kin_planes",
        "rev_reset_flag",
        "rev_filt_stats",
        "last_step",
        "recall_warned",
        "prev_coords",
        "prev_damp_force",
        "damp_stats",
    )
)


@dataclass(slots=True)
class HistoryTransfer:
    """One bounded task batch, using a self-contained compact numbering."""

    slaves: tuple
    homes: dict
    areas: dict
    effective: dict
    nodes: np.ndarray
    faces: tuple
    metadata: dict
    state: ContactState
    step: int
    known_topology: dict
    entries: SlaveEntries | None = None
    volume: VolumeTable | None = None  # Reference support follows task custody.


class HistoryPacking:
    """One endpoint-local index for all outgoing batches, never cached.

    Values alias the read-only source until each packet is detached.
    Preserve original per-channel order while selecting only outgoing slave
    entries.
    """

    def __init__(self, runtime: DistributedContact) -> None:
        self.lookup = {int(g): i for i, g in enumerate(runtime.nodes)}
        self.faces = {f.number: (i, f) for i, f in enumerate(runtime.faces)}
        self.channels: dict[int, dict[int, list[tuple[int, Any, Any]]]] = {}
        source = runtime.state
        channels = [(v, False) for v in source.engage.values()]
        channels += [
            (getattr(source, n), n in PAIR_CHANNELS) for n in PAIR_CHANNELS + NODE_CHANNELS
        ]
        for channel, pair in channels:
            index = self.channels[id(channel)] = {}
            for order, (key, value) in enumerate(channel.items()):
                index.setdefault(key[0] if pair else key, []).append((order, key, value))

    def select(self, channel: str, selected: set[int]) -> Iterator[tuple[Any, Any]]:
        index = self.channels[id(channel)]
        entries = sorted(
            (row for n in selected for row in index.get(n, ())), key=lambda row: row[0]
        )
        return ((key, value) for _, key, value in entries)


def check_state_contract() -> None:
    classified = (
        set(PAIR_CHANNELS)
        | set(NODE_CHANNELS)
        | LOCAL_CHANNELS
        | {"engage", "last_master_face", "last_master_xieta"}
    )
    if {f.name for f in fields(ContactState)} != classified:
        raise ValueError("new contact state channel needs an explicit migration policy")


def exposed_task_metadata(
    metadata: dict[int, tuple[int, npt.NDArray[np.float64]]],
    homes: dict[int, int],
    home_metadata: dict[int, tuple[int, npt.NDArray[np.float64]]],
    areas: dict[int, float],
    rank: int,
) -> tuple[dict[int, tuple[Any, ...]], dict[int, int]]:
    """Materialize only newly exposed home tasks, not all potential IDs.

    Incoming migrated tasks already have metadata. The surface home
    validates and aggregates new reference shares before this local
    extension. Maps are replace-only, so prior transaction snapshots can
    share them unchanged.
    """
    added = {g: home_metadata[g] for g in areas if g not in metadata}
    return (
        ({**metadata, **added}, {**homes, **dict.fromkeys(added, rank)})
        if added
        else (metadata, homes)
    )


def retain_slaves(state: ContactState, selected: set[int]) -> None:
    """Filter PRIVATE state; keep rank-owned endpoint/counter channels."""
    for channel in state.engage.values():
        for node in list(channel):
            if node not in selected:
                del channel[node]
    for name in PAIR_CHANNELS + NODE_CHANNELS:
        channel = getattr(state, name)
        for key in list(channel):
            if (key[0] if name in PAIR_CHANNELS else key) not in selected:
                del channel[key]
    if state.last_master_face[0] is not None:
        discard = np.ones(len(state.last_master_face[0]), dtype=bool)
        discard[list(selected)] = False
        state.last_master_face[0][discard] = -1
        state.last_master_xieta[0][discard] = 0


def pack_history(
    runtime: DistributedContact, slaves: Iterable[int], *, packing: HistoryPacking | None = None
) -> HistoryTransfer:
    """Copy only selected slaves and their retained physical support."""
    check_state_contract()
    slaves = tuple(slaves)
    packing = HistoryPacking(runtime) if packing is None else packing
    lookup = packing.lookup
    selected = {lookup[g] for g in slaves if g in lookup}
    source = runtime.state
    # Do not copy the whole rank's sparse histories once per destination.
    state = ContactState(kin_planes=[None], engage=engage_state_new(nodal="Kn" in source.engage))
    for name, channel in source.engage.items():
        state.engage[name].update(packing.select(channel, selected))
    for name in PAIR_CHANNELS + NODE_CHANNELS:
        getattr(state, name).update(packing.select(getattr(source, name), selected))
    ids = np.asarray(sorted(selected), dtype=np.int64)
    state.last_master_face[0] = source.last_master_face[
        0
    ]  # borrowed for read-only support selection
    # Reuse the authoritative support walker on a private view, not another
    # subtly different inventory definition for onset/closure/friction.
    view = copy.copy(runtime)
    view.state = state
    needed_faces, needed_nodes, _ = view._needed_history(tracker_nodes=ids)
    indexed_faces = sorted(packing.faces[n] for n in needed_faces if n in packing.faces)
    faces = tuple(f for _, f in indexed_faces)
    needed_nodes.update(slaves)
    needed_nodes.update(
        v
        for f in faces
        for v in (
            *f.vertices,
            *f.owner_vertices,
            *(v for patch in f.feature_support for v in patch),
        )
    )
    nodes = np.asarray(sorted(needed_nodes), dtype=np.int64)
    node_map = {lookup[int(g)]: i for i, g in enumerate(nodes) if int(g) in lookup}
    face_lookup = {f.number: i for i, f in enumerate(faces)}
    face_map = {i: face_lookup[f.number] for i, f in indexed_faces}
    metadata = {
        int(g): (
            runtime.task_metadata[int(g)]
            if int(g) in runtime.task_metadata
            else runtime.metadata[int(g)]
        )
        for g in nodes
    }
    previous = None
    if source.prev_coords[0] is not None:
        previous = np.asarray([source.prev_coords[0][lookup[int(g)]] for g in nodes])
    # The sparse dict values initially alias live arrays. Detach before
    # remap or packet publication, including local-to-local test/transfer
    # paths.
    state.last_master_face[0] = None
    state = copy.deepcopy(state)
    remap_contact_state(state, node_map, face_map, len(nodes), previous)
    if source.last_master_face[0] is not None:
        slots = [node_map[int(n)] for n in ids]
        state.last_master_face[0][slots] = [
            face_map[int(f)] if f >= 0 else -1 for f in source.last_master_face[0][ids]
        ]
        state.last_master_xieta[0][slots] = source.last_master_xieta[0][ids]
    known = {
        peer: cache.retain({g: f for g, f in cache.faces.items() if g in needed_faces})
        for peer, cache in runtime._search_topology.items()
        if needed_faces.intersection(cache.faces)
    }
    entries: SlaveEntries | None = getattr(runtime.part, "assigned_slave_entries", None)
    volume: VolumeTable | None = getattr(runtime.part, "assigned_slave_volume", None)
    return HistoryTransfer(
        slaves,
        {g: runtime.task_homes[g] for g in slaves},
        {g: runtime.part.assigned_slave_areas[g] for g in slaves},
        {g: runtime.effective_slave_areas[g] for g in slaves},
        nodes,
        faces,
        metadata,
        state,
        source.last_step[0],
        known,
        None
        if entries is None
        else SlaveEntries(
            {g: entries[g] for g in slaves},
            {g: entry_faces(entries, g) for g in slaves},
        ),
        None if volume is None else volume.select(slaves),
    )


def staging_state(source: ContactState) -> ContactState:
    """Private relabeling containers; borrow numerical leaves read-only.

    retain_slaves changes dictionaries and tracker arrays; remap replaces
    dictionary keys, connectivity/force maps, observations and dense
    endpoints. Neither changes a slip/normal/weight array in place. Copying
    those leaves recursively is unnecessary for this local
    staging-to-publication interval. This is NOT a detached snapshot or a
    transferable packet: pack_history and transaction/speculative snapshots
    still deep-copy their numerical storage.
    """
    # Field names and heterogeneous values come from the same dataclass.
    values: dict[str, Any] = {}
    for field in fields(source):
        value = getattr(source, field.name)
        values[field.name] = dict(value) if isinstance(value, Mapping) else list(value)
    values["engage"] = {name: dict(channel) for name, channel in source.engage.items()}
    for name in ("last_master_face", "last_master_xieta"):
        value = getattr(source, name)[0]
        values[name] = [None if value is None else value.copy()]
    return ContactState(**values)


def merge_histories(
    runtime: DistributedContact, destinations: dict[int, int], transfers: Iterable[HistoryTransfer]
) -> tuple[dict[str, Any], ContactState]:
    """Stage a complete new view; callers publish only after agreement."""
    check_state_contract()
    # Validation and assembly must visit exactly the same packets.
    if not isinstance(transfers, (list, tuple)):
        transfers = tuple(transfers)
    incoming_volumes = []
    for transfer in transfers:
        if set(transfer.state.engage) != set(runtime.state.engage):
            raise ValueError("contact migration history schema differs (nodal episode stiffness)")
        if (getattr(runtime.part, "assigned_slave_volume", None) is None) != (
            transfer.volume is None
        ) or (transfer.volume is not None and set(transfer.volume) != set(transfer.slaves)):
            raise ValueError("contact volume support and migrated task custody disagree")
        if transfer.volume is not None:
            incoming_volumes.append(transfer.volume)
    outgoing = set(destinations)
    retained = set(runtime.task_metadata) - outgoing
    seen = set(retained)
    records = {f.number: f for f in runtime.faces}
    metadata = dict(runtime.metadata)
    task_metadata, homes = dict(runtime.task_metadata), dict(runtime.task_homes)
    areas, effective = dict(runtime.part.assigned_slave_areas), dict(runtime.effective_slave_areas)
    entries = getattr(
        runtime.part, "assigned_slave_entries", None
    )  # None: no table (it stays absent)
    geometry = {} if entries is None else {g: entry_faces(entries, g) for g in entries}
    entries = None if entries is None else dict(entries)
    known = dict(runtime._search_topology)
    invalid_peers = set()
    for g in outgoing:
        for channel in (task_metadata, homes, areas, effective):
            channel.pop(g)
        if entries is not None:
            entries.pop(g, None)
            geometry.pop(g, None)
    for transfer in transfers:
        if transfer.step != runtime.state.last_step[0]:
            raise ValueError("contact migration crossed an endpoint boundary")
        if seen.intersection(transfer.slaves) or len(set(transfer.slaves)) != len(transfer.slaves):
            raise ValueError("duplicate contact history custody")
        seen.update(transfer.slaves)
        for f in transfer.faces:
            if f.number in records and records[f.number] != f:
                raise ValueError("contact migration has inconsistent face topology")
            records[f.number] = f
        for g, value in transfer.metadata.items():
            if g in metadata and (
                metadata[g][0] != value[0] or not np.array_equal(metadata[g][1], value[1])
            ):
                raise ValueError("contact migration has inconsistent vertex ownership/reference")
            metadata[g] = value
        task_metadata.update((g, transfer.metadata[g]) for g in transfer.slaves)
        homes.update(transfer.homes)
        areas.update(transfer.areas)
        effective.update(transfer.effective)
        if entries is not None and transfer.entries is not None:
            entries.update(transfer.entries)
            geometry.update((g, entry_faces(transfer.entries, g)) for g in transfer.entries)
        for peer, cache in transfer.known_topology.items():
            if peer in invalid_peers:
                continue
            old = known.get(peer)
            if old is not None and old.generation != cache.generation:
                known.pop(peer, None)
                invalid_peers.add(peer)
            elif old is not None:
                known[peer] = type(cache)(
                    cache.generation,
                    {**old.faces, **cache.faces},
                    {**old.metadata, **cache.metadata},
                )
            else:
                known[peer] = cache
    # The next ordinary compact preparation prunes unused nodes/faces. The
    # separate physical-owner damping endpoint is unaffected by task
    # relabeling.
    ids = set(map(int, runtime.nodes))
    ids.update(g for transfer in transfers for g in transfer.nodes)
    nodes = np.asarray(sorted(ids), dtype=np.int64)
    faces = tuple(sorted(records.values(), key=lambda f: f.order if f.order >= 0 else f.number))
    nl, fl = {int(g): i for i, g in enumerate(nodes)}, {f.number: i for i, f in enumerate(faces)}
    state = staging_state(runtime.state)
    retain_slaves(state, {i for i, g in enumerate(runtime.nodes) if int(g) not in outgoing})
    previous = None if state.prev_coords[0] is None else np.empty((len(nodes), 3))
    known_previous = set()
    if previous is not None:
        for i, g in enumerate(runtime.nodes):
            previous[nl[int(g)]] = state.prev_coords[0][i]
            known_previous.add(int(g))
        for transfer in transfers:
            for i, g in enumerate(transfer.nodes):
                value = transfer.state.prev_coords[0][i]
                if int(g) in known_previous and not np.array_equal(previous[nl[int(g)]], value):
                    raise ValueError(
                        "contact migration has inconsistent previous endpoint coordinates"
                    )
                previous[nl[int(g)]] = value
                known_previous.add(int(g))
    remap_contact_state(
        state,
        {i: nl[int(g)] for i, g in enumerate(runtime.nodes)},
        {i: fl[f.number] for i, f in enumerate(runtime.faces)},
        len(nodes),
        previous,
    )
    for transfer in transfers:
        incoming = transfer.state
        node_map = {i: nl[int(g)] for i, g in enumerate(transfer.nodes)}
        face_map = {i: fl[f.number] for i, f in enumerate(transfer.faces)}
        packet_slots = np.searchsorted(transfer.nodes, transfer.slaves)
        slots = [nl[g] for g in transfer.slaves]
        state.last_master_face[0][slots] = [
            face_map[int(f)] if f >= 0 else -1 for f in incoming.last_master_face[0][packet_slots]
        ]
        state.last_master_xieta[0][slots] = incoming.last_master_xieta[0][packet_slots]
        remap_contact_channels(incoming, node_map, face_map)
        for name, channel in state.engage.items():
            channel.update(incoming.engage[name])
        for name in PAIR_CHANNELS + NODE_CHANNELS:
            getattr(state, name).update(getattr(incoming, name))
    # the staged tables cover exactly the staged measures (the caller's
    # commit phase agrees a failure): a table on one side of a transfer
    # only, or a lost key, is a carrier fault
    if (entries is None and any(t.entries is not None for t in transfers)) or (
        entries is not None and set(entries) != set(areas)
    ):
        raise ValueError("contact entry tables and slave measures disagree after the migration")
    if entries is not None:
        entries = SlaveEntries(entries, geometry)
    volume = getattr(runtime.part, "assigned_slave_volume", None)
    if volume is not None:
        from imppy.contact.distributed.volume import VolumeTable

        volume = VolumeTable.merge([volume.select(set(volume) - outgoing), *incoming_volumes])
        if set(volume) != set(areas):
            raise ValueError(
                "contact volume support and slave measures disagree after the migration"
            )
    partition = replace(
        runtime.part,
        assigned_slave_areas=areas,
        assigned_slave_entries=entries,
        assigned_slave_metadata={g: task_metadata[g] for g in areas},
        assigned_slave_volume=volume,
    )
    return dict(
        part=partition,
        nodes=nodes,
        faces=faces,
        metadata={int(g): metadata[int(g)] for g in nodes},
        task_metadata=task_metadata,
        task_homes=homes,
        effective_slave_areas=effective,
        _search_topology=known,
    ), state


def publish_state(target: ContactState, source: ContactState) -> None:
    """Preserve ContactState object, cells and nested engagement maps."""
    restore_contact_state(target, source, keep_kinematic_cell=True)


def route_slave_entries(
    comm: Intracomm,
    entries: SlaveEntries | None,
    destinations: dict[int, int],
    stats: DistributedContactStats | None = None,
) -> SlaveEntries | None:
    """Move the migrating slaves' entry tables with custody, collectively.

    The entry's immutable loop, orientation and vertex ownership/reference
    travel in the SAME two numeric exchanges as its share. Current normals
    are never migrated or cached. A node whose destination is this rank
    keeps its entries. Returns this rank's entry tables after the move
    (sorted by node). Packing and receipt are local work agreed like the
    area route's: a slave migrating without an entry list on a rank that
    carries a table is a carrier fault, never an empty measure.
    """
    from imppy.contact.distributed.transport import exchange_arrays
    from imppy.mpi import distributed as ds

    with ds.collective_phase(comm, "contact migrated entry packing"):
        ids: list[list[tuple[int, ...]]]
        rows: list[list[tuple[float, ...]]]
        ids, rows = [[] for _ in range(comm.size)], [[] for _ in range(comm.size)]
        kept, geometry = {}, {}
        if entries is not None:
            missing = [
                int(g)
                for g, peer in destinations.items()
                if int(peer) != comm.rank and g not in entries
            ]
            if missing:
                raise ValueError(
                    f"contact entry table carries no entry list for {len(missing)} "
                    "migrating slaves "
                    f"(first {missing[:4]})"
                )
            for g, items in entries.items():
                peer = int(destinations.get(g, comm.rank))
                if peer == comm.rank:
                    kept[g] = list(items)
                    geometry[g] = entry_faces(entries, g)
                    continue
                if not items:
                    ids[peer].append((int(g), -1, -2, -1, -1, 0))
                    rows[peer].append((0.0,) * 9)  # a slave without an entry: its key moves alone
                for order, ((share, normal), face) in enumerate(
                    zip(items, entry_faces(entries, g))
                ):
                    pack_entry(ids[peer], rows[peer], g, order, share, normal, face)
    got_ids = exchange_arrays(comm, ids, width=6, integer=True, stats=stats)
    got_rows = exchange_arrays(comm, rows, width=9, stats=stats)
    with ds.collective_phase(comm, "contact migrated entry receipt"):
        seen = set(kept)
        for ii, rr in zip(got_ids, got_rows):
            for g, items in unpack_entries(ii, rr).items():
                if g in seen:
                    raise ValueError("migrated contact entries have duplicate custody")
                seen.add(g)
                if [row[0] for row in items] != list(range(len(items))):
                    raise ValueError("migrated contact entry order is incomplete")
                kept[g] = [(row[3], row[4]) for row in items]
                geometry[g] = tuple(row[5] for row in items)
    if entries is None and not kept:
        return None  # no table on this rank and none arrived: it stays absent
    return SlaveEntries(sorted(kept.items()), geometry)
