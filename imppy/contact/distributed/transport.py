"""Sparse contact routes and reusable buffers over a fixed FEM partition.

Only routing indices persist as valid data. Every payload is overwritten
before use. A route change on any rank rebuilds the route on every rank;
local cache hits never decide whether peers enter a collective.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from typing import Literal, TypeVar, overload

    from mpi4py.MPI import Intracomm

    from imppy.contact.distributed.solver import DistributedContactStats

    _Prepared = TypeVar("_Prepared")
    _Final = TypeVar("_Final")


@dataclass(frozen=True, slots=True)
class OwnerRoute:
    """Read-only requester/physical-owner row maps in source-rank order."""

    nodes: npt.NDArray[np.int64]
    hosts: npt.NDArray[np.int64]
    order: npt.NDArray[np.int64]
    request_counts: npt.NDArray[np.int64]
    owner_counts: npt.NDArray[np.int64]
    request_offsets: npt.NDArray[np.int64]
    owner_offsets: npt.NDArray[np.int64]
    local_rows: npt.NDArray[np.int64]
    owner_nodes: npt.NDArray[np.int64]

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            getattr(self, name).flags.writeable = False


@dataclass(slots=True)
class PayloadBuffers:
    """One current width; a change replaces buffers, never accumulates."""

    requester: npt.NDArray[np.float64]
    owner: npt.NDArray[np.float64]
    request_counts: npt.NDArray[np.int64]
    owner_counts: npt.NDArray[np.int64]
    request_offsets: npt.NDArray[np.int64]
    owner_offsets: npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class OwnerAssembly:
    """Borrowed owner-complete contact rows, sorted in local FEM numbering.

    Values are valid until the exchange's next assembly; rows are
    immutable. Dense FEM publication belongs to the caller, not this
    intermediate result.
    """

    rows: npt.NDArray[np.int64]
    values: npt.NDArray[np.float64]


@dataclass(slots=True)
class PreparedOwnerFetch:
    """One evaluation's validated payload, with deferred consumption.

    Prepare locally under an agreement. Transfer every member of the agreed
    batch before consuming any of them inside the next failure agreement.
    Route identity and buffers are retained, not inferred from mutable
    caches.
    """

    exchange: OwnerExchange
    route: OwnerRoute
    buffers: PayloadBuffers
    result: npt.NDArray[np.float64]
    received: bool = False

    def transfer(self, stats: DistributedContactStats) -> None:
        self.exchange._exchange_payload(self.buffers, reverse=True, stats=stats)
        self.received = True
        stats.field_bytes += self.result.nbytes

    def consume(self) -> npt.NDArray[np.float64]:
        """Consume, LOCAL only; errors must meet the caller's agreement."""
        if not self.received or self.exchange.route is not self.route:
            raise ValueError("contact staged fetch is incomplete or its route was replaced")
        self.result[self.route.order] = self.buffers.requester
        return self.result


class ObjectPackets:
    """Record codec for replies, reverse queries and surface history."""

    @staticmethod
    def encode(value: tuple[object, ...]) -> npt.NDArray[np.uint8]:
        return np.frombuffer(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL), dtype=np.uint8)

    @staticmethod
    def decode(packet: npt.NDArray[np.uint8]) -> tuple[object, ...]:
        # Only peer ranks of this job send these internal records.
        # As in MPI object collectives, every rank must be trusted.
        value = pickle.loads(packet)  # nosec B301
        if not isinstance(value, tuple):
            raise ValueError("contact history packet must contain a tuple")
        return value


class ForwardQueryPackets:
    """Fixed numeric queries: exact int64 query/history IDs, float64 XYZ.

    Header is (version, query count, history count). All fields use little
    endian; identities never pass through floating point. Views retain
    packet storage. Replies use the object codec.
    """

    @staticmethod
    def encode(value: tuple[Any, ...]) -> npt.NDArray[np.uint8]:
        ids, points, history = value
        ids, points, history = np.asarray(ids), np.asarray(points), np.asarray(tuple(history))
        n, h = len(ids), len(history)
        if ids.shape != (n,) or points.shape != (n, 3) or history.shape != (h,):
            raise ValueError("invalid contact query array shape")
        for array in (ids, history):
            if array.size and (
                array.dtype.kind not in "iu"
                or (array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max))
            ):
                raise ValueError("contact identities must be signed-64 representable integers")
        arrays = (
            np.array([1, n, h], dtype="<i8"),
            np.ascontiguousarray(ids, dtype="<i8"),
            np.ascontiguousarray(points, dtype="<f8"),
            np.ascontiguousarray(history, dtype="<i8"),
        )
        return np.concatenate([array.view(np.uint8).reshape(-1) for array in arrays])

    @staticmethod
    def decode(
        packet: npt.NDArray[np.uint8] | npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        if (
            not isinstance(packet, np.ndarray)
            or packet.dtype != np.uint8
            or packet.ndim != 1
            or not packet.flags.c_contiguous
            or packet.size < 24
        ):
            raise ValueError("invalid contact query byte vector")
        version, n, h = map(int, np.frombuffer(packet, dtype="<i8", count=3))
        if version != 1 or n < 0 or h < 0 or packet.size != 24 + 32 * n + 8 * h:
            raise ValueError("invalid contact query header or length")
        return (
            np.frombuffer(packet, dtype="<i8", count=n, offset=24),
            np.frombuffer(packet, dtype="<f8", count=3 * n, offset=24 + 8 * n).reshape(n, 3),
            np.frombuffer(packet, dtype="<i8", count=h, offset=24 + 32 * n),
        )


class TopologyQueryPackets:
    """Forward query plus an explicit bounded requester topology inventory.

    No sender-side acknowledgement state: eviction, retry and speculative
    calls advertise what this requester actually retains. An owner
    generation mismatch makes every requested face a metadata miss.
    """

    @staticmethod
    def encode(value: tuple[Any, ...]) -> npt.NDArray[np.uint8]:
        ids, points, history, (generation, known) = value
        query = ForwardQueryPackets.encode((ids, points, history))
        known = np.asarray(known)
        if (
            known.ndim != 1
            or (
                known.size
                and (
                    known.dtype.kind not in "iu"
                    or np.any(known < 0)
                    or np.any(known > np.iinfo(np.int64).max)
                )
            )
            or type(generation) is not int
            or not 0 <= generation <= np.iinfo(np.int64).max
        ):
            raise ValueError("invalid retained contact topology inventory")
        header = np.array([1, len(query), generation, len(known)], dtype="<i8")
        return np.concatenate(
            (header.view(np.uint8), query, np.ascontiguousarray(known, dtype="<i8").view(np.uint8))
        )

    @staticmethod
    def decode(
        packet: npt.NDArray[np.uint8],
    ) -> tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int64],
        tuple[int, npt.NDArray[np.int64]],
    ]:
        if (
            not isinstance(packet, np.ndarray)
            or packet.dtype != np.uint8
            or packet.ndim != 1
            or not packet.flags.c_contiguous
            or packet.size < 56
        ):
            raise ValueError("invalid topology query byte vector")
        version, length, generation, count = map(int, np.frombuffer(packet, dtype="<i8", count=4))
        if (
            version != 1
            or length < 24
            or generation < 0
            or count < 0
            or packet.size != 32 + length + count * 8
        ):
            raise ValueError("invalid topology query header or length")
        query = ForwardQueryPackets.decode(packet[32 : 32 + length])
        known = np.frombuffer(packet, dtype="<i8", count=count, offset=32 + length)
        if np.any(known < 0):
            raise ValueError("invalid retained contact face identity")
        return (*query, (generation, known))


def exchange_counts(
    comm: Intracomm, counts: npt.NDArray[np.int64], error: str, label: str
) -> npt.NDArray[np.int64]:
    """Agree preparation by an obligatory count exchange, before payloads.

    A failing rank sends -1 to EVERY rank, including itself. Therefore
    every participant observes failure, even peers with no application
    payload. This only replaces a preparation agreement; receive-allocation
    and consumption failures still require agreement at their later
    dependency boundaries.
    """
    if error:
        counts.fill(-1)
    received = np.empty_like(counts)
    comm.Alltoall(counts, received)
    ds.COMMUNICATION.mpi["Alltoall"] += 1
    if np.any(received < 0):
        errors = comm.allgather(error)
        ds.COMMUNICATION.mpi["allgather"] += 1
        raise RuntimeError(label + ": " + "; ".join(e for e in errors if e))
    return received


class PeerSearchExchange:
    """Bounded sparse request/reply windows on the initializing MPI thread.

    Every rank enters the same windows. A window has at most `window`
    outgoing and incoming peer packets; no global surface/query collection
    is created. Zero counts suppress payloads. All receives/sends are
    posted before Waitall; buffers stay alive until completion. There is no
    claim of FEM/traffic overlap.

    Count exchanges also carry preparation/decode failures: a failing rank
    sends -1 to EVERY peer, so all ranks refuse before posting the next
    payload phase. Allocation failures are agreed before posting. Consumer
    errors are agreed after all replies have completed. No per-peer global
    agreement is needed. A transport/MPI process failure itself remains
    fatal, as required by the protocol.
    """

    def __init__(self, comm: Intracomm, window: int, stats: DistributedContactStats) -> None:
        self.comm, self._window, self.stats = comm, window, stats
        self._validated = False

    @property
    def window(self) -> int:
        """Return the immutable policy; a change needs a new transport."""
        return self._window

    def fork(self, stats: DistributedContactStats) -> PeerSearchExchange:
        """Share only the agreed policy, not speculative counters."""
        clone = PeerSearchExchange(self.comm, self.window, stats)
        clone._validated = self._validated
        return clone

    @staticmethod
    def _encode(
        codec: type[ObjectPackets] | type[ForwardQueryPackets] | type[TopologyQueryPackets],
        value: tuple[int | npt.NDArray[np.int64], ...],
    ) -> npt.NDArray[np.uint8]:
        packet = codec.encode(value)
        if (
            not isinstance(packet, np.ndarray)
            or packet.dtype != np.uint8
            or packet.ndim != 1
            or not packet.flags.c_contiguous
            or not 0 < packet.size <= np.iinfo(np.int32).max
        ):
            raise ValueError("contact codec must return a nonempty contiguous uint8 MPI packet")
        return packet

    def _exchange_packets(
        self, packets: dict[int, npt.NDArray[np.uint8]], error: str, label: str
    ) -> dict[int, npt.NDArray[np.uint8]]:
        from mpi4py import MPI

        comm, stats = self.comm, self.stats
        counts = np.zeros(comm.size, dtype=np.int64)
        if not error:
            for peer, packet in packets.items():
                counts[peer] = packet.size
        received = exchange_counts(comm, counts, error, label)
        stats.search_count_exchanges += 1
        stats.received_bytes += (comm.size - 1) * received.itemsize
        with ds.collective_phase(comm, label + " receive buffers"):
            if np.any(received > np.iinfo(np.int32).max):
                raise ValueError("contact peer packet exceeds the MPI count limit")
            incoming = {
                peer: np.empty(int(count), dtype=np.uint8)
                for peer, count in enumerate(received)
                if count
            }
        # These are matched point-to-point operations, not rank-uniform
        # calls.
        requests = [comm.Irecv(packet, source=peer, tag=310) for peer, packet in incoming.items()]
        requests.extend(comm.Isend(packet, dest=peer, tag=310) for peer, packet in packets.items())
        MPI.Request.Waitall(requests)
        ds.COMMUNICATION.mpi["Irecv"] += len(incoming)
        ds.COMMUNICATION.mpi["Isend"] += len(packets)
        ds.COMMUNICATION.mpi["Waitall"] += 1
        sent_bytes = sum(a.nbytes for a in packets.values())
        received_bytes = sum(a.nbytes for a in incoming.values())
        stats.received_bytes += received_bytes
        stats.peer_messages += len(incoming)  # received application payloads; not MPI internals
        stats.search_payloads_sent += len(packets)
        stats.search_payloads_received += len(incoming)
        stats.search_bytes_sent += sent_bytes
        stats.search_bytes_received += received_bytes
        stats.search_buffer_bytes_peak = max(
            stats.search_buffer_bytes_peak, sent_bytes + received_bytes
        )
        stats.search_peers_peak = max(stats.search_peers_peak, len(packets), len(incoming))
        return incoming

    def roundtrip(
        self,
        make_request: Callable[..., Any],
        reply: Callable[..., Any],
        consume: Callable[..., Any],
        *,
        label: str,
        request_codec: type[ObjectPackets]
        | type[ForwardQueryPackets]
        | type[TopologyQueryPackets] = ObjectPackets,
        reply_codec: type[ObjectPackets]
        | type[ForwardQueryPackets]
        | type[TopologyQueryPackets] = ObjectPackets,
        finalize: Callable[[], _Final] | None = None,
    ) -> _Final | None:
        """Callbacks are local-only.

        None denotes no request/reply, never data.

        Reply consumption follows the cyclic peer order, not arrival order.
        Callers must publish physical state only after this method returns.
        The window size is rank-uniform configuration, independent of local
        work. An optional local-only finalizer runs after consumption and
        shares its failure agreement. Its result is returned only after
        every rank succeeds.
        """
        comm = self.comm
        error = ""
        from mpi4py import MPI

        # A wrong-thread caller must not enter even the error-agreement
        # collective.
        if not MPI.Is_thread_main():
            raise RuntimeError("contact MPI must run on the initializing thread")
        if not self._validated:
            with ds.collective_phase(comm, label + " execution contract"):
                if type(self.window) is not int or self.window < 1:
                    raise ValueError("contact peer window must be a positive integer")
            self._validated = True
        for begin in range(0, comm.size, self.window):
            peers = [
                (comm.rank + shift) % comm.size
                for shift in range(begin, min(begin + self.window, comm.size))
            ]
            packets, local_request = {}, None
            try:
                if error:
                    raise RuntimeError(error)
                for peer in peers:
                    value = make_request(peer)
                    if peer == comm.rank:
                        local_request = value
                    elif value is not None:
                        packets[peer] = self._encode(request_codec, value)
            except Exception as exc:
                error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
            incoming = self._exchange_packets(packets, error, label + " requests")
            packets, local_reply = {}, None
            try:
                if local_request is not None:
                    local_reply = reply(local_request)
                for peer, packet in incoming.items():
                    value = reply(request_codec.decode(packet))
                    if value is not None:
                        packets[peer] = self._encode(reply_codec, value)
            except Exception as exc:
                error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
            incoming = self._exchange_packets(packets, error, label + " replies")
            try:
                for peer in peers:
                    if peer == comm.rank:
                        value = local_reply
                    else:
                        response = incoming.get(peer)
                        value = None if response is None else reply_codec.decode(response)
                    if value is not None:
                        consume(value)
            except Exception as exc:
                error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
            self.stats.search_windows += 1
        with ds.collective_phase(comm, label + " consumption"):
            if error:
                raise RuntimeError(error)
            result = finalize() if finalize is not None else None
        return result


def exchange_arrays(
    comm: Intracomm,
    arrays: Sequence[npt.ArrayLike],
    *,
    width: int = 1,
    integer: bool = False,
    stats: DistributedContactStats | None = None,
) -> list[npt.NDArray[Any]]:
    """Unplanned sparse exchange for changing surface-share packets.

    Returns views grouped by source rank. Counts are rows, not bytes.
    """
    from mpi4py import MPI

    dtype, mpi_type = (np.int64, MPI.INT64_T) if integer else (np.float64, MPI.DOUBLE)
    with ds.collective_phase(comm, "contact sparse array preparation"):
        if len(arrays) != comm.size or width < 1:
            raise ValueError("one sparse payload per peer and a positive width are required")
        arrays = [np.asarray(a, dtype=dtype).reshape(-1, width) for a in arrays]
        counts = np.asarray([len(a) for a in arrays], dtype=np.int64)  # type: ignore[arg-type]
        received = np.empty_like(counts)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        send = np.concatenate(arrays, axis=0).ravel()
    comm.Alltoall(counts, received)
    ds.COMMUNICATION.mpi["Alltoall"] += 1
    with ds.collective_phase(comm, "contact sparse array receive buffers"):
        roffsets = np.concatenate(([0], np.cumsum(received)))
        recv = np.empty(int(roffsets[-1]) * width, dtype=dtype)
        send_spec = [send, counts * width, offsets[:-1] * width, mpi_type]
        recv_spec = [recv, received * width, roffsets[:-1] * width, mpi_type]
        rows = recv.reshape(-1, width)
        result = [rows[roffsets[r] : roffsets[r + 1]] for r in range(comm.size)]
    comm.Alltoallv(send_spec, recv_spec)
    ds.COMMUNICATION.mpi["Alltoallv"] += 1
    if stats is not None:
        stats.received_bytes += int(
            (recv.size - arrays[comm.rank].size) * np.dtype(dtype).itemsize  # type: ignore[union-attr]
            + (comm.size - 1) * received.itemsize
        )
    return result


class OwnerExchange:
    """One replaceable route, wire-buffer pair and result buffer per use.

    The local ID map and ownership mask belong to a fixed FEM partition
    (nodes or elements). Deletion changes requested sets, not this physical
    numbering. Returned arrays are borrowed until the next call on THIS
    exchange object. Histories retaining values across calls must copy
    them. fork() shares only the read-only route; speculative calls cannot
    overwrite live buffers.
    """

    def __init__(self, comm: Intracomm, local_of: dict, owned: np.ndarray) -> None:
        self.comm, self.local_of, self.owned = comm, local_of, owned
        self.route: OwnerRoute | None = None
        self.composed_from: tuple[OwnerRoute, ...] = ()
        self.buffers: PayloadBuffers | None = None
        self.result: npt.NDArray[np.float64] | None = None
        self.assembly_rows: npt.NDArray[np.int64] | None = None
        self.assembly_slots: npt.NDArray[np.intp] | None = None

    def fork(self) -> OwnerExchange:
        clone = OwnerExchange(self.comm, self.local_of, self.owned)
        clone.route = self.route
        clone.composed_from = self.composed_from
        clone.assembly_rows, clone.assembly_slots = self.assembly_rows, self.assembly_slots
        return clone

    def compose_routes(
        self,
        nodes: npt.NDArray[np.int64],
        hosts: npt.NDArray[np.int64],
        routes: tuple[OwnerRoute, ...],
        stats: DistributedContactStats,
    ) -> None:
        """Merge disjoint fetch routes locally for a sorted-node packet.

        Call inside an existing collective error phase BEFORE assembling.
        Source route identity changes on every rank when a fetch route
        rebuilds; composition itself has no MPI or rank-dependent
        communication branch. Owner rows remain ordered by requester rank
        then global node, exactly as an independent route built from sorted
        `nodes` would receive them.
        """
        routes = tuple(routes)
        if (
            self.route is not None
            and len(routes) == len(self.composed_from)
            and all(a is b for a, b in zip(routes, self.composed_from))
        ):
            if not np.array_equal(self.route.nodes, nodes) or not np.array_equal(
                self.route.hosts, hosts
            ):
                raise ValueError("contact return nodes differ from established fetch routes")
            stats.plan_reuses += 1
            return
        if not routes or any(route is None for route in routes):
            raise ValueError("contact return composition requires established fetch routes")
        ids = np.concatenate([route.nodes for route in routes])
        peers = np.concatenate([route.hosts for route in routes])
        order = np.argsort(ids, kind="stable")
        if (
            np.any(np.diff(ids[order]) <= 0)
            or not np.array_equal(ids[order], nodes)
            or not np.array_equal(peers[order], hosts)
        ):
            raise ValueError(
                "contact fetch routes must be disjoint and cover sorted return nodes/hosts"
            )
        counts = routes[0].request_counts.copy()
        owner_counts = routes[0].owner_counts.copy()
        for route in routes[1:]:
            counts += route.request_counts
            owner_counts += route.owner_counts
        local = np.concatenate([route.local_rows for route in routes])
        sources = np.concatenate(
            [np.repeat(np.arange(self.comm.size), route.owner_counts) for route in routes]
        )
        # Routes already received these exact identities from their
        # requesters. Ordering contact contributions must not walk the
        # entire volume mesh.
        owner_nodes = np.concatenate([route.owner_nodes for route in routes])
        owner_order = np.lexsort((owner_nodes, sources))
        self.route = OwnerRoute(
            nodes.copy(),
            hosts.copy(),
            np.argsort(hosts, kind="stable"),
            counts,
            owner_counts,
            np.r_[0, np.cumsum(counts)],
            np.r_[0, np.cumsum(owner_counts)],
            local[owner_order],
            owner_nodes[owner_order],
        )
        self.composed_from = routes
        self.buffers = self.result = None
        self.assembly_rows = self.assembly_slots = None
        stats.plan_builds += 1

    def route_changed(self, nodes: npt.NDArray[np.int64], hosts: npt.NDArray[np.int64]) -> bool:
        """Check locally if the route changed; callers must agree it."""
        route = self.route
        return (
            route is None
            or not np.array_equal(route.nodes, nodes)
            or not np.array_equal(route.hosts, hosts)
        )

    def ensure_route(
        self,
        nodes: np.ndarray,
        hosts: np.ndarray,
        stats: DistributedContactStats,
        *,
        rebuild: bool | None = None,
    ) -> None:
        """Agree cache validity or consume an already agreed decision.

        `rebuild` must be identical on every rank, including empty ranks.
        The contact bounds/centroid packet can carry this predicate at the
        same state point; other callers retain the standalone agreement.
        """
        if rebuild is None:
            rebuild = bool(ds.reduce_max(self.comm, int(self.route_changed(nodes, hosts))))
        if rebuild:
            self._build_route(nodes, hosts, stats)
        else:
            stats.plan_reuses += 1

    if TYPE_CHECKING:

        @overload
        def _build_route(
            self,
            nodes: npt.NDArray[np.int64] | None,
            hosts: npt.NDArray[np.int64] | None,
            stats: DistributedContactStats,
            *,
            prepare: Callable[[OwnerRoute], _Prepared],
        ) -> _Prepared: ...

        @overload
        def _build_route(
            self,
            nodes: npt.NDArray[np.int64] | None,
            hosts: npt.NDArray[np.int64] | None,
            stats: DistributedContactStats,
            *,
            prepare: None = None,
        ) -> None: ...

    def _build_route(
        self,
        nodes: npt.NDArray[np.int64] | None,
        hosts: npt.NDArray[np.int64] | None,
        stats: DistributedContactStats,
        *,
        prepare: Callable[[OwnerRoute], _Prepared] | None = None,
    ) -> _Prepared | None:
        """Build a route; a consumer may share owner-validation preflight.

        The staged route is not published until validation AND preparation
        succeed everywhere. Consumer buffers must remain private until
        return.
        """
        from mpi4py import MPI

        comm = self.comm
        counts = np.zeros(comm.size, dtype=np.int64)
        error = ""
        try:
            if nodes is None or hosts is None:
                raise ValueError("contact route requires node IDs and physical owners")
            node_ids, host_ids = (
                np.asarray(nodes, dtype=np.int64),
                np.asarray(hosts, dtype=np.int64),
            )
            if (
                node_ids.ndim != 1
                or host_ids.shape != node_ids.shape
                or np.any(host_ids < 0)
                or np.any(host_ids >= comm.size)
            ):
                raise ValueError("contact route needs one valid physical owner per requested ID")
            slots = [np.nonzero(host_ids == r)[0] for r in range(comm.size)]
            order = np.concatenate(slots)
            counts[:] = [len(s) for s in slots]
        except Exception as exc:
            if not ds.is_distributed(comm):
                raise
            error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
        received = exchange_counts(comm, counts, error, "contact route requests")
        with ds.collective_phase(comm, "contact route receive buffers"):
            offsets = np.concatenate(([0], np.cumsum(counts)))
            roffsets = np.concatenate(([0], np.cumsum(received)))
            send = node_ids[order]
            recv = np.empty(int(roffsets[-1]), dtype=np.int64)
        comm.Alltoallv(
            [send, counts, offsets[:-1], MPI.INT64_T], [recv, received, roffsets[:-1], MPI.INT64_T]
        )
        ds.COMMUNICATION.mpi["Alltoallv"] += 1
        stats.received_bytes += int((len(recv) - counts[comm.rank] + comm.size - 1) * 8)
        stats.routing_bytes += node_ids.nbytes
        stats.field_bytes += node_ids.nbytes
        with ds.collective_phase(comm, "contact route owners"):
            local_rows = np.asarray([self.local_of[int(g)] for g in recv], dtype=np.int64)
            if not np.all(self.owned[local_rows]):
                raise RuntimeError("contact field request reached a non-owner")
            staged = OwnerRoute(
                node_ids.copy(),
                host_ids.copy(),
                order,
                counts,
                received,
                offsets,
                roffsets,
                local_rows,
                recv,
            )
            prepared = prepare(staged) if prepare is not None else None
        self.route = staged
        self.composed_from = ()
        self.buffers = self.result = None
        self.assembly_rows = self.assembly_slots = None
        stats.plan_builds += 1
        return prepared

    @staticmethod
    def _new_payload_buffers(
        route: OwnerRoute, width: int, stats: DistributedContactStats
    ) -> PayloadBuffers:
        buffers = PayloadBuffers(
            np.empty((len(route.nodes), width)),
            np.empty((len(route.local_rows), width)),
            route.request_counts * width,
            route.owner_counts * width,
            route.request_offsets[:-1] * width,
            route.owner_offsets[:-1] * width,
        )
        stats.buffer_allocations += 1
        return buffers

    def _payload_buffers(
        self, route: OwnerRoute, width: int, stats: DistributedContactStats
    ) -> PayloadBuffers:
        if self.buffers is None or self.buffers.requester.shape[1] != width:
            self.buffers = self._new_payload_buffers(route, width, stats)
        return self.buffers

    def _result_buffer(
        self, shape: tuple[int, int], stats: DistributedContactStats
    ) -> npt.NDArray[np.float64]:
        if self.result is None or self.result.shape != shape:
            self.result = np.empty(shape)
            stats.buffer_allocations += 1
        return self.result

    def _exchange_payload(
        self, buffers: PayloadBuffers, *, reverse: bool, stats: DistributedContactStats
    ) -> None:
        """Run one typed exchange; counts include self and empty peers."""
        from mpi4py import MPI

        send, recv = buffers.requester, buffers.owner
        sc, rc = buffers.request_counts, buffers.owner_counts
        so, ro = buffers.request_offsets, buffers.owner_offsets
        if reverse:
            send, recv, sc, rc, so, ro = recv, send, rc, sc, ro, so
        self.comm.Alltoallv([send.ravel(), sc, so, MPI.DOUBLE], [recv.ravel(), rc, ro, MPI.DOUBLE])
        ds.COMMUNICATION.mpi["Alltoallv"] += 1
        stats.received_bytes += int((recv.size - rc[self.comm.rank]) * 8)

    def _prepare_fields(
        self,
        blocks: tuple[npt.NDArray[np.float64], ...],
        stats: DistributedContactStats,
        *,
        route: OwnerRoute | None = None,
    ) -> tuple[PayloadBuffers, npt.NDArray[np.float64]]:
        """Pack locally on a live route, or into private staged buffers."""
        route = self.route if route is None else route
        if (
            route is None
            or not blocks
            or any(len(b.shape) != 2 or b.shape[0] != len(self.owned) for b in blocks)
        ):
            raise ValueError(
                "contact fields require an established route and compatible local rows"
            )
        width = sum(block.shape[1] for block in blocks)
        if route is self.route:
            buffers = self._payload_buffers(route, width, stats)
            result = self._result_buffer((len(route.nodes), width), stats)
        else:
            buffers = self._new_payload_buffers(route, width, stats)
            result = np.empty((len(route.nodes), width))
            stats.buffer_allocations += 1
        column = 0
        for block in blocks:
            end = column + block.shape[1]
            buffers.owner[:, column:end] = block[route.local_rows]
            column = end
        return buffers, result

    def _fetch_prepared(
        self,
        prepared: tuple[PayloadBuffers, npt.NDArray[np.float64]],
        stats: DistributedContactStats,
    ) -> npt.NDArray[np.float64]:
        buffers, result = prepared
        route = self.route
        assert route is not None  # Established during collective preparation.
        self._exchange_payload(buffers, reverse=True, stats=stats)
        result[route.order] = buffers.requester
        stats.field_bytes += result.nbytes
        return result

    def prepare_fetch(
        self,
        *blocks: npt.NDArray[np.float64],
        stats: DistributedContactStats,
        route: OwnerRoute | None = None,
    ) -> PreparedOwnerFetch:
        """Stage a fetch locally; the caller creates/validates routes."""
        route = self.route if route is None else route
        if route is None:
            raise ValueError("staged contact fetch requires an established route")
        buffers, result = self._prepare_fields(blocks, stats, route=route)
        return PreparedOwnerFetch(self, route, buffers, result)

    def rebuild_fetch(
        self,
        nodes: npt.NDArray[np.int64],
        hosts: npt.NDArray[np.int64],
        *blocks: npt.NDArray[np.float64],
        stats: DistributedContactStats,
    ) -> PreparedOwnerFetch:
        """Replace the route collectively after an agreed cache miss."""
        stage = self._build_route(
            nodes,
            hosts,
            stats,
            prepare=lambda route: self.prepare_fetch(*blocks, stats=stats, route=route),
        )
        self.buffers, self.result = stage.buffers, stage.result
        return stage

    def fetch_fields(
        self,
        *blocks: npt.NDArray[np.float64],
        stats: DistributedContactStats,
        prepare: Callable[..., Any] | None = None,
        max_values: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Refresh physical fields; optionally share preparation agreement.

        `prepare` is LOCAL-only and runs before buffer packing. Its
        failures stop every rank before the payload exchange. Optional
        fixed-width MAX evidence is filled by this callback and overwritten
        by agreed values; width/order are a rank-uniform protocol, never a
        local work count.
        """
        count = 0 if max_values is None else len(max_values)
        with ds.collective_phase(
            self.comm, "contact field payload preparation", max_count=count
        ) as evidence:
            if prepare is not None:
                prepare()
            if evidence is not None and max_values is not None:
                evidence[:] = max_values
            prepared = self._prepare_fields(blocks, stats)
        if evidence is not None and max_values is not None:
            max_values[:] = evidence
        return self._fetch_prepared(prepared, stats)

    def fetch_requested(
        self,
        nodes: npt.NDArray[np.int64] | None,
        hosts: npt.NDArray[np.int64] | None,
        *blocks: npt.NDArray[np.float64],
        stats: DistributedContactStats,
        rebuild: bool | None = None,
        prepare: Callable[..., Any] | None = None,
        max_values: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Validate routes and prepare fields at their shared boundaries.

        With an unknown route decision, cached-route packing shares its
        MAX. A global miss discards that provisional packing and prepares
        private buffers on the new route inside owner-validation agreement.
        No payload is posted before every rank has validated the SAME route
        generation. `rebuild`, callback presence and MAX width are
        rank-uniform caller contracts. All protocol callers supply the same
        callback mode/width. For an unknown route, prepare may produce
        (nodes, hosts) when both arguments are None. Its local construction
        then shares route admission.
        """
        # A known hit has no route agreement to share; retain field
        # preflight.
        if rebuild is not None and not rebuild:
            stats.plan_reuses += 1
            return self.fetch_fields(*blocks, stats=stats, prepare=prepare, max_values=max_values)
        if rebuild is None:
            count = 0 if max_values is None else len(max_values)
            with ds.collective_phase(
                self.comm, "contact field route preparation", max_count=1 + count
            ) as evidence:
                assert evidence is not None  # The route decision always uses one entry.
                if prepare is not None:
                    produced = prepare()
                    if nodes is None and hosts is None:
                        nodes, hosts = produced
                    elif produced is not None:
                        raise ValueError("contact route accepts either IDs or a local producer")
                if nodes is None or hosts is None:
                    raise ValueError("contact fetch requires both node IDs and physical owners")
                if max_values is not None:
                    evidence[1:] = max_values
                changed = self.route_changed(nodes, hosts)
                evidence[0] = changed
                prepared = None if changed else self._prepare_fields(blocks, stats)
            if max_values is not None:
                max_values[:] = evidence[1:]
            rebuild = bool(evidence[0])
            if not rebuild:
                assert prepared is not None  # Every rank reused its route.
                stats.plan_reuses += 1
                return self._fetch_prepared(prepared, stats)
            # Local preparation/evidence already agreed at the route
            # boundary.
            prepare = None
            max_values = None
        # Keep evidence-bearing callbacks in fetch_fields: the route
        # owners' agreement has no MAX schema. This uncommon cold slave
        # route retains its separate field preflight; ordinary ghost
        # rebuilds share the phase.
        if prepare is not None or max_values is not None:
            self._build_route(nodes, hosts, stats)
            return self.fetch_fields(*blocks, stats=stats, prepare=prepare, max_values=max_values)
        prepared = self._build_route(
            nodes,
            hosts,
            stats,
            prepare=lambda route: self._prepare_fields(blocks, stats, route=route),
        )
        self.buffers, self.result = prepared
        return self._fetch_prepared(prepared, stats)

    def assemble_values(self, values: np.ndarray, stats: DistributedContactStats) -> np.ndarray:
        """Assemble densely, with the same ordered contribution fold."""
        return self._assemble_values(values, stats, compact=False)

    def assemble_compact(
        self,
        values: npt.NDArray[np.float64] | None,
        stats: DistributedContactStats,
        *,
        prepare: Callable[[], npt.NDArray[np.float64]] | None = None,
    ) -> OwnerAssembly:
        """Assemble a compact result; a LOCAL producer may share preflight.

        When supplied, prepare replaces values (which must be None). The
        law and buffer packing then agree together before any return
        payload.
        """
        return self._assemble_values(values, stats, compact=True, prepare=prepare)

    if TYPE_CHECKING:

        @overload
        def _assemble_values(
            self,
            values: npt.NDArray[np.float64] | None,
            stats: DistributedContactStats,
            *,
            compact: Literal[True],
            prepare: Callable[[], npt.NDArray[np.float64]] | None = None,
        ) -> OwnerAssembly: ...

        @overload
        def _assemble_values(
            self,
            values: npt.NDArray[np.float64] | None,
            stats: DistributedContactStats,
            *,
            compact: Literal[False],
            prepare: Callable[[], npt.NDArray[np.float64]] | None = None,
        ) -> npt.NDArray[np.float64]: ...

    def _assemble_values(
        self,
        values: npt.NDArray[np.float64] | None,
        stats: DistributedContactStats,
        *,
        compact: bool,
        prepare: Callable[[], npt.NDArray[np.float64]] | None = None,
    ) -> OwnerAssembly | npt.NDArray[np.float64]:
        with ds.collective_phase(self.comm, "contact return payload preparation"):
            if prepare is not None:
                if values is not None:
                    raise ValueError("contact return accepts either values or a local producer")
                values = prepare()
            route = self.route  # the local producer may compose the return route
            if (
                route is None
                or values is None
                or values.ndim != 2
                or values.shape[0] != len(route.nodes)
            ):
                raise ValueError("contact return requires one row per established request")
            buffers = self._payload_buffers(route, values.shape[1], stats)
            if compact:
                if self.assembly_rows is None or self.assembly_slots is None:
                    self.assembly_rows, self.assembly_slots = np.unique(
                        route.local_rows, return_inverse=True
                    )
                    self.assembly_rows.flags.writeable = self.assembly_slots.flags.writeable = False
                rows = self.assembly_slots
                result = self._result_buffer((len(self.assembly_rows), values.shape[1]), stats)
                output: OwnerAssembly | npt.NDArray[np.float64] = OwnerAssembly(
                    self.assembly_rows, result
                )
            else:
                rows = route.local_rows
                result = self._result_buffer((len(self.owned), values.shape[1]), stats)
                output = result
            buffers.requester[:] = values[route.order]
        self._exchange_payload(buffers, reverse=False, stats=stats)
        result.fill(0.0)
        np.add.at(result, rows, buffers.owner)
        stats.field_bytes += values.nbytes
        return output
