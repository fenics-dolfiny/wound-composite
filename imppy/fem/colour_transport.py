"""Publish disjoint cell-colour increments from their unique volume owner.

A colour groups cells that share no vertex. A constraint sweep can
therefore publish each cell owner's nodal increments directly to every rank
holding those nodes. The plan changes communication, not the impulse law.
Rows outside the checked cell supports use physical-owner assembly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import PhysicalExchange, _request_slots

if TYPE_CHECKING:
    from imppy.geometry.mesh import GlobalMeshData
    from imppy.regncontrol.kernels import PreparedImpulse

# Bound the padded int64 gather to 256 KiB; the boolean comparison is 32
# KiB.
_SUPPORT_CHUNK_SLOTS = 4096
_Receives = tuple[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]], ...]


def _indices(values: list[int] | npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    result = np.array(values, dtype=np.int64, copy=True)
    result.setflags(write=False)
    return result


def build_colour_routes(
    connectivity: list[tuple[int, ...]],
    colours: npt.ArrayLike,
    element_owners: npt.ArrayLike,
    vertex_maps: list[npt.NDArray[np.int64]],
) -> tuple[dict[int, tuple[tuple[int, npt.NDArray[np.int64], npt.NDArray[np.int64]], ...]], ...]:
    """Build root-only reciprocal routes from the admitted mesh identities.

    Each colour is proved vertex-disjoint. For every incident vertex its
    cell owner sends to all other hosts, independently of the physical DOF
    owner. The returned maps contain only local indices; global setup data
    can die.
    """
    colours, element_owners = np.asarray(colours), np.asarray(element_owners)
    maps = tuple(np.asarray(values) for values in vertex_maps)
    count, size = len(connectivity), len(maps)
    if (
        colours.shape != (count,)
        or element_owners.shape != (count,)
        or colours.dtype.kind not in "iu"
        or element_owners.dtype.kind not in "iu"
        or np.any(colours < 0)
        or np.any(element_owners < 0)
        or np.any(element_owners >= size)
    ):
        raise ValueError("invalid direct-colour element identities")
    if any(
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids[1:] <= ids[:-1])
        for ids in maps
    ):
        raise ValueError("direct-colour physical maps must be unique and sorted")
    vertices = max((int(ids[-1]) + 1 for ids in maps if len(ids)), default=0)
    hosts: list[list[int]] = [[] for _ in range(vertices)]
    for rank, ids in enumerate(maps):
        for vertex in ids:
            hosts[int(vertex)].append(rank)
    seen = np.full(vertices, -1, np.int64)
    routes: list[dict[int, dict[int, list[list[int]]]]] = [{} for _ in maps]
    for element in np.argsort(colours, kind="stable"):
        colour, source = int(colours[element]), int(element_owners[element])
        nodes = np.asarray(connectivity[element])
        if (
            nodes.ndim != 1
            or nodes.dtype.kind not in "iu"
            or np.any(nodes < 0)
            or np.any(nodes >= vertices)
            or len(np.unique(nodes)) != len(nodes)
        ):
            raise ValueError("invalid direct-colour cell support")
        if np.any(seen[nodes] == colour):
            raise ValueError("direct-colour cells share a vertex")
        seen[nodes] = colour
        own = np.searchsorted(maps[source], nodes)
        if np.any(own >= len(maps[source])) or np.any(maps[source][own] != nodes):
            raise ValueError("direct-colour cell owner lacks its physical support")
        for vertex, local in zip(nodes, own):
            for target in hosts[int(vertex)]:
                if target == source:
                    continue
                remote = int(np.searchsorted(maps[target], vertex))
                outgoing = routes[source].setdefault(colour, {}).setdefault(target, [[], []])
                incoming = routes[target].setdefault(colour, {}).setdefault(source, [[], []])
                outgoing[0].append(int(local))
                incoming[1].append(remote)
    return tuple(
        {
            colour: tuple(
                (peer, _indices(sends), _indices(receives))
                for peer, (sends, receives) in sorted(peers.items())
            )
            for colour, peers in table.items()
        }
        for table in routes
    )


def pack_colour_cells(
    reference: GlobalMeshData,
    elements: list[npt.NDArray[np.int64]],
    vertex_maps: list[npt.NDArray[np.int64]],
) -> tuple[npt.NDArray[np.int64], ...]:
    """Pack one immutable padded original-support table per rank."""
    from imppy.fem.topology import _CORNERS

    original = np.full((reference.cell_count, 8), -1, np.int64)
    for block in reference.cell_blocks:
        corners = np.asarray(_CORNERS[block.cell_type], dtype=np.int64)
        original[block.global_cell_ids, : len(corners)] = block.cells[:, corners]
    result = []
    for ids, vertices in zip(elements, vertex_maps):
        cells = original[np.asarray(ids, dtype=np.int64)]
        live = cells >= 0
        values = cells[live]
        local = np.searchsorted(vertices, values)
        if np.any(local >= len(vertices)) or np.any(vertices[local] != values):
            raise ValueError("direct-colour cell owner lacks its original support")
        cells[live] = local
        cells.setflags(write=False)
        result.append(cells)
    return tuple(result)


class ColourGroups(list):
    """Original local row groups with their globally agreed colours."""

    def __init__(self, groups: list[npt.NDArray[np.int64]], colours: npt.NDArray[np.int64]) -> None:
        super().__init__(groups)
        self.colours = tuple(int(value) for value in colours)


class ColourTransport:
    """Immutable topology and private payloads for one mechanical owner."""

    def __init__(
        self,
        exchange: PhysicalExchange,
        payload: dict[Any, Any],
        cell_vertices: npt.NDArray[np.int64],
        colours: npt.NDArray[np.int64],
    ) -> None:
        self.exchange = exchange
        self.colours = _indices(colours)
        if self.colours.shape != (len(cell_vertices),) or np.any(self.colours < 0):
            raise ValueError("direct-colour local element colours differ")
        if isinstance(cell_vertices, np.ndarray):
            cells = cell_vertices
            if (
                cells.ndim != 2
                or cells.shape[1] > 8
                or cells.dtype.kind not in "iu"
                or np.any(cells < -1)
                or np.any(cells >= len(exchange.vertex_ids))
                or np.any((cells[:, :-1] < 0) & (cells[:, 1:] >= 0))
            ):
                raise ValueError("unsupported direct-colour cell width")
            if cells.shape[1] == 8:
                self.cells = np.array(cells, dtype=np.int64, order="C", copy=True)
            else:
                self.cells = np.full((len(cells), 8), -1, np.int64)
                self.cells[:, : cells.shape[1]] = cells
        else:
            # Preserve the independent tuple-of-cells API used by callers.
            self.cells = np.full((len(cell_vertices), 8), -1, np.int64)
            for index, nodes in enumerate(cell_vertices):
                nodes = np.asarray(nodes)
                if (
                    nodes.ndim != 1
                    or nodes.dtype.kind not in "iu"
                    or len(nodes) > 8
                    or np.any(nodes < 0)
                    or np.any(nodes >= len(exchange.vertex_ids))
                ):
                    raise ValueError("unsupported direct-colour cell width")
                self.cells[index, : len(nodes)] = nodes
        self.cells.setflags(write=False)
        self.delta = np.empty(3 * len(exchange.vertex_ids))
        self.plans = {}
        for colour, peers in payload.items():
            sends, receives, posts = [], [], []
            for peer, source, target in peers:
                source, target = np.asarray(source), np.asarray(target)
                if (
                    not 0 <= peer < exchange.size
                    or peer == exchange.rank
                    or any(
                        values.ndim != 1
                        or values.dtype.kind not in "iu"
                        or np.any(values < 0)
                        or np.any(values >= len(exchange.vertex_ids))
                        for values in (source, target)
                    )
                ):
                    raise ValueError("invalid direct-colour peer route")
                source, target = _indices(source), _indices(target)
                if len(target):
                    buffer = np.empty((3, len(target)))
                    receives.append((target, buffer))
                    posts.append((True, peer, buffer))
                if len(source):
                    buffer = np.empty((3, len(source)))
                    sends.append((source, buffer))
                    posts.append((False, peer, buffer))
            received = (
                np.concatenate([rows for rows, _ in receives])
                if receives
                else np.empty(0, np.int64)
            )
            sent = np.concatenate([rows for rows, _ in sends]) if sends else np.empty(0, np.int64)
            if len(np.unique(received)) != len(received) or np.any(np.isin(received, sent)):
                raise ValueError("direct-colour vertex has conflicting sources")
            self.plans[colour] = (
                tuple(sends),
                tuple(receives),
                tuple(posts),
                _request_slots(len(posts)),
            )

    def for_rows(
        self,
        packed: tuple[
            npt.NDArray[np.int64],
            npt.NDArray[np.int64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ],
        row_elements: npt.ArrayLike,
        groups: ColourGroups,
        workspace: PreparedImpulse,
        native_type: type[PreparedImpulse],
        *,
        deferred: bool = False,
    ) -> ColourSweep | None:
        """Certify every current row/group before selecting this transport.

        The caller agrees optional availability in its existing workspace
        phase. Allocation pressure declines the accelerator before
        requests.
        """
        if (
            native_type is None
            or type(workspace) is not native_type
            or not isinstance(groups, ColourGroups)
            or len(groups) != len(groups.colours)
        ):
            return None
        try:
            offsets, vertices = packed[:2]
            owners = np.asarray(row_elements)
            if owners.ndim != 1:
                return None
            count = len(owners)
            if (
                owners.shape != (count,)
                or owners.dtype.kind not in "iu"
                or np.any(owners < 0)
                or np.any(owners >= len(self.cells))
                or offsets.shape != (count + 1,)
                or offsets.dtype.kind not in "iu"
                or vertices.ndim != 1
                or vertices.dtype.kind not in "iu"
                or np.any(vertices < 0)
                or offsets[0] != 0
                or offsets[-1] != len(vertices)
            ):
                return None
            # Compare before subtracting. A wrapped difference can
            # otherwise expand more slots than the packed support.
            if np.any(offsets[1:] < offsets[:-1]):
                return None
            slot_cells = np.repeat(owners, np.diff(offsets.astype(np.intp, copy=False)))
            for start in range(0, len(vertices), _SUPPORT_CHUNK_SLOTS):
                stop = start + _SUPPORT_CHUNK_SLOTS
                if np.any(
                    ~np.any(
                        vertices[start:stop, None] == self.cells[slot_cells[start:stop]], axis=1
                    )
                ):
                    return None
            del slot_cells
            row_colours = self.colours[owners]
            visited = np.zeros(count, np.int64)
            for colour, group in zip(groups.colours, groups):
                indices = np.asarray(group)
                if (
                    indices.ndim != 1
                    or indices.dtype.kind not in "iu"
                    or np.any(indices < 0)
                    or np.any(indices >= count)
                    or np.any(row_colours[indices] != colour)
                ):
                    return None
                np.add.at(visited, indices, 1)
            if np.any(visited != 1) or len(set(groups.colours)) != len(groups.colours):
                return None
            return ColourSweep(self, groups.colours, deferred=deferred)
        except MemoryError:
            return None


class ColourSweep:
    """A current-row certificate over a topology-owned exchange plan."""

    def __init__(
        self, transport: ColourTransport, colours: tuple[int, ...], *, deferred: bool = False
    ) -> None:
        self.transport, self.colours = transport, colours
        # Deferred completion (distortion.dc_colour_deferred_completion,
        # rank-uniform). A non-last colour holds its local completion
        # verdict; the NEXT colour's prepare, which runs inside the
        # caller's existing colour-update phase, raises it first. The last
        # colour of a sweep is followed by check/patch phases and keeps the
        # agreed finish.
        self.deferred = deferred is True
        self.pending: str | None = None

    def prepare(
        self, group_index: int, velocity: npt.NDArray[np.float64], before: npt.NDArray[np.float64]
    ) -> None:
        """Run local work only, inside the colour-update agreement."""
        if self.pending is not None:
            # A held completion refusal of the previous colour (deferred
            # mode): this body is inside the caller's colour-update phase,
            # so every rank fails at this one agreement and nothing is
            # packed or sent.
            message, self.pending = self.pending, None
            raise ValueError(message)
        owner = self.transport
        if owner.exchange.closed:
            raise ValueError("direct-colour exchange is closed")
        if (
            velocity.shape != owner.delta.shape
            or before.shape != owner.delta.shape
            or velocity.dtype != np.float64
            or before.dtype != np.float64
            or not velocity.flags.c_contiguous
            or not before.flags.c_contiguous
            or not velocity.flags.writeable
            or np.may_share_memory(velocity, owner.delta)
            or np.may_share_memory(before, owner.delta)
        ):
            raise ValueError("direct-colour physical vector layout differs")
        np.subtract(velocity, before, out=owner.delta)
        if not np.isfinite(owner.delta).all():
            raise ValueError("nonfinite direct-colour increment")
        table = owner.plans.get(self.colours[group_index])
        if table is not None:
            values = owner.delta.reshape(3, len(owner.exchange.vertex_ids))
            for rows, buffer in table[0]:
                np.take(values, rows, axis=1, out=buffer, mode="clip")

    def _exchange_increments(self, group_index: int) -> _Receives:
        """Exchange packed increments and return received rows."""
        owner = self.transport
        table = owner.plans.get(self.colours[group_index])
        if table is None:
            return ()
        _, receives, posts, requests = table
        PhysicalExchange._exchange_payload(owner.exchange, requests, posts, 4303)
        return receives

    def finish(
        self, group_index: int, velocity: npt.NDArray[np.float64], before: npt.NDArray[np.float64]
    ) -> None:
        """Run one direct halo, completion agreement, then the addition."""
        if self.deferred and group_index != len(self.colours) - 1:
            return self.finish_deferred(group_index, velocity, before)
        from imppy.mpi import distributed as ds

        owner = self.transport
        receives = self._exchange_increments(group_index)
        # A unique source replaces SUM; keep the completion failure
        # boundary. Its arrays remain private until every rank admits the
        # received data. With distortion.dc_colour_deferred_completion, a
        # NON-LAST colour uses finish_deferred instead: its arrays are
        # private only until the next agreement (the next 'DC colour
        # update' or 'DC recovery colour update' phase), which fails every
        # rank and restores v* on any held refusal.
        with ds.collective_phase(owner.exchange.comm, "DC direct-colour completion"):
            self._complete_increment(receives, before)
        np.copyto(velocity, owner.delta)

    def _complete_increment(self, receives: _Receives, before: npt.NDArray[np.float64]) -> None:
        """Admit private received increments and recomposition.

        The caller owns either the immediate agreement or the held refusal.
        Source ranks retain the same subtraction-then-addition arithmetic.
        """
        owner = self.transport
        values = owner.delta.reshape(3, len(owner.exchange.vertex_ids))
        for rows, buffer in receives:
            if not np.isfinite(buffer).all():
                raise ValueError("nonfinite direct-colour received increment")
            values[:, rows] = buffer
        np.add(before, owner.delta, out=owner.delta)
        if not np.isfinite(owner.delta).all():
            raise ValueError("nonfinite direct-colour completed velocity")

    def finish_deferred(
        self, group_index: int, velocity: npt.NDArray[np.float64], before: npt.NDArray[np.float64]
    ) -> None:
        """Run finish's halo and arithmetic without its own agreement.

        Configured by distortion.dc_colour_deferred_completion and selected
        by finish for every colour but the last of a sweep. The local
        completion verdict is HELD: a refusing rank leaves velocity
        untouched (exactly as finish does) and the next colour's prepare
        raises it inside the caller's colour-update phase, before anything
        is packed or sent. Every rank therefore still fails at one
        agreement, in the same order; on success the published values are
        bitwise those of finish.
        """
        owner = self.transport
        receives = self._exchange_increments(group_index)
        if self.pending is not None:
            # Unreachable by construction (each held refusal is raised by
            # the next prepare). Keep it and publish nothing; the peers'
            # matching halo above has completed, so no rank can block.
            return
        try:
            self._complete_increment(receives, before)
        except Exception as exc:
            # The same local refusals as finish's completion phase body.
            self.pending = f"DC direct-colour completion: {type(exc).__name__}: {exc}"
            return
        np.copyto(velocity, owner.delta)
