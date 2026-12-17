"""Physical-node MPI services for mechanics and contact owners.

Element partials are summed once and completed owner values are published
by insertion. Import broadcasts the reference for setup. The finished mesh
retains the full reference on rank zero, and subsequent numerical payloads
use the cached sparse routes.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from numbers import Integral
from types import FunctionType
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import ArrayVector

if TYPE_CHECKING:
    from imppy.config import Config
    from imppy.contact.distributed.solver import ContactPartition
    from imppy.fem.colour_transport import ColourGroups, ColourSweep, ColourTransport
    from imppy.fem.partition import MeshPartition
    from imppy.geometry.mesh import GmshMesh
    from imppy.regncontrol.distributed import DistributedRegnControl
    from imppy.regncontrol.kernels import PreparedImpulse


class PhysicalVector(ArrayVector):
    """An array vector keeping its physical mesh and publication state."""

    __slots__ = ("_status", "components", "mesh")

    def __init__(
        self, values: npt.NDArray[np.float64], mesh: GmshMesh, *, components: int = 3
    ) -> None:
        super().__init__(values)
        if isinstance(components, bool) or int(components) != components or components < 1:
            raise ValueError("vector component count must be a positive integer")
        if len(self._array) != int(components) * len(mesh.vertex_ids):
            raise ValueError("vector storage does not match its physical mesh")
        self.mesh, self.components = mesh, int(components)
        self._status = "CUMULATED" if mesh.comm.size > 1 else "NOT_PARALLEL"

    def CreateVector(self) -> PhysicalVector:
        return type(self)(np.zeros_like(self._array), self.mesh, components=self.components)

    def GetParallelStatus(self) -> str:
        return self._status

    def SetParallelStatus(self, status: str) -> None:
        status = str(status).rsplit(".", 1)[-1]
        if status not in ("CUMULATED", "DISTRIBUTED", "NOT_PARALLEL"):
            raise ValueError("unknown physical vector parallel status")
        if self.mesh.comm.size > 1 and status == "NOT_PARALLEL":
            raise ValueError("a distributed physical vector cannot drop ownership metadata")
        self._status = status

    def _imppy_mark_cumulated(self) -> PhysicalVector:
        self._status = "CUMULATED" if self.mesh.comm.size > 1 else "NOT_PARALLEL"
        return self

    def _imppy_cumulate(self) -> PhysicalVector:
        if self._status == "DISTRIBUTED":
            self.mesh.sum(self._array, components=self.components, forward=True)
            self._imppy_mark_cumulated()
        return self

    def _imppy_sum_partials(self) -> PhysicalVector:
        self.mesh.sum(self._array, components=self.components, forward=True)
        return self._imppy_mark_cumulated()

    def _imppy_publish_owned(self) -> PhysicalVector:
        self.mesh.forward(self._array, components=self.components)
        return self._imppy_mark_cumulated()

    def _imppy_owner_publication(
        self, history: PhysicalVector, stiffness: PhysicalVector
    ) -> OwnerPublication:
        return OwnerPublication((self, history, stiffness))

    def _imppy_inner_product(self, other: PhysicalVector) -> float:
        """Return the owned local product; ds batches the global SUM."""
        if (
            not isinstance(other, PhysicalVector)
            or other.mesh is not self.mesh
            or other.components != self.components
            or self._status == "DISTRIBUTED"
            or other._status == "DISTRIBUTED"
        ):
            raise ValueError("physical inner product requires matching completed mesh vectors")
        mask = np.tile(self.mesh.owned_mask, self.components)
        return float(np.dot(self._array[mask], other._array[mask]))


class OwnerPublication:
    """One sparse owner publication for forces and row bounds."""

    _imppy_array_publication = True

    def __init__(self, vectors: tuple[PhysicalVector, ...]) -> None:
        self.vectors = tuple(vectors)
        first = self.vectors[0]
        if any(
            not isinstance(v, PhysicalVector)
            or v.mesh is not first.mesh
            or v.components != first.components
            for v in self.vectors
        ):
            raise ValueError("owner publication requires the same physical vector layout")
        self.mesh, self.width = first.mesh, first.components
        self.buffer = np.empty((self.width * len(vectors), len(self.mesh.vertex_ids)))

    def publish(self) -> None:
        n = len(self.mesh.vertex_ids)
        for i, vector in enumerate(self.vectors):
            self.buffer[i * self.width : (i + 1) * self.width] = vector.NumPy().reshape(
                self.width, n
            )
        self.mesh.forward(self.buffer, components=self.buffer.shape[0])
        for i, vector in enumerate(self.vectors):
            vector.NumPy()[:] = self.buffer[i * self.width : (i + 1) * self.width].ravel()
            vector._imppy_mark_cumulated()


class ParallelExecution:
    """Sparse assembly, field publication and owner reductions."""

    def __init__(self, mesh: GmshMesh) -> None:
        self.mesh, self.comm = mesh, mesh.comm
        self.partition: MeshPartition | None
        self.contact_payload: ContactPartition | None
        self.partition = self.contact_payload = None
        self.colour_payload: tuple[Any, npt.NDArray[np.int64], npt.NDArray[np.int64]] | None = None
        # The configured completion policy is rank-uniform.
        self.colour_deferred = False

    def vector(
        self, values: npt.NDArray[np.float64] | None = None, *, components: int = 3
    ) -> PhysicalVector:
        if values is None:
            values = np.zeros(components * len(self.mesh.vertex_ids))
        return PhysicalVector(values, self.mesh, components=components)

    def publish(
        self, values: npt.NDArray[np.float64], *, components: int = 3
    ) -> npt.NDArray[np.float64]:
        return self.mesh.forward(values, components=components)

    def prepare_pair_publication(
        self,
        first: npt.NDArray[np.float64],
        second: npt.NDArray[np.float64],
        *,
        components: int | Integral = 3,
    ) -> Callable[..., Any]:
        """Local setup for repeated joint owner INSERT of two live arrays.

        The caller collectively admits setup allocation. Runtime
        publication validates both fields together before posting any
        sparse requests.
        """
        if isinstance(components, bool) or not isinstance(components, Integral) or components < 1:
            raise ValueError("component count must be a positive integer")
        exchange = self.mesh.exchange
        if exchange.closed:
            raise ValueError("physical exchange refused: exchange is closed")
        if exchange.comm is not None:
            exchange._workspace(2 * int(components))
        return partial(exchange.forward_pair, first, second, components=int(components))

    def global_sum(self, value: float) -> float:
        from mpi4py import MPI

        return self.comm.allreduce(value, op=MPI.SUM) if self.comm.size > 1 else value

    def global_min(self, value: float) -> float:
        from mpi4py import MPI

        return self.comm.allreduce(value, op=MPI.MIN) if self.comm.size > 1 else value

    def global_max(self, value: float) -> float:
        from mpi4py import MPI

        return self.comm.allreduce(value, op=MPI.MAX) if self.comm.size > 1 else value

    def owned_dot(
        self, a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], *, components: int = 3
    ) -> float:
        a, b = (
            np.asarray(value).reshape(components, len(self.mesh.vertex_ids)) for value in (a, b)
        )
        mask = self.mesh.owned_mask
        return float(self.global_sum(float(np.sum(a[:, mask] * b[:, mask]))))

    def mechanics(
        self,
        vector: PhysicalVector,
        owned: npt.NDArray[np.bool_],
        colours: npt.NDArray[np.int64] | None = None,
        *,
        coarse_identity: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], int] | None = None,
    ) -> DistributedRegnControl:
        """Return a regncontrol with only the FEM MPI reducer replaced."""
        from imppy.regncontrol.distributed import DistributedRegnControl

        physical_mesh, colour_payload = self.mesh, self.colour_payload
        colour_deferred = self.colour_deferred is True
        cell_batches = physical_mesh.batches if colour_payload is not None else None

        class PhysicalRegnControl(DistributedRegnControl):
            _colour_transport: ColourTransport | None

            def groups(
                self, row_elements: npt.ArrayLike
            ) -> ColourGroups | list[npt.NDArray[np.int64]]:
                if colour_payload is None:
                    return super().groups(row_elements)
                from imppy.fem.colour_transport import ColourGroups

                colours = self.colours[np.asarray(row_elements, dtype=np.int64)]
                active: npt.NDArray[np.float64] | npt.NDArray[np.intp] = np.zeros(self.n_colours)
                active[colours] = 1
                active = np.flatnonzero(self.maximum(active))
                groups = [np.flatnonzero(colours == value) for value in active]
                try:
                    return ColourGroups(groups, active)
                except MemoryError:
                    # Shared workspace agreement selects the standard
                    # colour transport on every rank.
                    return groups

            def prepare_colour_transport(
                self,
                packed: tuple[
                    npt.NDArray[np.int64],
                    npt.NDArray[np.int64],
                    npt.NDArray[np.float64],
                    npt.NDArray[np.float64],
                    npt.NDArray[np.float64],
                ],
                row_elements: npt.NDArray[np.int64],
                groups: ColourGroups,
                workspace: PreparedImpulse,
                factory: Callable[..., Any],
            ) -> ColourSweep | None:
                # Self identity prevents functools.wraps/custom factories
                # from inheriting a capability while preparing a different
                # operator.
                if (
                    colour_payload is None
                    or type(factory) is not FunctionType
                    or physical_mesh.batches is not cell_batches
                ):
                    return None
                receipt = getattr(factory, "_disjoint_colour", None)
                if (
                    not isinstance(receipt, tuple)
                    or len(receipt) != 2
                    or receipt[0] is not factory
                    or type(workspace) is not receipt[1]
                ):
                    return None
                routes, expected_colours, original_cells = colour_payload
                if not np.array_equal(self.colours, expected_colours):
                    return None
                from imppy.fem.colour_transport import ColourTransport

                try:
                    transport = getattr(self, "_colour_transport", None)
                    if transport is None:
                        transport = ColourTransport(
                            physical_mesh.exchange, routes, original_cells, expected_colours
                        )
                        self._colour_transport = transport
                    return transport.for_rows(
                        packed,
                        row_elements,
                        groups,
                        workspace,
                        receipt[1],
                        deferred=colour_deferred,
                    )
                except MemoryError:
                    return None  # Optional scratch pressure retains the original transport.

            def fork(self) -> Self:
                private = super().fork()
                # Keep this operation collective-free. Optional payloads
                # are allocated under the next solve's existing workspace
                # agreement.
                private._colour_transport = None
                return private

            def mixed(
                self, sums: npt.ArrayLike, maxima: npt.ArrayLike
            ) -> tuple[npt.NDArray[np.float64], ...]:
                if self.comm.size == 1:
                    return np.asarray(sums, dtype=float).copy(), np.asarray(
                        maxima, dtype=float
                    ).copy()
                return super().mixed(sums, maxima)

        if colours is None:
            if self.partition is None:
                raise ValueError("mechanical colours need prepared mesh partitions")
            colours = self.partition.element_colours
        return PhysicalRegnControl(
            self.comm,
            vector,
            owned,
            colours,
            coarse_identity=coarse_identity,
        )

    def prepare_partitions(
        self, cfg: Config, *, contact: bool = True, colour_elements: bool = False
    ) -> tuple[MeshPartition, ContactPartition | None]:
        """Build partitions from exact tagged Gmsh identities."""
        from imppy.fem.partition import MeshOwnership, MeshPartition, MeshReference
        from imppy.fem.topology import BOUNDARY, VOLUME, TopologyView

        mesh, comm = self.mesh, self.comm
        self.colour_deferred = (
            getattr(getattr(cfg, "distortion", None), "dc_colour_deferred_completion", False)
            is True
        )
        local = (mesh.vertex_ids, mesh.owner_ranks, mesh.owned_mask, mesh.element_ids)
        records = comm.gather(local, root=0)
        payloads, error = None, None
        if comm.rank == 0:
            try:
                reference = mesh.reference
                if reference is None:
                    raise ValueError("the root needs the global mesh reference")
                if records is None or len(records) != comm.size:
                    raise ValueError("the root needs one mesh ownership record per rank")
                view = TopologyView(reference, cfg.body_by_material)
                owners = np.full(mesh.global_vertices, -1, dtype=np.int64)
                element_owners = np.full(mesh.global_cell_count, -1, dtype=np.int64)
                maps, elements = [], []
                for rank, (ids, hosts, owned, eids) in enumerate(records):
                    ids, eids = np.asarray(ids), np.asarray(eids)
                    if (
                        np.any(owners[ids[owned]] >= 0)
                        or np.any(element_owners[eids] >= 0)
                        or np.any(np.asarray(hosts)[owned] != rank)
                    ):
                        raise ValueError("physical mesh has duplicate or inconsistent owners")
                    owners[ids[owned]], element_owners[eids] = rank, rank
                    maps.append(ids)
                    elements.append(eids)
                if np.any(owners < 0) or np.any(element_owners < 0):
                    raise ValueError("physical mesh has missing vertex or cell owners")
                colours = np.zeros(mesh.global_cell_count, dtype=np.int64)
                if colour_elements:
                    from imppy.regncontrol.distributed import element_colours

                    colours = element_colours(
                        [tuple(v.nr for v in e.vertices) for e in view.Elements(VOLUME)], view.nv
                    )
                ownership = MeshOwnership(
                    reference.coordinates, maps, elements, owners, element_owners
                )
                partitions = [
                    MeshPartition(
                        MeshReference.from_coordinates(reference.coordinates[ids]),
                        ids,
                        owners[ids],
                        records[r][2],
                        elements[r],
                        colours[elements[r]],
                        mesh.global_vertices,
                    )
                    for r, ids in enumerate(maps)
                ]
                extras: list[ContactPartition] | list[None]
                if contact and comm.size > 1:
                    from imppy.contact.distributed.solver import build_contact_partitions

                    extras = build_contact_partitions(
                        cfg,
                        view,
                        ownership,
                        partitions,
                        h_min=view.h_min,
                        boundary_region=BOUNDARY,
                        volume_region=VOLUME,
                    )
                else:
                    extras = [None] * comm.size
                colour_payloads: (
                    list[None] | list[tuple[Any, npt.NDArray[np.int64], npt.NDArray[np.int64]]]
                ) = [None] * comm.size
                if (
                    colour_elements
                    and comm.size > 1
                    and getattr(getattr(cfg, "kernels", None), "use_cpp", False)
                    and getattr(getattr(cfg, "distortion", None), "enable_dc_impulse", False)
                ):
                    from imppy.fem.colour_transport import (
                        _indices,
                        build_colour_routes,
                        pack_colour_cells,
                    )

                    try:
                        connectivity = [
                            tuple(v.nr for v in e.vertices) for e in view.Elements(VOLUME)
                        ]
                        routes = build_colour_routes(connectivity, colours, element_owners, maps)
                        # Independent immutable setup authority: mechanics
                        # may be given custom colours or its public array
                        # mutated.
                        original_cells = pack_colour_cells(reference, elements, maps)
                        colour_payloads = [
                            (routes[rank], _indices(colours[elements[rank]]), original_cells[rank])
                            for rank in range(comm.size)
                        ]
                    except MemoryError:
                        pass  # Optional routing cannot make an admitted mesh fail.
                payloads = list(zip(partitions, extras, colour_payloads))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError("Gmsh contact partition setup refused: " + error)
        # Separate objects avoid concatenated MPI-3 byte-displacement
        # limits.
        from mpi4py.util import pkl5

        self.partition, self.contact_payload, self.colour_payload = pkl5.Intracomm(comm).scatter(
            payloads, root=0
        )
        if self.colour_payload is not None:
            self.colour_payload[1].setflags(write=False)
            self.colour_payload[2].setflags(write=False)
        return self.partition, self.contact_payload
