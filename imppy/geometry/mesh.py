"""Gmsh-tagged linear volume meshes with one physical CG1 nodal space.

DOLFINx 0.10 has no complete mixed-cell Gmsh/tag import. This adapter
imports the cell types explicitly, builds a public DOLFINx mesh and scalar
CG1 space for each type, and identifies shared physical vertices by Gmsh
node identity. The per-type spaces are coefficient views of one physical
unknown, not a DG interface. Volume integrals sum their disjoint owned-cell
contributions.
"""

from __future__ import annotations

import importlib
import pickle
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import PhysicalExchange

if TYPE_CHECKING:
    import gmsh
    from dolfinx.fem.function import FunctionSpace
    from dolfinx.graph import AdjacencyList
    from dolfinx.mesh import Mesh
    from mpi4py.MPI import Comm, Intracomm

    from imppy.config import Config

_VOLUME_TYPES = {4: ("tetrahedron", 4), 5: ("hexahedron", 8), 6: ("prism", 6)}
_BOUNDARY_TYPES = {
    15: ("point", 1),
    1: ("interval", 2),
    2: ("triangle", 3),
    3: ("quadrilateral", 4),
}
_REFERENCE_LIMIT = 256 * 1024 * 1024


def _readonly(
    values: npt.ArrayLike, dtype: npt.DTypeLike, *, shape: tuple[int, ...] | None = None
) -> npt.NDArray[Any]:
    result = np.array(values, dtype=dtype, order="C", copy=True)
    if shape is not None:
        result = result.reshape(shape)
    result.flags.writeable = False
    return result


def _agree(comm: Intracomm, error: str | None) -> None:
    errors = comm.allgather(error)
    if any(errors):
        raise RuntimeError("Gmsh/DOLFINx mesh refused: " + "; ".join(str(e) for e in errors if e))


@dataclass(frozen=True, slots=True)
class CellTable:
    cell_type: str
    cells: np.ndarray
    global_cell_ids: np.ndarray
    cell_tags: np.ndarray
    material_tags: np.ndarray
    instance_ids: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class BoundaryTable:
    dimension: int
    cell_type: str
    cells: np.ndarray
    element_tags: np.ndarray
    physical_tag: int
    name: str


@dataclass(frozen=True, slots=True)
class GlobalMeshData:
    coordinates: np.ndarray
    node_tags: np.ndarray
    cell_blocks: tuple[CellTable, ...]
    boundary_blocks: tuple[BoundaryTable, ...]
    physical_groups: dict

    @property
    def cell_count(self) -> int:
        return sum(len(block.cells) for block in self.cell_blocks)


@dataclass(frozen=True, slots=True)
class Submesh:
    mesh: Mesh
    space: FunctionSpace
    dof_to_physical: np.ndarray


def _element_rows(
    tags: npt.ArrayLike, nodes: npt.ArrayLike, width: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    ids = np.asarray(tags, dtype=np.int64)
    cells = np.asarray(nodes, dtype=np.int64).reshape(-1, width)
    if ids.shape != (len(cells),) or np.any(ids <= 0):
        raise ValueError("invalid Gmsh element-tag inventory")
    return ids, cells


def extract_gmsh(model: type[gmsh.model]) -> GlobalMeshData:
    """Read every tagged HEX8/WEDGE6/TET4, with non-contiguous IDs.

    Volume entities require exactly one named material physical group.
    Boundary entities may occur in several groups; their Gmsh vertex loop
    is retained for contact/support selection. Unused geometric control
    nodes are excluded from the physical nodal field.
    """
    from dolfinx.io.gmsh import cell_perm_array
    from dolfinx.mesh import CellType

    raw_node_tags, flat_coordinates, _ = model.mesh.getNodes()
    raw_node_tags = np.asarray(raw_node_tags, dtype=np.int64)
    raw_coordinates = np.asarray(flat_coordinates, dtype=np.float64).reshape(-1, 3)
    if (
        len(raw_node_tags) != len(raw_coordinates)
        or len(np.unique(raw_node_tags)) != len(raw_node_tags)
        or np.any(raw_node_tags <= 0)
        or not np.all(np.isfinite(raw_coordinates))
    ):
        raise ValueError("invalid Gmsh node inventory")
    order = np.argsort(raw_node_tags)
    raw_node_tags, raw_coordinates = raw_node_tags[order], raw_coordinates[order]

    physical = {}
    names: dict[str, tuple[int, int]] = {}
    for dimension, tag in model.getPhysicalGroups():
        dimension, tag = int(dimension), int(tag)
        name = str(model.getPhysicalName(dimension, tag))
        if not name:
            if dimension == 3:
                raise ValueError("volume material physical groups must have names")
            name = f"physical_{dimension}_{tag}"
        if name in names and names[name] != (dimension, tag):
            raise ValueError(f"physical name {name!r} is ambiguous")
        names[name] = (dimension, tag)
        physical[(dimension, tag)] = name

    volume: dict[
        str,
        list[
            tuple[
                npt.NDArray[np.int64],
                npt.NDArray[np.int64],
                npt.NDArray[np.int32],
                npt.NDArray[np.int32],
            ]
        ],
    ] = {}
    instances: list[int] | npt.NDArray[np.int32]
    groups: tuple[int, ...] | dict[str, list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]]]
    all_cell_tags = []
    for _, entity in model.getEntities(3):
        groups = tuple(int(tag) for tag in model.getPhysicalGroupsForEntity(3, entity))
        instance_groups = [
            (tag, re.fullmatch(r"projectile_instance_(\d+)", physical.get((3, tag), "")))
            for tag in groups
        ]
        instances = [int(match.group(1)) for _, match in instance_groups if match is not None]
        if len(instances) > 1:
            raise ValueError(f"volume entity {entity} has ambiguous projectile instance identity")
        material = tuple(tag for tag, match in instance_groups if match is None)
        if len(material) != 1 or (3, material[0]) not in physical:
            raise ValueError(f"volume entity {entity} needs exactly one named material group")
        instance = instances[0] if instances else -1
        if instance > np.iinfo(np.int32).max:
            raise ValueError("projectile instance identity exceeds its int32 wire representation")
        if instance >= 0 and physical[(3, material[0])] != "bullet":
            raise ValueError("a projectile instance group must contain only bullet material")
        kinds, element_tags, node_lists = model.mesh.getElements(3, entity)
        for gmsh_kind, tags, nodes in zip(kinds, element_tags, node_lists, strict=True):
            gmsh_kind = int(gmsh_kind)
            if gmsh_kind not in _VOLUME_TYPES:
                raise ValueError(
                    f"unsupported Gmsh volume type {gmsh_kind}; need linear hex/wedge/tet"
                )
            kind, width = _VOLUME_TYPES[gmsh_kind]
            tags, cells = _element_rows(tags, nodes, width)
            permutation = np.asarray(
                cell_perm_array(getattr(CellType, kind), width), dtype=np.int64
            )
            if sorted(permutation.tolist()) != list(range(width)):
                raise RuntimeError("invalid public Gmsh-to-Basix permutation")
            volume.setdefault(kind, []).append(
                (
                    tags,
                    cells[:, permutation],
                    np.full(len(tags), material[0], dtype=np.int32),
                    np.full(len(tags), instance, dtype=np.int32),
                )
            )
            all_cell_tags.extend(tags.tolist())
    if not all_cell_tags or len(set(all_cell_tags)) != len(all_cell_tags):
        raise ValueError("volume cells must be present and tagged uniquely")
    sorted_cell_tags = np.sort(np.asarray(all_cell_tags, dtype=np.int64))
    used_tags = np.unique(
        np.concatenate([cells.ravel() for rows in volume.values() for _, cells, _, _ in rows])
    )
    node_rows = np.searchsorted(raw_node_tags, used_tags)
    if np.any(node_rows >= len(raw_node_tags)) or not np.array_equal(
        raw_node_tags[node_rows], used_tags
    ):
        raise ValueError("volume connectivity references a missing Gmsh node")
    coordinates = raw_coordinates[node_rows]

    def local_nodes(tags: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        rows = np.searchsorted(used_tags, tags)
        if np.any(rows >= len(used_tags)) or not np.array_equal(used_tags[rows], tags):
            raise ValueError("tagged boundary is not attached to the volume mesh")
        return rows

    blocks: list[CellTable] = []
    for kind in ("hexahedron", "prism", "tetrahedron"):
        if kind not in volume:
            continue
        rows: (
            list[
                tuple[
                    npt.NDArray[np.int64],
                    npt.NDArray[np.int64],
                    npt.NDArray[np.int32],
                    npt.NDArray[np.int32],
                ]
            ]
            | list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]]
        )
        rows = volume[kind]
        tags = np.concatenate([row[0] for row in rows])
        cells = np.concatenate([row[1] for row in rows])
        materials = np.concatenate([row[2] for row in rows])
        instances = np.concatenate([row[3] for row in rows])
        permutation = np.argsort(tags)
        tags, cells, materials, instances = (
            tags[permutation],
            cells[permutation],
            materials[permutation],
            instances[permutation],
        )
        blocks.append(
            CellTable(
                kind,
                _readonly(local_nodes(cells), np.int64),
                _readonly(np.searchsorted(sorted_cell_tags, tags), np.int64),
                _readonly(tags, np.int64),
                _readonly(materials, np.int32),
                _readonly(instances, np.int32),
            )
        )

    boundaries = []
    for (dimension, tag), name in sorted(physical.items()):
        if dimension == 3:
            continue
        groups = {}
        for entity in model.getEntitiesForPhysicalGroup(dimension, tag):
            kinds, element_tags, node_lists = model.mesh.getElements(dimension, int(entity))
            for gmsh_kind, tags, nodes in zip(kinds, element_tags, node_lists, strict=True):
                gmsh_kind = int(gmsh_kind)
                if gmsh_kind not in _BOUNDARY_TYPES:
                    raise ValueError(f"unsupported higher-order boundary type {gmsh_kind}")
                kind, width = _BOUNDARY_TYPES[gmsh_kind]
                groups.setdefault(kind, []).append(_element_rows(tags, nodes, width))
        for kind, rows in sorted(groups.items()):
            tags = np.concatenate([row[0] for row in rows])
            cells = np.concatenate([row[1] for row in rows])
            permutation = np.argsort(tags)
            if len(np.unique(tags)) != len(tags):
                raise ValueError("a boundary group contains a duplicate element")
            boundaries.append(
                BoundaryTable(
                    dimension,
                    kind,
                    _readonly(local_nodes(cells[permutation]), np.int64),
                    _readonly(tags[permutation], np.int64),
                    tag,
                    name,
                )
            )
    return GlobalMeshData(
        _readonly(coordinates, np.float64),
        _readonly(used_tags, np.int64),
        tuple(blocks),
        tuple(boundaries),
        names,
    )


class GmshMesh:
    """Expose per-type DOLFINx spaces through one physical-node layout.

    Under MPI, rank zero coordinates the import and owns no volume cells or
    physical nodes. Worker ranks retain their local and ghost views.
    """

    def __init__(
        self, reference: GlobalMeshData, comm: Intracomm, *, cfg: Config | None = None
    ) -> None:
        import basix.ufl
        import ufl
        from dolfinx import fem, graph
        from dolfinx import mesh as dmesh

        self.comm, self.rank, self.size = comm, comm.rank, comm.size
        self.closed = False
        error = None
        try:
            if reference.cell_count < (self.size - 1 if self.size > 1 else 1):
                raise ValueError("need at least one volume cell per worker")
            if reference.coordinates.ndim != 2 or reference.coordinates.shape[1] != 3:
                raise ValueError("reference coordinates must have shape (nodes,3)")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        _agree(comm, error)
        self.global_vertices = len(reference.coordinates)
        self.global_cell_count = reference.cell_count
        self.physical_groups = dict(reference.physical_groups)
        self.reference = reference if self.rank == 0 else None
        assignment, partition_info, error = None, None, None
        if self.rank == 0:
            try:
                from imppy.fem.partition import partition_reference

                plan = partition_reference(reference, self.size - 1 if self.size > 1 else 1, cfg)
                assignment = plan.owners + (1 if self.size > 1 else 0)
                partition_info = dict(
                    method=plan.method,
                    edges=plan.edge_policy,
                    loads=plan.loads.tolist(),
                    workers=len(plan.loads),
                    coordinator_empty=self.size > 1,
                )
                if plan.class_report is not None:
                    partition_info["classes"] = plan.class_report
                if self.size > 1:
                    print(
                        f"[Gmsh partition] {partition_info['method']}; {self.size - 1} workers; "
                        f"cost loads={partition_info['loads']}; edges={partition_info['edges']}"
                    )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error, assignment, self.partition_info = comm.bcast(
            (error, assignment, partition_info), root=0
        )
        if error:
            raise RuntimeError("Gmsh graph partition refused: " + error)
        self.submeshes = {}
        local_blocks = []
        raw_spaces = {}
        all_local_vertices = []
        physical_owners = np.full(self.global_vertices, self.size, dtype=np.int32)
        for block in reference.cell_blocks:
            owners = np.asarray(assignment[block.global_cell_ids], dtype=np.int32)
            for row, owner in zip(block.cells, owners):
                np.minimum.at(physical_owners, row, owner)

            def partitioner(
                callback_comm: Comm,
                partitions: int,
                local_graph: AdjacencyList[np.int64],
                node_weights: npt.NDArray[np.int32] | None = None,
                edge_weights: npt.NDArray[np.int32] | None = None,
                ghosting: bool = False,
                *,
                _owners: npt.NDArray[np.int32] = owners,
            ) -> AdjacencyList[np.int32]:
                if partitions != self.size:
                    raise ValueError("cell partitioner communicator differs")
                # DOLFINx 0.12 calls a graph partitioner with the dual
                # graph of the input cells (one node per cell, in input
                # order), optional weights and the ghosting flag. This
                # one-owner layout supplies no weights and never ghosts.
                # DOLFINx unwraps the returned Python adjacency list
                # itself.
                if ghosting or node_weights is not None:
                    raise ValueError("cell partitioner received an unexpected request")
                nlocal = int(local_graph.num_nodes)
                if callback_comm.rank == 0:
                    if nlocal != len(_owners):
                        raise ValueError("root cell graph differs from supplied connectivity")
                    destinations = _owners
                else:
                    if nlocal:
                        raise ValueError("only the root may supply source cells")
                    destinations = np.empty(0, dtype=np.int32)
                return graph.adjacencylist(np.asarray(destinations, dtype=np.int32).reshape(-1, 1))

            coordinate_element = basix.ufl.element(
                "Lagrange",
                block.cell_type,
                1,
                lagrange_variant=basix.LagrangeVariant.equispaced,
                shape=(3,),
                dtype=np.float64,
            )
            cells = (
                block.cells
                if self.rank == 0
                else np.empty((0, block.cells.shape[1]), dtype=np.int64)
            )
            x = reference.coordinates if self.rank == 0 else np.empty((0, 3), dtype=np.float64)
            native = dmesh.create_mesh(comm, cells, ufl.Mesh(coordinate_element), x, partitioner)
            scalar_element = basix.ufl.element(
                "Lagrange",
                block.cell_type,
                1,
                lagrange_variant=basix.LagrangeVariant.equispaced,
                dtype=np.float64,
            )
            space = fem.functionspace(native, scalar_element)
            index_map = native.topology.index_map(3)
            original = np.asarray(native.topology.original_cell_index, dtype=np.int64)
            count = index_map.size_local
            error = None
            try:
                if index_map.num_ghosts != 0 or len(original) != count:
                    raise ValueError("one-owner cell partition must not add ghost cells")
                if np.any(original < 0) or np.any(original >= len(block.cells)):
                    raise ValueError("DOLFINx lost original cell identities")
                if np.any(owners[original] != self.rank):
                    raise ValueError("DOLFINx changed the declared physical cell owner")
                geometric_nodes = np.asarray(native.geometry.input_global_indices, dtype=np.int64)
                if not np.array_equal(
                    native.geometry.x[:, :3], reference.coordinates[geometric_nodes]
                ):
                    raise ValueError("DOLFINx changed tagged input geometry coordinates")
                geometry_dofs = np.asarray(native.geometry.dofmaps[0], dtype=np.int64)
                mapped_cells = geometric_nodes[geometry_dofs[:count]]
                if mapped_cells.shape != block.cells[original].shape or not np.array_equal(
                    np.sort(mapped_cells, axis=1), np.sort(block.cells[original], axis=1)
                ):
                    raise ValueError("DOLFINx cell connectivity no longer matches the tagged input")
                scalar_map = space.dofmap.index_map
                # Both spaces use the same linear nodal Basix element.
                # Prove their vertex layout combinatorially; recomputing
                # tabulate_dof_coordinates pushes a rounded nodal basis
                # through the geometry and need not reproduce input bits.
                vertex_dofs = [[i] for i in range(block.cells.shape[1])]
                if (
                    scalar_element.basix_element.entity_dofs[0] != vertex_dofs
                    or coordinate_element.basix_element.entity_dofs[0] != vertex_dofs
                ):
                    raise ValueError(
                        "linear Basix elements do not use the declared vertex DOF order"
                    )
                dof_ids = np.full(scalar_map.size_local + scalar_map.num_ghosts, -1, dtype=np.int64)
                for cell in range(count):
                    dofs = np.asarray(space.dofmap.cell_dofs(cell), dtype=np.int64)
                    ids = mapped_cells[cell]
                    if len(dofs) != len(ids):
                        raise ValueError("CG1 and linear geometry vertex layouts differ")
                    previous = dof_ids[dofs]
                    if np.any((previous >= 0) & (previous != ids)):
                        raise ValueError("a scalar CG1 DOF aliases distinct physical vertices")
                    dof_ids[dofs] = ids
                if np.any(dof_ids < 0):
                    raise ValueError("some scalar CG1 DOFs have no physical vertex")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            _agree(comm, error)
            local_order = np.argsort(block.global_cell_ids[original])
            local_blocks.append(
                CellTable(
                    block.cell_type,
                    mapped_cells[local_order],
                    block.global_cell_ids[original][local_order],
                    block.cell_tags[original][local_order],
                    block.material_tags[original][local_order],
                    None
                    if block.instance_ids is None
                    else block.instance_ids[original][local_order],
                )
            )
            all_local_vertices.append(dof_ids)
            raw_spaces[block.cell_type] = (native, space, dof_ids)

        local_vertices = (
            np.unique(np.concatenate(all_local_vertices))
            if all_local_vertices
            else np.empty(0, dtype=np.int64)
        )
        if np.any(physical_owners >= self.size):
            raise ValueError("an imported physical vertex has no incident volume owner")
        self.vertex_ids = _readonly(local_vertices, np.int64)
        self.coordinates = _readonly(reference.coordinates[local_vertices], np.float64)
        self.node_tags = _readonly(reference.node_tags[local_vertices], np.int64)
        self.owner_ranks = _readonly(physical_owners[local_vertices], np.int32)
        self.owned_mask = _readonly(self.owner_ranks == self.rank, bool)
        self.batches = tuple(
            CellTable(
                block.cell_type,
                _readonly(np.searchsorted(local_vertices, block.cells), np.int64),
                _readonly(block.global_cell_ids, np.int64),
                _readonly(block.cell_tags, np.int64),
                _readonly(block.material_tags, np.int32),
                None if block.instance_ids is None else _readonly(block.instance_ids, np.int32),
            )
            for block in local_blocks
        )
        for kind, (native, space, dof_ids) in raw_spaces.items():
            self.submeshes[kind] = Submesh(
                native, space, _readonly(np.searchsorted(local_vertices, dof_ids), np.int64)
            )
        self.element_ids = _readonly(
            np.concatenate([block.global_cell_ids for block in self.batches]), np.int64
        )
        self.cell_tags = _readonly(
            np.concatenate([block.cell_tags for block in self.batches]), np.int64
        )
        self.material_tags = _readonly(
            np.concatenate([block.material_tags for block in self.batches]), np.int32
        )
        self.instance_ids = _readonly(
            np.concatenate(
                [
                    block.instance_ids
                    if block.instance_ids is not None
                    else np.full(len(block.cells), -1, dtype=np.int32)
                    for block in self.batches
                ]
            ),
            np.int32,
        )
        self._boundary_nodes = {}
        for name, (dimension, _) in reference.physical_groups.items():
            if dimension == 3:
                continue
            matching = [
                block.cells.ravel() for block in reference.boundary_blocks if block.name == name
            ]
            ids = np.unique(np.concatenate(matching)) if matching else np.empty(0, dtype=np.int64)
            self._boundary_nodes[name] = _readonly(
                np.flatnonzero(np.isin(local_vertices, ids)), np.int64
            )
        observed = comm.allgather(self.element_ids)
        error = None
        if sorted(np.concatenate(observed).tolist()) != list(range(self.global_cell_count)):
            error = "physical volume cells do not have exactly one owner"
        if self.size > 1 and self.rank == 0 and (len(self.element_ids) or len(self.vertex_ids)):
            error = "the MPI master must own no volume cells or nodal unknowns"
        _agree(comm, error)
        self.exchange = PhysicalExchange(comm, self.vertex_ids, self.owner_ranks)

    @classmethod
    def _from_root_reference(
        cls,
        comm: Intracomm | None,
        extract: Callable[..., Any],
        *,
        cfg: Config | None,
        refusal: str,
    ) -> GmshMesh:
        if comm is None:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
        # DOLFINx's default PETSc import initializes on MPI.COMM_WORLD.
        # Runtime initialization belongs to the application: PETSc retains
        # its startup communicator through shutdown. Do not bind it
        # silently to a caller's temporary subgroup or enter an unmatched
        # world init.
        state, error = 0, None
        try:
            importlib.import_module("petsc4py")
            loaded = sys.modules.get("petsc4py.PETSc")
            if loaded is not None:
                state = 2 if loaded.Sys.isFinalized() else int(loaded.Sys.isInitialized())
        except ModuleNotFoundError as exc:
            if exc.name == "petsc4py":
                # A DOLFINx built without PETSc needs no PETSc runtime for
                # its mesh, finite-element and array APIs.
                state = -1
            else:
                error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        startup = comm.allgather((state, error))
        if any(item[1] for item in startup):
            raise RuntimeError("PETSc startup admission refused: " + str(startup))
        states = {item[0] for item in startup}
        if 2 in states or len(states) != 1:
            raise RuntimeError(
                "PETSc runtime state differs across mesh communicator or is finalized; "
                "initialize it consistently before mesh creation"
            )
        if state == 0:
            from mpi4py import MPI

            if MPI.Comm.Compare(comm, MPI.COMM_WORLD) == MPI.UNEQUAL:
                raise RuntimeError(
                    "cold subgroup mesh construction requires DOLFINx/PETSc initialization; "
                    "import dolfinx on every world rank before splitting solver communicators"
                )
        from imppy.mpi.distributed import opaque_collective

        with opaque_collective(comm, "PETSc/DOLFINx runtime initialization"):
            import dolfinx
            import dolfinx.io.gmsh  # collective dependency initialization

            if state == -1 and dolfinx.has_petsc:
                raise RuntimeError("this DOLFINx build requires petsc4py")
        error, reference = None, None
        if comm.rank == 0:
            try:
                reference = extract()
                if len(pickle.dumps(reference, protocol=5)) > _REFERENCE_LIMIT:
                    raise ValueError(
                        "startup reference metadata exceeds the 256 MiB admission limit"
                    )
            except Exception as exc:
                reference = None
                error = f"{type(exc).__name__}: {exc}"
        error, reference = comm.bcast((error, reference), root=0)
        if error:
            raise RuntimeError(f"{refusal}: {error}")
        return cls(reference, comm, cfg=cfg)

    @classmethod
    def from_model(
        cls,
        model: type[gmsh.model] | None = None,
        comm: Intracomm | None = None,
        *,
        cfg: Config | None = None,
    ) -> GmshMesh:
        """Import the Gmsh model held by rank zero, collectively."""

        def reference() -> GlobalMeshData:
            if model is not None:
                return extract_gmsh(model)
            import gmsh

            return extract_gmsh(gmsh.model)

        return cls._from_root_reference(
            comm, reference, cfg=cfg, refusal="Gmsh model import refused"
        )

    @classmethod
    def read(
        cls, path: Path, comm: Intracomm | None = None, *, cfg: Config | None = None
    ) -> GmshMesh:
        """Read a physical-tagged Gmsh file on rank zero, collectively.

        A session created by the reader closes before the mesh is
        constructed. An existing rank-zero session stays open and its model
        can change.
        """

        def reference() -> GlobalMeshData:
            import gmsh

            owned = not gmsh.isInitialized()
            if owned:
                gmsh.initialize(interruptible=False)
            try:
                gmsh.open(str(Path(path)))
                return extract_gmsh(gmsh.model)
            finally:
                if owned:
                    gmsh.finalize()

        return cls._from_root_reference(comm, reference, cfg=cfg, refusal="Gmsh file read refused")

    def boundary_nodes(self, name: str) -> npt.NDArray[np.int64]:
        """Return local physical-node indices of a boundary group."""
        if name not in self._boundary_nodes:
            raise KeyError(f"unknown physical boundary {name!r}")
        return self._boundary_nodes[name]

    def forward(
        self, values: npt.NDArray[np.float64], *, components: int = 3
    ) -> npt.NDArray[np.float64]:
        return self.exchange.forward(values, components=components)

    def sum(
        self, values: npt.NDArray[np.float64], *, components: int = 3, forward: bool = False
    ) -> npt.NDArray[np.float64]:
        return self.exchange.sum(values, components=components, forward=forward)

    def close(self) -> None:
        """Release the physical exchange communicator collectively."""
        if not self.closed:
            self.exchange.close()
            self.closed = True

    def __enter__(self) -> GmshMesh:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()
