"""Mixed-cell connectivity and exterior faces for the Gmsh mesh adapter.

Faces are assembled across all cell types before the exterior is selected.
A conforming hex/wedge interface is not a contact surface. Supported
conforming interfaces share the complete facet's Gmsh node IDs.
Hanging-node and nonmatching interfaces require constraint operators that
are not supplied by this adapter; a quad covered by triangles is refused.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import basix

    from imppy.geometry.mesh import CellTable, GlobalMeshData

VOLUME = "volume"
BOUNDARY = "boundary"
_CORNERS = {
    "hexahedron": (0, 1, 3, 2, 4, 5, 7, 6),
    "prism": (0, 1, 2, 3, 4, 5),
    "tetrahedron": (0, 1, 2, 3),
}
_DISTANCE_CACHE_LIMIT = 8192


def certificate_cells(batches: Iterable[CellTable]) -> list[npt.NDArray[np.int64]]:
    """Return per-cell connectivity in the geometric checks' corner order.

    Input batches use Basix vertex order. HEX8 corners are reordered into
    cyclic bottom/top loops; WEDGE6 and TET4 already use the required
    order. Return copied vertex-index rows, preserving physical node
    identities and cell order. Natural point coordinates are not converted.
    """
    return [
        row[np.asarray(_CORNERS[batch.cell_type])].copy()
        for batch in batches
        for row in batch.cells
    ]


@dataclass(frozen=True, slots=True)
class Vertex:
    nr: int


@dataclass(frozen=True, slots=True)
class Element:
    nr: int
    mat: str
    vertices: tuple[Vertex, ...]


@dataclass(frozen=True, slots=True)
class Face:
    vertices: tuple[Vertex, ...]
    elements: tuple[Element, ...]


def _reference_faces(
    basix: ModuleType, shape: basix.CellType, kind: str
) -> tuple[npt.NDArray[np.int64], tuple[tuple[int, ...], ...]]:
    """Return the canonical cell order and oriented facet loops."""
    topology = basix.topology(shape)
    canonical = np.asarray(_CORNERS[kind])
    loops = []
    for face in topology[2]:
        indices = list(face)
        if len(indices) == 4:
            corners = np.asarray(basix.geometry(shape))[indices]
            centre = corners.mean(axis=0)
            a = corners[0] - centre
            normal = np.cross(a, corners[1] - centre)
            if np.linalg.norm(normal) == 0.0:
                normal = np.cross(a, corners[2] - centre)
            b = np.cross(normal, a)
            angles = np.arctan2(
                (corners - centre) @ b / np.linalg.norm(b),
                (corners - centre) @ a / np.linalg.norm(a),
            )
            indices = [indices[i] for i in np.argsort(angles)]
        loops.append(tuple(indices))
    return canonical, tuple(loops)


def _minimum_vertex_distance(
    coordinates: npt.NDArray[np.float64],
    row: npt.NDArray[np.integer[Any]],
    minimum: float,
    cache: dict[tuple[np.integer[Any], np.integer[Any]], float] | None = None,
) -> float:
    """Return the minimum over all vertex pairs, with bounded pair reuse.

    The caller owns scratch storage for this construction only. Clearing it
    causes recomputation; neither the pair set nor the scalar reduction
    changes.
    """
    reusable = cache is not None and row.dtype.kind in "iu"
    for first, second in combinations(row, 2):
        key = first, second
        length = cache.get(key) if reusable else None  # type: ignore[union-attr]
        if length is None:
            length = float(np.linalg.norm(coordinates[first] - coordinates[second]))
            if not np.isfinite(length) or length <= 0.0:
                raise ValueError("a reference edge has zero or nonfinite length")
            if reusable:
                if len(cache) >= _DISTANCE_CACHE_LIMIT:  # type: ignore[arg-type]
                    cache.clear()  # type: ignore[union-attr]
                cache[key] = length  # type: ignore[index]
        minimum = min(minimum, length)
    return minimum


class TopologyView:
    """Serial reference connectivity and the contact metadata protocol."""

    _volumes: tuple[Element, ...]

    def __init__(self, reference: GlobalMeshData, body_by_material: Mapping[str, int]) -> None:
        import basix

        self.volume_region = VOLUME
        self.nv, self.ne = len(reference.coordinates), reference.cell_count
        self.coordinates = reference.coordinates
        material_name = {
            tag: name
            for name, (dimension, tag) in reference.physical_groups.items()
            if dimension == 3
        }
        cells: list[Element | None] = [None] * self.ne
        faces: dict[tuple[int, ...], list[Any]] = {}
        vertices: dict[int, Vertex]
        vertex_bodies: dict[int, int]
        reference_faces: dict[
            basix.CellType, tuple[npt.NDArray[np.int64], tuple[tuple[int, ...], ...]]
        ]
        distances: dict[tuple[np.integer[Any], np.integer[Any]], float]
        vertices, vertex_bodies, reference_faces, distances = {}, {}, {}, {}
        h_min = np.inf
        for block in reference.cell_blocks:
            shape = getattr(basix.CellType, block.cell_type)
            if shape not in reference_faces:
                reference_faces[shape] = _reference_faces(basix, shape, block.cell_type)
            canonical, loops = reference_faces[shape]
            for row, number, material in zip(
                block.cells, block.global_cell_ids, block.material_tags
            ):
                number, material = int(number), int(material)
                if material not in material_name:
                    raise ValueError("volume physical group has no material name")
                name = material_name[material]
                if name not in body_by_material:
                    raise ValueError(f"material region {name!r} is not mapped to a configured body")
                body = body_by_material[name]
                for vertex in row:
                    vertex = int(vertex)
                    if vertex in vertex_bodies and vertex_bodies[vertex] != body:
                        raise ValueError("opposing bodies must not share a physical vertex")
                    vertex_bodies[vertex] = body
                    if vertex not in vertices:
                        vertices[vertex] = Vertex(vertex)
                if not 0 <= number < self.ne:
                    raise ValueError("global volume identity is outside the dense inventory")
                if cells[number] is not None:
                    raise ValueError("duplicate global volume identity")
                element = Element(number, name, tuple(vertices[int(v)] for v in row[canonical]))
                cells[number] = element
                h_min = _minimum_vertex_distance(reference.coordinates, row, h_min, distances)
                for indices in loops:
                    loop = tuple(int(row[i]) for i in indices)
                    key = tuple(sorted(loop))
                    if key not in faces:
                        faces[key] = [loop, []]
                    faces[key][1].append(element)
        if any(cell is None for cell in cells):
            raise ValueError("global volume identities must be dense")
        exterior = self._boundary_faces(faces, vertices)
        self._volumes, self._boundary = tuple(cells), tuple(exterior)  # type: ignore[arg-type]
        self.material_names = tuple(sorted(set(cell.mat for cell in cells)))  # type: ignore[union-attr]
        self.h_min = float(h_min)

    def _boundary_faces(
        self, faces: dict[tuple[int, ...], list[Any]], vertices: dict[int, Vertex]
    ) -> list[Element]:
        """Check mixed-cell conformity before selecting the exterior."""
        # A Q1 quadrilateral and two P1 triangles do not have the same
        # trace space. Identifying their corner values would leave a
        # hanging or overconstrained interface, not the claimed conforming
        # physical CG1 field. Catch that connectivity pattern before
        # selecting exterior faces, where it could otherwise masquerade as
        # a contact boundary.
        quad_triangles: set[tuple[int, ...]] = set()
        for key in faces:
            if len(key) == 4:
                quad_triangles.update(combinations(key, 3))
        if any(len(key) == 3 and key in quad_triangles for key in faces):
            raise ValueError(
                "nonconforming quadrilateral/triangle interface requires additional constraints"
            )
        exterior: list[Element] = []
        self.faces: list[Face] = []
        for loop, owners in faces.values():
            if len(owners) not in (1, 2):
                raise ValueError("nonmanifold reference volume face")
            face_vertices = tuple(vertices[v] for v in loop)
            self.faces.append(Face(face_vertices, tuple(owners)))
            if len(owners) == 1:
                exterior.append(Element(len(exterior), owners[0].mat, face_vertices))
        return exterior

    def Elements(self, region: str) -> Iterator[Element]:
        if region == VOLUME:
            return iter(self._volumes)
        if region == BOUNDARY:
            return iter(self._boundary)
        raise ValueError("unknown topology region")

    def __getitem__(self, element: Element) -> Element:
        return self._volumes[int(element.nr)]

    def GetMaterials(self) -> tuple[str, ...]:
        return self.material_names

    def body_vertices(
        self, body: int, body_by_material: Mapping[str, int]
    ) -> npt.NDArray[np.int64]:
        return np.asarray(
            sorted(
                {
                    v.nr
                    for cell in self._volumes
                    if body_by_material[cell.mat] == body
                    for v in cell.vertices
                }
            ),
            dtype=np.int64,
        )
