"""Immutable slave face support carried with contact-task custody.

Reference shares and CSR order stay fixed between surface changes. Only the
normal rows are refreshed from the fetched current endpoint coordinates.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from imppy.contact.geometry import _polygon_normal_newell_checked


@dataclass(frozen=True, slots=True)
class EntryFace:
    vertices: tuple
    hosts: tuple
    reference: tuple
    sign: int = 1

    def __post_init__(self) -> None:
        if (
            len(self.vertices) not in (3, 4)
            or len(set(self.vertices)) != len(self.vertices)
            or len(self.hosts) != len(self.vertices)
            or len(self.reference) != len(self.vertices)
            or self.sign not in (-1, 1)
            or any(len(row) != 3 for row in self.reference)
            or not np.isfinite(self.reference).all()
        ):
            raise ValueError("invalid contact slave entry face")


class SlaveEntries(dict):
    """Replace-only entry rows and their complete reference face topology.

    Values retain the existing ``(share, reference normal | None)``
    contract. ``faces`` has one parallel EntryFace per oriented entry; None
    is an orphan support, never an oriented face whose current normal
    happened to collapse.
    """

    def __init__(
        self,
        rows: dict[int, list[tuple[Any, ...]]] | list[tuple[int, list[Any]]] | tuple[()] = (),
        faces: "Mapping[int, list[EntryFace | None] | tuple[EntryFace | None, ...]] | None" = None,
    ) -> None:
        super().__init__(rows)
        self.faces = {g: tuple(v) for g, v in (faces or {}).items()}
        self.metadata: dict[int, tuple[int, tuple[Any, ...]]] = {}
        for g, items in self.items():
            geometry = self.faces.setdefault(g, (None,) * len(items))
            if len(geometry) != len(items):
                raise ValueError("contact slave entry rows and faces disagree")
            for (_, normal), face in zip(items, geometry):
                if (normal is None) != (face is None):
                    raise ValueError("an oriented MPI contact entry needs its current face support")
                if face is not None:
                    for node, host, ref in zip(face.vertices, face.hosts, face.reference):
                        value = (host, ref)
                        old = self.metadata.setdefault(node, value)
                        if old != value:
                            raise ValueError(
                                "contact slave faces disagree on vertex ownership/reference"
                            )
        if set(self.faces) != set(self):
            raise ValueError("contact slave entry rows and face keys disagree")

    def subset(self, nodes: list[int]) -> "SlaveEntries":
        return type(self)({g: self[g] for g in nodes}, {g: self.faces[g] for g in nodes})


_EntryRows = Mapping[int, Sequence[tuple[float, tuple[float, ...] | None]]]


def entry_faces(entries: _EntryRows, node: int) -> "tuple[EntryFace | None, ...]":
    """Return a node's entry faces; oriented rows never fall back."""
    items = entries[node]
    faces: tuple[EntryFace | None, ...] = getattr(entries, "faces", {}).get(
        node, (None,) * len(items)
    )
    if len(faces) != len(items) or any(
        (normal is None) != (face is None) for (_, normal), face in zip(items, faces)
    ):
        raise ValueError("an oriented MPI contact entry needs its current face support")
    return faces


def entry_metadata(entries: _EntryRows | None) -> dict[int, tuple[int, tuple[Any, ...]]]:
    if entries is None:
        return {}
    if isinstance(entries, SlaveEntries):
        return entries.metadata
    # Declared fixtures can contain unoriented supports only.
    for g in entries:
        entry_faces(entries, g)
    return {}


def extend_entry_metadata(
    metadata: dict[int, tuple[int, tuple[Any, ...]]], entries: _EntryRows | None
) -> None:
    """Add field support, keeping canonical master/history records."""
    for node, value in entry_metadata(entries).items():
        metadata.setdefault(node, value)


def validate_entry_metadata(
    entries: _EntryRows | None, metadata: dict[int, tuple[int, tuple[Any, ...]]]
) -> None:
    """Validate once per compact projection, never per pair/evaluation."""
    for node, (host, ref) in entry_metadata(entries).items():
        actual = metadata[node]
        if actual[0] != host or not np.array_equal(actual[1], ref):
            raise ValueError(
                "contact slave face support conflicts with canonical vertex ownership/reference"
            )


@dataclass(frozen=True, slots=True)
class CompactEntryGeometry:
    loops: tuple
    rows: tuple
    signs: tuple

    @classmethod
    def build(cls, entries: "SlaveEntries", lookup: Mapping[int, int]) -> "CompactEntryGeometry":
        loops: list[npt.NDArray[np.int64]]
        unique, loops, rows, signs = {}, [], [], []
        for g, items in (entries or {}).items():
            for face in entry_faces(entries, g):
                if face is None:
                    rows.append(-1)
                    signs.append(1)
                    continue
                key = face.vertices
                if key not in unique:
                    unique[key] = len(loops)
                    loops.append(np.asarray([lookup[v] for v in key], dtype=np.int64))
                rows.append(unique[key])
                signs.append(face.sign)
        return cls(tuple(loops), tuple(rows), tuple(signs))

    def current_normals(self, coordinates: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        # Endpoint-owned rows: never overwrite reference inputs behind a
        # native preparation or an immutable compact-view cache.
        normals = np.zeros((len(self.rows), 3))
        current = [_polygon_normal_newell_checked(coordinates[loop]) for loop in self.loops]
        for k, (row, sign) in enumerate(zip(self.rows, self.signs)):
            n = None if row < 0 else current[row]
            normals[k] = 0.0 if n is None else (n if sign > 0 else -n)
        return normals


def pack_entry(
    ids: list[tuple[int, ...]],
    values: list[tuple[float, ...]],
    node: int,
    order: int,
    share: float,
    normal: tuple[float, ...] | None,
    face: "EntryFace | None",
    area: float = 0.0,
    support: float = 0.0,
) -> None:
    """Append one header and its bounded loop to the two exchanges."""
    if (normal is None) != (face is None):
        raise ValueError("an oriented MPI contact entry needs its current face support")
    sign = 0 if face is None else face.sign
    ids.append((int(node), int(order), -1, -1, -1, sign))
    values.append(
        (float(area), float(support), float(share))
        + ((0.0, 0.0, 0.0) if normal is None else tuple(normal))
        + (0.0, 0.0, 0.0)
    )
    if face is not None:
        for slot, (vertex, host, ref) in enumerate(zip(face.vertices, face.hosts, face.reference)):
            ids.append((int(node), int(order), slot, int(vertex), int(host), sign))
            values.append((0.0,) * 6 + tuple(ref))


def unpack_entries(
    ids: npt.NDArray[np.int64], values: npt.NDArray[np.float64]
) -> dict[int, list[tuple[Any, ...]]]:
    """Decode one peer's rows, keeping each node's declared entry order."""
    if len(ids) != len(values):
        raise ValueError("contact slave entry packet length mismatch")
    groups: dict[tuple[int, int], list[Any]]
    groups, empty = {}, set()
    for identity, value in zip(ids, values):
        node, order, slot, vertex, host, sign = map(int, identity)
        if slot == -2:
            empty.add(node)
            continue
        group = groups.setdefault((node, order), [None, {}])
        if slot == -1:
            if group[0] is not None:
                raise ValueError("duplicate contact slave entry header")
            group[0] = (sign, tuple(map(float, value)))
        elif slot < 0 or slot in group[1]:
            raise ValueError("invalid contact slave entry vertex slot")
        else:
            group[1][slot] = (vertex, host, tuple(map(float, value[6:9])), sign)
    out: dict[int, list[tuple[Any, ...]]] = {g: [] for g in empty}
    for (node, order), (header, points) in sorted(groups.items()):
        if node in empty:
            raise ValueError("contact slave entry packet is both empty and populated")
        if header is None:
            raise ValueError("contact slave entry has no header")
        sign, value = header
        if sign == 0:
            if points:
                raise ValueError("unoriented contact support carries face vertices")
            normal, face = None, None
        else:
            if sorted(points) != list(range(len(points))) or any(
                p[3] != sign for p in points.values()
            ):
                raise ValueError("incomplete contact slave entry loop")
            ordered = [points[i] for i in range(len(points))]
            face = EntryFace(
                tuple(p[0] for p in ordered),
                tuple(p[1] for p in ordered),
                tuple(p[2] for p in ordered),
                sign,
            )
            normal = value[3:6]
        out.setdefault(node, []).append((order, value[0], value[1], value[2], normal, face))
    return out
