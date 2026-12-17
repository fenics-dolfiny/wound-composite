"""Replace-only reference volume support for spatial contact custodians.

Each global incident cell occurs once in a table. Its corners are reference
data, not additional current-field ghosts. Activity is binary (>0),
refreshed with the existing element-owner halo when the surface is rebuilt.
Migration and rebuild routes carry these tables; contact evaluations do not
resend them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.contact.distributed.solver import DistributedContactStats
    from imppy.contact.setup import ContactTopology
    from imppy.contact.surface import FaceAdjacency


def _identity(value: int, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"contact volume {label} must be a nonnegative integer")
    value = int(value)
    if value > np.iinfo(np.int64).max:
        raise ValueError(f"contact volume {label} is not int64 representable")
    return value


def _finite(values: tuple[float, ...], count: int, label: str) -> tuple[float, ...]:
    values = tuple(float(x) for x in values)
    if len(values) != count or not all(math.isfinite(x) for x in values):
        raise ValueError(f"invalid contact volume {label}")
    return values


@dataclass(frozen=True, slots=True)
class ReferenceFace:
    """Potential boundary contribution to the ALL-FACE layer scale."""

    number: int
    vertices: tuple
    share: float
    inverse_height: float
    other_element: int = -1
    other_host: int = -1
    eligible: bool = True
    layer_stiffness_per_area: float = 0.0  # [N/m^3]

    def __post_init__(self) -> None:
        object.__setattr__(self, "number", _identity(self.number, "face identity"))
        vertices = tuple(_identity(v, "face vertex") for v in self.vertices)
        if len(vertices) not in (3, 4) or len(set(vertices)) != len(vertices):
            raise ValueError("invalid contact volume reference face")
        object.__setattr__(self, "vertices", vertices)
        if not (
            math.isfinite(self.share)
            and self.share > 0.0
            and math.isfinite(self.inverse_height)
            and self.inverse_height > 0.0
        ):
            raise ValueError("invalid contact volume reference face scale")
        if (
            (self.other_element == -1) != (self.other_host == -1)
            or self.other_element < -1
            or self.other_host < -1
            or not isinstance(self.eligible, (bool, np.bool_))
        ):
            raise ValueError("invalid contact volume reference face ownership")
        if not math.isfinite(self.layer_stiffness_per_area) or self.layer_stiffness_per_area < 0.0:
            raise ValueError("invalid contact volume master layer stiffness per unit area")


@dataclass(frozen=True, slots=True)
class ReferenceCell:
    number: int
    host: int
    vertices: tuple
    reference: tuple
    volume: float
    dbar: tuple
    reference_scale: float
    faces: tuple = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "number", _identity(self.number, "cell identity"))
        object.__setattr__(self, "host", _identity(self.host, "cell owner"))
        vertices = tuple(_identity(v, "cell vertex") for v in self.vertices)
        if len(vertices) not in (4, 6, 8) or len(set(vertices)) != len(vertices):
            raise ValueError("invalid contact volume reference cell")
        object.__setattr__(self, "vertices", vertices)
        reference = tuple(_finite(x, 3, "reference corner") for x in self.reference)
        if len(reference) != len(vertices) or not (
            math.isfinite(self.volume) and self.volume > 0.0
        ):
            raise ValueError("invalid contact volume reference geometry")
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "dbar", _finite(self.dbar, 6, "mean diagonal block"))
        if not math.isfinite(self.reference_scale) or self.reference_scale == 0.0:
            raise ValueError("invalid contact volume signed reference normalizer")
        faces = tuple(self.faces)
        if len({f.number for f in faces}) != len(faces) or any(
            not set(f.vertices) <= set(vertices) for f in faces
        ):
            raise ValueError("contact volume face does not belong to its cell")
        object.__setattr__(self, "faces", faces)


@dataclass(frozen=True, slots=True)
class Incident:
    cell: ReferenceCell
    block: tuple
    active: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.cell, ReferenceCell) or not isinstance(
            self.active, (bool, np.bool_)
        ):
            raise ValueError("invalid contact volume incidence")
        object.__setattr__(self, "block", _finite(self.block, 6, "incident diagonal block"))
        object.__setattr__(self, "active", bool(self.active))


@dataclass(frozen=True, slots=True)
class NodeVolume:
    number: int
    incidents: tuple[Incident, ...]
    K: float
    A: float
    tau: float
    modulus: float
    layer_damping_per_area: float  # 2*zeta*sqrt(rho*M) [N s/m^3]
    D: tuple = field(init=False)
    Dmax: float = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "number", _identity(self.number, "slave identity"))
        incidents = tuple(self.incidents)
        numbers = tuple(item.cell.number for item in incidents)
        if numbers != tuple(sorted(set(numbers))) or any(
            self.number not in item.cell.vertices for item in incidents
        ):
            raise ValueError(
                "contact volume incidences must be unique, ordered, and contain their node"
            )
        object.__setattr__(self, "incidents", incidents)
        if (
            not all(
                math.isfinite(x) and x >= 0.0
                for x in (self.K, self.A, self.tau, self.layer_damping_per_area)
            )
            or not math.isfinite(self.modulus)
            or self.modulus <= 0.0
        ):
            raise ValueError("invalid carried contact volume scale")
        diagonal = np.zeros(6)
        for item in incidents:  # canonical GLOBAL cell order, as serial np.add.at
            if item.active:
                diagonal += item.block
        xx, yy, zz, xy, yz, xz = diagonal
        matrix = np.array(((xx, xy, xz), (xy, yy, yz), (xz, yz, zz)))
        maximum = float(np.linalg.eigvalsh(matrix)[-1]) if np.any(diagonal != 0.0) else 0.0
        if not np.all(np.isfinite(diagonal)) or not math.isfinite(maximum) or maximum < 0.0:
            raise ValueError("invalid assembled contact volume block")
        object.__setattr__(self, "D", tuple(float(x) for x in diagonal))
        object.__setattr__(self, "Dmax", maximum)

    def with_activity(self, activity: dict[int, float]) -> NodeVolume:
        incidents = []
        changed = False
        for item in self.incidents:
            value = float(activity[item.cell.number])
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("contact volume activity must be finite and nonnegative")
            live = value > 0.0
            changed |= live != item.active
            incidents.append(item if live == item.active else replace(item, active=live))
        if not changed:
            return self
        faces: dict[int, list[ReferenceFace]] = {}
        for item in incidents:
            if item.active:
                for face in item.cell.faces:
                    if face.eligible and self.number in face.vertices:
                        faces.setdefault(face.number, []).append(face)
        numerator = area = 0.0
        for number in sorted(faces):
            sides = faces[number]
            if len(sides) > 2:
                raise ValueError("nonmanifold contact volume face")
            if len(sides) == 1:
                face = sides[0]
                area += face.share
                numerator += face.share * face.inverse_height
        if area > 0.0:
            layer_stiffness_per_area = self.modulus * (numerator / area)
            tau = self.layer_damping_per_area / layer_stiffness_per_area
            if self.layer_damping_per_area > 0.0 and (not math.isfinite(tau) or tau <= 0.0):
                raise ValueError(
                    "positive contact volume damping has no finite positive represented "
                    "time constant"
                )
            stiffness = layer_stiffness_per_area * area
        elif any(item.active for item in incidents):
            # An interior node has volume support, but no surface layer
            # yet.
            stiffness = area = tau = 0.0
        else:
            # A retained orphan carries its LAST live all-face K/A/tau.
            return replace(self, incidents=tuple(incidents))
        return replace(self, incidents=tuple(incidents), K=stiffness, A=area, tau=tau)


class VolumeTable(Mapping[int, NodeVolume]):
    """Immutable bounded node population with a deduplicated cell cache."""

    __slots__ = ("_arrays", "_nodes", "cell_hosts", "cell_ids", "cells")

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("contact volume generations are immutable")
        object.__setattr__(self, name, value)

    def __init__(
        self, nodes: Mapping[int, NodeVolume] | Iterable[tuple[int, NodeVolume]] = ()
    ) -> None:
        nodes = dict(nodes)
        cells: dict[int, ReferenceCell] = {}
        for node, row in nodes.items():
            if _identity(node, "table node") != row.number:
                raise ValueError("contact volume table key differs from its node")
            for item in row.incidents:
                old = cells.setdefault(item.cell.number, item.cell)
                if old != item.cell:
                    raise ValueError("inconsistent contact volume reference cell")
        self._nodes = MappingProxyType(dict(sorted(nodes.items())))
        self.cells = tuple(cells[k] for k in sorted(cells))
        self.cell_ids = _immutable([c.number for c in self.cells], np.int64)
        self.cell_hosts = _immutable([c.host for c in self.cells], np.int64)
        self._arrays: Mapping[str, npt.NDArray[np.generic]] | None = None

    def __getitem__(self, node: int) -> NodeVolume:
        return self._nodes[node]

    def __iter__(self) -> Iterator[int]:
        return iter(self._nodes)

    def __len__(self) -> int:
        return len(self._nodes)

    def __reduce__(self) -> tuple[type[VolumeTable], tuple[dict[int, NodeVolume]]]:
        return (type(self), (dict(self._nodes),))

    def __deepcopy__(self, memo: dict[int, Any]) -> VolumeTable:
        # Transaction snapshots share immutable material/reference
        # generations.
        memo[id(self)] = self
        return self

    def select(self, nodes: Iterable[int]) -> VolumeTable:
        selected = tuple(sorted(set(int(n) for n in nodes)))
        if selected == tuple(self):
            return self
        return type(self)({n: self[n] for n in selected})

    @classmethod
    def merge(cls, tables: list[VolumeTable]) -> VolumeTable:
        nodes = {}
        for table in tables:
            for n, row in table.items():
                if n in nodes:
                    raise ValueError("contact volume tables have duplicate custody")
                nodes[n] = row
        return cls(nodes)

    def with_activity(self, activity: dict[int, float]) -> VolumeTable:
        rows = {n: row.with_activity(activity) for n, row in self.items()}
        return self if all(rows[n] is self[n] for n in self) else type(self)(rows)

    def native_inputs(self) -> dict[str, npt.NDArray[np.generic]]:
        """Cache input arrays per generation; no current-field halo."""
        cached = self._arrays
        if cached is None:
            cell_of = {c.number: i for i, c in enumerate(self.cells)}
            vertices: list[int]
            reference: list[tuple[float, ...]]
            ptr, vertices, reference = [0], [], []
            for cell in self.cells:
                vertices.extend(cell.vertices)
                reference.extend(cell.reference)
                ptr.append(len(vertices))
            node_ptr, incident_cells, live, blocks = [0], [], [], []
            for row in self.values():
                for item in row.incidents:
                    incident_cells.append(cell_of[item.cell.number])
                    live.append(item.active)
                    blocks.append(item.block)
                node_ptr.append(len(incident_cells))
            integer: dict[str, npt.ArrayLike] = dict(
                cell_ids=self.cell_ids,
                cell_hosts=self.cell_hosts,
                cell_ptr=ptr,
                cell_vertices=vertices,
                nodes=list(self),
                node_ptr=node_ptr,
                node_cells=incident_cells,
            )
            real: dict[str, npt.ArrayLike] = dict(
                reference=reference,
                cell_volume=[c.volume for c in self.cells],
                cell_dbar=[c.dbar for c in self.cells],
                incident_block=blocks,
                cell_reference_scale=[c.reference_scale for c in self.cells],
                node_K=[r.K for r in self.values()],
                node_A=[r.A for r in self.values()],
                node_tau=[r.tau for r in self.values()],
                node_D=[r.D for r in self.values()],
                node_Dmax=[r.Dmax for r in self.values()],
            )
            arrays: dict[str, npt.NDArray[np.generic]] = {
                k: _immutable(v, np.int64) for k, v in integer.items()
            }
            arrays.update({k: _immutable(v, float) for k, v in real.items()})
            for key, width in (
                ("reference", 3),
                ("cell_dbar", 6),
                ("incident_block", 6),
                ("node_D", 6),
            ):
                arrays[key] = arrays[key].reshape(-1, width)
            arrays["node_live"] = _immutable(live, np.uint8)
            cached = MappingProxyType(arrays)
            object.__setattr__(self, "_arrays", cached)
        return dict(cached)


def _immutable(values: npt.ArrayLike, dtype: npt.DTypeLike) -> npt.NDArray[Any]:
    array = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


def pack_volume(table: VolumeTable) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Pack two flat numeric packets, with cells deduplicated per peer."""
    cells = table.cells
    cell_of = {cell.number: i for i, cell in enumerate(cells)}
    integers = [1, len(cells), len(table)]
    reals: list[float] = []
    for cell in cells:
        integers.extend((cell.number, cell.host, len(cell.vertices), len(cell.faces)))
        integers.extend(cell.vertices)
        reals.extend((cell.volume, *cell.dbar, cell.reference_scale))
        reals.extend(x for point in cell.reference for x in point)
        for face in cell.faces:
            integers.extend(
                (
                    face.number,
                    len(face.vertices),
                    face.other_element,
                    face.other_host,
                    int(face.eligible),
                    *face.vertices,
                )
            )
            reals.extend((face.share, face.inverse_height, face.layer_stiffness_per_area))
    for node, row in table.items():
        integers.extend((node, len(row.incidents)))
        reals.extend((row.K, row.A, row.tau, row.modulus, row.layer_damping_per_area))
        for item in row.incidents:
            integers.extend((cell_of[item.cell.number], int(item.active)))
            reals.extend(item.block)
    return np.asarray(integers, dtype=np.int64), np.asarray(reals, dtype=float)


def unpack_volume(integers: npt.ArrayLike, reals: npt.ArrayLike) -> VolumeTable:
    integers, reals = np.asarray(integers).reshape(-1), np.asarray(reals, dtype=float).reshape(-1)
    if integers.dtype.kind not in "iu" or not np.all(np.isfinite(reals)):
        raise ValueError("invalid contact volume packet types")
    ip = rp = 0

    def ii(count: int) -> tuple[int, ...]:
        nonlocal ip
        if count < 0 or ip + count > len(integers):
            raise ValueError("truncated contact volume integer packet")
        out = tuple(int(x) for x in integers[ip : ip + count])
        ip += count
        return out

    def rr(count: int) -> tuple[float, ...]:
        nonlocal rp
        if count < 0 or rp + count > len(reals):
            raise ValueError("truncated contact volume real packet")
        out = tuple(float(x) for x in reals[rp : rp + count])
        rp += count
        return out

    version, ncells, nnodes = ii(3)
    if (
        version != 1
        or ncells < 0
        or nnodes < 0
        or ncells > len(integers) // 4
        or nnodes > len(integers) // 2
    ):
        raise ValueError("invalid contact volume packet header")
    cells: list[ReferenceCell] = []
    for _ in range(ncells):
        number, cell_host, nv, nfaces = ii(4)
        if nv not in (4, 6, 8) or nfaces < 0 or nfaces > 6:
            raise ValueError("invalid contact volume cell packet")
        vertices = ii(nv)
        values = rr(8)
        coordinates = rr(3 * nv)
        faces = []
        for _ in range(nfaces):
            f, n, other, other_host, eligible = ii(5)
            if n not in (3, 4):
                raise ValueError("invalid contact volume face packet")
            if eligible not in (0, 1):
                raise ValueError("invalid contact volume face eligibility")
            share, inverse_height, layer_stiffness_per_area = rr(3)
            faces.append(
                ReferenceFace(
                    f,
                    ii(n),
                    share,
                    inverse_height,
                    other,
                    other_host,
                    bool(eligible),
                    layer_stiffness_per_area,
                )
            )
        cell = ReferenceCell(
            number,
            cell_host,
            vertices,
            tuple(coordinates[k : k + 3] for k in range(0, 3 * nv, 3)),
            values[0],
            values[1:7],
            values[7],
            tuple(faces),
        )
        if cells and number <= cells[-1].number:
            raise ValueError("contact volume cells must have canonical unique identities")
        cells.append(cell)
    nodes = {}
    previous = -1
    for _ in range(nnodes):
        node, count = ii(2)
        if node <= previous or count < 0 or count > ncells:
            raise ValueError("invalid contact volume node packet")
        previous = node
        scale = rr(5)
        incidents = []
        for _ in range(count):
            cell_index, live = ii(2)
            if not 0 <= cell_index < ncells or live not in (0, 1):
                raise ValueError("invalid contact volume incidence packet")
            incidents.append(Incident(cells[cell_index], rr(6), bool(live)))
        nodes[node] = NodeVolume(node, tuple(incidents), *scale)
    if ip != len(integers) or rp != len(reals):
        raise ValueError("trailing contact volume packet data")
    return VolumeTable(nodes)


def route_slave_volume(
    comm: Intracomm,
    table: VolumeTable | None,
    destinations: dict[int, int],
    stats: DistributedContactStats | None = None,
) -> VolumeTable | None:
    """Route custody/rebuild collectively; never from a pair evaluation."""
    from imppy.contact.distributed.transport import exchange_arrays
    from imppy.mpi import distributed as ds

    with ds.collective_phase(comm, "contact volume custody packing"):
        integer: list[list[Any] | npt.NDArray[Any]]
        real: list[list[Any] | npt.NDArray[Any]]
        integer, real = [[] for _ in range(comm.size)], [[] for _ in range(comm.size)]
        selected: list[list[int]] = [[] for _ in range(comm.size)]
        kept: list[int] = []
        for node in table or ():
            peer = int(destinations.get(node, comm.rank))
            if not 0 <= peer < comm.size:
                raise ValueError("invalid contact volume custody destination")
            (kept if peer == comm.rank else selected[peer]).append(node)
        missing = [
            n
            for n, p in destinations.items()
            if p != comm.rank and (table is None or n not in table)
        ]
        if missing:
            raise ValueError("migrating contact node has no volume support record")
        for peer, nodes in enumerate(selected):
            if nodes:
                assert table is not None  # Nodes were selected from this table.
                integer[peer], real[peer] = pack_volume(table.select(nodes))
    got_i = exchange_arrays(comm, integer, integer=True, stats=stats)
    got_r = exchange_arrays(comm, real, stats=stats)
    with ds.collective_phase(comm, "contact volume custody receipt"):
        tables = [] if table is None else [table.select(kept)]
        for ii, rr in zip(got_i, got_r):
            if len(ii):
                tables.append(unpack_volume(ii, rr))
            elif len(rr):
                raise ValueError("contact volume custody packet widths disagree")
        result = VolumeTable.merge(tables)
    return None if table is None and not result else result


@dataclass(frozen=True, slots=True)
class VolumePartitions:
    home: tuple
    master_cells: tuple
    cells: Mapping


def build_volume_partitions(
    cfg: Config,
    topo: ContactTopology,
    adj: FaceAdjacency,
    element_hosts: npt.ArrayLike,
    assignments: list[npt.NDArray[np.int64]],
    element_maps: list[npt.NDArray[np.int64]],
    *,
    reference: npt.ArrayLike,
    reverse: bool,
) -> VolumePartitions:
    """Project serial reference data onto sparse home stars, root only.

    The root already owns ElementBlocks and mesh ownership. This does no
    new elastic integration and sends no global table to a worker. Master
    cells contain every OWNED master-body cell, including interior cells,
    so a later owner-local membership/search consumer need not rediscover
    connectivity.
    """
    from imppy.contact.surface import _FACE_KIND_KAPPA, layer_face_areas, reference_cell_volumes
    from imppy.fem.validity import hex_ref, tet_ref, wedge_ref

    layer = topo.layer_stiffness[0]
    if layer is None or layer.elements is None:
        raise ValueError("partitioned nodal contact needs serial reference volume blocks")
    eb = layer.elements
    reference = np.asarray(reference, dtype=float)
    hosts = np.asarray(element_hosts, dtype=np.int64)
    if hosts.shape != eb.el_vol.shape or adj.n_el != len(hosts):
        raise ValueError("contact volume ownership does not match reference elements")
    areas = layer_face_areas([loops[0] for loops in adj.loops], reference)
    layer_volume = np.empty(adj.n_el)
    reference_scale = np.empty(adj.n_el)
    lengths = np.diff(eb.el_ptr)
    for count in np.unique(lengths):
        cell_ids = np.flatnonzero(lengths == count)
        corners = eb.el_ptr[cell_ids, None] + np.arange(count)[None, :]
        layer_volume[cell_ids] = reference_cell_volumes(reference[eb.el_verts[corners]])
        reference_scale[cell_ids] = {4: tet_ref, 6: wedge_ref, 8: hex_ref}[int(count)](
            reference[eb.el_verts[corners]]
        )
    selected_plate = {tuple(sorted(loop)) for loop in topo.master_el_verts}
    faces: list[list[ReferenceFace]] = [[] for _ in range(adj.n_el)]
    exposure = bool(getattr(cfg.contact, "expose_interior", True))
    for f, owners in enumerate(adj.owners):
        for side, e in enumerate(owners):
            if e < 0:
                continue
            e = int(e)
            other = int(owners[1 - side])
            loop = tuple(int(v) for v in adj.loops[f][side])
            kappa = _FACE_KIND_KAPPA[(int(lengths[e]), len(loop))]
            height = kappa * layer_volume[e] / areas[f]
            eligible = (
                exposure if other >= 0 else int(adj.body[f]) == 1 or adj.keys[f] in selected_plate
            )
            card = cfg.properties.bullet if int(adj.body[f]) else cfg.properties.plate
            faces[e].append(
                ReferenceFace(
                    f,
                    loop,
                    float(areas[f] / len(loop)),
                    float(1.0 / height),
                    other,
                    int(hosts[other]) if other >= 0 else -1,
                    bool(eligible),
                    float((card.lam + 2.0 * card.mu) / height),
                )
            )
    cells = {}
    for e in range(adj.n_el):
        vertices = tuple(int(v) for v in eb.el_verts[eb.el_ptr[e] : eb.el_ptr[e + 1]])
        cells[e] = ReferenceCell(
            e,
            int(hosts[e]),
            vertices,
            tuple(tuple(float(x) for x in reference[v]) for v in vertices),
            float(eb.el_vol[e]),
            tuple(float(x) for x in eb.el_dbar[e]),
            float(reference_scale[e]),
            tuple(faces[e]),
        )
    reverse = bool(reverse)
    card = cfg.properties.plate if reverse else cfg.properties.bullet
    modulus = float(card.lam + 2.0 * card.mu)
    from imppy.contact.setup import _nodal_damping_values

    # This fixed packet still carries one finite impedance scalar. Its
    # representability is separate from that of any particular nodal tau.
    layer_damping_per_area = float(
        _nodal_damping_values(card.rho, modulus, cfg.contact.damping_ratio, np.ones(1))[0]
    )
    K, A, tau = (
        (layer.plate_K, layer.plate_A, layer.plate_tau)
        if reverse
        else (layer.bullet_K, layer.bullet_A, layer.bullet_tau)
    )
    homes = []
    for nodes in assignments:
        rows = {}
        for n in sorted(int(x) for x in nodes):
            incidents = []
            for k in eb.node_ent[eb.node_ptr[n] : eb.node_ptr[n + 1]]:
                e = int(eb.ent_el[k])
                incidents.append(Incident(cells[e], tuple(float(x) for x in eb.ent_block[k])))
            rows[n] = NodeVolume(
                n,
                tuple(incidents),
                float(K[n]),
                float(A[n]),
                float(tau[n]),
                modulus,
                layer_damping_per_area,
            )
        homes.append(VolumeTable(rows))
    master_body = int(reverse)
    masters = tuple(
        tuple(
            cells[e] for e in sorted(int(e) for e in elements) if int(adj.el_body[e]) == master_body
        )
        for elements in element_maps
    )
    return VolumePartitions(tuple(homes), masters, MappingProxyType(cells))


def master_volume_descriptor(cell: ReferenceCell, loop: tuple[int, ...]) -> tuple[float, ...]:
    """Return reference owner data for a cached master face (9 scalars)."""
    key = tuple(sorted(int(v) for v in loop))
    face = next((face for face in cell.faces if tuple(sorted(face.vertices)) == key), None)
    if face is None or face.layer_stiffness_per_area <= 0.0:
        raise ValueError("nodal master face has no reference volume layer")
    return (cell.number, cell.volume, *cell.dbar, face.layer_stiffness_per_area)


def master_boundary(
    cells: tuple[ReferenceCell, ...], activity: dict[int, float] | None = None
) -> tuple[tuple[ReferenceCell, ReferenceFace, float], ...]:
    """Return the owned positive-material boundary, with unselected faces.

    `activity` covers owned cells and remote face neighbours. None denotes
    the initial all-live mesh. The returned records remain immutable until
    the next deletion/rebuild; endpoint softening flags use current
    activity.
    """
    boundary = []
    for cell in cells:
        own = 1.0 if activity is None else float(activity[cell.number])
        if not math.isfinite(own) or own < 0.0:
            raise ValueError("invalid physical master cell activity")
        if own <= 0.0:
            continue
        for face in cell.faces:
            other = (
                0.0
                if face.other_element < 0
                else 1.0
                if activity is None
                else float(activity[face.other_element])
            )
            if not math.isfinite(other) or other < 0.0:
                raise ValueError("invalid physical master neighbour activity")
            if other == 0.0:
                boundary.append((cell, face, own))
    return tuple(sorted(boundary, key=lambda row: row[1].number))
