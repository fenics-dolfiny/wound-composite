"""Certified original-facet witnesses for a self-overlapped boundary.

A cluster of globally injective cells contains the slave. Its complete
mapped boundary has an admitted physical facet F as its nearest patch.
Every point of F that could beat the reported feasible distance is outside
every other live cell. Thus its nearest boundary is also the nearest
occupied-body boundary. Partially buried competitors and new intersection
edges are covered by this lower-bound argument, rather than discarded by
their closest-point samples.

Proof subdivision uses exact binary64 rationals. Exhausting its finite
budget refuses a witness; it never changes the force law, removes material
or weakens the existing geometry guards. This exceptional path owns no
physical history.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction as Q
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact import geometry as G
from imppy.contact.membership import INSIDE, classify_cell
from imppy.contact.tangent import strict_interior_chart
from imppy.cpp._exact_binary64 import binary64

if TYPE_CHECKING:
    from fractions import Fraction
    from typing import TypedDict

    from imppy.contact.distributed.solver import DistributedContact
    from imppy.contact.membership import MasterCells
    from imppy.contact.setup import ContactTopology

    _Region = tuple[tuple[Fraction, ...], tuple[Fraction, ...], int]

    class _SceneFace(TypedDict):
        number: int
        vertices: tuple[int, ...]
        other_element: int

    class _SceneCell(TypedDict):
        number: int
        vertices: tuple[int, ...]
        reference_scale: float
        faces: list[_SceneFace]


class ExposedBoundaryUnresolved(ValueError):
    """No complete original-facet exposed-boundary witness established."""


@dataclass(frozen=True)
class ExposedWitness:
    node: int
    point: tuple
    face: int
    cell: int
    distance_upper: float  # outward upper bound on squared distance [m^2]


_CORNERS = {
    8: ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
    6: ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)),
    4: ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
}
_FACES = {
    8: ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
    6: ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
    4: ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
}


_ZERO = Q(0)


def _dot(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), _ZERO)


def _shape(
    n: int, s: tuple[Fraction | int, ...]
) -> tuple[tuple[Fraction | int, ...], tuple[tuple[Any, ...], ...]]:
    u, v, w = s
    if n == 4:
        return (1 - u - v - w, u, v, w), ((-1, -1, -1), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    if n == 6:
        L = (1 - u - v, u, v)
        du, dv = (-1, 1, 0), (-1, 0, 1)
        return (*[coord * (1 - w) for coord in L], *[coord * w for coord in L]), tuple(
            [(du[i] * (1 - w), dv[i] * (1 - w), -L[i]) for i in range(3)]
            + [(du[i] * w, dv[i] * w, L[i]) for i in range(3)]
        )
    a, b, c = 1 - u, 1 - v, 1 - w
    fu, fv, fw = (a, u, u, a, a, u, u, a), (b, b, v, v, b, b, v, v), (c, c, c, c, w, w, w, w)
    su, sv, sw = (
        (-1, 1, 1, -1, -1, 1, 1, -1),
        (-1, -1, 1, 1, -1, -1, 1, 1),
        (-1, -1, -1, -1, 1, 1, 1, 1),
    )
    return tuple(fu[k] * fv[k] * fw[k] for k in range(8)), tuple(
        (su[k] * fv[k] * fw[k], sv[k] * fu[k] * fw[k], sw[k] * fu[k] * fv[k]) for k in range(8)
    )


def _interpolate(
    X: tuple[tuple[Fraction, ...], ...], weights: tuple[Fraction | int, ...]
) -> tuple[Fraction, ...]:
    return tuple(sum((a * p[j] for a, p in zip(weights, X)), _ZERO) for j in range(3))


def _map(X: tuple[tuple[Fraction, ...], ...], s: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    N, _ = _shape(len(X), s)
    return _interpolate(X, N)


def _jac(
    X: tuple[tuple[Fraction, ...], ...], s: tuple[Fraction | int, ...]
) -> tuple[tuple[Fraction, ...], ...]:
    _, D = _shape(len(X), s)
    return tuple(tuple(sum(d[k] * p[j] for d, p in zip(D, X)) for k in range(3)) for j in range(3))


def _det(A: tuple[tuple[Fraction, ...], ...]) -> Fraction:
    a, b, c = A
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _injective(X: tuple[tuple[Fraction, ...], ...], reference_scale: float) -> bool:
    """Check global injectivity from exact positive-definite sym(C J).

    J is multi-affine (affine for a wedge) and therefore a convex
    combination of its reference-corner values. Positive-definite symmetric
    parts at all corners prove strong monotonicity of C F on the convex
    reference domain.
    """
    centre = (
        (Q(1, 3), Q(1, 3), Q(1, 2))
        if len(X) == 6
        else (Q(1, 4),) * 3
        if len(X) == 4
        else (Q(1, 2),) * 3
    )
    A = _jac(X, centre)
    determinant = _det(A)
    if not determinant or determinant * binary64(reference_scale) <= 0:
        return False
    C = tuple(
        tuple(((-1) ** (i + j)) * _det2(A, j, i) / determinant for j in range(3)) for i in range(3)
    )
    for s in _CORNERS[len(X)]:
        J = _jac(X, s)
        B = tuple(
            tuple(sum(C[i][k] * J[k][j] for k in range(3)) for j in range(3)) for i in range(3)
        )
        S = tuple(tuple((B[i][j] + B[j][i]) / 2 for j in range(3)) for i in range(3))
        if S[0][0] <= 0 or S[0][0] * S[1][1] - S[0][1] ** 2 <= 0 or _det(S) <= 0:
            return False
    return True


def _det2(A: tuple[tuple[Fraction, ...], ...], i: int, j: int) -> Fraction:
    r = [k for k in range(3) if k != i]
    c = [k for k in range(3) if k != j]
    return A[r[0]][c[0]] * A[r[1]][c[1]] - A[r[0]][c[1]] * A[r[1]][c[0]]


def _box(
    points: list[tuple[Fraction, ...]] | tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(min(p[j] for p in points) for j in range(3)), tuple(
        max(p[j] for p in points) for j in range(3)
    )


def _disjoint(A: tuple[tuple[Fraction, ...], ...], B: tuple[tuple[Fraction, ...], ...]) -> bool:
    return any(A[1][j] < B[0][j] or B[1][j] < A[0][j] for j in range(3))


def _lower2(box: tuple[tuple[Fraction, ...], ...], p: tuple[Fraction, ...]) -> Fraction:
    gap = tuple(max(box[0][j] - p[j], p[j] - box[1][j], _ZERO) for j in range(3))
    return _dot(gap, gap)


def _split(
    lo: tuple[Fraction, ...], hi: tuple[Fraction, ...]
) -> Iterator[tuple[tuple[Fraction, ...], tuple[Fraction, ...]]]:
    mid = tuple((a + b) / 2 for a, b in zip(lo, hi))
    for bits in itertools.product((0, 1), repeat=len(lo)):
        yield (
            tuple(mid[j] if b else lo[j] for j, b in enumerate(bits)),
            tuple(hi[j] if b else mid[j] for j, b in enumerate(bits)),
        )


class _Proof:
    def __init__(self, budget: int = 65536) -> None:
        self.left = budget

    def tick(self) -> None:
        self.left -= 1
        if self.left < 0:
            raise ExposedBoundaryUnresolved(
                "exposed-boundary certificate exhausted its subdivision budget"
            )

    def outside(
        self, target: tuple[tuple[Fraction, ...], ...], X: tuple[tuple[Fraction, ...], ...]
    ) -> bool:
        """Exclude an entire target box from a cell's exact FE image."""
        if _disjoint(target, _box(X)):
            return True
        queue: list[_Region] = [((Q(0),) * 3, (Q(1),) * 3, 0)]
        while queue:
            self.tick()
            lo, hi, depth = queue.pop()
            if (len(X) == 6 and lo[0] + lo[1] > 1) or (len(X) == 4 and sum(lo) > 1):
                continue
            images = [_map(X, s) for s in itertools.product(*zip(lo, hi))]
            image = _box(images)
            if _disjoint(target, image):
                continue
            if any(all(target[0][j] <= p[j] <= target[1][j] for j in range(3)) for p in images):
                return False
            # Any represented direction is a valid convex-hull separator.
            centre = tuple((a + b) / 2 for a, b in zip(*target))
            z = tuple(sum(p[j] for p in images) / len(images) - centre[j] for j in range(3))
            radius = sum(abs(z[j]) * (target[1][j] - target[0][j]) / 2 for j in range(3))
            if min(_dot(z, tuple(p[j] - centre[j] for j in range(3))) for p in images) > radius:
                continue
            if depth >= 18:
                return False
            queue.extend((a, b, depth + 1) for a, b in _split(lo, hi))
        return True

    def face(
        self,
        X: tuple[tuple[Fraction, ...], ...],
        point: tuple[Fraction, ...],
        upper2: Fraction,
        others: list[tuple[tuple[Any, ...], ...]] | None = None,
    ) -> bool:
        """Prove a face farther, or its possible-minimum region exposed."""
        queue: list[_Region] = [((Q(0), Q(0)), (Q(1), Q(1)), 0)]
        while queue:
            self.tick()
            lo, hi, depth = queue.pop()
            if len(X) == 3 and sum(lo) > 1:
                continue
            images = []
            for u, v in itertools.product(*zip(lo, hi)):
                N = (
                    (1 - u - v, u, v)
                    if len(X) == 3
                    else ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
                )
                images.append(_interpolate(X, N))
            box = _box(images)
            if _lower2(box, point) > upper2:
                continue
            if others is not None and all(self.outside(box, cell) for cell in others):
                continue
            if depth >= 18:
                return False
            queue.extend((a, b, depth + 1) for a, b in _split(lo, hi))
        return True


class ExposedScene:
    """One immutable, exceptional current master-material endpoint."""

    def __init__(
        self,
        coordinates: Mapping[int, tuple[float, float, float] | npt.NDArray[np.float64]],
        cells: list[_SceneCell],
        faces: list[tuple[int, tuple[Any, ...]]],
    ) -> None:
        self.coordinates = {int(g): tuple(float(v) for v in x) for g, x in coordinates.items()}
        if any(not all(math.isfinite(v) for v in x) for x in self.coordinates.values()):
            raise ExposedBoundaryUnresolved("nonfinite live material cannot certify exposure")
        self.cells = tuple(cells)
        self.faces = {int(f[0]): f for f in faces}
        self.exact = {g: tuple(binary64(v) for v in x) for g, x in self.coordinates.items()}

    def resolve(self, node: int, point: tuple[float, ...]) -> ExposedWitness:
        point = tuple(float(v) for v in point)
        P = tuple(binary64(v) for v in point)
        for cell in self.cells:
            ids = tuple(cell["vertices"])
            X = tuple(self.exact[g] for g in ids)
            box = _box(X)
            if any(P[j] < box[0][j] or P[j] > box[1][j] for j in range(3)):
                continue
            if not _injective(X, cell["reference_scale"]):
                continue
            if classify_cell(point, [self.coordinates[g] for g in ids])[0] != INSIDE:
                continue
            full = {frozenset(ids[i] for i in local) for local in _FACES[len(ids)]}
            if {frozenset(f["vertices"]) for f in cell["faces"]} != full:
                raise ExposedBoundaryUnresolved(
                    "escape witness has an incomplete cell-boundary inventory"
                )
            cluster = {cell["number"]: cell}
            cells_by_id = {c["number"]: c for c in self.cells}
            for _ in range(len(self.cells)):
                boundary: dict[frozenset[int], tuple[_SceneFace, tuple[int, ...]]] = {}
                for member in cluster.values():
                    member_ids = member["vertices"]
                    canonical = {
                        frozenset(member_ids[i] for i in face): tuple(member_ids[i] for i in face)
                        for face in _FACES[len(member_ids)]
                    }
                    if {frozenset(f["vertices"]) for f in member["faces"]} != set(canonical):
                        raise ExposedBoundaryUnresolved("incomplete witness-cluster cell boundary")
                    for face in member["faces"]:
                        key = frozenset(face["vertices"])
                        loop = canonical[key]
                        if member["reference_scale"] < 0:
                            loop = tuple(reversed(loop))
                        if key in boundary:
                            _previous, previous_loop = boundary.pop(key)
                            if not any(
                                loop == previous_loop[i:] + previous_loop[:i]
                                for i in range(len(loop))
                            ):
                                # Opposite oriented loops are required
                                # below; retain only conforming same-patch
                                # cancellation.
                                reverse = tuple(reversed(previous_loop))
                                if any(loop == reverse[i:] + reverse[:i] for i in range(len(loop))):
                                    continue
                            raise ExposedBoundaryUnresolved(
                                "nonconforming witness-cluster face orientation"
                            )
                        boundary[key] = (face, loop)
                evaluated = []
                for face, loop in boundary.values():
                    pts = np.asarray([self.coordinates[g] for g in loop])
                    value = G.face_closest_eval(loop, pts, G.polygon_normal_newell(pts), point)
                    evaluated.append((float(value[6]), face, loop, value))
                evaluated.sort(key=lambda row: (row[0], row[1]["number"]))
                nearest = evaluated[0]
                face = nearest[1]
                if face["number"] in self.faces:
                    break
                neighbor = cells_by_id.get(face["other_element"])
                if neighbor is None or neighbor["number"] in cluster:
                    break
                if not _injective(
                    tuple(self.exact[g] for g in neighbor["vertices"]), neighbor["reference_scale"]
                ):
                    break
                cluster[neighbor["number"]] = neighbor
            else:
                continue
            candidates = []
            for f, _ in boundary.values():
                physical = self.faces.get(f["number"])
                if physical is None:
                    continue
                vertices = physical[1]
                points = np.asarray([self.coordinates[g] for g in vertices])
                result = G.face_closest_eval(
                    vertices, points, G.polygon_normal_newell(points), point
                )
                _, w, _, _, gap, _, d2, xi = result
                if gap >= 0 or not math.isfinite(d2) or not strict_interior_chart(w, xi):
                    continue
                candidates.append((float(d2), f["number"], vertices, w, xi))
            candidates.sort(key=lambda c: (c[0], c[1]))
            for d2, number, vertices, w, xi in candidates:
                # This radius is only a conservative proof enclosure. It
                # never changes penetration, stiffness, force or the
                # accepted step.
                scale = max(abs(v) for g in vertices for v in self.coordinates[g])
                scale = max(scale, *map(abs, point))
                extent = sum(
                    float(
                        max(self.exact[g][j] for g in vertices)
                        - min(self.exact[g][j] for g in vertices)
                    )
                    for j in range(3)
                )
                enclosure = (d2 + (G._CP_CERT_FLOOR_REL * extent) ** 2) / (1 - G._CP_CERT_RTOL)
                radius = math.nextafter(
                    math.sqrt(enclosure) + 1024 * np.finfo(float).eps * scale, math.inf
                )
                upper = math.nextafter(radius * radius, math.inf)
                if not math.isfinite(upper):
                    continue
                # Independently enclose a genuinely feasible patch point in
                # exact arithmetic; the floating CP allowance is not a
                # proof of feasibility. This also covers any rounding of d2
                # above.
                N: tuple[Fraction, ...]
                if len(vertices) == 4:
                    if xi is None or len(xi) != 2:
                        # A quad needs both chart coordinates here.
                        continue
                    u, v = ((1 + binary64(a)) / 2 for a in xi)
                    if not (0 <= u <= 1 and 0 <= v <= 1):
                        continue
                    N = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
                else:
                    W = tuple(binary64(a) for a in w)
                    total = sum(W, _ZERO)
                    if min(W) < 0 or total <= 0:
                        continue
                    N = tuple(a / total for a in W)
                feasible = _interpolate(tuple(self.exact[g] for g in vertices), N)
                feasible2 = sum((a - b) ** 2 for a, b in zip(feasible, P))
                if binary64(upper) < feasible2:
                    upper = float(feasible2)
                    if not math.isfinite(upper):
                        continue
                    if binary64(upper) < feasible2:
                        upper = math.nextafter(upper, math.inf)
                owner = next(
                    (c for c in cluster.values() if any(f["number"] == number for f in c["faces"])),
                    None,
                )
                if owner is None:
                    continue
                others = [
                    tuple(self.exact[g] for g in c["vertices"])
                    for c in self.cells
                    if c["number"] != owner["number"]
                ]
                proof = _Proof()
                U = binary64(upper)
                try:
                    if any(
                        not proof.face(tuple(self.exact[g] for g in f["vertices"]), P, U)
                        for f, _ in boundary.values()
                        if f["number"] != number
                    ):
                        continue
                    if not proof.face(tuple(self.exact[g] for g in vertices), P, U, others):
                        continue
                except ExposedBoundaryUnresolved:
                    continue
                return ExposedWitness(int(node), point, int(number), int(owner["number"]), upper)
        raise ExposedBoundaryUnresolved("no exposed original facet contains the nearest point")


def distributed_witnesses(
    runtime: DistributedContact,
    displacement: npt.NDArray[np.float64],
    activity: npt.NDArray[np.float64] | None,
    requests: list[Any],
) -> tuple[Any, npt.NDArray[np.float64], npt.NDArray[np.float64] | None]:
    """Gather a detached master endpoint for an uncommitted retry."""
    from imppy.contact.distributed.native import face_records, nodal_domain_inputs
    from imppy.mpi import distributed as ds

    comm = runtime.comm
    with ds.collective_phase(comm, "exposed boundary source preparation"):
        part = runtime.part
        frozen = np.array(displacement, copy=True)
        frozen_activity = None if activity is None else np.array(activity, copy=True)
        frozen.flags.writeable = False
        if frozen_activity is not None:
            frozen_activity.flags.writeable = False
        world = part.setup.ref_coords + frozen
        needed = {g for c in part.master_cells for g in c.vertices}
        coordinates = {
            int(g): world[i].tolist()
            for i, g in enumerate(part.mesh.vertex_ids)
            if g in needed and part.mesh.owned_vertices[i]
        }
        domain = nodal_domain_inputs(runtime)
        cells: list[dict[str, Any]] | dict[int, _SceneCell] = [
            dataclasses.asdict(c) for i, c in enumerate(part.master_cells) if domain["live"][i]
        ]
        packet = (coordinates, cells, face_records(part.faces))
    packets = comm.allgather(packet)
    ds.COMMUNICATION.mpi["allgather"] += 1
    with ds.collective_phase(comm, "exposed boundary complete source proof"):
        coordinates, cells, faces = {}, {}, {}
        for xyz, owned, physical in packets:
            for g, x in xyz.items():
                if g in coordinates and coordinates[g] != x:
                    raise ExposedBoundaryUnresolved(
                        "physical owners disagree on an exposed-boundary coordinate"
                    )
                coordinates[g] = x
            for c in owned:
                if c["number"] in cells:
                    raise ExposedBoundaryUnresolved("duplicate owned exposed-boundary cell")
                cells[c["number"]] = c
            for f in physical:
                if f[0] in faces:
                    raise ExposedBoundaryUnresolved("duplicate owned exposed-boundary face")
                faces[f[0]] = f
        scene = ExposedScene(coordinates, list(cells.values()), list(faces.values()))
        choices = []
        for node, point in requests:
            witness = scene.resolve(node, point)
            choices.append((witness.node, witness.face, witness.point, witness.distance_upper))
        if not np.array_equal(displacement, frozen):
            raise ExposedBoundaryUnresolved(
                "displacement changed during exposed-boundary qualification"
            )
    return choices, frozen, frozen_activity


def serial_scene(
    topo: ContactTopology,
    coordinates: npt.NDArray[np.float64],
    membership: MasterCells,
    active: npt.NDArray[np.int64],
) -> ExposedScene:
    """Build the same material endpoint from serial topology rows."""
    if topo.reverse_cells is None:
        raise ExposedBoundaryUnresolved("serial boundary requires reverse volume cells")
    cells = []
    ids = np.asarray(topo.reverse_cells[0], dtype=np.int64)[membership.rows]
    physical = {}
    vertices: list[int] | tuple[int, ...]
    for f, vertices in enumerate(topo.bullet_master_el_verts):
        key = frozenset(int(v) for v in vertices)
        if key in physical:
            raise ExposedBoundaryUnresolved("duplicate serial exposed face support")
        physical[key] = f
    by_patch: dict[frozenset[int], list[tuple[_SceneCell, tuple[int, ...]]]] = {}
    for i, cid in enumerate(ids):
        if membership.refs is None:
            raise ExposedBoundaryUnresolved("live volume cells require reference scales")
        vertices = tuple(int(v) for v in membership.vertices[i, : membership.nvert[i]])
        cell: _SceneCell = dict(
            number=int(cid), vertices=vertices, reference_scale=float(membership.refs[i]), faces=[]
        )
        cells.append(cell)
        for local in _FACES[len(vertices)]:
            loop = tuple(vertices[j] for j in local)
            by_patch.setdefault(frozenset(loop), []).append((cell, loop))
    next_id = len(topo.bullet_master_el_verts)
    for key, owners in by_patch.items():
        number = physical.get(key)
        if number is None:
            number = next_id
            next_id += 1
        if len(owners) > 2:
            raise ExposedBoundaryUnresolved("nonmanifold serial material boundary")
        for cell, loop in owners:
            other = next((c["number"] for c, _ in owners if c is not cell), -1)
            cell["faces"].append(dict(number=number, vertices=loop, other_element=other))
    faces = [(int(f), tuple(topo.bullet_master_el_verts[int(f)])) for f in active]
    needed = {g for c in cells for g in c["vertices"]}
    return ExposedScene({g: coordinates[g] for g in needed}, cells, faces)
