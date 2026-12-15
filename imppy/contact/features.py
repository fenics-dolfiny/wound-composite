"""Oriented shared-feature geometry, independent of candidate/search order.

Connectivity is a complete incident-face halo, not the tracker's edge ring.
Coordinates are current, evaluation-local values. The angle-weighted normal
classifies a closest vertex; an edge uses the two incident unit patch
normals at its actual closest-point parameter. Facet interiors retain their
own normal. Open manifold patches have explicitly one-sided boundary
features; production solid surfaces must supply their full physical
boundary, including unselected faces. Nonmanifold/degenerate features fail
only when queried.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact.geometry import _cp_support_arithmetic, _QuadInterval, material_residual

if TYPE_CHECKING:
    from typing import Protocol

    from imppy.contact.kernels import ContactKernels
    from imppy.contact.setup import ContactTopology

    _Loop = tuple[int, ...]
    _Stars = tuple[Sequence[Sequence[int]], ...]

    class FeatureGeometry(Protocol):
        """Geometry queries shared by the Python and native topology."""

        def stars(self, indices: npt.NDArray[np.int64], /) -> Sequence[Sequence[Sequence[int]]]: ...

        def geometry(self, coordinates: npt.NDArray[np.float64], /) -> npt.NDArray[np.float64]: ...

        def face_fields(
            self, face: int, coordinates: npt.NDArray[np.float64], excluded: frozenset[int], /
        ) -> npt.NDArray[np.float64]: ...


# Side categories of the packed excluded-face diagnostics.
RIM_INSIDE, RIM_OUTSIDE, RIM_UNDECIDED = 0, 1, 2

# Use the extension's exception hierarchy when available. A single catch
# then covers both implementations. MPI failures retain the message token
# even when the exception type is lost during rank agreement.
CONTACT_FEATURE_INVALID = "CONTACT_FEATURE_INVALID"
if not TYPE_CHECKING:
    try:
        from imppy.contact.cpp import _contact_cpp as _extension
    except Exception:  # Python also runs without an importable native module.
        _extension = None

if TYPE_CHECKING or not hasattr(_extension, "ContactFeatureRefused"):

    class ContactFeatureRefused(ValueError):
        """Unreadable contact feature, such as a nonmanifold edge."""

else:
    ContactFeatureRefused = _extension.ContactFeatureRefused

if TYPE_CHECKING or not hasattr(_extension, "ContactFeatureGeometryUnresolved"):

    class ContactFeatureGeometryUnresolved(ContactFeatureRefused):
        """Geometry whose relevance needs a distance proof."""

else:
    ContactFeatureGeometryUnresolved = _extension.ContactFeatureGeometryUnresolved


def _refuse(detail: str) -> "ContactFeatureRefused":
    return ContactFeatureRefused(f"{detail} [{CONTACT_FEATURE_INVALID}]")


def _geometry_refuse(detail: str) -> "ContactFeatureGeometryUnresolved":
    return ContactFeatureGeometryUnresolved(f"{detail} [{CONTACT_FEATURE_INVALID}]")


def feature_distance_lower(
    points: npt.NDArray[np.float64],
    point: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
) -> float:
    """Outward TRI/Q1 hull lower bound for one unresolved current feature.

    For any represented z, min_i 2 z.(P_i-x)-|z|² bounds the distance²
    to the whole convex hull. Original-input subtraction is enclosed before
    products; the rounded material residual only chooses the arbitrary z.
    Unsupported arithmetic gives no proof (zero), never an admission.
    """
    if len(points) not in (3, 4) or len(weights) != len(points):
        raise ValueError("invalid shared-feature distance support")
    if not _cp_support_arithmetic():
        return 0.0
    Interval = _QuadInterval
    try:
        z = material_residual(points, weights, point)
        Z = [Interval(value) for value in z]
        norm = Interval()
        for value in Z:
            norm = norm + value.square()
        minimum = math.inf
        for p in points:
            value = Interval()
            for j in range(3):
                value = value + Z[j] * (Interval(p[j]) - Interval(point[j]))
            minimum = min(minimum, value.lo)
        return max(0.0, (Interval(2.0) * Interval(minimum) - Interval(norm.hi)).lo)
    except (ArithmeticError, OverflowError, ValueError):
        return 0.0


def feature_distance_upper(
    distance2: float,
    points: npt.NDArray[np.float64],
    point: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
) -> float:
    """Outward squared-distance bound [m^2] to a feasible TRI/Q1 point.

    Represented parameters are clipped to [0,1]; nested interpolation is a
    feasible triangle point or Q1 tensor point in exact real arithmetic.
    Unsupported arithmetic gives infinity, so no uncertain contender is
    lost.
    """
    if len(points) not in (3, 4) or len(weights) != len(points):
        raise ValueError("invalid shared-feature distance support")
    b = float(distance2)
    if not _cp_support_arithmetic() or not math.isfinite(b) or b < 0.0:
        return math.inf
    if any(not math.isfinite(float(w)) or float(w) < 0.0 for w in weights):
        return math.inf
    Interval = _QuadInterval
    try:

        def clamp(value: np.float64 | float) -> float:
            return min(1.0, max(0.0, float(value)))

        if len(points) == 3:
            s = clamp(weights[2])
            total = float(weights[0]) + float(weights[1])
            if not math.isfinite(total):
                return math.inf
            t = clamp(float(weights[1]) / total) if total > 0.0 else 0.0
        else:
            s = clamp(float(weights[2]) + float(weights[3]))
            t = clamp(float(weights[1]) + float(weights[2]))
        S, T, one, norm = Interval(s), Interval(t), Interval(1.0), Interval()
        for d in range(3):
            a = (one - T) * (Interval(points[0][d]) - Interval(point[d])) + T * (
                Interval(points[1][d]) - Interval(point[d])
            )
            z = (
                Interval(points[2][d]) - Interval(point[d])
                if len(points) == 3
                else (one - T) * (Interval(points[3][d]) - Interval(point[d]))
                + T * (Interval(points[2][d]) - Interval(point[d]))
            )
            norm = norm + ((one - S) * a + S * z).square()
        return max(b, norm.hi)
    except (ArithmeticError, OverflowError, ValueError):
        return math.inf


def _dot(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    return ((0.0 + float(a[0]) * float(b[0])) + float(a[1]) * float(b[1])) + float(a[2]) * float(
        b[2]
    )


def _unit(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    length = math.sqrt(_dot(a, a))
    return a / length if math.isfinite(length) and length > 0 else np.full(3, np.nan)


@dataclass(frozen=True)
class FeatureTopology:
    """Immutable oriented loops.

    Sum order uses physical connectivity, not face order.
    """

    faces: "tuple[_Loop, ...]"
    require_closed: bool = False
    # Per face, the element that still owns it. Optional: with None the
    # contested edges are merely EXCLUDED from the fan links, which
    # resolves a vertex touching ONE of them (shared-feature
    # classification) but shatters a vertex where several meet. With
    # owners, each contested edge is instead PAIRED -- the two faces of one
    # survivor are its oriented pair there -- and the pairs join the links,
    # so the fan reconnects across every contested edge and a confluent
    # vertex yields one sheet per survivor. The distributed builder has
    # loops only and passes nothing, keeping exactly the shared-feature
    # classification behaviour.
    owners: Iterable[object] | None = None
    _order: tuple = field(init=False, repr=False, compare=False)
    _vertices: dict = field(init=False, repr=False, compare=False)
    _edges: dict = field(init=False, repr=False, compare=False)
    _valid_edges: dict = field(init=False, repr=False, compare=False)
    _valid_vertices: dict = field(init=False, repr=False, compare=False)
    _vertex_sheets: dict = field(init=False, repr=False, compare=False)
    _edge_sheets: dict = field(
        init=False, repr=False, compare=False
    )  # the owner-paired classification sheets

    def __post_init__(self) -> None:
        loops = tuple(tuple(v for v in row) for row in self.faces)
        if any(
            len(row) not in (3, 4)
            or len(set(row)) != len(row)
            or any(
                isinstance(v, (bool, np.bool_))
                or not isinstance(v, (int, np.integer))
                or not 0 <= int(v) <= np.iinfo(np.int64).max
                for v in row
            )
            for row in loops
        ):
            raise ValueError(
                "feature faces require distinct nonnegative integer triangle/quad vertices"
            )
        if len({tuple(sorted(row)) for row in loops}) != len(loops):
            raise ValueError("duplicate feature face")
        object.__setattr__(self, "faces", loops)
        edges: dict[tuple[int, ...], list[tuple[int, int, int]]]
        vertices: dict[int, list[int]]
        edges, vertices = {}, {}
        order = tuple(sorted(range(len(loops)), key=lambda f: tuple(sorted(loops[f]))))
        for f in order:
            row = self.faces[f]
            for j, a in enumerate(row):
                b = row[(j + 1) % len(row)]
                vertices.setdefault(a, []).append(f)
                edges.setdefault(tuple(sorted((a, b))), []).append((f, a, b))
        valid_edges = {
            edge: (len(rows) == 1 and not self.require_closed)
            or (len(rows) == 2 and rows[0][1:] == rows[1][1:][::-1])
            for edge, rows in edges.items()
        }
        # SHEETS. Element deletion can leave an edge with FOUR incident
        # sides: four hexes around it, two diagonally opposite removed, the
        # two survivors touching along the edge only. That checkerboard is
        # not a degenerate patch -- the faces are sound and no pair of
        # normals cancels -- but the edge is not manifold, so a single-fan
        # normal is not defined. Resolve separate admissible sheets instead
        # of assigning that normal to the whole feature.

        # Such a vertex carries several locally manifold SHEETS rather than
        # one broken fan. The sheets are exactly the connected components
        # of the incident faces when edges with more than two sides are
        # excluded from the linking: each survivor's faces reach each other
        # through that survivor's ORDINARY edges, never across the
        # contested axis. Owner elements are not needed and are not
        # available on every path (the distributed builder has loops only),
        # so connectivity alone decides.

        # Per component: every edge internal to it must be valid under the
        # rule above, and every >2-sided edge it touches must contribute to
        # it exactly one pair of oppositely oriented sides, which is what
        # makes the sheet manifold across the axis. A component failing
        # either is invalid on its own; the other components at that vertex
        # are unaffected.

        # A vertex whose faces form one component has one sheet, with its
        # component validity test and normal. Pair the sides of every
        # contested edge by owning element. A survivor must contribute
        # exactly one oppositely oriented pair there. Orientation alone
        # cannot pair sides when an edge has two sides in each direction
        # and both survivors appear in both directions.
        pair_across = {}
        if self.owners is not None:
            try:
                values: tuple[object, ...] = tuple(self.owners)
            except TypeError as exc:
                raise ValueError("feature owners must have one entry per face") from exc
            if len(values) != len(loops):
                raise ValueError("feature owners must have one entry per face")
            limits = np.iinfo(np.int64)
            own = []
            for owner in values:
                if (
                    isinstance(owner, (bool, np.bool_))
                    or not isinstance(owner, (int, np.integer))
                    or not limits.min <= int(owner) <= limits.max
                ):
                    raise ValueError(
                        "feature owners require representable non-Boolean integer identities"
                    )
                own.append(int(owner))
            for edge, rows in edges.items():
                if len(rows) <= 2:
                    continue
                by_owner: dict[int, list[tuple[int, int, int]]] = {}
                for r in rows:
                    # A negative owner is explicitly unknown, not an
                    # identity shared by otherwise unrelated surviving
                    # cells.
                    if own[r[0]] >= 0:
                        by_owner.setdefault(own[r[0]], []).append(r)
                for side_rows in by_owner.values():
                    if len(side_rows) == 2 and side_rows[0][1:] == side_rows[1][1:][::-1]:
                        pair_across[(edge, side_rows[0][0])] = (side_rows[1][0],)
                        pair_across[(edge, side_rows[1][0])] = (side_rows[0][0],)

        def components(incident: list[int], links: dict[int, set[int]]) -> list[set[int]]:
            sheets: list[set[int]]
            sheets, unseen = [], list(incident)
            while unseen:
                seed = unseen.pop(0)
                if any(seed in sheet for sheet in sheets):
                    continue
                sheet, todo = {seed}, [seed]
                while todo:
                    f = todo.pop()
                    for g in links[f] - sheet:
                        sheet.add(g)
                        todo.append(g)
                sheets.append(sheet)
            return sheets

        def verdicts(a: int, sheets: list[set[int]]) -> list[bool]:
            ok = []
            for sheet in sheets:
                good = True
                for f in sheet:
                    row = self.faces[f]
                    j = row.index(a)
                    for b in (row[j - 1], row[(j + 1) % len(row)]):
                        edge = tuple(sorted((a, b)))
                        rows_here = [r for r in edges[edge] if r[0] in sheet]
                        if len(edges[edge]) > 2:
                            # the sheet's own share of a contested edge
                            # must be one oppositely oriented pair
                            good &= (
                                len(rows_here) == 2 and rows_here[0][1:] == rows_here[1][1:][::-1]
                            )
                        else:
                            good &= valid_edges[edge]
                ok.append(bool(good))
            return ok

        valid_vertices, vertex_sheets, edge_sheets = {}, {}, {}
        for a, incident in vertices.items():
            links: dict[int, set[int]] = {f: set() for f in incident}
            blind: dict[int, set[int]] = {f: set() for f in incident}  # the owner-blind links alone
            contested: dict[int, list[tuple[int, ...]]] = {}
            owner_linked = False
            for f in incident:
                row = self.faces[f]
                j = row.index(a)
                for b in (row[j - 1], row[(j + 1) % len(row)]):
                    edge = tuple(sorted((a, b)))
                    if len(edges[edge]) > 2:
                        contested.setdefault(f, []).append(edge)
                        for g in pair_across.get((edge, f), ()):  # join the pair
                            links[f].add(g)
                            owner_linked = True
                    else:
                        near = [r[0] for r in edges[edge] if r[0] != f]
                        links[f].update(near)
                        blind[f].update(near)
            sheets = components(incident, links)
            # A vertex that touches NO contested edge keeps the original
            # rule exactly: one component or invalid. Splitting there would
            # silently admit a BOWTIE -- two fans meeting at a single
            # point, every edge with two sides or fewer -- which is not a
            # manifold vertex and must stay refused. Sheets describe an
            # edge shared by more than two faces, not to excuse a fan that
            # is disconnected for any other reason.
            if not contested:

                def _edges_of(subset: Iterable[int], a: int = a) -> list[tuple[int, ...]]:
                    return [
                        tuple(sorted((a, b)))
                        for f in subset
                        for b in (
                            self.faces[f][self.faces[f].index(a) - 1],
                            self.faces[f][(self.faces[f].index(a) + 1) % len(self.faces[f])],
                        )
                    ]

                valid = all(valid_edges[e] for e in _edges_of(incident))
                one = valid and len(sheets) == 1
                # A fan that falls apart with no contested edge is a
                # BOWTIE: two fans meeting at a single point. Without owner
                # evidence it stays refused, because one solid pinched to a
                # point and two solids merely touching there are the same
                # picture and only the first is ambiguous. Owners tell them
                # apart. When every component carries exactly one owner and
                # those owners differ, this is several solids touching,
                # each component is that solid's own manifold corner and
                # gets its own normal. Two components of ONE owner is the
                # pinch, an unknown owner decides nothing, and both keep
                # the refusal.

                # A component need not be ONE element: what makes it a
                # corner of its own is that no element has faces in another
                # component. Two cells deleted diagonally through a vertex
                # -- one below it, the other above it on the opposite side
                # -- leave two cavities touching at that point while the
                # solid around them stays whole: each cavity corner is
                # three faces of three survivors, a closed fan with one
                # well-defined normal, and the two corners share no
                # element. The split is admitted when every owner is known
                # and the components' owner sets are pairwise disjoint;
                # feature-fan classification's one owner per component is
                # the special case. An element with faces in two components
                # is the pinch and an unknown owner decides nothing: both
                # keep the refusal.
                split = None
                if self.owners is not None and len(sheets) > 1:
                    groups = [{own[f] for f in sheet} for sheet in sheets]
                    if all(o >= 0 for group in groups for o in group) and sum(
                        len(group) for group in groups
                    ) == len(set().union(*groups)):
                        split = tuple(
                            (frozenset(sheet), all(valid_edges[e] for e in _edges_of(sheet)))
                            for sheet in sheets
                        )
                if split is not None:
                    # As for a contested vertex: the aggregate flag stays
                    # False -- this is not a manifold vertex -- and the
                    # sheets carry the verdict.
                    valid_vertices[a] = False
                    vertex_sheets[a] = edge_sheets[a] = split
                    continue
                valid_vertices[a] = one
                vertex_sheets[a] = edge_sheets[a] = ((frozenset(incident), one),)
                continue
            ok = verdicts(a, sheets)
            valid_vertices[a] = all(ok) and len(sheets) == 1
            vertex_sheets[a] = edge_sheets[a] = tuple(
                (frozenset(sheet), good) for sheet, good in zip(sheets, ok)
            )
            # A CAPPED CAVITY CORNER. Owner pairing is right where a
            # contested edge meets a free surface -- each survivor's two
            # sides there are joined through that survivor's own corner,
            # and shared-feature classification alone would shatter the
            # fan. It is wrong where the vertex is capped: two diagonal
            # cells deleted in one layer with the cells above them intact
            # leave, at the top of the contested edge, two cavity corners
            # -- each two walls of DIFFERENT survivors and the ceiling
            # between them. The owner links then join the two cavities
            # through their ceilings into one sheet holding all four sides
            # of the edge, which is refused. The free end can instead
            # resolve through its separate owner-connected sheets.

            # So, and only where owner-paired classification refuses a
            # vertex it linked by owners: if the owner-blind components are
            # every one a good sheet, the corner normals take them. This
            # cannot change a vertex owner-paired classification accepted:
            # where the blind components already pair every contested side,
            # an owner link either repeats one of their pairs or joins two
            # of them, and joining puts four sides of the edge into one
            # sheet, which is refused. The contested-edge SHARES keep
            # owner-paired classification's sheets (edge_sheets): an edge
            # whose two ends read differently -- owners at a free end,
            # cavities at a capped one -- keeps the pair it had, so every
            # edge query uses the same pair support and only the capped
            # corner's refusal becomes a per-cavity normal.
            if owner_linked and not all(ok):
                blind_sheets = components(incident, blind)
                blind_ok = verdicts(a, blind_sheets)
                if all(blind_ok):
                    vertex_sheets[a] = tuple(
                        (frozenset(sheet), good) for sheet, good in zip(blind_sheets, blind_ok)
                    )
        for name, value in (
            ("_order", order),
            ("_vertices", vertices),
            ("_edges", edges),
            ("_valid_edges", valid_edges),
            ("_valid_vertices", valid_vertices),
            ("_vertex_sheets", vertex_sheets),
            ("_edge_sheets", edge_sheets),
        ):
            object.__setattr__(self, name, value)

    def stars(self, indices: npt.NDArray[np.int64]) -> "tuple[tuple[_Loop, ...], ...]":
        """Return physical patches incident to any selected face vertex."""
        result = []
        for index in indices:
            if (
                isinstance(index, (bool, np.bool_))
                or not isinstance(index, (int, np.integer))
                or not 0 <= int(index) < len(self.faces)
            ):
                raise ValueError("invalid selected feature face")
            incident = {f for v in self.faces[int(index)] for f in self._vertices[v]}
            result.append(
                tuple(
                    self.faces[f]
                    for f in sorted(incident, key=lambda f: tuple(sorted(self.faces[f])))
                )
            )
        return tuple(result)

    def _edge_share(self, f: int, a: int, b: int) -> tuple[list[tuple[Any, ...]], int]:
        """Return f's side rows of edge (a, b) and their row-15 verdict."""
        edge = tuple(sorted((a, b)))
        rows = self._edges[edge]
        # On a contested edge the count that matters is the SHEET's share
        # -- the pair this face belongs to -- not the total number of
        # sides, because feature_normal requires 1 or 2 and the sheet
        # supplies exactly 2. An edge with two sides or fewer uses its
        # single connected sheet.
        if len(rows) <= 2:
            return rows, (len(rows) if self._valid_edges[edge] else -1)

        # The pair must be the same at BOTH endpoints. A face belongs to
        # one sheet at `a` and one at `b`, and those partitions are
        # computed from different fans -- they agree on a checkerboard,
        # where both endpoints see the same two survivors, but nothing here
        # proves they must agree in general. Taking the intersection is
        # fail-closed: identical when they agree, and when they do not the
        # share is not a pair, so the edge is refused exactly as an
        # unresolved one.
        def _share(
            sheets: dict[int, tuple[tuple[Any, ...], ...]],
        ) -> tuple[list[tuple[Any, ...]], bool]:
            sheet_a: frozenset[int]
            sheet_b: frozenset[int]
            sheet_a, sheet_b = (
                next((sh for sh, _ in sheets[v] if f in sh), frozenset()) for v in (a, b)
            )
            mine = [r for r in rows if r[0] in sheet_a and r[0] in sheet_b]
            return mine, len(mine) == 2 and mine[0][1:] == mine[1][1:][::-1]

        mine, good = _share(self._edge_sheets)
        if not good and (
            self._vertex_sheets[a] is not self._edge_sheets[a]
            or self._vertex_sheets[b] is not self._edge_sheets[b]
        ):
            # Only an edge owner-paired classification refused: when capped
            # corners took their owner-blind sheets, a share those sheets
            # agree on at both ends is the edge's pair -- the middle-layer
            # cavity capped above and below.
            blind, blind_good = _share(self._vertex_sheets)
            if blind_good:
                mine, good = blind, True
        # Only a RESOLVED sheet changes the share. When the sheet cannot be
        # resolved the verdict is -1 and the raw normals retain the edge's
        # first two incident rows. No unresolved fan changes the selected
        # geometry.
        return (mine, len(mine)) if good else (rows, -1)

    def face_fields(
        self, face: int, coordinates: npt.NDArray[np.float64], excluded: frozenset[int]
    ) -> npt.NDArray[np.float64]:
        """Return ONE face's geometry() rows without the `excluded` faces.

        Nothing excluded: geometry()[face] bit for bit (the same corner
        arithmetic and sum order; cpp/features.hpp face_fields the same).
        """
        x = np.asarray(coordinates, dtype=float)
        if isinstance(face, (bool, np.bool_)) or not 0 <= int(face) < len(self.faces):
            raise ValueError("invalid feature face")
        if x.ndim != 2 or x.shape[1] != 3 or any(v >= len(x) for v in self.faces[face]):
            raise ValueError("invalid feature coordinate layout")

        def corner(g: int, a: int) -> tuple[npt.NDArray[np.float64], float]:
            row = self.faces[g]
            j = row.index(a)
            u, v = x[row[(j + 1) % len(row)]] - x[a], x[row[j - 1]] - x[a]
            raw = np.cross(u, v)
            return raw, math.atan2(math.sqrt(_dot(raw, raw)), _dot(u, v))

        out = np.full((4, 16), np.nan)
        row = self.faces[face]
        for j, a in enumerate(row):
            for sheet, good in self._vertex_sheets[a]:
                if face not in sheet:
                    continue
                total = np.zeros(3)
                for f in self._vertices[a]:  # incident order, as geometry()
                    if f in sheet and f not in excluded:
                        raw, angle = corner(f, a)
                        total += angle * _unit(raw)
                out[j, :3] = _unit(total) if good else np.full(3, np.nan)
        for j, a in enumerate(row):
            b = row[(j + 1) % len(row)]
            share, count = self._edge_share(face, a, b)
            if count >= 0:
                share = [r for r in share if r[0] not in excluded]
                count = len(share)
            out[j, 15] = count
            for k, (g, _, _) in enumerate(share[:2]):
                out[j, 3 + 6 * k : 6 + 6 * k] = corner(g, a)[0]
                out[j, 6 + 6 * k : 9 + 6 * k] = corner(g, b)[0]
        return out

    def geometry(self, coordinates: npt.ArrayLike) -> npt.NDArray[np.float64]:
        x = np.asarray(coordinates, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or any(v >= len(x) for v in self._vertices):
            raise ValueError("invalid feature coordinate layout")
        # Rows: vertex pseudonormal (3), two incident edge endpoint raw
        # normals (12), edge incidence (1; -1 means invalid). NaNs mark
        # invalid vertices.
        out = np.full((len(self.faces), 4, 16), np.nan)
        corners, angles = {}, {}
        for f in self._order:
            row = self.faces[f]
            for j, a in enumerate(row):
                u, v = x[row[(j + 1) % len(row)]] - x[a], x[row[j - 1]] - x[a]
                raw = np.cross(u, v)
                corners[f, a] = raw
                angles[f, a] = math.atan2(math.sqrt(_dot(raw, raw)), _dot(u, v))
        for a, incident in self._vertices.items():
            # One pseudonormal PER SHEET, written only to that sheet's own
            # faces. The array is already indexed by (face, corner), so a
            # query on a selected face reads its own sheet without any
            # caller knowing sheets exist. A vertex with a single sheet
            # -- every vertex of a manifold surface -- sums all incident
            # faces in their stored order and writes one normal to all of
            # them.
            for sheet, good in self._vertex_sheets[a]:
                total = np.zeros(3)
                for f in incident:  # incident order, not set order
                    if f in sheet:
                        total += angles[f, a] * _unit(corners[f, a])
                normal = _unit(total) if good else np.full(3, np.nan)
                for f in incident:
                    if f in sheet:
                        out[f, self.faces[f].index(a), :3] = normal
        for f, row in enumerate(self.faces):
            for j, a in enumerate(row):
                b = row[(j + 1) % len(row)]
                share, out[f, j, 15] = self._edge_share(f, a, b)
                # The raw normals must come from the SAME rows the count
                # above describes: on a contested edge feature_normal reads
                # `count` pairs from these slots, and the sheet's pair is
                # not in general the first two of the edge's rows.
                for k, (g, _, _) in enumerate(share[:2]):
                    out[f, j, 3 + 6 * k : 6 + 6 * k] = corners[g, a]
                    out[f, j, 6 + 6 * k : 9 + 6 * k] = corners[g, b]
        return out


@dataclass(frozen=True)
class FeatureBinding:
    """A complete physical surface and the selected faces' rows in it."""

    topology: "FeatureGeometry"
    loops: "tuple[_Loop, ...]"
    selected: list[list[int]]
    indices: npt.NDArray[np.int64]
    stars: "_Stars"

    def evidence(
        self,
        coordinates: npt.NDArray[np.float64],
        lanes: npt.ArrayLike | None = None,
        masked: list[Any] | None = None,
    ) -> "FeatureEvidence":
        """Return the selected faces' evidence.

        (one geometric body) `lanes`: the selected faces that are lanes
        this step (indices into `selected`); the others (eroded, floor or
        masked by validity) are EXCLUDED -- they block no lane and
        contribute to no feature normal, and a lane whose star touches one
        has its rows recomputed (FeatureTopology.face_fields). None: every
        selected face is a lane (the ordinary evidence). (rim rule) the
        SHADOW: every physical face that is not a lane -- the excluded ones
        by reason (`masked`: the selected indices masked by validity,
        reason 1; the other excluded, eroded or floor, reason 0) and the
        unselected physical faces (contact.surf_all off, reason 2) -- the
        closed surface's other faces, against which a lane's side test is
        certified.
        """
        fields = self.topology.geometry(coordinates)[self.indices]
        excluded: frozenset[_Loop] = frozenset()
        shadow: tuple[tuple[_Loop, int], ...] = ()
        surface: tuple[_Loop, ...] = ()
        if lanes is not None:
            surface = tuple(tuple(loop) for loop in self.loops)
            physical = np.zeros(len(self.loops), dtype=bool)
            physical[self.indices] = True
            invalid = (
                set()
                if masked is None
                else {int(self.indices[int(i)]) for i in np.asarray(masked, dtype=np.int64)}
            )
            lane_set = {int(self.indices[int(i)]) for i in np.asarray(lanes, dtype=np.int64)}
            shadow = tuple(
                (tuple(self.loops[f]), (2 if not physical[f] else 1 if f in invalid else 0))
                for f in range(len(self.loops))
                if f not in lane_set
            )
            lane = np.zeros(len(self.indices), dtype=bool)
            lane[np.asarray(lanes, dtype=np.int64)] = True
            dropped = frozenset(int(self.indices[i]) for i in np.flatnonzero(~lane))
            if dropped:
                excluded = frozenset(tuple(self.loops[f]) for f in dropped)
                fields = np.array(fields)
                for i in np.flatnonzero(lane):
                    if any(tuple(patch) in excluded for patch in self.stars[i]):
                        fields[i] = self.topology.face_fields(
                            int(self.indices[i]), coordinates, dropped
                        )
        return FeatureEvidence(
            tuple(self.loops[int(f)] for f in self.indices),
            fields,
            self.stars,
            coordinates,
            excluded=excluded,
            shadow=shadow,
            surface=surface,
        )


@dataclass(frozen=True)
class FeatureEvidence:
    """Evaluation-local owner evidence, with original oriented loops."""

    loops: "tuple[_Loop, ...]"
    fields: npt.NDArray[np.float64]
    stars: "_Stars | None" = None
    coordinates: npt.NDArray[np.float64] | None = None
    anchors: "tuple[_Loop, ...] | None" = None
    excluded: "frozenset[_Loop]" = frozenset()
    shadow: "tuple[tuple[_Loop, int], ...]" = ()  # Loop and reason per excluded face.
    surface: "tuple[_Loop, ...]" = ()
    # The complete surface includes all participating and excluded faces.

    def check_normal(
        self, face: int, vertices: Sequence[int], weights: Sequence[float] | npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64] | None:
        """Return the shared normal, or None for a facet interior."""
        loop = self.loops[face]
        if (
            len(vertices) != len(loop)
            or len(weights) != len(vertices)
            or set(vertices) != set(loop)
        ):
            raise ValueError("feature evidence and selected face disagree")
        by_vertex = dict(zip(vertices, weights))
        return feature_normal(self.fields[face], [by_vertex[v] for v in loop])

    def eligible(
        self,
        face: int,
        vertices: Sequence[int | np.int64],
        weights: npt.NDArray[np.float64],
        point: npt.ArrayLike,
        distance2: float,
        *,
        kernels: "ContactKernels",
        projections: dict[tuple[int, ...], tuple[float, ...]] | None = None,
        blocker: dict[str, Any] | None = None,
    ) -> bool:
        """Check local physical-feature admissibility, not solid distance.

        Every incident patch participates, independent of force selection,
        except (one geometric body) the selected faces that are not lanes
        this step (`excluded`: eroded, floor or masked by validity)
        -- contact's body does not contain them. A closer point on any
        participating patch blocks this feature. Coordinates are current
        owner data; only connectivity may be retained. ``projections`` is
        optional scratch for ONE query in ONE evaluation. Keys retain the
        oriented patch loop (not its sorted vertex set). ``blocker`` (a
        dict, the selection witness) receives the blocking patch, its
        projection and the allowance at a False answer; no solve is added.
        (cpp/features.hpp FeatureBlocker the same) Counters record actual
        solves; cached failures are never suppressed.
        """
        if not shared_feature(weights):
            return True
        stars = self._require_stars()
        if self.coordinates is None:
            raise ValueError("missing physical feature support")
        if not math.isfinite(distance2) or distance2 < 0:
            raise ValueError("invalid shared-feature distance")
        loop = self.loops[face]
        if len(vertices) != len(loop) or set(vertices) != set(loop):
            raise ValueError("feature evidence and selected face disagree")
        by_vertex = dict(zip(vertices, weights))
        # Validate the payload before any geometric work. An unresolved
        # pseudonormal is different from malformed data: a strictly closer
        # incident patch can prove this feature irrelevant without using
        # it.
        data, ordered, support = _feature_layout(self.fields[face], [by_vertex[v] for v in loop])
        anchor = loop if self.anchors is None else self.anchors[face]
        active = {anchor[j] for j, v in enumerate(loop) if by_vertex[v] > 0}
        x = np.asarray(point, dtype=float)
        coordinates = np.asarray(self.coordinates)
        if (
            x.shape != (3,)
            or not np.all(np.isfinite(x))
            or coordinates.ndim != 2
            or coordinates.shape[1] != 3
        ):
            raise ValueError("invalid physical feature coordinates")
        seen = False
        for patch in stars[face]:
            if not active.issubset(patch):
                continue
            if self.excluded and tuple(patch) in self.excluded:
                continue  # not a lane: contact's body does not contain it
            seen = True
            if len(patch) not in (3, 4) or any(v < 0 or v >= len(coordinates) for v in patch):
                raise ValueError("physical feature vertex out of range")
            key = tuple(patch)
            cached = None if projections is None else projections.get(key)
            if cached is None:
                pts = coordinates[np.asarray(patch, dtype=np.int64)]
                normal = kernels.polygon_normal_newell(pts)
                other = kernels.face_closest_eval(list(patch), pts, normal, x, assume_ordered=True)
                other2 = float(other[6])
                if not np.isfinite(other2) or other2 < 0:
                    raise ValueError("invalid physical feature projection")
                radius = max(float(np.abs(x).max()), float(np.abs(pts).max()))
                if projections is not None:
                    projections[key] = other2, radius
            else:
                other2, radius = cached
            # Existing distance roundoff allowance; CP certificate
            # tolerances are unchanged. A computed closer point is already
            # a blocker.
            d2 = max(float(distance2), other2)
            eps = np.finfo(float).eps
            allowance = 256.0 * eps * ((d2 + math.sqrt(d2) * radius) + eps * radius * radius)
            if other2 < distance2 - allowance:
                if blocker is not None:
                    blocker.update(
                        patch=tuple(int(v) for v in patch), other2=other2, allowance=allowance
                    )
                return False
        if not seen:
            raise ValueError("physical feature support misses its incident patches")
        _feature_normal_supported(data, ordered, support)
        return True

    def _require_stars(self) -> "_Stars":
        if self.stars is None or len(self.stars) != len(self.loops):
            raise ValueError("missing physical feature support")
        return self.stars

    def lane_stars(self) -> "_Stars":
        """Exclude inactive patches from the native face stars."""
        stars = self._require_stars()
        if not self.excluded:
            return stars
        return tuple(
            tuple(patch for patch in star if tuple(patch) not in self.excluded) for star in stars
        )

    def classify(
        self,
        face: int,
        vertices: Sequence[int | np.int64],
        weights: npt.NDArray[np.float64],
        delta: npt.ArrayLike,
        distance2: float,
        gap: float,
        dip: float,
    ) -> tuple[float, float, bool]:
        loop = self.loops[face]
        if len(vertices) != len(loop) or set(vertices) != set(loop):
            raise ValueError("feature evidence and selected face disagree")
        by_vertex = dict(zip(vertices, weights))
        ordered = [by_vertex[v] for v in loop]
        if self.excluded and shared_feature(ordered) and self.rim_feature(face, ordered):
            # (rim rule) a feature touching an excluded face is one-sided:
            # its side is not a certificate (the rim rule decides it from
            # membership), so an exactly tangent point is provisionally
            # outside, not refused
            normal = feature_normal(self.fields[face], ordered)
            signed = (
                _dot(np.asarray(delta, dtype=np.float64), normal) if normal is not None else 1.0
            )
            if signed == 0 and distance2 > 0:
                return math.sqrt(distance2), 0.0, True
        return classify_feature(self.fields[face], ordered, delta, distance2, gap, dip)

    def rim_feature(self, face: int, ordered: list[np.float64]) -> bool:
        """Check whether the closest feature lies on an excluded patch."""
        anchor = self.loops[face] if self.anchors is None else self.anchors[face]
        active = {anchor[j] for j, w in enumerate(ordered) if w > 0}
        return any(
            active.issubset(patch) and tuple(patch) in self.excluded
            for patch in self._require_stars()[face]
        )


def feature_binding(
    topo: "ContactTopology", kernels: "ContactKernels", reverse: bool = False
) -> "FeatureBinding":
    """Return the cached input-only topology binding."""
    body = int(reverse)
    selected = topo.bullet_master_el_verts if reverse else topo.master_el_verts_ord[0]
    physical = topo.feature_surfaces[body]
    # Explicit local open-patch fixtures do not carry a volume boundary.
    source = selected if physical is None else physical
    # Owners are a second INPUT to the topology, so the cache must key on
    # them too. They are replaced on the same line as the loops, so `source
    # is` already covers the ordinary rebuild -- but a binding built before
    # owners existed, or for a body that has none, must not be reused once
    # they appear. Identity, not equality: these are arrays.
    owners = getattr(topo, "feature_owners", [None, None])[body] if physical is not None else None
    key = (body, kernels.name)
    old = topo.feature_cache.get(key)
    if old is not None and old[0] is source and old[1].selected is selected and old[2] is owners:
        return old[1]
    loops = tuple(map(tuple, source))
    lookup = {tuple(sorted(row)): i for i, row in enumerate(loops)}
    indices = np.asarray([lookup[tuple(sorted(row))] for row in selected], dtype=np.int64)
    indices.flags.writeable = False
    factory = kernels.feature_topology or FeatureTopology
    topology = (
        factory(loops, require_closed=physical is not None)
        if owners is None
        else factory(loops, require_closed=physical is not None, owners=[int(o) for o in owners])
    )
    binding = FeatureBinding(topology, loops, selected, indices, tuple(topology.stars(indices)))
    topo.feature_cache[key] = (source, binding, owners)
    return binding


def shared_feature(weights: Sequence[float] | npt.NDArray[np.float64]) -> bool | np.bool_:
    """Exact clamped CP support; used only after candidate validation."""
    active = np.flatnonzero(np.asarray(weights) > 0)
    return len(active) == 1 or (
        len(active) == 2
        and (
            (int(active[0]) + 1) % len(weights) == active[1]
            or (int(active[1]) + 1) % len(weights) == active[0]
        )
    )


def same_feature(
    vertices: Sequence[int] | npt.NDArray[np.int64],
    weights: Sequence[float] | npt.NDArray[np.float64],
    other_vertices: Sequence[int] | npt.NDArray[np.int64],
    other_weights: Sequence[float] | npt.NDArray[np.float64],
) -> bool:
    """Check exact physical boundary identity, never a distance tolerance.

    IDs must share a numbering space (global across peers, compact
    locally). A positive third weight is interior even when arbitrarily
    small.
    """
    if not shared_feature(weights) or not shared_feature(other_weights):
        return False
    return {v for v, w in zip(vertices, weights) if w > 0} == {
        v for v, w in zip(other_vertices, other_weights) if w > 0
    }


def reorder_feature_fields(
    source: Sequence[int], target: Sequence[int], fields: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Reindex owner evidence; reverse edge parameters, never normals."""
    if len(source) != len(target) or set(source) != set(target):
        raise ValueError("feature loop mismatch")
    out = np.full((4, 16), np.nan)
    for j, a in enumerate(target):
        b = target[(j + 1) % len(target)]
        k = source.index(a)
        out[j, :3] = fields[k, :3]
        if source[(k + 1) % len(source)] == b:
            out[j, 3:] = fields[k, 3:]
        elif source[k - 1] == b:
            row = fields[(k - 1) % len(source)]
            out[j, 15] = row[15]
            for side in range(2):
                out[j, 3 + 6 * side : 6 + 6 * side] = row[6 + 6 * side : 9 + 6 * side]
                out[j, 6 + 6 * side : 9 + 6 * side] = row[3 + 6 * side : 6 + 6 * side]
        else:
            raise ValueError("feature loop is not a cyclic permutation")
    return out


def _feature_layout(
    data: npt.ArrayLike, weights: list[float]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], tuple[int, ...]]:
    """Validate payload and return vertex/oriented-edge support.

    Edge count -1 is the producer's explicit unresolved-topology marker;
    it is refused when its geometry is needed. Other invalid counts are
    malformed payloads and are refused before a candidate can be discarded.
    """
    data = np.asarray(data, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if data.shape != (4, 16):
        raise ValueError("invalid shared-feature layout")
    if w.ndim != 1 or len(w) not in (3, 4) or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("invalid shared-feature weights")
    active = np.flatnonzero(w > 0)
    support: tuple[int, ...]
    if len(active) == 1:
        support = (int(active[0]),)
    elif len(active) == 2:
        a, b = map(int, active)
        if (b + 1) % len(w) == a:
            a, b = b, a
        if (a + 1) % len(w) != b:
            return data, w, ()
        if data[a, 15] not in (-1, 1, 2):
            raise _refuse("invalid/nonmanifold shared contact edge")
        support = (a, b)
    elif len(active) > 2:
        support = ()
    else:
        raise ValueError("empty shared-feature weights")
    return data, w, support


def _feature_normal_supported(
    data: npt.NDArray[np.float64], w: npt.NDArray[np.float64], support: tuple[int, ...]
) -> npt.NDArray[np.float64] | None:
    if len(support) == 1:
        normal = data[support[0], :3]
    elif len(support) == 2:
        a, b = support
        row = data[a]
        count = row[15]
        if count == -1:
            raise _geometry_refuse("invalid/nonmanifold shared contact edge")
        if count not in (1, 2):
            raise _refuse("invalid/nonmanifold shared contact edge")
        t = float(w[b]) / float(w[a] + w[b])
        normal = np.zeros(3)
        for k in range(int(count)):
            start = row[3 + 6 * k : 6 + 6 * k]
            end = row[6 + 6 * k : 9 + 6 * k]
            normal += _unit((1.0 - t) * start + t * end)
        normal = _unit(normal)
    else:
        return None
    if not np.all(np.isfinite(normal)):
        raise _geometry_refuse("degenerate/nonmanifold shared contact feature")
    return normal


def feature_normal(
    data: npt.NDArray[np.float64], weights: list[float]
) -> npt.NDArray[np.float64] | None:
    """Return the validated pseudonormal, or None for a facet interior."""
    return _feature_normal_supported(*_feature_layout(data, weights))


def classify_feature(
    data: npt.NDArray[np.float64],
    weights: list[float],
    delta: npt.ArrayLike,
    distance2: float,
    gap: float,
    dip: float,
) -> tuple[float, float, bool]:
    """Classify an admitted closest feature; retain facet interiors.

    Exact zero weights define clamped support. The caller must establish
    local physical-feature eligibility before interpreting this signed
    distance.
    """
    delta = np.asarray(delta, dtype=np.float64)
    if delta.shape != (3,):
        raise ValueError("invalid shared-feature layout")
    normal = feature_normal(data, weights)
    if normal is None:
        return gap, dip, False
    signed = _dot(delta, normal)
    if not math.isfinite(signed) or not math.isfinite(distance2) or distance2 < 0:
        raise ValueError("invalid shared-feature distance")
    if signed == 0 and distance2 > 0:
        raise ValueError("ambiguous shared contact side")
    return math.copysign(math.sqrt(distance2), signed), 0.0, True


def rim_test(
    shadow: tuple[Any, ...],
    coordinates: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    d2_sel: float,
    *,
    kernels: "ContactKernels",
) -> tuple[float, int] | None:
    """Check whether the selected lane certifies the side at x.

    Certified iff every shadow face is farther than the lane by the
    eligibility allowance; a shadow face beyond twice the lane's distance
    by its box is not evaluated. Returns None (certified) or (d2 of the
    nearest shadow face, its reason). Every physically retained excluded
    face participates, independently of its exclusion reason.
    """
    if not shadow:
        return None
    x = np.asarray(x, dtype=float)
    eps = np.finfo(float).eps
    best = None
    for loop, reason in shadow:
        pts = coordinates[np.asarray(loop, dtype=np.int64)]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        dx = max(float(lo[0]) - float(x[0]), float(x[0]) - float(hi[0]), 0.0)
        dy = max(float(lo[1]) - float(x[1]), float(x[1]) - float(hi[1]), 0.0)
        dz = max(float(lo[2]) - float(x[2]), float(x[2]) - float(hi[2]), 0.0)
        if dx * dx + dy * dy + dz * dz > 4.0 * d2_sel:
            continue
        normal = kernels.polygon_normal_newell(pts)
        other2 = float(
            kernels.face_closest_eval(list(loop), pts, normal, x, assume_ordered=True)[6]
        )
        if not np.isfinite(other2) or other2 < 0:
            raise ValueError("invalid shadow face projection")
        radius = max(float(np.abs(x).max()), float(np.abs(pts).max()))
        d2 = max(float(d2_sel), other2)
        allowance = 256.0 * eps * ((d2 + math.sqrt(d2) * radius) + eps * radius * radius)
        if other2 - allowance <= d2_sel:
            if best is None or other2 < best[0]:
                best = (other2, int(reason))
    return best
