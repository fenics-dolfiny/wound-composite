"""Eroding contact surface: fixed face adjacency and mutable active view.

FaceAdjacency records every volume face, its owners and the loop oriented
outward from each owner in the reference geometry. ActiveSurface selects
faces with exactly one live owner, using that owner's loop. Deletion
rebuilds this view and exposes interior faces; unselected original exterior
faces remain excluded. Surface deltas drive history remapping and closure.

Pure NumPy over index arrays; the mesh walk belongs to contact.setup.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from imppy.contact.geometry import (
    _NEWELL_NORM_FLOOR,
    _newell_area_norm,
    _polygon_normal_newell_checked,
    polygon_normal_newell,
)

if TYPE_CHECKING:
    from typing import Literal, overload

    from imppy.contact.distributed.entries import SlaveEntries
    from imppy.contact.setup import ContactTopology

    _Retained = tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]
    _NodeMeasures = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    _WithParticipation = tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]
    ]


@dataclass(frozen=True, slots=True)
class FaceAdjacency:
    """The immutable face-element adjacency of the whole mesh."""

    n_faces: int
    n_el: int
    keys: tuple  # per face: the sorted vertex tuple, its identity
    owners: npt.NDArray[np.int64]  # (n_faces, 2) element ids, -1 = no second owner
    loops: (
        tuple  # per face: (loop outward from owners[f, 0], loop outward from owners[f, 1] or None)
    )
    body: npt.NDArray[np.int64]  # The body of each face's owners.
    el_verts: tuple[tuple[int, ...], ...]
    el_body: npt.NDArray[np.int64]
    key_index: dict[tuple[int, ...], int]


@dataclass(frozen=True, slots=True)
class ActiveSurface:
    """The active faces of one body at one instant, in adjacency order."""

    face_ids: npt.NDArray[np.int64]  # adjacency face ids
    loops: tuple  # per active face, the loop outward from its surviving owner
    owner: npt.NDArray[np.int64]  # the surviving owner element per active face
    nodes: npt.NDArray[np.int64]  # sorted unique vertices of the active faces
    trib_area: dict[
        int, float
    ]  # node -> reference tributary area [m^2], the faces' areas shared equally
    physical_loops: tuple = ()  # complete live boundary, including unselected exterior faces
    physical_owner: npt.NDArray[np.int64] | tuple[()] = ()


def _face_cross(pts: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Twice the oriented area of one face or a batch of equal width."""
    if pts.shape[-2] == 3:
        u, v = pts[..., 1, :] - pts[..., 0, :], pts[..., 2, :] - pts[..., 0, :]
    elif pts.shape[-2] == 4:
        u, v = pts[..., 2, :] - pts[..., 0, :], pts[..., 3, :] - pts[..., 1, :]
    else:
        raise ValueError("contact face area requires 3 or 4 vertices")
    return np.asarray(np.cross(u, v), dtype=np.float64)


def face_area(pts: npt.NDArray[np.float64]) -> float:
    """Return the reference area of a triangle or quadrilateral face."""
    return 0.5 * _newell_area_norm(_face_cross(pts))


def _reference_face_areas(
    loops: Sequence[Sequence[int]], reference: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Match the scalar face-area rounding used by distributed setup."""
    return _face_areas(loops, reference, scalar_norm=True)


def _face_areas(
    loops: Sequence[Sequence[int]], reference: npt.NDArray[np.float64], *, scalar_norm: bool
) -> npt.NDArray[np.float64]:
    """Preserve each caller's norm order and rescale exceptional rows."""
    result = np.empty(len(loops), dtype=float)
    lengths = np.fromiter((len(loop) for loop in loops), dtype=np.int64, count=len(loops))
    for width in np.unique(lengths):
        rows = np.flatnonzero(lengths == width)
        cross = _face_cross(reference[np.asarray([loops[i] for i in rows], dtype=np.int64)])
        if scalar_norm:
            for j, row in enumerate(rows):
                result[row] = 0.5 * _newell_area_norm(cross[j].copy())
            continue
        with np.errstate(over="ignore", under="ignore"):
            magnitudes = np.linalg.norm(cross, axis=1)
            exceptional = (magnitudes < _NEWELL_NORM_FLOOR) | ~np.isfinite(magnitudes)
            for j in np.flatnonzero(exceptional):
                magnitudes[j] = _newell_area_norm(cross[j], float(magnitudes[j]))
            result[rows] = 0.5 * magnitudes
    return result


def build_face_adjacency(
    face_vertices: list[list[int]],
    face_elements: list[list[int]],
    el_verts: list[list[int]],
    el_body: npt.ArrayLike,
    ref_coords: npt.ArrayLike,
) -> FaceAdjacency:
    """Validate and freeze the adjacency.

    face_vertices  per mesh face, its vertex ids in the mesh's loop order
    face_elements  per mesh face, the ids of its adjacent volume elements
                   (1 or 2)
    el_verts       per element, its vertex ids
    el_body        per element, its body code (0 plate, 1 bullet)
    ref_coords     (n_verts, 3) reference coordinates

    Every face must have one or two owners, both of one body, and every
    vertex of the face must be a vertex of each owner; the orientation is
    decided per owner from the owner's reference centroid and must be
    decidable (a non-zero normal, a non-zero centroid offset).
    """
    ref_coords = np.asarray(ref_coords, dtype=float)
    n_el = len(el_verts)
    # Own fixed body identity: caller aliases must not invalidate the
    # adjacency's face bodies or identity-keyed membership topology cache.
    el_body = np.array(el_body, dtype=np.int64, copy=True)
    if el_body.shape != (n_el,):
        raise ValueError("face adjacency: el_body must have one entry per element")
    cell_vertices = tuple(tuple(int(v) for v in vs) for vs in el_verts)
    el_vsets = [frozenset(vs) for vs in cell_vertices]
    el_cent = np.array([ref_coords[list(vs)].mean(axis=0) for vs in cell_vertices]).reshape(n_el, 3)
    n_faces = len(face_vertices)
    if len(face_elements) != n_faces:
        raise ValueError("face adjacency: one element list per face")
    keys, owners, loops, body = (
        [],
        np.full((n_faces, 2), -1, dtype=np.int64),
        [],
        np.zeros(n_faces, dtype=np.int64),
    )
    key_index: dict[tuple[int, ...], int] = {}
    for f in range(n_faces):
        verts = tuple(int(v) for v in face_vertices[f])
        if len(verts) < 3 or len(set(verts)) != len(verts):
            raise ValueError(f"face adjacency: face {f} has a degenerate vertex loop {verts}")
        els = [int(e) for e in face_elements[f]]
        if len(els) not in (1, 2) or len(set(els)) != len(els):
            raise ValueError(f"face adjacency: face {f} has {len(els)} owners, expected 1 or 2")
        key = tuple(sorted(verts))
        if key in key_index:
            raise ValueError(f"face adjacency: face {f} repeats the face {key_index[key]}")
        fset = frozenset(verts)
        loop_pair = []
        for k, e in enumerate(els):
            if not (0 <= e < n_el):
                raise ValueError(f"face adjacency: face {f} names element {e} of {n_el}")
            if not fset <= el_vsets[e]:
                raise ValueError(f"face adjacency: face {f} is not a face of its owner {e}")
            if k == 0:
                pts = ref_coords[list(verts)]
                normal = _polygon_normal_newell_checked(pts)
                if normal is None:
                    raise ValueError(f"face adjacency: face {f} has no nondegenerate normal")
                nrm = normal
                face_center = pts.mean(axis=0)
            off = face_center - el_cent[e]
            dot = float(np.dot(nrm, off))
            if not (np.isfinite(dot) and abs(dot) > 0.0):
                raise ValueError(
                    f"face adjacency: the orientation of face {f} from element {e} is undecidable"
                )
            loop_pair.append(verts if dot > 0.0 else tuple(reversed(verts)))
            owners[f, k] = e
        if len(els) == 2 and el_body[els[0]] != el_body[els[1]]:
            raise ValueError(f"face adjacency: face {f} is shared by two bodies")
        body[f] = el_body[els[0]]
        loops.append((loop_pair[0], loop_pair[1] if len(loop_pair) == 2 else None))
        keys.append(key)
        key_index[key] = f
    owners.flags.writeable = False
    body.flags.writeable = False
    el_body.flags.writeable = False
    return FaceAdjacency(
        n_faces=n_faces,
        n_el=n_el,
        keys=tuple(keys),
        owners=owners,
        loops=tuple(loops),
        body=body,
        el_verts=cell_vertices,
        el_body=el_body,
        key_index=key_index,
    )


def active_surface(
    adj: FaceAdjacency,
    cell_active: npt.ArrayLike,
    body: int,
    ref_coords: npt.ArrayLike,
    *,
    selected_exterior: frozenset[tuple[int, ...]] | None = None,
    expose_interior: bool = True,
) -> ActiveSurface:
    """Return one body's active view: faces with EXACTLY one active owner.

    `selected_exterior`, a set of face keys, restricts the EXTERIOR faces
    to the ones a run selected at setup; interior faces exposed by deletion
    are active when `expose_interior` (the default) and never contact faces
    otherwise (a surviving reference-exterior face retains its nodes in the
    domain; a newly exposed interior face does not enter it). The complete
    physical boundary (physical_loops) is unaffected either way.
    `cell_active` is the per-element activity; a deleted element has
    activity 0.
    """
    act = np.asarray(cell_active, dtype=float)
    if act.shape != (adj.n_el,):
        raise ValueError(
            f"active surface: cell_active must have shape ({adj.n_el},), got {act.shape}"
        )
    if not np.all(np.isfinite(act)) or np.any(act < 0.0):
        raise ValueError("active surface: cell_active must be finite and non-negative")
    a0 = act[adj.owners[:, 0]] > 0.0
    has1 = adj.owners[:, 1] >= 0
    a1 = np.zeros(adj.n_faces, dtype=bool)
    a1[has1] = act[adj.owners[has1, 1]] > 0.0
    active = (adj.body == int(body)) & (a0 != a1)  # exactly one live owner
    physical_ids = np.flatnonzero(active)
    physical_loops = tuple(adj.loops[f][0 if a0[f] else 1] for f in physical_ids)
    # The same surviving side, as an element id. An edge shared by four
    # faces is disambiguated by which element still owns each of them: the
    # two faces of one survivor are its oriented pair there, and
    # orientation alone cannot tell them from the two of the other
    # survivor.
    physical_owner = np.array(
        [adj.owners[f, 0 if a0[f] else 1] for f in physical_ids], dtype=np.int64
    )
    if selected_exterior is not None:
        # Only live exterior faces of this body consult the selection set.
        exterior_ids = physical_ids[~has1[physical_ids]]
        active[exterior_ids] = [adj.keys[f] in selected_exterior for f in exterior_ids]
    if not expose_interior:
        active[has1] = False  # (EXPOSURE) exposed interior faces are not contact faces
    ids = np.flatnonzero(active)
    loops, owner = [], np.empty(ids.size, dtype=np.int64)
    trib: dict[int, float] = {}
    ref_coords = np.asarray(ref_coords, dtype=float)
    for k, f in enumerate(ids):
        side = 0 if a0[f] else 1
        owner[k] = adj.owners[f, side]
        loop = adj.loops[f][side]
        loops.append(loop)
        area = face_area(ref_coords[list(loop)])
        share = area / len(loop)
        for v in loop:
            trib[int(v)] = trib.get(int(v), 0.0) + share
    nodes = np.array(sorted(trib), dtype=np.int64)
    return ActiveSurface(
        face_ids=ids,
        loops=tuple(loops),
        owner=owner,
        nodes=nodes,
        trib_area=trib,
        physical_loops=physical_loops,
        physical_owner=physical_owner,
    )


def face_id_map(
    old_loops: list[list[int]], new_loops: tuple[tuple[int, ...], ...]
) -> tuple[npt.NDArray[np.int64], ...]:
    """Map old to new face indices (-1: gone) and find the exposed ones."""
    new_index = {tuple(sorted(int(v) for v in loop)): i for i, loop in enumerate(new_loops)}
    old2new = np.full(len(old_loops), -1, dtype=np.int64)
    seen = np.zeros(len(new_loops), dtype=bool)
    for i, loop in enumerate(old_loops):
        j = new_index.get(tuple(sorted(int(v) for v in loop)), -1)
        old2new[i] = j
        if j >= 0:
            seen[j] = True
    added = np.where(~seen)[0]
    return old2new, added


class ShareTable(NamedTuple):
    """A slave body's per-entry shares, with the entries grouped per node.

    The first three fields form the (vertex, face, share) table. ORIENTED
    entries carry an outward reference normal; UNORIENTED entries carry a
    scalar share and a zero normal row, as used for retained orphan
    support. `normals` is None when the producer supplies no orientation
    authority. A face table (face_share_arrays) also carries its immutable
    grouping and reference orientation, fixed between topology rebuilds:
    `loop_ptr` (faces + 1: face f's entries are f's loop as given, in
    [loop_ptr[f], loop_ptr[f + 1])) and `signs` (per entry, +1 / -1: the
    outward normal is +/- the loop's Newell normal). These loops/signs
    support current per-entry face normals and slave material/contact
    frames; reference area shares support eligibility and reporting, not
    the episode stiffness. A compact entry_table without loops retains its
    delivered normal rows.
    """

    verts: npt.NDArray[np.int64]
    faces: npt.NDArray[np.int64]
    shares: npt.NDArray[np.float64]
    normals: npt.NDArray[np.float64] | None
    node_ptr: npt.NDArray[np.int64] | None
    node_entries: npt.NDArray[np.int64] | None
    oriented: npt.NDArray[np.bool_] | None = None
    loop_ptr: npt.NDArray[np.int64] | None = None
    signs: npt.NDArray[np.int8] | None = None


def _node_csr(
    verts: npt.NDArray[np.int64], n_verts: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    node_entries = np.argsort(verts, kind="stable").astype(np.int64)
    node_ptr = np.zeros(int(n_verts) + 1, dtype=np.int64)
    np.add.at(node_ptr, verts + 1, 1)
    np.cumsum(node_ptr, out=node_ptr)
    return node_ptr, node_entries


def entry_table(
    slave_entries: SlaveEntries | None, lookup: dict[int, int], n_verts: int
) -> ShareTable:
    """Build a compact view's declared entry table, one entry per item.

    None (no table delivered): an empty table without normals, which the
    pair site refuses.
    """
    if slave_entries is None:  # ABSENT: an empty table without normals -- the pair site refuses it
        empty = np.zeros(0, dtype=np.int64)
        return ShareTable(empty, empty.copy(), np.zeros(0), None, None, None, None)
    vertices, shares, normals, oriented = [], [], [], []
    for g, items in slave_entries.items():
        for share, normal in items:
            vertices.append(lookup[g])
            shares.append(float(share))
            oriented.append(normal is not None)
            normals.append(np.zeros(3) if normal is None else np.asarray(normal, dtype=float))
    verts = np.asarray(vertices, dtype=np.int64)
    node_ptr, node_entries = _node_csr(verts, n_verts)
    return ShareTable(
        verts,
        np.arange(verts.size, dtype=np.int64),
        np.asarray(shares, dtype=float),
        np.asarray(normals, dtype=float).reshape(-1, 3),
        node_ptr,
        node_entries,
        np.asarray(oriented, dtype=bool),
    )


def owner_centres(
    owner_triplet: tuple[npt.NDArray[np.int64], ...], ref_coords: npt.ArrayLike, n_faces: int
) -> npt.NDArray[np.float64]:
    """Return each face's owner element centroid from an owner triple."""
    idx, ptr, count = (np.asarray(a, dtype=np.int64) for a in owner_triplet)
    if (
        count.shape != (n_faces,)
        or np.any(count <= 0)
        or not np.array_equal(np.bincount(ptr, minlength=n_faces), count)
    ):
        raise ValueError("contact face orientation requires one valid owner per face")
    ref_coords = np.asarray(ref_coords, dtype=float)
    out = np.empty((n_faces, 3))
    for d in range(3):
        out[:, d] = np.bincount(ptr, weights=ref_coords[idx, d], minlength=n_faces) / count
    return out


def element_centres(
    owner: npt.NDArray[np.int64], el_verts: tuple[tuple[int, ...], ...], ref_coords: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return each face's owner element centroid from `el_verts`."""
    ref_coords = np.asarray(ref_coords, dtype=float)
    return np.array([ref_coords[list(el_verts[int(e)])].mean(axis=0) for e in owner]).reshape(-1, 3)


def immutable_share_table(table: ShareTable) -> ShareTable:
    """Own immutable byte-backed arrays; a table changes by replacement.

    A read-only view of writable storage is insufficient for a persistent
    native snapshot. Bytes backing prevents writes through aliases or by
    re-enabling NumPy's write flag. Explicit fixture tables remain mutable.
    """
    return ShareTable._make(
        None
        if value is None
        else np.frombuffer(value.tobytes(order="C"), dtype=value.dtype).reshape(value.shape)
        for value in table
    )


def is_immutable_share_table(table: ShareTable | None) -> bool:
    """Check fixed fields and base chains, independent of entry count."""
    if table is None or getattr(table, "loop_ptr", None) is None:
        return False  # delivered MPI normals are endpoint fields
    for value in table:
        if value is None:
            continue
        if not isinstance(value, np.ndarray) or value.flags.writeable:
            return False
        backing: object = value
        while isinstance(backing, np.ndarray):
            backing = backing.base
        if not isinstance(backing, bytes):
            return False
    return True


def face_share_arrays(
    loops: list[list[int]] | tuple[tuple[int, ...], ...],
    ref_coords: npt.ArrayLike,
    owner_centre: npt.NDArray[np.float64] | None = None,
    oriented: bool = False,
    *,
    immutable: bool = False,
) -> ShareTable:
    """Flatten reference tributary shares of faces for a per-step scatter.

    Fixed between topology rebuilds. with `owner_centre` (one owner element
    centroid per face) each entry also carries its face's unit OUTWARD
    reference normal: the Newell normal of the loop AS GIVEN, its sign by
    the owner centroid test (the face points away from its owning volume)
    -- the loop and its share bits are never reordered; `oriented` loops
    (already outward: the bullet surface at setup, the rebuilt active
    surfaces) must not need a flip (raised). Returns a ShareTable (normals
    None without owners). With normals, the table also caches the loops'
    grouping (`loop_ptr`) and each entry's orientation sign against its
    loop's Newell normal (`signs`), used by current per-entry face normals
    and material/contact frames.
    """
    vertices, faces, shares = [], [], []
    ref_coords = np.asarray(ref_coords, dtype=float)
    normals: list[npt.NDArray[np.float64]] | None = [] if owner_centre is not None else None
    signs = []
    for f, loop in enumerate(loops):
        loop = [int(v) for v in loop]
        share = face_area(ref_coords[loop]) / len(loop)
        vertices.extend(loop)
        faces.extend([f] * len(loop))
        shares.extend([share] * len(loop))
        if normals is not None and owner_centre is not None:
            pts = ref_coords[loop]
            n, sign = polygon_normal_newell(pts), 1
            if float(np.dot(n, pts.mean(axis=0) - owner_centre[f])) < 0.0:
                if oriented:
                    raise ValueError(
                        f"contact face {int(f)}: an oriented loop points into its owning volume"
                    )
                n, sign = -n, -1
            normals.extend([n] * len(loop))
            signs.extend([sign] * len(loop))
    verts = np.asarray(vertices, dtype=np.int64)
    node_ptr, node_entries = _node_csr(verts, len(ref_coords))
    if normals is None:
        table = ShareTable(
            verts,
            np.asarray(faces, dtype=np.int64),
            np.asarray(shares, dtype=float),
            None,
            node_ptr,
            node_entries,
            None,
        )
        return immutable_share_table(table) if immutable else table
    loop_ptr = np.zeros(len(loops) + 1, dtype=np.int64)
    np.cumsum([len(loop) for loop in loops], out=loop_ptr[1:])
    table = ShareTable(
        verts,
        np.asarray(faces, dtype=np.int64),
        np.asarray(shares, dtype=float),
        np.asarray(normals, dtype=float).reshape(-1, 3),
        node_ptr,
        node_entries,
        np.ones(verts.size, dtype=np.bool_),
        loop_ptr,
        np.asarray(signs, dtype=np.int8),
    )
    return immutable_share_table(table) if immutable else table


def require_current_frame(table: ShareTable, name: str) -> None:
    """Require current loops for oriented entries in serial evaluation.

    Compact delivered normals cannot substitute for current face normals
    here. Unoriented declarations and absent normals pass this frame check;
    the pair evaluator separately rejects missing normal data.
    """
    if (
        table is None
        or getattr(table, "normals", None) is None
        or getattr(table, "loop_ptr", None) is not None
    ):
        return
    if table.oriented is not None and bool(np.any(table.oriented)):
        raise ValueError(
            f"contact: {name} has oriented entries without their face loops; a serial "
            "evaluation needs "
            "the face table's current normals (surface.face_share_arrays), not delivered rows"
        )


def _owner_activity(
    cell_act: npt.NDArray[np.float64], owner_el: npt.ArrayLike, what: str
) -> npt.NDArray[np.float64]:
    """Return the owner element's activity per face of one collection.

    FAILS CLOSED on a malformed topology: an owner id of -1 (no owner)
    would index the last element's activity silently. contact.setup refuses
    such a topology at construction; this guards the rebuilt views too.
    """
    ids = np.asarray(owner_el, dtype=np.int64)
    if ids.size == 0:
        return np.zeros(0)
    _bad = (ids < 0) | (ids >= cell_act.shape[0])
    if _bad.any():
        raise RuntimeError(
            f"(ERODING SURFACE) {int(_bad.sum())} {what} faces have no valid owner element: "
            "malformed contact topology"
        )
    return cell_act[ids]


if TYPE_CHECKING:

    @overload
    def slave_measure(
        shares: ShareTable,
        owner_act: npt.ArrayLike,
        thr: float,
        n_verts: int,
        retained: _Retained | None = None,
        mass_support: bool = False,
        participation: Literal[False] = False,
    ) -> _NodeMeasures: ...

    @overload
    def slave_measure(
        shares: ShareTable,
        owner_act: npt.ArrayLike,
        thr: float,
        n_verts: int,
        retained: _Retained | None = None,
        mass_support: bool = False,
        participation: bool = False,
    ) -> _NodeMeasures | _WithParticipation: ...


def slave_measure(
    shares: ShareTable,
    owner_act: npt.ArrayLike,
    thr: float,
    n_verts: int,
    retained: _Retained | None = None,
    mass_support: bool = False,
    participation: bool = False,
) -> _NodeMeasures | _WithParticipation:
    """Measure slave nodes and their eligibility by THE ELIGIBLE-FACE SET.

    Returns (A_eff, node_act) with node_act the largest participating owner
    activity over the node's faces (zero where none participates), the same
    set both times. `retained` : (nodes, areas) of the orphan slave nodes
    kept in contact (every cell deleted, the mass retained), one retained
    share each at owner activity 1 -- their support is the retained mass,
    not a fractional cell -- after the faces, by the same rule (the native
    mirror: preparation.hpp). `mass_support` (limits.orphan_node_policy
    'retain'): a slave node's support is its retained lumped mass, the same
    whether its owner cells are live or deleted, so the floor does not
    decide participation -- every face of the active surface (owner
    activity > 0) participates at activity 1; without it (policy 'freeze')
    the configured activity-floor rule applies. Nodal callers also enable
    this positive-activity support rule: a frozen nodal constraint survives
    participation updates while its material exists, independently of
    orphan policy. `participation`: also return the per-entry participation
    flags used to form this node measure; nodal stiffness is computed from
    volume support.
    """
    verts, faces, share = shares[0], shares[1], shares[2]
    owner_act = np.asarray(owner_act, dtype=float)
    A_eff = np.zeros(int(n_verts))
    node_act = np.zeros(int(n_verts))
    if verts.size:
        act = owner_act[faces]
        if mass_support:
            act = (act > 0.0).astype(float)
        part = act >= thr
        np.add.at(A_eff, verts[part], share[part])
        np.maximum.at(node_act, verts[part], act[part])
    else:
        part = np.zeros(0, dtype=bool)
    if retained is not None and retained[0].size:
        nodes, areas = retained
        act_r = np.ones(nodes.size)
        part_r = act_r >= thr
        np.add.at(A_eff, nodes[part_r], areas[part_r])
        np.maximum.at(node_act, nodes[part_r], act_r[part_r])
    return (A_eff, node_act, part) if participation else (A_eff, node_act)


def retained_arrays(
    retained: dict[int, tuple[float, ...]],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Return the (nodes, areas) arrays of one body's retained orphans."""
    nodes = sorted(int(n) for n in retained)
    return (
        np.asarray(nodes, dtype=np.int64),
        np.asarray([float(retained[n][0]) for n in nodes], dtype=float),
    )


def slave_support(
    topology: ContactTopology,
    activity: npt.NDArray[np.float64],
    plate_activity: npt.NDArray[np.float64],
    threshold: float,
    n_verts: int,
    *,
    mass_support: bool,
    owner_activity: Callable[..., Any],
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return nodal activity and both bodies' current slave areas.

    Master-face activity keeps its separate eligibility rule in the caller.
    This owner combines face shares and retained orphans under the supplied
    slave-support rule. Plate support precedes bullet lookup/support,
    retaining validation and scatter order. No force or history is read or
    written.
    """
    plate_area, plate_nodes = slave_measure(
        topology.face_shares_plate[0],
        plate_activity,
        threshold,
        n_verts,
        retained=retained_arrays(topology.retained_slaves[0]),
        mass_support=mass_support,
    )
    bullet_activity = owner_activity(activity, topology.owner_el_bsurf[0], "bullet surface")
    bullet_area, bullet_nodes = slave_measure(
        topology.face_shares_bullet[0],
        bullet_activity,
        threshold,
        n_verts,
        retained=retained_arrays(topology.retained_slaves[1]),
        mass_support=mass_support,
    )
    return np.maximum(plate_nodes, bullet_nodes), plate_area, bullet_area


def owner_arrays(
    loops: list[list[int]] | tuple[tuple[int, ...], ...],
    owner: npt.NDArray[np.int64],
    el_verts: tuple[tuple[int, ...], ...],
) -> tuple[npt.NDArray[np.int64], ...]:
    """Return the (idx, ptr, cnt) owner triple of a face list."""
    idx: list[int]
    idx, ptr, cnt = [], [], []
    for i, e in enumerate(owner):
        vs = el_verts[int(e)]
        cnt.append(len(vs))
        idx.extend(int(v) for v in vs)
        ptr.extend([i] * len(vs))
    return (
        np.asarray(idx, dtype=np.int64),
        np.asarray(ptr, dtype=np.int64),
        np.asarray(cnt, dtype=np.int64),
    )


def flat_tip_nodes(
    ref_coords: npt.NDArray[np.float64],
    nodes: list[int],
    tip_r: float,
    axis_xy: tuple[float, float] | None = None,
    z_tol: float = 1e-7,
    r_tol: float = 1e-6,
) -> list[int]:
    """Return the nodes of the truncated tip's flat face among `nodes`.

    Reference configuration, untilted bullet (the caller refuses a tilt).
    Returns a sorted list of ints.
    """
    coords = np.asarray(ref_coords, dtype=float)
    ids = np.asarray(sorted(int(n) for n in nodes), dtype=np.int64)
    if ids.size == 0:
        return []
    z = coords[ids, 2]
    plane = ids[z >= z.max() - float(z_tol)]
    centre = (
        coords[ids, :2].mean(axis=0) if axis_xy is None else np.asarray(axis_xy, dtype=float)[:2]
    )
    r = np.hypot(coords[plane, 0] - centre[0], coords[plane, 1] - centre[1])
    return sorted(int(n) for n in plane[r <= float(tip_r) + float(r_tol)])


# -------------------------------------------------------------------------
# Pair stiffness from the compliance of both bodies. A surface patch of
# area A over a cell of volume V, loaded normally in uniaxial strain, has
# the normal layer stiffness M A^2 / V, i.e. M / h per unit area with h = V
# / A and M = lambda + 2 mu the constrained modulus (Hallquist, Goudreau
# & Benson 1985; Belytschko & Neal 1991, with M in place of K). Reference
# quantities are built at setup and every surface rebuild.

_HEX_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)  # the solver hexahedron corner order


def _hex_shape_gradients(xi: float, eta: float, zeta: float) -> npt.NDArray[np.float64]:
    s = _HEX_CORNERS
    g = np.empty((8, 3))
    g[:, 0] = s[:, 0] * (1 + s[:, 1] * eta) * (1 + s[:, 2] * zeta)
    g[:, 1] = (1 + s[:, 0] * xi) * s[:, 1] * (1 + s[:, 2] * zeta)
    g[:, 2] = (1 + s[:, 0] * xi) * (1 + s[:, 1] * eta) * s[:, 2]
    return g / 8.0


def _wedge_shape_gradients(xi: float, eta: float, zeta: float) -> npt.NDArray[np.float64]:
    """Return 6-node prism shape gradients, as validity.py _wedge_grads."""
    L = np.array([1.0 - xi - eta, xi, eta])
    dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    g = np.empty((6, 3))
    for a in range(3):
        g[a, :2] = dL[a] * 0.5 * (1.0 - zeta)
        g[a, 2] = -0.5 * L[a]
        g[a + 3, :2] = dL[a] * 0.5 * (1.0 + zeta)
        g[a + 3, 2] = 0.5 * L[a]
    return g


_GAUSS2 = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
# the hexahedron: 2 x 2 x 2 Gauss points, unit weights -- exact, det J of
# the trilinear map being at most quadratic in each reference coordinate
_HEX_RULE = (
    np.array([_hex_shape_gradients(a, b, c) for a in _GAUSS2 for b in _GAUSS2 for c in _GAUSS2]),
    np.ones(8),
)
# the wedge: the degree-2 triangle rule (3 points, weight 1/6 each) x 2
# Gauss points axially -- exact, det J being at most linear in the triangle
# coordinates and quadratic in the axial one (a non-prismatic wedge
# included)
_TRI_DEG2 = ((1.0 / 6.0, 1.0 / 6.0), (2.0 / 3.0, 1.0 / 6.0), (1.0 / 6.0, 2.0 / 3.0))
_WEDGE_RULE = (
    np.array([_wedge_shape_gradients(a, b, z) for (a, b) in _TRI_DEG2 for z in _GAUSS2]),
    np.full(6, 1.0 / 6.0),
)


def reference_cell_volumes(X: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return exact volumes of cells of one kind, X (n, nv, 3).

    A cell whose determinant changes sign or vanishes at a rule point is
    refused: its volume is not a layer thickness.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 3 or X.shape[2] != 3 or X.shape[1] not in (8, 6, 4):
        raise ValueError("reference_cell_volumes needs (n, 8|6|4, 3) cell coordinates")
    if X.shape[0] == 0:
        return np.zeros(0)
    if X.shape[1] == 4:
        det = np.linalg.det(
            np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=1)
        )
        if not np.all(np.isfinite(det)) or np.any(det == 0.0):
            raise ValueError("a degenerate reference tetrahedron has no layer thickness")
        volumes: npt.NDArray[np.float64] = np.abs(det) / 6.0
        return volumes
    grads, weights = _HEX_RULE if X.shape[1] == 8 else _WEDGE_RULE
    # The original shape derivatives sum to zero. Evaluate their Jacobian
    # on local corners before products, including at rounded Gauss points.
    local = X - X[:, :1, :]
    det = np.linalg.det(np.einsum("gak,nad->ngkd", grads, local))  # (n, points)
    if not np.all(np.isfinite(det)) or not np.all(
        (det > 0.0).all(axis=1) | (det < 0.0).all(axis=1)
    ):
        raise ValueError(
            "a reference cell whose det J vanishes or changes sign has no layer thickness"
        )
    volumes = np.abs(det @ weights)
    return volumes


def owner_cell_volumes(
    owner: tuple[npt.NDArray[np.int64], ...], ref_coords: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return the exact reference volume of each face's owner cell."""
    idx, _ptr, cnt = (np.asarray(a, dtype=np.int64) for a in owner)
    ref_coords = np.asarray(ref_coords, dtype=float)
    volumes = np.empty(cnt.size)
    offsets = np.concatenate(([0], np.cumsum(cnt)))
    for nv in np.unique(cnt):
        faces = np.flatnonzero(cnt == nv)
        rows = offsets[faces][:, None] + np.arange(nv)[None, :]
        volumes[faces] = reference_cell_volumes(ref_coords[idx[rows]])
    return volumes


def face_areas(
    loops: Sequence[Sequence[int]], ref_coords: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return reference areas using a batched norm per face type."""
    return _face_areas(loops, np.asarray(ref_coords, dtype=float), scalar_norm=False)


def layer_face_areas(
    loops: Sequence[Sequence[int]], ref_coords: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Require a usable area before dividing the owner volume by it."""
    areas = face_areas(loops, ref_coords)
    if not np.all(np.isfinite(areas) & (areas > 0.0)):
        raise ValueError("contact layer thickness requires finite positive face areas")
    return areas


# the layer stiffness of a surface face is the stiffness the mesh offers
# the face's nodes in uniaxial strain: for a layer of thickness H (the
# owner cell's normal extent from the face to its opposite entity) under
# u_n = delta (1 - d / H) the assembled consistent force on the surface
# nodes is sigma A for ANY linear element kind (the divergence theorem), so
# the stiffness per area is M / H with H = kappa V / A: kappa = 1 for a
# hexahedron's face and a wedge's triangle (opposite face), 2 for a wedge's
# quadrilateral (opposite edge: V = A H / 2), 3 for a tetrahedron's face
# (opposite vertex: V = A H / 3). The face's OWNER element alone carries
# only sigma V / H of it -- the elements touching the face at an edge or a
# vertex carry the rest -- so an owner-element stiffness (kappa 1, 1, 4, 9)
# would make the effective beta depend on the element kind. Exact for
# affine cells; for tapered cells (a revolved ring, a cone layer) V / A
# over the face is the affine approximation of the normal extent.
_FACE_KIND_KAPPA = {(8, 4): 1.0, (6, 3): 1.0, (6, 4): 2.0, (4, 3): 3.0}


def _body_layer_stiffness(
    loops: list[list[int]],
    owner: tuple[npt.NDArray[np.int64], ...],
    modulus: float,
    ref_coords: npt.NDArray[np.float64],
    n_verts: int,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return one body's surface layer stiffness per unit area [Pa/m].

    The sums run in the face order (np.add.at, unbuffered). Nodes on no
    face get 0. Returns (k_face, k_node, A_node).
    """
    areas = layer_face_areas(loops, ref_coords)
    volumes = owner_cell_volumes(owner, ref_coords)
    if volumes.size != areas.size:
        raise ValueError(f"{areas.size} faces but {volumes.size} owner cells")
    lengths = np.fromiter((len(loop) for loop in loops), dtype=np.int64, count=len(loops))
    owner_counts = np.asarray(owner[2], dtype=np.int64)
    try:
        kappa = np.fromiter(
            (_FACE_KIND_KAPPA[(int(c), int(n))] for c, n in zip(owner_counts, lengths)),
            dtype=float,
            count=len(loops),
        )
    except KeyError as missing:
        raise ValueError(
            f"no layer-thickness rule for an owner cell / face of vertex counts {missing}"
        ) from None
    h = kappa * volumes / areas
    k_face = modulus / h
    verts = np.fromiter(
        (int(v) for loop in loops for v in loop), dtype=np.int64, count=int(lengths.sum())
    )
    share = np.repeat(areas / lengths, lengths)
    inverse_h = np.repeat(1.0 / h, lengths)
    numerator, denominator = np.zeros(n_verts), np.zeros(n_verts)
    np.add.at(numerator, verts, share * inverse_h)
    np.add.at(denominator, verts, share)
    k_node = np.zeros(n_verts)
    on = denominator > 0.0
    k_node[on] = modulus * (numerator[on] / denominator[on])
    return k_face, k_node, denominator


def body_layer_stiffness(
    loops: list[list[int]],
    owner: tuple[npt.NDArray[np.int64], ...],
    modulus: float,
    ref_coords: npt.NDArray[np.float64],
    n_verts: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return reference layer stiffness/area [N/m^3] per face and node.

    See _body_layer_stiffness for thickness and ordered nodal assembly.
    The public two-array result excludes the internally reused nodal area.
    """
    k_face, k_node, _ = _body_layer_stiffness(loops, owner, modulus, ref_coords, n_verts)
    return k_face, k_node


def node_layer_stiffness(
    loops: list[list[int]],
    owner: tuple[npt.NDArray[np.int64], ...],
    modulus: float,
    ref_coords: npt.NDArray[np.float64],
    n_verts: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return one body's ALL-FACE nodal layer stiffness and tributary area.

    Direction-free, so an upper measure: read as a retained orphan's
    carried values, its reference tributary (the reported contact area)
    and, where orphans can occur, in the startup contact ceiling -- NOT the
    admission stiffness (at a rim it counts lateral faces a normal load
    does not compress; the admission's scale is the volume-element one,
    law.nodal_contact_scale). Reference geometry: invariant, rebuilt with
    the surface. A uniform hexahedral mesh of size h, an interior node:
    K = M h, A = h^2. Returns (k_face [Pa/m], K_node [N/m], A_node [m^2]).
    """
    k_face, k_node, A_node = _body_layer_stiffness(loops, owner, modulus, ref_coords, n_verts)
    return k_face, k_node * A_node, A_node


@dataclass(frozen=True, slots=True)
class LayerStiffness:
    """Surface layer stiffness of both bodies [Pa/m] per face and node."""

    plate_face: npt.NDArray[np.float64]
    plate_node: npt.NDArray[np.float64]
    bullet_face: npt.NDArray[np.float64]
    bullet_node: npt.NDArray[np.float64]
    # (nodal contact) per node the assembled nodal layer stiffness K [N/m]
    # and the reference tributary area A [m^2] (node_layer_stiffness)
    plate_K: npt.NDArray[np.float64] | None = None
    plate_A: npt.NDArray[np.float64] | None = None
    bullet_K: npt.NDArray[np.float64] | None = None
    bullet_A: npt.NDArray[np.float64] | None = None
    # (nodal) per node the normal damping's time constant tau [s]
    # (setup.contact_layer_stiffness), c_n = tau K_n
    plate_tau: npt.NDArray[np.float64] | None = None
    bullet_tau: npt.NDArray[np.float64] | None = None
    # the mesh's volume elements (ElementBlocks, reference configuration),
    # per node the elastic nodal diagonal block assembled over its UNIQUE
    # ACTIVE incident elements (n_verts, 6: xx yy zz xy yz xz) and its
    # largest eigenvalue (the direction-free bound of K_s(n) = n^T D n: the
    # startup ceiling, and > 0 the material-support gate)
    elements: ElementBlocks | None = None
    node_D: npt.NDArray[np.float64] | None = None
    node_Dmax: npt.NDArray[np.float64] | None = None


def layer_stiffness(
    plate_loops: list[list[int]],
    plate_owner: tuple[npt.NDArray[np.int64], ...],
    bullet_loops: list[list[int]],
    bullet_owner: tuple[npt.NDArray[np.int64], ...],
    plate_modulus: float,
    bullet_modulus: float,
    ref_coords: npt.NDArray[np.float64],
    n_verts: int,
) -> LayerStiffness:
    """Build nodal-law reference support and orphan/damping carriers."""
    plate_face, plate_node, plate_A = _body_layer_stiffness(
        plate_loops, plate_owner, plate_modulus, ref_coords, n_verts
    )
    bullet_face, bullet_node, bullet_A = _body_layer_stiffness(
        bullet_loops, bullet_owner, bullet_modulus, ref_coords, n_verts
    )
    plate_K, bullet_K = plate_node * plate_A, bullet_node * bullet_A
    return LayerStiffness(
        plate_face,
        plate_node,
        bullet_face,
        bullet_node,
        plate_K=plate_K,
        plate_A=plate_A,
        bullet_K=bullet_K,
        bullet_A=bullet_A,
    )


# -------------------------------------------------------------------------
# the representative nodal stiffness from UNIQUE incident VOLUME elements:
# per element and vertex the elastic nodal diagonal block D_a = int [mu
# |grad N_a|^2 I + (lam + mu) grad N_a grad N_a^T] dV -- the force on
# vertex a per unit displacement of a alone, every other vertex held (an
# upper bound of the vertex's true static point stiffness, not the
# structure's compliance). For an affine Q1 box a x b x h every vertex has
# D_zz = M ab / (9h) + (mu / 9)(bh / a + ah / b), M = lam + 2 mu. Each
# element counts once per vertex (never once per incident boundary face).
# Reference configuration; the rules of reference_cell_volumes.
_BLOCK_COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))  # xx yy zz xy yz xz


def element_nodal_blocks(
    X: npt.ArrayLike, lam: float, mu: float
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return nodal blocks (n, nv, 6) and volumes (n,) of ONE cell kind.

    A consistently reversed reference orientation is allowed, as in
    reference_cell_volumes; a zero or sign-changing Jacobian at the
    quadrature samples of any cell is refused. This integration check does
    not replace the mesh's separate whole-cell reference certificate.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 3 or X.shape[2] != 3 or X.shape[1] not in (8, 6, 4):
        raise ValueError("element_nodal_blocks needs (n, 8|6|4, 3) cell coordinates")
    n, nv = X.shape[0], X.shape[1]
    blocks, vol = np.zeros((n, nv, 6)), np.zeros(n)
    if n == 0:
        return blocks, vol
    if not np.all(np.isfinite(X)) or not (
        np.isfinite(lam) and np.isfinite(mu) and mu > 0.0 and 3.0 * lam + 2.0 * mu > 0.0
    ):
        raise ValueError(
            "element_nodal_blocks needs finite coordinates and positive elastic energy moduli"
        )
    rules: tuple[tuple[npt.NDArray[np.float64], float], ...]
    if nv == 4:
        dL = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        rules = ((dL, 1.0 / 6.0),)
    else:
        grads, weights = _HEX_RULE if nv == 8 else _WEDGE_RULE
        rules = tuple(zip(grads, weights))
    orientation = None
    # Shape gradients sum to zero. Remove the origin before forming J so
    # translating the model does not introduce cancellation of large
    # absolute coordinates into this reference quantity.
    local_X = X - X[:, :1, :]
    for g, w in rules:
        J = np.einsum("vk,nvd->ndk", g, local_X)  # dx_d / dxi_k
        det = np.linalg.det(J)
        if not np.all(np.isfinite(det)) or np.any(det == 0.0):
            raise ValueError(
                "(nodal contact scale) a reference cell whose det J vanishes or changes sign"
            )
        signs = np.sign(det)
        if orientation is None:
            orientation = signs
        elif np.any(signs != orientation):
            raise ValueError(
                "(nodal contact scale) a reference cell whose det J vanishes or changes sign"
            )
        G = np.einsum("vk,nkd->nvd", g, np.linalg.inv(J))  # physical gradients
        wd = w * np.abs(det)
        vol += wd
        sq = np.einsum("nvd,nvd->nv", G, G)
        for c, (i, j) in enumerate(_BLOCK_COMPONENTS):
            blocks[:, :, c] += wd[:, None] * (
                mu * sq * (1.0 if i == j else 0.0) + (lam + mu) * G[:, :, i] * G[:, :, j]
            )
    if not np.all(np.isfinite(blocks)) or not np.all(np.isfinite(vol) & (vol > 0.0)):
        raise ValueError("(nodal contact scale) non-finite reference stiffness or volume")
    return blocks, vol


@dataclass(frozen=True, slots=True)
class ElementBlocks:
    """The mesh's volume elements and per-entry nodal diagonal blocks.

    Invariant: built once at setup.
    """

    el_ptr: npt.NDArray[np.int64]
    el_verts: npt.NDArray[np.int64]
    el_vol: npt.NDArray[np.float64]
    ent_block: npt.NDArray[np.float64]
    el_dbar: npt.NDArray[np.float64]
    ent_el: npt.NDArray[np.int64]
    node_ptr: npt.NDArray[np.int64]
    node_ent: npt.NDArray[np.int64]


def element_blocks_table(
    el_vertex_lists: list[list[int]],
    el_lam: list[float],
    el_mu: list[float],
    ref_coords: npt.ArrayLike,
    n_verts: int,
) -> ElementBlocks:
    """Build the ElementBlocks of every volume element, in mesh order."""
    ref_coords = np.asarray(ref_coords, dtype=float)
    n_el = len(el_vertex_lists)
    lengths = np.fromiter((len(v) for v in el_vertex_lists), dtype=np.int64, count=n_el)
    if not np.all(np.isin(lengths, (4, 6, 8))):
        raise ValueError("element_blocks_table needs tetrahedra, wedges or hexahedra")
    el_ptr = np.zeros(n_el + 1, dtype=np.int64)
    np.cumsum(lengths, out=el_ptr[1:])
    el_verts = np.fromiter(
        (int(x) for v in el_vertex_lists for x in v), dtype=np.int64, count=int(lengths.sum())
    )
    lame_lambda, shear_modulus = np.asarray(el_lam, dtype=float), np.asarray(el_mu, dtype=float)
    if (
        ref_coords.shape != (n_verts, 3)
        or lame_lambda.shape != (n_el,)
        or shear_modulus.shape != (n_el,)
        or np.any(el_verts < 0)
        or np.any(el_verts >= n_verts)
    ):
        raise ValueError(
            "element_blocks_table has inconsistent coordinates, materials or connectivity"
        )
    ent_block = np.zeros((el_verts.size, 6))
    el_vol, el_dbar = np.zeros(n_el), np.zeros((n_el, 6))
    for nv in np.unique(lengths):
        cells = np.flatnonzero(lengths == nv)
        # Assign every row to a group, including NaNs. Equality against
        # NaN would skip the cell and bypass the material check below.
        pairs = np.column_stack((lame_lambda[cells], shear_modulus[cells]))
        materials, groups = np.unique(pairs, axis=0, return_inverse=True)
        for group, (lam, mu) in enumerate(materials):
            pick = cells[groups.ravel() == group]
            prow = el_ptr[pick][:, None] + np.arange(nv)[None, :]
            b, v = element_nodal_blocks(ref_coords[el_verts[prow]], lam, mu)
            ent_block[prow] = b
            el_vol[pick] = v
            el_dbar[pick] = b.mean(axis=1)
    ent_el = np.repeat(np.arange(n_el, dtype=np.int64), lengths)
    node_ptr, node_ent = _node_csr(el_verts, n_verts)
    arrays = (
        el_ptr,
        el_verts,
        el_vol,
        ent_block,
        el_dbar,
        ent_el,
        node_ptr,
        node_ent,
    )
    for array in arrays:
        array.setflags(write=False)
    return ElementBlocks(*arrays)


def assemble_node_blocks(
    eb: ElementBlocks, active: npt.ArrayLike | None, n_verts: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return each vertex's summed active block and its largest eigenvalue.

    Returns (node_D (n_verts, 6), node_Dmax (n_verts,)).
    """
    node_D = np.zeros((n_verts, 6))
    live = (
        np.ones(eb.el_vol.size, dtype=bool)
        if active is None
        else (np.asarray(active, dtype=float) > 0.0)
    )
    if live.shape != eb.el_vol.shape or (active is not None and not np.all(np.isfinite(active))):
        raise ValueError("assemble_node_blocks needs one finite activity per volume element")
    ent = np.flatnonzero(
        live[eb.ent_el]
    )  # entries in element order: each vertex sums in element order
    np.add.at(node_D, eb.el_verts[ent], eb.ent_block[ent])
    full = np.zeros((n_verts, 3, 3))
    for c, (i, j) in enumerate(_BLOCK_COMPONENTS):
        full[:, i, j] = node_D[:, c]
        full[:, j, i] = node_D[:, c]
    largest = np.linalg.eigvalsh(full)[:, -1]
    node_Dmax = np.asarray(np.where(np.any(node_D != 0.0, axis=1), largest, 0.0), dtype=np.float64)
    node_D.setflags(write=False)
    node_Dmax.setflags(write=False)
    return node_D, node_Dmax
