"""Reference numerical batches for owner-local reverse contact search.

No transport, topology ownership or physical state lives here. Centroid
seeds only establish upper bounds: they never truncate the complete
candidate set.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact import geometry as _cg
from imppy.contact.search import certify_flagged_lanes, fast_quad_closest_eval, nearest_centroids

if TYPE_CHECKING:
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.nts import ReverseFaceGeometry
    from imppy.contact.state import HistoryMap


def face_bounds(
    faces: Sequence[Sequence[int]], coordinates: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return current vertex boxes enclosing triangles, quads and fans."""
    minimum = np.empty((len(faces), 3))
    maximum = np.empty_like(minimum)
    for i, vertices in enumerate(faces):
        points = coordinates[np.asarray(vertices, dtype=np.int64)]
        minimum[i], maximum[i] = points.min(axis=0), points.max(axis=0)
    return minimum, maximum


def reverse_bounds(
    faces: Sequence[Sequence[int]],
    coordinates: npt.NDArray[np.float64],
    margin: float,
    *,
    bounds: tuple[npt.NDArray[np.float64], ...] | None = None,
) -> tuple[npt.NDArray[np.float64], ...]:
    minimum, maximum = face_bounds(faces, coordinates) if bounds is None else bounds
    return (
        minimum.min(axis=0, initial=np.inf) - margin,
        maximum.max(axis=0, initial=-np.inf) + margin,
    )


def conservative_candidates(
    points: npt.NDArray[np.float64],
    centers: npt.NDArray[np.float64],
    normals: npt.NDArray[np.float64],
    order: npt.NDArray[np.int64],
    minimum: npt.NDArray[np.float64],
    maximum: npt.NDArray[np.float64],
    count: int,
    entries: list[npt.NDArray[np.float64] | None],
    previous: list[int],
    *,
    centroid_selector: Callable[..., Any],
    canonical: npt.NDArray[np.int64] | None = None,
    box_magnitude: npt.NDArray[np.float64] | None = None,
) -> list[npt.NDArray[np.int64]]:
    """Complete both selection phases, with ties and previous-face custody.

    Distance to a face box is a lower bound. Distance to its farthest box
    corner is an upper bound on every point of that face, including the
    computed closest point. Seed faces bound each filter phase separately;
    no admissible seed means no pruning of that phase. Include a roundoff
    allowance scaled by coordinates, not a near-zero distance tolerance.
    Zero count is the exhaustive reference. Returned rows use canonical
    IDs.
    """
    nf = len(centers)
    canonical = np.argsort(order, kind="stable") if canonical is None else canonical
    box_magnitude = (
        np.maximum(np.abs(minimum), np.abs(maximum)) if box_magnitude is None else box_magnitude
    )
    if count <= 0 or count >= nf or all(entry is not None for entry in entries):
        return [canonical.copy() for _ in points]
    seeds, _ = centroid_selector(points, centers, normals, order, count)
    result = []
    for point, seed, entry, old in zip(points, seeds, entries, previous):
        if entry is not None:
            # The local CP normal is not known at this broad-phase
            # boundary.
            result.append(canonical.copy())
            continue
        near = np.maximum(np.maximum(minimum - point, point - maximum), 0.0)
        far = np.maximum(np.abs(minimum - point), np.abs(maximum - point))
        scale = np.maximum(box_magnitude, np.abs(point))
        allowance = 64 * np.finfo(float).eps * np.sum(scale * scale, axis=1)
        lower = np.maximum(np.sum(near * near, axis=1) - allowance, 0.0)
        upper = np.sum(far * far, axis=1) + allowance
        plain = upper[seed].min(initial=np.inf)
        keep = (lower <= plain) | (order == old)
        keep[seed] = True
        result.append(canonical[keep[canonical]])
    return result


def bounded_visit_order(
    points: npt.NDArray[np.float64],
    centers: npt.NDArray[np.float64],
    normals: npt.NDArray[np.float64],
    order: npt.NDArray[np.int64],
    minimum: npt.NDArray[np.float64],
    maximum: npt.NDArray[np.float64],
    count: int,
    *,
    centroid_selector: Callable[..., Any],
    box_magnitude: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Visit seeds, then increasing conservative box distance, untruncated.

    The caller may skip a face only after finding an eligible competitor in
    every required filter phase. The returned coordinate-scaled allowances
    pad both lower bounds and computed competitor distances. Canonical face
    order still decides ties in the caller, independently of this schedule.
    """
    seeds, _ = centroid_selector(points, centers, normals, order, count)
    visits, bounds, allowances = [], [], []
    box_magnitude = (
        np.maximum(np.abs(minimum), np.abs(maximum)) if box_magnitude is None else box_magnitude
    )
    positions = np.arange(len(order))
    for point, seed in zip(points, seeds):
        near = np.maximum(np.maximum(minimum - point, point - maximum), 0.0)
        scale = np.maximum(box_magnitude, np.abs(point))
        allowance = 64 * np.finfo(float).eps * np.sum(scale * scale, axis=1)
        lower = np.maximum(np.sum(near * near, axis=1) - allowance, 0.0)
        rest = np.lexsort((positions, order, lower))
        seeded = np.zeros(len(order), dtype=bool)
        seeded[seed] = True
        visits.append(np.concatenate((seed, rest[~seeded[rest]])))
        bounds.append(lower)
        allowances.append(allowance)
    return np.asarray(visits), np.asarray(bounds), np.asarray(allowances)


def prepare_exact_face(
    vertices: list[int], points: npt.ArrayLike
) -> tuple[list[int], npt.NDArray[np.float64]]:
    """Return a detached physical loop and geometry for one evaluation.

    The owner already supplies an oriented loop; sorting its projection
    would change a warped quad's physical bilinear map.
    """
    return list(vertices), np.array(points, dtype=float, copy=True)


@dataclass(slots=True)
class ReverseProjectionWorkspace:
    """Node-to-face projection buffers for one reverse-search query window.

    Here ``m`` is the number of slave nodes and ``K`` the candidate-face
    count. Flat row ``t = i*K + j`` stores node i against candidate face j.
    Squared distances have units m²; gaps and tangential distances have
    units m.

    Geometry, candidate numbering and kernels are borrowed for this
    evaluation. The face geometry owns the exact-face preparation cache;
    this workspace fills that same cache lazily and refines caller-selected
    rows. Face selection, feature checks, body membership and diagnostic
    records remain with the caller; optional prune arrays are borrowed
    output buffers.
    """

    cur_coords: np.ndarray
    bullet_master_el_verts: list[list[int]]
    bmel_active_arr: np.ndarray
    bmn: np.ndarray
    Xs: np.ndarray
    C: np.ndarray
    face_geometry: "ReverseFaceGeometry"
    kernels: "ContactKernels"
    m: int
    K: int
    quad_local: np.ndarray = field(init=False)
    Vord: np.ndarray = field(init=False)
    Qord: np.ndarray = field(init=False)
    pf: np.ndarray = field(init=False)
    pn: np.ndarray = field(init=False)
    npair: int = field(init=False)
    d2_flat: np.ndarray = field(init=False)
    gap_flat: np.ndarray = field(init=False)
    n_flat: np.ndarray = field(init=False)
    W_flat: np.ndarray = field(init=False)
    verts_obj: np.ndarray = field(init=False)
    ncv_flat: np.ndarray = field(init=False)
    xieta_flat: np.ndarray = field(init=False)
    flagged_rows: np.ndarray = field(init=False)
    ql: np.ndarray = field(init=False)
    qm: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.quad_local, self.Vord, self.Qord = (
            self.face_geometry.quad_local,
            self.face_geometry.vertices,
            self.face_geometry.points,
        )
        self.pf = self.C.ravel()
        self.pn = np.repeat(np.arange(self.m), self.K)
        self.npair = self.m * self.K
        self.d2_flat = np.full(self.npair, np.inf)
        self.gap_flat = np.zeros(self.npair)
        self.n_flat = np.zeros((self.npair, 3))
        self.W_flat = np.zeros((self.npair, 4))
        self.verts_obj = np.empty(self.npair, dtype=object)
        self.ncv_flat = np.zeros(self.npair, dtype=bool)
        self.xieta_flat = np.full((self.npair, 2), np.nan)
        self.flagged_rows = np.zeros(0, dtype=np.int64)
        self.ql = self.quad_local[self.pf]
        self.qm = self.ql >= 0

    def exact(self, t: int, d2_hint: float | None = None) -> None:
        """Re-evaluate one lane in place with the scalar projection."""
        ii_ = int(self.pf[t])
        if self.ql[t] >= 0:
            bv, pts = self.Vord[self.ql[t]], self.Qord[self.ql[t]]
        else:
            if ii_ not in self.face_geometry.exact_faces:
                bv_raw = self.bullet_master_el_verts[int(self.bmel_active_arr[ii_])]
                self.face_geometry.exact_faces[ii_] = prepare_exact_face(
                    bv_raw, self.cur_coords[bv_raw]
                )
            bv, pts = self.face_geometry.exact_faces[ii_]
        v_ord_, w_, n_use_, _xc, gap_s0_, _dip, dist2_t, _xe_ = self.kernels.face_closest_eval(
            bv,
            pts,
            self.bmn[ii_],
            self.Xs[int(self.pn[t])],
            xi_eta0=None,
            assume_ordered=True,
            d2_hint=d2_hint,
        )
        self.ncv_flat[t] = False
        if np.isfinite(dist2_t):
            self.d2_flat[t] = float(dist2_t)
            self.gap_flat[t] = float(gap_s0_)
            self.n_flat[t] = n_use_
            self.verts_obj[t] = (v_ord_, np.asarray(w_, dtype=float))
            if _xe_ is not None:
                self.xieta_flat[t] = (float(_xe_[0]), float(_xe_[1]))
        else:
            self.d2_flat[t] = np.inf
            self.verts_obj[t] = None

    def quads(
        self,
        candidates: npt.NDArray[np.int64],
        points: npt.NDArray[np.float64],
        slots: npt.NDArray[np.int64] | None = None,
    ) -> npt.NDArray[np.int64]:
        """Write indexed quad results and return their flagged rows."""
        local, weights, gap, _dip, distance, xi, _inside, normals, nonconv = (
            self.kernels.reverse_quad_eval(candidates, self.quad_local, self.Qord, self.bmn, points)
        )
        rows = local if slots is None else slots[local]
        finite = np.isfinite(distance)
        self.d2_flat[rows] = np.where(finite, distance, np.inf)
        self.gap_flat[rows] = gap
        self.n_flat[rows] = normals
        self.W_flat[rows] = weights
        self.ncv_flat[rows] = nonconv
        self.xieta_flat[rows] = xi
        flagged: npt.NDArray[np.int64] = rows[self.ncv_flat[rows]]
        return flagged

    def refine_entry_rows(
        self, flagged: npt.NDArray[np.int64], has_entry: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.int64]:
        """Complete flagged entry-normal projections before classification.

        Return the remaining rows in their original order. The caller still
        owns entry classification; an approximate normal cannot decide it.
        """
        if flagged.size:
            entry_rows = flagged[has_entry[self.pn[flagged]]]
            for t in entry_rows:
                self.exact(int(t), None)
                self.ncv_flat[t] = False
            _cg._CP_STATS["reroute"] += len(entry_rows)
            remaining = ~has_entry[self.pn[flagged]]
            flagged = flagged[remaining]
        return flagged

    def refine_flagged(
        self,
        flagged: npt.NDArray[np.int64],
        *,
        complete: bool,
        nodes: npt.NDArray[np.int64],
        previous_faces: "HistoryMap[int]",
        rejected: npt.NDArray[np.bool_],
        use_filtered: npt.NDArray[np.bool_],
        use_plain: npt.NDArray[np.bool_],
        witness: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]] | None = None,
    ) -> None:
        """Refine caller-selected rows, keeping sequential pruning order.

        Complete/feature queries require both phase minima and use
        independent exact projections. Otherwise previous faces are refined
        first, then each contender sees earlier corrections through the
        distance view. Phase decisions and final face selection remain with
        the caller. Witness arrays, when supplied, receive only the
        existing prune data.
        """
        if complete:
            w, n, gap, d2, xe = self.kernels.exact_reverse_quads(
                self.Qord, self.bmn, self.Xs, self.ql[flagged], self.pf[flagged], self.pn[flagged]
            )
            finite = np.isfinite(d2)
            self.ncv_flat[flagged] = False
            self.d2_flat[flagged] = np.where(finite, d2, np.inf)
            self.gap_flat[flagged[finite]] = gap[finite]
            self.n_flat[flagged[finite]] = n[finite]
            self.xieta_flat[flagged[finite]] = xe[finite]
            for k, t in enumerate(flagged):
                self.verts_obj[t] = (self.Vord[self.ql[t]].tolist(), w[k]) if finite[k] else None
            pruned, rerouted = 0, len(flagged)
        else:
            # Hysteresis may retain a farther previous face. Never prune it
            # against the strict winner. History is read only in this
            # branch.
            old_faces = np.asarray([previous_faces.get(int(nodes[i]), -1) for i in range(self.m)])
            previous_mask = self.bmel_active_arr[self.pf[flagged]] == old_faces[self.pn[flagged]]
            for t in flagged[previous_mask]:
                self.exact(int(t), None)
            contenders = flagged[~previous_mask]
            lower = (
                self.kernels.patch_lower_bound(
                    self.Qord[self.ql[contenders]], self.Xs[self.pn[contenders]]
                )
                if contenders.size
                else np.empty(0)
            )
            witness_pruned: list[int] | None = [] if witness is not None else None
            pruned, rerouted = certify_flagged_lanes(
                contenders,
                lower,
                self.d2_flat,
                rejected,
                use_filtered,
                use_plain,
                self.K,
                self.exact,
                pruned=witness_pruned,
            )
            rerouted += int(previous_mask.sum())
            if witness is not None and witness_pruned is not None:
                status, bounds = witness
                positions = {int(t): k for k, t in enumerate(contenders)}
                for t in witness_pruned:
                    status[t], bounds[t] = 0, lower[positions[t]]
        for t in flagged:
            if not np.isfinite(self.d2_flat[t]):
                self.verts_obj[t] = None
                self.ncv_flat[t] = False
        _cg._CP_STATS["pruned"] += int(pruned)
        _cg._CP_STATS["reroute"] += int(rerouted)

    def weights(self, i: int, j: int) -> npt.NDArray[np.float64]:
        """Borrow exact weights if available, else the batched row."""
        t = i * self.K + j
        exact = self.verts_obj[t]
        weights: npt.NDArray[np.float64] = self.W_flat[t] if exact is None else exact[1]
        return weights

    def vertices(self, i: int, j: int) -> list[int] | npt.NDArray[np.int64]:
        """Borrow the exact or canonical vertex row used by selection."""
        t = i * self.K + j
        exact = self.verts_obj[t]
        vertices: list[int] | npt.NDArray[np.int64] = (
            exact[0] if exact is not None else self.Vord[self.quad_local[int(self.C[i, j])]]
        )
        return vertices


def exact_reverse_quads(
    patches: npt.NDArray[np.float64],
    normals: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
    quad_rows: npt.NDArray[np.int64],
    normal_rows: npt.NDArray[np.int64],
    point_rows: npt.NDArray[np.int64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Independent exact reroutes, in lane order, with no competitor hint.

    Only distributed all-flagged certification uses this batch: the serial
    pruning pass must see each earlier lane's corrected minimum
    immediately.
    """
    patches, normals, points = [np.asarray(a, dtype=float) for a in (patches, normals, points)]
    ids = [np.asarray(a) for a in (quad_rows, normal_rows, point_rows)]
    n = len(ids[0])
    if (
        patches.ndim != 3
        or patches.shape[1:] != (4, 3)
        or any(a.ndim != 2 or a.shape[1] != 3 for a in (normals, points))
    ):
        raise ValueError("invalid exact reverse geometry")
    for a, upper in zip(ids, (len(patches), len(normals), len(points))):
        if a.dtype != np.int64 or a.shape != (n,) or np.any(a < 0) or np.any(a >= upper):
            raise ValueError("invalid exact reverse index")
    w, normal = np.empty((n, 4)), np.empty((n, 3))
    gap, d2, xe = np.empty(n), np.empty(n), np.full((n, 2), np.nan)
    for k, (q, f, p) in enumerate(zip(*ids)):
        _, w[k], normal[k], _, gap[k], _, d2[k], xieta = _cg.face_closest_eval(
            range(4), patches[q], normals[f], points[p], assume_ordered=True
        )
        if xieta is not None:
            xe[k] = xieta
    return w, normal, gap, d2, xe


def centroid_candidates(
    points: npt.NDArray[np.float64],
    centroids: npt.NDArray[np.float64],
    normals: npt.NDArray[np.float64],
    face_order: npt.ArrayLike,
    count: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    points, centroids, normals = [np.asarray(a, dtype=float) for a in (points, centroids, normals)]
    if any(a.ndim != 2 or a.shape[1] != 3 for a in (points, centroids, normals)):
        raise ValueError("centroid geometry must have shape (n,3)")
    if normals.shape != centroids.shape:
        raise ValueError("centroids and normals must agree")
    order = np.asarray(face_order)
    if order.dtype != np.int64 or order.shape != (len(centroids),):
        raise ValueError("face order must be an int64 vector")
    if any(not np.isfinite(a).all() for a in (points, centroids, normals)):
        raise ValueError("centroid geometry must be finite")
    k = len(centroids) if count <= 0 else min(count, len(centroids))
    indices = np.empty((len(points), k), dtype=np.int64)
    distances = np.empty((len(points), k))
    if not k:
        return indices, distances
    for i, point in enumerate(points):
        rel = point - centroids
        gaps = np.sum(rel * normals, axis=1)
        dip = np.linalg.norm(rel - gaps[:, None] * normals, axis=1)
        d2 = gaps**2 + dip**2
        if np.isnan(d2).any():
            raise ValueError("invalid centroid distance")
        selected = nearest_centroids(d2, order, count)
        indices[i], distances[i] = selected, d2[selected]
    return indices, distances


def reverse_quad_eval(
    candidates: npt.ArrayLike,
    quad_local: npt.ArrayLike,
    patches: npt.NDArray[np.float64],
    normals: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[Any], ...]:
    """Gather eligible indexed quad lanes and evaluate the existing solver.

    Output lane IDs preserve candidate-major order. Non-quads/degenerate
    quads remain the caller's exact scalar fallback, not silently treated
    as quads.
    """
    candidates, quad_local = np.asarray(candidates), np.asarray(quad_local)
    patches, normals, points = [np.asarray(a, dtype=float) for a in (patches, normals, points)]
    if (
        candidates.dtype != np.int64
        or candidates.ndim != 2
        or quad_local.dtype != np.int64
        or quad_local.ndim != 1
    ):
        raise ValueError("reverse indices must be int64 arrays")
    if (
        patches.ndim != 3
        or patches.shape[1:] != (4, 3)
        or normals.shape != (len(quad_local), 3)
        or points.shape != (len(candidates), 3)
    ):
        raise ValueError("invalid indexed quad geometry")
    if (
        np.any(candidates < 0)
        or np.any(candidates >= len(quad_local))
        or np.any(quad_local < -1)
        or np.any(quad_local >= len(patches))
    ):
        raise ValueError("invalid indexed quad mapping")
    faces = candidates.ravel()
    lanes = np.flatnonzero(quad_local[faces] >= 0)
    if not len(lanes):
        return (
            lanes,
            np.empty((0, 4)),
            np.empty(0),
            np.empty(0),
            np.empty(0),
            np.empty((0, 2)),
            np.empty(0, bool),
            np.empty((0, 3)),
            np.empty(0, bool),
        )
    selected = faces[lanes]
    result = fast_quad_closest_eval(
        patches[quad_local[selected]],
        normals[selected],
        points[lanes // candidates.shape[1]],
        np.zeros(len(lanes)),
        np.zeros(len(lanes)),
    )
    return (lanes, *result)
