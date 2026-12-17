"""Forward tracking, candidate screening and batched surface projections.

Triangle, polygon and unresolved quadrilateral projections use the scalar
geometry routines; those calls also update closest-point counters.
Reverse projection buffers live in reverse.py, pair eligibility in
selection.py, and contact-step coordination in nts.py.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact.geometry import (
    _CP_CERT_FLOOR_REL,
    _GN_SINGULAR_REL,
    _GUARD_EPS,
    _NEWELL_NORM_FLOOR,
    _canonical_boundary_projection,
    _cp_distance_tier_certified,
    _cp_support_arithmetic,
    _newell_area_norm,
    _norm3_fresh,
    _quad_normal_recover,
    _quad_stationarity_polish,
    competitor_prune_hint,
    cp_convex_on_patches,
    cp_edge_param,
    cp_projected_kkt,
    cp_surface_point,
    material_residual,
    quad_orientation_flip,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Protocol

    # Face, squared distance, support, weights, normal, gap, in-plane
    # distance, optional chart coordinates, tracking reset.
    _TrackedFace = tuple[
        int,
        float,
        list[int] | None,
        npt.NDArray[np.float64] | None,
        npt.NDArray[np.float64] | None,
        float,
        float,
        tuple[float, float] | None,
        bool,
    ]

    class _NativeSelection(Protocol):
        """Read-only results from the native ForwardSelection."""

        @property
        def nodes(self) -> list[int]: ...
        @property
        def fallback_nodes(self) -> list[int]: ...
        def keys(self) -> Iterable[int]: ...
        def __getitem__(self, node: int, /) -> _TrackedFace: ...
        def remap(self, nodes: dict[int, int], faces: dict[int, int], /) -> _NativeSelection: ...


@dataclass(slots=True)
class ForwardTrackedSelection:
    """Current-endpoint tracked decisions before admission/history updates.

    Numbering belongs to one contact view. Arrays in selected records own
    their storage; this result must never be reused at a different geometry
    endpoint. Closest-point kernel counters are updated during selection,
    exactly once.
    """

    nodes: list[int]
    selected: Mapping[int, _TrackedFace] | _NativeSelection
    n_slave_eroded: int = 0
    n_track_reset: int = 0
    n_local_skip_far: int = 0
    n_hyb_scalar: int = 0
    n_hyb_batched: int = 0
    n_hyb_ambiguous: int = 0
    n_hyb_violation: int = 0
    # the query decision: active nodes outside the envelope without history
    # (skipped), kept only by their history, and searched below the
    # reference world-z cutoff (the forward query's candidate population)
    n_outside_envelope: int = 0
    n_kept_by_history: int = 0
    n_below_old_cutoff: int = 0

    @property
    def fallback_nodes(self) -> list[int]:
        if not isinstance(self.selected, Mapping):
            return self.selected.fallback_nodes
        return [
            node for node in self.nodes if self.selected.get(node, _NO_FORWARD_SELECTION)[0] < 0
        ]

    def remap(self, nodes: dict[int, int], faces: dict[int, int]) -> ForwardTrackedSelection:
        """Relabel an endpoint result when fallback expands its support."""
        if not isinstance(self.selected, Mapping):
            native = self.selected.remap(nodes, faces)
            return replace(self, nodes=native.nodes, selected=native)
        selected: dict[int, _TrackedFace] = {}
        for node, result in self.selected.items():
            if result[0] >= 0:
                if result[2] is None:
                    raise ValueError("a tracked face must have support vertices")
                result = (faces[result[0]], result[1], [nodes[v] for v in result[2]], *result[3:])
            selected[nodes[node]] = result
        return replace(self, nodes=[nodes[n] for n in self.nodes], selected=selected)


_NO_FORWARD_SELECTION = (-1, float("inf"), None, None, None, 0.0, 0.0, None, False)


def forward_search_radius(
    edges: npt.ArrayLike, factor: float, h_contact: float
) -> npt.NDArray[np.float64]:
    """Fresh-contact enclosure shared by local screening and owner routing.

    For triangles and bilinear quads, a closest point in the vertex convex
    hull is at most one maximum edge length from the vertex centroid. The
    unit-normal law admits gap=-p and dip<=p<=h, hence distance<=sqrt(2)*h.
    Projection onto the centroid tangent plane cannot increase that
    distance. Include the factor*edge and 2*edge+h margins as well. This is
    not a cutoff for continuing deep pairs, whose support is routed by
    history.
    """
    if not math.isfinite(h_contact) or h_contact < 0:
        raise ValueError("invalid contact search radius")
    lengths = np.asarray(edges, dtype=np.float64)
    radius: npt.NDArray[np.float64] = np.maximum(
        np.maximum(factor * lengths, 2.0 * lengths + h_contact),
        lengths + math.sqrt(2.0) * h_contact,
    )
    return radius


def screen_forward_candidates(
    nodes: npt.NDArray[np.int64],
    coordinates: npt.NDArray[np.float64],
    centers: npt.NDArray[np.float64],
    normals: npt.NDArray[np.float64],
    thresholds: npt.NDArray[np.float64],
    active: npt.ArrayLike,
    offsets: npt.NDArray[np.int64],
    faces: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int64], ...]:
    """Run reference tangential screening into canonical CSR; no mutation.

    An empty offset vector requests the serial full-surface search.
    Otherwise offsets index compact nodes, not just queries, and preserve
    candidate order.
    """
    from imppy.contact.spatial import _index_vector

    nodes, offsets, faces = map(_index_vector, (nodes, offsets, faces))
    coordinates, centers, normals, thresholds = map(
        lambda a: np.asarray(a, dtype=float), (coordinates, centers, normals, thresholds)
    )
    active = np.asarray(active, dtype=bool)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 3
        or centers.ndim != 2
        or centers.shape[1] != 3
        or normals.shape != centers.shape
        or thresholds.shape != (len(centers),)
        or active.shape != thresholds.shape
        or np.any(nodes < 0)
        or np.any(nodes >= len(coordinates))
    ):
        raise ValueError("invalid forward screening arrays")
    if len(offsets):
        if (
            len(offsets) != len(coordinates) + 1
            or offsets[0] != 0
            or offsets[-1] != len(faces)
            or np.any(offsets < 0)
            or np.any(offsets > len(faces))
            or np.any(np.diff(offsets) < 0)
            or np.any(faces < 0)
            or np.any(faces >= len(centers))
        ):
            raise ValueError("invalid forward screening CSR")
    elif len(faces):
        raise ValueError("faces without forward screening offsets")
    selected_nodes, blocks, out_offsets = [], [], [0]
    for node in nodes:
        pool = faces[offsets[node] : offsets[node + 1]] if len(offsets) else slice(None)
        rel = coordinates[node][None, :] - centers[pool]
        gaps = np.sum(rel * normals[pool], axis=1)
        dip = np.linalg.norm(rel - gaps[:, None] * normals[pool], axis=1)
        mask = (dip <= thresholds[pool]) & active[pool]
        if np.any(mask):
            selected = np.flatnonzero(mask) if isinstance(pool, slice) else pool[mask]
            selected_nodes.append(node)
            blocks.append(selected)
            out_offsets.append(out_offsets[-1] + len(selected))
    return (
        np.asarray(selected_nodes, dtype=np.int64),
        np.asarray(out_offsets, dtype=np.int64),
        np.concatenate(blocks) if blocks else np.empty(0, np.int64),
    )


def nearest_centroids(
    distances: npt.ArrayLike, face_order: npt.ArrayLike, count: int
) -> npt.NDArray[np.int64]:
    """Return canonical top-k, cutoff ties by face order, in face order.

    Unlike argpartition's unspecified tie order this is invariant under
    mesh partitioning. A nonpositive count selects all candidates.
    """
    d = np.asarray(distances)
    order = np.asarray(face_order)
    if count <= 0 or len(d) <= count:
        return np.argsort(order, kind="stable")
    cutoff = np.partition(d, count - 1)[count - 1]
    below = np.flatnonzero(d < cutoff)
    tied = np.flatnonzero(d == cutoff)
    tied = tied[np.argsort(order[tied], kind="stable")[: count - len(below)]]
    selected = np.concatenate((below, tied))
    return selected[np.argsort(order[selected], kind="stable")]


def fast_face_group_geometry(P: npt.ArrayLike) -> tuple[npt.NDArray[np.float64], ...]:
    """Compute Newell normal + centroid + max edge of a face group (n,m,3).

    Reproduces polygon_normal_newell + the caller's centroid/max-edge loops
    (summation order preserved: np.sum over m<=4 terms is sequential).
    Returns (centroids (n,3), unit normals (n,3) BEFORE orientation, max
    edges (n,), raw Newell norms (n,) = 2*polygon area, used for degeneracy
    detection). Face-loop winding supplies orientation; no whole-body
    centroid is used.
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 3 or P.shape[1] not in (3, 4) or P.shape[2] != 3:
        raise ValueError("face_group_geometry: expected (n,3|4,3)")
    c = P.mean(axis=1)
    P1 = np.roll(P, -1, axis=1)
    local = P - P[:, :1, :]
    local1 = np.roll(local, -1, axis=1)
    nx = ((local[:, :, 1] - local1[:, :, 1]) * (local[:, :, 2] + local1[:, :, 2])).sum(axis=1)
    ny = ((local[:, :, 2] - local1[:, :, 2]) * (local[:, :, 0] + local1[:, :, 0])).sum(axis=1)
    nz = ((local[:, :, 0] - local1[:, :, 0]) * (local[:, :, 1] + local1[:, :, 1])).sum(axis=1)
    nraw = np.stack([nx, ny, nz], axis=1)
    nn = np.linalg.norm(nraw, axis=1)
    for i in np.flatnonzero(~np.isfinite(nn) | (nn < _NEWELL_NORM_FLOOR)):
        nn[i] = _newell_area_norm(nraw[i], float(nn[i]))
    E = P1 - P
    _e2 = (E * E).sum(axis=2)
    maxe = np.sqrt(_e2).max(axis=1)
    bad = ~np.isfinite(nn) | (
        nn <= _GUARD_EPS * _e2.max(axis=1)
    )  # (GUARDS) relative to the longest edge squared
    nunit = nraw / np.where(bad, 1.0, nn)[:, None]
    nunit[bad] = (0.0, 0.0, 1.0)
    return c, nunit, maxe, nn


def forward_owner_geometry(
    coordinates: npt.NDArray[np.float64],
    face_offsets: npt.NDArray[np.int64],
    face_vertices: npt.NDArray[np.int64],
    owner_offsets: npt.NDArray[np.int64],
    owner_vertices: npt.NDArray[np.int64],
    activity: npt.ArrayLike | None,
    face_activity: npt.ArrayLike | None,
    threshold: float,
    bounds: npt.NDArray[np.float64],
    dip_factor: float,
    h_contact: float,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
]:
    """Prepare triangle/quad owner geometry (fused reference).

    The footprint is a locality diagnostic, NOT a validity, search or
    retained-history cull. Keep geometry and flip diagnostics for the whole
    surface. Other polygon rows are left for the existing scalar caller.
    """
    from imppy.contact.spatial import _index_vector

    coordinates, bounds = (np.asarray(a, dtype=float) for a in (coordinates, bounds))
    face_offsets, face_vertices, owner_offsets, owner_vertices = map(
        _index_vector, (face_offsets, face_vertices, owner_offsets, owner_vertices)
    )
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or bounds.shape != (2, 3):
        raise ValueError("invalid forward owner geometry coordinates/bounds")
    for offsets, vertices in ((face_offsets, face_vertices), (owner_offsets, owner_vertices)):
        if (
            not len(offsets)
            or offsets[0] != 0
            or offsets[-1] != len(vertices)
            or np.any(np.diff(offsets) < 0)
            or np.any(vertices < 0)
            or np.any(vertices >= len(coordinates))
        ):
            raise ValueError("invalid forward owner geometry connectivity")
    if len(owner_offsets) != len(face_offsets):
        raise ValueError("forward owner geometry requires one owner row per face")
    nf = len(face_offsets) - 1
    if activity is not None:
        activity = np.asarray(activity, dtype=float)
        if activity.shape != (len(coordinates),):
            raise ValueError("invalid forward owner nodal activity")
    if face_activity is not None:
        face_activity = np.asarray(face_activity, dtype=float)
        if face_activity.shape != (nf,):
            raise ValueError("invalid forward owner face activity")
    centers, normals = np.zeros((nf, 3)), np.zeros((nf, 3))
    edges, eroded = np.zeros(nf), np.zeros(nf, dtype=bool)
    widths = np.diff(face_offsets)
    for width in (3, 4):
        ids = np.flatnonzero(widths == width)
        vertices = face_vertices[face_offsets[ids, None] + np.arange(width)]
        if activity is not None and face_activity is None:
            eroded[ids] = np.any(activity[vertices] < threshold, axis=1)
        c, n, e, _ = fast_face_group_geometry(coordinates[vertices])
        centers[ids], normals[ids], edges[ids] = c, n, e
    if face_activity is not None:
        eroded[:] = face_activity < threshold
    counts = np.diff(owner_offsets)
    own = np.zeros((nf, 3))
    owner_points = coordinates[owner_vertices]
    rows = np.repeat(np.arange(nf), counts)
    for k in range(3):
        own[:, k] = np.bincount(rows, weights=owner_points[:, k], minlength=nf)
    own /= np.maximum(counts, 1)[:, None]
    common = (widths == 3) | (widths == 4)
    inverted = common & ~eroded & (np.sum(normals * (centers - own), axis=1) < 0.0)
    margin = (1.0 + float(dip_factor)) * edges + 2.0 * float(h_contact)
    footprint = common & np.all(
        (centers >= bounds[0] - margin[:, None]) & (centers <= bounds[1] + margin[:, None]), axis=1
    )
    return centers, normals, edges, eroded, inverted, footprint


_GN_MAX_IT_EXT = 40  # (CLOSEST-POINT) continuation budget for lanes still moving after max_it


def certify_flagged_lanes(
    flagged: npt.NDArray[np.int64],
    lower: npt.NDArray[np.float64],
    d2_flat: npt.NDArray[np.float64],
    rej: npt.NDArray[np.bool_],
    use1: npt.NDArray[np.bool_],
    use2: npt.NDArray[np.bool_],
    K: int,
    reroute: Callable[..., Any],
    rtol: float = 1e-7,
    pruned: list[int] | None = None,
) -> tuple[int, int]:
    """Certify a batched search's flagged lanes in the admissibility phase.

    For flagged lane t = i K + j of node i (skipped if the node has no
    phase or the lane is inadmissible in it): with U the node's admissible
    finite minimum, a lane strictly worse than U whose refined lower bound
    cannot beat U (1 - rtol) is pruned (d2 = inf, absent); every other
    flagged lane, the minimum lane included, goes to reroute(t) without a
    hint. Pure; an empty `flagged` is a no-op. Returns (n_pruned,
    n_rerouted).

    U is recomputed per flagged lane from `d2_flat`, which the earlier
    lanes of the same node may have pruned (inf) or rerouted (rewritten),
    so the outcome depends on the flagged order -- ascending, hence
    deterministic. The prune's relative margin protects it against the
    batched values it reads only while sqrt(U) > 256 eps R / rtol, about
    6e-7 R (R the coordinate magnitude). Below this scale, the relative
    margin alone is not an error certificate. `pruned` (the selection
    witness) receives the pruned lanes.
    """
    flagged = np.asarray(flagged, dtype=np.int64)
    lower = np.asarray(lower, dtype=float)
    n_pruned = 0
    n_rerouted = 0
    if flagged.size == 0:
        return 0, 0
    d2_mat = d2_flat.reshape(-1, K)
    for k, t in enumerate(flagged):
        i = int(t) // K
        if not (use1[i] or use2[i]):
            continue
        adm = (~rej[i]) if use1[i] else np.ones(K, dtype=bool)
        if not adm[int(t) - i * K]:
            continue
        vals = np.where(adm & np.isfinite(d2_mat[i]), d2_mat[i], np.inf)
        U = float(vals.min())
        if np.isfinite(U) and d2_flat[t] > U and lower[k] >= U * (1.0 - rtol):
            d2_flat[t] = np.inf
            n_pruned += 1
            if pruned is not None:
                pruned.append(int(t))
        else:
            reroute(int(t))
            n_rerouted += 1
    return n_pruned, n_rerouted


def admission_reason(gap: float, dip: float, h_contact: float) -> str:
    """Return 'ok' or the first failing predicate for a SELECTED pair.

    Applies after the nearest-face rule; selecting a farther face that
    satisfies it is a phantom contact with the wrong boundary.
    """
    gap = float(gap)
    dip = float(dip)
    h = float(h_contact)
    if not (np.isfinite(gap) and np.isfinite(dip)) or gap >= 0.0:
        return "grazing"
    p = -gap
    if dip > p:
        return "cone"
    if not np.isfinite(h) or p > h:
        return "deep"
    return "ok"


def fast_quad_closest_eval(
    Q: npt.NDArray[np.float64],
    N3: npt.NDArray[np.float64],
    X: npt.NDArray[np.float64],
    xi: npt.ArrayLike,
    eta: npt.ArrayLike,
    max_it: int = 10,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
]:
    """Batched closest-point eval on CCW-ordered bilinear quads.

    Masked Gauss-Newton reproducing the scalar bilinear_quad_eval_3d
    per-pair semantics (singular-detA break BEFORE update, clip to +-1.5,
    convergence break AFTER the clipped update) plus the
    inside/edge-fallback branches of face_closest_eval (first-min argmin
    = scalar strict-< tie-break). Agreement vs scalar: fp-reassociation
    level (~1e-15) for CONVERGED lanes. Contract: a lane is ACCEPTED here
    only if d2 is provably strictly convex on its face AND its iteration
    converged inside the box (unique minimum: the global closest point on
    that face) or stopped at the clip with the boundary minimum passing the
    projected KKT conditions (exact edge fallback); every other lane
    (non-convex face, still moving after the continuation budget, singular
    Jacobian, KKT failure) is returned in `nonconv` and the CALLER
    certifies it: pruned against an admissible competitor by a refined
    lower bound, or re-evaluated by the exact scalar helper with its
    subdivision certificate. The returned parametric coordinates are those
    of the returned point (interior iterate, or the selected edge point).
    Returns (W (n,4), gap (n,), dip (n,), dist2 (n,), xieta (n,2), inside
    (n,), n_out (n,3), nonconv (n,)).
    """
    n = Q.shape[0]
    Qt, Qa = Q - X[:, None, :], Q - Q[:, :1, :]
    nn = np.sqrt(N3[:, 0] ** 2 + N3[:, 1] ** 2 + N3[:, 2] ** 2)
    bad = ~np.isfinite(nn) | (
        nn < 1e-20
    )  # N3 are the unit face normals: a zero/NaN guard, dimensionless
    nrm = N3 / np.where(bad, 1.0, nn)[:, None]
    nrm[bad] = (0.0, 0.0, 1.0)

    xi = np.array(xi, dtype=float, copy=True)
    eta = np.array(eta, dtype=float, copy=True)
    active = np.ones(n, dtype=bool)
    _singular = np.zeros(n, dtype=bool)
    _last_move2 = np.full(n, np.inf)

    def _shape(
        xi_: npt.NDArray[np.float64], eta_: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], ...]:
        N = 0.25 * np.stack(
            [
                (1 - xi_) * (1 - eta_),
                (1 + xi_) * (1 - eta_),
                (1 + xi_) * (1 + eta_),
                (1 - xi_) * (1 + eta_),
            ],
            axis=1,
        )
        dNdxi = 0.25 * np.stack([-(1 - eta_), (1 - eta_), (1 + eta_), -(1 + eta_)], axis=1)
        dNdeta = 0.25 * np.stack([-(1 - xi_), -(1 + xi_), (1 + xi_), (1 - xi_)], axis=1)
        return N, dNdxi, dNdeta

    # Lanes still moving after `max_it` iterations continue up to
    # _GN_MAX_IT_EXT: Gauss-Newton converges only linearly for a far point
    # off a warped face, and a batched iteration on the few remaining lanes
    # is far cheaper than the scalar robust solve a truncated lane is
    # rerouted to. Converged or inactive lanes are untouched.
    for _ in range(max(int(max_it), _GN_MAX_IT_EXT)):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        N, dNdxi, dNdeta = _shape(xi[idx], eta[idx])
        r = np.einsum("pk,pkd->pd", N, Qt[idx])
        dxdxi = np.einsum("pk,pkd->pd", dNdxi, Qa[idx])
        dxdeta = np.einsum("pk,pkd->pd", dNdeta, Qa[idx])
        a11 = dxdxi[:, 0] ** 2 + dxdxi[:, 1] ** 2 + dxdxi[:, 2] ** 2
        a12 = dxdxi[:, 0] * dxdeta[:, 0] + dxdxi[:, 1] * dxdeta[:, 1] + dxdxi[:, 2] * dxdeta[:, 2]
        a22 = dxdeta[:, 0] ** 2 + dxdeta[:, 1] ** 2 + dxdeta[:, 2] ** 2
        b1 = dxdxi[:, 0] * r[:, 0] + dxdxi[:, 1] * r[:, 1] + dxdxi[:, 2] * r[:, 2]
        b2 = dxdeta[:, 0] * r[:, 0] + dxdeta[:, 1] * r[:, 1] + dxdeta[:, 2] * r[:, 2]
        detA = a11 * a22 - a12 * a12
        ok = np.isfinite(detA) & (
            detA > _GN_SINGULAR_REL * (a11 * a22)
        )  # (GUARDS) sin^2 theta > 1e-12
        active[idx[~ok]] = False  # singular detA: break (no update)
        _singular[idx[~ok]] = True
        idx = idx[ok]
        if idx.size == 0:
            continue
        dxi = (a22[ok] * b1[ok] - a12[ok] * b2[ok]) / detA[ok]
        deta = (-a12[ok] * b1[ok] + a11[ok] * b2[ok]) / detA[ok]
        _xi_old = xi[idx].copy()
        _eta_old = eta[idx].copy()
        xi[idx] = np.clip(xi[idx] - dxi, -1.5, 1.5)
        eta[idx] = np.clip(eta[idx] - deta, -1.5, 1.5)
        _last_move2[idx] = (xi[idx] - _xi_old) ** 2 + (eta[idx] - _eta_old) ** 2
        conv = (dxi * dxi + deta * deta) < 1e-20
        active[idx[conv]] = False  # converged AFTER the clipped update
        # (CLOSEST-POINT) a lane whose clipped iterate did not move is at a
        # projected fixed point: nothing further can change it; retire it
        # now (its iterate is what it always was; the edge fallback is
        # exact).
        stuck = (~conv) & (_last_move2[idx] < 1e-20)
        active[idx[stuck]] = False

    # Reuse the same whole-patch proof for refinement and final admission.
    _convex = cp_convex_on_patches(Q, X)
    pi = np.flatnonzero(_convex & (np.abs(xi) < 1.0) & (np.abs(eta) < 1.0))
    if pi.size:
        xi[pi], eta[pi] = _quad_stationarity_polish(Q[pi], X[pi], xi[pi], eta[pi])

    # Final evaluation at (xi, eta)
    N, dNdxi, dNdeta = _shape(xi, eta)
    dxdxi = np.einsum("pk,pkd->pd", dNdxi, Qa)
    dxdeta = np.einsum("pk,pkd->pd", dNdeta, Qa)
    nq = np.cross(dxdxi, dxdeta)
    nqn = np.sqrt(nq[:, 0] ** 2 + nq[:, 1] ** 2 + nq[:, 2] ** 2)
    _a11f = dxdxi[:, 0] ** 2 + dxdxi[:, 1] ** 2 + dxdxi[:, 2] ** 2
    _a22f = dxdeta[:, 0] ** 2 + dxdeta[:, 1] ** 2 + dxdeta[:, 2] ** 2
    normal_scale = _GUARD_EPS * np.sqrt(_a11f * _a22f)
    exceptional = (
        ~np.isfinite(nqn)
        | ~np.isfinite(normal_scale)
        | (normal_scale == 0.0)
        | (nqn < _NEWELL_NORM_FLOOR)
    )
    badn = exceptional | (nqn <= normal_scale)
    nq = nq / np.where(badn, 1.0, nqn)[:, None]
    nq[badn] = (0.0, 0.0, 1.0)
    for lane in np.flatnonzero(exceptional):
        nq[lane] = _quad_normal_recover(dxdxi[lane], dxdeta[lane])
    flip = np.asarray(quad_orientation_flip(Q, nrm))
    nq[flip] = -nq[flip]

    inside = (xi >= -1.0) & (xi <= 1.0) & (eta >= -1.0) & (eta <= 1.0)

    W = np.zeros((n, 4))
    gap = np.zeros(n)
    dip = np.zeros(n)
    dist2 = np.zeros(n)
    n_out = np.where(inside[:, None], nq, nrm)

    ii = np.where(inside)[0]
    if ii.size:
        Ns = np.maximum(N[ii], 0.0)
        s = Ns.sum(axis=1)
        oks = s > 1e-30
        Wi = np.where(oks[:, None], Ns / np.where(oks, s, 1.0)[:, None], 0.25)
        W[ii] = Wi
        diff = -np.einsum("pk,pkd->pd", Wi, Qt[ii])
        d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2
        g = diff[:, 0] * nq[ii, 0] + diff[:, 1] * nq[ii, 1] + diff[:, 2] * nq[ii, 2]
        gap[ii] = g
        dist2[ii] = d2
        dip[ii] = np.sqrt(np.maximum(d2 - g * g, 0.0))

    _kkt_fail = np.zeros(n, dtype=bool)
    oo = np.where(~inside)[0]
    if oo.size:
        P = Q[oo]
        Xo = X[oo]
        A = P
        B = np.roll(P, -1, axis=1)
        AB = B - A
        denom = AB[:, :, 0] ** 2 + AB[:, :, 1] ** 2 + AB[:, :, 2] ** 2
        XA = Xo[:, None, :] - A
        tnum = XA[:, :, 0] * AB[:, :, 0] + XA[:, :, 1] * AB[:, :, 1] + XA[:, :, 2] * AB[:, :, 2]
        good = np.isfinite(denom) & (
            denom > 0.0
        )  # (GUARDS) an exactly collapsed edge: its endpoint IS the edge
        t = np.where(good, np.clip(tnum / np.where(good, denom, 1.0), 0.0, 1.0), 0.0)
        dq = (1.0 - t[:, :, None]) * (A - Xo[:, None, :]) + t[:, :, None] * (B - Xo[:, None, :])
        d2e = dq[:, :, 0] ** 2 + dq[:, :, 1] ** 2 + dq[:, :, 2] ** 2
        ibest = np.argmin(d2e, axis=1)  # first-min = scalar strict-< tie-break
        ar = np.arange(oo.size)
        tb = t[ar, ibest]
        # projected KKT check of the boundary minimum for the lanes whose
        # face is convex (the others are rerouted anyway): parametric point
        # of the edge minimum, gradient of d2 there, sign conditions at the
        # active bounds; failures are rerouted.
        _cp_ = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        _pa = _cp_[ibest]
        _pb = _cp_[(ibest + 1) % 4]
        _xe_par = (1.0 - tb)[:, None] * _pa + tb[:, None] * _pb
        _Ne, _dNx, _dNe = _shape(_xe_par[:, 0], _xe_par[:, 1])
        _re = np.einsum("pk,pkd->pd", _Ne, Qt[oo])
        _J1 = np.einsum("pk,pkd->pd", _dNx, Qa[oo])
        _J2 = np.einsum("pk,pkd->pd", _dNe, Qa[oo])
        _g1 = 2.0 * (_J1 * _re).sum(axis=1)
        _g2 = 2.0 * (_J2 * _re).sum(axis=1)
        _Jn = np.maximum(np.linalg.norm(_J1, axis=1), np.linalg.norm(_J2, axis=1))
        _tol = (
            1e-6 * 2.0 * _Jn * np.maximum(np.sqrt(np.maximum((_re * _re).sum(axis=1), 0.0)), _Jn)
            + 1e-300
        )

        def _ok(u: npt.NDArray[np.float64], g: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
            return np.where(
                u >= 1.0 - 1e-12,
                g <= _tol,
                np.where(u <= -1.0 + 1e-12, g >= -_tol, np.abs(g) <= _tol),
            )

        _kkt_ok = _ok(_xe_par[:, 0], _g1) & _ok(_xe_par[:, 1], _g2)
        _kkt_fail[oo[~_kkt_ok]] = True
        # (CUSTODY) return the coordinates of the selected edge point
        xi[oo] = _xe_par[:, 0]
        eta[oo] = _xe_par[:, 1]
        Wo = np.zeros((oo.size, 4))
        Wo[ar, ibest] = 1.0 - tb
        Wo[ar, (ibest + 1) % 4] = tb
        diff = -np.einsum("pk,pkd->pd", Wo, Qt[oo])
        d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2 + diff[:, 2] ** 2
        edge_normal = np.cross(_J1, _J2)
        edge_length = np.linalg.norm(edge_normal, axis=1)
        edge_scale = _GUARD_EPS * np.sqrt((_J1 * _J1).sum(axis=1) * (_J2 * _J2).sum(axis=1))
        edge_exceptional = (
            ~np.isfinite(edge_length)
            | ~np.isfinite(edge_scale)
            | (edge_scale == 0.0)
            | (edge_length < _NEWELL_NORM_FLOOR)
        )
        edge_bad = edge_exceptional | (edge_length <= edge_scale)
        edge_normal /= np.where(edge_bad, 1.0, edge_length)[:, None]
        edge_normal[edge_bad] = (0.0, 0.0, 1.0)
        for lane in np.flatnonzero(edge_exceptional):
            edge_normal[lane] = _quad_normal_recover(_J1[lane], _J2[lane])
        edge_normal[flip[oo]] *= -1.0
        n_out[oo] = edge_normal
        g = (diff[:, 0] * edge_normal[:, 0] + diff[:, 1] * edge_normal[:, 1]) + diff[
            :, 2
        ] * edge_normal[:, 2]
        W[oo] = Wo
        gap[oo] = g
        dist2[oo] = d2
        dip[oo] = np.sqrt(np.maximum(d2 - g * g, 0.0))

    # Exact boundary supports share scalar/canonical weights and norm
    # order. Positive interior support is never snapped to a
    # lower-dimensional one.
    for i in np.flatnonzero(np.count_nonzero(W, axis=1) <= 2):
        support = np.flatnonzero(W[i] != 0.0)
        if len(support) == 2:
            a, b = map(int, support)
            if tuple(Q[i, b]) < tuple(Q[i, a]):
                a, b = b, a
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                edge, offset = Q[i, b] - Q[i, a], X[i] - Q[i, a]
                den, num = float(np.dot(edge, edge)), float(np.dot(offset, edge))
            if (
                not np.isfinite(Q[i, [a, b]]).all()
                or not np.isfinite(X[i]).all()
                or not np.isfinite(edge).all()
                or not np.isfinite(offset).all()
                or not math.isfinite(den)
                or not math.isfinite(num)
                or not (den > 0.0 or np.all(edge == 0.0))
            ):
                _kkt_fail[i] = True  # Existing scalar/robust range fallback.
                continue
        boundary = _canonical_boundary_projection(Q[i], X[i], W[i])
        normal = np.array(n_out[i], copy=True)
        if boundary is not None:
            W[i] = boundary[1]
            xi[i], eta[i] = cp_edge_param(W[i])
            _, normal = cp_surface_point(Q[i], xi[i], eta[i])
            if flip[i]:
                normal = -normal
            n_out[i] = normal
            _kkt_fail[i] |= not cp_projected_kkt(Q[i], X[i], xi[i], eta[i])
        diff = -material_residual(Q[i], W[i], X[i])
        dist2[i] = float(np.dot(diff, diff))
        gap[i] = float(np.dot(diff, normal))
        dip[i] = np.sqrt(np.maximum(dist2[i] - gap[i] * gap[i], 0.0))

    # Convexity and a small Newton step are opportunity checks. Acceptance
    # additionally requires the original-input global distance-tier proof;
    # inconclusive lanes are rerouted to the certified scalar helper.
    nonconv = (
        (~_convex)
        | (active & (_last_move2 >= 1e-20))
        | _singular
        | (_convex & _kkt_fail)
        | ~np.isfinite(n_out).all(axis=1)
    )
    for i in np.flatnonzero(~nonconv):
        local = Q[i] - Q[i, 0]
        B = 0.25 * ((-local[0] + local[1]) + local[2] - local[3])
        C = 0.25 * ((-local[0] - local[1]) + local[2] + local[3])
        Jn = max(_norm3_fresh(B), _norm3_fresh(C))
        try:
            atol = (_CP_CERT_FLOOR_REL * Jn) ** 2
            nonconv[i] = not _cp_distance_tier_certified(
                Q[i], X[i], float(xi[i]), float(eta[i]), float(dist2[i]), atol
            )
        except (ArithmeticError, ValueError):
            nonconv[i] = True
    return W, gap, dip, dist2, np.stack([xi, eta], axis=1), inside, n_out, nonconv


# -------------------------------------------------------------------------
# Forward candidate selection with batched distances.

# The tracked candidate set contains the face and its 1-ring. The hybrid
# keeps the scalar sequence's DECISIONS and its canonical results while
# paying the scalar price only where a decision needs it:
# * the batched kernel (fast_quad_closest_eval) supplies a distance for
# every eligible quad lane (convex face, converged, KKT-verified);
# triangles, polygons and every lane the kernel returns in `nonconv`
# (non-convex face, still moving, singular, KKT failure) or non-finite
# are evaluated by the scalar helper in their original position;
# * a batched distance is an INTERVAL [d2 - delta, d2 + delta] with delta
# from fwd_lane_bound (machine precision, the coordinate magnitude and
# the distance itself); it decides a comparison only when the whole
# interval decides it the same way;
# * the running best is ALWAYS canonical: a lane that becomes the running
# best is evaluated by the scalar helper at that moment (same xi_eta0 and
# the exact competitor hint the scalar sequence would have passed), so
# every threshold and hint is exact and the winner needs no re-evaluation;
# * a lane whose interval straddles a threshold is evaluated by the scalar
# helper in order (ambiguous: counted). Under the bound, the selected face,
# the far-skip and reset counters and the canonical result (weights,
# closest point, normal, gap, dip, distance, parametric point) follow the
# scalar sequence. Ambiguous intervals use scalar evaluation in order
# instead of choosing from an unresolved bound.
# -------------------------------------------------------------------------
_FWD_BOUND_K = (
    256.0  # allowance factor of the kernel-vs-scalar distance interval (distance-interval reserve)
)


def fwd_lane_bound(
    d2: npt.NDArray[np.float64], R: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the half-width of the scalar helper's dist2 interval at d2.

    The three terms are the relative roundoff of d2 itself, the
    cancellation error of x - x_cp (absolute coordinates of size R,
    difference of size sqrt(d2)) and the floor for a node on the face. The
    parametric point of a converged lane is stationary for d2, so its 1e-10
    convergence tolerance enters d2 only at second order (below eps at
    these scales).

    The enclosure is a MEASURED model
    (_FWD_BOUND_K = 256 against an observed ratio of 2.6), not a proof, and
    it presumes that the batched lane and the scalar helper converge to the
    same point: they run different iterations (a 40-step continuation
    against 10 steps and a grid-seeded bounded solve), and it is the
    strict-convexity certificate, required of every accepted lane, that
    makes the minimiser unique and both algorithms reach it. The enclosure
    therefore inherits every caveat of that certificate.
    """
    eps = np.finfo(float).eps
    d2 = np.maximum(np.asarray(d2, dtype=float), 0.0)
    R = np.asarray(R, dtype=float)
    return _FWD_BOUND_K * eps * (d2 + np.sqrt(d2) * R + eps * R * R)


def _forward_box_lower(points: npt.NDArray[np.float64], query: npt.NDArray[np.float64]) -> float:
    """Return original-vertex convex-hull distance bound, rounded down."""
    if not _cp_support_arithmetic():
        return 0.0
    if not len(points) or not np.isfinite(points).all() or not np.isfinite(query).all():
        return 0.0
    minimum, maximum = np.min(points, axis=0), np.max(points, axis=0)
    result = 0.0
    for d in range(3):
        near = max(float(minimum[d]) - float(query[d]), float(query[d]) - float(maximum[d]), 0.0)
        if not math.isfinite(near):
            return 0.0
        gap = math.nextafter(near, 0.0)
        square = gap * gap
        if not math.isfinite(square):
            return 0.0
        total = result + math.nextafter(square, 0.0)
        if not math.isfinite(total):
            return 0.0
        result = math.nextafter(total, 0.0)
    return result


def _forward_feasible_upper(
    points: npt.NDArray[np.float64],
    query: npt.NDArray[np.float64],
    dist2: float,
    xieta: tuple[float, ...],
) -> float:
    """Enclose a feasible original-input point; unsupported: no prune."""
    if not _cp_support_arithmetic():
        return math.inf
    if len(points) == 4 and xieta is not None:
        from imppy.contact.geometry import _cp_feasible_value

        value = _cp_feasible_value(points, query, float(xieta[0]), float(xieta[1]), dist2)
        if value is not None:
            return value[1]
    # A vertex is feasible for every retained TRI, QUAD or polygon-fan map.
    upper = math.inf
    for vertex in points:
        total = 0.0
        for d in range(3):
            delta = float(vertex[d]) - float(query[d])
            if not math.isfinite(delta):
                total = math.inf
                break
            magnitude = math.nextafter(abs(delta), math.inf)
            square = magnitude * magnitude
            if not math.isfinite(square):
                total = math.inf
                break
            total = math.nextafter(total + math.nextafter(square, math.inf), math.inf)
        upper = min(upper, total)
    return upper


def forward_select_hybrid(
    cands: list[int],
    lane_d2: Sequence[float | None],
    lane_delta: Sequence[float | None],
    far_thr: list[float] | None,
    hyst_face: int,
    hyst: float,
    eval_exact: Callable[..., Any],
    *,
    enabled: npt.NDArray[np.bool_] | None = None,
    lane_lower: Sequence[float | None] | npt.NDArray[np.float64] | None = None,
    eval_lower: Callable[..., Any] | None = None,
    eval_upper: Callable[..., Any] | None = None,
    witness: bool = False,
) -> tuple[int, float, tuple[Any, ...] | None, Any]:
    """Select exact results; approximate lanes only schedule opportunities.

    Candidate order and the scalar distance/hysteresis rules decide the
    winner. Optional eval_lower(i) must bound the original face distance
    from below; eval_upper(i, result, dist2) must bound an original
    feasible point from above. Only these geometric proofs can omit a face
    or provide a competitor hint. Without them all enabled faces are
    scalar-evaluated. lane_d2, lane_delta and lane_lower remain
    scheduling/opportunity inputs, not proof authority. far_thr is the
    tracked (4*edge+1e-12)^2 threshold; None selects unbiased fallback.
    Admission belongs to the history-aware law. Counters report scalar
    evaluations, proof-pruned faces, measured opportunities/contradictions
    and far refusals.
    """
    best_pos = -1
    best_d2 = best_upper = math.inf
    h_exact = f_exact = f_lower = math.inf
    best_res = None
    st = {"scalar": 0, "batched": 0, "ambiguous": 0, "far_skip": 0, "violation": 0}

    def _best_case(i: int) -> float:
        value = lane_d2[i]
        if value is not None and math.isfinite(value):
            return float(value)
        lower = None if lane_lower is None else lane_lower[i]
        if lower is not None and math.isfinite(lower):
            return float(lower)
        return -math.inf

    lower_bounds = None
    if eval_lower is not None:
        lower_bounds = []
        for i in range(len(cands)):
            value = 0.0 if enabled is not None and not enabled[i] else float(eval_lower(i))
            lower_bounds.append(value if math.isfinite(value) and value >= 0.0 else 0.0)

    def _visit_key(i: int) -> float:
        return lower_bounds[i] if lower_bounds is not None else _best_case(i)

    order = (
        sorted(range(len(cands)), key=lambda i: (_visit_key(i), i))
        if far_thr is None
        else range(len(cands))
    )
    for i in order:
        fi = cands[i]
        if enabled is not None and not enabled[i]:
            continue
        lower = 0.0 if lower_bounds is None else lower_bounds[i]
        if far_thr is None and lower > best_upper:
            st["batched"] += 1
            continue
        if far_thr is not None and lower > float(far_thr[i]):
            st["far_skip"] += 1
            st["batched"] += 1
            if witness:
                f_lower = min(f_lower, lower)
            continue
        lead = best_pos >= 0 and cands[best_pos] == hyst_face and fi != hyst_face
        thr = best_d2 * (1.0 - hyst) if lead else best_d2
        lane = lane_d2[i]
        approximate = certain_better = False
        if lane is not None and math.isfinite(lane):
            approximate = True
            delta = lane_delta[i]
            certain_better = (
                delta is not None and math.isfinite(delta) and float(lane) + float(delta) < thr
            )
        dist2, res = eval_exact(i, best_upper)
        st["scalar"] += 1
        if approximate and not certain_better:
            st["ambiguous"] += 1
        if far_thr is not None and math.isfinite(dist2) and dist2 > float(far_thr[i]):
            st["far_skip"] += 1
            if witness:
                f_exact = min(f_exact, dist2)
            continue
        if not math.isfinite(dist2):
            if certain_better:
                st["violation"] += 1
            continue
        if certain_better and not dist2 < thr:
            st["violation"] += 1
        if dist2 < thr or (best_pos >= 0 and dist2 == best_d2 and i < best_pos):
            best_pos, best_d2, best_res = i, float(dist2), res
            upper = math.inf if eval_upper is None else float(eval_upper(i, res, dist2))
            best_upper = upper if math.isfinite(upper) and upper >= 0.0 else math.inf
            if witness:
                h_exact = math.inf
        elif witness and lead:
            h_exact = min(h_exact, dist2)
    if witness:
        tracked = far_thr is not None and best_pos >= 0
        st["hyst_kept"] = 3 if tracked and cands[best_pos] == hyst_face and h_exact < best_d2 else 0
        st["far_nearer"] = (
            (3 if f_exact < best_d2 else 1 if f_lower < best_d2 else 0) if tracked else 0
        )
    return best_pos, best_d2, best_res, st


def scatter_self_test() -> None:
    """Check np.bincount against sequential np.add.at on fixed inputs.

    This environment check runs at the first contact evaluation. A changed
    accumulation order can affect a geometry decision; disagreement
    refuses.
    """
    rng = np.random.default_rng(20260908)
    n_bins, n_items = 257, 6000
    ptr = rng.integers(0, n_bins, n_items)
    vals = rng.standard_normal((n_items, 3)) * 10.0 ** rng.integers(-6, 6, (n_items, 1))
    for order in ("unsorted", "sorted"):
        p = np.sort(ptr) if order == "sorted" else ptr
        ref = np.zeros((n_bins, 3))
        np.add.at(ref, p, vals)
        alt = np.zeros((n_bins, 3))
        for k in range(3):
            alt[:, k] = np.bincount(p, weights=vals[:, k], minlength=n_bins)
        if not np.array_equal(ref.view(np.uint64), alt.view(np.uint64)):
            raise RuntimeError(
                "np.bincount does not reproduce np.add.at bit for bit on this numpy ("
                f"{np.__version__}, {order} indices): the owner-centroid scatter of the "
                "contact precompute would move a gate-visible integer; pin numpy 1.26.4 "
                "or restore np.add.at"
            )


def select_hybrid_batched_reference(
    pts_flat: npt.ArrayLike,
    cand_off: npt.NDArray[np.int64],
    normals: npt.ArrayLike,
    node_off: npt.NDArray[np.int64],
    cands: npt.NDArray[np.int64],
    lane_d2: npt.ArrayLike,
    lane_delta: npt.ArrayLike,
    me_cand: npt.NDArray[np.float64] | None,
    hyst_face: npt.NDArray[np.int64],
    hyst: float,
    X: npt.ArrayLike,
    xi_eta0: npt.ArrayLike,
    has_xieta0: npt.ArrayLike,
    *,
    eval_face: Callable[..., Any],
    enabled: npt.NDArray[np.bool_] | None = None,
    lane_lower: npt.NDArray[np.float64] | None = None,
    evidence: npt.NDArray[np.int64] | None = None,
) -> tuple[npt.NDArray[Any], ...]:
    """Evaluate the hybrid closest-face selector in canonical node order.

    eval_face receives ordered face points, a normal, the query, an
    optional parameter hint and a distance bound. lane_d2 carries NaN for
    unavailable approximate lanes; me_cand is None in the complete fallback
    phase. Results use the native binding's flat-array layout, including
    numerical search counters. The optional evidence array stores each
    node's hyst_kept and far_nearer levels. No selection snapshot is
    allocated.
    """
    from imppy.contact.spatial import _index_vector

    pts_flat = np.asarray(pts_flat, dtype=float)
    normals = np.asarray(normals, dtype=float)
    X = np.asarray(X, dtype=float)
    xi_eta0 = np.asarray(xi_eta0, dtype=float)
    cand_off, node_off, cands, hyst_face = map(
        _index_vector, (cand_off, node_off, cands, hyst_face)
    )
    lane_d2 = np.asarray(lane_d2, dtype=float)
    lane_delta = np.asarray(lane_delta, dtype=float)
    has_xieta0 = np.asarray(has_xieta0, dtype=bool)
    me = None if me_cand is None else np.asarray(me_cand, dtype=float)
    if pts_flat.ndim != 2 or pts_flat.shape[1] != 3:
        raise ValueError("pts_flat: expected (M,3)")
    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError("normals: expected (n_cand,3)")
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("X: expected (n_nodes,3)")
    n_nodes, n_cand = len(X), len(normals)
    if xi_eta0.shape != (n_nodes, 2):
        raise ValueError("xi_eta0: expected (n_nodes,2)")
    if cand_off.shape != (n_cand + 1,) or node_off.shape != (n_nodes + 1,):
        raise ValueError("offsets: expected n_cand+1 and n_nodes+1")
    if cands.shape != (n_cand,) or lane_d2.shape != (n_cand,) or lane_delta.shape != (n_cand,):
        raise ValueError("cands / lane_d2 / lane_delta: expected n_cand")
    if hyst_face.shape != (n_nodes,) or has_xieta0.shape != (n_nodes,):
        raise ValueError("hyst_face / has_xieta0: expected n_nodes")
    if me is not None and me.shape != (n_cand,):
        raise ValueError("me_cand: expected n_cand")
    if (
        np.any(cand_off < 0)
        or np.any(cand_off > len(pts_flat))
        or np.any(cand_off[1:] < cand_off[:-1])
    ):
        raise ValueError("cand_off: out of range")
    if np.any(node_off < 0) or np.any(node_off > n_cand) or np.any(node_off[1:] < node_off[:-1]):
        raise ValueError("node_off: out of range")
    lower = None if lane_lower is None else np.asarray(lane_lower, dtype=float)  # NaN = no bound
    if lower is not None and lower.shape != cands.shape:
        raise ValueError("lane_lower: expected one bound per candidate")
    if enabled is not None:
        enabled = np.asarray(enabled, dtype=bool)
        if enabled.shape != cands.shape:
            raise ValueError("enabled: expected one flag per candidate")
    if evidence is not None and not (
        isinstance(evidence, np.ndarray)
        and evidence.dtype == np.int64
        and evidence.flags.c_contiguous
        and evidence.flags.writeable
        and evidence.shape == (n_nodes, 2)
    ):
        raise ValueError("evidence: expected a writable C-contiguous int64 (n_nodes, 2)")
    best_pos = np.full(n_nodes, -1, dtype=np.int64)
    best_d2 = np.full(n_nodes, np.inf)
    w_all: list[float] = []
    w_off = np.zeros(n_nodes + 1, dtype=np.int64)
    n_use = np.zeros((n_nodes, 3))
    gap = np.zeros(n_nodes)
    dip = np.zeros(n_nodes)
    xieta = np.zeros((n_nodes, 2))
    has_xieta = np.zeros(n_nodes, dtype=bool)
    has_res = np.zeros(n_nodes, dtype=bool)
    st_out = np.zeros((n_nodes, 5), dtype=np.int64)
    for k in range(n_nodes):
        lo, hi = int(node_off[k]), int(node_off[k + 1])
        c_ids = [int(v) for v in cands[lo:hi]]
        l_d2 = [(None if not np.isfinite(v) else float(v)) for v in lane_d2[lo:hi]]
        l_dl = [float(v) for v in lane_delta[lo:hi]]
        far = None if me is None else [(4.0 * float(me[c]) + 1e-12) ** 2 for c in range(lo, hi)]
        hf = int(hyst_face[k])
        x = X[k]

        def eval_exact(
            i: int,
            d2_hint: float,
            _lo: int = lo,
            _k: int = k,
            _hf: int = hf,
            _x: npt.NDArray[np.float64] = x,
        ) -> tuple[
            float,
            tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float, float, tuple[Any, ...]],
        ]:
            c = _lo + i
            pts = pts_flat[int(cand_off[c]) : int(cand_off[c + 1])]
            xe = xi_eta0[_k] if (has_xieta0[_k] and int(cands[c]) == _hf) else None
            w_, n_use_, _xc, gap_s0_, dip_s_, dist2_, xieta_ = eval_face(
                pts, normals[c], _x, xe, competitor_prune_hint(d2_hint, pts, _x)
            )
            return float(dist2_), (w_, n_use_, gap_s0_, dip_s_, xieta_)

        l_lo = (
            None
            if lower is None
            else [(None if not np.isfinite(v) else float(v)) for v in lower[lo:hi]]
        )

        def eval_lower(i: int, _lo: int = lo, _x: npt.NDArray[np.float64] = x) -> float:
            c = _lo + i
            return _forward_box_lower(pts_flat[int(cand_off[c]) : int(cand_off[c + 1])], _x)

        def eval_upper(
            i: int,
            result: tuple[
                npt.NDArray[np.float64], npt.NDArray[np.float64], float, float, tuple[float, ...]
            ],
            dist2: float,
            _lo: int = lo,
            _x: npt.NDArray[np.float64] = x,
        ) -> float:
            c = _lo + i
            return _forward_feasible_upper(
                pts_flat[int(cand_off[c]) : int(cand_off[c + 1])], _x, dist2, result[4]
            )

        pos, d2, res, st = forward_select_hybrid(
            c_ids,
            l_d2,
            l_dl,
            far,
            hf,
            (hyst if me is not None else 0.0),
            eval_exact,
            enabled=None if enabled is None else enabled[lo:hi],
            lane_lower=l_lo,
            eval_lower=eval_lower,
            eval_upper=eval_upper,
            witness=evidence is not None,
        )
        best_pos[k] = pos
        best_d2[k] = d2
        if evidence is not None:
            evidence[k, 0], evidence[k, 1] = st["hyst_kept"], st["far_nearer"]
        st_out[k] = (st["scalar"], st["batched"], st["ambiguous"], st["far_skip"], st["violation"])
        if pos >= 0 and res is not None:
            w_, n_use_, gap_s0_, dip_s_, xieta_ = res
            w_all.extend(float(v) for v in np.asarray(w_, dtype=float).ravel())
            n_use[k] = np.asarray(n_use_, dtype=float).ravel()[:3]
            gap[k] = float(gap_s0_)
            dip[k] = float(dip_s_)
            has_res[k] = True
            if xieta_ is not None:
                has_xieta[k] = True
                xieta[k] = (float(xieta_[0]), float(xieta_[1]))
        w_off[k + 1] = len(w_all)
    return (
        best_pos,
        best_d2,
        np.asarray(w_all, dtype=float),
        w_off,
        n_use,
        gap,
        dip,
        xieta,
        has_xieta,
        has_res,
        st_out,
    )
