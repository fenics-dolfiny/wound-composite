"""Current-geometry face selection and contact-pair eligibility checks.

Search may read history for exact-tie custody. These owners cannot engage a
pair, move a tracker, close a spring or book work. Direction-specific
history preparation remains in law.py, after geometry, support and birth
checks.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact import geometry as _cg
from imppy.contact.features import (
    ContactFeatureGeometryUnresolved,
    feature_distance_lower,
    feature_distance_upper,
    same_feature,
    shared_feature,
)
from imppy.contact.geometry import material_residual
from imppy.contact.law import nodal_contact_scale
from imppy.contact.membership import INDETERMINATE, INSIDE, live_master_cells
from imppy.contact.reverse import bounded_visit_order
from imppy.contact.search import _NO_FORWARD_SELECTION, forward_search_radius
from imppy.contact.setup import nodal_pair_stiffness
from imppy.contact.state import history_keys_for_node, in_grace, nodal_episode_loaded

if TYPE_CHECKING:
    from imppy.config import Config
    from imppy.contact.features import FeatureEvidence
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.membership import MasterCells
    from imppy.contact.nts import ReverseFaceGeometry
    from imppy.contact.record import ReverseSelectionEvidence, SelectionWitness
    from imppy.contact.reverse import ReverseProjectionWorkspace
    from imppy.contact.search import ForwardTrackedSelection
    from imppy.contact.setup import ContactSetup, ContactTopology
    from imppy.contact.spatial import CandidatePool
    from imppy.contact.state import ContactState, HistoryMap
    from imppy.contact.surface import LayerStiffness, ShareTable


def reverse_phase_minima(
    distances: npt.NDArray[np.float64], rejected: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """First-in-row winners of the entry-filtered and unfiltered phases.

    Distances remain a live workspace view. Recompute after projection or
    eligibility writes; equal distances keep the original candidate order.
    """
    filtered = np.where(rejected, np.inf, distances)
    return filtered, np.argmin(filtered, axis=1), np.argmin(distances, axis=1)


def reverse_phase_usage(
    filtered: npt.NDArray[np.float64],
    distances: npt.NDArray[np.float64],
    filtered_min: npt.NDArray[np.int64],
    plain_min: npt.NDArray[np.int64],
    has_entry: npt.NDArray[np.bool_],
    rejected_counts: npt.NDArray[np.int64],
    rows: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.bool_], ...]:
    """Choose filtered winners, falling back only under the entry rule."""
    found_filtered = filtered[rows, filtered_min] < np.inf
    found_plain = distances[rows, plain_min] < np.inf
    use_filtered = has_entry & found_filtered
    use_plain = (~has_entry & found_plain) | (
        has_entry & (~found_filtered) & (rejected_counts > 0) & found_plain
    )
    return use_filtered, use_plain


@dataclass(slots=True)
class ReverseSelectionStage:
    """Visit and filter one reverse window without physical history writes.

    Pending geometry and its initial proof-counter snapshot belong to this
    window. Projection caches are supplied explicitly for each query and
    never reused across queries. The workspace owns projection arithmetic.
    """

    features: "FeatureEvidence | None"
    coordinates: np.ndarray
    count: int
    nodal: bool
    pending: list | None = field(init=False)
    proof_stats: tuple | None = field(init=False)

    def __post_init__(self) -> None:
        self.pending = [None] * self.count if self.nodal and self.features is not None else None
        self.proof_stats = (
            None
            if self.pending is None
            else (_cg._CP_STATS["unverified"], _cg._CP_STATS["cert_fail"])
        )

    def eligible(
        self,
        workspace: "ReverseProjectionWorkspace",
        i: int,
        j: int,
        vertices: list[int | np.int64],
        weights: npt.NDArray[np.float64],
        t: int,
        *,
        projections: dict[tuple[int, ...], tuple[float, ...]],
        witness: "SelectionWitness | None" = None,
        evidence: "ReverseSelectionEvidence | None" = None,
    ) -> bool | None:
        """Apply feature eligibility, deferring only the geometry error."""
        blocker: dict[str, Any] | None = None
        if evidence is not None:
            evidence.raw[t], evidence.raw_set[t], blocker = workspace.d2_flat[t], True, {}
        if self.features is None:
            raise RuntimeError("contact feature eligibility requires the active face set")
        try:
            eligible = self.features.eligible(
                int(workspace.bmel_active_arr[j]),
                vertices,
                weights,
                workspace.Xs[i],
                float(workspace.d2_flat[i * workspace.K + j]),
                kernels=workspace.kernels,
                projections=projections,
                blocker=blocker,
            )
        except ContactFeatureGeometryUnresolved as error:
            if self.pending is None:
                raise
            if self.proof_stats != (_cg._CP_STATS["unverified"], _cg._CP_STATS["cert_fail"]):
                raise RuntimeError(
                    "CONTACT_CLOSEST_POINT_UNVERIFIED: unresolved feature projection"
                ) from error
            lower_bound = feature_distance_lower(
                self.coordinates[np.asarray(vertices, dtype=np.int64)], workspace.Xs[i], weights
            )
            old = self.pending[i]
            if old is None or lower_bound < old[0]:
                self.pending[i] = lower_bound, error
            if evidence is not None:
                # This lane can be excluded only by the strict comparison
                # in filter_query, without inventing a feature blocker.
                evidence.status[i * workspace.K + j], evidence.bound[i * workspace.K + j] = (
                    0,
                    lower_bound,
                )
            eligible = None
        if not eligible:
            workspace.d2_flat[t] = np.inf
            if evidence is not None and eligible is not None:
                if witness is None or blocker is None:
                    raise RuntimeError("reverse blocker recording needs the selection witness")
                evidence.status[t] = 3
                evidence.blockers[t] = blocker
                witness.dead += witness.dead_blocker(blocker["patch"])
        return eligible

    def project_candidates(
        self,
        workspace: "ReverseProjectionWorkspace",
        *,
        bounded: bool,
        centers: npt.NDArray[np.float64],
        face_geometry: "ReverseFaceGeometry",
        topk: int | None,
        nodes: npt.NDArray[np.int64],
        entry_normals: "HistoryMap[int]",
        previous_faces: "HistoryMap[int]",
        witness: "SelectionWitness | None" = None,
        evidence: "ReverseSelectionEvidence | None" = None,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64] | None]:
        """Project candidates in the original bounded or exhaustive order.

        A bounded incumbent changes only after an eligible projection.
        Previous faces retain the original protection; a small prepared
        quad block may still be pruned by a newer incumbent before any
        exact projection.
        """
        flagged = workspace.flagged_rows
        exact, quads = workspace.exact, workspace.quads
        if not bounded and np.any(workspace.qm):
            flagged = quads(workspace.C, workspace.Xs)
            if evidence is not None:
                evidence.flagged[workspace.qm] = workspace.ncv_flat[workspace.qm]
            if self.features is not None:
                for t in np.flatnonzero(workspace.qm & np.isfinite(workspace.d2_flat)):
                    if shared_feature(workspace.W_flat[t]):
                        exact(int(t))
                        _cg._CP_STATS["reroute"] += 1
                flagged = flagged[workspace.ncv_flat[flagged]]
        lower = None
        if bounded:
            visits, lower, allowance = bounded_visit_order(
                workspace.Xs,
                centers,
                workspace.bmn,
                workspace.bmel_active_arr,
                face_geometry.minimum,
                face_geometry.maximum,
                topk,  # type: ignore[arg-type]
                centroid_selector=workspace.kernels.centroid_candidates,
                box_magnitude=face_geometry.box_magnitude,
            )
            for i, visit in enumerate(visits):
                entry = entry_normals.get(int(nodes[i]))
                previous = previous_faces.get(int(nodes[i]), -1)
                plain = filtered = np.inf
                projections: dict[tuple[int, ...], tuple[float, ...]] = {}
                for begin in range(0, len(visit), 32):
                    block = visit[begin : begin + 32]
                    bound = plain if self.nodal or entry is None else max(plain, filtered)
                    needed = (lower[i, block] <= bound) | (
                        (not self.nodal) & (workspace.bmel_active_arr[block] == previous)
                    )
                    quad_rows = block[needed & workspace.qm[i * workspace.K + block]]
                    if len(quad_rows):
                        quads(
                            workspace.C[i : i + 1, quad_rows],
                            workspace.Xs[i : i + 1],
                            i * workspace.K + quad_rows,
                        )
                    for j in block:
                        t = i * workspace.K + int(j)
                        bound = plain if self.nodal or entry is None else max(plain, filtered)
                        if lower[i, j] > bound and (
                            self.nodal or workspace.bmel_active_arr[j] != previous
                        ):
                            workspace.d2_flat[t] = np.inf
                            workspace.ncv_flat[t] = False
                            if evidence is not None:
                                evidence.status[t], evidence.bound[t] = 0, lower[i, j]
                            continue
                        if evidence is not None:
                            evidence.flagged[t] = bool(workspace.qm[t] and workspace.ncv_flat[t])
                        if (
                            workspace.qm[t]
                            and np.isfinite(workspace.d2_flat[t])
                            and shared_feature(workspace.W_flat[t])
                        ):
                            exact(t)
                            _cg._CP_STATS["reroute"] += 1
                        if not workspace.qm[t] or workspace.ncv_flat[t]:
                            was_flagged = bool(workspace.ncv_flat[t])
                            exact(t)
                            _cg._CP_STATS["reroute"] += int(was_flagged)
                        if not np.isfinite(workspace.d2_flat[t]):
                            continue
                        if workspace.verts_obj[t] is not None:
                            verts, weights = workspace.verts_obj[t]
                        else:
                            verts, weights = (
                                workspace.Vord[workspace.quad_local[j]].tolist(),
                                workspace.W_flat[t],
                            )
                        if not self.eligible(
                            workspace,
                            i,
                            int(j),
                            verts,
                            weights,
                            t,
                            projections=projections,
                            witness=witness,
                            evidence=evidence,
                        ):
                            continue
                        upper = float(workspace.d2_flat[t]) + allowance[i, j]
                        plain = min(plain, upper)
                        dot = (
                            float(np.einsum("d,d->", workspace.n_flat[t], entry))
                            if entry is not None
                            else 0.0
                        )
                        if entry is not None and not dot < -0.2:
                            filtered = min(filtered, upper)
            flagged = np.zeros(0, dtype=np.int64)
        else:
            for t in np.where(~workspace.qm)[0]:
                exact(int(t))
        return flagged, lower

    def filter_query(
        self,
        workspace: "ReverseProjectionWorkspace",
        i: int,
        distances: npt.NDArray[np.float64],
        *,
        bounded: bool,
        witness: "SelectionWitness | None" = None,
        evidence: "ReverseSelectionEvidence | None" = None,
    ) -> None:
        """Filter an exhaustive query and discharge its pending error.

        Bounded traversal already applied eligibility with its query-local
        cache. Exclude an unresolved face only when its lower bound is
        strictly above the current nearest competitor's upper bound.
        """
        if not bounded:
            projections: dict[tuple[int, ...], tuple[float, ...]] = {}
            for j in range(workspace.K):
                t = i * workspace.K + j
                if not np.isfinite(workspace.d2_flat[t]):
                    continue
                face = int(workspace.C[i, j])
                verts = (
                    workspace.verts_obj[t][0]
                    if workspace.verts_obj[t] is not None
                    else workspace.Vord[workspace.quad_local[face]].tolist()
                )
                self.eligible(
                    workspace,
                    i,
                    face,
                    verts,
                    workspace.weights(i, j),
                    t,
                    projections=projections,
                    witness=witness,
                    evidence=evidence,
                )
        if self.pending is not None and self.pending[i] is not None:
            lower_bound, error = self.pending[i]
            nearest = int(np.argmin(distances[i]))
            upper = (
                math.inf
                if not np.isfinite(distances[i, nearest])
                else feature_distance_upper(
                    distances[i, nearest],
                    self.coordinates[np.asarray(workspace.vertices(i, nearest), dtype=np.int64)],
                    workspace.Xs[i],
                    workspace.weights(i, nearest),
                )
            )
            if not lower_bound > upper:
                raise error

    def choose_face(
        self,
        workspace: "ReverseProjectionWorkspace",
        i: int,
        j: int,
        reason: int,
        node: int,
        *,
        previous_faces: "HistoryMap[int]",
        filtered: npt.NDArray[np.float64],
        distances: npt.NDArray[np.float64],
        plain_min: npt.NDArray[np.int64],
        use_filtered: npt.NDArray[np.bool_],
        feature_choice: npt.NDArray[np.bool_],
        hysteresis: float,
        custody: dict[int, bool] | None,
        membership: "MasterCells | None",
    ) -> tuple[int, int, int, int | None]:
        """Apply previous-face preference and the membership override.

        Return final column, pre-membership choice, reason and membership
        code. Nodal selection keeps the nearest eligible face, retaining
        the previous face only on an exact tie. Classification for a later
        nonnegative gap remains at the caller's post-preparation point.
        """
        previous = previous_faces.get(node, -1)
        columns = (
            np.where(workspace.bmel_active_arr[workspace.C[i]] == previous)[0]
            if previous >= 0
            else np.zeros(0, dtype=np.int64)
        )
        prior = int(columns[0]) if columns.size else None
        if prior is not None and not self.nodal:
            previous_distance = (
                float(filtered[i, prior]) if use_filtered[i] else float(distances[i, prior])
            )
            winning_distance = float(filtered[i, j]) if use_filtered[i] else float(distances[i, j])
            shared_custody = (
                self.features is not None
                and custody is not None
                and custody.get(node, False)
                and previous_distance == winning_distance
                and same_feature(
                    workspace.vertices(i, prior),
                    workspace.weights(i, prior),
                    workspace.vertices(i, j),
                    workspace.weights(i, j),
                )
            )
            interior_hysteresis = (
                not feature_choice[i]
                and previous_distance <= winning_distance / (1.0 - hysteresis)
                and not (self.features is not None and shared_feature(workspace.weights(i, prior)))
            )
            if np.isfinite(previous_distance) and (shared_custody or interior_hysteresis):
                if j != prior:
                    reason = 3 if shared_custody else 2
                j = prior
        chosen, nearest = j, int(plain_min[i])
        inside_code = None
        previous_tie = (
            prior is not None
            and prior != nearest
            and np.isfinite(workspace.d2_flat[i * workspace.K + prior])
            and workspace.d2_flat[i * workspace.K + prior]
            == workspace.d2_flat[i * workspace.K + nearest]
        )
        if (
            not self.nodal
            and membership is not None
            and (j != nearest or previous_tie)
            and np.isfinite(workspace.d2_flat[i * workspace.K + nearest])
        ):
            inside_code = self.consult_membership(workspace, i, node, membership)
            if inside_code == 1:
                pick = nearest
                if previous_tie and prior is not None:
                    pick = prior
                    membership.inside_nearest[4] += 1
                if pick != j and reason != 0:
                    membership.inside_nearest[2 if reason == 1 else 3] += 1
                j = pick
        if self.nodal:
            j = prior if previous_tie and prior is not None else nearest
            reason = 0 if j == nearest else 3
        return j, chosen, reason, inside_code

    @staticmethod
    def consult_membership(
        workspace: "ReverseProjectionWorkspace", i: int, node: int, membership: "MasterCells"
    ) -> int:
        """Classify a query, then book counters in their original order."""
        code = membership.classify(workspace.Xs[i])
        membership.tested += 1
        membership.inside_nearest[0] += 1
        if code == 1:
            membership.admitted += 1
            membership.inside_nearest[1] += 1
            membership.inside_nodes.add(node)
        else:
            membership.inside_nearest[6 if code == 0 else 7] += 1
        return code

    def result(
        self,
        workspace: "ReverseProjectionWorkspace",
        i: int,
        j: int,
        rejected: npt.NDArray[np.bool_],
    ) -> tuple[float, int, tuple[Any, ...], bool] | None:
        """Prepare the result tuple with its role-specific borrowing.

        Exact vertices/weights are borrowed. Batched weights and every
        returned normal are copied. The material-point validity guard
        precedes feature classification; preparing a result performs no new
        projection.
        """
        t = i * workspace.K + j
        face = int(workspace.C[i, j])
        if not np.isfinite(workspace.d2_flat[t]):
            return None
        if workspace.verts_obj[t] is not None:
            verts, weights = workspace.verts_obj[t]
        else:
            verts, weights = (
                [int(v) for v in workspace.Vord[workspace.quad_local[face]]],
                workspace.W_flat[t].copy(),
            )
        gap = float(workspace.gap_flat[t])
        dip = math.sqrt(max(float(workspace.d2_flat[t]) - gap**2, 0.0))
        if self.features is not None:
            point = workspace.kernels.pair_material_point(weights, verts, self.coordinates)
            if point is not None:
                gap, dip, _ = self.features.classify(
                    int(workspace.bmel_active_arr[face]),
                    verts,
                    weights,
                    -material_residual(
                        self.coordinates[np.asarray(verts, dtype=int)], weights, workspace.Xs[i]
                    ),
                    float(workspace.d2_flat[t]),
                    gap,
                    dip,
                )
        return (
            float(workspace.d2_flat[t]),
            int(workspace.bmel_active_arr[face]),
            (
                gap,
                verts,
                weights,
                workspace.n_flat[t].copy(),
                int(workspace.bmel_active_arr[face]),
                tuple(float(x) for x in workspace.xieta_flat[t]),
                dip,
            ),
            bool(rejected[i, j]),
        )


@dataclass(slots=True)
class ContactPairEligibility:
    """Pair eligibility and rejected-history invariants for one evaluation.

    Membership caches are local to the current endpoint. Existing episodes
    retain their frozen stiffness. A new coefficient is validated before
    any engagement, slip, onset or tracker mutation. Failure never releases
    a loaded pair merely because its current geometry is unresolved.
    """

    cfg: "Config"
    topo: "ContactTopology"
    setup: "ContactSetup"
    state: "ContactState"
    coordinates: np.ndarray
    activity: npt.NDArray[np.float64] | None
    layer: "LayerStiffness"
    tables: tuple
    retained: tuple
    step: int
    time: float
    grace_time: float
    continuation_cells: "dict[int, MasterCells | None]" = field(default_factory=dict, init=False)

    def loaded(self, node: int) -> bool:
        return nodal_episode_loaded(self.state, node)

    def current_side(
        self,
        reverse: bool,
        query: npt.NDArray[np.float64],
        cells: "MasterCells | None" = None,
    ) -> int:
        if cells is None:
            body = int(reverse)
            if body not in self.continuation_cells:
                from imppy.contact.topology import body_membership_cells

                topology_cells = body_membership_cells(self.topo, body)
                self.continuation_cells[body] = (
                    None
                    if topology_cells is None
                    else live_master_cells(
                        self.coordinates, topology_cells, self.activity, self.setup.ref_coords
                    )
                )
            cells = self.continuation_cells[body]
        return INDETERMINATE if cells is None else cells.classify(query, count=False)

    def deep_continuation(
        self,
        node: int,
        reverse: bool,
        query: npt.NDArray[np.float64],
        cells: "MasterCells | None" = None,
    ) -> bool:
        engage = self.state.engage
        stiffness = engage["Kn"].get(node)
        return (
            self.loaded(node)
            and node not in engage["closed_at"]
            and np.isfinite(self.setup.h_contact)
            and self.setup.h_contact > 0.0
            and in_grace(
                self.step,
                engage["last_active"].get(node),
                self.time,
                engage["last_active_t"].get(node),
                self.grace_time,
            )
            and stiffness is not None
            and np.isfinite(stiffness)
            and stiffness > 0.0
            and self.current_side(reverse, query, cells) == INSIDE
        )

    def require_resolved_loaded_pair(self, node: int, direction: int, why: str) -> None:
        """Reject unresolved loaded-pair geometry; unloaded nodes pass."""
        if self.loaded(node):
            raise RuntimeError(
                "nodal contact: the loaded pair of "
                f"{'bullet' if direction == 0 else 'plate'} slave node {int(node):d} has "
                f"an unresolved query ({why}) -- the reference candidate refuses an "
                "uncertified loaded gap"
            )

    def rejection_snapshot(
        self,
        node: int,
        *,
        reverse: bool = False,
        tracker: npt.NDArray[np.int32] | None = None,
        selected_face: int | None = None,
    ) -> tuple[Any, ...]:
        """Capture the fields checked after rejection; change no history.

        Forward selection may seed a new search hint after this capture, so
        selected_face is its permitted tracker value. Reverse retains its
        existing tracker. The forward array is the caller's captured view.
        """
        state, engage = self.state, self.state.engage
        if reverse:
            tracked = state.rev_last_face.get(node)
        elif tracker is None:
            raise ValueError("forward rejection requires the tracker")
        elif node >= tracker.shape[0]:
            tracked = -1
        elif selected_face is None:
            raise ValueError("forward rejection requires the selected face")
        else:
            tracked = int(selected_face)
        return (
            int(node),
            id(state.normal_force_prev.get(int(node))),
            engage["face"].get(node),
            (engage["last_active"].get(node), engage["last_active_t"].get(node)),
            tuple(sorted(history_keys_for_node(state.slip_history, node))),
            tracked,
            id(state.gap_prev.get(int(node))),
        )

    def count_changed_rejections(
        self,
        snapshots: list[Any],
        *,
        reverse: bool = False,
        tracker: npt.NDArray[np.int32] | None = None,
    ) -> int:
        """Count changed captured fields, retaining ordered short-circuits.

        Compared observables are timestamps, face/tracker values, force and
        observation identities, and slip keys. Duplicate snapshots keep
        their separate counts.
        """
        state, engage = self.state, self.state.engage
        if snapshots and not reverse and tracker is None:
            raise ValueError("forward rejection comparison requires the tracker")
        changed = 0
        for node, force_id, face, active, keys, tracked, observation_id in snapshots:
            if (
                (engage["last_active"].get(node), engage["last_active_t"].get(node)) != active
                or id(state.normal_force_prev.get(node)) != force_id
                or engage["face"].get(node) != face
                or tuple(sorted(history_keys_for_node(state.slip_history, node))) != keys
                or (
                    state.rev_last_face.get(node)
                    if reverse
                    else (
                        int(tracker[node])
                        if tracker is not None and node < tracker.shape[0]
                        else -1
                    )
                )
                != tracked
                or id(state.gap_prev.get(int(node))) != observation_id
            ):
                changed += 1
        return changed

    def birth_has_no_support(
        self, node: int, *, reverse: bool, engage: "dict[str, HistoryMap[int]]"
    ) -> bool:
        """Reject a new episode without nodal support; keep live custody.

        engage is the caller's captured history map. Support is checked
        before grace, closure and frozen-stiffness history, in both owning
        directions.
        """
        if node in self.retained[0 if reverse else 1]:
            stiffness = self.layer.plate_K if reverse else self.layer.bullet_K
        else:
            stiffness = self.layer.node_Dmax
        if stiffness is None:
            raise ValueError("nodal contact requires the selected support stiffness")
        return not float(stiffness[node]) > 0.0 and (
            not in_grace(
                self.step,
                engage["last_active"].get(node),
                self.time,
                engage["last_active_t"].get(node),
                self.grace_time,
            )
            or node in engage["closed_at"]
            or node not in engage["Kn"]
        )

    def require_reverse_boundary(
        self,
        nodes: Sequence[int] | npt.NDArray[np.int64],
        node_activity: npt.NDArray[np.float64] | None,
        activity_threshold: float,
    ) -> None:
        """Check loaded live slaves when every master face is excluded.

        Build current retained-material membership on demand, including
        validity-masked cells. No faces alone proves neither separation
        nor deletion.
        """
        from imppy.contact.membership import INSIDE as _M_INSIDE
        from imppy.contact.membership import OUTSIDE as _M_OUTSIDE

        cells = (
            live_master_cells(
                self.coordinates, self.topo.reverse_cells, self.activity, self.setup.ref_coords
            )
            if self.topo.reverse_cells is not None
            else None
        )
        for node in nodes:
            node = int(node)
            if not self.loaded(node):
                continue
            if (
                node_activity is not None
                and node < len(node_activity)
                and node_activity[node] < activity_threshold
            ):
                continue  # the slave's own material deleted
            code = None if cells is None else cells.classify(self.coordinates[node], count=False)
            if code != _M_OUTSIDE:
                self.require_resolved_loaded_pair(
                    node,
                    1,
                    "no boundary lane: every master face is excluded while the master body "
                    "retains material (side membership %s)"
                    % (
                        "unavailable"
                        if code is None
                        else "INSIDE"
                        if code == _M_INSIDE
                        else "INDETERMINATE"
                    ),
                )

    def birth_stiffness(
        self,
        node: int,
        reverse: bool,
        face: int,
        normal: npt.NDArray[np.float64],
        vertices: list[int | np.int64],
    ) -> float:
        engage = self.state.engage
        birth = (
            not in_grace(
                self.step,
                engage["last_active"].get(node),
                self.time,
                engage["last_active_t"].get(node),
                self.grace_time,
            )
            or node in engage["closed_at"]
            or node not in engage["Kn"]
        )
        if not birth:
            return float(engage["Kn"][node])
        table, retained = (
            (self.tables[0], self.retained[0]) if reverse else (self.tables[1], self.retained[1])
        )
        owners = self.topo.owner_el_bullet[0] if reverse else self.topo.owner_el_plate[0]
        scale = None
        if node not in retained:
            if self.layer.elements is None or self.layer.node_D is None:
                raise ValueError("nodal stiffness requires volume element support")
            scale = nodal_contact_scale(
                self.layer.elements,
                self.layer.node_D,
                self.activity,
                node,
                normal,
                _first_face_loop(table, node),
                vertices,
                int(owners[face]),
                self.coordinates,
                self.setup.ref_coords,
            )
        return nodal_pair_stiffness(self.cfg, self.setup, self.layer, reverse, node, face, scale)


@dataclass(frozen=True, slots=True)
class ForwardSelectionBatch:
    selected: dict
    global_paths: int = 0
    scalar: int = 0
    batched: int = 0
    ambiguous: int = 0
    violations: int = 0


@dataclass(frozen=True, slots=True)
class ForwardCandidate:
    selected: tuple
    grace: bool
    full_nearest: bool


@dataclass(frozen=True, slots=True)
class ForwardSelectionStage:
    """Complete an endpoint's tracked choices, no physical history writes.

    Geometry and CSR tables are borrowed for this call only. Eligibility
    retries have their own fresh distance/incumbent buffers. The optional
    witness belongs to search observations, not engagement or slip custody.
    """

    coordinates: np.ndarray
    centers: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    eroded: np.ndarray
    faces: list[list[int]]
    static: dict
    features: "FeatureEvidence"
    kernels: "ContactKernels"
    dip_factor: float
    h_contact: float

    def complete(
        self,
        tracked: "ForwardTrackedSelection",
        *,
        witness: dict[Any, Any] | None = None,
        candidate_pool: "CandidatePool | None" = None,
    ) -> "ForwardSelectionBatch":
        selected = dict(tracked.selected)
        scalar = batched = ambiguous = violations = 0
        if not tracked.nodes:
            return ForwardSelectionBatch(selected)
        thresholds = forward_search_radius(self.edges, self.dip_factor, self.h_contact)
        not_eroded = ~self.eroded
        fallback = [
            node for node in tracked.nodes if selected.get(node, _NO_FORWARD_SELECTION)[0] < 0
        ]
        if witness is not None:
            for node in fallback:
                witness.setdefault(int(node), [0, 0, 0, 0, 0, 0])[5] = 1
        if not fallback:
            return ForwardSelectionBatch(selected)
        empty = np.empty(0, dtype=np.int64)
        nodes, offsets, candidates = self.kernels.screen_forward_candidates(
            np.asarray(fallback, dtype=np.int64),
            self.coordinates,
            self.centers,
            self.normals,
            thresholds,
            not_eroded,
            empty if candidate_pool is None else candidate_pool.offsets,
            empty if candidate_pool is None else candidate_pool.faces,
        )
        if len(nodes):
            distances = np.full(candidates.size, np.nan)
            uncertainty = np.zeros(candidates.size)
            points, corner_offsets = _forward_face_points(self.static, self.coordinates, candidates)
            normals = self.normals[candidates]
            output = self.kernels.select_hybrid_batched(
                points,
                corner_offsets,
                normals,
                np.asarray(offsets, dtype=np.int64),
                candidates,
                distances,
                uncertainty,
                None,
                np.full(len(nodes), -1, dtype=np.int64),
                0.0,
                self.coordinates[np.asarray(nodes, dtype=np.int64)],
                np.zeros((len(nodes), 2)),
                np.zeros(len(nodes), dtype=bool),
            )
            counts = output[10]
            for row, node in enumerate(nodes):
                scalar += int(counts[row, 0])
                batched += int(counts[row, 1])
                ambiguous += int(counts[row, 2])
                violations += int(counts[row, 4])
                result = _forward_result(
                    self.faces, output, row, candidates[offsets[row] : offsets[row + 1]]
                )
                if self.features is not None:
                    lo, hi = offsets[row : row + 2]
                    choices = candidates[lo:hi]
                    enabled = None
                    projections: dict[tuple[int, ...], tuple[float, ...]] = {}
                    rejected = 0
                    while result is not None and not self.features.eligible(
                        result[0],
                        result[2],
                        result[3],
                        self.coordinates[node],
                        result[1],
                        kernels=self.kernels,
                        projections=projections,
                    ):
                        if enabled is None:
                            enabled = np.ones(len(choices), dtype=bool)
                            start, end = corner_offsets[lo], corner_offsets[hi]
                            retry_points = points[start:end]
                            retry_offsets = corner_offsets[lo : hi + 1] - start
                            retry_normals = normals[lo:hi]
                            query_offsets = np.array([0, len(choices)], np.int64)
                            retry_distances = np.full(len(choices), np.nan)
                            retry_uncertainty = np.zeros(len(choices))
                        enabled[choices == result[0]] = False
                        rejected += 1
                        if not enabled.any():
                            result = None
                            break
                        retry = self.kernels.select_hybrid_batched(
                            retry_points,
                            retry_offsets,
                            retry_normals,
                            query_offsets,
                            choices,
                            retry_distances,
                            retry_uncertainty,
                            None,
                            np.array([-1], np.int64),
                            0.0,
                            self.coordinates[[node]],
                            np.zeros((1, 2)),
                            np.zeros(1, bool),
                            enabled=enabled,
                        )
                        retry_counts = retry[10][0]
                        scalar += int(retry_counts[0])
                        batched += int(retry_counts[1])
                        ambiguous += int(retry_counts[2])
                        violations += int(retry_counts[4])
                        result = _forward_result(self.faces, retry, 0, choices)
                    if witness is not None:
                        witness[int(node)][4] = rejected
                reset = bool(selected.get(node, _NO_FORWARD_SELECTION)[-1])
                selected[node] = (
                    ((*_NO_FORWARD_SELECTION[:-1], reset)) if result is None else (*result, reset)
                )
        return ForwardSelectionBatch(
            selected, len(fallback), scalar, batched, ambiguous, violations
        )

    def resolve(
        self,
        node: int,
        selected: tuple[Any, ...],
        *,
        pair_eligibility: "ContactPairEligibility",
        carries_force: bool,
        radius: float,
    ) -> "ForwardCandidate":
        """Certify forward choice, exact-tie custody; no history writes."""
        engage = pair_eligibility.state.engage
        grace = carries_force and in_grace(
            pair_eligibility.step,
            engage["last_active"].get(node),
            pair_eligibility.time,
            engage["last_active_t"].get(node),
            pair_eligibility.grace_time,
        )
        if grace:
            selected = nodal_forward_custody(
                node,
                selected,
                engage["face"].get(node),
                self.coordinates,
                self.faces,
                self.normals,
                self.eroded,
                self.features,
                kernels=self.kernels,
            )
        face, d2, vertices, weights, normal, gap, dip, xieta, reset = selected
        if face >= 0 and not nodal_certified(
            float(d2),
            self.coordinates[node],
            self.coordinates[np.asarray(vertices, dtype=np.int64)],
            radius,
        ):
            face = -1
        full_nearest = False
        if (
            face < 0
            and grace
            and pair_eligibility.loaded(node)
            and node not in engage["closed_at"]
            and np.isfinite(self.h_contact)
            and self.h_contact > 0.0
            and np.isfinite(engage["Kn"].get(node, 0.0))
            and engage["Kn"].get(node, 0.0) > 0.0
        ):
            complete = nodal_forward_complete(
                node,
                self.coordinates,
                self.faces,
                self.normals,
                self.eroded,
                self.features,
                kernels=self.kernels,
            )
            if complete is not None:
                selected = nodal_forward_custody(
                    node,
                    (*complete, reset),
                    engage["face"].get(node),
                    self.coordinates,
                    self.faces,
                    self.normals,
                    self.eroded,
                    self.features,
                    kernels=self.kernels,
                )
                face, d2, vertices, weights, normal, gap, dip, xieta, reset = selected
                full_nearest = True
        return ForwardCandidate(
            (face, d2, vertices, weights, normal, gap, dip, xieta, reset), grace, full_nearest
        )


# Pure face/custody helpers are kept beside the stage that consumes them.


def _forward_face_points(
    static: dict[str, npt.NDArray[np.int64]],
    cur_coords: npt.NDArray[np.float64],
    _C: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Ordered candidate vertices as flat coordinates and CSR offsets."""
    _vflat, _voff = static["fwd_vert_flat"], static["fwd_vert_off"]
    _st = _voff[_C]
    _ln_ = _voff[_C + 1] - _st
    _tot = int(_ln_.sum())
    _idx = np.repeat(_st - (np.cumsum(_ln_) - _ln_), _ln_) + np.arange(_tot, dtype=np.int64)
    return cur_coords[_vflat[_idx]], np.concatenate(
        [np.zeros(1, dtype=np.int64), np.cumsum(_ln_)]
    ).astype(np.int64)


def _forward_result(
    master_el_verts_ord: list[list[int]],
    _out: tuple[npt.NDArray[Any], ...],
    _k: int,
    _cands_k: Sequence[int] | npt.NDArray[np.integer[Any]],
) -> (
    tuple[
        int,
        float,
        list[int],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        float,
        float,
        tuple[float, float] | None,
    ]
    | None
):
    (_bp, _bd, _wf, _wo, _nu, _gp, _dp, _xe, _hx, _hr, _stk) = _out
    _pos = int(_bp[_k])
    if _pos < 0 or not bool(_hr[_k]):
        return None
    _fi = int(_cands_k[_pos])
    _xieta = (float(_xe[_k, 0]), float(_xe[_k, 1])) if bool(_hx[_k]) else None
    return (
        _fi,
        float(_bd[_k]),
        list(master_el_verts_ord[_fi]),
        np.array(_wf[int(_wo[_k]) : int(_wo[_k + 1])], dtype=float),
        np.array(_nu[_k], dtype=float),
        float(_gp[_k]),
        float(_dp[_k]),
        _xieta,
    )


def _first_face_loop(table: "ShareTable", node: int) -> list[int]:
    """Return the oriented loop of the node's FIRST share-table face."""
    if table.node_ptr is None or table.node_entries is None or table.loop_ptr is None:
        raise ValueError("nodal stiffness requires oriented face loops and node entries")
    lo, hi = int(table.node_ptr[node]), int(table.node_ptr[node + 1])
    if lo == hi:
        raise RuntimeError(
            f"nodal contact: slave node {int(node)} has no surface face for its contact frame"
        )
    face = int(table.faces[int(table.node_entries[lo])])
    return [int(v) for v in table.verts[int(table.loop_ptr[face]) : int(table.loop_ptr[face + 1])]]


def nodal_certified(
    d2: float, x: npt.NDArray[np.float64], pts: npt.NDArray[np.float64], R0: float
) -> np.bool_:
    """Return whether a forward winner's d2 is certified the NEAREST.

    The screen keeps every live face with a point within
    thr_f - me_f >= R0 = sqrt(2) h_contact of x (its tangential distance
    from the centroid <= the distance + me_f, forward_search_radius); the
    allowance -- rim_test's / the eligibility's 256 eps ((d2 + sqrt(d2)
    rho) + eps rho^2), rho the largest coordinate magnitude of x and the
    winner's face -- dominates the screen's and the box query's rounding
    (O(eps rho)) and the closest-point distance's own. cpp/execution.hpp
    nodal_certified the same, operation for operation.
    """
    eps = np.finfo(float).eps
    radius = max(float(np.abs(x).max()), float(np.abs(pts).max()))
    allowance = 256.0 * eps * ((d2 + math.sqrt(d2) * radius) + eps * radius * radius)
    return d2 <= R0 * R0 - allowance


def nodal_forward_custody(
    node: int,
    selected: tuple[Any, ...],
    previous: int,
    coords: npt.NDArray[np.float64],
    faces: list[list[int]],
    normals: npt.NDArray[np.float64],
    eroded: npt.NDArray[np.bool_],
    features: "FeatureEvidence",
    *,
    kernels: "ContactKernels",
) -> tuple[Any, ...]:
    """Keep the live episode's face only at a genuine equal-distance tie.

    Never a farther face.
    """
    face, d2 = selected[0], selected[1]
    if (
        face < 0
        or previous is None
        or previous == face
        or not 0 <= previous < len(faces)
        or eroded[previous]
    ):
        return selected
    loop = faces[previous]
    old_vertices, old_weights, normal, point, gap, dip, old_d2, xieta = kernels.face_closest_eval(
        loop, coords[list(loop)], normals[previous], coords[node], assume_ordered=True
    )
    if (
        point is None
        or old_d2 != d2
        or (
            features is not None
            and not features.eligible(
                previous, old_vertices, old_weights, coords[node], old_d2, kernels=kernels
            )
        )
    ):
        return selected
    return previous, d2, old_vertices, old_weights, normal, gap, dip, xieta, selected[-1]


def nodal_forward_complete(
    node: int,
    coords: npt.NDArray[np.float64],
    faces: list[list[int]],
    normals: npt.NDArray[np.float64],
    eroded: npt.NDArray[np.bool_],
    features: "FeatureEvidence | None",
    *,
    kernels: "ContactKernels",
) -> tuple[Any, ...] | None:
    """Search the whole eligible boundary for an unresolved loaded spring.

    Visit every live face without incumbent hints or approximate lane
    pruning. Every competing projection must retain its existing
    closest-point certificate.
    """
    candidates = np.flatnonzero(~eroded).astype(np.int64)
    if not len(candidates):
        return None
    projections: dict[tuple[int, ...], tuple[float, ...]] = {}
    winner = None
    pending: tuple[float, Exception] | None = None

    def unresolved(vertices: list[int], weights: npt.NDArray[np.float64], error: Exception) -> None:
        nonlocal pending
        lower = feature_distance_lower(
            coords[np.asarray(vertices, dtype=np.int64)], coords[node], weights
        )
        if pending is None or lower < pending[0]:
            pending = lower, error

    for face in candidates:
        before = (_cg._CP_STATS["unverified"], _cg._CP_STATS["cert_fail"])
        vertices, weights, normal, point, gap, dip, d2, xieta = kernels.face_closest_eval(
            faces[face],
            coords[np.asarray(faces[face], dtype=np.int64)],
            normals[face],
            coords[node],
            assume_ordered=True,
            d2_hint=None,
        )
        valid = point is not None and np.isfinite(d2)
        if not valid or before != (_cg._CP_STATS["unverified"], _cg._CP_STATS["cert_fail"]):
            raise RuntimeError(
                "nodal contact: complete nearest search has an uncertified face projection"
            )
        eligible = valid
        if valid and features is not None:
            if winner is not None and d2 > winner[1]:
                # A rounded larger distance alone does not separate an
                # undefined feature in the certificate's uncertainty band.
                # Check the visited payload without extra incident solves.
                if shared_feature(weights):
                    try:
                        features.check_normal(face, vertices, weights)
                    except ContactFeatureGeometryUnresolved as error:
                        try:
                            eligible = features.eligible(
                                face,
                                vertices,
                                weights,
                                coords[node],
                                d2,
                                kernels=kernels,
                                projections=projections,
                            )
                        except ContactFeatureGeometryUnresolved:
                            eligible = True
                        if eligible:
                            unresolved(vertices, weights, error)
                eligible = False
            else:
                try:
                    eligible = features.eligible(
                        face,
                        vertices,
                        weights,
                        coords[node],
                        d2,
                        kernels=kernels,
                        projections=projections,
                    )
                except ContactFeatureGeometryUnresolved as error:
                    unresolved(vertices, weights, error)
                    eligible = False
        if before != (_cg._CP_STATS["unverified"], _cg._CP_STATS["cert_fail"]):
            raise RuntimeError(
                "nodal contact: complete nearest search has an uncertified face projection"
            )
        if eligible and (winner is None or d2 < winner[1]):
            winner = (
                int(face),
                float(d2),
                vertices,
                weights,
                normal,
                float(gap),
                float(dip),
                xieta,
            )
    if pending is not None:
        upper = (
            math.inf
            if winner is None
            else feature_distance_upper(
                winner[1], coords[np.asarray(winner[2], dtype=np.int64)], coords[node], winner[3]
            )
        )
        if not pending[0] > upper:
            raise pending[1]
    return winner
