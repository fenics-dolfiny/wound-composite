"""Prepared contact pairs and the reference batched normal/friction law.

Directional preparation orders selection, admission observations and
episode updates. These records carry resolved inputs; contact.state owns
persistent history storage. Batch outputs are copied per pair before
entering persistent histories: a single old spring must never retain an
entire transient batch allocation.
"""

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.contact.accounting import _evidence_max
from imppy.contact.geometry import (
    _newell_area_norm,
    _polygon_normal_newell_checked,
    material_residual,
)
from imppy.contact.record import ResidueRow, admission_row, commit_pair_record, residue_row
from imppy.contact.state import (
    OnsetObservation,
    _partition_weights,
    cap_potential_density,
    deep_policy,
    engage_update,
    history_keys_for_node,
    in_grace,
    onset_history_usable,
    onset_tau,
    pair_energy_update,
    slip_transport,
    tangential_energy_update,
)

if TYPE_CHECKING:
    from typing import Literal, Protocol

    from imppy.config import Config
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.membership import MasterCells
    from imppy.contact.record import ForwardPreparationRecord
    from imppy.contact.selection import ContactPairEligibility, ForwardSelectionStage
    from imppy.contact.state import ContactState, ContactStepAccum, HistoryMap
    from imppy.contact.surface import ElementBlocks
    from imppy.contact.tangent import ContactGeometry, ContactStepBounds

    class _ReverseSearchIndex(Protocol):
        def __getitem__(self, key: Literal["b_neighbors"], /) -> list[set[int]]: ...


@dataclass(frozen=True, slots=True)
class PreparedContactPoint:
    """An admitted pair with frozen episode stiffness and endpoint history.

    ``normal_stiffness`` is frozen K_n [N/m], distinct from the reference
    tributary area A_s [m^2] in the surface tables.
    ``normal_damping_coefficient`` is c_n [N s/m]. The packed law receives
    kn=1, cn=c_n/K_n [s] and kt=K_t/K_n; its column order is unchanged.
    ``observation`` retains the previous signed gap used to resolve
    ``onset_tau``; ``raw_penetration`` supplies its unoffset current
    operand. ``relative`` carries the stable query-minus-material stencil
    from selection through response. Leaving it unset retains direct-call
    reconstruction.
    """

    node: int
    face: int
    vertices: list[int | np.int64]
    weights: npt.NDArray[np.float64]
    normal: np.ndarray
    position: np.ndarray
    closest: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    penetration: float
    raw_penetration: float
    normal_stiffness: float  # frozen nodal K_n [N/m]
    new: bool
    onset_tau: float
    old_gap: float
    previous_face: int | None
    previous_tracker: int
    xieta: tuple[float, ...] | None
    slip0: np.ndarray
    normal0: npt.NDArray[np.float64] | None
    previous_cap: bool
    observation: OnsetObservation | None = None
    reset_debug: bool = False
    face_normal: npt.NDArray[np.float64] | None = None
    dip: float = 0.0
    distance2: float = 0.0
    frame: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]] | None = None
    record: list[float] | None = (
        None  # a face-change admission's record row (pre-law fields), else None
    )
    # (nodal penalty reference) the pair's normal damping coefficient c_n
    # [N s/m], else None
    normal_damping_coefficient: float | None = None
    history: "FrictionIncrementData | None" = (
        None  # transient finite-increment derivative authority; never persistent spring state
    )
    removal_event: bool = False  # execution-owned zero-X material transfer
    relative: npt.NDArray[np.float64] | None = (
        None  # current query-minus-material stencil; direct callers may leave it to the response
    )

    def material_basis(self) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        """Return the retained friction anchors and frame."""
        if self.frame is None:
            raise ValueError("contact friction requires an oriented material frame")
        return self.frame


@dataclass(slots=True)
class FrictionIncrementData:
    """Transient friction kinematics for a completed-increment comparison.

    Persistent slip and spring histories belong to ContactState.
    """

    previous_frame: npt.NDArray[np.float64] | None = None
    anchors: npt.NDArray[np.int64] | None = (
        None  # only a differing original history ordering needs its own copy
    )
    old_weights: npt.NDArray[np.float64] | None = (
        None  # aligned accepted weights, only for the same-facet trapezoid
    )
    current_displacement: npt.NDArray[np.float64] | None = (
        None  # original current-weight corotated drive before averaging
    )


@dataclass(slots=True)
class PreparationStats:
    """Evaluation-local preparation counts; no history writes."""

    engage: "dict[str, HistoryMap[int]]"
    cfg: "Config"
    h_contact: float
    candidate_invalid: int = 0
    opposite_candidate_invalid: int = 0
    opposite_deep: int = 0
    opposite_overlaps: int = 0
    opposite_max: float = 0.0
    deep_tracked: int = 0
    deep_tracked_max: float = 0.0
    deep_skipped: int = 0
    deep_skip_max: float = 0.0
    onset_hist: int = 0
    onset_nohist: int = 0
    onset_tau_sum: float = 0.0
    offset_max: float = 0.0
    penetration_warnings: int = 0
    no_support: list = field(default_factory=lambda: [0, 0])
    reverse_eroded: int = 0
    reverse_rejected: int = 0
    reverse_rejected_by: dict = field(default_factory=lambda: {"grazing": 0, "cone": 0, "deep": 0})

    def observe(self, point: "PreparedContactPoint", has_onset_history: bool | None) -> None:
        """Count one prepared point in forward/reverse execution order."""
        if has_onset_history is not None:
            if has_onset_history:
                self.onset_hist += 1
                self.onset_tau_sum += point.onset_tau
            else:
                self.onset_nohist += 1
        self.offset_max = _evidence_max(self.offset_max, float(self.engage["g0"][point.node]))
        if point.raw_penetration > self.cfg.contact.pen_target_fraction * self.h_contact:
            self.penetration_warnings += 1


def prepare_forward_pair(
    pair_eligibility: "ContactPairEligibility",
    geometry: "ContactGeometry",
    *,
    node: int,
    selection: tuple[Any, ...],
    position: npt.NDArray[np.float64],
    closest: npt.NDArray[np.float64],
    material_relative: npt.NDArray[np.float64],
    normal: npt.NDArray[np.float64],
    raw_penetration: float,
    previous_observation: OnsetObservation | None,
    tracker: npt.NDArray[np.int32],
    tracker_xieta: npt.NDArray[np.float64],
    acc: "ContactStepAccum",
    record: bool,
    old_weights_allowed: bool,
    removal_event: bool = False,
    endpoint_work: Callable[..., Any] | None = None,
) -> "tuple[PreparedContactPoint, bool | None]":
    """Prepare one admitted forward pair, keeping its history-update order.

    The final selection tuple is (face, distance2, vertices, weights,
    face_normal, signed_gap, dip, xieta, reset). Selection and support
    rejection are complete. ``material_relative`` is the stable
    material-minus-query stencil. Tracker arrays and the previous
    observation are the caller's already captured views. Return the
    prepared point and its onset-history flag; None means no onset. Episode
    state is updated here; force/work commit remains separate.
    """
    from imppy.contact.setup import nodal_damping_time

    face, distance2, vertices, weights, face_normal, signed_gap, dip, xieta, reset = selection
    cfg, state, layer = pair_eligibility.cfg, pair_eligibility.state, pair_eligibility.layer
    step, time, grace_time = (
        pair_eligibility.step,
        pair_eligibility.time,
        pair_eligibility.grace_time,
    )
    coordinates, increment = geometry.coordinates, geometry.increment
    previous_coordinates, kernels = geometry.previous_coordinates, geometry.kernels
    engage = state.engage

    regular = geometry.regular_geometry(node, vertices, weights, xieta, face_normal)
    if regular is not None:
        normal, raw_penetration = regular
    geometry.prepare_chart(
        node,
        vertices,
        weights,
        xieta,
        damped=cfg.contact.damping_ratio > 0.0
        and nodal_damping_time(cfg, layer, False, node) > 0.0,
    )
    stiffness = pair_eligibility.birth_stiffness(node, False, face, normal, vertices)
    previous_tracker = int(tracker[node]) if node < tracker.shape[0] else -1
    previous_tracker = transfer_pair_history(
        state,
        node,
        previous_tracker,
        face,
        acc,
        increment,
        kernels,
        removal_event=removal_event,
        endpoint_work=endpoint_work,
    )

    state.gap_prev[int(node)] = OnsetObservation(
        int(step),
        float(np.copysign(np.sqrt(max(float(distance2), 0.0)), signed_gap)),
        int(face),
        np.asarray(weights, dtype=float).copy(),
        np.asarray(vertices, dtype=np.int64).copy(),
    )
    if node < tracker.shape[0]:
        tracker[node] = face
    if xieta is not None and node < tracker_xieta.shape[0]:
        tracker_xieta[node, 0] = float(xieta[0])
        tracker_xieta[node, 1] = float(xieta[1])

    previous_relative = (
        None
        if previous_coordinates is None
        else -material_residual(
            previous_coordinates[np.asarray(vertices, dtype=np.int64)],
            weights,
            previous_coordinates[node],
        )
    )
    velocity, displacement = pair_relative_fields(
        node,
        vertices,
        weights,
        geometry.velocity,
        increment,
        geometry.stride,
        relative=-material_relative,
        previous_relative=previous_relative,
    )
    truly_new = not in_grace(
        step, engage["last_active"].get(node), time, engage["last_active_t"].get(node), grace_time
    )
    onset = truly_new or node in engage["closed_at"]
    previous_face = engage["face"].get(node)
    record_admission = record and (onset or previous_face is None or previous_face != int(face))
    swept = (
        objective_swept(
            normal,
            vertices,
            coordinates,
            increment,
            -material_relative,
            displacement,
            previous_coordinates=previous_coordinates,
            previous_relative=previous_relative,
        )
        if onset or record_admission
        else 0.0
    )
    raw_approach = float(-np.dot(normal, displacement)) if record_admission else float("nan")
    if truly_new:
        state.normal_force_prev.pop(int(node), None)
        release_node_slip(
            state,
            node,
            acc,
            increment,
            kernels,
            removal_event=removal_event,
            endpoint_work=endpoint_work,
        )
    closed_at = engage["closed_at"].pop(node, None)
    if closed_at is not None and not truly_new:
        acc.regrace_n += 1
        acc.regrace_Et += float(closed_at[1])
    old_weights = None
    old_frame = state.slip_frame.get((node, face))
    if (
        cfg.scenario.mu_fric > 0.0
        and geometry.kt > 0.0
        and not onset
        and not reset
        and previous_tracker == face
        and previous_face == face
        and old_weights_allowed
        and old_frame is not None
        and set(old_frame[0]) == set(vertices)
    ):
        old_weights = aligned_history_weights(
            vertices, engage["verts"].get(node, ()), engage["w"].get(node)
        )
    # A new spring starts at zero compression. Any expired energy is
    # released separately by engage_update.
    old_gap = 0.0 if onset else float(engage["g"].get(node, 0.0))
    tau, has_onset_history = 0.0, None
    if onset:
        tau, has_onset_history = onset_tau(
            onset_history_usable(
                previous_observation,
                step,
                int(face),
                coordinates,
                material_relative,
                pair_eligibility.setup.h_contact,
                query=position,
            ),
            raw_penetration,
        )
    if cfg.scenario.mu_fric > 0.0 and tau >= 1.0:
        raise ValueError("friction onset fraction cannot resolve a positive contact interval")
    old_approach = old_raw_approach = float("nan")
    frame_bound = 0.0
    old_offset = engage["g0"].get(node) if record_admission else None
    penetration = engage_update(
        engage,
        node,
        raw_penetration,
        int(face),
        step,
        time,
        acc=acc,
        grace_time=grace_time,
        weights=weights,
        verts=vertices,
        swept=swept,
        crossing=onset,
        nodal=lambda: stiffness,
        removal_event=removal_event,
    )
    row = None
    if record_admission:
        row = admission_row(
            step=step,
            node=node,
            reverse=False,
            born=truly_new,
            onset=onset,
            face=face,
            previous_face=previous_face,
            closed_at=closed_at,
            vertices=vertices,
            raw_penetration=raw_penetration,
            swept=swept,
            raw_approach=raw_approach,
            old_approach=old_approach,
            old_raw_approach=old_raw_approach,
            old_gap=old_gap,
            penetration=penetration,
            old_offset=old_offset,
            offset=engage["g0"][node],
            normal=normal,
            frame_bound=frame_bound,
        )
    normal_stiffness = float(engage["Kn"][node])
    normal_damping_coefficient = nodal_damping_time(cfg, layer, False, node) * normal_stiffness
    key = (node, face)
    history = FrictionIncrementData() if cfg.scenario.mu_fric > 0.0 and geometry.kt > 0.0 else None
    displacement, slip, previous_normal, frame = objective_pair_kinematics(
        vertices,
        coordinates,
        increment,
        -material_relative,
        displacement,
        state.slip_history.get(key, np.zeros(3)).copy(),
        state.slip_normal.get(key),
        state.slip_frame.get(key),
        history=history,
        old_weights=old_weights if history is not None else None,
        weights=weights,
        previous_coordinates=previous_coordinates,
        previous_relative=previous_relative,
    )
    point = PreparedContactPoint(
        node=node,
        face=face,
        vertices=vertices,
        weights=weights,
        normal=normal,
        position=position,
        closest=closest,
        displacement=displacement,
        velocity=velocity,
        penetration=penetration,
        raw_penetration=raw_penetration,
        normal_stiffness=normal_stiffness,
        new=onset,
        onset_tau=tau,
        old_gap=old_gap,
        previous_face=previous_face,
        previous_tracker=previous_tracker,
        xieta=xieta,
        slip0=slip,
        normal0=previous_normal,
        frame=frame,
        previous_cap=engage["cap"].get(node, False),
        observation=previous_observation,
        reset_debug=reset,
        face_normal=face_normal,
        dip=dip,
        distance2=distance2,
        record=row,
        normal_damping_coefficient=normal_damping_coefficient,
        history=history,
        removal_event=removal_event,
        relative=-material_relative,
    )
    return point, has_onset_history


def _previous_face_geometry(
    kernels: "ContactKernels",
    coordinates: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64] | None,
    vertices: Sequence[int | np.int64] | npt.NDArray[np.int64] | None,
    query: npt.NDArray[np.float64] | None,
) -> tuple[
    npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None
]:
    """Return the advected point, checked normal and optional local offset.

    A collapsed face may still have a reportable point. Its missing normal
    cannot establish continuity, even when the new face is a neighbour.
    """
    if weights is None or vertices is None:
        return None, None, None
    point = kernels.pair_material_point(weights, vertices, coordinates)
    if point is None:
        return None, None, None
    points = coordinates[np.asarray(vertices, dtype=np.int64)]
    normal = _polygon_normal_newell_checked(points)
    relative = material_residual(points, weights, query) if query is not None else None
    return point, normal, relative


def prepare_forward_nodes(
    pair_eligibility: "ContactPairEligibility",
    geometry: "ContactGeometry",
    selection: "ForwardSelectionStage | None",
    nodes: list[int],
    choices: Mapping[Any, tuple[Any, ...]],
    *,
    stats: "PreparationStats",
    acc: "ContactStepAccum",
    carries_force: bool,
    radius: float,
    measure: npt.NDArray[np.float64],
    history_views: "tuple[npt.NDArray[np.int32], npt.NDArray[np.float64], HistoryMap[int]]",
    recording: "ForwardPreparationRecord",
    outside: set[int],
    rejected_nodes: list[Any],
    rim_counts: dict[str, list[float]],
    old_weights_allowed: bool,
    removal_event: bool = False,
    endpoint_work: Callable[..., Any] | None = None,
) -> "tuple[list[PreparedContactPoint], list[int] | None]":
    """Prepare forward queries in order, retaining rejection side effects.

    Selection stays read-only. This stage owns observations, permitted
    tracker hints and admitted episode preparation; force/work commit
    follows elsewhere. History views are the caller's captured tracker
    arrays and observation map. Recording buffers are borrowed. Shared
    stats also receive the reverse pass. Return prepared points and the
    optional selection census, in query order.
    """
    from imppy.contact.features import rim_test
    from imppy.contact.membership import INSIDE as _M_INSIDE
    from imppy.contact.membership import OUTSIDE as _M_OUTSIDE
    from imppy.contact.membership import selected_patch_contains_exact
    from imppy.contact.record import (
        complete_forward_selection,
        emit_forward_selection,
        forward_selection_row,
    )
    from imppy.contact.search import _NO_FORWARD_SELECTION, admission_reason

    coordinates, kernels = geometry.coordinates, geometry.kernels
    engage, h_contact = stats.engage, stats.h_contact
    neighbors = pair_eligibility.topo.master_neighbors[0]
    tracker, tracker_xieta, observations = history_views
    step, time, grace_time = (
        pair_eligibility.step,
        pair_eligibility.time,
        pair_eligibility.grace_time,
    )
    features = selection.features if selection is not None else None
    rows, counts, witness = recording.rows, recording.counts, recording.witness
    captured, reject = recording.captured, recording.reject
    _NAN = float("nan")
    prepared = []
    selection_rows = rows.get("fselect") if rows is not None and witness is not None else None
    census = [0] * 8 if witness is not None else None  # queries and each bit's count
    row = None
    for s_node in nodes:  # activity/envelope filtering already ran in the prepass
        if s_node in outside:
            continue
        if row is not None:  # the previous query left the loop early: publish its unfinished row
            emit_forward_selection(row, census, rows=selection_rows, captured=captured)
            row = None
        xs = coordinates[s_node]
        if selection is None:
            raise RuntimeError("forward contact query requires a selection stage")
        _candidate = selection.resolve(
            s_node,
            choices.get(s_node, _NO_FORWARD_SELECTION),
            pair_eligibility=pair_eligibility,
            carries_force=carries_force,
            radius=radius,
        )
        _fw_grace, _full_nearest_f = _candidate.grace, _candidate.full_nearest
        (
            best_mel_idx,
            best_d2,
            best_verts,
            best_w,
            best_nc,
            best_gap,
            best_dip,
            best_xieta,
            _reset_dbg,
        ) = _candidate.selected
        if witness is not None:
            row = forward_selection_row(
                s_node,
                witness.get(int(s_node)),
                best_mel_idx,
                best_verts,
                best_w,
                best_d2,
                _fw_grace,
                step=step,
                engage=engage,
            )

        if best_mel_idx < 0:
            # No force acts this step: the end-of-step SWEEP closes the
            # physical spring state; the search-tracking state keeps its
            # grace window.
            if carries_force:
                pair_eligibility.require_resolved_loaded_pair(
                    s_node, 0, f"no boundary face certified nearest within R0 = {radius:.6g} m"
                )
            if counts is not None:
                counts[6] += 1
                reject(s_node, 0, 4, -1, None, _NAN, _NAN, _NAN, -1)
            continue

        # Support decision through admission_reason, shared with the
        # reverse pass:
        # grazing  gap >= 0: no force this step; the SWEEP closes the
        #          state.
        # cone     dip > |gap|: the node lies more BESIDE the face than in
        #          front of it (outside the 45-degree support cone of the
        #          closest feature).
        # deep     |gap| > h_contact: continuation requires the separate
        #          history/support proof below. A skipped forward deep
        #          candidate is counted as
        #          CONTACT_DEEP_CANDIDATE_UNRESOLVED at terminal
        #          assessment; the count alone does not establish that a
        #          loaded pair was lost.
        # (PAIR) closest point of the selected candidate and the material
        # point of the previous pair (its stored weights on the current
        # coordinates of its stored vertices), for the continuity test
        # the ONE candidate validator, before any dereference,
        # observation or admission: a malformed candidate is dropped and
        # counted (selected role: counted only; a loaded pair refuses.
        # Passive-role counts remain isolated).
        # Loaded invalid candidates refuse before physical history changes.
        _cand = kernels.candidate_geometry(
            best_w, best_verts, best_nc, coordinates, extra_finite=(best_d2, best_gap, best_dip)
        )
        if _cand is None:
            if carries_force:
                pair_eligibility.require_resolved_loaded_pair(
                    s_node, 0, "invalid candidate geometry"
                )
                stats.candidate_invalid += 1
            else:
                stats.opposite_candidate_invalid += 1
            if counts is not None:
                counts[7] += 1
                reject(s_node, 0, 5, best_mel_idx, best_verts, _NAN, best_gap, best_dip, -1)
            continue
        _xcp_g, best_nc = (
            _cand[0],
            _cand[1],
        )  # World point is a view; validated weights and the unit normal carry geometry.
        _vec_cp_g = material_residual(coordinates[np.asarray(best_verts, dtype=int)], best_w, xs)
        if features is not None and features.shadow:
            # (rim rule) the lane certifies its side only when nearer than
            # every shadow face; the forward pass has no plate membership,
            # so a forward rim is undecided (cpp/operator.hpp the same)
            _rt_f = rim_test(features.shadow, coordinates, xs, float(best_d2), kernels=kernels)
            if _rt_f is not None:
                if not carries_force:
                    continue  # the diagnostic pass: a plain reject -- no counter, no state
                # (nodal penalty reference) the distance authority includes
                # the shadow: a retained excluded face (floor, validity or
                # noncontact) nearer than the lane, or not excluded from
                # beating it, leaves the lane's distance uncertified (the
                # forward side is never certified): a loaded pair is
                # refused, any other admits nothing (no continuation
                # custody, no hold)
                pair_eligibility.require_resolved_loaded_pair(
                    s_node,
                    0,
                    f"a retained excluded face (shadow reason {int(_rt_f[1]):d}) nearer "
                    "than the lane, or not excluded from beating it",
                )
                _rc_rim = rim_counts["forward"]
                _rc_rim[2] += 1
                _rc_rim[15 + int(_rt_f[1])] += 1  # 9 + 3 x undecided + the reason
                _rc_rim[3] = max(_rc_rim[3], math.sqrt(float(best_d2)) - math.sqrt(_rt_f[0]))
                _rc_rim[20] = max(_rc_rim[20], math.sqrt(float(best_d2)))
                if counts is not None:
                    counts[8] += 1
                    reject(
                        s_node,
                        0,
                        10,
                        best_mel_idx,
                        best_verts,
                        math.sqrt(float(best_d2)),
                        best_gap,
                        best_dip,
                        -1,
                    )
                continue
        if features is not None:
            best_gap, best_dip, _ = features.classify(
                best_mel_idx, best_verts, best_w, -_vec_cp_g, best_d2, best_gap, best_dip
            )
        _reason = admission_reason(best_gap, best_dip, h_contact)
        if _full_nearest_f:
            side = pair_eligibility.current_side(False, xs)
            if side != (_M_OUTSIDE if _reason == "grazing" else _M_INSIDE):
                pair_eligibility.require_resolved_loaded_pair(
                    s_node, 0, "global nearest query lacks a certified current material side"
                )
        if (
            carries_force
            and _reason in ("cone", "deep")
            and pair_eligibility.loaded(s_node)
            and selected_patch_contains_exact(
                coordinates[np.asarray(best_verts, dtype=int)],
                xs,
                np.asarray(best_w, dtype=float),
                best_xieta,
            )
        ):
            # Only exact ORIGINAL-patch coincidence can replace a rejected
            # rounded residual by the zero unilateral gap. All validity and
            # excluded-face guards already passed; the published stencil
            # stays.
            best_gap = best_dip = best_d2 = 0.0
            _reason = "grazing"
        _gp_prev_f = observations.get(
            int(s_node)
        )  # (CUSTODY) onset observation, read before any update
        previous_point, previous_normal, previous_relative = None, None, None
        if _reason == "deep" or row is not None:
            previous_point, previous_normal, previous_relative = _previous_face_geometry(
                kernels,
                coordinates,
                engage["w"].get(s_node),
                engage["verts"].get(s_node),
                xs if _reason == "deep" else None,
            )
        if row is not None:  # admission operands complete the row before physical history changes
            complete_forward_selection(
                row,
                _reason,
                best_gap,
                best_dip,
                previous_point,
                previous_normal,
            )
            emit_forward_selection(row, census, rows=selection_rows, captured=captured)
            row = None
        if _reason == "grazing" and carries_force:
            # an onset OBSERVATION of the selected role (not a force
            # transaction): the open gap of this face
            observations[int(s_node)] = OnsetObservation(
                int(step),
                float(np.sqrt(max(float(best_d2), 0.0))),
                int(best_mel_idx),
                np.asarray(best_w, dtype=float).copy(),
                np.asarray(best_verts, dtype=np.int64).copy(),
            )
        if _reason != "ok":
            # A deep node with active history still needs the continuation
            # proof below; tracker identity alone does not admit it. A
            # loaded unresolved pair refuses. A rejected unloaded deep
            # candidate is counted as CONTACT_DEEP_CANDIDATE_UNRESOLVED.
            # Cone and grazing retain their separate admission rules; the
            # nodal law has no cap.
            _admit_f, _tracked_f = deep_policy(
                _reason,
                engage["last_active"].get(s_node),
                engage["last_active_t"].get(s_node),
                step,
                time,
                grace_time,
                face_prev=engage["face"].get(s_node),
                face_new=int(best_mel_idx),
                neighbors=neighbors,
                xcp_adv=previous_relative,
                xcp_new=_vec_cp_g,
                h_contact=h_contact,
                n_prev=previous_normal,
                n_new=best_nc,
            )
            if (
                not _admit_f
                and _reason == "deep"
                and carries_force
                and pair_eligibility.deep_continuation(s_node, False, xs)
            ):
                _admit_f = _tracked_f = True
            if not carries_force:
                stats.opposite_deep += int(
                    _reason == "deep"
                )  # passive search: isolated diagnostic only
                if not _admit_f:
                    continue
            elif _tracked_f:
                stats.deep_tracked += 1
                stats.deep_tracked_max = max(stats.deep_tracked_max, float(-best_gap))
            if not _admit_f:
                if (
                    _reason != "grazing" and carries_force
                ):  # (nodal) grazing: the certified nearest gap opened
                    pair_eligibility.require_resolved_loaded_pair(
                        s_node, 0, f"the '{_reason}' admission rejection"
                    )
                if counts is not None:
                    _code = {"grazing": 0, "cone": 1, "deep": 2}[_reason]
                    counts[8 + _code] += 1
                    reject(
                        s_node,
                        0,
                        _code,
                        best_mel_idx,
                        best_verts,
                        float(np.sqrt(max(float(best_d2), 0.0))),
                        best_gap,
                        best_dip,
                        -1,
                    )
                if _reason == "deep":
                    stats.deep_skipped += 1
                    stats.deep_skip_max = max(stats.deep_skip_max, float(-best_gap))
                if _reason != "grazing" and carries_force:
                    rejected_nodes.append(
                        pair_eligibility.rejection_snapshot(
                            s_node, tracker=tracker, selected_face=best_mel_idx
                        )
                    )
                # A rejected selection may seed a search hint, but may not
                # engage a pair or mutate physical history. Audit the old
                # physical maps against the explicitly permitted new hint.
                if s_node < tracker.shape[0]:
                    tracker[s_node] = best_mel_idx
                if best_xieta is not None and s_node < tracker_xieta.shape[0]:
                    tracker_xieta[s_node, 0] = float(best_xieta[0])
                    tracker_xieta[s_node, 1] = float(best_xieta[1])
                continue
        pen_raw = (
            -best_gap
        )  # positive penetration depth (the closest-point distance below replaces it)
        # Use the same face normal for the gap and force direction. This
        # gives local work conjugacy for the selected pair, not a globally
        # conservative law.
        nc = np.asarray(best_nc, dtype=float)
        _nc_norm = float(kernels.norm3(nc))
        if not np.isfinite(_nc_norm) or _nc_norm <= 1e-14:
            raise RuntimeError("validated contact normal lost its unit-vector contract")
        nc = nc / _nc_norm

        # --- Master interpolation weights (closest-point based; continuous
        # at edges) --- (DISTANCE) The measure of the pair potential is the
        # closest-point DISTANCE and the pair direction is from the node to
        # its closest point. The per-face normal gap is not continuous when
        # the closest feature changes between a facet interior and an edge.
        # d(x) = min over faces |x - x_cp(x)| is continuous, so 1/2 kn A
        # d^2 is a potential for the selected pair at its measure and its
        # gradient is the pair map along (x_cp - x). Interior closest
        # points are unchanged (the direction is the face normal there).
        _d_cp = norm3_scaled(_vec_cp_g)
        if _d_cp > 0.0:
            nc = _vec_cp_g / _d_cp
            pen_raw = _d_cp
        if not carries_force:
            stats.opposite_overlaps += 1  # opposite-role overlap diagnostic: no force, no state
            stats.opposite_max = max(stats.opposite_max, float(pen_raw))
            continue
        if not float(measure[s_node]) > 0.0:
            if counts is not None:
                counts[12] += 1
                reject(
                    s_node,
                    0,
                    6,
                    best_mel_idx,
                    best_verts,
                    float(np.sqrt(max(float(best_d2), 0.0))),
                    best_gap,
                    best_dip,
                    -1,
                )
            # (PASSIVE) a node without a current measure has no patch: a
            # live pair closes at the sweep
            continue
        # A new episode needs positive material support, independent of
        # face projection.
        if pair_eligibility.birth_has_no_support(s_node, reverse=False, engage=engage):
            stats.no_support[0] += 1
            if counts is not None:
                counts[12] += (
                    1  # the 'no measure' column (reasons 6 and 12): candidates = the sum of 3..13
                )
                reject(
                    s_node,
                    0,
                    12,
                    best_mel_idx,
                    best_verts,
                    float(np.sqrt(max(float(best_d2), 0.0))),
                    best_gap,
                    best_dip,
                    -1,
                )
            continue
        if counts is not None:
            counts[13] += 1
            counts[14] += float(_reason == "deep")
        # (TRANSACTION) Everything below mutates state and runs only for an
        # ADMITTED candidate with a validated finite direction and measure;
        # a rejected or passive candidate leaves engagement, slip custody,
        # tracker and onset memory untouched (checked by the INVARIANT
        # after the pass). A face change transfers the spring/history to
        # the new face key.
        _point_f, _history_used_f = prepare_forward_pair(
            pair_eligibility,
            geometry,
            node=s_node,
            selection=(
                best_mel_idx,
                best_d2,
                best_verts,
                best_w,
                best_nc,
                best_gap,
                best_dip,
                best_xieta,
                _reset_dbg,
            ),
            position=xs,
            closest=_xcp_g,
            material_relative=_vec_cp_g,
            normal=nc,
            raw_penetration=pen_raw,
            previous_observation=_gp_prev_f,
            tracker=tracker,
            tracker_xieta=tracker_xieta,
            acc=acc,
            record=counts is not None,
            old_weights_allowed=old_weights_allowed,
            removal_event=removal_event,
            endpoint_work=endpoint_work,
        )
        stats.observe(_point_f, _history_used_f)
        prepared.append(_point_f)
    if row is not None:
        emit_forward_selection(row, census, rows=selection_rows, captured=captured)
        row = None
    return prepared, census


def prepare_reverse_nodes(
    pair_eligibility: "ContactPairEligibility",
    geometry: "ContactGeometry",
    nodes: list[int],
    choices: dict[
        int,
        tuple[
            float,
            list[Any],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            int,
            tuple[Any, ...],
            float,
        ],
    ],
    *,
    stats: "PreparationStats",
    acc: "ContactStepAccum",
    carries_force: bool,
    active_count: int,
    node_activity: npt.NDArray[np.float64] | None,
    activity_threshold: float,
    z_threshold: float,
    bounds: tuple[npt.NDArray[np.float64], ...] | None,
    measure: npt.NDArray[np.float64],
    history_views: "tuple[HistoryMap[int], HistoryMap[int]]",
    membership: "MasterCells | None",
    rim: dict[Any, Any],
    search_static: "_ReverseSearchIndex",
    outside: set[int],
    rejected_nodes: list[Any],
    rows: dict[str, list[tuple[Any, ...]]] | None,
    counts: list[float] | None,
    reject: Callable[..., Any],
    rim_counts: dict[str, list[float]],
    old_weights_allowed: bool,
    removal_event: bool = False,
    endpoint_work: Callable[..., Any] | None = None,
) -> "list[PreparedContactPoint]":
    """Prepare reverse queries, hiding no membership or rejection ordering.

    Search and its witness are complete before this stage. Empty
    master-face sets still require the retained-material guard. Opening
    observations precede episode preparation; rejected loaded queries
    cannot release their history. History maps and record buffers are the
    caller's captured views. Shared stats receive this pass in
    forward/reverse order. Force/work commit follows.
    """
    from imppy.contact.features import RIM_OUTSIDE, RIM_UNDECIDED
    from imppy.contact.membership import selected_patch_contains_exact
    from imppy.contact.search import admission_reason

    cfg, engage, h_contact = stats.cfg, stats.engage, stats.h_contact
    coordinates, kernels = geometry.coordinates, geometry.kernels
    tracker, observations = history_views
    step, time, grace_time = (
        pair_eligibility.step,
        pair_eligibility.time,
        pair_eligibility.grace_time,
    )
    lower, upper = bounds if bounds is not None else (None, None)
    _NAN = float("nan")
    prepared = []

    def inside(x: npt.NDArray[np.float64]) -> int:
        # the certified answer: 1 INSIDE, 0 OUTSIDE, 2 INDETERMINATE
        # (execution.hpp inside_of the same)
        if membership is None:
            return -1
        code = membership.classify(
            x, count=False
        )  # the record never touches the selection's counters
        return 1 if code == 1 else 0 if code == 0 else 2

    for _i_r, p_node in enumerate(nodes):
        if p_node in outside:
            continue
        if active_count == 0:
            if carries_force:
                pair_eligibility.require_reverse_boundary(nodes, node_activity, activity_threshold)
            if counts is not None:
                counts[5] += float(len(nodes) - _i_r)
            break  # no active bullet master elements in proximity

        # Skip eroded plate slave nodes.
        if (
            node_activity is not None
            and p_node < len(node_activity)
            and node_activity[p_node] < activity_threshold
        ):
            stats.reverse_eroded += 1
            if counts is not None:
                counts[3] += 1
                reject(p_node, 1, 7, -1, None, _NAN, _NAN, _NAN, -1)
            continue

        xp = coordinates[p_node]

        # Skip plate nodes far above plate top (cannot be in contact)
        if p_node not in tracker and xp[2] > z_threshold:
            if carries_force:
                pair_eligibility.require_resolved_loaded_pair(
                    p_node, 1, "the plate-top cutoff skipped an untracked loaded node"
                )
            if counts is not None:
                counts[4] += 1
                if p_node in engage["last_active"]:
                    reject(p_node, 1, 8, -1, None, _NAN, _NAN, _NAN, -1)
            continue

        # Bounding-box precheck: skip plate nodes far from the bullet body.
        # This prevents false detections where a distant node appears to be
        # "behind" a face's tangent plane due to near-parallel alignment.
        if p_node not in tracker and (
            xp[0] < lower[0]  # type: ignore[index]
            or xp[0] > upper[0]  # type: ignore[index]
            or xp[1] < lower[1]  # type: ignore[index]
            or xp[1] > upper[1]  # type: ignore[index]
            or xp[2] < lower[2]  # type: ignore[index]
            or xp[2] > upper[2]  # type: ignore[index]
        ):
            if counts is not None:
                counts[4] += 1
                if p_node in engage["last_active"]:
                    reject(p_node, 1, 8, -1, None, _NAN, _NAN, _NAN, -1)
            continue

        # The batched search already ran for every surviving
        # node; unpack this node's selection (None = no candidate).
        _sel = choices.get(p_node)
        if _sel is None:
            best_gap_p = 0.0
            best_bverts = None
            best_bsf = None
            best_nc_p = None
            best_bmel_global = None
            best_xieta_p = None
            best_dip_p = 0.0
        else:
            (
                best_gap_p,
                best_bverts,
                best_bsf,
                best_nc_p,
                best_bmel_global,
                best_xieta_p,
                best_dip_p,
            ) = _sel

        _gp_prev_r = observations.get(
            int(p_node)
        )  # (CUSTODY) onset observation, read before any update
        if best_bmel_global is not None:
            _cand_r = kernels.candidate_geometry(
                best_bsf, best_bverts, best_nc_p, coordinates, extra_finite=(best_gap_p, best_dip_p)
            )
            if (
                _cand_r is None or best_bsf is None or best_bverts is None
            ):  # malformed candidate: no observation, no admission, counted
                if carries_force:
                    pair_eligibility.require_resolved_loaded_pair(
                        p_node, 1, "invalid candidate geometry"
                    )
                    stats.candidate_invalid += 1
                else:
                    stats.opposite_candidate_invalid += 1
                if counts is not None:
                    counts[7] += 1
                    reject(
                        p_node,
                        1,
                        5,
                        best_bmel_global,
                        best_bverts,
                        _NAN,
                        best_gap_p,
                        best_dip_p,
                        -1,
                    )
                continue
            _xcp_pg, best_nc_p = (
                # World point is a view; validated weights and the unit
                # normal carry geometry.
                _cand_r
            )
            _vec_cp_pg = material_residual(
                coordinates[np.asarray(best_bverts, dtype=int)], best_bsf, xp
            )
        # Membership decides the side; retained excluded geometry still
        # controls whether the nearest distance is certified.
        _rim_r = rim.get(int(p_node)) if best_bmel_global is not None else None
        if _rim_r is not None and not carries_force:
            if _rim_r[0] == RIM_UNDECIDED:
                continue  # the diagnostic pass: a plain reject -- no counter, no state
        elif _rim_r is not None:
            _rc_rim = rim_counts["reverse"]
            _kind_r = int(_rim_r[0])
            # (nodal penalty reference) the distance authority includes the
            # shadow: a retained excluded face (floor, validity or
            # noncontact) nearer than the lane, or not excluded from
            # beating it, leaves the lane's distance uncertified
            # -- irrespective of an INSIDE side (membership certifies the
            # side, not the distance) or of continuation custody. A
            # certified OUTSIDE is an opening and proceeds; a loaded pair
            # is refused; any other admits nothing
            _nodal_rim_r = int(_rim_r[0]) != RIM_OUTSIDE
            if _nodal_rim_r:
                pair_eligibility.require_resolved_loaded_pair(
                    p_node,
                    1,
                    f"a retained excluded face (shadow reason {int(_rim_r[2]):d}) nearer "
                    "than the lane, or not excluded from beating it",
                )
                _kind_r = RIM_UNDECIDED
            _rc_rim[_kind_r] += 1
            _rc_rim[9 + 3 * _kind_r + int(_rim_r[2])] += 1
            _rc_rim[3] = max(_rc_rim[3], float(_rim_r[1]))
            _d2s_r = best_gap_p * best_gap_p + best_dip_p * best_dip_p
            if _kind_r == RIM_UNDECIDED:
                _rc_rim[20] = max(_rc_rim[20], math.sqrt(_d2s_r))
                if counts is not None:
                    counts[8] += 1
                    reject(
                        p_node,
                        1,
                        10,
                        best_bmel_global,
                        best_bverts,
                        math.sqrt(_d2s_r),
                        best_gap_p,
                        best_dip_p,
                        inside(xp),
                    )
                continue
        if (
            carries_force
            and best_bmel_global is not None
            and best_gap_p < 0.0
            and (
                best_dip_p > -best_gap_p or not math.isfinite(h_contact) or -best_gap_p > h_contact
            )
            and pair_eligibility.loaded(p_node)
            and selected_patch_contains_exact(
                coordinates[np.asarray(best_bverts, dtype=int)],
                xp,
                np.asarray(best_bsf, dtype=float),
                best_xieta_p,
            )
        ):
            # The selected ORIGINAL patch contains the point exactly;
            # the rejected rounded cone/depth residual is not penetration.
            best_gap_p = best_dip_p = 0.0
        if carries_force and (best_bmel_global is None or best_gap_p >= 0.0):
            # (nodal) an opening is certified by the nearest lane's gap
            # >= 0 with a side membership does not contradict (INSIDE) or
            # leave open (INDETERMINATE); no lane at all certifies nothing.
            # Checked before the node's onset observation is written: a
            # refusal leaves the node's history unchanged
            if best_bmel_global is None:
                pair_eligibility.require_resolved_loaded_pair(p_node, 1, "no boundary lane")
            elif pair_eligibility.loaded(p_node):
                # A rounded tangential residual neither proves nor
                # disproves geometric coincidence. Exact ORIGINAL-patch
                # inclusion has zero unilateral energy, even on an
                # indeterminate boundary.
                _code_n = inside(xp)
                if _code_n in (1, 2) and not selected_patch_contains_exact(
                    coordinates[np.asarray(best_bverts, dtype=int)],
                    xp,
                    np.asarray(best_bsf, dtype=float),
                    best_xieta_p,
                ):
                    pair_eligibility.require_resolved_loaded_pair(
                        p_node,
                        1,
                        "a non-negative nearest gap whose side membership is "
                        f"{'INSIDE' if _code_n == 1 else 'INDETERMINATE'}",
                    )
        if carries_force and best_bmel_global is not None and best_gap_p >= 0.0:
            stats.reverse_rejected += 1
            stats.reverse_rejected_by["grazing"] += 1
            # grazing OBSERVATION of the selected role, not a transaction
            # (geometry validated above)
            observations[int(p_node)] = OnsetObservation(
                int(step),
                float(np.sqrt(best_gap_p * best_gap_p + best_dip_p * best_dip_p)),
                int(best_bmel_global),
                np.asarray(best_bsf, dtype=float).copy(),
                np.asarray(best_bverts, dtype=np.int64).copy(),
            )
        if best_bmel_global is None or best_gap_p >= 0.0:
            # No force acts this step: the end-of-step SWEEP closes the
            # physical state; the tracking state keeps its grace window.
            if counts is not None:
                if best_bmel_global is None:
                    counts[6] += 1
                    reject(p_node, 1, 4, -1, None, _NAN, _NAN, _NAN, inside(xp))
                else:
                    counts[8] += 1
                    # (rim rule) a rim whose certified side is outside is
                    # recorded under its own reason (9)
                    reject(
                        p_node,
                        1,
                        9 if (_rim_r is not None and _rim_r[0] == RIM_OUTSIDE) else 0,
                        best_bmel_global,
                        best_bverts,
                        float(np.sqrt(best_gap_p * best_gap_p + best_dip_p * best_dip_p)),
                        best_gap_p,
                        best_dip_p,
                        inside(xp),
                    )
            continue

        if best_bverts is None or best_bsf is None or best_nc_p is None:
            raise RuntimeError("admitted reverse pair is missing its face geometry")
        # Rigid reverse eligibility uses the same current live body as
        # the search. KIN's preceding-pose planes cannot certify this
        # point's present side. Boundary/indeterminate is not OUTSIDE;
        # all ordinary nearest/support/loaded-history guards still apply.
        if cfg.scenario.rigid_bullet and inside(xp) == 0:
            if counts is not None:
                counts[11] += 1
                reject(
                    p_node,
                    1,
                    3,
                    best_bmel_global,
                    best_bverts,
                    float(np.sqrt(best_gap_p * best_gap_p + best_dip_p * best_dip_p)),
                    best_gap_p,
                    best_dip_p,
                    0,
                )
            continue

        pen_raw_p = -best_gap_p
        # (SUPPORT) the same support predicates as the forward
        # pass, as a guard on the selected reverse pair: inside the
        # 45-degree cone of the closest feature and not deeper than one
        # contact length unless the continuation policy proves admission.
        _rr = admission_reason(best_gap_p, best_dip_p, h_contact)
        previous_normal, previous_relative = None, None
        if _rr == "deep":
            _, previous_normal, previous_relative = _previous_face_geometry(
                kernels, coordinates, engage["w"].get(p_node), engage["verts"].get(p_node), xp
            )
        _admit_r, _tracked_r = deep_policy(
            _rr,
            engage["last_active"].get(p_node),
            engage["last_active_t"].get(p_node),
            step,
            time,
            grace_time,
            face_prev=engage["face"].get(p_node),
            face_new=int(best_bmel_global),
            neighbors=search_static["b_neighbors"],
            xcp_adv=previous_relative,
            xcp_new=_vec_cp_pg,
            h_contact=h_contact,
            n_prev=previous_normal,
            n_new=best_nc_p,
        )
        if (
            not _admit_r
            and _rr == "deep"
            and carries_force
            and pair_eligibility.deep_continuation(p_node, True, xp, membership)
        ):
            _admit_r = _tracked_r = True
        if carries_force and membership is not None and int(p_node) in membership.inside_nodes:
            # the admission of a membership-admitted candidate
            # (execution.hpp mirrors this)
            membership.outcome[0 if _admit_r else 1 if _rr == "deep" else 2] += 1
            membership.flip_max = max(membership.flip_max, float(-best_gap_p))
            if counts is not None:  # the flip row (execution.hpp the same)
                counts[15] += 1
                _g0f, _d0f, _lanes_f, _repl_f, _flip_f = membership.flips[int(p_node)]
                if rows is None:
                    raise RuntimeError("contact flip counters require a recording buffer")
                rows["flip"].append(
                    (
                        float(step),
                        float(p_node),
                        float(best_bmel_global),
                        _g0f,
                        _d0f,
                        float(-best_gap_p),
                        float(_lanes_f),
                        float(_repl_f),
                        float(_flip_f),
                        0.0 if _admit_r else 1.0 if _rr == "deep" else 2.0,
                    )
                )
        if not carries_force:
            stats.opposite_deep += int(_rr == "deep")  # passive search: isolated diagnostic only
            if not _admit_r:
                continue
        elif _tracked_r:
            # (TRACKED) active pairing keeps its force; see the forward
            #           pass.
            stats.deep_tracked += 1
            stats.deep_tracked_max = max(stats.deep_tracked_max, float(-best_gap_p))
        if not _admit_r:
            if carries_force:
                pair_eligibility.require_resolved_loaded_pair(
                    p_node, 1, f"the '{_rr}' admission rejection"
                )
            if counts is not None:
                _code = {"grazing": 0, "cone": 1, "deep": 2}[_rr]
                counts[8 + _code] += 1
                reject(
                    p_node,
                    1,
                    _code,
                    best_bmel_global,
                    best_bverts,
                    float(np.sqrt(best_gap_p * best_gap_p + best_dip_p * best_dip_p)),
                    best_gap_p,
                    best_dip_p,
                    inside(xp),
                )
            if carries_force:
                stats.reverse_rejected += 1
                stats.reverse_rejected_by[_rr] += 1
                rejected_nodes.append(pair_eligibility.rejection_snapshot(p_node, reverse=True))
            continue
        # (DISTANCE) closest-point distance and direction, mirror of the
        #            forward pass
        _d_cp_p = norm3_scaled(_vec_cp_pg)
        _dir_cp_p = None
        if _d_cp_p > 0.0:
            _dir_cp_p = _vec_cp_pg / _d_cp_p
            pen_raw_p = _d_cp_p
        if not carries_force:
            stats.opposite_overlaps += 1  # opposite-role overlap diagnostic, see the forward pass
            stats.opposite_max = max(stats.opposite_max, float(pen_raw_p))
            continue
        if not float(measure[p_node]) > 0.0:
            if counts is not None:
                counts[12] += 1
                reject(
                    p_node,
                    1,
                    6,
                    best_bmel_global,
                    best_bverts,
                    float(np.sqrt(best_gap_p * best_gap_p + best_dip_p * best_dip_p)),
                    best_gap_p,
                    best_dip_p,
                    -1,
                )
            # (PASSIVE) a node without a current measure has no patch (see
            # the forward pass)
            continue
        if pair_eligibility.birth_has_no_support(p_node, reverse=True, engage=engage):
            stats.no_support[1] += 1
            if counts is not None:
                counts[12] += 1  # the 'no measure' column (reasons 6 and 12), as the forward pass
                reject(
                    p_node,
                    1,
                    12,
                    best_bmel_global,
                    best_bverts,
                    float(np.sqrt(best_gap_p * best_gap_p + best_dip_p * best_dip_p)),
                    best_gap_p,
                    best_dip_p,
                    -1,
                )
            continue
        if counts is not None:
            counts[13] += 1
            counts[14] += float(_rr == "deep")
        # candidate_geometry already supplied a finite unit normal.
        nc_p = _dir_cp_p if _dir_cp_p is not None else best_nc_p

        # Prepare the reverse episode before the shared force/work commit.
        _point_r, _history_used_r = prepare_reverse_pair(
            pair_eligibility,
            geometry,
            node=p_node,
            selection=(best_bmel_global, best_bverts, best_bsf, best_nc_p, best_xieta_p),
            position=xp,
            closest=_xcp_pg,
            material_relative=_vec_cp_pg,
            normal=nc_p,
            raw_penetration=pen_raw_p,
            previous_observation=_gp_prev_r,
            acc=acc,
            record=counts is not None,
            old_weights_allowed=old_weights_allowed,
            inside_nodes=() if membership is None else membership.inside_nodes,
            removal_event=removal_event,
            endpoint_work=endpoint_work,
        )
        stats.observe(_point_r, _history_used_r)
        prepared.append(_point_r)
    return prepared


def prepare_reverse_pair(
    pair_eligibility: "ContactPairEligibility",
    geometry: "ContactGeometry",
    *,
    node: int,
    selection: tuple[
        int,
        list[int | np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        tuple[float, ...] | None,
    ],
    position: npt.NDArray[np.float64],
    closest: npt.NDArray[np.float64],
    material_relative: npt.NDArray[np.float64],
    normal: npt.NDArray[np.float64],
    raw_penetration: float,
    previous_observation: OnsetObservation | None,
    acc: "ContactStepAccum",
    record: bool,
    old_weights_allowed: bool,
    inside_nodes: set[int] | tuple[()] = (),
    removal_event: bool = False,
    endpoint_work: Callable[..., Any] | None = None,
) -> "tuple[PreparedContactPoint, bool | None]":
    """Prepare one admitted reverse pair with its late history transfer.

    Selection carries (face, vertices, weights, face_normal, xieta).
    Geometry and birth validation precede engagement; the reverse face/slip
    transfer follows engagement and observation. Return the point and
    onset-history flag, using None when this episode has no onset in the
    current call.
    """
    from imppy.contact.setup import nodal_damping_time

    face, vertices, weights, face_normal, xieta = selection
    cfg, state, layer = pair_eligibility.cfg, pair_eligibility.state, pair_eligibility.layer
    step, time, grace_time = (
        pair_eligibility.step,
        pair_eligibility.time,
        pair_eligibility.grace_time,
    )
    coordinates, increment = geometry.coordinates, geometry.increment
    previous_coordinates, kernels = geometry.previous_coordinates, geometry.kernels
    engage = state.engage

    regular = geometry.regular_geometry(node, vertices, weights, xieta, face_normal)
    if regular is not None:
        normal, raw_penetration = regular
    previous_relative = (
        None
        if previous_coordinates is None
        else -material_residual(
            previous_coordinates[np.asarray(vertices, dtype=np.int64)],
            weights,
            previous_coordinates[node],
        )
    )
    velocity, displacement = pair_relative_fields(
        node,
        vertices,
        weights,
        geometry.velocity,
        increment,
        geometry.stride,
        relative=-material_relative,
        previous_relative=previous_relative,
    )
    truly_new = not in_grace(
        step, engage["last_active"].get(node), time, engage["last_active_t"].get(node), grace_time
    )
    onset = truly_new or node in engage["closed_at"]
    previous_face = engage["face"].get(node)
    record_admission = record and (onset or previous_face is None or previous_face != int(face))
    swept = (
        objective_swept(
            normal,
            vertices,
            coordinates,
            increment,
            -material_relative,
            displacement,
            previous_coordinates=previous_coordinates,
            previous_relative=previous_relative,
        )
        if onset or record_admission
        else 0.0
    )
    raw_approach = float(-np.dot(normal, displacement)) if record_admission else float("nan")
    geometry.prepare_chart(
        node,
        vertices,
        weights,
        xieta,
        damped=cfg.contact.damping_ratio > 0.0 and nodal_damping_time(cfg, layer, True, node) > 0.0,
    )
    stiffness = pair_eligibility.birth_stiffness(node, True, face, normal, vertices)
    if truly_new:
        state.normal_force_prev.pop(int(node), None)
        release_node_slip(
            state,
            node,
            acc,
            increment,
            kernels,
            removal_event=removal_event,
            endpoint_work=endpoint_work,
        )
        state.rev_last_face.pop(node, None)
        state.rev_entry_normal.pop(node, None)
    closed_at = engage["closed_at"].pop(node, None)
    if closed_at is not None and not truly_new:
        acc.regrace_n += 1
        acc.regrace_Et += float(closed_at[1])
    old_weights = None
    old_frame = state.slip_frame.get((node, face))
    if (
        cfg.scenario.mu_fric > 0.0
        and geometry.kt > 0.0
        and not onset
        and state.rev_last_face.get(node, -1) == face
        and previous_face == face
        and not state.rev_reset_flag[0]
        and old_weights_allowed
        and old_frame is not None
        and set(old_frame[0]) == set(vertices)
    ):
        old_weights = aligned_history_weights(
            vertices, engage["verts"].get(node, ()), engage["w"].get(node)
        )
    old_gap = 0.0 if onset else float(engage["g"].get(node, 0.0))
    tau, has_onset_history = 0.0, None
    if onset:
        tau, has_onset_history = onset_tau(
            onset_history_usable(
                previous_observation,
                step,
                int(face),
                coordinates,
                material_relative,
                pair_eligibility.setup.h_contact,
                query=position,
            ),
            raw_penetration,
        )
    if cfg.scenario.mu_fric > 0.0 and tau >= 1.0:
        raise ValueError("friction onset fraction cannot resolve a positive contact interval")
    old_approach = old_raw_approach = float("nan")
    frame_bound = 0.0
    old_offset = engage["g0"].get(node) if record_admission else None
    penetration = engage_update(
        engage,
        node,
        raw_penetration,
        int(face),
        step,
        time,
        acc=acc,
        grace_time=grace_time,
        weights=weights,
        verts=vertices,
        swept=swept,
        crossing=onset,
        nodal=lambda: stiffness,
        removal_event=removal_event,
    )
    row = None
    if record_admission:
        row = admission_row(
            step=step,
            node=node,
            reverse=True,
            born=truly_new,
            onset=onset,
            face=face,
            previous_face=previous_face,
            closed_at=closed_at,
            vertices=vertices,
            raw_penetration=raw_penetration,
            swept=swept,
            raw_approach=raw_approach,
            old_approach=old_approach,
            old_raw_approach=old_raw_approach,
            old_gap=old_gap,
            penetration=penetration,
            old_offset=old_offset,
            offset=engage["g0"][node],
            normal=normal,
            frame_bound=frame_bound,
            inside=int(node) in inside_nodes,
        )
    state.gap_prev[int(node)] = OnsetObservation(
        int(step),
        float(-raw_penetration),
        int(face),
        np.asarray(weights, dtype=float).copy(),
        np.asarray(vertices, dtype=np.int64).copy(),
    )
    normal_stiffness = float(engage["Kn"][node])
    normal_damping_coefficient = nodal_damping_time(cfg, layer, True, node) * normal_stiffness
    previous_tracker = state.rev_last_face.get(node, -1)
    transfer_pair_history(
        state,
        node,
        previous_tracker,
        face,
        acc,
        increment,
        kernels,
        body_transfer=previous_face == -1,
        removal_event=removal_event,
        endpoint_work=endpoint_work,
    )
    state.rev_last_face[node] = face
    state.rev_entry_normal[node] = np.array(normal, dtype=float)
    key = (node, face)
    if key not in state.slip_history:
        state.slip_history[key] = np.zeros(3, dtype=float)
    slip = state.slip_history[key].copy()
    history = FrictionIncrementData() if cfg.scenario.mu_fric > 0.0 and geometry.kt > 0.0 else None
    displacement, slip, previous_normal, frame = objective_pair_kinematics(
        vertices,
        coordinates,
        increment,
        -material_relative,
        displacement,
        slip,
        state.slip_normal.get(key),
        state.slip_frame.get(key),
        history=history,
        old_weights=old_weights if history is not None else None,
        weights=weights,
        previous_coordinates=previous_coordinates,
        previous_relative=previous_relative,
    )
    point = PreparedContactPoint(
        node=node,
        face=face,
        vertices=vertices,
        weights=weights,
        normal=normal,
        position=position,
        closest=closest,
        displacement=displacement,
        velocity=velocity,
        penetration=penetration,
        raw_penetration=raw_penetration,
        normal_stiffness=normal_stiffness,
        new=onset,
        onset_tau=tau,
        old_gap=old_gap,
        previous_face=previous_face,
        previous_tracker=previous_tracker,
        xieta=xieta,
        slip0=slip,
        normal0=previous_normal,
        frame=frame,
        previous_cap=engage["cap"].get(node, False),
        observation=previous_observation,
        record=row,
        normal_damping_coefficient=normal_damping_coefficient,
        history=history,
        removal_event=removal_event,
        relative=-material_relative,
    )
    return point, has_onset_history


# The native packed layout, covered by source stamps and differential
# tests.
SCALARS = (
    "spring",
    "normal_damping_coefficient",
    "normal_speed",
    "normal_damping_force",
    "total_normal",
    "capped",
    "potential",
    "potential_used",
    "trial_slip_magnitude",
    "returned_slip_magnitude",
    "sliding",
    "dissipation",
    "initial_slip_norm2",
    "transported_slip_norm2",
    "energy",
)
VECTORS = ("tangent_increment", "transported", "slip", "friction", "force", "history_force")


@dataclass(frozen=True, slots=True)
class ContactLawPoint:
    """Evaluated force and work of one contact point.

    Spring, damping and total normal loads are forces [N]; the damping
    coefficient is c_n [N s/m]. Potential, dissipation and slip energy are
    [J].
    """

    spring: float
    normal_damping_coefficient: float  # c_n [N s/m]
    normal_speed: float
    normal_damping_force: float  # compressive viscous force [N]
    total_normal: float
    capped: bool
    potential: float
    potential_used: bool
    trial_slip_magnitude: float  # trial slip length [m]
    returned_slip_magnitude: float  # slip length after Coulomb return [m]
    sliding: bool
    dissipation: float
    initial_slip_norm2: float  # squared accepted slip length [m^2]
    transported_slip_norm2: float  # squared transported slip length [m^2]
    energy: float
    tangent_increment: np.ndarray
    transported: np.ndarray
    slip: np.ndarray
    friction: np.ndarray
    force: np.ndarray
    history_force: np.ndarray


@dataclass(frozen=True, slots=True)
class ContactLawBatch:
    scalars: np.ndarray
    vectors: np.ndarray

    def point(self, i: int) -> "ContactLawPoint":
        # The packed layout has three logical flags among floating scalars,
        # followed by independently owned vectors.
        fields: dict[str, Any] = dict(zip(SCALARS, map(float, self.scalars[i]), strict=True))
        for key in ("capped", "potential_used", "sliding"):
            fields[key] = bool(fields[key])
        fields.update((name, self.vectors[i, j].copy()) for j, name in enumerate(VECTORS))
        return ContactLawPoint(**fields)


@dataclass(slots=True)
class ContactForceBatch:
    """Owner-local force records in the original pair/vertex order."""

    entries: list

    def append(
        self,
        node: int,
        vertices: Sequence[int | np.int64],
        weights: npt.NDArray[np.float64],
        force: npt.NDArray[np.float64],
        history: npt.NDArray[np.float64],
    ) -> None:
        self.entries.append((node, vertices, weights, force, history))

    def append_nodal(
        self,
        node: int,
        vertices: list[int | np.int64],
        weights: npt.NDArray[np.float64],
        normal: npt.NDArray[np.float64],
        normal_history: npt.NDArray[np.float64],
        tangent_map: dict[int, npt.NDArray[np.float64]],
    ) -> None:
        # Keep one packed scatter call. Each row is now an already
        # assembled nodal force; empty reaction stencils avoid a second
        # force law/call.
        for target, tangent in tangent_map.items():
            coefficient = 1.0 if target == int(node) else 0.0
            for v, w in zip(vertices, weights):
                if int(v) == target:
                    coefficient -= float(w)
            self.entries.append(
                (
                    target,
                    (),
                    (),
                    coefficient * normal + tangent,
                    coefficient * normal_history + tangent,
                )
            )

    def assemble(
        self,
        kernels: "ContactKernels",
        force: npt.NDArray[np.float64],
        history: npt.NDArray[np.float64],
    ) -> None:
        offsets = np.r_[0, np.cumsum([len(p[1]) for p in self.entries])].astype(np.int64)
        nodes = np.asarray([p[0] for p in self.entries], dtype=np.int64)
        vertices = (
            np.concatenate([p[1] for p in self.entries]).astype(np.int64)
            if self.entries
            else np.empty(0, np.int64)
        )
        weights = np.concatenate([p[2] for p in self.entries]) if self.entries else np.empty(0)
        forces = np.asarray([p[3] for p in self.entries], dtype=float).reshape(-1, 3)
        histories = np.asarray([p[4] for p in self.entries], dtype=float).reshape(-1, 3)
        kernels.scatter_pair_forces(
            nodes, offsets, vertices, weights, forces, histories, force, history
        )


@dataclass(slots=True)
class ContactResponse:
    """Role-independent commit, assembly and observation of prepared pairs.

    Selection, admission and history custody precede ``commit_prepared``.
    ``add_pair`` observes a committed response. Pair order is retained for
    force scatter, comparison rows and scalar sums.
    Reported areas remain distinct from the stiffness coefficient carrier.
    """

    forces: ContactForceBatch
    kernels: "ContactKernels"
    coordinates: np.ndarray
    geometry: "ContactGeometry"
    bounds: "ContactStepBounds"
    dt: float
    friction_samples: list | None
    total_area: float = 0.0
    total_area_node: float = 0.0
    max_penetration: float = 0.0
    max_traction: float = 0.0
    count: int = 0
    capped: int = 0
    switches: int = 0
    switch_residual: float = 0.0
    friction_power: float = 0.0
    friction_dissipation: float = 0.0
    damping_power: float = 0.0
    active_nodes: set = field(default_factory=set)
    normal_moment: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tangent_moment: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def balance(
        self, force: npt.NDArray[np.float64], *, stride: int, contact_length: float
    ) -> tuple[float, ...]:
        """Read assembled force and moment ratios before episode closure.

        Force uses three component blocks with the supplied stride. The
        total couple and its normal/tangential contributions retain their
        separate reductions and the common sum-of-absolute-force
        normalization.
        """
        count = self.coordinates.shape[0]
        force3 = np.stack(
            [force[:count], force[stride : stride + count], force[2 * stride : 2 * stride + count]],
            axis=1,
        )
        magnitude = float(np.abs(force3).sum())
        resultant = float(np.linalg.norm(force3.sum(axis=0))) / max(magnitude, 1e-300)
        moment = float(np.linalg.norm(np.cross(self.coordinates, force3).sum(axis=0))) / max(
            magnitude * contact_length, 1e-300
        )
        normal = float(np.linalg.norm(self.normal_moment)) / max(magnitude * contact_length, 1e-300)
        tangent = float(np.linalg.norm(self.tangent_moment)) / max(
            magnitude * contact_length, 1e-300
        )
        return resultant, moment, normal, tangent

    def commit_prepared(
        self,
        points: "list[PreparedContactPoint]",
        *,
        cfg: "Config",
        state: "ContactState",
        acc: "ContactStepAccum",
        increment: npt.NDArray[np.float64],
        kn: float,
        kt: float,
        step: int,
        reverse: bool,
        reference_areas: npt.NDArray[np.float64],
        node_areas: npt.NDArray[np.float64],
        endpoint_work: Callable[..., Any] | None = None,
        record: dict[str, list[tuple[Any, ...]]] | None = None,
        dump: list[ResidueRow] | None = None,
        pairs: list[Any] | None = None,
        eroded: npt.NDArray[np.bool_] | None = None,
        neighbors: list[set[int]] | None = None,
    ) -> None:
        """Commit a batch in order, then assemble and observe each pair.

        Preparation remains role-specific. Both roles share this
        normal/tangent history, work, record and response sequence; only
        observation layouts and reported body areas differ. Selection's
        relative stencil is reused for moments and the friction adjoint;
        direct callers may leave it unset.
        """
        for point, law in evaluate_prepared(points, cfg=cfg, kernels=self.kernels, kt=kt):
            relative = point.relative
            if relative is None:
                relative = -material_residual(
                    self.coordinates[np.asarray(point.vertices, dtype=int)],
                    point.weights,
                    point.position,
                )
            area = float(reference_areas[point.node])
            if law.capped:
                self.capped += 1
            if dump is not None:
                previous_map = dict(state.normal_force_prev.get(int(point.node), {}))
                previous_force = float(state.engage["fn_prev"].get(point.node, 0.0))
            previous = (
                float(state.engage["fn_prev"].get(point.node, 0.0)) if record is not None else 0.0
            )
            tangent_map, spin = self.geometry.tangent(point, law, relative=relative)
            normal_map, residual, _, tangent = commit_pair_accounting(
                point,
                law,
                state,
                acc,
                increment,
                kt,
                self.kernels,
                tangent_map=tangent_map,
                endpoint_work=endpoint_work,
            )
            if record is not None:
                commit_pair_record(
                    record,
                    point,
                    law,
                    previous,
                    residual,
                    step,
                    int(reverse),
                    self.kernels,
                    area_report=area,
                )
            if dump is not None:
                dump.append(
                    residue_row(
                        point,
                        law,
                        previous_map,
                        previous_force,
                        normal_map,
                        residual,
                        increment,
                        self.kernels,
                        reverse=reverse,
                        endpoint_work=endpoint_work,
                        eroded=eroded,
                        neighbors=neighbors,
                    )
                )
            self.add_pair(
                point,
                law,
                relative=relative,
                tangent_map=tangent_map,
                spin=spin,
                normal_coefficient=kn,
                tangential_coefficient=tangent,
                work_residual=residual,
                reported_area=area,
                node_area=node_areas[point.node],
            )
            if pairs is not None:
                force = np.array(law.force, dtype=float)
                pairs.append(
                    (point.node, int(point.face), point.raw_penetration, force)
                    if reverse
                    else (
                        point.node,
                        int(point.face),
                        point.raw_penetration,
                        point.face_normal,
                        point.vertices,
                        point.weights,
                        area,
                        force,
                    )
                )

    def add_pair(
        self,
        point: "PreparedContactPoint",
        law: "ContactLawPoint",
        *,
        relative: npt.NDArray[np.float64],
        tangent_map: dict[int, npt.NDArray[np.float64]] | None,
        spin: tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
        normal_coefficient: float,
        tangential_coefficient: float,
        work_residual: float,
        reported_area: float,
        node_area: float,
    ) -> None:
        if (
            not point.new
            and point.previous_face is not None
            and int(point.previous_face) != int(point.face)
        ):
            self.switches += 1
            self.switch_residual += work_residual
        self.friction_power += law.dissipation / self.dt
        self.friction_dissipation += law.dissipation
        if self.friction_samples is not None:
            self.friction_samples.append(
                law.returned_slip_magnitude if law.sliding else law.trial_slip_magnitude
            )
        self.normal_moment += self.kernels.cross3(relative, law.total_normal * point.normal)
        if tangent_map is None:
            self.tangent_moment += self.kernels.cross3(relative, law.friction)
        else:
            for node, force in tangent_map.items():
                self.tangent_moment += self.kernels.cross3(
                    self.coordinates[node] - point.position, force
                )
        if tangent_map is None:
            self.forces.append(
                point.node, point.vertices, point.weights, law.force, law.history_force
            )
        else:
            self.forces.append_nodal(
                point.node,
                point.vertices,
                point.weights,
                law.total_normal * point.normal,
                law.spring * point.normal,
                tangent_map,
            )
        self.bounds.add_pair(
            point,
            law,
            normal_coefficient=normal_coefficient,
            tangential_coefficient=tangential_coefficient,
            spin=spin,
            complete_bounds=self.geometry.complete_bounds,
        )
        self.total_area += reported_area
        self.total_area_node += float(node_area)
        self.max_penetration = _evidence_max(self.max_penetration, point.raw_penetration)
        self.max_traction = max(self.max_traction, law.total_normal / max(reported_area, 1e-30))
        self.active_nodes.add(int(point.node))
        self.count += 1
        self.damping_power += float(law.normal_damping_force) * abs(law.normal_speed)


def _frame_dot(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    return ((0.0 + float(a[0]) * float(b[0])) + float(a[1]) * float(b[1])) + float(a[2]) * float(
        b[2]
    )


def material_frame(
    vertices: Sequence[int | np.int64] | npt.NDArray[np.int64],
    coordinates: npt.NDArray[np.float64],
    increment: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Objective face triad from a retained cyclic material ordering.

    Quads use the centre parametric tangent, other faces the first edge.
    The other rows are its in-plane perpendicular and the polygon area
    normal. No world-axis fallback: collapsed frames refuse. Subtract the
    origin before the area sum to avoid translation cancellation.
    """
    indices = np.asarray(vertices)
    points = np.asarray(coordinates)[indices].copy()
    if increment is not None:
        points -= np.asarray(increment)[indices]
    points -= points[0].copy()
    area = np.zeros(3)
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        area += np.cross(a, b)
    length = _newell_area_norm(area, math.sqrt(_frame_dot(area, area)))
    edge2 = max(_frame_dot(v, v) for v in points)
    if not math.isfinite(length) or length <= 64.0 * np.finfo(float).eps * edge2:
        raise ValueError("degenerate contact material frame")
    normal = area / length
    direction = 0.25 * (points[1] + (points[2] - points[3])) if len(points) == 4 else points[1]
    edge = direction - _frame_dot(direction, normal) * normal
    length = math.sqrt(_frame_dot(edge, edge))
    if not math.isfinite(length) or length <= 64.0 * np.finfo(float).eps * math.sqrt(edge2):
        raise ValueError("degenerate contact material frame edge")
    tangent = edge / length
    return np.array([tangent, np.cross(normal, tangent), normal])


def rotate_material(
    vector: npt.NDArray[np.float64],
    previous: npt.NDArray[np.float64],
    current: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Apply Q_current Q_previous^T, retaining the no-motion arithmetic."""
    if np.array_equal(previous, current):
        return np.array(vector, copy=True)
    out = np.zeros(3)
    for a, b in zip(previous, current):
        component = _frame_dot(a, vector)
        out += component * b
    return out


def _positive_sum_up(a: float, b: float) -> float:
    if a == 0.0:
        return float(b)
    if b == 0.0:
        return float(a)
    out = math.nextafter(float(a) + float(b), math.inf)
    if not math.isfinite(out):
        raise ValueError("nonfinite contact operator bound")
    return out


def _positive_product_up(a: float, b: float) -> float:
    if a == 0.0 or b == 0.0:
        return 0.0
    out = math.nextafter(float(a) * float(b), math.inf)
    if not math.isfinite(out):
        raise ValueError("nonfinite contact operator bound")
    return out


def _norm_upper(values: npt.ArrayLike) -> float:
    """Return an outward Euclidean/Frobenius norm of the coefficients."""
    values = np.asarray(values).ravel()
    scale = max((abs(float(x)) for x in values), default=0.0)
    if not math.isfinite(scale):
        raise ValueError("nonfinite contact operator")
    if scale == 0.0:
        return 0.0
    total = 0.0
    for x in values:
        if x == 0.0:
            continue
        q = math.nextafter(abs(float(x)) / scale, math.inf)
        total = _positive_sum_up(total, _positive_product_up(q, q))
    return _positive_product_up(scale, math.nextafter(math.sqrt(total), math.inf))


def material_spin_jacobian(
    vertices: tuple[int, ...],
    coordinates: npt.NDArray[np.float64],
    frame: npt.NDArray[np.float64] | None = None,
) -> tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Analytic spin of the ordered material_frame: omega=sum B_j v_j.

    Cache by ordered anchors in one evaluation. Its Frobenius envelope is
    objective in real arithmetic. No derivative/FD is added to persistent
    state.
    """
    vertices = tuple(int(v) for v in vertices)
    frame = material_frame(list(vertices), coordinates) if frame is None else frame
    t, b, n = frame
    points = np.asarray(coordinates)[list(vertices)].copy()
    points -= points[0].copy()
    area = np.zeros(3)
    for x, y in zip(points, np.roll(points, -1, axis=0)):
        area += np.cross(x, y)
    length = _newell_area_norm(area, math.sqrt(_frame_dot(area, area)))
    e = 0.25 * (points[1] + (points[2] - points[3])) if len(vertices) == 4 else points[1]
    edge = e - _frame_dot(e, n) * n
    edge_length = math.sqrt(_frame_dot(edge, edge))
    coeff = (
        (-0.25, 0.25, 0.25, -0.25)
        if len(vertices) == 4
        else (-1.0, 1.0, *([0.0] * (len(vertices) - 2)))
    )
    spin = np.empty((len(vertices), 3, 3))
    for j, c in enumerate(coeff):
        delta = points[(j + 1) % len(points)] - points[(j - 1) % len(points)]
        for k in range(3):
            direction = np.zeros(3)
            direction[k] = 1.0
            da = np.cross(direction, delta)
            dn = (da - _frame_dot(da, n) * n) / length
            de = c * direction
            da = de - _frame_dot(de, n) * n - _frame_dot(n, e) * dn - _frame_dot(dn, e) * n
            dt = (da - _frame_dot(da, t) * t) / edge_length
            spin[j, :, k] = np.cross(n, dn) + _frame_dot(b, dt) * n
    if not np.all(np.isfinite(spin)):
        raise ValueError("nonfinite contact frame spin")
    return vertices, spin, np.array([_norm_upper(row) for row in spin])


def nodal_tangent_map(
    kernels: "ContactKernels",
    node: int,
    vertices: list[int | np.int64],
    weights: npt.NDArray[np.float64],
    traction: npt.NDArray[np.float64],
    relative: npt.NDArray[np.float64],
    spin: tuple[tuple[int, ...], npt.NDArray[np.float64], npt.NDArray[np.float64]],
) -> dict[int, npt.NDArray[np.float64]]:
    """Return the adjoint of continuous corotational slip."""
    out: dict[int, npt.NDArray[np.float64]] = kernels.pair_force_map(
        node, vertices, weights, traction
    )
    moment = kernels.cross3(relative, traction)
    anchors, matrices, _ = spin
    for anchor, matrix in zip(anchors, matrices):
        correction = np.array([-_frame_dot(matrix[:, k], moment) for k in range(3)])
        out[anchor] = out[anchor] + correction
    return out


def _block_quad(b: npt.NDArray[np.float64], n: npt.NDArray[np.float64]) -> float:
    """Return n^T B n for a symmetric block (xx, yy, zz, xy, yz, xz)."""
    n0, n1, n2 = float(n[0]), float(n[1]), float(n[2])
    bx = (float(b[0]) * n0 + float(b[3]) * n1) + float(b[5]) * n2
    by = (float(b[3]) * n0 + float(b[1]) * n1) + float(b[4]) * n2
    bz = (float(b[5]) * n0 + float(b[4]) * n1) + float(b[2]) * n2
    return (n0 * bx + n1 * by) + n2 * bz


def _element_extent(
    eb: "ElementBlocks", e: int, n: npt.NDArray[np.float64], reference: npt.NDArray[np.float64]
) -> float:
    """Return the element's width along n from its reference vertices."""
    n0, n1, n2 = float(n[0]), float(n[1]), float(n[2])
    vertices = eb.el_verts[int(eb.el_ptr[e]) : int(eb.el_ptr[e + 1])]
    origin = reference[int(vertices[0])]
    lo = hi = 0.0
    for v in vertices:
        x = reference[int(v)]
        p = ((float(x[0]) - float(origin[0])) * n0 + (float(x[1]) - float(origin[1])) * n1) + (
            float(x[2]) - float(origin[2])
        ) * n2
        lo = min(lo, p)
        hi = max(hi, p)
    width = hi - lo
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("nodal contact: a reference element has no finite directional extent")
    return width


def nodal_contact_scale(
    eb: "ElementBlocks",
    node_D: npt.NDArray[np.float64],
    active: npt.NDArray[np.float64] | None,
    slave: int,
    nc: npt.NDArray[np.float64],
    slave_loop: list[int],
    master_loop: list[int | np.int64],
    master_el: int,
    coordinates: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
) -> tuple[float, ...]:
    """Return the representative scale of a nodal pair at its BIRTH.

    From unique incident volume elements (surface.ElementBlocks; reference
    blocks, rotated objectively):
      n_s = nc in the slave's reference frame (material_frame of the slave
            node's first share-table face, current -> reference);
            K_s = n_s^T D_s n_s, D_s the node's assembled block over its
            active incident elements;
      A_s = sum over those elements of V_e / extent_e(n_s) (each element's
            cross-section normal to n_s);
      n_m = nc in the master face's reference frame;
            rho_m = n_m^T Dbar n_m / (V / extent(n_m)) of the master face's
            owner element (Dbar its mean vertex block).
    setup.nodal_pair_stiffness forms
    K_0 = K_s rho_m / (K_s / A_s + rho_m) = series(K_s, rho_m A_s): the
    slave's nodal diagonal stiffness in series with the master's stiffness
    per unit area over the slave's support. Objective (exact for a rigid
    motion; under deformation an objective frame choice);
    K_s <= lambda_max(D_s).
    Returns (K_s [N/m], A_s [m^2], master_stiffness_per_area [N/m^3]);
    the last value is the rho_m above, not material mass density.
    """
    n_s = rotate_material(
        nc, material_frame(slave_loop, coordinates), material_frame(slave_loop, reference)
    )
    K_s = _block_quad(node_D[slave], n_s)
    A_s = 0.0
    for k in eb.node_ent[int(eb.node_ptr[slave]) : int(eb.node_ptr[slave + 1])]:
        e = int(eb.ent_el[k])
        if active is None or float(active[e]) > 0.0:
            A_s += float(eb.el_vol[e]) / _element_extent(eb, e, n_s, reference)
    n_m = rotate_material(
        nc, material_frame(master_loop, coordinates), material_frame(master_loop, reference)
    )
    master_stiffness_per_area = _block_quad(eb.el_dbar[master_el], n_m) / (
        float(eb.el_vol[master_el]) / _element_extent(eb, master_el, n_m, reference)
    )
    return K_s, A_s, master_stiffness_per_area


def corotated_increment(
    anchors: list[int | np.int64] | npt.NDArray[np.int64],
    coordinates: npt.NDArray[np.float64],
    increment: npt.NDArray[np.float64],
    relative: npt.NDArray[np.float64],
    displacement: npt.NDArray[np.float64],
    *,
    history: "FrictionIncrementData | None" = None,
    previous_coordinates: npt.NDArray[np.float64] | None = None,
    previous_relative: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return the completed relative increment in the corotated frame.

    Original endpoint callers supply previous_coordinates and
    previous_relative; increment-only callers retain their explicit
    completed-increment semantics. Returns (increment, current frame).
    """
    current = material_frame(anchors, coordinates)
    if previous_coordinates is None:
        if previous_relative is not None:
            raise ValueError("original previous relative geometry needs its endpoint coordinates")
        previous = material_frame(anchors, coordinates, increment)
        old_relative = None
    else:
        if previous_relative is None:
            raise ValueError("original previous endpoint needs its matching relative geometry")
        previous = material_frame(anchors, previous_coordinates)
        old_relative = previous_relative
    if history is not None:
        history.previous_frame = previous
    if np.array_equal(previous, current):
        return displacement, current
    if old_relative is None:
        old_relative = relative - displacement
    return relative - rotate_material(old_relative, previous, current), current


def objective_swept(
    normal: npt.NDArray[np.float64],
    anchors: list[int | np.int64],
    coordinates: npt.NDArray[np.float64],
    increment: npt.NDArray[np.float64],
    relative: npt.NDArray[np.float64],
    displacement: npt.NDArray[np.float64],
    *,
    previous_coordinates: npt.NDArray[np.float64] | None = None,
    previous_relative: npt.NDArray[np.float64] | None = None,
) -> float:
    """Return the passive law's objective swept approach, -n_c · du_obj."""
    return float(
        -np.dot(
            normal,
            corotated_increment(
                anchors,
                coordinates,
                increment,
                relative,
                displacement,
                previous_coordinates=previous_coordinates,
                previous_relative=previous_relative,
            )[0],
        )
    )


def aligned_history_weights(
    vertices: list[int | np.int64],
    old_vertices: npt.NDArray[np.int64],
    old_weights: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Align accepted weights by physical identity, never from force."""
    ids = tuple(int(v) for v in vertices)
    prior = tuple(int(v) for v in old_vertices)
    w = _partition_weights(old_weights)
    if (
        len(set(ids)) != len(ids)
        or len(set(prior)) != len(prior)
        or len(ids) != len(prior)
        or set(ids) != set(prior)
        or w is None
        or w.shape != (len(prior),)
    ):
        raise ValueError("same-facet friction lost accepted weight authority")
    lookup = dict(zip(prior, w))
    return np.array([lookup[v] for v in ids], dtype=float)


def objective_pair_kinematics(
    vertices: list[int | np.int64],
    coordinates: npt.NDArray[np.float64],
    increment: npt.NDArray[np.float64],
    relative: npt.NDArray[np.float64],
    displacement: npt.NDArray[np.float64],
    slip: npt.NDArray[np.float64],
    normal: npt.NDArray[np.float64] | None,
    history_frame: tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]] | None,
    *,
    history: "FrictionIncrementData | None" = None,
    old_weights: npt.NDArray[np.float64] | None = None,
    weights: npt.NDArray[np.float64] | None = None,
    previous_coordinates: npt.NDArray[np.float64] | None = None,
    previous_relative: npt.NDArray[np.float64] | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64] | None,
    tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]],
]:
    """Transport spring and interval separately; never rotate work maps.

    A transferred spring retains its old face's material ordering until
    this evaluation commits. This avoids spurious spin at a face/parameter
    switch. Eligible unchanged-facet intervals average accepted/current
    weights on corotated nodal increments. Lifecycle callers retain the
    current-only rule. An optional FrictionIncrementData output retains
    derivative authority for the prepared pair; the return interface is
    unchanged.
    """
    vertex_ids = np.asarray(vertices, dtype=np.int64)
    # A closest-point routine may rotate/reverse its cyclic ordering.
    # Preserve the material anchor even under shear; only a different face
    # re-anchors.
    anchors = (
        np.asarray(history_frame[0], dtype=np.int64)
        if history_frame is not None and set(history_frame[0]) == set(vertex_ids)
        else vertex_ids
    )
    if history is not None:
        history.anchors = None
        history.old_weights = None
        history.current_displacement = None
    corotated, current = corotated_increment(
        anchors,
        coordinates,
        increment,
        relative,
        displacement,
        history=history,
        previous_coordinates=previous_coordinates,
        previous_relative=previous_relative,
    )
    if old_weights is not None:
        if history_frame is None or not np.array_equal(history_frame[0], anchors):
            raise ValueError("same-facet friction lost its accepted material frame")
        # The producer already validated/aligned accepted weights before
        # its engagement update. Keep that authority rather than aligning
        # twice.
        prior = np.asarray(old_weights, dtype=float)
        now_weights = np.asarray(weights, dtype=float)
        if (
            prior.shape != vertex_ids.shape
            or now_weights.shape != prior.shape
            or not np.isfinite(prior).all()
            or not np.isfinite(now_weights).all()
        ):
            raise ValueError("same-facet friction requires matching current weights")
        previous = (
            history.previous_frame
            if history is not None
            else material_frame(anchors, coordinates, increment)
            if previous_coordinates is None
            else material_frame(anchors, previous_coordinates)
        )
        if previous is None:
            raise ValueError("same-facet friction requires a previous material frame")
        origin = int(anchors[0])
        correction = np.zeros(3)
        for node, before, after in zip(vertex_ids, prior, now_weights):
            edge = np.asarray(coordinates[node]) - np.asarray(coordinates[origin])
            if previous_coordinates is None:
                delta = np.asarray(increment[node]) - np.asarray(increment[origin])
                ell = (
                    delta
                    if np.array_equal(previous, current)
                    else edge - rotate_material(edge - delta, previous, current)
                )
            else:
                old_edge = np.asarray(previous_coordinates[node]) - np.asarray(
                    previous_coordinates[origin]
                )
                ell = (
                    edge - old_edge
                    if np.array_equal(previous, current)
                    else edge - rotate_material(old_edge, previous, current)
                )
            correction += (float(after) - float(before)) * ell
        if history is not None:
            history.old_weights = prior
            history.current_displacement = np.array(corotated, copy=True)
        if np.any(correction):
            corotated = corotated + 0.5 * correction
    if history_frame is not None:
        old_anchors, basis = history_frame
        if history is not None and not np.array_equal(old_anchors, anchors):
            history.anchors = np.asarray(old_anchors, dtype=np.int64).copy()
        end = (
            current
            if np.array_equal(old_anchors, anchors)
            else material_frame(old_anchors, coordinates)
        )
        slip = rotate_material(slip, basis, end)
        normal = None if normal is None else rotate_material(normal, basis, end)
    elif np.any(slip):
        raise ValueError("nonzero contact slip history requires its material frame")
    return corotated, slip, normal, (anchors.copy(), current)


def norm3_scaled(vector: npt.NDArray[np.float64]) -> float:
    """Return the Euclidean 3-norm, scaled in the exceptional range."""
    value = float(np.linalg.norm(vector))
    if not math.isfinite(value) or value < math.sqrt(np.finfo(float).tiny):
        return math.hypot(float(vector[0]), float(vector[1]), float(vector[2]))
    return value


def friction_bound_coupled(
    friction: npt.NDArray[np.float64],
    sliding: bool,
    *,
    spring: float,
    total_normal: float,
    area: float,
    mu: float,
    tau_max: float,
    use_tau: bool,
    spring_only: bool,
    speculative: bool = False,
) -> bool:
    """Include the Coulomb-yield load derivative; the return is unchanged.

    A sticking returned force is the elastic trial force. Its outward
    stored-coefficient norm covers yield despite norm-reduction rounding,
    including the zero-radius apex. A strictly smaller fixed traction cap
    has no normal-load derivative; sliding/speculative calls retain their
    existing envelope.
    """
    if sliding or speculative:
        return True
    if mu <= 0.0:
        return False
    load = spring if spring_only else total_normal
    radius = mu * load
    # Classify only a certified separation. Rounded products/norms at a
    # tied cap or a yield boundary must retain the adjacent Coulomb
    # derivative.
    radius_lower = 0.0 if load == 0.0 else max(0.0, math.nextafter(radius, -math.inf))
    if use_tau:
        fixed_upper = (
            0.0 if tau_max == 0.0 or area == 0.0 else math.nextafter(tau_max * area, math.inf)
        )
        if fixed_upper < radius_lower:
            return False
    return _norm_upper(friction) >= radius_lower


def spring_energy(kt: float, area: float, slip: npt.NDArray[np.float64]) -> float:
    """Return the quadratic spring energy, scaling exceptional products."""
    # Halving a tiny stiffness can lose precision before area rescales it.
    half_kt = 0.5 * kt
    coefficient = half_kt * area
    square = float(np.dot(slip, slip))
    energy = coefficient * square
    tiny = np.finfo(float).tiny
    if (
        math.isfinite(energy)
        and energy >= tiny
        and half_kt >= tiny
        and math.isfinite(coefficient)
        and coefficient >= tiny
        and math.isfinite(square)
        and square >= tiny
    ):
        return energy
    scale = max(abs(float(x)) for x in slip)
    # A component maximum can hide a NaN even when the norm is invalid.
    if math.isnan(square) or not (
        math.isfinite(kt) and math.isfinite(area) and math.isfinite(scale)
    ):
        return energy
    if kt == 0.0 or area == 0.0 or scale == 0.0:
        return 0.0
    direction = slip / scale
    mk, ek = math.frexp(kt)
    ma, ea = math.frexp(area)
    ms, es = math.frexp(scale)
    value = ((((0.5 * mk) * ma) * ms) * ms) * _frame_dot(direction, direction)
    try:
        return math.ldexp(value, ek + ea + 2 * es)
    except OverflowError:
        return math.inf


def _friction_radial_return(
    elastic: npt.NDArray[np.float64], trial: npt.NDArray[np.float64], limit: float, magnitude: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """Apply one dimensionless contraction to force and stored spring.

    The exceptional exponent form also retains representable vector outputs
    when the contraction itself underflows or the finite force's norm
    overflows.
    """
    if limit == 0.0:
        return elastic * 0.0, trial * 0.0, 0.0
    if math.isfinite(magnitude):
        fraction = limit / magnitude
        if fraction >= np.finfo(float).tiny:
            return elastic * fraction, trial * fraction, fraction
        denominator, exponent = math.frexp(magnitude)
    else:
        scale = max(abs(float(x)) for x in elastic)
        if not math.isfinite(scale):
            return (
                elastic * 0.0,
                trial * 0.0,
                0.0,
            )  # retain nonfinite-force failure without a new exception
        direction = elastic / scale
        denominator, exponent = math.frexp(scale)
        denominator *= math.sqrt(_frame_dot(direction, direction))
    numerator, power = math.frexp(limit)
    factor, power = numerator / denominator, power - exponent
    fraction = math.ldexp(factor, power)
    if fraction >= 1.0:
        return elastic.copy(), trial.copy(), 1.0
    if fraction >= np.finfo(float).tiny:
        return elastic * fraction, trial * fraction, fraction

    def scaled(vector: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        result = np.empty(3)
        for j, value in enumerate(vector):
            mantissa, exponent = math.frexp(float(value))
            result[j] = math.ldexp(mantissa * factor, exponent + power)
        return result

    return scaled(elastic), scaled(trial), fraction


def law_batch(
    normal: npt.NDArray[np.float64],
    velocity: npt.NDArray[np.float64],
    displacement: npt.NDArray[np.float64],
    slip0: npt.NDArray[np.float64],
    normal0: npt.NDArray[np.float64],
    has_normal0: npt.NDArray[np.int64],
    fields: npt.NDArray[np.float64],
    kn: float,
    cn: float,
    kt: float,
    sigma_cap: float,
    mu: float,
    tau_max: float,
    use_tau: bool,
    spring_only: bool,
) -> "ContactLawBatch":
    """Apply reference normal law and scale-free scalar Coulomb projection.

    fields[:, :] = penetration [m], coefficient carrier, admitted interval
    fraction, prior cap. Production nodal calls use carrier=K_n [N/m],
    kn=1, kt=K_t/K_n and cn=c_n/K_n [s]; thus kn*area*pen is a normal force
    [N] and cn*area is c_n [N s/m]. The slot name ``area`` does not denote
    the reported tributary area A_s [m^2]. Input vectors are copied per
    lane to preserve the established fresh-vector NumPy/BLAS reduction
    contract independently of packed-row alignment.

    """
    count = len(fields)
    scalars, vectors = np.empty((count, len(SCALARS))), np.empty((count, len(VECTORS), 3))
    for i in range(count):
        n, v, du, old = [
            np.array(a[i], dtype=float) for a in (normal, velocity, displacement, slip0)
        ]
        ns = n
        previous = np.array(normal0[i], dtype=float) if has_normal0[i] else None
        pen, area, fraction, prior_cap = map(float, fields[i])
        spring, normal_damping_coefficient = kn * pen * area, cn * area
        vn = float(np.dot(v, n))
        normal_damping_force = max(0.0, float(normal_damping_coefficient * -vn))
        uncapped = sigma_cap == math.inf
        cap = 0.0 if uncapped else sigma_cap * area
        capped = not uncapped and spring > cap
        if capped:
            spring = cap
        potential_used = not uncapped and (capped or bool(prior_cap))
        potential = area * cap_potential_density(kn, sigma_cap, pen) if potential_used else 0.0
        if not uncapped:
            normal_damping_force = min(normal_damping_force, max(0.0, cap - spring))
        total = spring + normal_damping_force
        tangent = (du - float(np.dot(du, ns)) * ns) * fraction
        transported = slip_transport(old, previous, ns)
        trial = transported + tangent
        initial_slip_norm2, transported_slip_norm2 = (
            float(np.dot(old, old)),
            float(np.dot(transported, transported)),
        )
        elastic = -kt * area * trial
        magnitude = norm3_scaled(elastic)
        limit = mu * (spring if spring_only else total)
        if use_tau:
            limit = min(limit, tau_max * area)
        sliding = magnitude > limit
        trial_slip_magnitude = norm3_scaled(trial)
        if sliding:
            friction, returned, radial_fraction = _friction_radial_return(
                elastic, trial, limit, magnitude
            )
        else:
            friction, returned, radial_fraction = elastic, trial, 1.0
        returned_slip_magnitude = norm3_scaled(returned) if sliding else trial_slip_magnitude
        friction_magnitude = norm3_scaled(friction) if sliding else 0.0
        dissipation = (
            friction_magnitude * ((1.0 - radial_fraction) * trial_slip_magnitude)
            if friction_magnitude != 0.0
            else 0.0
        )
        energy = spring_energy(kt, area, returned)
        scalars[i] = (
            spring,
            normal_damping_coefficient,
            vn,
            normal_damping_force,
            total,
            capped,
            potential,
            potential_used,
            trial_slip_magnitude,
            returned_slip_magnitude,
            sliding,
            dissipation,
            initial_slip_norm2,
            transported_slip_norm2,
            energy,
        )
        vectors[i] = (
            tangent,
            transported,
            returned,
            friction,
            total * n + friction,
            spring * n + friction,
        )
    return ContactLawBatch(scalars, vectors)


def damping_norm_bound(coefficient: float, mu: float, sliding: bool, spring_only: bool) -> float:
    """Return the fixed-geometry velocity derivative norm.

    Normal and friction outputs are orthogonal (factor hypot(1, mu)).
    Spring-only friction and sticking have no such velocity coupling.
    """
    if spring_only or not sliding:
        return float(coefficient)
    return float(coefficient) * math.hypot(1.0, float(mu))


def normal_averaged_drive(
    displacement: npt.NDArray[np.float64],
    previous: npt.NDArray[np.float64] | None,
    normal: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return the private established-facet forcing, not the normal drive.

    The scalar law projects this vector onto the endpoint slip plane. Its
    result is the average of the endpoint projection and old-to-new normal
    transport of the same accepted/current-weight corotated increment.
    Projection/antipodal fallbacks retain their exact prior input.
    """
    if previous is None:
        return displacement
    if np.array_equal(previous, normal):
        return displacement
    d = np.array(displacement, dtype=float)
    n0, n = np.array(previous, dtype=float), np.array(normal, dtype=float)
    axis = np.cross(n0, n)
    sine, cosine = float(np.linalg.norm(axis)), float(np.dot(n0, n))
    if sine < 1e-12 or cosine < -0.999999:
        return displacement
    k = axis / sine
    correction = (
        (cosine - 1.0) * d + sine * np.cross(k, d) + (1.0 - cosine) * k * float(np.dot(k, d))
    )
    drive: npt.NDArray[np.float64] = d + 0.5 * correction
    return drive


def evaluate_prepared(
    points: "list[PreparedContactPoint]",
    *,
    cfg: "Config",
    kernels: "ContactKernels",
    kt: float,
    kn: float | None = None,
    cn: float | None = None,
    sigma_cap: float | None = None,
    tau_max: float | None = None,
    mass: npt.NDArray[np.float64] | None = None,
) -> Iterator[tuple[PreparedContactPoint, ContactLawPoint]]:
    """Bound transient numerical buffers, retaining canonical pair order.

    Compatibility keywords retain existing direct callers. The admitted
    nodal law uses a unit normal multiplier (kn=1), per-episode damping, no
    traction cap and no mass-dependent force; only kt enters from those
    coefficient arguments.
    """
    from imppy.contact.setup import require_nodal_contact

    require_nodal_contact(cfg)
    for point in points:
        # The packed law takes the damping time factor cn=c_n/K_n [s]. Each
        # episode supplies its own coefficient; native production batches
        # the points.
        if point.normal_damping_coefficient is None:
            raise ValueError("prepared nodal contact requires its damping coefficient")
        damping_time_factor = float(point.normal_damping_coefficient) / float(
            point.normal_stiffness
        )
        normal, velocity, du, slip = (
            np.asarray([getattr(point, key)])
            for key in ("normal", "velocity", "displacement", "slip0")
        )
        previous = np.asarray([np.zeros(3) if point.normal0 is None else point.normal0])
        has_previous = np.asarray([point.normal0 is not None], dtype=np.int64)
        fields = np.asarray(
            [
                (
                    point.penetration,
                    point.normal_stiffness,
                    (1.0 - point.onset_tau) if point.new else 1.0,
                    point.previous_cap,
                )
            ],
            dtype=float,
        )
        if point.history is not None and point.history.old_weights is not None:
            du[0] = normal_averaged_drive(point.displacement, point.normal0, normal[0])
        result = kernels.contact_law_batch(
            normal,
            velocity,
            du,
            slip,
            previous,
            has_previous,
            fields,
            1.0,
            damping_time_factor,
            kt,
            math.inf,
            cfg.scenario.mu_fric,
            0.0,
            False,
            cfg.contact.friction_use_spring_only,
        )
        law = result.point(0)
        if point.removal_event:
            if damping_time_factor != 0.0 or np.any(point.displacement != 0.0):
                raise ValueError(
                    "material removal transfer needs its zero-motion zero-damping contract"
                )
            law = replace(law, dissipation=0.0)
        yield point, law


def scatter_pair_forces(
    nodes: npt.NDArray[np.int64],
    offsets: npt.NDArray[np.int64],
    vertices: npt.NDArray[np.int64],
    weights: npt.NDArray[np.float64],
    forces: npt.NDArray[np.float64],
    histories: npt.NDArray[np.float64],
    force: npt.NDArray[np.float64],
    history: npt.NDArray[np.float64],
) -> None:
    nv = len(force) // 3
    for i, node in enumerate(nodes):
        for c in range(3):
            force[node + c * nv] += forces[i, c]
            history[node + c * nv] += histories[i, c]
        for j in range(offsets[i], offsets[i + 1]):
            for c in range(3):
                force[vertices[j] + c * nv] -= weights[j] * forces[i, c]
                history[vertices[j] + c * nv] -= weights[j] * histories[i, c]


def evaluate_local(
    extension: ModuleType,
    requests: list[dict[str, Any]],
    state: "ContactState",
    parameters: dict[str, float],
    coordinates: npt.NDArray[np.float64],
    velocity: npt.NDArray[np.float64],
    displacement: npt.NDArray[np.float64],
    mass: npt.NDArray[np.float64],
) -> dict[str, object]:
    """Evaluate the serial native transaction with persistent history.

    ``requests`` are the direction mappings assembled by contact.operator:
    search/topology, slave node IDs and measures, nodal volume support and
    optional feature evidence. ``parameters`` carries the resolved law,
    time, publication and preparation controls. Coordinates/displacement
    use (n,3) vertex rows; velocity uses three component-major blocks of n;
    mass is a flat nodal array (at least n values). All floating buffers
    are binary64. The binding's contact_step comment documents key groups,
    publication modes and transaction ownership.
    """
    from imppy.contact import geometry
    from imppy.contact.state import ContactStepAccum, native_history

    persistent = native_history(state, extension)
    result = extension.contact_step(
        state,
        requests,
        dict(parameters, native_trackers=True),
        coordinates,
        velocity,
        displacement,
        mass,
        persistent,
    )
    if not isinstance(result, dict):
        raise TypeError("native contact step must return a dictionary")
    if "exposed_requests" in result:
        # An uncommitted search request has no completed law diagnostics.
        return result
    for key, value in result.pop("cp").items():
        if key in ("cert_boxes_max", "gain_max"):
            geometry._CP_STATS[key] = max(geometry._CP_STATS[key], value)
        else:
            geometry._CP_STATS[key] += value
    for key, value in result.pop("fd").items():
        geometry._FD_STATS[key] += value
    if not parameters.get("published", False):
        result["_acc"] = ContactStepAccum(**result["_acc"])
    return result


def commit_pair_accounting(
    _point: "PreparedContactPoint",
    _law: "ContactLawPoint",
    state: "ContactState",
    _acc: "ContactStepAccum",
    du_contact: npt.NDArray[np.float64],
    kt_fric: float,
    kernels: "ContactKernels",
    *,
    tangent_map: dict[int, npt.NDArray[np.float64]] | None = None,
    endpoint_work: Callable[..., Any] | None = None,
) -> tuple[dict[int, npt.NDArray[np.float64]], float, float, float]:
    """Publish the same energy/history law in either contact direction.

    Normal and tangential trapezoid residues are attributed in their
    original order. Search hints, onset selection and debug formatting
    belong to callers.
    """
    s_node, best_mel_idx = _point.node, _point.face
    verts, sf_weights, nc = _point.vertices, _point.weights, _point.normal
    pen, normal_stiffness = _point.penetration, _point.normal_stiffness
    _truly_new_fwd, _g_old_fwd = _point.new, _point.old_gap
    fn, _cap_now_f = _law.spring, _law.capped
    _engage, _normal_force_prev = state.engage, state.normal_force_prev
    _contact_slip_history, _slip_stored_E = state.slip_history, state.slip_stored_E
    _slip_normal, _ft_nodal_prev = state.slip_normal, state.ft_nodal_prev
    _normal_map = kernels.pair_force_map(s_node, verts, sf_weights, fn * nc)
    _old_normal_energy = float(_engage["E"].get(s_node, 0.0)) if _point.removal_event else None
    _E_pot_f = _law.potential if _law.potential_used else None
    # the normal endpoint-rule difference 1/2 |dF · du|, from the booking's
    # own operands, read before pair_energy_update replaces the previous
    # endpoint map (imppy/contact/cpp/execution.hpp commit)
    if endpoint_work is None:
        _absorb_prev = -0.5 * kernels.nodal_work(
            _normal_force_prev.get(int(s_node), {}), du_contact
        )
        _absorb_cur = -0.5 * kernels.nodal_work(_normal_map, du_contact)
        _acc.trunc_abs += abs(_absorb_cur - _absorb_prev)
    else:
        _acc.trunc_abs += abs(
            endpoint_work(_normal_force_prev.get(int(s_node), {}), _normal_map, difference=True)
        )
    (_rw_f, _rs_f) = pair_energy_update(
        _engage,
        _normal_force_prev,
        s_node,
        fn,
        _g_old_fwd,
        pen,
        _normal_map,
        du_contact,
        E_new=_E_pot_f,
        nodal_work=kernels.nodal_work,
        endpoint_work=endpoint_work,
    )
    _normal_loss = 0.0
    if _old_normal_energy is not None:
        _new_normal_energy = float(_engage["E"][s_node])
        if not all(math.isfinite(v) and v >= 0.0 for v in (_old_normal_energy, _new_normal_energy)):
            raise ValueError("material removal needs finite nonnegative normal storage")
        if not _truly_new_fwd:
            _normal_loss = max(0.0, _old_normal_energy - _new_normal_energy)
        _acc.deletion_E += _normal_loss
    _engage["cap"][s_node] = bool(_cap_now_f)
    if _truly_new_fwd:
        _acc.onset_weight += _rw_f
        _acc.onset_gross += abs(_rw_f)
        _acc.onset_weight_n += _rw_f
    else:
        _acc.weight_remark += _rw_f
        _acc.weight_remark_n += _rw_f
        _gross = abs(_rw_f - _normal_loss) + abs(_rs_f) if _point.removal_event else abs(_rw_f)
        _acc.weight_gross += _gross
        _acc.weight_gross_n += _gross
    _acc.area_remark += _rs_f
    _acc.area_gross += abs(_rs_f)
    kt_pass = kt_fric
    slip_key = (s_node, best_mel_idx)
    (_s_tr, du_tan_vec) = (_law.transported, _law.tangent_increment)
    _contact_slip_history[slip_key] = _law.slip
    (_s0n2, _strn2) = (_law.initial_slip_norm2, _law.transported_slip_norm2)
    if _strn2 < _s0n2 * (1.0 - 1e-10):
        _acc.transport_fallback_n += 1
        _acc.transport_loss += 0.5 * kt_pass * normal_stiffness * (_s0n2 - _strn2)
    ft_vec = _law.friction
    _dD = _law.dissipation
    _E_t_old = _slip_stored_E.get(slip_key, 0.0)
    _ft_prev_nodes = _ft_nodal_prev.get(slip_key, {})
    _ft_current_nodes = (
        kernels.pair_force_map(s_node, verts, sf_weights, ft_vec)
        if tangent_map is None
        else tangent_map
    )
    _s_ret_v = _contact_slip_history[slip_key]
    (_E_t, _r_t) = tangential_energy_update(
        kt_pass,
        normal_stiffness,
        _s_ret_v,
        _E_t_old,
        _ft_prev_nodes,
        _ft_current_nodes,
        du_contact,
        _dD,
        nodal_work=kernels.nodal_work,
        E_current=_law.energy,
        endpoint_work=endpoint_work,
    )
    _tangent_loss = 0.0
    _event_radial_loss = 0.0
    if _point.removal_event:
        if not all(math.isfinite(v) and v >= 0.0 for v in (_E_t_old, _E_t)):
            raise ValueError("material removal needs finite nonnegative tangential storage")
        _tangent_loss = max(0.0, _E_t_old - _E_t)
        _event_radial_loss = max(0.0, 0.5 * kt_pass * normal_stiffness * _strn2 - _E_t)
        _acc.deletion_E += _tangent_loss
    # the tangential endpoint-rule difference, using the same two nodal
    # works
    if endpoint_work is None:
        _acc.trunc_abs += 0.5 * abs(
            kernels.nodal_work(_ft_current_nodes, du_contact)
            - kernels.nodal_work(_ft_prev_nodes, du_contact)
        )
    else:
        _acc.trunc_abs += abs(endpoint_work(_ft_prev_nodes, _ft_current_nodes, difference=True))
    if _truly_new_fwd:
        _acc.onset_weight += _r_t
        _acc.onset_gross += abs(_r_t)
        _acc.onset_weight_t += _r_t
    else:
        _acc.weight_remark += _r_t
        _acc.weight_remark_t += _r_t
        _gross_t = abs(_r_t - _tangent_loss) if _point.removal_event else abs(_r_t)
        _acc.weight_gross += _gross_t
        _acc.weight_gross_t += _gross_t
        _acc.slip_kink += (
            -0.5 * float(np.dot(-(kt_pass * normal_stiffness) * _s_tr + ft_vec, du_tan_vec))
            - (_E_t - 0.5 * kt_pass * normal_stiffness * _strn2)
            - _dD
            - _event_radial_loss
        )
    _slip_stored_E[slip_key] = _E_t
    _slip_normal[slip_key] = np.array(
        nc, dtype=float
    )  # the committed closest-point normal, for next step's transport
    state.slip_frame[slip_key] = _point.frame
    _ft_nodal_prev[slip_key] = _ft_current_nodes
    return _normal_map, _rw_f, _rs_f, kt_pass


def transfer_pair_history(
    state: "ContactState",
    node: int,
    old_face: int,
    face: int,
    acc: "ContactStepAccum",
    displacement: npt.NDArray[np.float64],
    kernels: "ContactKernels",
    *,
    body_transfer: bool = False,
    removal_event: bool = False,
    endpoint_work: Callable[..., Any] | None = None,
) -> int:
    """Return the previous face and carry its stick spring across a switch.

    A tracker reset selects the highest stored energy, with the first
    spring winning ties. A body handoff fixes the choice at face -1.
    """
    if old_face < 0:
        keys = history_keys_for_node(state.slip_history, node)
        if not keys:
            return old_face
        pending = body_transfer or state.engage["face"].get(node) == -1
        if pending:
            primary = (node, -1)
            if primary not in keys:
                raise RuntimeError("body episode handoff lost its selected tangential history")
        else:
            primary = max(keys, key=lambda key: state.slip_stored_E.get(key, 0.0))
        old_face = int(primary[1])
        for key in keys:
            if key != primary:
                state.release_spring(
                    key,
                    acc,
                    displacement,
                    kernels,
                    removal_event=removal_event,
                    endpoint_work=endpoint_work,
                )

        if old_face < 0 and not pending:
            return old_face

    source, target = (node, old_face), (node, face)
    if source == target or source not in state.slip_history:
        return old_face
    if target in state.slip_history:
        # The destination keeps its spring. Close only the displaced one.
        state.release_spring(
            source,
            acc,
            displacement,
            kernels,
            removal_event=removal_event,
            endpoint_work=endpoint_work,
        )
    else:
        state.slip_history[target] = state.slip_history.pop(source)
        state.slip_stored_E[target] = state.slip_stored_E.pop(source, 0.0)
        for channel in (state.slip_normal, state.ft_nodal_prev, state.slip_frame):
            value = channel.pop(source, None)
            if value is not None:
                channel[target] = value
    return old_face


_OSCILLATOR_MIN_NORMAL = float(np.finfo(float).tiny)
_OSCILLATOR_MAX_INVERSE = 1.0 / _OSCILLATOR_MIN_NORMAL


def oscillator_step(
    stiffness: float, damping: float, mass: float, *, inverse_mass: float | None = None
) -> float:
    """Positive root of k*h*h + 2*c*h = 4*m, without damping cancellation.

    Zero mass is fixed outside this helper. A zero effective mass produced
    by unrepresentable inverse inertia gives a zero step (refusal by the
    controller). Keep the established operation order in the well-scaled,
    xi<=1 range.
    """
    return _oscillator_step(float(stiffness), float(damping), float(mass), inverse_mass, 0)


def _oscillator_step(
    k: float, c: float, m: float, inverse_mass: float | None, mass_shift: int
) -> float:
    """Solve with effective mass m * 2**mass_shift."""
    if not all(math.isfinite(v) and v >= 0.0 for v in (k, c, m)):
        raise ValueError("invalid contact oscillator coefficients")
    if m == 0.0:
        return 0.0
    if k == 0.0 and c == 0.0:
        return math.inf
    product = k * m
    frequency2 = k / m if inverse_mass is None else k * inverse_mass
    if (
        mass_shift == 0
        and math.isfinite(product)
        and product >= _OSCILLATOR_MIN_NORMAL
        and math.isfinite(frequency2)
        and frequency2 >= _OSCILLATOR_MIN_NORMAL
    ):
        xi = c / (2.0 * math.sqrt(product))
        if xi <= 1.0:
            return (2.0 / math.sqrt(frequency2)) * (math.sqrt(1.0 + xi * xi) - xi)
    # h = t * 2**exponent: keep both coefficients of a*t*t+2*b*t=4
    # bounded before solving. The separate undamped/damped time scales can
    # BOTH overflow even when their combined root is representable.
    mm, em = math.frexp(m)
    em += mass_shift
    mk, ek = math.frexp(k)
    mc, ec = math.frexp(c)
    exponent = (em - ek) // 2 if k else em - ec
    if c:
        exponent = min(exponent, em - ec)
    a = math.ldexp(mk / mm, ek + 2 * exponent - em) if k else 0.0
    b = math.ldexp(mc / mm, ec + exponent - em) if c else 0.0
    root = 4.0 / (math.sqrt(b * b + 4.0 * a) + b)
    try:
        return math.ldexp(root, exponent)
    except OverflowError:
        return math.inf  # The combined root itself is outside float64 range.


def pair_oscillator_step(
    node: int,
    vertices: Sequence[int | np.int64],
    weights: Sequence[float] | npt.NDArray[np.float64],
    mass: npt.NDArray[np.float64],
    stiffness: float,
    damping: float,
) -> float:
    """Return the oscillator step from the pair's reduced inverse mass."""
    ms = float(mass[node])
    if not math.isfinite(ms) or ms < 0.0:
        raise ValueError("invalid contact oscillator mass")
    inverse = 1.0 / ms if ms > 0.0 else 0.0
    for j, vertex in enumerate(vertices):
        mj = float(mass[vertex])
        if not math.isfinite(mj) or mj < 0.0:
            raise ValueError("invalid contact oscillator mass")
        if mj > 0.0:
            weight = float(weights[j])
            square = weight**2
            inverse += square / mj
            if square < _OSCILLATOR_MIN_NORMAL and weight != 0.0:
                inverse = math.inf  # Recompute before rounding away a nonzero weight.
    if _OSCILLATOR_MIN_NORMAL <= inverse <= _OSCILLATOR_MAX_INVERSE:
        return oscillator_step(stiffness, damping, 1.0 / inverse, inverse_mass=inverse)

    # Sum w²/m relative to the largest exponent. Keep the reciprocal scaled
    # through the root solve: even a rounded-up subnormal mass enlarges h.
    total, shift = 0.0, 0
    for vertex, weight in [(node, 1.0), *zip(vertices, weights)]:
        m, w = float(mass[vertex]), float(weight)
        if m == 0.0 or w == 0.0:
            continue
        if not math.isfinite(w):
            raise ValueError("invalid contact oscillator weight")
        mw, ew = math.frexp(w)
        mm, em = math.frexp(m)
        exponent = 2 * ew - em
        if total == 0.0 or exponent > shift:
            total = math.ldexp(total, shift - exponent)
            shift = exponent
        total += math.ldexp(mw * mw / mm, exponent - shift)
    if total == 0.0:
        return math.inf  # All participating nodes are fixed.
    return _oscillator_step(float(stiffness), float(damping), 1.0 / total, None, -shift)


def pair_relative_fields(
    node: int,
    vertices: list[int | np.int64],
    weights: npt.NDArray[np.float64],
    velocity: npt.NDArray[np.float64],
    displacement: npt.NDArray[np.float64],
    stride: int,
    *,
    relative: npt.NDArray[np.float64] | None = None,
    previous_relative: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Use current weights for the same material point at both endpoints.

    An endpoint owner supplies the two localized relative vectors; this
    avoids forming a difference of globally rounded completed nodal
    increments.
    """
    vm = np.zeros(3)
    for j, vertex in enumerate(vertices):
        w = weights[j]
        vm[0] += w * velocity[vertex]
        vm[1] += w * velocity[vertex + stride]
        vm[2] += w * velocity[vertex + 2 * stride]
    vs = np.array([velocity[node], velocity[node + stride], velocity[node + 2 * stride]])
    if previous_relative is not None:
        if relative is None:
            raise ValueError("original endpoint increment needs both relative vectors")
        return vs - vm, relative - previous_relative
    du = np.zeros(3)
    for j, vertex in enumerate(vertices):
        du += float(weights[j]) * displacement[vertex]
    return vs - vm, displacement[node] - du


def release_node_slip(
    state: "ContactState",
    node: int,
    acc: "ContactStepAccum",
    displacement: npt.NDArray[np.float64],
    kernels: "ContactKernels",
    *,
    removal_event: bool = False,
    endpoint_work: Callable[..., Any] | None = None,
) -> None:
    """Release every stale spring with its energy and work attribution."""
    for key in history_keys_for_node(state.slip_history, node):
        state.release_spring(
            key,
            acc,
            displacement,
            kernels,
            removal_event=removal_event,
            endpoint_work=endpoint_work,
        )
