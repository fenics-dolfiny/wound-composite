"""Volume-based nodal penalty contact with objective friction transport.

A positive reference-volume stiffness and passive birth offset stay fixed
for a loaded node/opposing-body episode. Current closed-body nearest
geometry controls normal force; the tangential scatter is dual to the
corotational slip rate. Material removal closes the stored normal/stick
energy once. Python and packed native execution share the force/history
contract.
"""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import numpy.typing as npt

from imppy.contact import ACTIVITY_FLOOR
from imppy.contact import geometry as _cg  # (CLOSEST-POINT) run counters of the solves
from imppy.contact import operator as _operator
from imppy.contact.features import (
    RIM_INSIDE,
    RIM_OUTSIDE,
    RIM_UNDECIDED,
    feature_binding,
    feature_distance_upper,
    rim_test,
    shared_feature,
)
from imppy.contact.geometry import (
    material_residual,
    polygon_normal_newell,
)
from imppy.contact.law import (
    ContactForceBatch,
    ContactResponse,
    PreparationStats,
    prepare_forward_nodes,
    prepare_reverse_nodes,
)
from imppy.contact.membership import (
    CONTACT_CELL_POSITIVE_UNCLASSIFIED,
    classify_cell,
    contact_cell_positive,
    flipped,
    floor_cells,
    live_master_cells,
)
from imppy.contact.membership import INSIDE as _M_INSIDE
from imppy.contact.membership import OUTSIDE as _M_OUTSIDE
from imppy.contact.record import (
    EVALUATION_KINDS,
    ForwardPreparationRecord,
    ResidueRow,
    SelectionWitness,
    append_deferred_release,
    append_forward_release,
    append_release,
    fill_nodal_visualization,
    forward_search_counts,
    master_face_diagnostics,
    restore_passive_counters,
)
from imppy.contact.record import EVALUATION_WIDTH as _RECORD_WIDTH
from imppy.contact.record import lifecycle_row as _lifecycle_row
from imppy.contact.record import vertex_slots as _vertex_slots
from imppy.contact.reverse import (
    ReverseProjectionWorkspace,
    conservative_candidates,
    face_bounds,
    reverse_bounds,
)
from imppy.contact.search import (
    _NO_FORWARD_SELECTION,
    ForwardTrackedSelection,
    scatter_self_test,
)
from imppy.contact.selection import (
    ContactPairEligibility,
    ForwardSelectionBatch,
    ForwardSelectionStage,
    ReverseSelectionStage,
    _forward_face_points,
    _forward_result,
    reverse_phase_minima,
    reverse_phase_usage,
)
from imppy.contact.setup import (
    ContactFaceConnectivity,
    contact_layer_stiffness,
    face_edge_neighbors,
    prepare_reference_checks,
    reference_check_policy,
    require_nodal_contact,
)
from imppy.contact.state import (
    ContactStepAccum,
    OnsetObservation,
    existing_native_history,
    history_keys_for_node,
    in_grace,
    pair_separation_update,
    tracker_initialized,
)
from imppy.contact.surface import (
    _owner_activity,
    active_surface,
    face_id_map,
    owner_arrays,
    require_current_frame,
    slave_support,
)
from imppy.contact.tangent import ContactGeometry, ContactStepBounds, strict_interior_chart
from imppy.contact.topology import publish_rebuilt_surface, update_physical_boundary
from imppy.contact.work import ENGAGEMENT_FIELDS, bind_endpoint_work, damper_work
from imppy.fem.fields import as_array

if TYPE_CHECKING:
    from typing import TypeVar

    from imppy.config import Config
    from imppy.contact.cpp import _contact_cpp  # type: ignore[attr-defined]
    from imppy.contact.features import FeatureEvidence
    from imppy.contact.kernels import ContactKernels
    from imppy.contact.law import PreparedContactPoint, _ReverseSearchIndex
    from imppy.contact.membership import MasterCells
    from imppy.contact.setup import ContactSetup, ContactTopology
    from imppy.contact.state import ContactState
    from imppy.contact.surface import FaceAdjacency
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import ArrayField, ArrayVector, NodalField

    _T = TypeVar("_T")

_SCATTER_SELF_TESTED = [False]  # Run once per process, at the first adjacency build.


@dataclass(frozen=True, slots=True)
class ReverseQueryBatch:
    """Optional direct-call search points, separate from FEM coordinates.

    Node IDs key the query's temporary history and returned selections
    only; they are never indices into owner coordinates or activity fields.
    Activity filtering belongs to the caller. The production MPI controller
    does not construct this helper.
    """

    nodes: np.ndarray
    points: np.ndarray


@dataclass(frozen=True, slots=True)
class ReverseFaceGeometry:
    """Ordered owner quads for ONE geometry evaluation (not a step cache).

    The active-face order and coordinates must stay unchanged while this
    bundle is used. In particular, speculative/deletion evaluations and
    later evaluations at the same step must build their own bundle. Arrays
    are read-only by contract; topology/reference certificates live in
    topology.
    """

    quad_local: np.ndarray
    vertices: np.ndarray
    points: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    # Lazy scalar preparation for triangles/polygons/degenerate quads; same
    # evaluation lifetime as the ordered eligible quads, never a step
    # cache.
    exact_faces: dict = field(default_factory=dict)
    canonical: np.ndarray | None = None
    box_magnitude: np.ndarray | None = None


# ForwardTrackedSelection and _NO_FORWARD_SELECTION live in
# imppy.contact.search (imported above).


def contact_activity_threshold(cfg: "Config") -> float:
    """Return the shared eligibility cutoff above the erosion floor."""
    return ACTIVITY_FLOOR + 1e-8


def forward_envelope(
    static: dict[str, Any],
    cur_coords: npt.ArrayLike,
    face_act: npt.ArrayLike | None,
    ca_thr: float,
    h_min: float,
    h_contact: float,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return the forward search envelope E = (lo, hi) of live plate faces.

    An INPUT of both lanes' forward query decision (and, reduced, of the
    distributed search); an empty live set gives an empty box. A non-finite
    live vertex raises.
    """
    off, flat = (
        np.asarray(static["fwd_vert_off"], dtype=np.int64),
        np.asarray(static["fwd_vert_flat"], dtype=np.int64),
    )
    nf = len(off) - 1
    if nf <= 0 or flat.size == 0:
        return np.full(3, np.inf), np.full(3, -np.inf)
    if face_act is not None:
        face_act = np.asarray(face_act, dtype=float)
        if face_act.shape != (nf,):  # one activity per plate master face, never a silent truncation
            raise ValueError(
                f"forward envelope: {face_act.shape} face activities for {nf} plate master faces"
            )
        live = ~(face_act < ca_thr)
    else:
        live = np.ones(nf, dtype=bool)
    X = np.asarray(cur_coords, dtype=float)[flat[np.repeat(live, np.diff(off))]]
    if not len(X):
        return np.full(3, np.inf), np.full(3, -np.inf)
    if not np.all(np.isfinite(X)):
        raise FloatingPointError("non-finite live plate vertex in the forward search envelope")
    r = 2.0 * max(float(h_min), float(h_contact))
    return X.min(axis=0) - r, X.max(axis=0) + r


def forward_history_mask(state: "ContactState", n: int) -> npt.NDArray[np.uint8]:
    """Return the forward query's history mask over n nodes."""
    from imppy.contact.state import history_nodes

    mask = np.zeros(int(n), dtype=np.uint8)
    nodes = history_nodes(state, n)
    mask[nodes[(nodes >= 0) & (nodes < n)]] = 1
    return mask


def capture_boundary(
    masked_forward: Iterable[int] | None,
    masked_reverse: Iterable[int] | None,
    envelope: Sequence[npt.ArrayLike] | None,
    history: npt.ArrayLike | None,
    active_node_mask: npt.ArrayLike | None,
) -> dict[str, npt.NDArray[np.int64] | npt.NDArray[np.float64] | None]:
    """Return a captured evaluation's call-boundary values, detached."""

    def faces(masked: Iterable[int] | None) -> npt.NDArray[np.int64] | None:
        return (
            None if masked is None else np.asarray(sorted({int(f) for f in masked}), dtype=np.int64)
        )

    return {
        "masked_forward": faces(masked_forward),
        "masked_reverse": faces(masked_reverse),
        "envelope": (
            None
            if envelope is None
            else np.array(
                [np.asarray(envelope[0], dtype=float), np.asarray(envelope[1], dtype=float)]
            )
        ),
        "history_nodes": None
        if history is None
        else np.flatnonzero(np.asarray(history)).astype(np.int64),
        "active_node_mask": None
        if active_node_mask is None
        else np.array(active_node_mask, dtype=float),
    }


# Packed native diagnostic rows have a fixed layout with reserved zero
# slots. Published fields select defined slots; unused HOLD/recovery slots
# stay reserved.
RIM_FIELDS = (
    "inside",
    "outside",
    "undecided",
    "width_max",
    *(
        k + "_" + reason
        for k in ("inside", "outside", "undecided")
        for reason in ("floor", "validity", "noncontact")
    ),
    "excluded_floor",
    "excluded_validity",
    "undecided_dsel_max",
)
RIM_SLOTS = (0, 1, 2, 3, *range(9, 21))
RIM_FLOATS = (3, 20)
RIM_MAXIMA = (3, 18, 19, 20)


def select_forward_tracked(
    cfg: "Config",
    topo: "ContactTopology",
    setup: "ContactSetup",
    state: "ContactState",
    cur_coords: npt.NDArray[np.float64],
    geometry: tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
    ],
    active_node_mask: npt.NDArray[np.float64] | None,
    *,
    kernels: "ContactKernels",
    static: dict[str, Any] | None = None,
    features: "FeatureEvidence | None" = None,
    envelope: tuple[npt.NDArray[np.float64], ...],
    history: npt.NDArray[np.uint8],
    witness: dict[Any, Any] | None = None,
) -> ForwardTrackedSelection:
    """Select current candidates without advancing physical history.

    Geometry and nodal coordinates must describe the same current endpoint.
    Topology caches may be initialized, but physical state is only read
    here. The admitted nodal path uses complete nearest-face search; its
    tracked ring is not a selector. The native MPI controller owns its own
    selection. A node is queried iff active and (inside `envelope`
    (forward_envelope) or holding history: `history` (forward_history_mask)
    or a valid tracker face); the reference world-z cutoff is only counted.
    `witness`: a dict filled per tracked node with [hyst_kept, far_nearer,
    far_fail, elig_fail, elig_rejects, fallback] (selection.hpp the same;
    elig_fail -1 when the far predicate holds -- the native order calls
    eligibility only after it; far_fail is the winner's own arithmetic).
    """
    _hy_S = _ensure_contact_search_static(topo, setup, state) if static is None else static
    _nodal = getattr(cfg.contact, "kn_mode", "global") == "nodal"
    # The raw native tracked helper implements the tracked ring/hysteresis
    # selector. Nodal orchestration must leave every searchable node for
    # the complete nearest-face fallback below, as the complete native
    # operator does.
    if kernels.forward_selection is not None and not _nodal:
        result = _select_forward_native(
            cfg,
            setup,
            state,
            cur_coords,
            geometry,
            active_node_mask,
            kernels,
            _hy_S,
            features=features,
            envelope=envelope,
            history=history,
            witness=witness is not None,
        )
        if witness is not None:
            for _node, _w in result.witness().items():
                witness[int(_node)] = [int(v) for v in _w]
        return ForwardTrackedSelection(result.nodes, result, *result.counts[:7], *result.query)
    master_el_verts_ord = topo.master_el_verts_ord[0]
    n_master = len(master_el_verts_ord)
    slave_nodes = topo.slave_nodes
    _ring_ordered = topo.master_ring_ordered[0]
    _last_master_face = state.last_master_face[0]
    _last_master_xieta = state.last_master_xieta[0]
    _, mn, me, master_eroded = geometry[:4]
    _ca_h1_arr = active_node_mask
    _ca_threshold = contact_activity_threshold(cfg)
    zmin_old = setup.forward_search_zmin  # the reference cutoff, a diagnostic only
    _lo, _hi = envelope
    n_outside = n_kept_history = n_below_old = 0
    face_hysteresis = cfg.contact.face_hysteresis
    # (nodal penalty reference) the gap is the current NEAREST boundary
    # distance: the tracker's ring is no selector, every queried node takes
    # the screened exact minimum (the fallback below; its certification in
    # the caller)
    n_slave_eroded = n_track_reset = n_local_skip_far = n_hyb_scalar = n_hyb_batched = (
        n_hyb_ambiguous
    ) = n_hyb_violation = 0
    _hy_lanes = {}
    _searchable = []
    for s_node in slave_nodes:
        if (
            _ca_h1_arr is not None
            and s_node < len(_ca_h1_arr)
            and _ca_h1_arr[s_node] < _ca_threshold
        ):
            n_slave_eroded += 1
            continue
        last_face = int(_last_master_face[s_node]) if s_node < _last_master_face.shape[0] else -1
        x = cur_coords[s_node]
        # inclusive bounds; a NaN coordinate is kept (it then fails loudly
        # downstream)
        in_box = not (
            x[0] < _lo[0]
            or x[1] < _lo[1]
            or x[2] < _lo[2]
            or x[0] > _hi[0]
            or x[1] > _hi[1]
            or x[2] > _hi[2]
        )
        held = (s_node < len(history) and bool(history[s_node])) or (0 <= last_face < n_master)
        if not in_box and not held:
            n_outside += 1
            continue
        n_kept_history += int(not in_box)
        n_below_old += int(x[2] < zmin_old)
        _searchable.append(s_node)
        if _nodal or not (0 <= last_face < n_master):
            continue
        cands = [int(fi) for fi in _ring_ordered[last_face] if not master_eroded[fi]]
        _hy_lanes[int(s_node)] = cands
    _sel = {}
    _NONE_SEL = _NO_FORWARD_SELECTION
    # phase T: the tracked nodes, in the loop's order
    _t_nodes = [s for s in _searchable if int(s) in _hy_lanes]
    if _t_nodes:
        _T_c, _T_off, _T_d2, _T_dl, _T_hf, _T_hx, _T_xe = [], [0], [], [], [], [], []
        for s in _t_nodes:
            _cands_s = _hy_lanes[int(s)]
            _T_c.extend(_cands_s)
            _T_off.append(len(_T_c))
            _T_d2.extend([float("nan")] * len(_cands_s))
            _T_dl.extend([0.0] * len(_cands_s))
            _T_hf.append(int(_last_master_face[s]) if s < _last_master_face.shape[0] else -1)
            _okx = s < _last_master_xieta.shape[0]
            _T_hx.append(bool(_okx))
            _T_xe.append(_last_master_xieta[s] if _okx else (0.0, 0.0))
        _T_c = np.asarray(_T_c, dtype=np.int64)  # type: ignore[assignment]
        _T_pts, _T_coff = _forward_face_points(_hy_S, cur_coords, _T_c)  # type: ignore[arg-type]
        _ev = np.zeros((len(_t_nodes), 2), dtype=np.int64) if witness is not None else None
        _out = kernels.select_hybrid_batched(
            _T_pts,
            _T_coff,
            mn[_T_c],
            np.asarray(_T_off, dtype=np.int64),
            _T_c,
            np.asarray(_T_d2, dtype=float),
            np.asarray(_T_dl, dtype=float),
            me[_T_c],
            np.asarray(_T_hf, dtype=np.int64),
            face_hysteresis,
            cur_coords[np.asarray(_t_nodes, dtype=np.int64)],
            np.asarray(_T_xe, dtype=float),
            np.asarray(_T_hx, dtype=bool),
            evidence=_ev,
        )
        _stk = _out[10]
        for _k, s in enumerate(_t_nodes):
            n_local_skip_far += int(_stk[_k, 3])
            n_hyb_scalar += int(_stk[_k, 0])
            n_hyb_batched += int(_stk[_k, 1])
            n_hyb_ambiguous += int(_stk[_k, 2])
            n_hyb_violation += int(_stk[_k, 4])
            _r = _forward_result(master_el_verts_ord, _out, _k, _hy_lanes[int(s)])
            _reset = False
            # the far predicate on the winner's own d2, read before any
            # reset nulls it
            _ff = (
                int(_r is not None and float(_r[1]) > (4.0 * float(me[_r[0]]) + 1e-12) ** 2)
                if witness is not None
                else 0
            )
            _ef = 0
            if (
                _r is not None
                and features is not None
                and not features.eligible(
                    _r[0], _r[2], _r[3], cur_coords[s], _r[1], kernels=kernels
                )
            ):
                n_track_reset += 1
                _reset = True
                _r = None
                _ef = 1
            if _r is not None and float(_r[1]) > (4.0 * float(me[_r[0]]) + 1e-12) ** 2:
                # If tracking yields a far face, reset and fall back to
                # global search.
                n_track_reset += 1
                _reset = True
                _r = None
            _sel[s] = (
                ((*_NONE_SEL[:-1], _reset))
                if _r is None
                else (_r[0], _r[1], _r[2], _r[3], _r[4], _r[5], _r[6], _r[7], False)
            )
            if witness is not None:
                witness[int(s)] = [int(_ev[_k, 0]), int(_ev[_k, 1]), _ff, -1 if _ff else _ef, 0, 0]  # type: ignore[index]
    return ForwardTrackedSelection(
        _searchable,
        _sel,
        n_slave_eroded,
        n_track_reset,
        n_local_skip_far,
        n_hyb_scalar,
        n_hyb_batched,
        n_hyb_ambiguous,
        n_hyb_violation,
        n_outside,
        n_kept_history,
        n_below_old,
    )


def _select_forward_native(
    cfg: "Config",
    setup: "ContactSetup",
    state: "ContactState",
    coords: npt.NDArray[np.float64],
    geometry: tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
    ],
    activity: npt.NDArray[np.float64] | None,
    kernels: "ContactKernels",
    static: dict[str, Any],
    previous: "_contact_cpp.ForwardSelection | None" = None,
    pool: Any = None,
    features: "FeatureEvidence | None" = None,
    *,
    envelope: tuple[npt.NDArray[np.float64], ...],
    history: npt.ArrayLike,
    witness: bool = False,
) -> "_contact_cpp.ForwardSelection":
    """Adapt I/O only; candidate construction and decoding stay native."""
    arrays, parameters = _forward_native_inputs(
        cfg,
        setup,
        state,
        coords,
        geometry,
        activity,
        static,
        pool,
        kernels=kernels,
        envelope=envelope,
        history=history,
        witness=witness,
    )
    if features is not None:
        arrays.update(
            feature_loops=features.loops,
            feature_fields=features.fields,
            feature_stars=features.lane_stars(),
        )
    return kernels.forward_selection(arrays, parameters, previous)  # type: ignore[misc]


def native_forward_topology(
    static: dict[str, Any], setup: "ContactSetup", kernels: "ContactKernels | None"
) -> "_contact_cpp.ForwardTopology | None":
    """Return private native snapshots invalidated with the topology cache.

    Current geometry and validity evidence are never cached here. Promotion
    of the reference cache creates a separate owner-table snapshot.
    """
    if kernels is None or kernels.forward_topology is None:
        return None
    owner = "fwd_val_groups" in static
    key = "native_owner_topology" if owner else "native_search_topology"
    if key not in static:
        tables = (
            (
                static["fwd_own_off"],
                static["fwd_own_idx"],
                static["fwd_val_face_el"],
                static["fwd_val_first_face"],
                static["fwd_val_reference"],
            )
            if owner
            else None
        )
        static[key] = kernels.forward_topology(
            int(setup.n_verts),
            static["fwd_vert_off"],
            static["fwd_vert_flat"],
            static["fwd_ring_offsets"],
            static["fwd_ring_faces"],
            static["fwd_slave_nodes"],
            tables,
            (static["fwd_neighbor_offsets"], static["fwd_neighbor_indices"]),
        )
    return static[key]


def _forward_native_inputs(
    cfg: "Config",
    setup: "ContactSetup",
    state: "ContactState",
    coords: npt.NDArray[np.float64],
    geometry: tuple[
        npt.NDArray[np.float64] | None,
        npt.NDArray[np.float64] | None,
        npt.NDArray[np.float64] | None,
        npt.NDArray[np.bool_] | None,
    ],
    activity: npt.NDArray[np.float64] | None,
    static: dict[str, Any],
    pool: Any = None,
    *,
    kernels: "ContactKernels | None" = None,
    envelope: tuple[npt.NDArray[np.float64], ...],
    history: npt.ArrayLike,
    witness: bool = False,
) -> tuple[dict[str, object], dict[str, object]]:
    """Borrow current fields and numbering-scoped topology for the call."""
    empty = np.empty(0, dtype=np.int64)
    arrays = dict(
        coordinates=coords,
        centers=geometry[0],
        normals=geometry[1],
        edges=geometry[2],
        eroded=geometry[3],
        activity=np.empty(0) if activity is None else activity,
        face_offsets=static["fwd_vert_off"],
        vertices=static["fwd_vert_flat"],
        ring_offsets=static["fwd_ring_offsets"],
        ring_faces=static["fwd_ring_faces"],
        slaves=static["fwd_slave_nodes"],
        pool_offsets=empty if pool is None else pool.offsets,
        pool_faces=empty if pool is None else pool.faces,
    )
    if kernels is not None:
        arrays["topology"] = native_forward_topology(static, setup, kernels)
    backend = existing_native_history(state)
    if backend is None:
        arrays.update(xieta=state.last_master_xieta[0], tracker=state.last_master_face[0])
    else:
        arrays["history"] = backend
    arrays["history_mask"] = np.ascontiguousarray(history, dtype=np.uint8)
    parameters = dict(
        envelope=[float(v) for v in envelope[0]] + [float(v) for v in envelope[1]],
        old_zmin=setup.forward_search_zmin,
        active_min=contact_activity_threshold(cfg),
        hysteresis=cfg.contact.face_hysteresis,
        dip_factor=cfg.contact.dip_factor_fwd,
        feature_h=setup.h_contact,
        witness=bool(witness),
    )  # the forward witness on the native candidates
    return arrays, parameters


def ensure_master_contact_cache(
    topo: "ContactTopology", setup: "ContactSetup", state: "ContactState"
) -> None:
    """Build master-face ordering, adjacency and per-slave tracking arrays.

    Must be called after contact helper functions are defined.
    """
    if (
        topo.master_el_verts_ord[0] is not None
        and topo.master_neighbors[0] is not None
        and topo.master_ring_ordered[0] is not None
        and tracker_initialized(state)
        and tracker_initialized(state, "last_master_xieta")
    ):
        return

    if topo.master_el_verts_ord[0] is None:
        # An exterior face points away from its owning volume, not
        # necessarily away from the whole body's centroid (cavities and
        # assemblies). Rebuilt and compact surfaces already carry their
        # oriented loops.
        idx, ptr, count = topo.owner_plate[0]
        count = np.asarray(count, dtype=np.int64)
        nf = len(topo.master_el_verts)
        if (
            count.shape != (nf,)
            or np.any(count <= 0)
            or not np.array_equal(np.bincount(ptr, minlength=nf), count)
        ):
            raise ValueError("master reference orientation requires one valid owner per face")
        owner_centers = np.empty((nf, 3))
        for d in range(3):
            owner_centers[:, d] = (
                np.bincount(ptr, weights=setup.ref_coords[idx, d], minlength=nf) / count
            )
        topo.master_el_verts_ord[0] = []
        for fi, verts_nr in enumerate(topo.master_el_verts):
            verts_ord = list(verts_nr)
            pts_ref = setup.ref_coords[verts_ord]
            n_ref = polygon_normal_newell(pts_ref)
            if float(np.dot(n_ref, pts_ref.mean(axis=0) - owner_centers[fi])) < 0.0:
                verts_ord = list(reversed(verts_ord))
                n_ref = -n_ref
            topo.master_el_verts_ord[0].append(verts_ord)  # type: ignore[attr-defined]

    if topo.master_neighbors[0] is None:
        topo.master_neighbors[0] = list(
            face_edge_neighbors(enumerate(topo.master_el_verts_ord[0])).values()
        )

        # the tracked candidate order, frozen with the adjacency: [face]
        # + sorted(ring). Built with the neighbours -- once for the
        # pristine surface, again after a surface rebuild resets both cells
        # (the eroding surface) -- so the per-node re-sort of the same set
        # every step is not repeated.
        topo.master_ring_ordered[0] = [  # type: ignore[var-annotated]
            [i, *sorted(nb)]
            for i, nb in enumerate(topo.master_neighbors[0])  # type: ignore[arg-type]
        ]
        if not _SCATTER_SELF_TESTED[0]:
            scatter_self_test()  # once per process
            _SCATTER_SELF_TESTED[0] = True

    # Per-slave master-face tracking (and last quad param guess for
    # Gauss-Newton); a rebuild remaps these itself and leaves them in place
    if not tracker_initialized(state):
        state.last_master_face[0] = np.full(setup.n_verts, -1, dtype=np.int32)
    if not tracker_initialized(state, "last_master_xieta"):
        state.last_master_xieta[0] = np.zeros((setup.n_verts, 2), dtype=np.float64)


class DeletionContext:
    """The end-of-step sweep's view for the deletion lane.

    This serial helper's native counterpart is execution.hpp DeletionView;
    distributed contact supplies its own physical-owner deletion evidence.
    """

    __slots__ = ("body", "cur", "deleted", "live", "node_body", "nvert", "prev", "rows")
    _CACHE: ClassVar[list] = [
        None
    ]  # the last adjacency's rows (single entry: a run has one adjacency)

    def __init__(
        self,
        adjacency: "FaceAdjacency",
        activity: npt.ArrayLike,
        deleted: npt.ArrayLike,
        prev: npt.ArrayLike | None,
        cur: npt.ArrayLike,
        node_body: npt.ArrayLike,
    ) -> None:
        cached = DeletionContext._CACHE[0]
        if cached is None or cached[0] is not adjacency:
            rows = np.full((adjacency.n_el, 8), -1, dtype=np.int64)
            nvert = np.zeros(adjacency.n_el, dtype=np.int64)
            for e, verts in enumerate(adjacency.el_verts):
                if len(verts) not in (4, 6, 8):
                    raise RuntimeError(f"cell {e} has {len(verts)} corners (4, 6 or 8)")
                rows[e, : len(verts)] = verts
                nvert[e] = len(verts)
            used = rows[np.arange(8)[None, :] < nvert[:, None]]
            if (used < 0).any():
                raise RuntimeError("a negative cell vertex id")
            DeletionContext._CACHE[0] = (
                adjacency,
                rows,
                nvert,
                np.asarray(adjacency.el_body, dtype=np.int64),
                int(used.max()) if used.size else -1,
            )
        _, self.rows, self.nvert, self.body, vmax = DeletionContext._CACHE[0]
        act = np.asarray(activity, dtype=float)
        if act.shape != (adjacency.n_el,):
            raise RuntimeError(
                f"cell activity has {act.shape} entries, the adjacency {adjacency.n_el} elements"
            )
        self.live = act > 0.0
        self.deleted = np.zeros(adjacency.n_el, dtype=bool)
        ids = np.asarray(deleted, dtype=np.int64).ravel()
        if ids.size and (ids.min() < 0 or ids.max() >= adjacency.n_el):
            raise RuntimeError("a deleted cell id is out of range")
        self.deleted[ids] = True
        self.prev = None if prev is None else np.asarray(prev, dtype=float)
        self.cur = np.asarray(cur, dtype=float)
        if self.prev is not None and self.prev.shape != self.cur.shape:  # as the native parse
            raise RuntimeError(f"x_(n-1) has shape {self.prev.shape}, x_n {self.cur.shape}")
        if vmax >= len(self.cur):  # (the largest vertex id, once per cached adjacency)
            raise RuntimeError("a cell vertex id is out of the coordinates' range")
        self.node_body = np.asarray(node_body, dtype=np.int64)
        if self.node_body.shape != (len(self.cur),) or not np.all(
            (self.node_body == 0) | (self.node_body == 1)
        ):
            raise RuntimeError("the node bodies do not match the coordinates (one 0 / 1 per node)")

    def holders(
        self,
        mask: npt.NDArray[np.bool_],
        coords: npt.NDArray[np.float64],
        p: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.int64]:
        """Return cells of `mask` whose corner box at `coords` holds p."""
        cand = np.flatnonzero(mask)
        if not cand.size:
            return cand
        rows, nv = self.rows[cand], self.nvert[cand]
        valid = np.arange(8)[None, :] < nv[:, None]
        pts = coords[np.where(valid, rows, 0)]
        lo = np.where(valid[..., None], pts, np.inf).min(axis=1)
        hi = np.where(valid[..., None], pts, -np.inf).max(axis=1)
        return cand[np.all(lo <= p, axis=1) & np.all(p <= hi, axis=1)]  # type: ignore[no-any-return]

    def classify(
        self, k: np.int64, coords: npt.NDArray[np.float64], p: npt.NDArray[np.float64]
    ) -> str:
        """Classify p in cell k at `coords`: 'out', 'in' or 'undecided'."""
        code, _, cause = classify_cell(p, coords[self.rows[k, : self.nvert[k]]])
        return (
            "out"
            if (code == _M_OUTSIDE and cause == 0)
            else "in"
            if code == _M_INSIDE
            else "undecided"
        )


def node_body_of(topo: "ContactTopology", n_nodes: int) -> npt.NDArray[np.int64]:
    """Return each node's body: 1 a bullet node, 0 else (the plate)."""
    body = np.zeros(int(n_nodes), dtype=np.int64)
    bullet = np.asarray(sorted(int(v) for v in (topo.bullet_verts_all or ())), dtype=np.int64)
    body[bullet[bullet < n_nodes]] = 1
    return body


def deletion_release(
    ctx: "DeletionContext | None", s_node: int, lane: str | None, face: int | None
) -> tuple[str | None, str | None]:
    """Classify a release by the master material supporting the query node.

    Return (lane, part). Only overlap releases and loaded transfers with
    face -1 can charge stored energy to deletion. Without a deletion
    context the lane is unchanged. Missing previous coordinates or a
    nonfinite query at either endpoint give 'unevaluated' and prevent
    a measured deletion verdict for that sweep.

    The master body is opposite the node's body. A cell can support the
    node only inside its closed corner box. A live cell that contains
    the current point or cannot exclude it blocks deletion. For a marked
    transfer the rebuild already verified removal of the old face owner,
    so no further evidence is needed if the current point is clear.

    For overlap, also test the previous point in cells still live or
    removed by this rebuild. A live holder at either endpoint gives
    'firm' if inside, otherwise 'undecided'. Live support takes priority
    even if the same cell ID appears in the deletion list. With no live
    support, a deleted cell containing or unable to exclude the previous
    point gives 'deletion'. No previous holder gives 'delayed'.

    The native counterpart is ContactExecution::deletion_release.
    """
    if ctx is None or lane not in ("overlap", "transfer_loaded"):
        return lane, None
    if lane == "transfer_loaded" and not (face is not None and int(face) == -1):
        return lane, None
    if ctx.prev is None:
        return lane, "unevaluated"
    x_now, x_prev = ctx.cur[int(s_node)], ctx.prev[int(s_node)]
    if not (np.all(np.isfinite(x_now)) and np.all(np.isfinite(x_prev))):
        return lane, "unevaluated"
    mine = ctx.body == 1 - int(ctx.node_body[int(s_node)])
    now_in = now_undecided = False
    for k in ctx.holders(mine & ctx.live, ctx.cur, x_now):
        verdict = ctx.classify(k, ctx.cur, x_now)
        now_in |= verdict == "in"
        now_undecided |= verdict == "undecided"
    now_ok = not (now_in or now_undecided)
    if lane == "transfer_loaded":
        return ("deletion" if now_ok else lane), None
    removed = prev_in = prev_undecided = False
    for k in ctx.holders(mine & (ctx.live | ctx.deleted), ctx.prev, x_prev):
        verdict = ctx.classify(k, ctx.prev, x_prev)
        if verdict == "out":
            continue
        if ctx.live[k]:
            prev_in |= verdict == "in"
            prev_undecided |= verdict == "undecided"
        else:
            removed = True
    if now_in or prev_in:
        return lane, "firm"
    if now_undecided or prev_undecided:
        return lane, "undecided"
    return ("deletion", None) if removed else (lane, "delayed")


def deactivation_operands(
    state: "ContactState",
    s_node: int,
    cur_coords: npt.NDArray[np.float64],
    *,
    kernels: "ContactKernels",
) -> tuple[
    str | None,
    float,
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64] | None,
    float | None,
    int,
]:
    """Classify a sweep release before its history is removed.

    At the current coordinates, raw = sum_j w_j (x_j - x_s) dot n_c uses
    the stored material point and last committed normal. Missing material
    points give 'transfer_loaded' when fn_prev > 0, otherwise
    'unclassified'. Missing normals or nonfinite raw depth give
    'unclassified'. Otherwise, raw - g0 > 0 gives 'overlap', 0 < raw <= g0
    gives 'passive', and raw <= 0 gives None.

    Return (lane, excess, x_m, x_s, n_c, raw, n_c_source). Excess is
    raw - g0 for 'overlap', otherwise zero. Operands not reached are None;
    n_c_source is zero without a stored normal and one with it. The native
    mirror is ContactExecution::deactivation_operands in cpp/execution.hpp.
    """
    st = state.engage
    w, verts, face = st["w"].get(s_node), st["verts"].get(s_node), st["face"].get(s_node)
    x_s = cur_coords[int(s_node)]
    x_m = (
        kernels.pair_material_point(w, verts, cur_coords)
        if (w is not None and verts is not None)
        else None
    )
    loaded = float(st["fn_prev"].get(s_node, 0.0)) > 0.0
    if x_m is None:
        return ("transfer_loaded" if loaded else "unclassified"), 0.0, None, x_s, None, None, 0
    n_c = state.slip_normal.get((s_node, face)) if face is not None else None
    source = 1
    if n_c is None:
        return "unclassified", 0.0, x_m, x_s, None, None, 0
    relative = material_residual(
        np.asarray(cur_coords)[np.asarray(verts, dtype=np.int64).reshape(-1)],
        np.asarray(w, dtype=float).reshape(-1),
        x_s,
    )
    raw = float(np.dot(relative, np.array(n_c, dtype=float)))
    if not np.isfinite(raw):
        return "unclassified", 0.0, x_m, x_s, n_c, None, source
    excess = raw - float(st["g0"].get(s_node, 0.0))
    if excess > 0.0:
        return "overlap", excess, x_m, x_s, n_c, raw, source
    return ("passive" if raw > 0.0 else None), 0.0, x_m, x_s, n_c, raw, source


def _contact_close_pair(
    state: "ContactState",
    s_node: int,
    du_nodes: npt.NDArray[np.float64],
    acc: ContactStepAccum,
    *,
    kernels: "ContactKernels",
    step: int | None = None,
    cur_coords: npt.NDArray[np.float64] | None = None,
    record: list[tuple[float, ...]] | None = None,
    frecord: list[tuple[float, ...]] | None = None,
    deletion: "DeletionContext | None" = None,
    material_removed: bool = False,
    endpoint_work: Callable[..., Any] | None = None,
) -> tuple[float, ...]:
    """Close the physical state of a tracked pair on a step with no force.

    The stick force assembled at the previous endpoint acted over the
    completed interval: its half-work -1/2 F_prev · du is booked to the
    weight channel (slip_key_release) before the map is dropped, the
    closure's twin of the onset booking. (counters) The closure is recorded
    in the engagement record so that a re-engagement of the same node
    inside its grace window can be counted. `cur_coords` is passed by the
    end-of-step sweep only: its FIRST closure of a pair (no closed_at
    record yet) is classified by deactivation_operands; topology closures
    (close_and_drop_pair) pass none. Returns the pair's closure work
    (normal -1/2 F_prev · du, tangential the sum of its springs'
    half-works): the rim rule's attribution of an uncertain released pair.
    `deletion`: the sweep's DeletionContext (None: no deletion lane): a
    lane 1 / 4 release whose master material the deletion removed
    (deletion_release) is lane 5, its stored energy E_old + its popped
    slip_stored_E (this closure's own values) booked to acc.deletion_E (the
    energy transfers reroutes it from numerical_work to removed_contact).
    """
    _engage = state.engage
    _normal_force_prev = state.normal_force_prev
    if s_node not in _engage["last_active"]:
        return 0.0, 0.0
    if cur_coords is not None and s_node not in _engage["closed_at"]:
        # the native close() records every closure; here the record needs
        # the step, so the sweep always passes it
        assert step is not None, "a classified closure must record its step (closed_at)"
        _lane, _excess, _xm, _xsl, _nc, _raw, _ncs = deactivation_operands(
            state,
            s_node,
            cur_coords,
            kernels=kernels,
        )
        # the deletion lane (the master body: 1 - the slave node's; lane 4
        # with the transfer mark face -1) and the partition of an unbooked
        # lane-1 release (delayed / undecided / firm), per pass
        _lane, _part = deletion_release(deletion, s_node, _lane, state.engage["face"].get(s_node))
        _rev = s_node in state.rev_last_face
        if _part == "unevaluated":
            acc.deact_unevaluated_n += 1  # its evaluation's deletion_measured False
        elif _part is not None:
            setattr(acc, f"deact_{_part}_n", getattr(acc, f"deact_{_part}_n") + 1)
            if _rev:
                setattr(acc, f"deact_{_part}_rev_n", getattr(acc, f"deact_{_part}_rev_n") + 1)
        if frecord is not None and s_node not in state.rev_last_face:
            append_forward_release(
                frecord,
                state,
                step,
                s_node,
                (_lane, _excess, _xm, _xsl, _nc, _raw, _ncs),
                cur_coords,
            )
        if record is not None:
            append_release(record, state, step, s_node, _lane, _excess)
        if _lane == "overlap":
            acc.deact_overlap_n += 1
            acc.deact_overlap_rev_n += int(_rev)  # the partition's reverse share
        elif _lane == "passive":
            acc.deact_overlap_passive_n += 1
        elif _lane == "unclassified":
            acc.deact_unclassified_n += 1
        elif _lane == "transfer_loaded":
            acc.deact_transfer_loaded_n += 1
        elif _lane == "deletion":
            acc.deact_deletion_n += 1
    else:
        _lane = None
    _prev_map = _normal_force_prev.get(int(s_node))
    _w_n = 0.0
    if _prev_map:  # unloading endpoint-rule indicator 1/2 |F_prev · du| (an empty map books 0)
        _w_n = (
            -0.5 * kernels.nodal_work(_prev_map, du_nodes)
            if endpoint_work is None
            else endpoint_work(_prev_map, None)
        )
        acc.trunc_abs += abs(_w_n)
    _rw, _E, _rs = pair_separation_update(
        _engage,
        _normal_force_prev,
        s_node,
        du_nodes,
        nodal_work=kernels.nodal_work,
        endpoint_work=endpoint_work,
    )
    acc.weight_remark += _rw
    acc.weight_remark_n += _rw
    # RW=W-S, RS=-E-S. removed_contact_energy independently prices explicit
    # removal's E, leaving RW-E=W+RS. The absolute sum preserves closure
    # work and energy/ force-history inconsistency without cancellation
    # against the release.
    _gross_n = abs(_w_n) + abs(_rs) if material_removed or _lane == "deletion" else abs(_rw)
    acc.weight_gross += _gross_n
    acc.weight_gross_n += _gross_n
    acc.area_remark += _rs  # stiffness re-marking: the cap's kink remainder, 0 when uncapped
    acc.area_gross += abs(_rs)
    if _E > 0.0 or _rw != 0.0:
        acc.sep_events += 1
        acc.sep_E += _E
    _Et_rel = 0.0
    _w_t = 0.0
    for key in history_keys_for_node(state.slip_history, s_node):
        energy, work = state.release_spring(
            key, acc, du_nodes, kernels, endpoint_work=endpoint_work
        )
        _w_t += work
        _Et_rel += energy
    if _lane == "deletion":  # the stored energy the deletion removed the support of: ONE definition
        acc.deletion_E += _E + _Et_rel
    if step is not None:
        # (counters) the FIRST closure of the window only: the sweep calls
        # this every forceless step of the grace window and the later calls
        # are idempotent: setdefault retains the first closure's energy.
        _engage["closed_at"].setdefault(s_node, (int(step), float(_Et_rel)))
    return _w_n, _w_t


def close_and_drop_pair(
    state: "ContactState",
    node: int,
    du_nodes: npt.NDArray[np.float64],
    acc: ContactStepAccum,
    *,
    kernels: "ContactKernels",
    step: int,
    deletion: bool = False,
    endpoint_work: Callable[..., Any] | None = None,
) -> int:
    """Close a departed slave node's pair, then drop its pairing identity.

    `deletion` is an explicit material-removal assertion by the rebuild:
    its old master owner died, or the departed slave has no live incident
    element. Its stored normal and stick energies are rerouted to the
    removal channel, with the same closure work/history arithmetic. Returns
    1 if a pair was closed.
    """
    st = state.engage
    closed = 0
    if node in st["last_active"]:
        removed = 0.0
        if deletion:
            energies = [float(st["E"].get(node, 0.0))] + [
                float(state.slip_stored_E.get(k, 0.0))
                for k in history_keys_for_node(state.slip_history, node)
            ]
            if not all(np.isfinite(e) and e >= 0.0 for e in energies):
                raise ValueError(
                    "contact deletion closure needs finite nonnegative stored energies"
                )
            for energy in energies:
                removed += energy
            if not np.isfinite(removed):
                raise ValueError("non-finite contact deletion closure energy")
        _contact_close_pair(
            state,
            node,
            du_nodes,
            acc,
            kernels=kernels,
            step=step,
            material_removed=deletion,
            endpoint_work=endpoint_work,
        )
        if deletion:
            acc.deletion_E += removed
        closed = 1
    for key in ENGAGEMENT_FIELDS:
        if key in st:
            st[key].pop(node, None)
    state.normal_force_prev.pop(int(node), None)
    state.gap_prev.pop(int(node), None)
    for d in (
        state.slip_history,
        state.slip_normal,
        state.slip_frame,
        state.slip_stored_E,
        state.ft_nodal_prev,
    ):
        for k in history_keys_for_node(d, node):
            d.pop(k, None)
    return closed


def remap_role_histories(
    state: "ContactState",
    old2new: npt.NDArray[np.int64],
    du_nodes: npt.NDArray[np.float64],
    acc: ContactStepAccum,
    *,
    kernels: "ContactKernels",
    step: int,
    ev: dict[str, int],
    nodes: Iterable[int] | None = None,
    record: list[Any] | None = None,
    deleted_masters: bool = False,
    deleted_slaves: Iterable[int] = (),
    defer_body: bool = False,
    endpoint_work: Callable[..., Any] | None = None,
) -> int:
    """Remap the selected role's histories to ITS renumbered master faces.

    Removed-face pairs close by default. With explicit `defer_body`, an
    open episode whose master was deleted and whose source remains live
    instead receives a transaction-local -1 carrier. The next
    zero-displacement event must certify the source INSIDE its current
    opposing body and admit its nearest boundary before continuing; OUTSIDE
    closes, uncertainty refuses.

    `nodes` : when both directions share one history their face ids live in
    two index spaces (plate faces under the bullet body's nodes, bullet
    faces under the plate body's), so a map is applied only to the
    population it renumbers; the other population's entries are kept
    untouched. None (one role) applies the map to every key.

    """
    if defer_body and np.any(np.asarray(du_nodes) != 0.0):
        raise ValueError("body episode handoff needs a zero-displacement endpoint")
    st = state.engage
    population = None if nodes is None else set(int(n) for n in nodes)
    deleted_nodes = set(int(n) for n in deleted_slaves)
    deferred = {}
    n_closed = 0
    for node, fid in list(st["face"].items()):
        if population is not None and int(node) not in population:
            continue
        fid = int(fid)
        new = int(old2new[fid]) if 0 <= fid < old2new.size else -1
        if new < 0:
            if (
                defer_body
                and deleted_masters
                and fid >= 0
                and node not in deleted_nodes
                and node in st["last_active"]
                and node not in st["closed_at"]
            ):
                # Transaction-local body episode: no dead facet remains an
                # admission/search authority. The next zero-X call must
                # prove its current body side and consume this marker.
                deferred[node] = fid
                st["face"][node] = -1
                continue
            if record is not None:
                record.append(_lifecycle_row(state, step, node, 0))
            n_closed += close_and_drop_pair(
                state,
                node,
                du_nodes,
                acc,
                kernels=kernels,
                step=step,
                deletion=(deleted_masters and 0 <= fid < old2new.size) or node in deleted_nodes,
                endpoint_work=endpoint_work,
            )
        else:
            st["face"][node] = new
    for node, obs in list(state.gap_prev.items()):
        if population is not None and int(node) not in population:
            continue
        fid = int(obs.face)
        new = int(old2new[fid]) if 0 <= fid < old2new.size else -1
        if new < 0:
            state.gap_prev.pop(node, None)
        elif new != fid:
            state.gap_prev[node] = OnsetObservation(
                obs.step, obs.signed_gap, new, obs.weights, obs.vertices
            )
    n_keys = 0
    for d in (
        state.slip_history,
        state.slip_normal,
        state.slip_frame,
        state.slip_stored_E,
        state.ft_nodal_prev,
    ):
        # Relabel a detached channel: a surviving ID may be another old
        # key. In-place pop/set loses histories for swaps and upward
        # renumbering.
        previous = list(d.items())
        d.clear()
        for key, val in previous:
            node, fid = key
            if population is not None and int(node) not in population:
                d[key] = val
                continue
            fid = int(fid)
            new = int(old2new[fid]) if 0 <= fid < old2new.size else -1
            carry = deferred.get(node) == fid
            if new < 0 and not carry:
                # a stick key on a removed face of a pair that was not
                # active: its stored tangential energy is released, the key
                # dropped
                if d is state.slip_stored_E:
                    deleted = (deleted_masters and 0 <= fid < old2new.size) or node in deleted_nodes
                    if deleted and not (np.isfinite(float(val)) and float(val) >= 0.0):
                        raise ValueError(
                            "contact deletion closure needs finite nonnegative stored energies"
                        )
                    acc.released_Et += float(val)
                    if deleted:
                        acc.deletion_E += float(val)
            else:
                d[(node, -1 if carry else new)] = val
                n_keys += int(new != fid)
    ev["pairs_closed"] += n_closed
    ev["keys_remapped"] += n_keys
    return n_closed


def _orphan_split(
    old_slaves: list[int],
    new_nodes: Iterable[int | np.integer[Any]],
    retained: dict[int, tuple[float, float | None]],
    live: npt.NDArray[np.bool_],
    retain: bool,
    A_ref: npt.NDArray[np.float64],
    layer_nodes: npt.NDArray[np.float64] | None,
    body: str,
) -> tuple[list[int], dict[int, tuple[float, float | None]]]:
    """Split lost slaves: a node leaves contact only when its mass does.

    Returns (gone, retained'): `gone`, the slaves that left the surface and
    leave contact (closed and dropped by the caller), and the body's
    retained orphans, extended by the slaves that left the surface with no
    live cell (`live` False) when `retain` (limits.orphan_node_policy
    'retain' with the exposure on): each keeps its last live reference
    tributary area A_ref[n] and layer stiffness, read here BEFORE the
    caller resets them. Under exposure a vertex of a live cell lies on a
    live face (the face-connected star of a manifold vertex holds a
    live-dead or live-exterior face through it), so a slave that left the
    surface while a cell of it lives contradicts that assumption: refused.
    """
    lost = set(int(v) for v in old_slaves) - set(int(v) for v in new_nodes) - set(retained)
    if not retain:
        return sorted(lost), retained
    orphans = sorted(n for n in lost if not live[n])
    gone = sorted(lost - set(orphans))
    if gone:
        raise RuntimeError(
            f"{body} slave nodes {gone[:8]} left the contact surface while a cell of "
            "theirs is live: "
            "under exposure a vertex of a live cell lies on a live face for a manifold "
            "vertex star; "
            "the mesh breaks that assumption here"
        )
    out = dict(retained)
    for n in orphans:
        out[n] = (float(A_ref[n]), None if layer_nodes is None else float(layer_nodes[n]))
    return gone, out


def _removed_owners_dead(
    removed: npt.NDArray[np.int64],
    owners: npt.ArrayLike | None,
    act: npt.NDArray[np.float64],
    body: str,
) -> None:
    """Check that every removed face's owner is dead (activity <= 0)."""
    if owners is None or not len(removed):
        return
    own = np.asarray(owners, dtype=np.int64)
    alive = [int(f) for f in removed if int(f) < len(own) and act[int(own[int(f)])] > 0.0]
    if alive:
        raise RuntimeError(f"{body} faces removed with a live owner: {alive[:8]}")


def rebuild_eroded_surface(
    cfg: "Config | None",
    topo: "ContactTopology",
    setup: "ContactSetup",
    state: "ContactState",
    cell_active: npt.NDArray[np.float64],
    cur_coords: npt.NDArray[np.float64],
    du_nodes: npt.NDArray[np.float64],
    *,
    kernels: "ContactKernels",
    step: int,
    record: list[Any] | None = None,
    defer_body: bool = False,
    previous_coordinates: npt.NDArray[np.float64] | None = None,
) -> tuple[ContactStepAccum, dict[str, tuple[int, int, int]]] | tuple[None, None]:
    """Rebuild each body's active contact surface after element deletion.

    A face is active exactly when one of its owners is active; the face
    leaves with its owner and an interior face is exposed by its
    neighbour's deletion, oriented outward from the survivor
    (imppy/contact/surface.py). If no face changed, no lifecycle transfer
    is needed; caches and activity support may still be refreshed.
    `du_nodes` is the completed interval's nodal displacement (the
    coordinates now minus the ones at the last contact evaluation): the
    closures book the previous endpoint map's half-work over it, the rule
    of every closure. Returns (acc, info) with the closures' bookkeeping
    for the caller's energy_transfers, or (None, None). `record` : a list
    that receives the per-birth record's lifecycle rows -- the
    closures / transfers / departures (from the producer, native or
    Python), the slaves entering a slave set (action 3) and the exposed
    master faces (action 4).
    """
    adj = topo.adjacency
    if adj is None:
        return None, None
    _endpoint_work = bind_endpoint_work(cur_coords, previous_coordinates)
    act = np.asarray(cell_active, dtype=float)
    if act.shape != (adj.n_el,):
        raise RuntimeError(
            f"cell_active has shape {act.shape}, expected ({adj.n_el},) for the contact mesh"
        )
    acc = ContactStepAccum()
    ev = topo.surface_events
    info = {}
    native_lifecycle = getattr(kernels, "contact_lifecycle", None) is not None
    # with both directions in one history, a face map is applied only to
    # the body whose nodes pair with those faces: the plate map to the
    # bullet body's nodes, the bullet map to the plate body's. Body
    # membership (not the current surface list) so that no node of a
    # population can be missed; None keeps the one-role path bit-identical.
    _both = bool(setup.forward_pass and setup.reverse_pass)
    _bullet_body = list(int(v) for v in topo.bullet_verts_sorted) if _both else None
    _plate_body = list(int(v) for v in topo.plate_verts_arr) if _both else None
    # ---- the plate: the forward masters, the reverse slaves
    # ---- (EXPOSURE) witnesses call the rebuild without a configuration:
    # the default is the eroding surface
    _expose = True if cfg is None else bool(getattr(cfg.contact, "expose_interior", True))
    # orphan slave nodes stay in contact with their retained mass
    # ('retain'); under 'freeze' they leave the dynamics and the contact
    # set. `_live`: the vertices of the live cells (activity > 0, the
    # faces' existence rule).
    _retain = _expose and (
        cfg is None or getattr(cfg.limits, "orphan_node_policy", "retain") == "retain"
    )
    _live = np.zeros(len(setup.ref_coords), dtype=bool)
    for e in np.flatnonzero(act > 0.0):
        _live[list(adj.el_verts[e])] = True

    def drop_departed(nodes: list[int], rows: list[tuple[float, ...]] | None) -> None:
        """Close departing nodes before publishing the new surface."""
        for node in nodes:
            if rows is not None and (
                node in state.engage["last_active"] or node in state.engage["face"]
            ):
                rows.append(_lifecycle_row(state, step, node, 2))
            ev["pairs_closed"] += close_and_drop_pair(
                state,
                node,
                du_nodes,
                acc,
                kernels=kernels,
                step=step,
                deletion=not _live[node],
                endpoint_work=_endpoint_work,
            )
            state.rev_last_face.pop(node, None)
            state.rev_entry_normal.pop(node, None)
        if state.last_master_face[0] is not None:
            state.last_master_face[0][nodes] = -1
            state.last_master_xieta[0][nodes] = 0.0

    _layer_old = topo.layer_stiffness[0]
    new_p = active_surface(
        adj,
        act,
        0,
        setup.ref_coords,
        selected_exterior=topo.master_keys_initial,
        expose_interior=_expose,
    )
    _physical_changed = update_physical_boundary(topo, new_p, 0)
    old_p = (
        topo.master_el_verts_ord[0]
        if topo.master_el_verts_ord[0] is not None
        else topo.master_el_verts
    )
    o2n_p, added_p = face_id_map(old_p, new_p.loops)
    removed_p = np.where(o2n_p < 0)[0]
    _removed_owners_dead(removed_p, topo.owner_el_plate[0], act, "plate")
    if removed_p.size or added_p.size:
        gone_p: list[int] = []
        if setup.reverse_pass:  # the reverse slaves that leave contact; orphans are retained
            gone_p, topo.retained_slaves[0] = _orphan_split(
                topo.plate_slave_nodes,
                new_p.nodes,
                topo.retained_slaves[0],
                _live,
                _retain,
                topo.A_ref_plate,
                None if _layer_old is None else _layer_old.plate_node,
                "plate",
            )
        _rows: list[tuple[float, ...]] | None = [] if record is not None else None
        if native_lifecycle:
            gone = gone_p
            _operator.apply_topology_change(
                kernels,
                state,
                o2n_p,
                gone,
                du_nodes,
                step,
                acc,
                ev,
                role=setup.forward_pass,
                forward=True,
                reverse=False,
                nodes=_bullet_body,
                record=_rows,
                deleted_masters=True,
                deleted_slaves=[n for n in gone if not _live[n]],
                defer_body=defer_body,
                current_coordinates=cur_coords,
                previous_coordinates=previous_coordinates,
            )
        elif setup.forward_pass:
            remap_role_histories(
                state,
                o2n_p,
                du_nodes,
                acc,
                kernels=kernels,
                step=step,
                ev=ev,
                nodes=_bullet_body,
                record=_rows,
                deleted_masters=True,
                deleted_slaves=[n for n in gone_p if not _live[n]],
                defer_body=defer_body,
                endpoint_work=_endpoint_work,
            )
        lmf = None if native_lifecycle else state.last_master_face[0]
        if lmf is not None:
            hit = lmf >= 0
            lmf[hit] = o2n_p[lmf[hit]]
            state.last_master_xieta[0][lmf < 0] = 0.0
        if gone_p and not native_lifecycle:
            drop_departed(gone_p, _rows)
        publish_rebuilt_surface(
            topo,
            setup,
            new_p,
            adj,
            body=0,
            added=added_p,
            step=step,
            record=record,
            history_rows=_rows,
        )
        info["plate"] = (int(removed_p.size), int(added_p.size), len(new_p.loops))
    # ---- the bullet: the forward slaves, the reverse masters ----
    new_b = active_surface(adj, act, 1, setup.ref_coords, expose_interior=_expose)
    _physical_changed = update_physical_boundary(topo, new_b, 1) or _physical_changed
    o2n_b, added_b = face_id_map(topo.bullet_surf_faces, new_b.loops)
    removed_b = np.where(o2n_b < 0)[0]
    _removed_owners_dead(removed_b, topo.owner_el_bsurf[0], act, "bullet")
    if removed_b.size or added_b.size:
        _zone = topo.forward_slave_zone_set  # (PARTITION) None = every bullet surface node
        gone_b: list[int] = []
        if setup.forward_pass:  # the forward slaves that leave contact; orphans are retained
            gone_b, topo.retained_slaves[1] = _orphan_split(
                topo.slave_nodes,
                [v for v in new_b.nodes if _zone is None or int(v) in _zone],
                topo.retained_slaves[1],
                _live,
                _retain,
                topo.A_ref_bullet,
                None if _layer_old is None else _layer_old.bullet_node,
                "bullet",
            )
        _rows = [] if record is not None else None
        if native_lifecycle:
            gone = gone_b
            _operator.apply_topology_change(
                kernels,
                state,
                o2n_b,
                gone,
                du_nodes,
                step,
                acc,
                ev,
                role=setup.reverse_pass,
                forward=False,
                reverse=True,
                nodes=_plate_body,
                record=_rows,
                deleted_masters=True,
                deleted_slaves=[n for n in gone if not _live[n]],
                defer_body=defer_body,
                current_coordinates=cur_coords,
                previous_coordinates=previous_coordinates,
            )
        elif setup.reverse_pass:
            remap_role_histories(
                state,
                o2n_b,
                du_nodes,
                acc,
                kernels=kernels,
                step=step,
                ev=ev,
                nodes=_plate_body,
                record=_rows,
                deleted_masters=True,
                deleted_slaves=[n for n in gone_b if not _live[n]],
                defer_body=defer_body,
                endpoint_work=_endpoint_work,
            )
        for node, fid in () if native_lifecycle else list(state.rev_last_face.items()):
            fid = int(fid)
            new = int(o2n_b[fid]) if 0 <= fid < o2n_b.size else -1
            if new < 0:
                state.rev_last_face.pop(node, None)
                state.rev_entry_normal.pop(node, None)
            else:
                state.rev_last_face[node] = new
        if gone_b and not native_lifecycle:
            drop_departed(gone_b, _rows)
        publish_rebuilt_surface(
            topo,
            setup,
            new_b,
            adj,
            body=1,
            added=added_b,
            step=step,
            record=record,
            history_rows=_rows,
            slave_zone=_zone,
        )
        info["bullet"] = (int(removed_b.size), int(added_b.size), len(new_b.loops))
    if _physical_changed:
        ev["physical_changes"] = ev.get("physical_changes", 0) + 1
    if not info:
        return None, None
    _layer_prev = topo.layer_stiffness[0]
    if cfg is not None and _layer_prev is not None:
        topo.layer_stiffness[0] = contact_layer_stiffness(
            cfg,
            topo.master_el_verts,
            topo.owner_plate[0],
            topo.bullet_surf_faces,
            owner_arrays(topo.bullet_surf_faces, topo.owner_el_bsurf[0], adj.el_verts),
            setup.ref_coords,
            elements=_layer_prev.elements,
            active=cell_active,
        )
        # Retained mass without volume support keeps its declared numerical
        # carrier until a separate orphan model replaces that surrogate.
        for body, names in (
            (0, ("plate_K", "plate_A", "plate_tau")),
            (1, ("bullet_K", "bullet_A", "bullet_tau")),
        ):
            for name in names:
                nodes, previous = getattr(topo.layer_stiffness[0], name), getattr(_layer_prev, name)
                for node in topo.retained_slaves[body]:
                    nodes[node] = previous[node]
    ev["orphan_nodes_in_contact"] = len(topo.retained_slaves[0]) + len(
        topo.retained_slaves[1]
    )  # a gauge
    ev["rebuilds"] += 1
    ev["faces_removed"] += int(removed_p.size + removed_b.size)
    ev["faces_exposed"] += int(added_p.size + added_b.size)
    ev["released_E"] += float(acc.released_E + acc.sep_E)
    ev["released_Et"] += float(acc.released_Et)
    return acc, info


def _build_contact_search_static(
    topo: "ContactTopology", setup: "ContactSetup", state: "ContactState"
) -> dict[str, Any]:
    """Build local search indices only, publishing no validity evidence.

    A requester receives current geometry/invalidity from physical face
    owners. Relabeling that view requires new indices, not owner-cell
    certification. Serial/owner geometry calls separately add the validity
    tables below.
    """
    ensure_master_contact_cache(topo, setup, state)
    master_el_verts_ord = topo.master_el_verts_ord[0]
    bullet_master_el_verts = topo.bullet_master_el_verts
    forward = topo.face_connectivity[0]
    if forward is None:
        forward = ContactFaceConnectivity.from_loops(master_el_verts_ord)
    reverse = topo.face_connectivity[1]
    if reverse is None:
        reverse = ContactFaceConnectivity.from_loops(bullet_master_el_verts)
    S: dict[str, Any] = {"fwd_" + key: value for key, value in forward.search_indices().items()}
    S["fwd_vert_off"], S["fwd_vert_flat"] = forward.offsets, forward.vertices
    rings = topo.master_ring_ordered[0]
    S["fwd_ring_offsets"] = np.r_[0, np.cumsum([len(row) for row in rings])].astype(np.int64)
    S["fwd_ring_faces"] = np.fromiter((face for row in rings for face in row), dtype=np.int64)
    S["fwd_slave_nodes"] = np.asarray(topo.slave_nodes, dtype=np.int64)
    S.update(("b_" + key, value) for key, value in reverse.search_indices().items())
    S["b_vert_off"], S["b_vert_flat"] = reverse.offsets, reverse.vertices
    S["plate_slave_arr"] = np.asarray(topo.plate_slave_nodes, dtype=np.int64)
    # (PAIR) edge adjacency of the bullet faces, for the deep-pair
    #        continuity test
    _b_nb = list(face_edge_neighbors(enumerate(bullet_master_el_verts)).values())
    S["b_neighbors"] = _b_nb
    # Numbering-scoped adjacency crosses the native boundary as contiguous
    # buffers, not thousands of Python containers on every evaluation.
    for prefix, neighbors in (("fwd", topo.master_neighbors[0]), ("b", _b_nb)):
        S[prefix + "_neighbor_offsets"] = np.r_[
            0, np.cumsum([len(row) for row in neighbors])
        ].astype(np.int64)
        S[prefix + "_neighbor_indices"] = np.fromiter(
            (node for row in neighbors for node in row), dtype=np.int64
        )
    return S


def _ensure_contact_search_static(
    topo: "ContactTopology", setup: "ContactSetup", state: "ContactState"
) -> dict[str, Any]:
    """Return indices for given geometry; claim no owner certificate."""
    indices = topo.fast_static[0]
    if indices is None:
        indices = _build_contact_search_static(topo, setup, state)
        topo.fast_static[0] = indices
    return indices


def _ensure_fast_contact_static(
    cfg: "Config",
    topo: "ContactTopology",
    setup: "ContactSetup",
    state: "ContactState",
    *,
    kernels: "ContactKernels | None" = None,
) -> dict[str, Any]:
    """Promote search indices to checked owner geometry, atomically.

    Search-only caches carry no owner evidence. Reference checks belong to
    setup and reuse only identical coordinates and certificate callables.
    Current deformed certificates remain evaluation-local.
    """
    previous_static = topo.fast_static[0]
    policy = reference_check_policy(cfg, kernels)
    previous = topo.reference_checks[0]
    if (
        previous_static is not None
        and "fwd_val_groups" in previous_static
        and previous is not None
        and previous.policy == policy
    ):
        return previous_static
    # Failed promotion or a changed check must leave the published cache
    # intact.
    static = (
        _build_contact_search_static(topo, setup, state)
        if previous_static is None
        else dict(previous_static)
    )
    static.pop("native_owner_topology", None)
    checks = prepare_reference_checks(
        static, topo, setup.ref_coords, cfg.contact.quad_degeneracy_eps, previous, policy, kernels
    )
    topo.reference_checks[0] = checks
    topo.fast_static[0] = static
    return static


def _contact_face_validity(
    cfg: "Config",
    S: dict[str, Any],
    tag: str,
    cur_coords: npt.NDArray[np.float64],
    quad_idx: npt.NDArray[np.int64],
    quad_verts: npt.NDArray[np.int64],
    *,
    kernels: "ContactKernels",
    face_sel: npt.NDArray[np.integer[Any]] | npt.NDArray[np.bool_] | None = None,
    evidence_out: dict[str, npt.NDArray[Any]] | None = None,
) -> tuple[npt.NDArray[np.bool_], dict[str, int]]:
    """Certify one pass's owner elements and quad and triangular faces.

    Returns (invalid_face_mask, counts) with counts = {inverted, undecided,
    degenerate_el, folded, degenerate}: an owner element NOT certified
    positive (verdict -1 / 0; a verdict-2 owner -- certified positive,
    ratio <= EPS_J -- is admissible, degenerate_el its diagnostic count).
    Verdict 3 is also certified positive but its EPS_J band is
    unclassified; it increments neither the low-point nor the
    unproved-positivity counter. An uncertified / degenerate face (the quad
    certificate; for triangles the quads' inequality 2A > 4 eps maxedge^2,
    triangle_face_validity, counted in 'degenerate') masks the face for the
    step (fail closed). The 'folded' counter is not proof of volume
    inversion. evidence_out : filled with the per-cell results of this
    evaluation -- verdict (9: not certified), the rounding reserve tau and
    the smallest top-level coefficient bmin -- for _reserve_evidence. These
    are raw floating values even when UNKNOWN is completed by exact proof.
    """
    el_bad = np.zeros(S[tag + "_val_n_el"], dtype=bool)
    el_verdict = np.full(S[tag + "_val_n_el"], 9, dtype=np.int64)
    el_tau, el_bmin = np.zeros(S[tag + "_val_n_el"]), np.zeros(S[tag + "_val_n_el"])
    counts = {"inverted": 0, "undecided": 0, "degenerate_el": 0, "folded": 0, "degenerate": 0}
    # Certify each owner once when any incident face is selected; its
    # verdict applies to all its faces. Unselected owners remain
    # uncertified. This certificate scope is NOT a conservative search or
    # history-support cull. Reference-configuration checks remain
    # whole-surface.
    el_sel = None
    if face_sel is not None:
        el_sel = np.zeros(S[tag + "_val_n_el"], dtype=bool)
        el_sel[S[tag + "_val_face_el"][face_sel]] = True
    for nv, (ids, verts, sign) in S[tag + "_val_groups"].items():
        if ids.size == 0:
            continue
        if el_sel is not None:
            rows = el_sel[ids]
            if not np.any(rows):
                continue
            ids, verts = ids[rows], verts[rows]
            sign = sign[rows] if np.ndim(sign) else sign
        v, _, tau, bmin = (
            kernels.hex_certificate
            if nv == 8
            else kernels.wedge_certificate
            if nv == 6
            else kernels.tet_certificate
        )(cur_coords[verts], sign)
        # Exact completion changes admission, never the floating formation
        # reserve. Its exact full-cell proof has no reusable floating
        # margin.
        unknown = np.flatnonzero(v == 0)
        if unknown.size:
            from imppy.contact.membership import complete_cell_certificate

            for row in unknown:
                v[row] = complete_cell_certificate(
                    cur_coords[verts[row]], sign[row] if np.ndim(sign) else sign
                )
        el_verdict[ids], el_tau[ids], el_bmin[ids] = v, tau, bmin
        counts["inverted"] += int((v == -1).sum())
        counts["undecided"] += int((v == 0).sum())
        counts["degenerate_el"] += int((v == 2).sum())
        el_bad[ids[~contact_cell_positive(v)]] = True
    bad = el_bad[S[tag + "_val_face_el"]]
    if quad_idx.size:
        vq = kernels.quad_face_validity(cur_coords[quad_verts], cfg.contact.quad_degeneracy_eps)
        counts["folded"] += int((vq == -1).sum())
        counts["degenerate"] += int((vq == 0).sum())
        bad[quad_idx[vq != 1]] = True
    tri_idx = S.get(tag + "_tri_idx")
    if tri_idx is not None and len(tri_idx):
        vt = kernels.triangle_face_validity(
            cur_coords[S[tag + "_tri_verts"]], cfg.contact.quad_degeneracy_eps
        )
        counts["degenerate"] += int((vt != 1).sum())
        bad[np.asarray(tri_idx)[vt != 1]] = True
    if evidence_out is not None:
        evidence_out.update(verdict=el_verdict, tau=el_tau, bmin=el_bmin)
    return bad, counts


_RESERVE_ROWS = 16


def _reserve_evidence(
    evidence: dict[str, npt.NDArray[Any]],
    face_el: npt.NDArray[np.int64],
    flipped: npt.NDArray[np.bool_],
) -> dict[str, float | list[tuple[int, int, float, float]]]:
    """Return the certificate-reserve block of one pass (tau_ratio_max).

    An exact-completed owner retains its failed floating proposal's tau;
    that value does not vouch for the exact proof or supply a motion
    margin. This lane has no cache; the native lane reports a reused
    floating verdict at its original tau (numpy's argmax: lowest cell on
    ties, first NaN wins; 0 and cell -1 when none). flip_v2 denotes the
    owner-centroid flips of unmasked faces whose owner is verdict 2: a
    diagnostic report, not a run reason (a heuristic does not overrule the
    positivity certificate), with the first rows (face, owner cell, bmin,
    tau). flipped: the faces with an owner-centroid flip and no validity
    mask.
    """
    # Exact-completed owners retain the attempted floating tau/bmin; these
    # diagnostics do not claim that the floating inequality proved
    # admission.
    from imppy.fem.validity import EPS_J

    verdict, tau, bmin = evidence["verdict"], evidence["tau"], evidence["bmin"]
    fresh = np.flatnonzero(contact_cell_positive(verdict))
    ratio = tau[fresh] / EPS_J
    k = int(np.argmax(ratio)) if fresh.size else -1
    faces = np.flatnonzero(flipped & (verdict[face_el] == 2))
    return dict(
        tau_ratio_max=float(ratio[k]) if k >= 0 else 0.0,
        tau_cell=int(fresh[k]) if k >= 0 else -1,
        flip_v2=int(faces.size),
        flip_v2_rows=[
            (int(f), int(face_el[f]), float(bmin[face_el[f]]), float(tau[face_el[f]]))
            for f in faces[:_RESERVE_ROWS]
        ],
    )


def _geometry_activity(
    nodal: npt.ArrayLike | None, owner: npt.ArrayLike | None, n_nodes: int, n_faces: int
) -> tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None]:
    """Validate both layouts. Face owners take precedence over nodes."""
    nodes = None if nodal is None else np.asarray(nodal, dtype=float)
    faces = None if owner is None else np.asarray(owner, dtype=float)
    if nodes is not None and nodes.shape != (n_nodes,):
        raise ValueError("contact geometry requires one activity per coordinate")
    if faces is not None:
        if faces.shape != (n_faces,):
            raise ValueError("contact geometry requires one activity per face")
        nodes = None
    active = faces if faces is not None else nodes
    if active is not None and (not np.isfinite(active).all() or active.min(initial=0.0) < 0.0):
        raise ValueError("contact geometry activity must be finite and nonnegative")
    return nodes, faces


def fast_fwd_precompute(
    cfg: "Config",
    topo: "ContactTopology",
    setup: "ContactSetup",
    state: "ContactState",
    cur_coords: npt.NDArray[np.float64],
    ca_arr: npt.ArrayLike | None,
    ca_thr: float,
    *,
    kernels: "ContactKernels",
    face_act: npt.ArrayLike | None = None,
    bullet_bounds: tuple[npt.NDArray[np.float64], ...] | None = None,
    masked_out: list[int] | None = None,
    reserve_out: dict[str, float | list[Any]] | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
    int,
    int,
    dict[str, int],
]:
    """Compute current owner geometry and full element/face certificates.

    The native bundle fuses triangle/quad geometry, diagnostics and
    owner/face certificates. The Python bundle retains the explicit
    reference pipeline. Geometry remains complete for normal-prism search
    and out-of-footprint history. Reference loop orientation is retained
    under deformation; the owner-centroid diagnostic never changes the
    normal or masks a face. Only the validity certificate and erosion
    determine invalidity.
    """
    ca_arr, face_act = _geometry_activity(
        ca_arr, face_act, len(cur_coords), len(topo.master_el_verts)
    )
    S = _ensure_fast_contact_static(cfg, topo, setup, state, kernels=kernels)
    master_el_verts_ord = topo.master_el_verts_ord[0]
    if bullet_bounds is None:
        bullet = cur_coords[np.asarray(topo.bullet_verts_sorted, dtype=np.int64)]
        bullet_bounds = (bullet.min(axis=0), bullet.max(axis=0))
    if kernels.forward_owner_precompute is not None:
        result, masked, reserve = kernels.forward_owner_precompute(
            cur_coords,
            S["fwd_vert_off"],
            S["fwd_vert_flat"],
            S["fwd_own_off"],
            S["fwd_own_idx"],
            ca_arr,
            face_act,
            ca_thr,
            np.asarray(bullet_bounds),
            cfg.contact.dip_factor_fwd,
            setup.h_contact,
            S["fwd_val_face_el"],
            S["fwd_val_first_face"],
            S["fwd_val_reference"],
            cfg.contact.quad_degeneracy_eps,
            native_forward_topology(S, setup, kernels),
        )
        if reserve_out is not None:  # the certificate-reserve block (search.hpp CellRecords)
            reserve_out.update(reserve)
        if (
            masked_out is not None
        ):  # (rim rule) the faces live by activity but masked by validity (search.hpp)
            masked_out.extend(int(f) for f in np.flatnonzero(masked))
        return result
    # Complete NumPy reference, also retaining the established polygon
    # path.
    mc, mn, me, master_eroded, inverted, _ = kernels.forward_owner_geometry(
        cur_coords,
        S["fwd_vert_off"],
        S["fwd_vert_flat"],
        S["fwd_own_off"],
        S["fwd_own_idx"],
        ca_arr,
        face_act,
        ca_thr,
        np.asarray(bullet_bounds),
        cfg.contact.dip_factor_fwd,
        setup.h_contact,
    )
    # The kernel applies owner activity to every face. For polygons it
    # leaves nodal activity and geometry to this scalar path.
    for fi in S["fwd_other_idx"]:
        verts = master_el_verts_ord[int(fi)]
        if ca_arr is not None:
            master_eroded[fi] = np.any(ca_arr[verts] < ca_thr)
        pts = cur_coords[verts]
        mc[fi] = pts.mean(axis=0)
        mn[fi] = polygon_normal_newell(pts)
        maxe = 0.0
        for k in range(len(pts)):
            edge = pts[(k + 1) % len(pts)] - pts[k]
            maxe = max(maxe, float(np.linalg.norm(edge)))
        me[fi] = maxe
    n_master_eroded = int(master_eroded.sum())
    n_gross_flip = int(inverted.sum())
    # Retained deep pairs can reach outside the geometric footprint. Eager
    # preparation certifies every candidate; native lazy search certifies
    # each encountered face on demand. A fallback Newell normal is never a
    # proof.
    _evidence: dict[str, npt.NDArray[Any]] = {}
    _vbad, _vcnt = _contact_face_validity(
        cfg,
        S,
        "fwd",
        cur_coords,
        S["fwd_quad_idx"],
        S["fwd_quad_verts"],
        kernels=kernels,
        evidence_out=_evidence,
    )
    # Exact-positive band-unclassified owners keep the gross flip report,
    # without inventing a low-point witness or overriding the positive
    # proof.
    _owner_verdict = _evidence["verdict"][S["fwd_val_face_el"]]
    _vcnt["disagreement"] = int(
        (
            inverted
            & ~_vbad
            & (_owner_verdict != 2)
            & (_owner_verdict != CONTACT_CELL_POSITIVE_UNCLASSIFIED)
        ).sum()
    )
    if reserve_out is not None:
        reserve_out.update(_reserve_evidence(_evidence, S["fwd_val_face_el"], inverted & ~_vbad))
    if masked_out is not None:  # (rim rule) the faces live by activity but masked by validity
        masked_out.extend(int(f) for f in np.flatnonzero(_vbad & ~master_eroded))
    master_eroded |= _vbad
    return (mc, mn, me, master_eroded, n_master_eroded, n_gross_flip, _vcnt)


def fast_rev_precompute(
    cfg: "Config",
    topo: "ContactTopology",
    setup: "ContactSetup",
    state: "ContactState",
    cur_coords: npt.NDArray[np.float64],
    ca_arr: npt.ArrayLike | None,
    ca_thr: float,
    *,
    kernels: "ContactKernels",
    face_act: npt.ArrayLike | None = None,
    masked_out: list[int] | None = None,
    reserve_out: dict[str, float | list[Any]] | None = None,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
    int,
    int,
    dict[str, int],
]:
    """(reverse face preparation) Batched bullet master-face precompute.

    Erosion skip (counted), Newell normal (double-normalized exactly as the
    scalar caller does), outward orientation and max edge. Geometry
    includes every valid live face; proximity is query-local and cannot
    hide custody. Also flags near-degenerate quads (Newell area
    < eps*maxedge^2, i.e. collinear-collapsed) so the batched search routes
    them through the exact scalar closest-point helper instead of the
    ill-conditioned batched Gauss-Newton kernel; see
    contact.quad_degeneracy_eps. Returns (active global ids ascending,
    compact centroids/normals, compact degenerate-quad mask,
    n_bmaster_eroded, n_gross_flip, validity counts).
    """
    bullet_master_el_verts = topo.bullet_master_el_verts
    n_b = len(bullet_master_el_verts)
    ca_arr, face_act = _geometry_activity(ca_arr, face_act, len(cur_coords), n_b)
    S = _ensure_fast_contact_static(cfg, topo, setup, state, kernels=kernels)
    bc_all = np.zeros((n_b, 3))
    bn_all = np.zeros((n_b, 3))
    deg_all = np.zeros(n_b, dtype=bool)
    active = np.zeros(n_b, dtype=bool)
    n_eroded = 0
    for idxs, vmat in ((S["b_tri_idx"], S["b_tri_verts"]), (S["b_quad_idx"], S["b_quad_verts"])):
        if idxs.size == 0:
            continue
        if face_act is not None:
            er = face_act[idxs] < ca_thr
        elif ca_arr is None:
            er = np.zeros(idxs.size, dtype=bool)
        else:
            er = np.any(ca_arr[vmat] < ca_thr, axis=1)
        n_eroded += int(er.sum())
        P = cur_coords[vmat]
        c, nunit, maxe, nnraw = kernels.face_group_geometry(P)
        if vmat.shape[1] == 4:
            # Near-rank-1 quads: Newell area (= 0.5*|nraw|) at
            # fp-cancellation level relative to the face extent. Routing
            # them through the scalar helper removes the detA knife-edge
            # from the batched GN kernel (deterministic, path-independent
            # decision).
            deg_all[idxs] = (
                (~np.isfinite(nnraw))
                | (nnraw < 1e-20)
                | (0.5 * nnraw < cfg.contact.quad_degeneracy_eps * maxe * maxe)
            )
        # Scalar caller re-normalizes the (already unit) Newell normal.
        nn1 = np.linalg.norm(nunit, axis=1)
        ok1 = nn1 > 1e-20
        bn = np.where(
            ok1[:, None], nunit / np.where(ok1, nn1, 1.0)[:, None], np.array([0.0, 0.0, 1.0])
        )
        bc_all[idxs] = c
        bn_all[idxs] = bn
        active[idxs] = ~er
    # Rare non-tri/quad faces: exact scalar computation.
    for bi in S["b_other_idx"]:
        bverts = bullet_master_el_verts[int(bi)]
        if (face_act is not None and face_act[bi] < ca_thr) or (
            ca_arr is not None and np.any(ca_arr[bverts] < ca_thr)
        ):
            n_eroded += 1
            continue
        bpts = cur_coords[bverts]
        bc = bpts.mean(axis=0)
        bc_all[bi] = bc
        bnvec = polygon_normal_newell(bpts)
        bnn = np.linalg.norm(bnvec)
        bn_all[bi] = bnvec / bnn if bnn > 1e-20 else (0.0, 0.0, 1.0)
        active[bi] = True
    # (INVERSION) mirror of the forward test on the bullet faces
    _own_cb = np.zeros((n_b, 3))
    if S["b_own_idx"].size:
        _ovb = cur_coords[S["b_own_idx"]]
        for _k in range(3):  # as on the forward side
            _own_cb[:, _k] = np.bincount(S["b_own_ptr"], weights=_ovb[:, _k], minlength=n_b)
        _own_cb /= np.maximum(S["b_own_cnt"], 1)[:, None]
    _inv_b = np.zeros(n_b, dtype=bool)
    _tqb = np.concatenate([S["b_tri_idx"], S["b_quad_idx"]])
    if _tqb.size:
        _inv_b[_tqb] = ((bn_all[_tqb] * (bc_all[_tqb] - _own_cb[_tqb])).sum(axis=1) < 0.0) & active[
            _tqb
        ]
    n_gross_flip = int(_inv_b.sum())
    _evidence_b: dict[str, npt.NDArray[Any]] = {}
    _vbad_b, _vcnt_b = _contact_face_validity(
        cfg,
        S,
        "b",
        cur_coords,
        S["b_quad_idx"],
        S["b_quad_verts"],
        kernels=kernels,
        evidence_out=_evidence_b,
    )
    _owner_verdict_b = _evidence_b["verdict"][S["b_val_face_el"]]
    _vcnt_b["disagreement"] = int(
        (
            _inv_b
            & ~_vbad_b
            & (_owner_verdict_b != 2)
            & (_owner_verdict_b != CONTACT_CELL_POSITIVE_UNCLASSIFIED)
        ).sum()
    )
    if reserve_out is not None:
        reserve_out.update(_reserve_evidence(_evidence_b, S["b_val_face_el"], _inv_b & ~_vbad_b))
    if masked_out is not None:  # (rim rule) the faces live by activity but masked by validity
        masked_out.extend(int(f) for f in np.flatnonzero(_vbad_b & active))
    active &= ~_vbad_b
    act = np.where(active)[0]  # ascending = scalar append order
    return (
        act,
        bc_all[act].copy(),
        bn_all[act].copy(),
        deg_all[act].copy(),
        n_eroded,
        n_gross_flip,
        _vcnt_b,
    )


def prepare_reverse_faces(
    cfg: "Config",
    topo: "ContactTopology",
    setup: "ContactSetup",
    state: "ContactState",
    cur_coords: npt.NDArray[np.float64],
    bmel_active_arr: npt.NDArray[np.int64],
    bdeg: npt.NDArray[np.bool_],
    *,
    kernels: "ContactKernels",
    bounds: tuple[npt.NDArray[np.float64], ...] | None = None,
) -> "ReverseFaceGeometry":
    """Prepare the face geometry used by this reverse-search evaluation."""
    S = _ensure_fast_contact_static(cfg, topo, setup, state, kernels=kernels)
    # Physical loop connectivity defines the bilinear map. Never reorder a
    # deformed face by a PCA-plane angle sort. Invalid quads were masked by
    # the owner certificate; flagged lanes retain the exact scalar
    # fallback.
    quad_local = np.full(len(bmel_active_arr), -1, dtype=np.int64)
    act_quad = np.where(S["b_is_quad"][bmel_active_arr] & (~bdeg))[0]
    Vord = np.empty((0, 4), dtype=np.int64)
    Qord = np.empty((0, 4, 3))
    if act_quad.size:
        gq = bmel_active_arr[act_quad]
        Vq = S["b_quad_verts"][S["b_quad_row"][gq]]
        quad_local[act_quad] = np.arange(act_quad.size)
        Qord = cur_coords[Vq]
        Vord = Vq
    minimum, maximum = (
        face_bounds([topo.bullet_master_el_verts[i] for i in bmel_active_arr], cur_coords)
        if bounds is None
        else bounds
    )
    return ReverseFaceGeometry(
        quad_local,
        Vord,
        Qord,
        minimum,
        maximum,
        canonical=np.argsort(bmel_active_arr, kind="stable"),
        box_magnitude=np.maximum(np.abs(minimum), np.abs(maximum)),
    )


def fast_reverse_search(
    cfg: "Config",
    topo: "ContactTopology",
    setup: "ContactSetup",
    state: "ContactState",
    cur_coords: npt.NDArray[np.float64],
    ca_arr: npt.NDArray[np.float64] | None,
    ca_thr: float,
    z_threshold_plate: float,
    bb_min: npt.NDArray[np.float64],
    bb_max: npt.NDArray[np.float64],
    bmel_active_arr: npt.NDArray[np.int64],
    bmc: npt.NDArray[np.float64],
    bmn: npt.NDArray[np.float64],
    bdeg: npt.NDArray[np.bool_],
    *,
    kernels: "ContactKernels",
    return_partials: bool = False,
    queries: ReverseQueryBatch | None = None,
    face_geometry: ReverseFaceGeometry | None = None,
    features: "FeatureEvidence | None" = None,
    bounds: tuple[npt.NDArray[np.float64], ...] | None = None,
    step: int | None = None,
    t_now: float | None = None,
    custody: dict[int, bool] | None = None,
    membership: "MasterCells | None" = None,
    witness: SelectionWitness | None = None,
    masked: list[int] | None = None,
    rim: dict[Any, Any] | None = None,
) -> dict[int, tuple[Any, ...]]:
    """Batched reverse-pass candidate search.

    Reproduces, for every plate slave node surviving the erosion/z/bbox
    prefilters, the scalar per-node search: centroid seeds completed using
    conservative face boxes for both filter phases and previous-face
    custody, closest-point evaluation of each candidate (well-conditioned
    quads via the batched kernel using physical loop connectivity for this
    evaluation; tris/others AND near-degenerate quads via the exact scalar
    helper), and the unfiltered nearest eligible lane, keeping the previous
    lane only at an exact tie. The entry-filtered lane is computed for
    diagnostic witnesses, not selection. `bdeg` is the compact
    Newell-degeneracy mask from fast_rev_precompute. Returns {p_node: (gap,
    verts_ord, weights, n_use, bmel_global, xi_eta, dip)} for nodes with a
    selected face (nodes with no acceptable candidate are absent): xi_eta
    are the parametric coordinates of the selected point (CUSTODY) and dip
    its in-plane distance, consumed by the support guard of the reverse
    acceptance (GUARD).
    """
    S = _ensure_fast_contact_static(cfg, topo, setup, state, kernels=kernels)
    _rev_last_face = state.rev_last_face
    if queries is not None and ca_arr is not None:
        raise ValueError("reverse query batches must be activity-filtered by their caller")
    psn = S["plate_slave_arr"] if queries is None else queries.nodes
    if psn.size == 0 or bmc.shape[0] == 0:
        return {}
    if features is None and queries is None:
        # (one geometric body) the bullet faces that are not lanes (eroded
        # or masked by validity) are no blockers and no feature-normal
        # contributors (cpp/operator.hpp the same)
        features = (
            feature_binding(topo, kernels, True).evidence(
                cur_coords, lanes=bmel_active_arr, masked=masked
            )
            if topo.one_body
            else feature_binding(topo, kernels, True).evidence(cur_coords)
        )
    er = np.zeros(psn.shape[0], dtype=bool)
    if ca_arr is not None:
        ok_len = psn < int(ca_arr.shape[0])
        er[ok_len] = ca_arr[psn[ok_len]] < ca_thr
    X_all = cur_coords[psn] if queries is None else queries.points
    # the same predicate as the forward query: !(x > z) / !(x < lo) && !(x
    # > hi), a NaN coordinate kept
    zok = ~(X_all[:, 2] > z_threshold_plate)
    inbb = ~(np.any(X_all < bb_min, axis=1) | np.any(X_all > bb_max, axis=1))
    tracked = np.asarray([int(n) in _rev_last_face for n in psn], dtype=bool)
    sel = np.where((~er) & ((zok & inbb) | tracked))[0]
    if sel.size == 0:
        return {}
    if custody is None:
        custody = {}
        if step is not None and t_now is not None:
            grace = cfg.contact.grace_transits * setup.h_contact / cfg.properties.c_wave
            for node in psn[sel]:
                node = int(node)
                previous = _rev_last_face.get(node, -1)
                custody[node] = bool(
                    previous >= 0
                    and state.engage["face"].get(node) == previous
                    and in_grace(
                        step,
                        state.engage["last_active"].get(node),
                        t_now,
                        state.engage["last_active_t"].get(node),
                        grace,
                    )
                )
    Xs = X_all[sel]  # (m,3)
    m = sel.size
    # Serial searches prepare geometry here. Direct callers may supply a
    # bundle shared within this evaluation, never across changed
    # coordinates.
    if face_geometry is None:
        face_geometry = prepare_reverse_faces(
            cfg,
            topo,
            setup,
            state,
            cur_coords,
            bmel_active_arr,
            bdeg,
            kernels=kernels,
            bounds=bounds,
        )
    # Bound dense work by query windows. One query may itself need every
    # face, so its support is the irreducible O(n_faces) workspace floor.
    batch_size = max(1, min(64, 65536 // len(bmel_active_arr)))
    result = {}
    for begin in range(0, m, batch_size):
        end = begin + batch_size
        result.update(
            _reverse_search_batch(
                cfg,
                topo,
                state,
                cur_coords,
                bmel_active_arr,
                bmc,
                bmn,
                face_geometry,
                features,
                psn[sel[begin:end]],
                Xs[begin:end],
                kernels=kernels,
                return_partials=return_partials,
                custody=custody,
                membership=membership,
                witness=witness,
                rim=rim,
            )
        )
    return result


def _reverse_search_batch(
    cfg: "Config",
    topo: "ContactTopology",
    state: "ContactState",
    cur_coords: npt.NDArray[np.float64],
    bmel_active_arr: npt.NDArray[np.int64],
    bmc: npt.NDArray[np.float64],
    bmn: npt.NDArray[np.float64],
    face_geometry: "ReverseFaceGeometry",
    features: "FeatureEvidence | None",
    psn: npt.NDArray[np.int64],
    Xs: npt.NDArray[np.float64],
    *,
    kernels: "ContactKernels",
    return_partials: bool,
    custody: dict[int, bool] | None = None,
    membership: "MasterCells | None" = None,
    witness: SelectionWitness | None = None,
    rim: dict[Any, Any] | None = None,
) -> dict[int, tuple[Any, ...]]:
    """One bounded query window; all numerical state is evaluation-local.

    `witness` (a SelectionWitness, the record's selection witness) only
    receives rows (cpp/reverse.hpp reverse_select the same).
    """
    bullet_master_el_verts = topo.bullet_master_el_verts
    _exposed_scene = None
    _rev_entry_normal, _rev_last_face = state.rev_entry_normal, state.rev_last_face
    _rev_reset_flag, _rev_filt_stats = state.rev_reset_flag, state.rev_filt_stats
    face_hysteresis = cfg.contact.face_hysteresis
    _nodal_sel = (
        getattr(cfg.contact, "kn_mode", "global") == "nodal"
    )  # (nodal) the nearest lane, see below
    if _nodal_sel and features is None:
        raise ValueError(
            "nodal contact: the reverse nearest-lane selection needs the feature search "
            "(every face a lane, pruned by conservative bounds only)"
        )
    m = len(psn)
    _selection = ReverseSelectionStage(features, cur_coords, m, _nodal_sel)
    # Feature search retains canonical slots for every face. Bounded search
    # prepares small quad windows only after the current distance-bound
    # check.
    rows = (
        [np.arange(len(bmel_active_arr), dtype=np.int64) for _ in Xs]
        if features is not None
        else conservative_candidates(
            Xs,
            bmc,
            bmn,
            bmel_active_arr,
            face_geometry.minimum,
            face_geometry.maximum,
            cfg.contact.rev_topk,
            [_rev_entry_normal.get(int(psn[i])) for i in range(m)],
            [_rev_last_face.get(int(psn[i]), -1) for i in range(m)],
            centroid_selector=kernels.centroid_candidates,
            canonical=face_geometry.canonical,
            box_magnitude=face_geometry.box_magnitude,
        )
    )
    K = max(map(len, rows))
    C = np.asarray([np.pad(row, (0, K - len(row)), mode="edge") for row in rows], dtype=np.int64)

    # --- bounded storage for candidate lanes; evaluation can be lazy ---
    _reverse_workspace = ReverseProjectionWorkspace(
        cur_coords,
        bullet_master_el_verts,
        bmel_active_arr,
        bmn,
        Xs,
        C,
        face_geometry,
        kernels,
        m,
        K,
    )
    # Status: -1 unvisited, 0 pruned, 1 finite, 2 nonfinite, 3 ineligible.
    _w_evidence = (
        witness.new_window(_reverse_workspace.npair)
        if witness is not None and not return_partials
        else None
    )

    _sc_rev = _reverse_workspace.exact

    feature_bounded = features is not None and 0 < cfg.contact.rev_topk < len(bmel_active_arr)
    _tq, lower = _selection.project_candidates(
        _reverse_workspace,
        bounded=feature_bounded,
        centers=bmc,
        face_geometry=face_geometry,
        topk=cfg.contact.rev_topk if feature_bounded else None,
        nodes=psn,
        entry_normals=_rev_entry_normal,
        previous_faces=_rev_last_face,
        witness=witness,
        evidence=_w_evidence,
    )

    # --- two-phase masked selection (entry-normal filter + unfiltered
    # fallback) ---
    d2_mat = _reverse_workspace.d2_flat.reshape(m, K)  # view of the reverse projection workspace
    has_en = np.zeros(m, dtype=bool)
    en = np.zeros((m, 3))
    for i in range(m):
        e = _rev_entry_normal.get(int(psn[i]))
        if e is not None:
            has_en[i] = True
            en[i] = e
    # A flagged local normal cannot classify the entry phase. Complete
    # those projections first; the remaining unfiltered lanes retain
    # pruning below.
    _tq = _reverse_workspace.refine_entry_rows(_tq, has_en)
    dots = np.einsum("mkd,md->mk", _reverse_workspace.n_flat.reshape(m, K, 3), en)
    rej = has_en[:, None] & (dots < -0.2)
    ar = np.arange(m)

    d2_p1, j1, j2 = reverse_phase_minima(d2_mat, rej)  # first-min = scalar order
    nrej = rej.sum(axis=1)
    use1, use2 = reverse_phase_usage(d2_p1, d2_mat, j1, j2, has_en, nrej, ar)
    # certify the flagged lanes inside the phase that will select: for a
    # node in the filtered phase only admissible lanes compete; in the
    # fallback phase all do. A flagged lane that is not the node's
    # admissible minimum and whose refined lower bound cannot beat that
    # minimum is PRUNED (absent: infinite distance); the node's minimum
    # lane itself and every other contender are certified by the helper.
    if _tq.size:
        _reverse_workspace.refine_flagged(
            _tq,
            complete=return_partials or features is not None,
            nodes=psn,
            previous_faces=_rev_last_face,
            rejected=rej,
            use_filtered=use1,
            use_plain=use2,
            witness=(_w_evidence.status, _w_evidence.bound) if _w_evidence is not None else None,
        )
        d2_p1, j1, j2 = reverse_phase_minima(d2_mat, rej)
        use1, use2 = reverse_phase_usage(d2_p1, d2_mat, j1, j2, has_en, nrej, ar)

    feature_choice = np.zeros(m, dtype=bool)
    if features is not None:
        for i in range(m):
            _selection.filter_query(
                _reverse_workspace,
                i,
                d2_mat,
                bounded=feature_bounded,
                witness=witness,
                evidence=_w_evidence,
            )
        d2_p1, j1, j2 = reverse_phase_minima(d2_mat, rej)
        use1, use2 = reverse_phase_usage(d2_p1, d2_mat, j1, j2, has_en, nrej, ar)
        for i in range(m):
            feature_choice[i] = shared_feature(
                _reverse_workspace.weights(i, int(j2[i]))
            ) or shared_feature(_reverse_workspace.weights(i, int(j1[i])))
        use1 &= ~feature_choice
        use2 |= feature_choice & np.isfinite(d2_mat[ar, j2])
    _chg = int((use1 & (j1 != j2)).sum())  # (diagnostic) filter changed the argmin
    _rev_filt_stats["total"] += _chg
    if _rev_reset_flag[0]:
        _rev_filt_stats["on_reset"] += _chg
        _rev_filt_stats["nodes_on_reset"] += int(m)

    if return_partials:
        partials = {}
        for i in range(m):
            previous = np.flatnonzero(bmel_active_arr[C[i]] == _rev_last_face.get(int(psn[i]), -1))
            if _nodal_sel and len(previous) and d2_mat[i, previous[0]] != d2_mat[i, j2[i]]:
                previous = np.zeros(0, dtype=np.int64)
            partials[int(psn[i])] = (
                None
                if _nodal_sel
                else (
                    _selection.result(_reverse_workspace, i, int(j1[i]), rej)
                    if np.isfinite(d2_p1[i, j1[i]])
                    else None
                ),
                _selection.result(_reverse_workspace, i, int(j2[i]), rej),
                _selection.result(_reverse_workspace, i, int(previous[0]), rej)
                if len(previous)
                else None,
            )
        return partials

    _witness_rows = None
    if witness is not None and _w_evidence is not None:
        _witness_rows = partial(
            witness.record_reverse,
            workspace=_reverse_workspace,
            rows=rows,
            nodes=psn,
            evidence=_w_evidence,
            filtered=d2_p1,
            filtered_min=j1,
            plain_min=j2,
            use_filtered=use1,
            rejected=rej,
            feature_choice=feature_choice,
            previous_faces=_rev_last_face,
            entry_normals=_rev_entry_normal,
            custody=custody,
            membership=membership,
            lower=lower if feature_bounded else None,
            active=set(int(f) for f in bmel_active_arr),
            is_shared_feature=shared_feature,
        )

    out = {}
    for i in range(m):
        if use1[i]:
            j = int(j1[i])
        elif use2[i]:
            j = int(j2[i])
        else:
            # no finite lane: the native selection still writes its witness
            # (winner best[1], no result)
            if _witness_rows is not None:
                _witness_rows(i, int(j2[i]), 0, np.nan, None, None, False, False, False)
            continue
        reason = (
            1 if (use1[i] and j1[i] != j2[i]) else 0
        )  # (witness) 0 nearest, 1 filter, 2 hysteresis, 3 custody
        node = int(psn[i])
        j, chosen, reason, inside_code = _selection.choose_face(
            _reverse_workspace,
            i,
            j,
            reason,
            node,
            previous_faces=_rev_last_face,
            filtered=d2_p1,
            distances=d2_mat,
            plain_min=j2,
            use_filtered=use1,
            feature_choice=feature_choice,
            hysteresis=face_hysteresis,
            custody=custody,
            membership=membership,
        )
        t = i * K + j
        if _reverse_workspace.ncv_flat[t] or not np.isfinite(_reverse_workspace.d2_flat[t]):
            # (SELECT) invariant: a selected lane is certified; counted and
            # retried exactly here; the final projection still needs
            # certification
            _cg._CP_STATS["selected_uncertified"] += 1
            _sc_rev(int(t))
            if not np.isfinite(_reverse_workspace.d2_flat[t]):
                if _witness_rows is not None:
                    _w = (
                        _selection.result(_reverse_workspace, i, chosen, rej)
                        if chosen != j
                        else None
                    )
                    _witness_rows(
                        i,
                        chosen,
                        reason,
                        float(_w[2][0]) if _w is not None else np.nan,
                        None,
                        None,
                        inside_code is not None,
                        j != chosen,
                        False,
                    )
                continue
        selected = _selection.result(_reverse_workspace, i, j, rej)
        if selected is None:
            raise RuntimeError("finite reverse projection has no result")
        entry = selected[2]
        t_final = t
        chosen_gap = np.nan
        if (
            _witness_rows is not None
        ):  # w's own gap, for the record only (result() evaluates nothing)
            _w = _selection.result(_reverse_workspace, i, chosen, rej) if chosen != j else None
            chosen_gap = (
                float(entry[0]) if chosen == j else (float(_w[2][0]) if _w is not None else np.nan)
            )
        was_replaced, was_flipped = j != chosen, False
        if membership is not None and entry[0] >= 0.0 and inside_code is None:
            inside_code = _selection.consult_membership(_reverse_workspace, i, node, membership)
        consulted = inside_code is not None
        if inside_code == 1:
            # the rule's evidence for the record (reverse.hpp the same)
            membership.flips[node] = (  # type: ignore[union-attr]
                float(entry[0]),
                float(entry[6]),
                len(rows[i]),
                was_replaced,
                bool(entry[0] >= 0.0),
            )
            was_flipped = bool(entry[0] >= 0.0)
            if entry[0] >= 0.0:
                # a consistent closed surface excludes an INSIDE point
                # whose closest point is interior to its face with a
                # non-negative gap beyond rounding: counted, expected 0 the
                # gap's rounding scale: the point's and the face vertices'
                # magnitudes (reverse.hpp the same)
                _scale = max(
                    abs(float(Xs[i][0])),
                    abs(float(Xs[i][1])),
                    abs(float(Xs[i][2])),
                    float(np.max(np.abs(cur_coords[np.asarray(entry[1], dtype=np.int64)]))),
                )
                if not shared_feature(entry[2]) and entry[0] >= 64.0 * np.finfo(float).eps * _scale:
                    membership.inside_nearest[5] += 1  # type: ignore[union-attr]
                entry = flipped(entry)
        _exposed = False
        if (
            _nodal_sel
            and membership is not None
            and was_flipped
            and entry[0] < 0.0
            and strict_interior_chart(entry[2], entry[5])
        ):
            from imppy.contact.exposed import serial_scene

            if _exposed_scene is None:
                _exposed_scene = serial_scene(topo, cur_coords, membership, bmel_active_arr)
            proof = _exposed_scene.resolve(node, Xs[i])
            loop = topo.bullet_master_el_verts[proof.face]
            points = cur_coords[np.asarray(loop, dtype=np.int64)]
            verts, weights, normal, closest, gap, dip, d2, xi = kernels.face_closest_eval(
                loop,
                points,
                _cg.polygon_normal_newell(points),
                Xs[i],
                assume_ordered=True,
                d2_hint=None,
            )
            if (
                closest is None
                or gap >= 0.0
                or not strict_interior_chart(weights, xi)
                or feature_distance_upper(d2, points, Xs[i], weights) > proof.distance_upper
            ):
                raise ValueError("exposed boundary witness does not enclose the serial projection")
            entry = (float(gap), verts, weights, normal, int(proof.face), xi, float(dip))
            _exposed = True
            was_replaced = True
            was_flipped = False
            if rim is not None:
                rim.pop(node, None)
            membership.inside_nodes.add(node)
            membership.flips[node] = (float(entry[0]), float(entry[6]), len(rows[i]), True, False)
        if features is not None and features.shadow and not _exposed:
            # the lane certifies its side only when nearer than every
            # shadow face; else the certified membership decides (an answer
            # already consulted is reused), and INDETERMINATE / no
            # membership is undecided -- the law admits nothing new
            d2_sel = float(entry[0]) * float(entry[0]) + float(entry[6]) * float(entry[6])
            _rim = rim_test(features.shadow, cur_coords, Xs[i], d2_sel, kernels=kernels)
            if _rim is not None:
                code = (
                    inside_code
                    if inside_code is not None
                    else (membership.classify(Xs[i]) if membership is not None else None)
                )
                kind = RIM_INSIDE if code == 1 else RIM_OUTSIDE if code == 0 else RIM_UNDECIDED
                if kind == RIM_INSIDE:
                    entry = flipped(entry)
                elif kind == RIM_OUTSIDE:
                    entry = (math.sqrt(d2_sel), *tuple(entry[1:6]), 0.0)
                if membership is not None:
                    membership.rim[kind] += 1
                if rim is not None:
                    rim[node] = (kind, math.sqrt(d2_sel) - math.sqrt(_rim[0]), _rim[1])
        if _witness_rows is not None:
            _witness_rows(
                i, chosen, reason, chosen_gap, entry, t_final, consulted, was_replaced, was_flipped
            )
        out[node] = entry
    return out


# -------------------------------------------------------------------------
# THE PUBLIC ENTRY. It prepares the completed-interval displacement, calls
# the implementation below, and books the damping work.
# -------------------------------------------------------------------------
def isolated_geometry_stats(fn: "Callable[[], _T]") -> "_T":
    """Run fn with process-local geometry counters restored afterward.

    Speculative queries must not change per-call counter comparisons or
    diagnostic totals. These module dictionaries are not terminal run
    evidence.
    """
    cp, fd = dict(_cg._CP_STATS), dict(_cg._FD_STATS)
    try:
        return fn()
    finally:
        _cg._CP_STATS.clear()
        _cg._CP_STATS.update(cp)
        _cg._FD_STATS.clear()
        _cg._FD_STATS.update(fd)


def compute_node_to_segment_contact(
    u_h: "NodalField",
    v_h: "NodalField",
    dt: float,
    do_viz: bool = False,
    *,
    cfg: "Config",
    setup: "ContactSetup",
    state: "ContactState",
    topo: "ContactTopology",
    cells: "CellActivity",
    force_vec: "ArrayVector",
    history_force_vec: "ArrayVector",
    penH1: "ArrayField | None",
    maskH1: "ArrayField | None",
    reactH1: "ArrayField | None",
    mlump_arr: npt.NDArray[np.float64],
    step: int,
    kernels: "ContactKernels",
    t_now: float,
    speculative: bool = False,
    report: Callable[..., Any] = print,
    book_damping: bool = True,
    capture: Iterable[int] | None = None,
    deleted_cells: npt.NDArray[np.int64] | None = None,
    body_handoff: bool = False,
    removal_event: bool = False,
    residue_sink: Callable[[str, str], object] | None = None,
) -> dict[str, Any]:
    """Dispatch serial contact to Python or native local evaluation.

    Runs the batched contact search and evaluates its admitted pairs. MPI
    uses contact.distributed.native instead.

    book_damping is an execution-owner contract, not a user physics switch.
    It controls bookkeeping of damping work, without changing the force
    law.

    capture: the node ids captured at this live evaluation (ContactRuntime
    passes it; None on every other path, the speculative prepass included):
    their forward queries keep a row (record.FW_CAPTURED) and
    diag['_capture'] carries the evaluation's call-boundary values (the
    masked lists of both passes, the forward envelope, history mask and the
    active node mask actually used). Reporting only.

    deleted_cells: the cells the rebuild preceding this evaluation deleted
    (ContactRuntime.note_deletion; an empty list when nothing was deleted)
    -- the sweep's deletion lane (DeletionContext / deletion_release); None
    for callers without the hand-off): no deletion lane, deletion_measured
    False.
    """
    body_sides = None
    if body_handoff:
        from .topology import body_episode_sides

        body_sides = body_episode_sides(state, topo, setup, as_array(u_h.vec), cells.array)
    for _name in ("face_shares_plate", "face_shares_bullet"):
        require_current_frame(getattr(topo, _name, [None])[0], _name)
    if kernels.contact_step is not None:
        from imppy.contact import operator

        return operator.evaluate(
            u_h,
            v_h,
            dt,
            None,
            do_viz,
            helpers=_OPERATOR_HELPERS,
            setup=setup,
            contact_force_vec=force_vec,
            contact_history_force_vec=history_force_vec,
            penH1=penH1,
            maskH1=maskH1,
            reactH1=reactH1,
            state=state,
            topo=topo,
            mlump_arr=mlump_arr,
            cfg=cfg,
            step=step,
            kernels=kernels,
            active_node_mask=as_array(cells.h1.vec) if cfg.active_cells_mutable else None,  # type: ignore[union-attr]
            cell_activity=cells.array if cfg.active_cells_mutable else None,
            speculative=speculative,
            t_now=t_now,
            report=report,
            native_endpoint=True,
            book_damping=book_damping,
            capture=capture,
            deleted_cells=deleted_cells,
            body_sides=body_sides,
            removal_event=removal_event,
            residue_sink=residue_sink,
        )
    # Build the completed-interval nodal displacement once.
    _coords_now = _deformed_coordinates(setup, as_array(u_h.vec))
    _coords_prev = state.prev_coords[0]
    if _coords_prev is None:
        # A zero first increment cannot certify its coordinate endpoint:
        # nonfinite fresh slave queries can otherwise screen to no
        # candidates.
        if not np.all(np.isfinite(_coords_now)):
            raise FloatingPointError("non-finite completed-interval contact displacement")
        _du_contact = np.zeros_like(_coords_now)
    else:
        _du_contact = _coords_now - _coords_prev
    if not np.all(np.isfinite(_du_contact)):
        raise FloatingPointError("non-finite completed-interval contact displacement")
    if removal_event and np.any(_du_contact != 0.0):
        raise ValueError("material removal transfer needs a zero-displacement endpoint")

    _diag = _compute_node_to_segment_contact_impl(
        u_h,
        v_h,
        dt,
        _du_contact,
        do_viz,
        cur_coords=_coords_now,
        setup=setup,
        contact_force_vec=force_vec,
        contact_history_force_vec=history_force_vec,
        penH1=penH1,
        maskH1=maskH1,
        reactH1=reactH1,
        state=state,
        topo=topo,
        mlump_arr=mlump_arr,
        cfg=cfg,
        step=step,
        kernels=kernels,
        active_node_mask=as_array(cells.h1.vec) if cfg.active_cells_mutable else None,  # type: ignore[union-attr]
        cell_activity=cells.array if cfg.active_cells_mutable else None,
        speculative=speculative,
        t_now=t_now,
        report=report,
        capture=capture,
        deleted_cells=deleted_cells,
        body_sides=body_sides,
        removal_event=removal_event,
        residue_sink=residue_sink,
        previous_coordinates=_coords_prev,
    )

    if not book_damping:
        # The law still consumed the exact completed-interval displacement
        # for all normal/friction history channels. Only duplicated
        # diagnostics and their rank-partial force endpoint are omitted.
        state.prev_coords[0] = _coords_now
        state.prev_damp_force[0] = None
        _diag["damp_work"] = 0.0
        return _diag

    # The damper's work over the completed explicit interval is booked by
    # the trapezoid of its two endpoint maps, the rule of every other
    # channel (damper_work); Delta-u carries all later DC/KIN/rigid pose
    # corrections. The map of this endpoint is the damper's share of the
    # assembled force: force_vec - history_force_vec. Only
    # explicit-increment callers need the concatenated work vector.
    # Original-endpoint accounting reads the already owned coordinate
    # fields.
    _du_vec = (
        np.concatenate([_du_contact[:, 0], _du_contact[:, 1], _du_contact[:, 2]])
        if _coords_prev is None
        else None
    )
    _cur_damp = (as_array(force_vec) - as_array(history_force_vec)).copy()
    _damp_work, _damp_scale = damper_work(
        state.prev_damp_force[0],
        _cur_damp,
        _du_vec,
        coordinates=_coords_now,
        previous_coordinates=_coords_prev,
    )
    _damp_tol = 128.0 * np.finfo(float).eps * max(_damp_scale, 1.0)
    state.damp_stats["min_work"] = min(state.damp_stats["min_work"], _damp_work)
    if _damp_work < -_damp_tol:
        state.damp_stats["injection_events"] += 1
        state.damp_stats["injection_energy"] += -_damp_work
    state.prev_damp_force[0] = _cur_damp
    _diag["damp_work"] = _damp_work
    state.prev_coords[0] = _coords_now
    return _diag


def _deformed_coordinates(setup: "ContactSetup", displacement: np.ndarray) -> np.ndarray:
    """Gather the three displacement blocks into a new coordinate array."""
    coords = setup.ref_coords.copy()
    n, stride = len(coords), setup.n_verts
    coords[:, 0] += displacement[:n]
    coords[:, 1] += displacement[stride : stride + n]
    coords[:, 2] += displacement[2 * stride : 2 * stride + n]
    return coords


@dataclass(slots=True)
class _SurfacePass:
    """Surface data and per-direction observations for one evaluation.

    A passive search records overlap without applying the law. An empty
    surface does neither, even if the configured direction carries force.
    """

    search: bool
    force: bool
    face_activity: npt.NDArray[np.float64] | None
    node_areas: npt.NDArray[np.float64]
    pairs: list[tuple] | None
    masked: list[int] = field(default_factory=list)
    reserve: dict[str, float | list[object]] = field(default_factory=dict)
    validity: dict[str, int] = field(default_factory=dict)
    flips: int = 0
    eroded: int = 0
    changed: int = 0
    rejected: list[tuple] = field(default_factory=list)

    def count_exclusions(self, rim: list[float], features: "FeatureEvidence") -> None:
        """Count excluded faces by activity floor and geometry check."""
        if self.force:
            for reason in (0, 1):
                rim[18 + reason] = sum(1 for _, code in features.shadow if code == reason)


@dataclass(slots=True)
class _ForwardFaces:
    """Current forward geometry, absent if this search is disabled."""

    centers: npt.NDArray[np.float64]
    normals: npt.NDArray[np.float64]
    edges: npt.NDArray[np.float64]
    eroded: npt.NDArray[np.bool_]
    features: "FeatureEvidence"


def _forward_faces(
    surface: _SurfacePass,
    cfg: "Config",
    topo: "ContactTopology",
    setup: "ContactSetup",
    state: "ContactState",
    coordinates: np.ndarray,
    node_activity: npt.NDArray[np.float64] | None,
    threshold: float,
    kernels: "ContactKernels",
) -> _ForwardFaces | None:
    """Exclude eroded and invalid faces from the feature normals."""
    if not surface.search:
        return None
    centers, normals, edges, eroded, surface.eroded, surface.flips, surface.validity = (
        fast_fwd_precompute(
            cfg,
            topo,
            setup,
            state,
            coordinates,
            node_activity,
            threshold,
            kernels=kernels,
            face_act=surface.face_activity,
            masked_out=surface.masked,
            reserve_out=surface.reserve,
        )
    )
    binding = feature_binding(topo, kernels)
    features = (
        binding.evidence(coordinates, lanes=np.flatnonzero(~eroded), masked=surface.masked)
        if topo.one_body
        else binding.evidence(coordinates)
    )
    return _ForwardFaces(centers, normals, edges, eroded, features)


@dataclass(slots=True)
class _ForwardObservation:
    """Keep the original search inputs for capture before updates."""

    tracked: ForwardTrackedSelection
    completed: ForwardSelectionBatch
    envelope: tuple[npt.NDArray[np.float64], ...]
    history: npt.NDArray[np.uint8]

    def counts(self, enabled: bool) -> dict[str, int]:
        tracked, completed = self.tracked, self.completed
        return forward_search_counts(
            enabled,
            scalar=tracked.n_hyb_scalar + completed.scalar,
            batched=tracked.n_hyb_batched + completed.batched,
            ambiguous=tracked.n_hyb_ambiguous + completed.ambiguous,
            violations=tracked.n_hyb_violation + completed.violations,
        )


def _release_outside_body(
    state: "ContactState",
    topo: "ContactTopology",
    coordinates: np.ndarray,
    body_sides: npt.NDArray[np.int32] | None,
    du_contact: npt.NDArray[np.float64],
    acc: ContactStepAccum,
    kernels: "ContactKernels",
    step: int,
    endpoint_work: "Callable[..., object] | None",
    rows: "dict[str, list[tuple[float, ...]]] | None",
) -> set[int]:
    """Close deferred episodes outside surviving material."""
    outside: set[int] = set()
    if body_sides is None:
        return outside
    for node, face in list(state.engage["face"].items()):
        if face != -1:
            continue
        side = int(body_sides[node])
        if side == _M_OUTSIDE:
            if rows is not None:
                append_deferred_release(rows, state.engage, topo, coordinates, step=step, node=node)
            close_and_drop_pair(
                state,
                node,
                du_contact,
                acc,
                kernels=kernels,
                step=step,
                deletion=True,
                endpoint_work=endpoint_work,
            )
            outside.add(node)
        elif side != _M_INSIDE:
            raise RuntimeError("contact body episode has unresolved current material membership")
    return outside


@dataclass(slots=True)
class _SerialContact:
    """One Python evaluation. Both directions share a single response.

    The eligibility object borrows the current topology and history.
    The accumulators, record rows and query evidence belong to this call.
    """

    eligibility: ContactPairEligibility
    response: ContactResponse
    stats: PreparationStats
    acc: ContactStepAccum
    forward: _SurfacePass
    reverse: _SurfacePass
    node_activity: npt.NDArray[np.float64] | None
    threshold: float
    kn: float
    endpoint_work: Callable[..., object] | None
    old_weights_allowed: bool
    removal_event: bool
    outside: set[int]
    rows: dict[str, list[tuple[float, ...]]] | None
    dump: list[ResidueRow] | None
    rim: dict[str, list[float]]
    opposite_cp: dict[str, int] = field(default_factory=dict)
    opposite_filter: dict[str, int] = field(default_factory=dict)
    cells: "MasterCells | None" = None
    membership: tuple[int, int] = (0, 0)

    def record_rejection(
        self,
        node: int,
        pss: int,
        reason: int,
        face: int,
        verts: list[int] | None,
        dist: float,
        gap: float,
        dip: float,
        inside: int,
    ) -> None:
        if self.rows is None:
            raise RuntimeError("rejection recording requires contact row storage")
        self.rows["reject"].append(
            (float(self.eligibility.step), float(node), float(pss), float(reason), float(face))
            + (_vertex_slots(verts) if face >= 0 else (-1.0,) * 4)
            + (
                float(dist),
                float(gap),
                float(dip),
                float(inside),
                1.0 if node in self.stats.engage["last_active"] else 0.0,
            )
        )

    def forward_counts(self, nodes: list[int]) -> list[float] | None:
        """Account for slave nodes omitted before the forward query."""
        if self.rows is None or not self.forward.force:
            return None
        ctx = self.eligibility
        counts = [0.0] * 16
        counts[0], counts[2] = float(ctx.step), float(len(nodes))
        if self.forward.search:
            searched = set(int(node) for node in nodes)
            counts[2] = float(len(ctx.topo.slave_nodes))
            mask = self.node_activity
            for node in ctx.topo.slave_nodes:
                if int(node) in searched:
                    continue
                if mask is not None and node < len(mask) and mask[node] < self.threshold:
                    counts[3] += 1
                    self.record_rejection(node, 0, 7, -1, None, math.nan, math.nan, math.nan, -1)
                else:
                    counts[4] += 1
                    if node in self.stats.engage["last_active"]:
                        self.record_rejection(
                            node, 0, 8, -1, None, math.nan, math.nan, math.nan, -1
                        )
        return counts

    def commit(
        self,
        points: "list[PreparedContactPoint]",
        *,
        reverse: bool,
        eroded: npt.NDArray[np.bool_] | None = None,
    ) -> None:
        """Commit points in search order to the shared force batch."""
        ctx, geometry = self.eligibility, self.response.geometry
        side = self.reverse if reverse else self.forward
        if not points:
            return
        reference_areas = ctx.layer.plate_A if reverse else ctx.layer.bullet_A
        if reference_areas is None:
            raise ValueError("contact pairs require reference nodal areas")
        self.response.commit_prepared(
            points,
            cfg=ctx.cfg,
            state=ctx.state,
            acc=self.acc,
            increment=geometry.increment,
            kn=self.kn,
            kt=geometry.kt,
            step=ctx.step,
            reverse=reverse,
            reference_areas=reference_areas,
            node_areas=side.node_areas,
            endpoint_work=self.endpoint_work,
            record=self.rows,
            dump=self.dump,
            pairs=side.pairs,
            eroded=eroded,
            neighbors=None if reverse else ctx.topo.master_neighbors[0],
        )

    def evaluate_forward(
        self,
        faces: _ForwardFaces | None,
        static: dict[str, object],
        capture: Iterable[int] | None,
    ) -> _ForwardObservation:
        """Complete tracked selections before advancing history."""
        ctx, side = self.eligibility, self.forward
        setup, cfg, state, topo = ctx.setup, ctx.cfg, ctx.state, ctx.topo
        geometry = self.response.geometry
        witness: dict[int, list[int]] | None = {} if self.rows is not None and side.force else None
        captured = (
            frozenset(int(n) for n in capture)
            if capture is not None and witness is not None
            else frozenset()
        )
        envelope = forward_envelope(
            static,
            ctx.coordinates,
            side.face_activity,
            self.threshold,
            setup.h_min,
            setup.h_contact,
        )
        history = forward_history_mask(state, len(ctx.coordinates))
        selection = None
        if faces is None:
            tracked = ForwardTrackedSelection([], {})
        else:
            tracked = select_forward_tracked(
                cfg,
                topo,
                setup,
                state,
                ctx.coordinates,
                (faces.centers, faces.normals, faces.edges, faces.eroded),
                self.node_activity,
                kernels=geometry.kernels,
                static=static,
                features=faces.features,
                envelope=envelope,
                history=history,
                witness=witness,
            )
            if tracked.nodes:
                selection = ForwardSelectionStage(
                    ctx.coordinates,
                    faces.centers,
                    faces.normals,
                    faces.edges,
                    faces.eroded,
                    topo.master_el_verts_ord[0],
                    static,
                    faces.features,
                    geometry.kernels,
                    cfg.contact.dip_factor_fwd,
                    setup.h_contact,
                )
        completed = (
            selection.complete(tracked, witness=witness)
            if selection is not None
            else ForwardSelectionBatch({})
        )
        counts = self.forward_counts(tracked.nodes)
        points, census = prepare_forward_nodes(
            ctx,
            geometry,
            selection,
            tracked.nodes,
            completed.selected,
            stats=self.stats,
            acc=self.acc,
            carries_force=side.force,
            radius=math.sqrt(2.0) * setup.h_contact,
            measure=side.node_areas,
            history_views=(state.last_master_face[0], state.last_master_xieta[0], state.gap_prev),
            recording=ForwardPreparationRecord(
                self.rows, counts, witness, captured, self.record_rejection
            ),
            outside=self.outside,
            rejected_nodes=side.rejected,
            rim_counts=self.rim,
            old_weights_allowed=self.old_weights_allowed,
            removal_event=self.removal_event,
            endpoint_work=self.endpoint_work,
        )
        if self.rows is not None:
            if census is not None:
                self.rows["fcensus"].append(
                    (
                        float(ctx.step),
                        0.0,
                        *tuple(float(v) for v in census),
                        float(tracked.n_track_reset),
                        float(completed.global_paths),
                    )
                )
            if counts is not None:
                self.rows["count"].append(tuple(counts))
        self.commit(points, reverse=False, eroded=faces.eroded if faces is not None else None)
        return _ForwardObservation(tracked, completed, envelope, history)

    def evaluate_reverse(self, static: "_ReverseSearchIndex") -> None:
        """Select opposing faces and commit in node order."""
        ctx, side = self.eligibility, self.reverse
        topo, cfg, setup, state = ctx.topo, ctx.cfg, ctx.setup, ctx.state
        geometry = self.response.geometry
        # The z cutoff moves with the opposing body. A mesh partition may
        # contain no corresponding vertex.
        vertices = topo.bullet_verts_sorted
        padding = 2.0 * max(setup.h_min, setup.h_contact)
        cutoff = float(np.max(ctx.coordinates[vertices, 2])) + padding if vertices.size else -np.inf
        if not side.search:
            return

        active, centers, normals, degenerate, side.eroded, side.flips, side.validity = (
            fast_rev_precompute(
                cfg,
                topo,
                setup,
                state,
                ctx.coordinates,
                self.node_activity,
                self.threshold,
                kernels=geometry.kernels,
                face_act=side.face_activity,
                masked_out=side.masked,
                reserve_out=side.reserve,
            )
        )
        count = int(active.shape[0])
        loops = [topo.bullet_master_el_verts[i] for i in active]
        bounds = None
        if count:
            # Vertex boxes enclose whole faces. Always evaluate the gap
            # with the face normal, never a smoothed vertex normal.
            boxes = face_bounds(loops, ctx.coordinates)
            bounds = reverse_bounds((), ctx.coordinates, padding, bounds=boxes)
        witness = None
        if self.rows is not None and side.force:
            witness = SelectionWitness(
                ctx.step,
                state.prev_coords[0],
                loops,
                lambda n: state.engage["face"].get(n) is not None,
            )
        rim: dict[int, tuple[int, float, int]] = {}
        choices: dict[int, tuple] = {}
        if bounds is not None:
            if topo.reverse_cells is not None:
                self.cells = live_master_cells(
                    ctx.coordinates, topo.reverse_cells, ctx.activity, setup.ref_coords
                )
            features = feature_binding(topo, geometry.kernels, True).evidence(
                ctx.coordinates,
                lanes=active,
                masked=side.masked,
            )
            side.count_exclusions(self.rim["reverse"], features)
            choices = fast_reverse_search(
                cfg,
                topo,
                setup,
                state,
                ctx.coordinates,
                self.node_activity,
                self.threshold,
                cutoff,
                bounds[0],
                bounds[1],
                active,
                centers,
                normals,
                degenerate,
                kernels=geometry.kernels,
                bounds=boxes,
                step=ctx.step,
                t_now=ctx.time,
                membership=self.cells,
                witness=witness,
                features=features,
                rim=rim,
            )
            if self.cells is not None:
                self.membership = (self.cells.tested, self.cells.admitted)
        if witness is not None and self.rows is not None:
            witness.publish(
                self.rows,
                step=ctx.step,
                coordinates=ctx.coordinates,
                previous=state.prev_coords[0],
                loops=loops,
                active_faces=active,
                active_count=count,
                floor_count=lambda: floor_cells(topo.reverse_cells, ctx.activity, self.threshold),
            )

        # Even with no active faces, preparation checks retained material.
        counts = None
        if self.rows is not None and side.force:
            counts = [0.0] * 16
            counts[0], counts[1], counts[2] = (
                float(ctx.step),
                1.0,
                float(len(topo.plate_slave_nodes)),
            )
        points = prepare_reverse_nodes(
            ctx,
            geometry,
            topo.plate_slave_nodes,
            choices,
            stats=self.stats,
            acc=self.acc,
            carries_force=side.force,
            active_count=count,
            node_activity=self.node_activity,
            activity_threshold=self.threshold,
            z_threshold=cutoff,
            bounds=bounds,
            measure=side.node_areas,
            history_views=(state.rev_last_face, state.gap_prev),
            membership=self.cells,
            rim=rim,
            search_static=static,
            outside=self.outside,
            rejected_nodes=side.rejected,
            rows=self.rows,
            counts=counts,
            reject=self.record_rejection,
            rim_counts=self.rim,
            old_weights_allowed=self.old_weights_allowed,
            removal_event=self.removal_event,
            endpoint_work=self.endpoint_work,
        )
        if counts is not None and self.rows is not None:
            self.rows["count"].append(tuple(counts))
        self.commit(points, reverse=True)

    def evaluate(
        self,
        faces: _ForwardFaces | None,
        capture: Iterable[int] | None,
        total: np.ndarray,
        history: np.ndarray,
    ) -> _ForwardObservation:
        """Run both searches and isolate passive counters."""
        ctx = self.eligibility
        before = dict(_cg._CP_STATS) if self.forward.search and not self.forward.force else None
        static = _ensure_contact_search_static(ctx.topo, ctx.setup, ctx.state)
        forward = self.evaluate_forward(faces, static, capture)
        if before is not None:
            self.opposite_cp = restore_passive_counters(_cg._CP_STATS, before, integers_only=True)
            self.opposite_cp.update(forward.counts(True))

        passive = self.reverse.search and not self.reverse.force
        before = dict(_cg._CP_STATS) if passive else None
        filters = ctx.state.rev_filt_stats
        previous = dict(filters) if passive else None
        self.evaluate_reverse(static)
        self.response.forces.assemble(self.response.kernels, total, history)
        if before is not None:
            self.opposite_cp = restore_passive_counters(_cg._CP_STATS, before, integers_only=True)
        if previous is not None:
            self.opposite_filter = restore_passive_counters(filters, previous)
        return forward

    def finish(
        self,
        total: np.ndarray,
        body_sides: npt.NDArray[np.int32] | None,
        deleted_cells: npt.NDArray[np.int64] | None,
        residue_sink: Callable[[str, str], object] | None,
        visualization: "tuple[ArrayField | None, ArrayField | None, ArrayField | None] | None",
        observation: _ForwardObservation,
        capture: bool,
    ) -> dict[str, Any]:
        """Check assembled pairs before closing every inactive episode."""
        ctx, response = self.eligibility, self.response
        state, topo, setup = ctx.state, ctx.topo, ctx.setup
        self.reverse.changed = ctx.count_changed_rejections(self.reverse.rejected, reverse=True)
        self.forward.changed = ctx.count_changed_rejections(
            self.forward.rejected, tracker=state.last_master_face[0]
        )
        # The resultant should vanish. Friction may contribute a moment
        # through the offset from the node to its closest point.
        balance = response.balance(total, stride=setup.n_verts, contact_length=setup.h_contact)
        if self.dump is not None:
            _operator.publish_residue_dump(ctx.step, self.dump, residue_sink)
        if body_sides is not None and any(face == -1 for face in state.engage["face"].values()):
            raise RuntimeError("contact body episode lacks an admitted current nearest boundary")

        # Use the previous endpoint before the caller advances it.
        deletion = None
        if deleted_cells is not None and topo.adjacency is not None and ctx.activity is not None:
            deletion = DeletionContext(
                topo.adjacency,
                ctx.activity,
                deleted_cells,
                state.prev_coords[0],
                ctx.coordinates,
                node_body_of(topo, len(ctx.coordinates)),
            )

        def close_inactive_pair(node: int) -> None:
            _contact_close_pair(
                state,
                node,
                response.geometry.increment,
                self.acc,
                kernels=response.kernels,
                step=ctx.step,
                cur_coords=ctx.coordinates,
                record=self.rows["release"] if self.rows is not None else None,
                frecord=self.rows["frelease"] if self.rows is not None else None,
                deletion=deletion,
                endpoint_work=self.endpoint_work,
            )

        state.finish_step(
            response.active_nodes,
            step=ctx.step,
            time=ctx.time,
            grace_time=ctx.grace_time,
            acc=self.acc,
            displacement=response.geometry.increment,
            kernels=response.kernels,
            close_pair=close_inactive_pair,
            removal_event=self.removal_event,
            endpoint_work=self.endpoint_work,
        )
        # Each node feels the sum of all attached spring stiffnesses.
        response.bounds.finish()
        stored, phantom = state.stored_energy(response.active_nodes)
        if visualization is not None:
            pen, mask, reaction = visualization
            if (
                pen is None
                or mask is None
                or reaction is None
                or self.forward.pairs is None
                or self.reverse.pairs is None
            ):
                raise ValueError(
                    "contact visualization requires penetration, mask and reaction fields"
                )
            fill_nodal_visualization(
                pen,
                mask,
                reaction,
                self.forward.pairs,
                self.reverse.pairs,
                topo.bullet_master_el_verts,
                stride=setup.n_verts,
            )
        return self.diagnostics(
            observation, balance, stored, phantom, deletion is not None, capture
        )

    def membership_diagnostics(self) -> dict[str, tuple]:
        """Report reverse membership only when that topology exists."""
        if self.eligibility.topo.reverse_cells is None:
            return {}
        cells = self.cells
        counts = tuple(int(x) for x in self.membership)
        if cells is None:
            return {"membership": counts + (0, 0, 0, 0.0) + (0,) * 9, "inside_nearest": (0,) * 8}
        details = (
            *cells.classified,
            *cells.indeterminate_cause,
            cells.invalid_cells,
            cells.boxes_max,
            cells.boxes_total,
        )
        return {
            "membership": (*counts, *cells.outcome, cells.flip_max, *(int(x) for x in details)),
            "inside_nearest": tuple(int(x) for x in cells.inside_nearest),
        }

    def diagnostics(
        self,
        observation: _ForwardObservation,
        balance: tuple[float, ...],
        stored: float,
        phantom: float,
        deletion_context: bool,
        capture: bool,
    ) -> dict[str, Any]:
        """Collect the observations for both passes in output order."""
        topo = self.eligibility.topo
        forward, reverse = self.forward, self.reverse
        tracked, completed = observation.tracked, observation.completed
        stats, acc, response = self.stats, self.acc, self.response
        bounds = response.bounds
        opposite = self.eligibility.setup.opposite_diag
        force, moment, normal, tangent = balance
        return {
            "stored_contact_energy": stored,
            "released_E": acc.released_E,  # discarded normal-channel energy [J] -> numerical_work
            "sep_events": acc.sep_events,  # (GRACE) pairs closed this call
            # (SUPPORT) reverse pairs outside the support predicates
            "rev_support_rejected": stats.reverse_rejected,
            "rev_rejected_engaged": reverse.changed,  # (INVARIANT) must be 0
            "fwd_rejected_engaged": forward.changed,  # (INVARIANT, forward) must be 0
            "switch": response.switches,
            # (SWITCH) face changes of live pairs, selected role
            "switch_residue": response.switch_residual,
            **self.membership_diagnostics(),
            # degenerate old faces at a live face change: raw s_old
            "frame_fallback_n": 0,
            # the forward query decision: searched, outside the envelope
            # without history, kept only by history, searched below the
            # reference world-z cutoff (operator.py places it at the same
            # position)
            "forward_query": (
                (
                    len(tracked.nodes),
                    tracked.n_outside_envelope,
                    tracked.n_kept_by_history,
                    tracked.n_below_old_cutoff,
                )
                if forward.search
                else (0, 0, 0, 0)
            ),
            # per physical pass, RIM_FIELDS; MPI: not measured
            "rim": {"forward": tuple(self.rim["forward"]), "reverse": tuple(self.rim["reverse"])},
            # The reserve is available only for certified physical passes.
            "certificate_reserve": (
                {
                    "forward": (dict(forward.reserve) or None) if forward.force else None,
                    "reverse": (dict(reverse.reserve) or None) if reverse.force else None,
                }
            ),
            "rim_attribution": None,  # unavailable attribution, never fabricated as zero
            # the per-birth record, rank-local (imppy/contact/record.py;
            # ContactRuntime takes it before booking)
            **(
                {
                    "_record": {
                        k: np.asarray(v, dtype=float).reshape(-1, _RECORD_WIDTH[k])
                        for k, v in self.rows.items()
                    }
                }
                if self.rows is not None
                else {}
            ),
            # Export the masked faces and the pre-update forward query.
            **(
                {
                    "_capture": capture_boundary(
                        forward.masked if (forward.force and topo.one_body) else None,
                        reverse.masked if (reverse.force and topo.one_body) else None,
                        observation.envelope if forward.search else None,
                        observation.history if forward.search else None,
                        self.node_activity,
                    )
                }
                if capture
                else {}
            ),
            "balance_force_rel": force,
            "balance_moment_rel": moment,  # (BALANCE)
            "balance_moment_n_rel": normal,
            "balance_moment_t_rel": tangent,  # (BALANCE) split
            "opposite_overlap_n": stats.opposite_overlaps,
            "opposite_overlap_max": stats.opposite_max,  # diagnostic only
            # non-finite candidate geometry, dropped
            "candidate_invalid": stats.candidate_invalid,
            "opposite_overlap_measured": bool(
                opposite
                and (
                    (len(topo.bullet_master_el_verts) > 0)
                    if forward.force
                    else (len(topo.master_el_verts) > 0)
                )
            ),
            **master_face_diagnostics(
                forward.force,
                reverse.force,
                opposite,
                forward_validity=forward.validity,
                reverse_validity=reverse.validity,
                forward_flips=forward.flips,
                reverse_flips=reverse.flips,
                closest_point=self.opposite_cp,
                deep=stats.opposite_deep,
                candidate_invalid=stats.opposite_candidate_invalid,
                rev_filter=self.opposite_filter,
            ),
            "rev_rejected_by": stats.reverse_rejected_by,  # (WITNESS) {grazing, cone, deep}
            "deep_tracked": stats.deep_tracked,  # (TRACKED) deep pairs kept, selected role
            "deep_tracked_max": stats.deep_tracked_max,  # (TRACKED) deepest kept penetration [m]
            "onset_hist": stats.onset_hist,  # (ONSET-TOI) onsets with a time of impact
            "onset_nohist": stats.onset_nohist,  # (ONSET-TOI) onsets without (tau = 0)
            "onset_tau_sum": stats.onset_tau_sum,  # (ONSET-TOI) sum of tau
            "sep_E": acc.sep_E,  # (GRACE) spring energy unloaded at closure [J]
            "phantom_E": phantom,  # (GRACE) self-check, must be 0
            "weight_gross": acc.weight_gross,  # (CHANNEL-GROSS) per-step gross residues [J]
            "weight_n_gross": acc.weight_gross_n,
            "weight_t_gross": acc.weight_gross_t,  # (SPLIT)
            "area_gross": acc.area_gross,
            "onset_gross": acc.onset_gross,
            "trunc_abs": acc.trunc_abs,  # sum of 1/2 |dF · du| [J]
            "deact_overlap_n": acc.deact_overlap_n,  # sweep releases still penetrating
            # ... penetrating inside the erased offset
            "deact_overlap_passive_n": acc.deact_overlap_passive_n,
            # ... no stored normal (or point, unloaded)
            "deact_unclassified_n": acc.deact_unclassified_n,
            # ... transferred (no point) and still loaded
            "deact_transfer_loaded_n": acc.deact_transfer_loaded_n,
            # releases whose master material the deletion removed
            "deact_deletion_n": acc.deact_deletion_n,
            "deletion_E": acc.deletion_E,  # their stored energy [J] -> removed_contact
            # lane-1 releases with no not-excluded holder at n - 1
            "deact_delayed_n": acc.deact_delayed_n,
            # lane-1 releases a live undecided holder blocks
            "deact_undecided_n": acc.deact_undecided_n,
            # Certified material at either endpoint
            "deact_firm_n": acc.deact_firm_n,
            # the partition's reverse shares (per pass)
            "deact_overlap_rev_n": acc.deact_overlap_rev_n,
            "deact_delayed_rev_n": acc.deact_delayed_rev_n,
            "deact_undecided_rev_n": acc.deact_undecided_rev_n,
            "deact_firm_rev_n": acc.deact_firm_rev_n,
            # eligible releases the context could not evaluate
            "deact_unevaluated_n": acc.deact_unevaluated_n,
            # Deletion needs a context and full release coverage.
            "deletion_measured": deletion_context and acc.deact_unevaluated_n == 0,
            "onset_weight_n": acc.onset_weight_n,
            "onset_weight_t": acc.onset_weight_t,
            "offset_max": stats.offset_max,
            # Discarded tangential storage [J] enters artificial work.
            "released_Et": acc.released_Et,
            # Area change [J] from the applied forces. This includes
            # the cap kink and 1/2 kn g_old g_new (A_new - A_old).
            # It enters numerical work with the opposite sign.
            "area_remark": acc.area_remark,
            # (STATE) nodal-vs-scalar work residue [J]; -> +numerical_work
            "weight_remark": acc.weight_remark,
            # Trapezoidal work residual at contact onset [J].
            "onset_weight": acc.onset_weight,
            "weight_n_remark": acc.weight_remark_n,
            "weight_t_remark": acc.weight_remark_t,  # (SPLIT, net)
            "slip_kink": acc.slip_kink,
            "transport_loss": acc.transport_loss,
            "transport_fallback_n": acc.transport_fallback_n,  # (ATTRIBUTION)
            "regrace_n": acc.regrace_n,
            "regrace_Et": acc.regrace_Et,  # (counters)
            "dt_pair_min": bounds.dt_pair_min,  # assembled pair-oscillator dt bound [s]
            # Nodal stiffness and damping for the combined step bound.
            "knode_acc": bounds.stiffness,
            "cnode_acc": bounds.damping,
            "_moment_normal": response.normal_moment,
            "_moment_tangent": response.tangent_moment,
            "overlap_accepted": acc.overlap_accepted,  # accepted depth [m] this step
            "overlap_accepted_n": acc.overlap_accepted_n,
            "overlap_accepted_max": acc.overlap_accepted_max,
            # Both areas sum over the same engaged nodes. The first
            # uses reference tributary areas and the second uses live
            # measures. Neither measures the current contact patch.
            "contact_area": response.total_area,
            "contact_area_node": response.total_area_node,
            # New pairs require positive nodal material support.
            "rejected_no_support_fwd": stats.no_support[0],
            "rejected_no_support_rev": stats.no_support[1],
            "pen_max": response.max_penetration,
            "tmax": response.max_traction,
            "n_active": response.count,
            "fric_power": response.friction_power,
            # (STATE) Friction diagnostics: direct per-pair dissipation sum
            # Use completed pair dissipation directly. The slip samples
            # are diagnostic and carry no additional work.
            "fric_dD_sum": response.friction_dissipation,
            "fric_smags": response.friction_samples,  # None unless IMPY_FRIC_DEBUG
            "n_trac_capped": response.capped,  # zero for the admitted uncapped law
            # Selected penetration above pen_target_fraction*h.
            "n_pen_warn": stats.penetration_warnings,
            "damp_power": response.damping_power,
            "n_track_reset": tracked.n_track_reset,
            "n_global_path": completed.global_paths,
            "n_geom_fd_fail": bounds.geometry_failures,
            "geom_fd_row_max": bounds.geometry_row_max,
            "n_local_skip_far": tracked.n_local_skip_far,
            **observation.counts(forward.force),
            "n_deep_skip_fwd": stats.deep_skipped,
            "deep_skip_max": stats.deep_skip_max,  # [m]
            # Erosion masking diagnostics.
            "n_slave_eroded": tracked.n_slave_eroded,
            "n_master_eroded": forward.eroded,
            "n_bmaster_eroded": reverse.eroded,
            "n_plate_slave_eroded": stats.reverse_eroded,
            # Force-pass pair records (None unless do_viz):
            # fwd (s_node, mel, pen_raw, n_sm, verts, w, A_eff, force),
            # rev (p_node, bmel, pen_raw, force). Used for the viz fill.
            "pairs_fwd": forward.pairs,
            "pairs_rev": reverse.pairs,
        }


def _compute_node_to_segment_contact_impl(
    u_h: "NodalField",
    v_h: "NodalField",
    dt: float,
    du_contact: npt.NDArray[np.float64],
    do_viz: bool = False,
    cur_coords: npt.NDArray[np.float64] | None = None,
    *,
    setup: "ContactSetup",
    contact_force_vec: "ArrayVector",
    contact_history_force_vec: "ArrayVector",
    penH1: "ArrayField | None",
    maskH1: "ArrayField | None",
    reactH1: "ArrayField | None",
    state: "ContactState",
    topo: "ContactTopology",
    mlump_arr: npt.NDArray[np.float64],
    active_node_mask: npt.NDArray[np.float64] | None,
    cfg: "Config",
    step: int,
    kernels: "ContactKernels",
    cell_activity: npt.NDArray[np.float64] | None = None,
    speculative: bool = False,
    t_now: float | None = None,
    report: Callable[..., Any] = print,
    capture: Iterable[int] | None = None,
    deleted_cells: npt.NDArray[np.int64] | None = None,
    body_sides: npt.NDArray[np.int32] | None = None,
    removal_event: bool = False,
    residue_sink: Callable[[str, str], object] | None = None,
    previous_coordinates: npt.NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Evaluate one penalty law and optionally check opposite overlap.

    Assemble the total and history forces from the same prepared pairs.
    An opposite search supplies diagnostics without applying forces.
    """
    if kernels.contact_step is not None:
        # Direct callers may supply a completed endpoint; the native
        # adapter still requires its complete preparation and selection
        # services.
        return _operator.evaluate(
            u_h,
            v_h,
            dt,
            du_contact,
            do_viz,
            cur_coords,
            helpers=_OPERATOR_HELPERS,
            setup=setup,
            contact_force_vec=contact_force_vec,
            contact_history_force_vec=contact_history_force_vec,
            penH1=penH1,
            maskH1=maskH1,
            reactH1=reactH1,
            state=state,
            topo=topo,
            mlump_arr=mlump_arr,
            active_node_mask=active_node_mask,
            cfg=cfg,
            step=step,
            kernels=kernels,
            cell_activity=cell_activity,
            speculative=speculative,
            t_now=t_now,
            report=report,
            capture=capture,
            deleted_cells=deleted_cells,
            body_sides=body_sides,
            removal_event=removal_event,
            residue_sink=residue_sink,
        )

    stride = setup.n_verts
    if removal_event and np.any(du_contact != 0.0):
        raise ValueError("material removal transfer needs a zero-displacement endpoint")
    has_deletions = deleted_cells is not None and len(deleted_cells) != 0
    reference = setup.ref_coords  # reference nodal coordinates [m]
    if previous_coordinates is not None:
        previous_coordinates = np.asarray(previous_coordinates)
        if previous_coordinates.shape != reference.shape or previous_coordinates.dtype != np.dtype(
            float
        ):
            raise ValueError(
                "original previous contact endpoint layout differs from current coordinates"
            )
        if not np.isfinite(previous_coordinates).all():
            raise ValueError("non-finite original previous contact endpoint")
    contact_length = setup.h_contact  # contact length scale [m]
    from imppy.contact.setup import law_coefficients

    kn_contact, _, kt_fric, _, tau_max = law_coefficients(cfg, setup)
    has_forward = bool(len(topo.master_el_verts) and len(topo.slave_nodes))
    has_reverse = bool(len(topo.bullet_master_el_verts) and len(topo.plate_slave_nodes))
    bullet_areas, plate_areas = topo.A_ref_bullet, topo.A_ref_plate
    plate_shares = getattr(topo, "face_shares_plate", [None])[0]
    bullet_shares = getattr(topo, "face_shares_bullet", [None])[0]
    retained_plate, retained_bullet = topo.retained_slaves
    last_step, recall_warned = state.last_step, state.recall_warned
    total = as_array(contact_force_vec)
    total[:] = 0.0
    history = as_array(contact_history_force_vec)
    history[:] = 0.0
    forces = ContactForceBatch([])
    ensure_master_contact_cache(topo, setup, state)
    u_arr = as_array(u_h.vec)
    v_arr = as_array(v_h.vec)

    node_activity = active_node_mask
    threshold = contact_activity_threshold(cfg)  # just above erosion cutoff
    plate_activity = bullet_activity = None
    if topo.adjacency is not None and cell_activity is not None:
        activity = np.asarray(cell_activity, dtype=float)
        plate_activity = _owner_activity(activity, topo.owner_el_plate[0], "plate master")
        bullet_activity = _owner_activity(activity, topo.owner_el_bullet[0], "bullet master")
        # Recompute tributary areas and nodal support from live owners.
        node_activity, plate_areas, bullet_areas = slave_support(
            topo,
            activity,
            plate_activity,
            threshold,
            setup.n_verts,
            mass_support=True,
            owner_activity=_owner_activity,
        )
    forward = _SurfacePass(
        has_forward and setup.forward_search,
        has_forward and setup.forward_pass,
        plate_activity,
        bullet_areas,
        [] if do_viz else None,
    )
    reverse = _SurfacePass(
        has_reverse and setup.reverse_search,
        has_reverse and setup.reverse_pass,
        bullet_activity,
        plate_areas,
        [] if do_viz else None,
    )
    rim: dict[str, list[float]] = {
        pss: [0, 0, 0, 0.0, 0, 0.0, 0, 0, 0] + [0] * 9 + [0, 0, 0.0, 0, 0]
        for pss in ("forward", "reverse")
    }
    if cur_coords is None:
        cur_coords = _deformed_coordinates(setup, u_arr)
    else:
        cur_coords = np.asarray(cur_coords, dtype=float)
        if cur_coords.shape != reference.shape:
            raise ValueError("contact cur_coords shape does not match reference coordinates")
    endpoint_work = bind_endpoint_work(cur_coords, previous_coordinates)
    faces = _forward_faces(
        forward, cfg, topo, setup, state, cur_coords, node_activity, threshold, kernels
    )
    if faces is not None:
        forward.count_exclusions(rim["forward"], faces.features)

    acc = ContactStepAccum()
    rows: dict[str, list[tuple[float, ...]]] | None = (
        {k: [] for k in EVALUATION_KINDS}
        if (getattr(getattr(cfg, "output", None), "contact_diagnostics", False) and not speculative)
        else None
    )
    outside = _release_outside_body(
        state, topo, cur_coords, body_sides, du_contact, acc, kernels, step, endpoint_work, rows
    )
    dump_step = int(cfg.debug.residue_dump_step)
    dump: list[ResidueRow] | None = (
        [] if (dump_step >= 0 and step == dump_step and not speculative) else None
    )

    if t_now is None:
        raise ValueError(
            "the contact operation needs t_now, the physical time of the configuration it evaluates"
        )
    time = float(t_now)
    grace_time = cfg.contact.grace_transits * contact_length / cfg.properties.c_wave
    bounds = ContactStepBounds.create(
        stride,
        mass=mlump_arr,
        coordinates=cur_coords,
        kernels=kernels,
        mu=cfg.scenario.mu_fric,
        tau_max=tau_max,
        use_tau=cfg.contact.taumax,
        spring_only=cfg.contact.friction_use_spring_only,
        speculative=speculative,
        include_geometry=bool(cfg.distortion.corner_force or cfg.time.dt_composite),
    )
    # Warn once if called twice in one step (state mutates per call).
    if last_step[0] == step and not recall_warned[0]:
        report(
            "WARNING: compute_node_to_segment_contact called twice in one step — "
            "engagement, slip and energy transfers are per-call and will double-advance."
        )
        recall_warned[0] = True
    last_step[0] = step

    require_nodal_contact(cfg)
    geometry = ContactGeometry(
        cur_coords,
        v_arr,
        du_contact,
        previous_coordinates,
        mlump_arr,
        stride,
        kernels,
        cfg.scenario.mu_fric,
        kt_fric,
        cfg.contact.friction_use_spring_only,
    )
    response = ContactResponse(
        forces,
        kernels,
        cur_coords,
        geometry,
        bounds,
        dt,
        [] if cfg.debug.fric_debug else None,
    )
    if "Kn" not in state.engage:
        raise ValueError("contact history predates the nodal law; start a fresh run")
    if not topo.one_body:
        raise ValueError("nodal contact needs complete one-body lane and excluded-face evidence")

    layer = topo.layer_stiffness[0]
    if layer is None:
        raise ValueError("nodal contact needs the topology's reference volume-element support")
    eligibility = ContactPairEligibility(
        cfg,
        topo,
        setup,
        state,
        cur_coords,
        cell_activity,
        layer,
        (plate_shares, bullet_shares),
        (retained_plate, retained_bullet),
        step,
        time,
        grace_time,
    )
    evaluation = _SerialContact(
        eligibility=eligibility,
        response=response,
        stats=PreparationStats(state.engage, cfg, contact_length),
        acc=acc,
        forward=forward,
        reverse=reverse,
        node_activity=node_activity,
        threshold=threshold,
        kn=kn_contact,
        endpoint_work=endpoint_work,
        old_weights_allowed=not has_deletions and body_sides is None,
        removal_event=removal_event,
        outside=outside,
        rows=rows,
        dump=dump,
        rim=rim,
    )
    observation = evaluation.evaluate(faces, capture, total, history)
    return evaluation.finish(
        total,
        body_sides,
        deleted_cells,
        residue_sink,
        (penH1, maskH1, reactH1) if do_viz else None,
        observation,
        capture is not None and not speculative,
    )


# The native adapter's view of this owner: the topology caches and static
# tables it needs, handed at each call. contact.operator also lazily
# imports contact_activity_threshold here; keep that import lazy to avoid a
# cycle.
_OPERATOR_HELPERS = SimpleNamespace(
    ensure_master_contact_cache=ensure_master_contact_cache,
    _ensure_fast_contact_static=_ensure_fast_contact_static,
    _ensure_contact_search_static=_ensure_contact_search_static,
    native_forward_topology=native_forward_topology,
    _forward_native_inputs=_forward_native_inputs,
    _owner_activity=_owner_activity,
    node_body_of=node_body_of,  # the deletion lane's node bodies
    forward_envelope=forward_envelope,
    capture_boundary=capture_boundary,  # (capture)
    forward_history_mask=forward_history_mask,
)
