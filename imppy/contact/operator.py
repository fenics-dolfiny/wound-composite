"""Array adapter for native node-to-surface contact.

This module passes geometry, material activity and history to the native
search and contact law, then returns their completed force and work
records. The Python implementation provides an independent numerical
reference.
"""

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
import numpy.typing as npt

from imppy.contact import ACTIVITY_FLOOR
from imppy.contact import geometry as _cg
from imppy.contact.features import feature_binding
from imppy.contact.membership import floor_cells, request_cells
from imppy.contact.record import (
    ResidueRow,
    forward_search_counts,
    master_face_diagnostics,
    native_passive_search_delta,
    restore_passive_counters,
)
from imppy.contact.setup import native_law_parameters, require_nodal_contact
from imppy.contact.surface import is_immutable_share_table, retained_arrays, slave_measure
from imppy.fem.fields import as_array

if TYPE_CHECKING:
    from types import SimpleNamespace

    from imppy.config import Config
    from imppy.contact.kernels import ContactKernels, NativeFaceShares, NativeNodalScale
    from imppy.contact.setup import ContactSetup, ContactTopology
    from imppy.contact.state import ContactState, ContactStepAccum
    from imppy.contact.surface import FaceAdjacency, LayerStiffness, ShareTable
    from imppy.fem.fields import ArrayField, ArrayVector, NodalField


def apply_topology_change(
    kernels: "ContactKernels",
    state: "ContactState",
    mapping: npt.NDArray[np.int64],
    gone: list[Any],
    du: npt.NDArray[np.float64],
    step: int,
    acc: "ContactStepAccum",
    events: dict[str, int],
    *,
    role: bool,
    forward: bool,
    reverse: bool,
    nodes: list[int] | None = None,
    record: list[Any] | None = None,
    deleted_masters: bool = False,
    deleted_slaves: list[int] | tuple[()] = (),
    defer_body: bool = False,
    current_coordinates: npt.NDArray[np.float64] | None = None,
    previous_coordinates: npt.NDArray[np.float64] | None = None,
) -> None:
    """Apply a topology change; output only completed energy transfer.

    `nodes` : the population whose pairing identities live in this face map
    -- the bullet body's nodes for the plate map, the plate body's for the
    bullet map -- when both directions share one history; None means every
    key belongs to the map (one role). A removed master closes the episode.
    `record`: a list that receives the producer's lifecycle rows
    (imppy/contact/cpp/lifecycle.hpp lifecycle_row).

    Original endpoint coordinates belong to the accepted runtime interval.
    Supplying both lets the native closure evaluate its sparse-map work
    from those inputs. Without a previous endpoint, the supplied `du`
    retains its explicit-increment authority; no previous coordinates are
    reconstructed.
    """
    population = [] if nodes is None else [int(n) for n in nodes]
    endpoints: tuple[npt.NDArray[np.float64], ...] = ()
    if previous_coordinates is not None:
        if current_coordinates is None:
            raise ValueError("contact lifecycle previous coordinates need a current endpoint")
        endpoints = (current_coordinates, previous_coordinates)
    if kernels.contact_lifecycle is None:
        raise RuntimeError("contact history closure requires a native lifecycle service")
    result = kernels.contact_lifecycle(
        state,
        mapping,
        gone,
        du,
        step,
        role,
        forward,
        reverse,
        population,
        record is not None,
        bool(deleted_masters),
        list(map(int, deleted_slaves)),
        bool(defer_body),
        *endpoints,
    )
    acc.merge(result["acc"])
    for name in ("pairs_closed", "keys_remapped"):
        events[name] += result[name]
    if record is not None:
        record.extend(
            tuple(float(x) for x in row) for row in np.asarray(result["record"], dtype=float)
        )


_CONSTANT_PARAMETERS: dict[
    tuple[int, ...], "tuple[Config, ContactSetup, ContactKernels, dict[str,float]]"
] = {}


def _constant_parameters(
    cfg: "Config", setup: "ContactSetup", kernels: "ContactKernels"
) -> dict[str, float]:
    """Return the transaction parameters constant within one setup."""
    key = (id(cfg), id(setup), id(kernels), kernels.threads)
    cached = _CONSTANT_PARAMETERS.get(key)
    if cached is None or cached[0] is not cfg or cached[1] is not setup or cached[2] is not kernels:
        values = native_law_parameters(cfg, setup, kernels)
        # output.contact_diagnostics: the per-birth record's rows (the live
        # calls only; passed only when on)
        if getattr(getattr(cfg, "output", None), "contact_diagnostics", False):
            values["record"] = True
        _CONSTANT_PARAMETERS.clear()
        _CONSTANT_PARAMETERS[key] = cached = (cfg, setup, kernels, values)
    return cached[3]


_DELETION_CSR: list[
    tuple["FaceAdjacency", npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64], int]
    | None
] = [None]  # the last adjacency's CSR (single entry: a run has one adjacency)
_NODAL_VOLUME_SCALE: list[tuple[tuple[object, ...], "NativeNodalScale"] | None] = [
    None
]  # one immutable native snapshot, replaced with its layer / topology generation
_FACE_SHARES: list[
    tuple[
        "ShareTable",
        "ContactKernels",
        Callable[["ShareTable"], "NativeFaceShares"],
        "NativeFaceShares",
    ]
    | None
] = [
    None,
    None,
]  # bounded: the current immutable table/handle of each body


def _native_face_shares(
    table: "ShareTable", kernels: "ContactKernels", body: int
) -> "ShareTable | NativeFaceShares":
    """Cache immutable face topology; mutable/delivered rows stay live."""
    factory: Callable[[ShareTable], NativeFaceShares] | None = getattr(kernels, "face_shares", None)
    if factory is None:
        return table
    if not is_immutable_share_table(table):
        _FACE_SHARES[body] = None
        return table
    cached = _FACE_SHARES[body]
    if (
        cached is None
        or cached[0] is not table
        or cached[1] is not kernels
        or cached[2] is not factory
    ):
        _FACE_SHARES[body] = cached = (table, kernels, factory, factory(table))
    return cached[3]


def _native_nodal_scale(
    layer: "LayerStiffness",
    reference: npt.NDArray[np.float64],
    topo: "ContactTopology",
    kernels: "ContactKernels",
    forward: bool,
    reverse: bool,
) -> "NativeNodalScale":
    """Validate and snapshot volume data once per layer generation."""
    identities = (
        layer,
        reference,
        topo.owner_el_plate[0],
        topo.owner_el_bullet[0],
        kernels,
        topo.adjacency,
        forward,
        reverse,
    )
    cached = _NODAL_VOLUME_SCALE[0]
    if cached is None or any(old is not current for old, current in zip(cached[0], identities)):
        if kernels.nodal_volume_scale is None:
            raise RuntimeError("incomplete native nodal volume scale bundle")
        elements = layer.elements
        if elements is None:
            raise ValueError("native nodal scaling requires element blocks")
        from imppy.contact.topology import body_membership_cells

        membership = []
        for body, active in enumerate((forward, reverse)):
            cells = body_membership_cells(topo, body) if active else None
            request = request_cells(cells, None, reference)
            membership.append(None if cells is None or request is None else (cells[0], *request))
        handle = kernels.nodal_volume_scale(
            dict(
                el_ptr=elements.el_ptr,
                el_verts=elements.el_verts,
                el_vol=elements.el_vol,
                el_dbar=elements.el_dbar,
                ent_el=elements.ent_el,
                node_ptr=elements.node_ptr,
                node_ent=elements.node_ent,
                node_D=layer.node_D,
                node_Dmax=layer.node_Dmax,
                reference=reference,
                forward_elements=identities[2],
                reverse_elements=identities[3],
                continuation_membership=tuple(membership),
            )
        )
        _NODAL_VOLUME_SCALE[0] = cached = (identities, handle)
    return cached[1]


def _deletion_inputs(
    adjacency: "FaceAdjacency",
    deleted_cells: npt.NDArray[np.int64],
    node_body: npt.NDArray[np.int64],
) -> dict[str, npt.NDArray[np.int64]]:
    """Return the native deletion lane's inputs."""
    cached = _DELETION_CSR[0]
    if cached is None or cached[0] is not adjacency:
        rows = [np.asarray(r, dtype=np.int64) for r in adjacency.el_verts]
        for e, r in enumerate(rows):
            if len(r) not in (4, 6, 8):
                raise RuntimeError(f"cell {e} has {len(r)} corners (4, 6 or 8)")
            if (r < 0).any():
                raise RuntimeError(f"cell {e} has a negative vertex id")
        offsets = np.zeros(len(rows) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(r) for r in rows])
        vertices = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        _DELETION_CSR[0] = cached = (
            adjacency,
            offsets,
            vertices,
            np.asarray(adjacency.el_body, dtype=np.int64),
            int(vertices.max()) if vertices.size else -1,
        )
    _, offsets, vertices, body, vmax = cached
    if vmax >= len(node_body):  # as the native parse refuses it (the maximum cached)
        raise RuntimeError("a cell vertex id is out of the node range")
    return dict(
        offsets=offsets,
        vertices=vertices,
        body=body,
        node_body=np.asarray(node_body, dtype=np.int64),
        deleted=np.unique(np.asarray(deleted_cells, dtype=np.int64)),
    )


def publish_residue_dump(
    step: int, rows: list[ResidueRow], sink: Callable[..., Any] | None = None
) -> None:
    """Format an enabled dump; a transaction owner may defer publishing."""
    rows.sort(key=lambda row: -abs(row[4]))
    text = (
        "pass node face old_face r_weight absorb_prev absorb_cur w_scalar fn_prev fn g_old "
        "g_new |du_rel| -n.du_rel w onset n_prev_map dip_old dip_new d_old d_new old_eroded "
        "neighbor reset\n"
    )
    text += "".join(
        " ".join(str(value) if not isinstance(value, float) else f"{value:.6e}" for value in row)
        + "\n"
        for row in rows[:40]
    )
    text += (
        f"# pairs={len(rows)} sum|r|={sum(abs(row[4]) for row in rows):.6e} sum "
        f"r={sum(row[4] for row in rows):.6e}\n"
    )
    path = f"residue_dump_step{step}.txt"
    if sink is None:
        with open(path, "w") as stream:
            stream.write(text)
    else:
        sink(path, text)


def _take_native_diagnostics(
    result: dict[str, Any],
    topo: "ContactTopology",
    cell_activity: npt.NDArray[np.float64] | None,
    cfg: "Config",
) -> dict[str, Any]:
    """Detach native records and insert material-membership counts.

    This adapts completed output only; numerical history/force publication
    stays with the transaction and its caller.
    """
    diagnostics: dict[str, Any] = result.pop("diagnostics")
    if (
        "_record" in result
    ):  # the rank-local record, beside the diagnostics (ContactRuntime takes it)
        diagnostics["_record"] = result.pop("_record")
        _motion = diagnostics["_record"].get("motion")
        if _motion is not None and len(
            _motion
        ):  # (selection witness) the floor cells, a Python input (nts.py the same)
            from imppy.contact.nts import contact_activity_threshold

            _motion[:, 4] = float(
                floor_cells(topo.reverse_cells, cell_activity, contact_activity_threshold(cfg))
            )
    if (
        topo.reverse_cells is not None
    ):  # the grazing candidates tested, those admitted by membership
        # placed after switch_residue, the Python path's order
        # (imppy/contact/nts.py's return)
        _items = list(diagnostics.items())
        _at = next(i for i, (key, _) in enumerate(_items) if key == "switch_residue") + 1
        _outcome = result.get("membership_outcome") or (0, 0, 0, 0.0)
        _classified = result.get("membership_classified") or (0,) * 9  # (boxes_total last)
        _items.insert(
            _at,
            (
                "membership",
                (
                    *tuple(int(x) for x in result.get("membership") or (0, 0)),
                    int(_outcome[0]),
                    int(_outcome[1]),
                    int(_outcome[2]),
                    float(_outcome[3]),
                    *tuple(int(x) for x in _classified),
                ),
            ),
        )
        _items.insert(
            _at + 1,
            ("inside_nearest", tuple(int(x) for x in (result.get("inside_nearest") or (0,) * 8))),
        )
        diagnostics = dict(_items)
    return diagnostics


class _NativeGeometryResult(TypedDict):
    """Geometry entries returned by the serial native evaluator."""

    rim: tuple[list[float], list[float]]
    forward_reserve: dict[str, object] | None
    reverse_reserve: dict[str, object] | None


def _insert_native_geometry_diagnostics(
    diagnostics: dict[str, object],
    result: _NativeGeometryResult,
    forward_query: tuple[int, ...],
    forward: bool,
    reverse: bool,
) -> dict[str, object]:
    """Insert search, rim and certificate readbacks in reference order."""
    # searched, outside, kept by history, below the old cutoff: after
    # frame_fallback_n, the Python impl's position
    _items: list[tuple[str, object]] = list(diagnostics.items())
    _at = next(i for i, (key, _) in enumerate(_items) if key == "frame_fallback_n") + 1
    _items.insert(_at, ("forward_query", forward_query))

    def _rim_tuple(
        values: list[float],
    ) -> tuple[
        float, ...
    ]:  # (rim rule) the Python impl's types (nts.RIM_FIELDS): counts int, nts.RIM_FLOATS
        # float (a literal: nts imports this module)
        return tuple(float(v) if k in (3, 5, 20) else int(v) for k, v in enumerate(values))

    _rim = {"forward": _rim_tuple(result["rim"][0]), "reverse": _rim_tuple(result["rim"][1])}
    _items.insert(_at + 1, ("rim", _rim))
    # the certificate-reserve blocks of the PHYSICAL passes (search.hpp
    # CellRecords; nts.py _reserve_evidence), at the Python lane's position
    _items.insert(
        _at + 2,
        (
            "certificate_reserve",
            {
                "forward": (result["forward_reserve"] or None) if forward else None,
                "reverse": result["reverse_reserve"] if reverse else None,
            },
        ),
    )
    _items.insert(_at + 3, ("rim_attribution", None))  # not measured
    diagnostics = dict(_items)
    return diagnostics


def evaluate(
    u_h: "NodalField",
    v_h: "NodalField",
    dt: float,
    du_contact: npt.NDArray[np.float64] | None,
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
    native_endpoint: bool = False,
    book_damping: bool = True,
    helpers: "SimpleNamespace",
    capture: Iterable[int] | None = None,
    deleted_cells: npt.NDArray[np.int64] | None = None,
    body_sides: npt.NDArray[np.int32] | None = None,
    removal_event: bool = False,
    residue_sink: Callable[..., Any] | None = None,
) -> dict[str, object]:
    """Marshal serial native contact inputs; publish transactional outputs.

    helpers: the topology-cache owner's functions (imppy.contact.nts hands
    its own), with a lazy nts import for contact_activity_threshold.
    Distributed views are refused here; MPI uses
    contact.distributed.native. The independent Python serial law consumes
    the same resolved contact model.
    """
    kernels.require_native()
    assert kernels.contact_step is not None
    require_nodal_contact(cfg)
    visualization = None
    if do_viz:
        if penH1 is None or maskH1 is None or reactH1 is None:
            raise ValueError("contact visualization requires penetration, mask and reaction fields")
        visualization = (penH1, maskH1, reactH1)
    if "Kn" not in state.engage:
        raise ValueError("contact history predates the nodal law; start a fresh run")
    if not topo.one_body:
        raise ValueError(
            "nodal contact needs complete one-body evidence; MPI uses its native controller"
        )
    _nv = setup.n_verts
    _ref_coords = setup.ref_coords
    _h_contact = setup.h_contact
    h_min = setup.h_min
    (_FORWARD_PASS, _REVERSE_PASS) = (setup.forward_pass, setup.reverse_pass)
    (_FORWARD_SEARCH, _REVERSE_SEARCH) = (setup.forward_search, setup.reverse_search)
    if len(topo.master_el_verts) == 0 or len(topo.slave_nodes) == 0:
        _FORWARD_SEARCH = _FORWARD_PASS = False
    if len(topo.bullet_master_el_verts) == 0 or len(topo.plate_slave_nodes) == 0:
        _REVERSE_SEARCH = _REVERSE_PASS = False
    _OPPOSITE_DIAG = setup.opposite_diag
    master_el_verts = topo.master_el_verts
    bullet_master_el_verts = topo.bullet_master_el_verts
    _bullet_verts_sorted = topo.bullet_verts_sorted
    (_A_ref_bullet, _A_ref_plate) = (topo.A_ref_bullet, topo.A_ref_plate)
    (_last_step, _recall_warned) = (state.last_step, state.recall_warned)
    _rev_filt_stats = state.rev_filt_stats
    helpers.ensure_master_contact_cache(topo, setup, state)
    _input_coords, _input_increment = cur_coords, du_contact
    u_arr = as_array(u_h.vec)
    v_arr = as_array(v_h.vec)
    f_arr = as_array(contact_force_vec)
    fh_arr = as_array(contact_history_force_vec)
    _ca_h1_arr = active_node_mask
    _ca_threshold = ACTIVITY_FLOOR + 1e-08
    n_slave_eroded = 0
    _opp_cp = {}
    n_master_eroded = 0
    n_bmaster_eroded = 0
    n_nodes = _ref_coords.shape[0]
    if cur_coords is None:
        # Shape/layout placeholder only; the transaction constructs X + u.
        cur_coords = _ref_coords
    else:
        cur_coords = np.asarray(cur_coords, dtype=float)
        if cur_coords.shape != _ref_coords.shape:
            raise ValueError("contact cur_coords shape does not match reference coordinates")
    _native_owner = None
    if _FORWARD_SEARCH:
        _owner_static = helpers._ensure_fast_contact_static(
            cfg, topo, setup, state, kernels=kernels
        )
        _owner_bounds = np.zeros((2, 3))  # replaced inside the transaction
        _native_owner = dict(
            offsets=_owner_static["fwd_own_off"],
            vertices=_owner_static["fwd_own_idx"],
            face_elements=_owner_static["fwd_val_face_el"],
            first_face=_owner_static["fwd_val_first_face"],
            reference=_owner_static["fwd_val_reference"],
            bounds=np.asarray(_owner_bounds),
            face_activity=None,
            has_activity=_ca_h1_arr is not None,
            h=_h_contact,
            quad_epsilon=cfg.contact.quad_degeneracy_eps,
            topology=helpers.native_forward_topology(_owner_static, setup, kernels),
        )
    n_fwd_gross_flip = 0
    fwd_validity = {}
    _native_requests = []
    _dump_step = int(cfg.debug.residue_dump_step)
    _dump_rows: list[tuple[Any, ...]] | None = (
        [] if _dump_step >= 0 and step == _dump_step and (not speculative) else None
    )
    if t_now is None:
        raise ValueError(
            "the contact operation needs t_now, the physical time of the configuration it evaluates"
        )
    _t_now = float(t_now)
    _mla = mlump_arr
    n_track_reset = 0
    n_local_skip_far = 0
    n_global_path = 0
    n_hyb_scalar = 0
    n_hyb_batched = 0
    n_hyb_ambiguous = 0
    n_hyb_violation = 0
    _passive_cp_base = (
        dict(_cg._CP_STATS)
        if ((_FORWARD_SEARCH and not _FORWARD_PASS) or (_REVERSE_SEARCH and not _REVERSE_PASS))
        else {}
    )
    _opp_rev_filt = {}
    _hy_S = helpers._ensure_contact_search_static(topo, setup, state)
    _fwd_query: tuple[int, ...] = (0, 0, 0, 0)
    if _FORWARD_SEARCH:
        # The envelope follows the CURRENT endpoint X + u. Under native
        # preparation cur_coords is a reference placeholder; the
        # transaction constructs the same per-component sums itself.
        _env_coords = cur_coords
        if _input_coords is None:
            _env_coords = _ref_coords.copy()
            _env_coords[:, 0] += u_arr[:n_nodes]
            _env_coords[:, 1] += u_arr[_nv : _nv + n_nodes]
            _env_coords[:, 2] += u_arr[2 * _nv : 2 * _nv + n_nodes]
            if not np.all(np.isfinite(_env_coords)):
                # Refuse the completed interval before the envelope sees a
                # non-finite query, including the zero first increment.
                raise FloatingPointError("non-finite completed-interval contact displacement")
        # Plate OWNER activity controls the envelope in both preparations.
        _env_face_act = None
        if topo.adjacency is not None and cell_activity is not None:
            _env_face_act = helpers._owner_activity(
                np.asarray(cell_activity, dtype=float), topo.owner_el_plate[0], "plate master"
            )
        _fwd_env = helpers.forward_envelope(
            _hy_S, _env_coords, _env_face_act, _ca_threshold, setup.h_min, setup.h_contact
        )
        _fwd_hist = helpers.forward_history_mask(state, len(cur_coords))
        _inputs = helpers._forward_native_inputs(
            cfg,
            setup,
            state,
            cur_coords,
            (None, None, None, None),
            _ca_h1_arr,
            _hy_S,
            kernels=kernels,
            envelope=_fwd_env,
            history=_fwd_hist,
            witness=(
                bool(getattr(getattr(cfg, "output", None), "contact_diagnostics", False))
                and not speculative
                and _FORWARD_PASS
            ),
        )
        _inputs[0]["owner"] = _native_owner
        # (capture) the captured nodes' forward queries keep their rows
        # (the record's live serial physical pass only)
        if capture is not None and _inputs[1]["witness"]:
            _inputs[1]["capture"] = sorted({int(n) for n in capture})
        _native_forward = (*_inputs, None)
    _native_requests.append(
        dict(
            reverse=False,
            physical=_FORWARD_PASS,
            nodes=[],
            selected={},
            neighbor_offsets=_hy_S["fwd_neighbor_offsets"],
            neighbor_indices=_hy_S["fwd_neighbor_indices"],
            areas=_A_ref_bullet,
            eroded=None,
            topology=helpers.native_forward_topology(_hy_S, setup, kernels),
        )
    )
    # Reference volume support, retained-orphan scales and damping for the
    # nodal law.
    _layer = topo.layer_stiffness[0]
    if (
        _layer is None
        or _layer.bullet_K is None
        or _layer.bullet_tau is None
        or _layer.elements is None
        or _layer.node_D is None
        or _layer.node_Dmax is None
    ):
        raise ValueError(
            "nodal contact needs the topology's nodal layer stiffness (built at setup)"
        )
    _nodal_volume = _native_nodal_scale(
        _layer, _ref_coords, topo, kernels, _FORWARD_PASS, _REVERSE_PASS
    )
    _native_requests[-1].update(
        face_stiffness=_layer.plate_face,
        node_K=_layer.bullet_K,
        node_A=_layer.bullet_A,
        node_tau=_layer.bullet_tau,
        nodal_volume=_nodal_volume,
        volume_activity=cell_activity,
    )
    if _FORWARD_SEARCH:
        _native_requests[-1]["search"] = _native_forward
    _opp_rf_snap = dict(_rev_filt_stats) if _REVERSE_SEARCH and (not _REVERSE_PASS) else None
    (n_rev_gross_flip, rev_validity) = (0, {})
    _rev_membership = None  # owner-authoritative live master material
    if _REVERSE_SEARCH:
        _rev_membership = request_cells(topo.reverse_cells, cell_activity, _ref_coords)
        S = helpers._ensure_fast_contact_static(cfg, topo, setup, state, kernels=kernels)
        owner = dict(
            offsets=S["b_own_off"],
            vertices=S["b_own_idx"],
            face_elements=S["b_val_face_el"],
            first_face=S["b_val_first_face"],
            reference=S["b_val_reference"],
            bounds=np.zeros((2, 3)),
            face_activity=None,
            has_activity=_ca_h1_arr is not None,
            h=_h_contact,
            quad_epsilon=cfg.contact.quad_degeneracy_eps,
        )
        arrays = dict(
            coordinates=cur_coords,
            face_offsets=S["b_vert_off"],
            vertices=S["b_vert_flat"],
            ring_offsets=S["b_neighbor_offsets"],
            ring_faces=S["b_neighbor_indices"],
            slaves=S["plate_slave_arr"],
            activity=np.empty(0) if _ca_h1_arr is None else _ca_h1_arr,
            pool_offsets=np.empty(0, dtype=np.int64),
            pool_faces=np.empty(0, dtype=np.int64),
            owner=owner,
            history_mask=np.zeros(0, dtype=np.uint8),
        )  # the reverse owner's tables: no forward query
        parameters = dict(
            old_zmin=-np.inf,
            envelope=[-np.inf] * 3 + [np.inf] * 3,
            active_min=_ca_threshold,
            hysteresis=cfg.contact.face_hysteresis,
            dip_factor=cfg.contact.dip_factor_fwd,
        )
        _native_requests.append(
            dict(
                reverse=True,
                physical=_REVERSE_PASS,
                nodes=[],
                selected={},
                neighbor_offsets=S["b_neighbor_offsets"],
                neighbor_indices=S["b_neighbor_indices"],
                areas=_A_ref_plate,
                master_active=0,
                z_threshold=-np.inf,
                bounds_min=np.zeros(3),
                bounds_max=np.zeros(3),
                activity=_ca_h1_arr,
                activity_threshold=_ca_threshold,
                rigid_master=cfg.scenario.rigid_bullet,
                reverse_search=dict(
                    arrays=arrays,
                    parameters=parameters,
                    slaves=S["plate_slave_arr"],
                    membership=_rev_membership,
                    bullet_vertices=_bullet_verts_sorted,
                    h_min=h_min,
                    hysteresis=cfg.contact.face_hysteresis,
                    topk=cfg.contact.rev_topk,
                    filter=tuple(
                        _rev_filt_stats[key] for key in ("total", "on_reset", "nodes_on_reset")
                    ),
                    reset=state.rev_reset_flag[0],
                ),
            )
        )
        _native_requests[-1].update(
            face_stiffness=_layer.bullet_face,
            node_K=_layer.plate_K,
            node_A=_layer.plate_A,
            node_tau=_layer.plate_tau,
            nodal_volume=_nodal_volume,
            volume_activity=cell_activity,
        )
    if _opp_rf_snap is not None:
        _opp_rev_filt = restore_passive_counters(_rev_filt_stats, _opp_rf_snap)
    for request in _native_requests:
        if "search" in request or "reverse_search" in request:
            binding = feature_binding(topo, kernels, request["reverse"])
            request.update(feature_topology=binding.topology, feature_indices=binding.indices)
    if body_sides is not None:
        body_forward = np.zeros(_nv, dtype=bool)
        body_forward[np.asarray(sorted(topo.bullet_verts_all), dtype=np.int64)] = True
        for request in _native_requests:
            # The owning body still owes an episode disposition when its
            # last face disappears. Search/force eligibility must not hide
            # the independently certified OUTSIDE result at this zero-X
            # event.
            if setup.reverse_pass if request["reverse"] else setup.forward_pass:
                side = body_sides.copy()
                side[body_forward if request["reverse"] else ~body_forward] = -2
                request["body_side"] = side
    _native_parameters = dict(
        _constant_parameters(cfg, setup, kernels),
        dt=dt,
        time=_t_now,
        step=step,
        speculative=speculative,
        removal_event=removal_event,
        viz=do_viz,
        dump=_dump_rows is not None,
        previous_step=_last_step[0],
        reverse_reset=state.rev_reset_flag[0],
        reverse_filter=tuple(
            _rev_filt_stats[key] for key in ("total", "on_reset", "nodes_on_reset")
        ),
        recall_warned=_recall_warned[0],
        force_out=f_arr,
        history_force_out=fh_arr,
    )
    _native_parameters["preparation"] = dict(
        reference=_ref_coords,
        displacement=u_arr,
        coordinates=_input_coords,
        increment=_input_increment,
        bullet_vertices=_bullet_verts_sorted,
        bounds=None,
        cells=cell_activity if topo.adjacency is not None else None,
        plate_owners=topo.owner_el_plate[0],
        bullet_owners=topo.owner_el_bullet[0],
        surface_owners=topo.owner_el_bsurf[0],
        plate_shares=_native_face_shares(topo.face_shares_plate[0], kernels, 0),
        bullet_shares=_native_face_shares(topo.face_shares_bullet[0], kernels, 1),
        threshold=_ca_threshold,
        plate_retained=retained_arrays(topo.retained_slaves[0])
        if topo.adjacency is not None
        else None,
        bullet_retained=retained_arrays(topo.retained_slaves[1])
        if topo.adjacency is not None
        else None,
        # the deletion lane's cells and the deleted list
        # (nts.compute_node_to_segment_contact deleted_cells)
        deletion=(
            _deletion_inputs(topo.adjacency, deleted_cells, helpers.node_body_of(topo, _nv))
            if (
                deleted_cells is not None
                and topo.adjacency is not None
                and cell_activity is not None
            )
            else None
        ),
        endpoint=native_endpoint,
        book_damping=book_damping,
        min_work=state.damp_stats["min_work"],
        injection_events=state.damp_stats["injection_events"],
        injection_energy=state.damp_stats["injection_energy"],
    )
    if du_contact is None:
        du_contact = _ref_coords  # shape placeholder, never consumed numerically
    _native_parameters["one_body"] = bool(
        topo.one_body
    )  # the topology's explicit one-body contract
    _native_parameters["published"] = True
    _native = kernels.contact_step(
        _native_requests, state, _native_parameters, cur_coords, v_arr, du_contact, _mla
    )
    if "exposed_requests" in _native:
        from imppy.contact.exposed import serial_scene
        from imppy.contact.membership import live_master_cells

        # The first native transaction published neither history nor
        # outputs. Prove the replacement on detached current fields, then
        # retry once.
        frozen_u = np.array(u_arr, copy=True)
        frozen_activity = None if cell_activity is None else np.array(cell_activity, copy=True)
        world = (
            np.array(_input_coords, copy=True)
            if _input_coords is not None
            else _ref_coords + frozen_u.reshape(3, _nv).T[:n_nodes]
        )
        if topo.reverse_cells is None:
            raise RuntimeError("exposed boundary query requires reverse volume cells")
        cells = live_master_cells(world, topo.reverse_cells, frozen_activity, _ref_coords)
        scene = serial_scene(topo, world, cells, _native["exposed_active"])
        choices = []
        for node, point in _native["exposed_requests"]:
            proof = scene.resolve(node, point)
            choices.append((proof.node, proof.face, proof.point, proof.distance_upper))
        if not np.array_equal(u_arr, frozen_u) or (
            cell_activity is not None
            and (frozen_activity is None or not np.array_equal(cell_activity, frozen_activity))
        ):
            raise RuntimeError("material endpoint changed during exposed-boundary qualification")
        _native_parameters["exposed_faces"] = choices
        _native = kernels.contact_step(
            _native_requests, state, _native_parameters, cur_coords, v_arr, du_contact, _mla
        )
        if "exposed_requests" in _native:
            raise RuntimeError("exposed boundary retry did not complete its geometric proof")
    _last_step[0] = step
    _recall_warned[0] = _native["recall_warned"]
    for _warning_code, _warning_message in _native["warnings"]:
        report(_warning_message)
    if _native["forward_owner"] is not None:
        (n_master_eroded, n_fwd_gross_flip, fwd_validity) = _native["forward_owner"]
    if _native["reverse_owner"] is not None:
        (n_bmaster_eroded, n_rev_gross_flip, rev_validity, _filter, _n_bactive) = _native[
            "reverse_owner"
        ]
        if _REVERSE_PASS:
            _rev_filt_stats.update(zip(("total", "on_reset", "nodes_on_reset"), _filter))
        else:
            _opp_rev_filt = dict.fromkeys(_rev_filt_stats, 0)
            _opp_rev_filt.update(
                (key, value - _rev_filt_stats[key])
                for key, value in zip(("total", "on_reset", "nodes_on_reset"), _filter)
            )
            _opp_cp = native_passive_search_delta(_native["passive_forward_cp"], _passive_cp_base)
    elif _REVERSE_SEARCH and not _REVERSE_PASS:
        # Defensive zero initialization if reverse evidence is absent;
        # the complete native reverse operator supplies reverse_owner.
        _opp_cp = {key: 0 for key, value in _passive_cp_base.items() if isinstance(value, int)}
    if _native.get("forward_query") is not None:
        _fwd_query = tuple(int(x) for x in _native["forward_query"])
    if _native["forward_counts"] is not None:
        _counts = _native["forward_counts"]
        n_slave_eroded += _counts[0]
        n_track_reset += _counts[1]
        n_local_skip_far += _counts[2]
        n_hyb_scalar += _counts[3]
        n_hyb_batched += _counts[4]
        n_hyb_ambiguous += _counts[5]
        n_hyb_violation += _counts[6]
        n_global_path += _counts[7]
        if _FORWARD_SEARCH and not _FORWARD_PASS:
            _opp_cp = native_passive_search_delta(_native["passive_forward_cp"], _passive_cp_base)
            _opp_cp.update(
                forward_search_counts(
                    True,
                    scalar=n_hyb_scalar,
                    batched=n_hyb_batched,
                    ambiguous=n_hyb_ambiguous,
                    violations=n_hyb_violation,
                )
            )
    if "force" in _native:  # an extension without direct publication
        f_arr[:] = _native.pop("force")
        fh_arr[:] = _native.pop("history_force")
    diagnostics = _take_native_diagnostics(_native, topo, cell_activity, cfg)
    n_opp_deep = _native["n_opp_deep"]
    n_opp_candidate_invalid = _native["n_opp_candidate_invalid"]
    _dump_rows = _native["_dump_rows"]
    if _dump_rows is not None:
        publish_residue_dump(step, _dump_rows, residue_sink)
    if visualization is not None:
        penetration, mask, reaction = visualization
        as_array(penetration.vec)[:] = _native["viz_pen"]
        as_array(mask.vec)[:] = _native["viz_mask"]
        as_array(reaction.vec)[:] = _native["viz_reaction"]
    diagnostics.update(
        {
            "opposite_overlap_measured": bool(
                _OPPOSITE_DIAG
                and (len(bullet_master_el_verts) > 0 if _FORWARD_PASS else len(master_el_verts) > 0)
            ),
            **master_face_diagnostics(
                _FORWARD_PASS,
                _REVERSE_PASS,
                _OPPOSITE_DIAG,
                forward_validity=fwd_validity,
                reverse_validity=rev_validity,
                forward_flips=n_fwd_gross_flip,
                reverse_flips=n_rev_gross_flip,
                closest_point=_opp_cp,
                deep=n_opp_deep,
                candidate_invalid=n_opp_candidate_invalid,
                rev_filter=_opp_rev_filt,
            ),
            "n_track_reset": n_track_reset,
            "n_global_path": n_global_path,
            "n_local_skip_far": n_local_skip_far,
            **forward_search_counts(
                _FORWARD_PASS,
                scalar=n_hyb_scalar,
                batched=n_hyb_batched,
                ambiguous=n_hyb_ambiguous,
                violations=n_hyb_violation,
            ),
            "n_slave_eroded": n_slave_eroded,
            "n_master_eroded": n_master_eroded,
            "n_bmaster_eroded": n_bmaster_eroded,
        }
    )
    if native_endpoint:
        work, _scale, minimum, events, energy = _native["endpoint"]
        diagnostics["damp_work"] = work
        state.damp_stats.update(min_work=minimum, injection_events=events, injection_energy=energy)
    diagnostics = _insert_native_geometry_diagnostics(
        diagnostics, _native, _fwd_query, _FORWARD_PASS, _REVERSE_PASS
    )
    if capture is not None and not speculative:
        # (capture) the call-boundary values a captured evaluation dumps
        # verbatim (nts.py the same; the runtime pops them): the physical
        # passes' masked lists, the forward envelope / history mask, the
        # active node mask used
        _one = topo.one_body  # the native lanes emit the masked lists for a one-body topology
        _m_fwd, _m_rev = _native["rim_masked"]
        _mask = _ca_h1_arr
        if topo.adjacency is not None and cell_activity is not None:
            # the transaction builds the active node mask itself (the face
            # shares' measure of the cell activity, nts.py's statement):
            # the export is that mask, recomputed here by the same
            # statement (the raw cells.h1 is not the mask used by the
            # evaluation).
            _cell_act = np.asarray(cell_activity, dtype=float)
            _support = True  # current nodal slave support is positive material activity
            _, _np = slave_measure(
                topo.face_shares_plate[0],
                helpers._owner_activity(_cell_act, topo.owner_el_plate[0], "plate master"),
                _ca_threshold,
                setup.n_verts,
                retained=retained_arrays(topo.retained_slaves[0]),
                mass_support=_support,
            )
            _, _nb = slave_measure(
                topo.face_shares_bullet[0],
                helpers._owner_activity(_cell_act, topo.owner_el_bsurf[0], "bullet surface"),
                _ca_threshold,
                setup.n_verts,
                retained=retained_arrays(topo.retained_slaves[1]),
                mass_support=_support,
            )
            _mask = np.maximum(_np, _nb)
        diagnostics["_capture"] = helpers.capture_boundary(
            _m_fwd if (_FORWARD_PASS and _one) else None,
            _m_rev if (_REVERSE_PASS and _one) else None,
            _fwd_env if _FORWARD_SEARCH else None,
            _fwd_hist if _FORWARD_SEARCH else None,
            _mask,
        )
    return diagnostics
