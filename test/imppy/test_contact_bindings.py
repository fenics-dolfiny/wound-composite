"""Native Q1 edge projection, interpolation and stability."""

from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from _contact_fixture import contact_parameters
from _mesh_fixture import gmsh_hex_vertices

from imppy.contact import geometry as cg
from imppy.contact.kernels import ContactKernels, cpp_kernels
from imppy.contact.search import ForwardTrackedSelection
from imppy.contact.state import ContactState, OnsetObservation
from imppy.contact.surface import face_share_arrays


def test_shared_reactions_and_endpoint_history(contact_ops: ContactKernels) -> None:
    # Two equal-length edges meeting at node 1. The second moving
    # node is three quarters of the way from node 1 to node 2.
    force = np.arange(15.0)
    history = -force
    f = np.array([[1.0, 3.0, 2.0], [4.0, -2.0, 1.0]])
    h = f[::-1].copy() * 2
    incidence = np.array([[-0.5, -0.5, 0, 1, 0], [0, -0.25, -0.75, 0, 1]])
    contact_ops.scatter_pair_forces(
        np.array([3, 4], np.int64),
        np.array([0, 2, 4], np.int64),
        np.array([0, 1, 1, 2], np.int64),
        np.array([0.5, 0.5, 0.25, 0.75]),
        f,
        h,
        force,
        history,
    )
    np.testing.assert_array_equal(force, np.arange(15) + (f.T @ incidence).ravel())
    np.testing.assert_array_equal(history, -np.arange(15) + (h.T @ incidence).ravel())


def test_scatter_validates_all_rows_before_assembly() -> None:
    scatter = cpp_kernels(1).scatter_pair_forces
    force = np.arange(12.0)
    history = -force
    args = dict(
        nodes=np.array([2, 3], np.int64),
        offsets=np.array([0, 1, 2], np.int64),
        vertices=np.array([0, 1], np.int64),
        weights=np.ones(2),
        forces=np.ones((2, 3)),
        histories=np.zeros((2, 3)),
        force=force,
        history=history,
    )
    for key, value, reason in (
        ("force", force[:-1], "force buffers"),
        ("history", np.ndarray(12, float, bytearray(97), offset=1), "aligned"),
        ("history", force, "alias"),
        ("nodes", np.arange(2, dtype=np.int32), "int64"),
        ("weights", history[:2], "alias"),
        ("forces", ["x"], "converted"),
        ("vertices", np.ones((1, 2), np.int64), "force buffers"),
        ("offsets", np.array([0, 2], np.int64), "force CSR"),
        ("histories", np.ones((2, 2)), "pair force batch"),
        ("offsets", np.array([1, 1, 2], np.int64), "endpoints"),
        ("nodes", np.array([2, 4], np.int64), "node/offset"),
        ("vertices", np.array([0, -1], np.int64), "master vertex"),
    ):
        with pytest.raises((ValueError, TypeError), match=reason):
            scatter(**(args | {key: value}))
        np.testing.assert_array_equal(force, np.arange(12))
        np.testing.assert_array_equal(history, -np.arange(12))


def _edge_case(
    scale: float = 1.0,
) -> tuple[ContactState, dict[str, Any], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    cube = gmsh_hex_vertices()
    ref = np.vstack((cube - [0, 0, 1], cube + np.array([0.25, 0, 0])))
    du = np.zeros_like(ref)
    du[8:, 2] = -1 / 16
    # Unit cube thickness and area give springs 6 and 12 in series.
    blocks = scale * np.array([[1, 2, 6, 0, 0, 0], [1, 2, 12, 0, 0, 0]])
    volume = dict(
        el_ptr=[0, 8, 16],
        el_verts=np.arange(16),
        ent_el=np.repeat([0, 1], 8),
        node_ptr=np.arange(17),
        node_ent=np.arange(16),
        el_vol=[1, 1],
        el_dbar=blocks,
        node_D=np.repeat(blocks, 8, axis=0),
        node_Dmax=scale * np.repeat([6, 12], 8),
        reference=ref,
        face_elements=[0],
        active=[1, 1],
    )
    xi = (-0.5, -1.0)
    candidate = (0, 1 / 256, [4, 5, 6, 7], [0.75, 0.25, 0, 0], [0, 0, 1], -1 / 16, 0, xi, False)
    request = dict(
        reverse=False,
        physical=True,
        nodes=[8],
        selected={8: candidate},
        eroded=[False],
        neighbor_offsets=[0, 0],
        neighbor_indices=[],
        areas=np.full(16, 0.25),
        entries=face_share_arrays([[8, 9, 10, 11]], ref, ref[8:].mean(axis=0, keepdims=True)),
        face_stiffness=[6 * scale],
        node_K=volume["node_Dmax"],
        node_A=np.full(16, 0.25),
        node_tau=np.zeros(16),
        nodal_volume=volume,
    )
    state = ContactState(
        kin_planes=[None], last_master_face=[np.full(16, -1)], last_master_xieta=[np.zeros((16, 2))]
    )
    state.last_master_face[0][12] = 0
    return state, request, ref, du


# Scaling all stiffnesses and masses together preserves the time step.
# Exercise a subnormal force and an overflowing product of stiffnesses.
@pytest.mark.parametrize(
    ("scale", "geometry"),
    [(1.0, False), (np.finfo(float).tiny, False), (2.0**600, False), (1.0, True)],
)
@pytest.mark.parametrize("persistent", [False, True])
def test_edge_projection(
    scale: float, geometry: bool, persistent: bool, native_contact: ModuleType
) -> None:
    state, request, ref, du = _edge_case(scale)
    xi = (-0.5, -1.0)
    store = native_contact.NativeHistoryStore(state, OnsetObservation) if persistent else None
    if persistent:
        request["selected"] = _select_edge(native_contact, ref + du, store)
    result = native_contact.contact_step(
        state,
        [request],
        contact_parameters(geometry=geometry),
        ref + du,
        np.zeros(48),
        du,
        np.full(16, scale),
        store,
    )
    # F = 4/16. At x = 1/4, split the reaction 3:1 along the edge.
    force = np.zeros((3, 16))
    force[2, [4, 5, 8]] = [-3 / 16, -1 / 16, 1 / 4]
    # Keep the reference values normal even for subnormal forces.
    np.testing.assert_array_equal(result["force"] / scale, force.ravel())
    np.testing.assert_array_equal(result["history_force"] / scale, force.ravel())
    if persistent:
        assert result["tracker"][8] == 0
        np.testing.assert_array_equal(result["xieta"][8], xi)
    else:
        snapshot = result["state"]
        assert snapshot["engage"]["Kn"] == {8: 4 * scale}
        assert snapshot["engage"]["E"].keys() == {8}
        assert snapshot["engage"]["E"][8] / scale == 1 / 128
        np.testing.assert_array_equal(snapshot["last_master_xieta"][8], xi)
    # The isolated pair has eigenvalue 4 (1 + (3/4)² + (1/4)²) = 6.5.
    # The largest assembled absolute row sum, 8, controls the step.
    # On the edge the transverse unit-vector derivative contributes
    # F/depth = 4 times the same relative motion. Its row sums match.
    rows = np.zeros(16)
    rows[[4, 5, 8]] = [6, 2, 8]
    if geometry:
        rows *= 2
    assert result["n_geom_fd_fail"] == 0
    np.testing.assert_array_equal(result["_cnode_acc"], 0)
    np.testing.assert_allclose(result["_knode_acc"] / scale, rows, rtol=1e-8)
    assert result["_dt_pair_min"] == pytest.approx(2 / np.sqrt(rows.max()), rel=1e-8)


@pytest.mark.parametrize(
    ("corners", "angle", "rigid"),
    [
        (3, 0.4, False),
        (4, 0.4, True),
        (4, np.nextafter(1e-12, 0.0), False),
        (4, np.nextafter(1e-12, 1.0), False),
    ],
)
def test_sliding_edge_transport(
    corners: int, angle: float, rigid: bool, native_contact: ModuleType
) -> None:
    """Transport a sticking spring through an edge-normal change."""
    state, request, ref, du = _edge_case()
    store = native_contact.NativeHistoryStore(state, OnsetObservation)

    def advance(
        i: int, old: npt.NDArray[np.float64], now: npt.NDArray[np.float64], tilt: float
    ) -> npt.NDArray[np.float64]:
        u = now[8, 0]
        normal = [0.0, np.sin(tilt), np.cos(tilt)]
        xi = (2 * u - 1, -1.0) if corners == 4 else None
        request["selected"] = {
            8: (
                0,
                1 / 256,
                [4, 5, 6, 7][:corners],
                [1 - u, u, 0.0, 0.0][:corners],
                normal,
                -1 / 16,
                0,
                xi,
                False,
            )
        }
        params = contact_parameters(kt=0.5, mu=0.5, geometry=True, step=i, time=float(i))
        result = native_contact.contact_step(
            state, [request], params, now, np.zeros(48), now - old, np.ones(16), store
        )
        assert result["n_geom_fd_fail"] == 0 and 0 < result["_dt_pair_min"] < 1
        return np.asarray(result["force"], dtype=float).reshape(3, -1)

    start = ref + du
    slide = start.copy()
    slide[8:, 0] += 1 / 64
    advance(1, ref, start, 0)
    np.testing.assert_array_equal(advance(2, start, slide, 0)[:, 8], [-1 / 32, 0, 1 / 4])

    def turn(theta: float) -> npt.NDArray[np.float64]:
        sine, cosine = np.sin(theta), np.cos(theta)
        if rigid:
            return np.asarray(
                slide @ np.array([[1.0, 0.0, 0.0], [0, cosine, -sine], [0, sine, cosine]]),
                dtype=np.float64,
            )
        moved = slide.copy()
        moved[8:] += np.array([0.0, -sine, 1 - cosine]) / 16
        return moved

    if not rigid:
        # A rejected turn must preserve the spring for retry.
        with pytest.raises(ValueError, match="CONTACT_FRICTION_TRANSPORT_UNRESOLVED"):
            advance(3, slide, turn(1e-12), 1e-12)
        assert store.generation == 2
    force = advance(3, slide, turn(angle), angle)
    # A common rotation produces no slip. Turning just the loaded node
    # adds a chord projection -sin(angle)/16 along the new tangent, Kt=2.
    s, c = np.sin(angle), np.cos(angle)
    basis = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    np.testing.assert_allclose(
        basis @ force[:, 8], [-1 / 32, 0 if rigid else s / 8, 1 / 4], atol=2e-16, rtol=1e-14
    )
    np.testing.assert_allclose(force.sum(axis=1), 0, atol=2e-16)


def test_invalid_contact_input_cannot_publish_force_or_history(native_contact: ModuleType) -> None:
    state, request, ref, du = _edge_case()
    store = native_contact.NativeHistoryStore(state, OnsetObservation)
    out = np.full(96, -1.0)
    params = contact_parameters(force_out=out[:48], history_force_out=out[48:])

    def apply(direction: dict[str, Any], controls: dict[str, object]) -> None:
        native_contact.contact_step(
            state, [direction], controls, ref + du, np.zeros(48), du, np.ones(16), store
        )

    volume = request["nodal_volume"]
    witness = (8, 0, [0.25, 0.0, 0.0], 0.0)
    for override, reason in (
        (dict(body_side=[0]), "native integer"),
        (dict(body_side=np.full(16, 4, np.int32)), "body side code"),
        (dict(neighbor_offsets=[1, 0]), "neighbor offsets"),
        (dict(neighbor_offsets=[0, 1, 0]), "neighbor offsets"),
        (dict(neighbor_offsets=[0, 1], neighbor_indices=[1]), "neighbor index"),
        (dict(node_tau=[0.0]), "layer stiffness"),
        (dict(volume_activity=[1]), "volume activity"),
        (dict(nodal_volume=volume | dict(el_ptr=[0, 8])), "volume array"),
        (dict(nodal_volume=volume | dict(ent_el=np.zeros(16, int))), "volume element entry"),
        (dict(nodal_volume=volume | dict(node_ent=np.arange(16)[::-1])), "another node"),
        (dict(feature_fields=[], feature_topology=None), "mutually exclusive"),
        (dict(feature_fields=[], feature_loops=[], feature_stars=[]), "feature evidence"),
    ):
        with pytest.raises(ValueError, match=reason):
            apply(request | override, params)
        assert store.generation == 0
        np.testing.assert_array_equal(out, -1)
    for option, message in (
        (dict(dt=0), "positive finite increment"),
        (dict(threads=0), "thread"),
        (dict(cap=10.0), "uncapped"),
        (dict(exposed_faces=[witness[:3]]), "witness row"),
        (dict(exposed_faces=[witness, witness]), "witness"),
        (dict(force_out=[]), "NumPy arrays"),
        (dict(force_out=out[:47]), "writable"),
        (dict(history_force_out=out[47:-1]), "overlap"),
    ):
        with pytest.raises(ValueError, match=message):
            apply(request, params | option)
        assert store.generation == 0
        np.testing.assert_array_equal(out, -1)
    apply(request, params)
    assert store.generation == 1
    np.testing.assert_array_equal(out[:48], out[48:])
    assert out[40] == 1 / 4


def _edge_search(
    native_contact: ModuleType, xyz: npt.NDArray[np.float64]
) -> tuple[dict[str, Any], dict[str, Any]]:
    face = np.arange(4, 8, dtype=np.uint64)
    topology = native_contact.FeatureTopology([face])
    empty = np.empty(0, dtype=np.int64)
    arrays = dict(
        coordinates=xyz,
        centers=[[0.5, 0.5, 0]],
        normals=[[0, 0, 1]],
        edges=[1],
        eroded=[False],
        activity=[],
        history_mask=[],
        face_offsets=[0, 4],
        vertices=face,
        ring_offsets=[0, 1],
        ring_faces=[0],
        slaves=[8, 12],
        pool_offsets=empty,
        pool_faces=empty,
        feature_fields=topology.geometry(xyz),
        feature_loops=[face],
        feature_stars=topology.stars([0]),
    )
    params = dict(
        envelope=[-1] * 3 + [1] * 3,
        old_zmin=0,
        active_min=0,
        hysteresis=0,
        dip_factor=1,
        feature_h=1,
        witness=True,
    )
    return arrays, params


def test_ambiguous_nearest_edge_preserves_loaded_pair(native_contact: ModuleType) -> None:
    """An unresolved edge tied with the support blocks release."""
    state, request, ref, du = _edge_case()
    store = native_contact.NativeHistoryStore(state, OnsetObservation)
    request["nodal_volume"]["continuation_membership"] = (([0], np.arange(8), [8], [0.125]), None)
    # Two triangles with opposing normals meet below node 8.
    loops = [[4, 5, 6, 7], [16, 17, 18], [17, 16, 19]]
    start = np.vstack((ref, [[0.25, -1, -3], [0.25, 1, -3], [1, 0, -3], [2, 0, -3]]))
    loaded = start.copy()
    loaded[:16] += du
    arrays, params = _edge_search(native_contact, loaded)
    topology = native_contact.FeatureTopology(loops)
    faces = [0, 1, 2]
    arrays.update(
        slaves=[8],
        history=store,
        edges=[1, 2, 2],
        normals=[[0, 0, 1], [0, 0, -1], [0, 0, 1]],
        eroded=[False] * 3,
        face_offsets=[0, 4, 7, 10],
        vertices=np.concatenate(loops),
        ring_offsets=[0] * 4,
        ring_faces=np.empty(0, np.int64),
        feature_loops=loops,
        feature_stars=topology.stars(faces),
    )
    request.update(
        feature_topology=topology,
        feature_indices=faces,
        neighbor_offsets=[0] * 4,
        eroded=[False] * 3,
    )

    def evaluate(i: int, xyz: npt.NDArray[np.float64], prescribed: object = None) -> dict[str, Any]:
        arrays.update(
            coordinates=xyz,
            centers=[xyz[loop].mean(axis=0) for loop in loops],
            feature_fields=topology.geometry(xyz),
        )
        direction = request | dict(search=(arrays, params, prescribed))
        delta = xyz - (start if i == 1 else loaded)
        return dict(
            native_contact.contact_step(
                state,
                [direction],
                contact_parameters(step=i, time=float(i)),
                xyz,
                np.zeros(xyz.size),
                delta,
                np.ones(len(xyz)),
                store,
            )
        )

    with pytest.raises(ValueError, match="no prescribed forward selection"):
        evaluate(1, loaded, ForwardTrackedSelection([8], request["selected"]))
    assert store.generation == 0
    # Series stiffness 4 at depth 1/16 gives force 1/4 and energy 1/128.
    assert evaluate(1, loaded)["force"].reshape(3, -1)[2, 8] == 0.25
    arrays["history_mask"] = np.arange(len(loaded)) == 8
    trial = loaded.copy()
    trial[8:16, 2] += 5
    for height in (0.0, 1 / 16):
        trial[16:, 2] = height
        with pytest.raises(native_contact.ContactFeatureGeometryUnresolved):
            evaluate(2, trial)
        assert store.generation == 1
        assert store.channel("engage.E") == {8: 1 / 128}
    # The unambiguous quad is now strictly closer. The pair can open.
    trial[16:, 2] = -1 / 16
    result = evaluate(2, trial)
    np.testing.assert_array_equal(result["force"], 0)
    assert result["n_active"] == 0 and store.generation == 2
    assert store.channel("engage.E") == {8: 0.0}


def _select_edge(native_contact: ModuleType, xyz: npt.NDArray[np.float64], store: object) -> object:
    """Track node 12 and find the same projection from below for node 8."""
    arrays, params = _edge_search(native_contact, xyz)
    arrays["history"] = store
    face = arrays["vertices"]
    stats = cg._CP_STATS.copy()
    tracked = native_contact.forward_selection(arrays, params, None, stats)
    assert tracked.fallback_nodes == [8] and tracked.get(8) is None
    selected = native_contact.forward_selection(arrays, params, tracked, stats)
    assert selected.fallback_nodes == []
    assert selected.witness()[8][-1] and not selected.witness()[12][-1]
    for node, gap in ((8, -1 / 16), (12, 15 / 16)):
        index, d2, ids, weights, normal, signed, dip, xi, reset = selected[node]
        assert (index, d2, signed, dip, reset) == (0, gap**2, gap, 0, False)
        np.testing.assert_array_equal(weights @ xyz[ids], [0.25, 0, 0])
        np.testing.assert_array_equal(normal, [0, 0, 1])
        np.testing.assert_array_equal(xi, [-0.5, -1])
    # Relabeling changes the connectivity, preserving interpolation.
    compact = selected.remap({v: i for i, v in enumerate([4, 5, 6, 7, 8, 12])}, {0: 7})
    assert sorted(compact.keys()) == [4, 5]
    for _, row in compact.items():
        assert row[0] == 7 and row[2] == [0, 1, 2, 3]
        np.testing.assert_array_equal(row[3], [0.75, 0.25, 0, 0])
    # Extend the square by its front wall. Node 8 now lies on this wall,
    # so the lid edge is no longer closest. Node 12 still projects to it.
    corner = native_contact.FeatureTopology([face, [0, 1, 5, 4]])
    fields = corner.geometry(xyz)[:1]
    weights = selected[8][3]
    assert not corner.eligible(xyz, 0, weights, xyz[8], 1 / 256, stats)
    assert corner.eligible(xyz, 0, weights, xyz[12], 225 / 256, stats)
    # A 3-4-5 offset from the edge uses the full signed distance.
    assert native_contact.classify_feature(fields[0], weights, [0, -3, 4], 25, 4, 3) == (5, 0, True)
    arrays.pop("history")
    arrays.update(
        feature_fields=fields,
        feature_stars=corner.stars([0]),
        tracker=np.zeros(16, dtype=int),
        xieta=np.zeros((16, 2)),
    )
    blocked = native_contact.forward_selection(arrays, params, None, stats)
    assert blocked.fallback_nodes == [8] and blocked[8][-1]
    retry = native_contact.forward_selection(arrays, params, blocked, stats)
    assert retry[8][0] == -1 and retry[8][-1] and retry[12][0] == 0
    return selected


def test_native_damping_work_at_release(native_contact: ModuleType) -> None:
    """Compare explicit increments and original endpoints at release."""
    state, request, ref, _ = _edge_case()
    shares = request["entries"]
    state.prev_coords[0] = ref
    previous = np.zeros(48)
    state.prev_damp_force[0] = previous

    def close(force: float, travel: float, *, supplied: bool = False) -> tuple[float, ...]:
        # Equal and opposite previous forces. Only node 0 moves, and
        # there are no surviving pairs, so the final force vanishes.
        previous[0], previous[1] = -force, force
        delta = np.zeros_like(ref)
        delta[0, 0] = travel
        prep = dict(
            reference=ref,
            displacement=delta.T.flatten(),
            coordinates=ref + delta,
            increment=delta if supplied else None,
            bullet_vertices=list(range(8, 16)),
            bounds=None,
            endpoint=True,
            book_damping=True,
            min_work=0,
            injection_energy=0,
            injection_events=0,
            threshold=0.0,
            cells=None,
            plate_shares=shares,
            bullet_shares=shares,
        )
        params = contact_parameters(preparation=prep)
        out = native_contact.contact_step(
            state, [], params, ref + delta, np.zeros(48), delta, np.ones(16), None
        )
        return tuple(out["endpoint"])

    for supplied in (True, False):
        work, scale, minimum, events, injected = close(-2.0, 0.25, supplied=supplied)
        assert (work, minimum, events, injected) == (-0.25, -0.25, 1, 0.25)
        assert 0.25 <= scale <= 0.25 + 1e-15
    # Round once, ties to even. Halving the force first can lose the
    # entire product or choose the wrong last bit.
    tiny = 2.0**-1074
    assert close(3 * tiny, 1.0)[0] == 2 * tiny
    assert close(tiny, 2.0**80)[0] == 2.0**-995
    assert close(1.0 + 2.0**-52, 1.5)[0] == 0.75 + 2.0**-52
    with pytest.raises(OverflowError, match="endpoint work"):
        close(2.0**1023, 4.0)


def test_carried_cell_records_validate_before_writing(native_contact: ModuleType) -> None:
    coords = np.stack([gmsh_hex_vertices()] * 2)
    cells = dict(
        X=coords,
        reference_coefficients=np.ones((2, 27)) / 8,
        scale=np.ones(2),
        max_depth=3,
        min_ratio=1e-8,
        reference_reserve=None,
    )
    records = np.full((4, 2), -1.0)
    at = np.zeros_like(coords)
    history = dict(
        rows=np.arange(2, dtype=np.int64),
        at=at,
        radius=records[0],
        record_threshold=records[1],
        record_minimum=records[2],
        cap=records[3],
    )
    for key, value, reason in (
        ("X", coords[:, :5], "coordinates"),
        ("scale", np.ones(1), "reference shape"),
        ("min_ratio", np.nan, "policy"),
        ("reference_reserve", [0.0], "reserve"),
        ("reference_reserve", [0.0, -1.0], "reserve"),
    ):
        bad = cells | {key: value}
        with pytest.raises(ValueError, match=reason):
            native_contact.cell_validity(**bad)
        with pytest.raises(ValueError, match=reason):
            native_contact.cell_validity_carried(**bad, **history)
    for field, replacement, error in (
        ("rows", np.zeros(2, dtype=np.int64), "increasing"),
        ("cap", np.ones(1), "records"),
        ("cap", np.ndarray(2, float, bytearray(17), offset=1), "aligned"),
        ("radius", records[1], "alias"),
        ("at", coords, "alias inputs"),
    ):
        with pytest.raises(ValueError, match=error):
            native_contact.cell_validity_carried(**cells, **(history | {field: replacement}))
    np.testing.assert_array_equal(at, 0.0)
    np.testing.assert_array_equal(records, -1.0)
    for observed, expected in zip(
        native_contact.cell_validity_carried(**cells, **history),
        native_contact.cell_validity(**cells),
        strict=True,
    ):
        np.testing.assert_array_equal(observed, expected)


def test_forward_topology_owns_numbering(native_contact: ModuleType) -> None:
    face = np.arange(4, 8, dtype=np.uint64)
    tables = dict(
        vertices=16,
        face_offsets=[0, 4],
        face_vertices=face,
        ring_offsets=[0, 1],
        ring_faces=[0],
        slaves=[8],
    )
    for key, bad, reason in (
        ("slaves", [False], "integers"),
        ("slaves", np.array([2**63], np.uint64), "exceeds"),
        ("face_offsets", [[0, 4]], "offsets"),
        ("ring_faces", [1], "index out of range"),
        ("slaves", [16], "slave out of range"),
        ("neighbors", ([0, 2, 1], [0]), "CSR"),
    ):
        with pytest.raises(ValueError, match=reason):
            native_contact.ForwardTopology(**(tables | {key: bad}))
    topology = native_contact.ForwardTopology(**tables)
    face[:] = 0
    assert topology.faces == 1 and not topology.has_owner
    assert topology.certificate_cache["entries"] == 0
    _, _, ref, du = _edge_case()
    arrays, params = _edge_search(native_contact, ref + du)
    arrays.update(tracker=np.full(16, -1), xieta=np.zeros((16, 2)))
    for override, error in (
        (dict(slaves=[-1]), "slave out of range"),
        (dict(normals=[0, 0, 1]), "field layout"),
        (dict(feature_fields=np.ones((1, 3, 16))), "feature layout"),
        (dict(pool_offsets=[0, 2] + [1] * 15, pool_faces=[0]), "unordered"),
    ):
        with pytest.raises(ValueError, match=error):
            native_contact.forward_selection(
                arrays | override,
                params,
                None,
                cg._CP_STATS.copy(),
            )
    arrays["topology"] = topology
    arrays["vertices"] = face
    result = native_contact.forward_selection(arrays, params, None, cg._CP_STATS.copy())
    selected = native_contact.forward_selection(arrays, params, result, cg._CP_STATS.copy())
    np.testing.assert_array_equal(selected[8][2], [4, 5, 6, 7])
    np.testing.assert_array_equal(selected[8][3], [0.75, 0.25, 0.0, 0.0])
