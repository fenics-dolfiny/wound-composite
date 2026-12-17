"""MPI owner routes and transactional contact inputs on a private rank."""

from types import ModuleType
from typing import Any

import numpy as np
import pytest
from _contact_fixture import contact_parameters
from _mesh_fixture import HEX_FACES, gmsh_hex_vertices
from mpi4py import MPI

from imppy.contact.distributed.entries import EntryFace, SlaveEntries
from imppy.contact.distributed.native import slave_entry_arrays
from imppy.contact.distributed.volume import Incident, NodeVolume, ReferenceCell, VolumeTable
from imppy.contact.state import ContactState, OnsetObservation

SELF = MPI.COMM_SELF.py2f()


def hex_contact_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    """One slave corner above the centre of the lower cube's top face."""
    cube = gmsh_hex_vertices()
    ref = np.vstack((cube, cube + np.array([0.5, 0.5, 1.125])))
    lower, upper = np.arange(8), np.arange(8, 16)
    faces = [(i, f, lower, (), i, 1.0) for i, f in enumerate(HEX_FACES)]
    block = (1, 1, 1, 0, 0, 0)
    domain = dict(
        cell_ids=[0],
        element_rows=[0],
        nvert=[8],
        vertices=lower,
        refs=[0.125],
        live=[1],
        faces=faces,
        selected=[0, 1, 0, 0, 0, 0],
        face_cells=[0] * 6,
    )
    cell = ReferenceCell(1, 0, tuple(upper), tuple(ref[8:]), 1, block, 0.125)
    volume = NodeVolume(8, (Incident(cell, block),), 1, 0.25, 0, 1, 0)
    loop = (8, 11, 10, 9)
    support = EntryFace(loop, (0,) * 4, tuple(ref[list(loop)]))
    entries = SlaveEntries({8: [(0.25, (0, 0, -1))]}, {8: [support]})
    data: dict[str, Any] = dict(
        mesh_nodes=np.arange(16),
        mesh_hosts=[0] * 16,
        owned=[True] * 16,
        reference=ref,
        plate_rows=lower,
        bullet_rows=upper,
        generation=1,
        material_cells=[0, 1],
        material_live=[1, 1],
        nodal_domain=domain,
        nodal_volume=VolumeTable({8: volume}).native_inputs(),
        faces=[(*faces[1], [], (0, 1, *block, 1))],
        feature_nodes=lower,
        feature_reference=cube,
        feature_hosts=[0] * 8,
        feature_loops=HEX_FACES,
        feature_faces=np.arange(6),
        feature_face_hosts=[0] * 6,
        slave_nodes=[8],
        slave_hosts=[0],
        slave_reference=ref[8:9],
        slave_areas=[0.25],
        **slave_entry_arrays(entries, upper[:1]),
    )
    policy = dict(
        h_min=1,
        active_min=0.01,
        hysteresis=0,
        quad_epsilon=1e-10,
        query_batch=2,
        peer_window=1,
        mutable_surface=True,
        feature_h=1,
        reverse=False,
        topk=4,
    )
    return data, policy


def test_mpi_runtime_selection(native_contact: ModuleType) -> None:
    """Check the loaded runtime and collective controls."""
    runtime = native_contact.mpi_runtime_selection()
    assert runtime["library_version"] == MPI.Get_library_version()
    # MPI_T metadata and individual vendor controls are optional.
    for key, value in runtime["coll_variables"].items():
        assert (
            key in {"coll", "coll_tuned_use_dynamic_rules"}
            or key.startswith(("coll_tuned_alltoall", "coll_libnbc_"))
            or (key.startswith("coll_") and key.endswith("_priority"))
        )
        assert isinstance(value, (str, int, float))


def test_owner_exchange(native_contact: ModuleType) -> None:
    """Duplicate requests scatter in order and sum into owner rows."""
    big = 2**63 - 1
    numbers = np.array([big, 3, 5], dtype=np.uint64)
    exchange = native_contact.NativeOwnerExchange(SELF, numbers, [1, 0, 1])
    assert exchange.route == {}
    exchange.build([5, big, 5], [0, 0, 0])
    route = exchange.route
    np.testing.assert_array_equal(route["local_rows"], [2, 0, 2])
    np.testing.assert_array_equal(route["owner_nodes"], [5, big, 5])
    route["local_rows"][:] = -1

    # Both a byte-strided field and a reversed view must survive packing.
    field = np.ndarray((3, 2), dtype=float, buffer=bytearray(54), strides=(18, 9))
    field[:] = [[1, 2], [np.nan, np.nan], [3, 4]]
    field.flags.writeable = False
    extra = np.arange(3.0)[::-1, None]
    fetched = exchange.fetch([field, extra])
    expected = [[3, 4, 0], [1, 2, 2], [3, 4, 0]]
    np.testing.assert_array_equal(fetched, expected)
    allocations = exchange.counters["buffer_allocations"]
    extra += 1
    updated = exchange.fetch([field, extra])
    assert exchange.counters["buffer_allocations"] == allocations
    np.testing.assert_array_equal(updated[:, 2], [1, 3, 1])
    np.testing.assert_array_equal(fetched, expected)
    rows, values = exchange.assemble(fetched[:, ::-1])
    np.testing.assert_array_equal(rows, [0, 2])
    np.testing.assert_array_equal(values, [[2, 2, 1], [0, 8, 6]])
    assert exchange.counters["received_bytes"] == 0
    assert exchange.counters["Alltoallv"] == 4


def test_compose_routes(native_contact: ModuleType) -> None:
    """Joining disjoint fetches reuses the route without traffic."""
    left = native_contact.NativeOwnerExchange(SELF, [11, 8, 9], [True] * 3)
    left.build([11, 8], [0, 0])
    right = left.fork()
    right.build([9], [0])
    target = left.fork()
    nodes, hosts = [8, 9, 11], [0] * 3
    before = target.counters["Alltoallv"]
    target.compose(nodes, hosts, [left, right])
    target.compose(nodes, hosts, [left, right])
    assert target.counters["Alltoallv"] == before
    assert target.counters["plan_builds"] == target.counters["plan_reuses"] == 1
    with pytest.raises(ValueError, match="differs from established"):
        target.compose(nodes[::-1], hosts, [left, right])
    with pytest.raises(ValueError, match="disjoint"):
        target.compose([9, 9], [0, 0], [right, right])
    with pytest.raises(RuntimeError, match="exchange is already active"):
        target.compose(nodes, hosts, [target])
    other = MPI.COMM_SELF.Dup()
    try:
        foreign = native_contact.NativeOwnerExchange(other.py2f(), [9], [True])
        with pytest.raises(ValueError, match="communicators disagree"):
            target.compose([9], [0], [foreign])
    finally:
        other.Free()
    np.testing.assert_array_equal(left.route["nodes"], [11, 8])
    rows, values = target.assemble(np.array(nodes)[:, None])
    np.testing.assert_array_equal(rows, [0, 1, 2])
    np.testing.assert_array_equal(values[:, 0], [11, 8, 9])


def test_rejected_exchange_preserves_route(native_contact: ModuleType) -> None:
    with pytest.raises(RuntimeError, match="duplicate contact local identity"):
        native_contact.NativeOwnerExchange(SELF, [1, 1], [1, 0])
    with pytest.raises(RuntimeError, match="ownership layout"):
        native_contact.NativeOwnerExchange(SELF, [1, 2], [1])
    exchange = native_contact.NativeOwnerExchange(SELF, [1, 2], [1, 0])
    exchange.build([1], [0])
    for nodes, hosts, reason in (
        ([1.5], [0], "one-dimensional integer"),
        (np.array([2**63], np.uint64), [0], "exceeds signed int64"),
        ([1], [1], "invalid contact physical owner"),
        ([2], [0], "non-owner"),
    ):
        with pytest.raises(RuntimeError, match=f"rank 0: .*{reason}"):
            exchange.build(nodes, hosts)
    with pytest.raises(RuntimeError, match="two-dimensional"):
        exchange.assemble(np.ones(1))
    with pytest.raises(RuntimeError, match="two-dimensional"):
        exchange.fetch([np.ones(2)])
    assert exchange.counters["plan_builds"] == 1
    np.testing.assert_array_equal(exchange.fetch([[[42], [9]]]), [[42]])


def test_controller_ownership(native_contact: ModuleType) -> None:
    """Distinguish malformed integer data from valid but wrong owners."""
    data, policy = hex_contact_inputs()
    for change, reason in (
        (dict(mesh_nodes=np.arange(16.0)), "one-dimensional integer"),
        (dict(mesh_nodes=np.array([2**63], np.uint64)), "not representable"),
        (dict(owned=[-1] * 16), "not representable"),
        (dict(mesh_hosts=[0] * 15), "input layout"),
        (dict(mesh_hosts=[1] * 16), "mesh ownership"),
        (dict(slave_support_hosts=[1] * 4), "slave face ownership"),
        (dict(slave_support_nodes=[8, 8, 10, 11]), "duplicate or unordered"),
        (dict(slave_loop_vertices=[8, 11, 12, 9]), "no field owner"),
        (dict(slave_support_reference=np.full((4, 3), np.nan)), "nonfinite contact slave"),
        (dict(material_cells=[0, 0]), "invalid owned material presence"),
        (dict(material_live=[1]), "presence layout"),
        (dict(material_live=[0, 1]), "presence disagrees"),
        (dict(feature_hosts=[0]), "feature halo input layout"),
        (dict(feature_owner_of=[0]), "feature owner halo"),
        (dict(feature_face_hosts=[0] * 5), "physical feature custody"),
        (
            dict(feature_loops=[*HEX_FACES[:-1], HEX_FACES[0][::-1]]),
            "duplicate shared-feature face",
        ),
        (dict(feature_loops=[HEX_FACES[0], (4, 6, 5, 7), *HEX_FACES[2:]]), "cyclic permutation"),
        (dict(faces=data["faces"] * 2), "canonical face order"),
    ):
        with pytest.raises(RuntimeError, match=f"rank 0: .*{reason}"):
            native_contact.NativeDistributedContact(SELF, data | change, policy)
    with pytest.raises(RuntimeError, match="reply_threads >= 2"):
        native_contact.NativeDistributedContact(SELF, data, policy | dict(lend_bytes=1))
    with pytest.raises(RuntimeError, match="invalid contact feature radius"):
        native_contact.NativeDistributedContact(SELF, data, policy | dict(feature_h=0))


def test_contact_reference_cells(native_contact: ModuleType) -> None:
    """Reject inconsistent master cells and slave volume incidence."""
    data, policy = hex_contact_inputs()
    for group, change, reason in (
        ("nodal_domain", dict(selected=[1]), "physical-domain tables"),
        ("nodal_domain", dict(face_cells=[1] * 6), "physical boundary owner"),
        ("nodal_domain", dict(vertices=np.arange(1, 9)), "outside its owner cell"),
        ("nodal_domain", dict(vertices=np.arange(16, 24)), "no local geometric support"),
        ("nodal_domain", dict(refs=[0]), "owned material cell"),
        ("nodal_volume", dict(cell_ids=[1.0]), "IDs must be integer vectors"),
        ("nodal_volume", dict(cell_ids=np.array([2**63], np.uint64)), "ID exceeds int64"),
        ("nodal_volume", dict(cell_dbar=np.ones((1, 5))), "real array shape"),
        ("nodal_volume", dict(node_K=[1.0, 2.0]), "volume array shapes"),
        ("nodal_volume", dict(node_ptr=[0, 2]), "identities or CSR"),
        ("nodal_volume", dict(node_A=[-0.25]), "carried nodal scale"),
        ("nodal_volume", dict(cell_vertices=[8] * 8), "cell corners"),
        ("nodal_volume", dict(cell_volume=[0]), "reference cell"),
        ("nodal_volume", dict(nodes=[1]), "does not contain its slave"),
        ("nodal_volume", dict(node_cells=[1]), "nodal incidence"),
        ("nodal_volume", dict(node_D=np.zeros((1, 6))), "active incidence sum"),
    ):
        with pytest.raises(RuntimeError, match=reason):
            native_contact.NativeDistributedContact(
                SELF, data | {group: data[group] | change}, policy
            )


def test_warped_owner_certificates(native_contact: ModuleType) -> None:
    """Distinguish a fold from a positive cell with a low Jacobian."""
    data, policy = hex_contact_inputs()
    controller = native_contact.NativeDistributedContact(SELF, data, policy)
    state = native_contact.NativeHistoryStore(ContactState(kin_planes=[None]), OnsetObservation)
    u, v, t = gmsh_hex_vertices().T
    displacement = np.zeros_like(data["reference"])
    # The normalized Jacobian is (31+2t)(u-v)^2/32 plus
    # (1+2t)(((u+v)/2-h)^2 + lift)/8. At u=v=h and t=0 its
    # value is lift/8. The depth-three grid includes 1/4 but misses
    # 5/16. Moving the minimum off that grid can hide a fold, or
    # leave positivity proved without a sample below the 1e-3 floor.
    cases = (
        # h, lift, floating verdict, final (inverted, unknown, low)
        (1 / 4, 1 / 8, 1, [0, 0, 0]),
        (1 / 4, 1 / 128, 0, [0, 0, 1]),
        (1 / 4, -1 / 1024, -1, [1, 0, 0]),
        (5 / 16, 1 / 64, 0, [0, 0, 0]),
        (5 / 16, 1 / 128, 0, [0, 0, 0]),
        (5 / 16, -1 / 1024, 0, [0, 1, 0]),
    )
    for step, (h, lift, floating, expected) in enumerate(cases):
        height = ((u - h) * (v - h) + lift) / 8
        cell = np.column_stack((u + t * (u - v), v - t * (u - v), u * v + t * height))
        assert native_contact.hex_validity(cell[None], [0.125])[0][0] == floating
        displacement[:8] = cell - data["reference"][:8]
        result = controller.evaluate(
            state,
            contact_parameters(step=step),
            displacement,
            np.zeros_like(displacement),
            np.ones_like(displacement),
        )
        assert result["owner_evidence"][2][:3] == expected
        inverted, unknown, low = expected
        assert result["validity"] == [0, low, 0, 0, inverted, unknown]


def test_owner_feature_activity(native_contact: ModuleType) -> None:
    """Dropping below the activity floor invalidates retained topology."""
    data, policy = hex_contact_inputs()
    data["feature_loops"] = [loop[::-1] for loop in HEX_FACES]
    controller = native_contact.NativeDistributedContact(SELF, data, policy)
    state = native_contact.NativeHistoryStore(ContactState(kin_planes=[None]), OnsetObservation)
    u = np.zeros_like(data["reference"])
    caches: list[dict[str, Any]] = []
    for step, value in enumerate((1.0, policy["active_min"] / 2, 1.0)):
        params = contact_parameters(step=step)
        if step == 1:
            # A zero changes physical membership and requires a rebuild.
            with pytest.raises(RuntimeError, match="crossed a material generation"):
                controller.evaluate(state, params, u, u, np.ones_like(u), np.array([0.0, 1.0]))
            assert controller.reverse_cache_debug() == caches[0]
            assert state.generation == 1
        controller.evaluate(state, params, u, u, np.ones_like(u), np.array([value, 1.0]))
        caches.append(controller.reverse_cache_debug())
    assert len({c["owner_generation"] for c in caches}) == 3
    before, masked, restored = (c["owner_faces"][0] for c in caches)
    assert before == restored
    assert before[:6] == masked[:6]
    # The four adjoining side faces remain physical support. Only the
    # selected top face crosses the contact activity floor.
    top = list(HEX_FACES[1][::-1])
    assert top in before[6]
    assert masked[6] == [loop for loop in before[6] if loop != top]


def test_material_removal_requires_a_matching_endpoint(native_contact: ModuleType) -> None:
    data, policy = hex_contact_inputs()
    controller = native_contact.NativeDistributedContact(SELF, data, policy)
    state = native_contact.NativeHistoryStore(ContactState(kin_planes=[None]), OnsetObservation)
    u = np.zeros_like(data["reference"])
    mass = np.ones_like(u)
    controller.evaluate(state, contact_parameters(), u, u, mass)
    removal = contact_parameters(step=2, removal_event=True)
    for displacement, activity, reason in (
        (u, [1.0], "lacks owned activity"),
        (u, [1.0, 0.0], "stale owned activity"),
        (u + 1.0, [1.0, 1.0], "same completed endpoint"),
    ):
        with pytest.raises(RuntimeError, match=reason):
            controller.evaluate(state, removal, displacement, u, mass, np.array(activity))
    with pytest.raises(ValueError, match="lacks an actual positive-material removal"):
        controller.evaluate(state, removal, u, u, mass, np.ones(2))
    assert state.generation == controller.metrics["calls"] == 1


def test_controller_updates(native_contact: ModuleType) -> None:
    """Invalid replacement groups cannot change committed numbering."""
    data, policy = hex_contact_inputs()
    controller = native_contact.NativeDistributedContact(SELF, data, policy)
    state = native_contact.NativeHistoryStore(ContactState(kin_planes=[None]), OnsetObservation)
    u = np.zeros_like(data["reference"])
    with pytest.raises(RuntimeError, match="completed left endpoint"):
        controller.joint_removal_endpoint(u)
    initial = controller.evaluate(state, contact_parameters(), u, u, np.ones_like(u))
    view = controller.view_records()
    np.testing.assert_array_equal(initial["nodes"], [8, 9, 10, 11])
    np.testing.assert_array_equal(view["nodes"], initial["nodes"])
    assert view["metadata"] == initial["metadata"]
    cache = controller.reverse_cache_debug()
    assert cache["owner_faces"][0][1] == list(HEX_FACES[1])
    replacement = (data, policy | dict(peer_window=2), view)
    with pytest.raises(RuntimeError, match="peer-window changes"):
        controller.evaluate(
            state, contact_parameters(reconfigure=replacement), u, u, np.ones_like(u)
        )
    for change, reason in (
        (dict(slave_entry_offsets=[0, 2]), "invalid contact slave entry table"),
        (dict(slave_entry_faces=[1]), "no current face support"),
    ):
        invalid = data | change
        with pytest.raises(RuntimeError, match=reason):
            native_contact.NativeDistributedContact(SELF, invalid, policy)
        update = (invalid, policy, view, ["entries"])
        with pytest.raises(RuntimeError, match=reason):
            controller.evaluate(state, contact_parameters(update=update), u, u, np.ones_like(u))
    for change, reason in (
        (dict(slave_entry_offsets=[0, 1, 1]), "entry table and slaves disagree"),
        (dict(slave_support_reference=data["slave_support_reference"] + 1), "canonical vertex"),
    ):
        update = (data | change, policy, view, ["entries"])
        with pytest.raises(RuntimeError, match=reason):
            controller.evaluate(state, contact_parameters(update=update), u, u, np.ones_like(u))
    for group, reason in (("bad", "unknown contact controller"), ("entries", "input groups")):
        update = ({}, policy, view, [group])
        with pytest.raises(RuntimeError, match=reason):
            controller.evaluate(state, contact_parameters(update=update), u, u, np.ones_like(u))
    with pytest.raises(RuntimeError, match="n-by-3"):
        controller.joint_removal_endpoint(u.T)
    with pytest.raises(RuntimeError, match="finite endpoint"):
        controller.joint_removal_endpoint(np.full_like(u, np.nan))
    assert controller.reverse_cache_debug() == cache
    assert controller.view_records()["view_generation"] == initial["view_generation"]
    assert state.generation == controller.metrics["calls"] == 1


def test_damping_outlives_slave_loop(native_contact: ModuleType) -> None:
    """Keep retired support until the final damping force clears."""
    data, policy = hex_contact_inputs()
    controller = native_contact.NativeDistributedContact(SELF, data, policy)
    state = native_contact.NativeHistoryStore(ContactState(kin_planes=[None]), OnsetObservation)
    u = np.zeros_like(data["reference"])
    fields = (u, u, np.ones_like(u))
    controller.evaluate(state, contact_parameters(), *fields)
    view = controller.view_records()
    empty = slave_entry_arrays(SlaveEntries({8: []}), np.array([8]))
    params = contact_parameters(step=2, update=(empty, policy, view, ["entries"]))
    state.update_channels({"prev_damp_force": np.zeros(9)})
    with pytest.raises(RuntimeError, match="damper support layout"):
        controller.evaluate(state, params, *fields)
    assert controller.view_records()["view_generation"] == view["view_generation"]
    damping = np.zeros((3, len(view["nodes"])))
    damping[1, view["nodes"] != 8] = 1.0
    state.update_channels({"prev_damp_force": damping.ravel()})
    kept = controller.evaluate(state, params, *fields)
    np.testing.assert_array_equal(kept["nodes"], [8, 9, 10, 11])
    assert state.channel("prev_damp_force") is None
    released = controller.evaluate(state, contact_parameters(step=3), *fields)
    np.testing.assert_array_equal(released["nodes"], [8])


def test_closure_requires_fixed_endpoints(native_contact: ModuleType) -> None:
    """Reject ambiguous maps and incomplete evidence before handoff."""
    x = gmsh_hex_vertices()
    before = np.repeat([0, 1], 4)
    history = ContactState(
        kin_planes=[None], last_master_face=[before], last_master_xieta=[np.zeros((8, 2))]
    )
    state = native_contact.NativeHistoryStore(history, OnsetObservation)
    options: dict[str, Any] = dict(
        face_map=[1, 0],
        removed=[],
        displacement=np.zeros_like(x),
        step=2,
        role=True,
        forward=True,
        reverse=False,
        population=[],
        defer_body=True,
        current_coordinates=x,
        previous_coordinates=x.copy(),
    )
    for change, reason in (
        (dict(face_map=[0, 0]), "injective"),
        (dict(deleted_slaves=[0]), "departed contact slave"),
        (dict(displacement=x * np.nan), "nonfinite contact closure"),
        (dict(displacement=x), "zero completed displacement"),
        (dict(previous_coordinates=None), "both original endpoints"),
        (dict(previous_coordinates=x[::-1]), "aligned contiguous"),
        (dict(previous_coordinates=x * np.nan), "nonfinite original closure"),
        (dict(previous_coordinates=np.nextafter(x, 2.0)), "identical original endpoints"),
        (
            dict(
                displacement=np.zeros((4, 3)), current_coordinates=x[:4], previous_coordinates=x[:4]
            ),
            "tracker layout differs",
        ),
    ):
        with pytest.raises(ValueError, match=reason):
            native_contact.close_contact_topology(state, **(options | change))
        assert state.generation == 0
        np.testing.assert_array_equal(state.channel("last_master_face"), before)
    result = native_contact.close_contact_topology(state, **options)
    assert state.generation == 1
    assert result["pairs_closed"] == 0
    np.testing.assert_array_equal(state.channel("last_master_face"), 1 - before)


def test_exposed_boundary_retry(native_contact: ModuleType) -> None:
    """A geometry retry must use the exact displacement and activity."""
    data, policy = hex_contact_inputs()
    controller = native_contact.NativeDistributedContact(SELF, data, policy)
    state = native_contact.NativeHistoryStore(ContactState(kin_planes=[None]), OnsetObservation)
    # Native matrix views must normalize both byte strides and alignment.
    u = np.ndarray((16, 3), dtype=float, buffer=bytearray(16 * 25), strides=(25, 8))
    u.fill(0)
    u[8:, 0] = 0.125
    mass = np.ndarray(u.shape, dtype=float, buffer=bytearray(u.nbytes + 1), offset=1)
    mass.fill(1)
    activity = np.array([1.0, 0.5])
    saved = np.array([1.0, 0.0, 0.5])[::2]
    base = contact_parameters(
        exposed_faces=[], exposed_displacement=u.copy(), exposed_activity=saved
    )
    for change, reason in (
        (dict(exposed_displacement=u.T), "displacement snapshot"),
        (dict(exposed_displacement=np.zeros_like(u)), "stale master endpoint"),
        (dict(exposed_activity=None), "material snapshot differs"),
        (dict(exposed_activity=activity[:1]), "material snapshot has"),
        (dict(exposed_activity=activity[::-1]), "stale material endpoint"),
        (dict(exposed_faces=[(8, 1, (0.5, 0.5, 1.125), 1.0)]), "stale slave endpoint"),
        (dict(h=0.5), "nodal distributed contact lacks"),
        (dict(dt=0), "execution parameters"),
    ):
        with pytest.raises(RuntimeError, match=reason):
            controller.evaluate(state, base | change, u, u, mass, activity)
    with pytest.raises(RuntimeError, match="contiguous vector"):
        controller.evaluate(state, base, u, u, mass, saved)
    assert state.generation == controller.metrics["calls"] == 0
    assert controller.view_records()["view_generation"] == 0
    result = controller.evaluate(state, base, u, u, mass, activity)
    assert state.generation == controller.metrics["calls"] == 1
    assert not result["mesh_coordinates"].flags.writeable
    np.testing.assert_array_equal(result["mesh_coordinates"], data["reference"] + u)
