"""Contact continuity, state ownership and diagnostic serialization."""

import copy
import json
import math
import operator
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from _mesh_fixture import configuration

from imppy.constitutive.energy import EnergyTransfers
from imppy.contact import law, record, state
from imppy.contact.accounting import ContactAccounting
from imppy.contact.distributed import volume
from imppy.contact.distributed.volume import VolumeTable
from imppy.contact.kernels import ContactKernels, python_kernels
from imppy.contact.state import HistoryCell, HistoryMap
from imppy.contact.tangent import _ChartNorms
from imppy.fem.fields import ArrayVector
from imppy.tools.contact_capture import NativeObject, freeze, thaw


def test_event_trace_reconciles_contact_work(capsys: pytest.CaptureFixture[str]) -> None:
    account = ContactAccounting()
    transfers = EnergyTransfers()
    diag = dict(weight_remark=-0.5, area_remark=1.5, onset_weight=0.25, n_active=3.0)
    line = account.event_line(diag, phase="accepted", step=200, time=0.25)
    assert line.startswith("# CONTACT_EVENT ")
    row = json.loads(line.removeprefix("# CONTACT_EVENT "))
    assert row["step"] == 200 and row["AE_pair_delta"] == -1.75
    # Power is only an observation. Irreversible sliding uses completed
    # work and must exclude discarded tangential spring storage.
    account.book_step(
        dict(
            **diag,
            fric_power=100.0,
            fric_dD_sum=2.0,
            fric_smags=[0.1, 0.3],
            released_Et=0.375,
            opposite_diagnostic={"deep": 1, "validity": {"folded": 2}},
        ),
        cfg=configuration(debug={"fric_debug": True}),
        energy_transfers=transfers,
        dt=0.05,
        step=200,
        time=0.25,
        initial_energy=1.0,
        h_contact=1.0,
        master_faces=1,
        n_deleted=0,
    )
    assert transfers.artif == row["AE_pair_delta"] + 0.375
    assert transfers.fric == account.fric_dbg["dD_cum"] == 2.0
    assert account.fric_dbg["resid_abs_max"] == 0.0
    assert account.opp_diag_cum["validity"]["folded"] == 2
    assert account.opp_diag_cum["deep"] == 1
    assert "p50/p95/p99" in capsys.readouterr().out


def test_work_ratio_near_zero() -> None:
    tiny = math.ulp(0.0)
    account = ContactAccounting()
    for i, (gross, initial, ratio) in enumerate(
        [(0.0, 0.0, 0.0), (tiny, 2 * tiny, 5e5), (tiny, 0.0, math.inf), (math.nan, 1.0, math.inf)]
    ):
        account.book_gross({"area_gross": gross}, step=i, time=0.5 * i, initial_energy=initial)
        assert account.channel_ratio_max["area"] == ratio
    assert account.channel_ratio_arg["area"] == (2, 1.0)


def test_normal_episode_birth_and_expiry() -> None:
    st, totals = state.ContactState(kin_planes=[None]).engage, state.ContactStepAccum()
    with pytest.raises(ValueError, match="nodal law"):
        state.engage_update({}, 0, 0.5, 2, 0, 0.0, acc=totals, grace_time=0.0)
    update = partial(state.engage_update, st, 0, 0.5, 2, acc=totals, grace_time=0.0)
    birth = partial(update, 0, 0.0, swept=0.25, nodal=lambda: 4.0)
    for bad in (
        dict(offset=False),
        dict(swept=math.nan),
        dict(nodal=None),
        dict(nodal=lambda: 0.0),
    ):
        with pytest.raises(ValueError):
            birth(**bad)
        assert not any(st.values())
    assert birth() == st["g0"][0] == 0.25
    # K = 4, z = 1/4. Expiry at removal discharges K z²/2 once.
    restart = partial(update, 3, 1.0, swept=0.0, nodal=lambda: 8.0, removal_event=True)
    st["E"][0] = math.nan
    with pytest.raises(ValueError, match="invalid removed normal storage"):
        restart()
    assert totals.released_E == totals.deletion_E == 0.0
    st["E"][0] = 0.125
    assert restart() == 0.0 and st["Kn"][0] == 8.0
    assert totals.released_E == totals.deletion_E == 0.125
    assert (
        state.engage_update(st, 0, 0.75, 2, 4, 1.5, acc=totals, grace_time=0.0, swept=0.25) == 0.25
    )
    st["E"][0] = 0.25
    for step in (7, 8):
        state.engage_prune(st, step, 2.0, acc=totals, grace_time=0.0)
        assert not any(st.values())
        assert totals.released_E == 0.375 and totals.deletion_E == 0.125


def test_removal_keeps_the_smallest_passive_offset() -> None:
    for old in (0.25, 2.0**-53, 0.3):
        st = state.ContactState(kin_planes=[None]).engage
        update = partial(state.engage_update, st, 0, acc=state.ContactStepAccum(), grace_time=0.0)
        update(old, 0, 0, 0.0, swept=old, nodal=lambda: 4.0)
        # 1 - 0.3 rounds down. Suppress the one-ulp correction to verify
        # that the final compression check rejects the extra loading.
        if old == 0.3:
            with patch.object(state, "math", wraps=math) as arithmetic:
                arithmetic.nextafter.side_effect = lambda value, target: value
                with pytest.raises(ValueError, match="compression bound"):
                    update(1.0, 1, 1, 1.0, swept=0.0, removal_event=True)
            assert st["g"][0] == old and st["face"][0] == 0
        depth = update(1.0, 1, 1, 1.0, swept=0.0, removal_event=True)
        offset = st["g0"][0]
        assert 1.0 - offset == depth <= old
        assert 1.0 - math.nextafter(offset, 0.0) > old
        assert st["Kn"][0] == 4.0
        st["g"][0] = -1.0
        with pytest.raises(ValueError, match="nonnegative spring state"):
            update(1.0, 1, 2, 2.0, swept=0.0, removal_event=True)


def test_normal_work_with_prescribed_potential() -> None:
    # Unit area. Integrating min(4g, 2) up to g = 3/4 gives a triangle
    # and a rectangle of 1/2 J each. Endpoint work alone gives 3/4 J.
    contact = state.ContactState(kin_planes=[None])
    st, forces = contact.engage, contact.normal_force_prev
    assert state.cap_potential_density(0.0, 2.0, 0.75) == 0.0
    old = 0.0
    for gap, force, energy, residue in (
        (0.75, 2.0, 1.0, 0.25),
        (0.25, 1.0, 0.125, -0.125),
        (0.0, 0.0, 0.0, 0.0),
    ):
        current = {0: np.array([force, 0.0, 0.0])}
        du = np.array([[old - gap, 0.0, 0.0]])
        potential = state.cap_potential_density(4.0, 2.0, gap)
        assert state.pair_energy_update(
            st, forces, 0, force, old, gap, current, du, E_new=potential
        ) == (0.0, residue)
        assert st["E"][0] == energy
        old = gap


def test_normal_work_with_overflowing_intermediates() -> None:
    # Each endpoint force and energy is finite. The force sum and the
    # cross products of force and gap overflow before cancellation.
    contact = state.ContactState(kin_planes=[None])
    force = 2.0**1023
    previous = {0: np.array([force, 0.0, 0.0])}
    contact.normal_force_prev[0] = previous
    st = contact.engage
    st["E"][0] = st["fn_prev"][0] = force
    weight, stiffness = state.pair_energy_update(
        st, contact.normal_force_prev, 0, force, 2.0, 3.0, previous, np.array([[-1.0, 0.0, 0.0]])
    )
    assert weight == 0.0 and stiffness == -0.5 * force
    assert st["E"][0] == 1.5 * force
    assert state.onset_tau(force, force) == (0.5, True)
    assert state.onset_tau(math.inf, 1.0) == (0.0, False)


def test_sticking_energy_at_extreme_scales(contact_ops: ContactKernels) -> None:
    batch = partial(
        contact_ops.contact_law_batch,
        kn=1.0,
        cn=0.0,
        sigma_cap=math.inf,
        mu=1.0,
        tau_max=0.0,
        use_tau=False,
        spring_only=True,
    )
    normal, zero = np.array([[0.0, 0.0, 1.0]]), np.zeros((1, 3))
    flags = np.zeros(1, np.int64)
    # E = Kn * (Kt/Kn) * (5 * scale)^2 / 2. The first two cases
    # overflow or underflow the square. In the third, halving the
    # stiffness ratio first would round 1.5 subnormal units up to 2.
    for scale, ratio, kn, expected in (
        (2.0**600, 2.0**-600, 1.0, 12.5 * 2.0**600),
        (2.0**-600, 2.0**600, 1.0, 12.5 * 2.0**-600),
        (1.0, 3 * math.ulp(0.0), 2.0**1000, 37.5 * 2.0**-74),
        (0.0, math.nan, 1.0, math.nan),
    ):
        fields = np.array([[8.0, kn, 1.0, 0.0]])
        slip = scale * np.array([[3.0, -4.0, 0.0]])
        with np.errstate(over="ignore", under="ignore"):
            result = batch(normal, zero, zero, slip, normal, flags, fields, kt=ratio).point(0)
        if math.isnan(expected):
            assert math.isnan(result.energy)
        else:
            assert not result.sliding and result.energy == expected


def test_friction_return_when_contraction_underflows(contact_ops: ContactKernels) -> None:
    # The trial traction has finite components. Its norm overflows on
    # the diagonal. In both cases the contraction rounds to zero but
    # the returned traction is representable.
    normal = np.tile([0.0, 0.0, 1.0], (2, 1))
    trial = np.array([[1.0, 0, 0], [1.5, 1.5, 0]])
    zero = np.zeros_like(trial)
    fields = np.array([[0.5, 1, 1, 0], [0.125, 1, 1, 1]])
    with np.errstate(over="ignore", under="ignore"):
        batch = contact_ops.contact_law_batch(
            normal,
            zero,
            trial,
            zero,
            normal,
            np.zeros(2, np.int64),
            fields,
            kn=1.0,
            cn=0.0,
            kt=2.0**1023,
            sigma_cap=0.25,
            mu=2.0**-100,
            tau_max=0.0,
            use_tau=False,
            spring_only=True,
        )
    for i, potential in enumerate((3 / 32, 1 / 128)):
        point = batch.point(i)
        assert point.sliding and point.capped == (i == 0)
        assert point.potential_used and point.potential == potential
        length = np.linalg.norm(trial[i])
        limit = (2.0**-100) * (0.25 if i == 0 else 0.125)
        np.testing.assert_allclose(point.friction / limit, -trial[i] / length, rtol=5e-16)
        assert point.dissipation / limit == pytest.approx(length, rel=5e-16)
        np.testing.assert_array_equal(point.slip, 0)


def test_spring_energy_preserves_nonfinite_values() -> None:
    for axis in range(3):
        slip = np.zeros(3)
        slip[axis] = math.nan
        assert math.isnan(law.spring_energy(1.0, 1.0, slip))
    with np.errstate(over="ignore"):
        assert law.spring_energy(1.0, 1.0, np.full(3, 2.0**600)) == math.inf


def test_history_grace_requires_both_clocks() -> None:
    assert state.in_grace(6, 4, 10.0, 0.0, 0.0)  # two-step jitter
    assert state.in_grace(7, 4, 10.0, 9.0, 1.0)  # physical retention endpoint
    assert not state.in_grace(7, 4, math.nextafter(10.0, math.inf), 9.0, 1.0)
    for step, t in [(None, 0.0), (4, None), (6, 0.0), (-1, 0.0), (4, 2.0), (4, math.nan)]:
        assert not state.in_grace(5, step, 1.0, t, 1.0)
    for bad in (-1.0, math.inf, math.nan, 10**400):
        assert not state.in_grace(5, 4, 1.0, 0.0, bad)
    assert not state.in_grace(5, True, 1.0, 0.0, 1.0)


def test_onset_history_follows_the_current_material_point() -> None:
    # At this origin a world coordinate would lose the 1/4 offset.
    query = np.full(3, 2.0**52)
    coords = query + np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    obs = state.OnsetObservation(4, -0.125, 0, np.array([0.75, 0.25, 0.0]), np.arange(3))
    use = partial(
        state.onset_history_usable,
        step_now=5,
        face_new=0,
        cur_coords=coords,
        xcp_new=np.array([0.5, 0.0, 0.0]),
        h_contact=1.0,
        query=query,
    )
    assert use(obs) == obs.signed_gap
    assert use(obs, xcp_new=np.array([math.nextafter(0.5, 1.0), 0.0, 0.0])) is None
    assert use(obs, face_new=1) is None
    assert use(obs, face_new=False) is None
    assert use(obs, h_contact=10**400) is None
    assert use(obs, query=np.full(3, "invalid")) is None
    assert use(replace(obs, face=-1), face_new=-1) is None
    assert use(replace(obs, step=-1), step_now=0) is None
    for bad in (
        None,
        replace(obs, step=3),
        replace(obs, signed_gap=math.nan),
        replace(obs, vertices=np.arange(1, 4)),
        replace(obs, weights=np.ones(3)),
    ):
        assert use(bad) is None


def test_deep_contact_requires_continuity() -> None:
    origin = np.zeros(3)
    normal = np.array([0.0, 0.0, 1.0])
    admit = partial(
        state.deep_policy, last_active=4, last_active_t=0.0, step_now=5, t_now=1.0, grace_time=0.0
    )
    assert admit("ok") == (True, False)
    assert admit("grazing") == (False, False)
    deep = partial(
        admit,
        "deep",
        face_prev=0,
        face_new=0,
        neighbors=[{1}, {0}, set()],
        xcp_adv=origin,
        xcp_new=origin,
        h_contact=4.0,
        n_prev=normal,
        n_new=normal,
    )
    denied = (False, False)
    assert deep(face_new=1) == (True, True)
    assert deep(face_new=2) == deep(face_new=3) == deep(face_prev=-1) == denied
    assert deep(face_prev=False) == deep(neighbors=None) == denied
    assert deep(step_now=7) == deep(last_active=None) == denied
    for length in (0.0, math.nan, 10**400):
        assert deep(h_contact=length) == denied
    assert deep(xcp_adv=None) == deep(xcp_new=origin[:, None]) == denied
    for n in (None, origin, -normal, np.roll(normal, 1), np.full(3, math.nan)):
        assert deep(n_new=n) == denied

    obs = state.OnsetObservation(4, 0.125, 0, np.array([1.0, 0.0, 0.0]), np.arange(3))
    coords = np.array([origin, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    onset = partial(state.onset_history_usable, obs, 5, 0, coords, query=origin)
    with np.errstate(all="raise"):
        for scale in (1.0, 2.0**600, 2.0**-600, math.ulp(0.0)):
            edge = normal * scale
            outside = normal * math.nextafter(scale, math.inf)
            h = 4 * scale
            assert deep(xcp_new=edge, h_contact=h, n_new=edge) == (True, True)
            assert deep(xcp_new=outside, h_contact=h) == denied
            assert onset(edge, h) == obs.signed_gap
            assert onset(outside, h) is None
            assert onset(edge, 3 * scale) is None

    # A collapsed old face has a point but no admissible normal. Only the
    # diagnostic row may use the +Z placeholder, with its invalid flag set.
    history = partial(law._previous_face_geometry, python_kernels(), coords)
    assert history(None, obs.vertices, origin) == (None, None, None)
    assert history(obs.weights, np.arange(1, 4), origin) == (None, None, None)
    for collapsed in (False, True):
        if collapsed:
            coords[2] = 2 * coords[1]
        point, previous, offset = history(obs.weights, obs.vertices, origin)
        assert deep(face_new=1, n_prev=previous, xcp_adv=offset) == (not collapsed, not collapsed)
        row = [math.nan] * 33
        record.complete_forward_selection(row, "deep", -5.0, 0.0, point, previous)
        assert row[29:] == [0.0, 0.0, 1.0, float(collapsed)]


def test_array_vector_size_and_len() -> None:
    v = ArrayVector(np.array([2.0, 3.0, 5.0]))
    assert v.size == 3 and len(v) == 3
    copy = v.CreateVector()
    np.testing.assert_array_equal(copy.NumPy(), 0.0)
    copy.data = v.data
    v[1] = 7.0
    assert copy[1] == 3.0
    with pytest.raises(ValueError, match="shape"):
        copy.data = np.zeros(4)
    with pytest.raises(ValueError, match="contiguous"):
        ArrayVector(v.NumPy()[::2])
    with pytest.raises(ValueError, match="writable"):
        ArrayVector(np.broadcast_to(np.float64(3.0), (1,)))


def test_refresh_views_preserves_previous_buffer() -> None:
    from imppy.fem import fields

    with patch.dict(fields._VIEWS, clear=True):
        original = np.arange(4, dtype=np.float64)
        cells = fields.SerialCells(original)
        assert cells.h1 is not None
        vec = cells.h1.vec
        fields.register_views(None, cells.h1)
        previous = fields.as_array(vec)
        vec._a = original.copy()
        fields.register_views(vec)
        fields.as_array(vec)[0] = 8.0
        assert previous is original and original[0] == 0.0 and vec.NumPy()[0] == 8.0


def test_history_map_copy_is_a_plain_detached_dict() -> None:
    m: HistoryMap[int] = HistoryMap({4: 1.5, 9: 2.5})
    c = m.copy()
    assert type(c) is dict and c == {4: 1.5, 9: 2.5}
    c[4] = 0.0
    assert m[4] == 1.5


def test_chart_norms_unpack_like_a_tuple() -> None:
    norms = _ChartNorms(
        np.zeros(3),
        np.ones(3),
        np.array([0.5, 0.5]),
        np.array([0.0, 0.0, 1.0]),
        tangent_residual=1e-3,
    )
    point, relative, weights, normal = norms
    assert norms[0] is point and norms[1] is relative
    assert norms[2] is weights and norms[3] is normal


def test_volume_table_deepcopy_shares_the_immutable_table() -> None:
    table = VolumeTable({})
    assert copy.deepcopy(table) is table
    assert copy.deepcopy({"t": table})["t"] is table


def test_capture_replaces_closures_with_named_placeholders() -> None:
    def local_helper() -> int:
        return 1

    blob, dropped = freeze({"keep": [1, 2], "drop": local_helper})
    restored = thaw(blob)
    assert isinstance(restored, dict)
    assert restored["keep"] == [1, 2] and isinstance(restored["drop"], NativeObject)
    assert dropped == ["closure " + local_helper.__qualname__]
    saved, dropped_again = freeze(restored)
    restored_again = thaw(saved)
    assert not dropped_again and isinstance(restored_again, dict)
    assert isinstance(restored_again["drop"], NativeObject)
    assert restored_again["drop"].typename == dropped[0]


def test_history_cell_owns_one_leaf() -> None:
    leaf = np.array([3.0])
    cell = HistoryCell([leaf])
    assert repr(cell) == repr([leaf]) and cell != [leaf + 1]
    assert cell == [leaf] and cell.count(leaf) == 1 and cell.index(leaf) == 0
    assert leaf in cell and list(reversed(cell)) == [leaf]
    assert cell < [leaf + 1] and cell > [leaf - 1]
    assert cell <= [leaf] and cell >= [leaf]
    assert operator.add(cell, [None]) == [leaf, None] and operator.add([None], cell) == [None, leaf]
    assert cell * 2 == 2 * cell == [leaf, leaf]
    shallow = copy.copy(cell)
    assert shallow is not cell and shallow[0] is leaf
    shallow[0] = None
    assert cell[0] is leaf
    for resize in (cell.clear, cell.pop, lambda: cell.insert(0, None), lambda: cell.append(None)):
        with pytest.raises(TypeError, match="fixed size"):
            resize()
    cell.reverse()
    cell.sort()
    assert cell.copy() == [leaf]


@pytest.fixture
def shared_face() -> volume.NodeVolume:
    # The sole eligible face is shared by two unit tetrahedra.
    face = volume.ReferenceFace(10, (0, 1, 2), 1 / 6, 1.0)
    block = (1.0, 2.0, 3.0, 0.0, 0.0, 0.0)
    xyz = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    top = volume.ReferenceCell(3, 0, (0, 1, 2, 3), xyz, 1 / 6, block, 1.0, (face,))
    bottom = replace(
        top,
        number=7,
        vertices=(0, 1, 2, 4),
        reference=(*xyz[:3], (0.0, 0.0, -1.0)),
        reference_scale=-1.0,
    )
    return volume.NodeVolume(
        0, (volume.Incident(top, block), volume.Incident(bottom, block)), 0.0, 0.0, 0.0, 12.0, 3.0
    )


def test_interface_exposure_and_orphan_memory(shared_face: volume.NodeVolume) -> None:
    initial = VolumeTable({0: shared_face})
    exposed = initial.with_activity({3: 1.0, 7: 0.0})
    free = exposed.with_activity({3: 0.0, 7: 0.0})
    restored = free.with_activity({3: 1.0, 7: 1.0})
    assert restored[0] == shared_face
    assert (shared_face.Dmax, exposed[0].Dmax, free[0].Dmax) == (6.0, 3.0, 0.0)
    for row in (exposed[0], free[0]):
        assert (row.A, row.K, row.tau) == (1 / 6, 2.0, 0.25)
    with pytest.raises(ValueError, match="activity"):
        initial.with_activity({3: np.nan, 7: 1.0})
    with pytest.raises(ValueError, match="duplicate custody"):
        VolumeTable.merge([initial, exposed])
    with pytest.raises(ValueError, match="table key"):
        VolumeTable({1: shared_face})
    with pytest.raises(AttributeError, match="immutable"):
        initial.cells = ()


def test_volume_packet_corruption(shared_face: volume.NodeVolume) -> None:
    ids, data = volume.pack_volume(VolumeTable({0: shared_face}))
    read = volume.unpack_volume
    assert read(ids, data)[0] == shared_face
    for bad, values in (
        (ids[:-1], data),
        (ids, data[:-1]),
        (ids, data.astype(float) * np.nan),
        (ids.astype(float), data),
        (ids, np.append(data, 0.0)),
    ):
        with pytest.raises(ValueError, match="contact volume"):
            read(bad, values)
    # Packet v1 has three header words, then two 16-word cell
    # descriptors, then a node header and its pairs of cell index/live.
    for index, value, reason in (
        (0, 2, "header"),
        (5, 5, "cell packet"),
        (12, 2, "face packet"),
        (15, 2, "eligibility"),
        (19, 3, "unique identities"),
        (-5, 3, "node packet"),
        (-1, 2, "incidence packet"),
    ):
        bad = ids.copy()
        bad[index] = value
        with pytest.raises(ValueError, match=reason):
            read(bad, data)


def test_volume_reference_requirements(shared_face: volume.NodeVolume) -> None:
    a, b = shared_face.incidents
    for face_edit in (
        dict(number=-1),
        dict(number=2**63),
        dict(vertices=(0, 0, 1)),
        dict(share=0.0),
        dict(other_host=2),
        dict(layer_stiffness_per_area=-1.0),
    ):
        with pytest.raises(ValueError, match="contact volume"):
            replace(a.cell.faces[0], **face_edit)
    for cell_edit in (
        dict(vertices=(0, 1, 2)),
        dict(volume=0.0),
        dict(reference_scale=0.0),
        dict(dbar=(1.0,)),
        dict(vertices=(0, 1, 3, 4)),
    ):
        with pytest.raises(ValueError, match="contact volume"):
            replace(a.cell, **cell_edit)
    with pytest.raises(ValueError, match="unique"):
        replace(shared_face, incidents=(b, a))
    with pytest.raises(ValueError, match="scale"):
        replace(shared_face, modulus=0.0)
    with pytest.raises(ValueError, match="assembled"):
        replace(shared_face, incidents=(replace(a, block=(-1.0, -1.0, -1.0, 0.0, 0.0, 0.0)),))
