"""Prescribed contact motion at the forward and reverse interfaces."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from _contact_fixture import DT, UM, check_force, contact_solver, load_with_slip, sample
from _mesh_fixture import mesh_fixture

from imppy.contact import nts
from imppy.contact.state import ContactStepAccum
from imppy.geometry.mesh import GmshMesh
from imppy.solver import ExplicitSolver


@pytest.fixture(scope="module", params=["bullet_slave", "plate_slave"])
def interface(request: pytest.FixtureRequest) -> Iterator[tuple[GmshMesh, str]]:
    # Put all four query nodes strictly inside the opposing face.
    role = str(request.param)
    with mesh_fixture(reverse_interior=role == "plate_slave") as mesh:
        yield mesh, role


@pytest.fixture(params=[False, True], ids=["python", "native"])
def solver(request: pytest.FixtureRequest, interface: tuple[GmshMesh, str]) -> ExplicitSolver:
    mesh, role = interface
    return contact_solver(mesh, role, request.param)


def test_pair_work_and_handoff(solver: ExplicitSolver) -> None:
    from imppy.contact import topology
    from imppy.contact.membership import INSIDE

    load_with_slip(solver)
    runtime = solver.contact.runtime
    setup, topo, _ = runtime.active_inputs()
    state = runtime.state
    delta = np.zeros_like(solver.displacement.values)
    delta[:, solver.mesh.coordinates[:, 2] < 0] = [[2], [0], [1]]
    before = topology.pair_force_work(runtime, delta.ravel())
    assert len(before) == 4
    expected = -float(solver.contact.force.ravel() @ delta.ravel())
    assert expected != 0
    assert topology.pair_joint_work(runtime, before, before) == pytest.approx(
        (expected, abs(expected))
    )
    translated = (delta + np.array([[8], [-3], [5]])).ravel()
    assert topology.pair_force_work(runtime, translated) == before
    assert topology.pair_quadrature_gross(runtime, before, before) == 0
    with pytest.raises(ValueError, match="duplicate"):
        topology.pair_joint_work(runtime, before * 2, ())
    with pytest.raises(ValueError, match="physical source"):
        topology.pair_joint_work(runtime, ((setup.n_verts, 0, before[0][2]),), ())

    from fractions import Fraction
    from unittest.mock import patch

    node = before[0][0]
    with pytest.raises(ValueError, match="invalid topology pair-work"):
        topology.pair_joint_work(runtime, ((node, -1, before[0][2]),), ())
    # A true overflow and a total just above the largest double
    # both lack a finite upper bound, even after rounding.
    for extra in (1, 2**1024):
        amount = Fraction(float(np.finfo(float).max)) + extra
        with pytest.raises(FloatingPointError, match="pair gross"):
            topology.pair_joint_work(runtime, ((node, 0, amount),), ())
    with pytest.raises(ValueError, match="component-major"):
        topology.pair_force_work(runtime, delta)
    for vertex, force, reason in (
        (-1, np.zeros(3), "compact node"),
        (node, np.full(3, np.inf), "finite three"),
    ):
        with (
            patch.dict(state.normal_force_prev, {node: {vertex: force}}),
            pytest.raises(ValueError, match=reason),
        ):
            topology.pair_force_work(runtime, delta.ravel())

    # Handoff requires classification at the unchanged endpoint.
    state.engage["face"][node] = -1
    activity = solver.cells.array
    with pytest.raises(RuntimeError, match="zero-displacement"):
        topology.body_episode_sides(state, topo, setup, delta, activity)
    sides = topology.body_episode_sides(state, topo, setup, solver.displacement.values, activity)
    assert sides is not None and sides[node] == INSIDE
    assert np.count_nonzero(sides != -1) == 1


@pytest.mark.parametrize("native", [False, True])
def test_contact_fields_follow_the_loaded_endpoint(
    interface: tuple[GmshMesh, str], native: bool
) -> None:
    from _contact_fixture import contact_from_config
    from _mesh_fixture import configuration

    mesh, role = interface
    cfg = configuration(
        kernels=dict(use_cpp=native), contact=dict(role=role), output=dict(vtk=True)
    )
    sim = contact_from_config(cfg, mesh)
    contact = sim.contact
    with pytest.raises(RuntimeError, match="requires an evaluation"):
        contact.book(DT, step=0, time=0.0, initial_energy=1.0)
    moving = mesh.coordinates[:, 2] < 0
    fields = contact.visualization_fields()
    assert set(fields) == {"contact_active", "penetration", "contact_reaction"}
    for step, z in enumerate((0.0, 1.25 * UM, 0.0)):
        sim.displacement.values[2, moving] = z
        diag = contact.evaluate(DT, step=step, time=step * DT, do_viz=True)
        contact.book(DT, step=step, time=step * DT, initial_energy=1.0)
        if step == 1:
            active = fields["penetration"] > 0
            assert np.count_nonzero(active) == diag["n_active"] == 4
            np.testing.assert_array_equal(moving[active], role == "bullet_slave")
            np.testing.assert_allclose(fields["penetration"][active], 0.25 * UM, rtol=1e-10)
            np.testing.assert_array_equal(fields["contact_active"][active], 1)
            np.testing.assert_allclose(
                fields["contact_reaction"][active], contact.force.reshape(3, -1).T[active]
            )
            np.testing.assert_array_equal(fields["contact_reaction"][~active], 0)
        else:
            assert all(not values.any() for values in fields.values())


def test_trial_accounting_snapshot() -> None:
    from dataclasses import dataclass

    from imppy.reporting.runtime import accounting_snapshot

    @dataclass
    class Trial:
        step: int
        samples: list[tuple[int, float]]
        totals: dict[str, float]
        history: list[object]

    trial = Trial(5, [(4, 0.1)], {"work": 1.0}, [])
    trial.history.extend([trial.totals, trial.totals, trial.history])
    saved = accounting_snapshot(trial, exclude=("step",))
    trial.samples.clear()
    trial.totals["work"] = 2.0
    assert "step" not in saved and saved["samples"] == [(4, 0.1)]
    history = saved["history"]
    assert history[2] is history and history[0] is history[1]
    assert history[0] is not saved["totals"]
    assert history[0] == saved["totals"] == {"work": 1.0}


def test_impulses_across_removal(interface: tuple[GmshMesh, str]) -> None:
    from imppy.fem.fields import as_array

    mesh, role = interface
    model = contact_solver(mesh, role, False)
    account = model.momentum
    mass = account.mass
    b = int(mass.bullet_vertices[0])
    p = int(np.flatnonzero(mesh.coordinates[:, 2] >= 0)[0])
    force = np.zeros_like(mass.array)
    force[[p, b]] = [3, -3]
    vec = model.parallel.vector()
    as_array(vec)[:] = force
    event = model.dynamics.stage_event(force, vec, step=1, time=0.5, dt=0.5)
    assert event.force_scale == 6 and not event.contact.flags.writeable
    account.prepare(force, force, dt_previous=0.5, dt=0.25, event=event)
    old = account.pending_contact.copy()
    np.testing.assert_array_equal(old, [-1.125, 0, 0])
    with pytest.raises(RuntimeError, match="completed interval"):
        account.prepare(force, force, dt_previous=0.25, dt=0.25, event=event)
    for channel in (force[:-1], np.full_like(force, np.nan)):
        with pytest.raises(ValueError, match="post-event impulse"):
            account.prepare(force, channel, dt_previous=0.5, dt=0.25, event=event)
        with pytest.raises(ValueError, match="force channel"):
            account.prepare(
                force, force, dt_previous=0.5, dt=0.25, event=event, force_channels=(channel,)
            )
    with np.errstate(over="ignore"), pytest.raises(FloatingPointError, match="finite range"):
        account.prepare(force, force, dt_previous=0.5, dt=np.finfo(float).max, event=event)
    np.testing.assert_array_equal(account.pending_contact, old)

    # Equal and opposite blocked reactions cancel on the whole
    # mesh. The individual body's support must still be recorded.
    inverse = np.ones_like(force)
    inverse[[p, b]] = 0
    row = (np.array([p, b]), np.array([[1.0, 2.0, 0.0], [-1.0, -2.0, 0.0]]), 0.0, 0.0)
    account.dc_impulses([row], np.array([4.0]), inverse)
    account.applied_impulse(force)
    assert not account.support.any() and not account.applied.any()
    account.accept()
    np.testing.assert_array_equal(account.support, [[0, 0, 0], [4, 0, 0]])
    np.testing.assert_array_equal(account.applied, [[0, 0, 0], [-3, 0, 0]])


def test_event_half_steps(solver: ExplicitSolver) -> None:
    from imppy.fem.fields import as_array
    from imppy.regncontrol.runtime import _event_inventory_step_cap

    dynamics, mass = solver.dynamics, solver.mass
    contact = solver.parallel.vector()
    rhs = as_array(contact)
    rhs[:] = 2 * mass.array
    before = as_array(solver.velocity.vec).copy()
    with pytest.raises(ValueError, match="positive completed"):
        dynamics.stage_event(rhs, contact, step=1, time=0.5, dt=0.0)
    with pytest.raises(ValueError, match="nodal forces"):
        dynamics.stage_event(rhs[:-1], contact, step=1, time=0.5, dt=0.5)
    with pytest.raises(FloatingPointError, match="row bound"):
        dynamics.stage_event(rhs, contact, step=1, time=0.5, dt=0.5, old_rows=(-1, 0))
    bad = solver.parallel.vector()
    as_array(bad)[0] = np.inf
    with pytest.raises(ValueError, match="force channel"):
        dynamics.stage_event(
            rhs, contact, step=1, time=0.5, dt=0.5, force_channels=(contact, bad, None)
        )
    # A finite force can overflow acceleration on the lightest free DOF.
    i = int(mass.inverse.argmax())
    assert mass.inverse[i] > 1
    huge = rhs.copy()
    huge[i] = np.finfo(float).max
    with (
        np.errstate(over="ignore"),
        pytest.raises(FloatingPointError, match="pre-event endpoint acceleration"),
    ):
        dynamics.stage_event(huge, contact, step=1, time=0.5, dt=0.5)
    assert dynamics.event is None
    old = dynamics.stage_event(rhs, contact, step=1, time=0.5, dt=0.5, old_rows=(2, 0))
    rhs[:] = -3 * mass.array
    assert dynamics.stage_event(rhs, contact, step=1, time=0.5, dt=0.5) is old
    with pytest.raises(RuntimeError, match="different endpoint"):
        dynamics.stage_event(rhs, contact, step=2, time=1.0, dt=0.5)
    with pytest.raises(RuntimeError, match="clock differs"):
        dynamics.event_for(step=1, time=0.25, dt_previous=0.5)
    with pytest.raises(RuntimeError, match="different completed step"):
        _event_inventory_step_cap(old, 1, 0, 1, 0.25)
    with pytest.raises(RuntimeError, match="unchanged numerical mass"):
        mass.free[:] = ~mass.free
        try:
            dynamics.check_event_mass()
        finally:
            mass.free[:] = old.free
    for inverse, previous, dt, error, reason in (
        (mass.inverse, 0.5, 1.0, ValueError, "nonincreasing"),
        (mass.inverse, 0.25, 0.25, RuntimeError, "previous interval"),
        (mass.inverse[:-1], 0.5, 0.25, ValueError, "inverse mass"),
    ):
        with pytest.raises(error, match=reason):
            dynamics.kick(contact, inverse, dt_prev=previous, dt_step=dt)
        np.testing.assert_array_equal(as_array(solver.velocity.vec), before)
        assert dynamics.event is old

    stale = solver.stability.live_step_cap(dt_prev=0.0, contact_diag={}, channels=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="admission"):
        dynamics.kick(contact, mass.inverse, dt_prev=0.5, dt_step=0.25, admission=stale)
    as_array(bad)[:] = huge
    with (
        np.errstate(over="ignore"),
        pytest.raises(FloatingPointError, match="post-event endpoint acceleration"),
    ):
        dynamics.kick(bad, mass.inverse, dt_prev=0.5, dt_step=0.25)
    np.testing.assert_array_equal(as_array(solver.velocity.vec), before)
    assert dynamics.event is old

    # 2 * (0.5 / 2) - 3 * (0.25 / 2) = 1/8 on each free coordinate.
    updated, _ = dynamics.kick(contact, mass.inverse, dt_prev=0.5, dt_step=0.25)
    assert dynamics.event is None
    np.testing.assert_allclose(updated, before + 0.125 * mass.free, rtol=2e-15, atol=2e-15)


def test_endpoint_work_extreme_range() -> None:
    from imppy.contact.topology import positive_sum_bound, quadrature_work

    # A finite answer can survive overflow of an endpoint sum, or
    # underflow of a halved force before scaling by displacement.
    big = float(2**1023)
    force = np.array([big, big, -big])
    unit = np.ones(3)
    assert quadrature_work(force, -force, unit) == big
    assert quadrature_work(force, force, unit, sum_endpoints=True) == -big
    # Each term fits. The first two terms overflow before cancellation.
    assert quadrature_work(force, np.zeros(3), 2 * unit) == big
    with pytest.raises(FloatingPointError, match="finite local range"):
        quadrature_work(force, np.zeros(3), 4 * unit)
    for bad in (force.astype(complex), np.array(["x"] * 3)):
        with pytest.raises(ValueError, match="real vectors"):
            quadrature_work(force, bad, unit)
    with pytest.raises(ValueError, match="layout"):
        quadrature_work(force, unit[:-1], unit)
    tiny = np.array([2.0**-1074, 0, 0])
    assert quadrature_work(tiny, np.zeros(3), force) == 2.0**-52
    with pytest.raises(FloatingPointError, match="finite local range"):
        quadrature_work(force, -force, 2 * unit)
    with pytest.raises(FloatingPointError, match="non-finite"):
        quadrature_work(force, unit, np.full(3, np.nan))
    for mask in ([1], [True, False]):
        with pytest.raises(ValueError, match="ownership"):
            quadrature_work(force, unit, unit, owned=mask)
    assert positive_sum_bound(1.0, 3) > 1.0
    with pytest.raises(ValueError, match="nonnegative"):
        positive_sum_bound(-1.0, 2)
    with pytest.raises(FloatingPointError, match="finite range"):
        positive_sum_bound(float(np.finfo(float).max), 2)


def test_load_release_and_reengagement(solver: ExplicitSolver) -> None:
    state = solver.contact.runtime.state
    for step, z in enumerate([0.0, 0.75 * UM]):
        free = sample(solver, step, 0.0, z)
        assert free["n_active"] == 0 and free["stored_contact_energy"] == 0.0
        assert not state.engage["last_active"]
        check_force(solver, 0.0, 0.0)

    # The gap changes from +0.25 to -0.25 micrometres. Half the
    # tangential increment loads the sticking springs on this step.
    first = sample(solver, 2, 0.02 * UM, 1.25 * UM)
    assert first["onset_hist"] == first["n_active"] == 4
    stiffness = dict(state.engage["Kn"])
    assert len(stiffness) == 4 and min(stiffness.values()) > 0
    kn = sum(stiffness.values())
    kt = 0.5 * kn
    check_force(solver, kt * 0.01 * UM, kn * 0.25 * UM)

    loaded = sample(solver, 3, 0.045 * UM, 1.5 * UM)
    assert dict(state.engage["Kn"]) == stiffness
    depth, slip = 0.5 * UM, 0.035 * UM
    normal = 0.5 * kn * depth**2
    tangential = 0.5 * kt * slip**2
    check_force(solver, kt * slip, kn * depth)
    assert sum(state.slip_stored_E.values()) == pytest.approx(tangential, rel=3e-11, abs=0)
    assert loaded["stored_contact_energy"] == pytest.approx(normal + tangential, rel=3e-11, abs=0)

    # Work on release is minus the prior half force times motion.
    # The normal remainder subtracts the change in spring energy.
    release = sample(solver, 4, 0.055 * UM, 0.75 * UM)
    check_force(solver, 0.0, 0.0)
    assert release["n_active"] == release["stored_contact_energy"] == 0
    assert release["sep_events"] == 4
    np.testing.assert_allclose(
        [release[k] for k in ("sep_E", "released_Et", "weight_n_remark", "weight_t_remark")],
        [normal, tangential, normal - 0.5 * kn * depth * 0.75 * UM, 0.5 * kt * slip * 0.01 * UM],
        rtol=3e-11,
        atol=0.0,
    )
    assert not state.normal_force_prev and not state.ft_nodal_prev
    assert not state.engage["Kn"] and not state.slip_history and not state.slip_stored_E
    closed = dict(state.engage["closed_at"])
    assert len(closed) == 4 and all(s == 4 for s, _ in closed.values())

    idle = sample(solver, 5, 0.055 * UM, 0.5 * UM)
    assert dict(state.engage["closed_at"]) == closed
    for key in ("sep_events", "sep_E", "released_Et", "weight_n_remark", "weight_t_remark"):
        assert idle[key] == 0
    again = sample(solver, 6, 0.055 * UM, 1.125 * UM)
    assert again["regrace_n"] == 4 and not state.engage["closed_at"]
    assert again["regrace_Et"] == pytest.approx(tangential, rel=3e-11, abs=0)
    assert again["released_Et"] == 0.0
    check_force(solver, 0.0, kn * 0.125 * UM)


@pytest.mark.parametrize("loaded", [False, True])
def test_deep_contact_requires_history(solver: ExplicitSolver, loaded: bool) -> None:
    """The same gap may continue a spring but cannot create one."""
    from dataclasses import replace

    # Isolate the admission threshold on two planar faces. At 1.25 h
    # depth all four projections remain within the sqrt(2) h search.
    runtime = solver.contact.runtime
    setup, _, _ = runtime.active_inputs()
    runtime.setup = replace(setup, h_contact=UM, h_min=UM, d_kin=UM)
    sample(solver, 0, 0.0, 0.0)
    if loaded:
        assert sample(solver, 1, 0.0, 1.25 * UM)["n_active"] == 4
    springs = dict(runtime.state.engage["Kn"])
    result = sample(solver, 2 if loaded else 1, 0.0, 2.25 * UM)
    assert dict(runtime.state.engage["Kn"]) == springs
    if not loaded:
        assert result["n_active"] == result["stored_contact_energy"] == 0
        counts = result["n_deep_skip_fwd"], result["rev_rejected_by"]["deep"]
        assert counts == ((4, 0) if setup.forward_pass else (0, 4))
        return
    assert result["n_active"] == result["deep_tracked"] == len(springs) == 4
    depth = 1.25 * UM
    assert result["deep_tracked_max"] == pytest.approx(depth, rel=1e-10, abs=0)
    expected = 0.5 * sum(springs.values()) * depth**2
    assert result["stored_contact_energy"] == pytest.approx(expected, rel=1e-10, abs=0)


def test_deep_continuation_with_only_tangential_load(solver: ExplicitSolver) -> None:
    """A force or energy alone protects an episode on normal unloading."""
    from dataclasses import replace

    rt = solver.contact.runtime
    setup, _, _ = rt.active_inputs()
    rt.setup = replace(setup, h_contact=UM, h_min=UM, d_kin=UM)
    load_with_slip(solver)
    state = rt.state
    # Restore the two channels independently. The second force is still
    # representable even though its squared energy would round to zero.
    first, second, _, _ = state.slip_history
    energy = state.slip_stored_E[first]
    forces = state.ft_nodal_prev[second]
    for field in ("E", "fn_prev", "g"):
        state.engage[field].clear()
    state.normal_force_prev.clear()
    state.slip_history.clear()
    state.slip_stored_E.clear()
    state.ft_nodal_prev.clear()
    state.slip_stored_E[first] = energy
    state.ft_nodal_prev[second] = {n: f * 2.0**-600 for n, f in forces.items()}

    # A shift of h/2 breaks local continuity. At depth 2h, outside
    # the usual search radius, only loaded pairs may continue.
    result = sample(solver, 3, 0.525 * UM, 3 * UM)
    assert result["n_active"] == result["deep_tracked"] == 2
    assert set(state.slip_history) == {first, second}
    kn = sum(state.engage["Kn"].values())
    check_force(solver, 0.5 * kn * 0.5 * UM, kn * 2 * UM)


def test_native_tracker_and_cache_observation(interface: tuple[GmshMesh, str]) -> None:
    """Only four of eight projected nodes carry load."""
    from imppy.contact.state import existing_native_history

    mesh, role = interface
    solver = contact_solver(mesh, role, True)
    load_with_slip(solver)
    state = solver.contact.runtime.state
    history = existing_native_history(state)
    assert history is not None
    generation = history.generation
    timing = getattr(history, "step_timing", {})
    assert timing["calls"] == 3
    assert all(np.isfinite(v) and v >= 0 for v in timing.values())
    assert len(state.engage["face"]) == 4
    if role == "bullet_slave":
        # All eight query vertices project onto the plane of face 0.
        pairs = [(int(n), 0) for n in np.flatnonzero(mesh.coordinates[:, 2] < 0)]
        requested = pairs[::-2]
        assert history.tracked([n for n, _ in requested]) == requested
        assert history.tracked([]) == []
        with pytest.raises(IndexError, match="tracked node out of range"):
            history.tracked([len(mesh.coordinates)])

        # One stationary HEX8 and all six faces are certified once.
        cache = getattr(history, "certificate_cache", {})
        assert cache["recertified"] == cache["entries"] == 1
        assert cache["faces_recertified"] == 6
        assert cache["reused"] == 2 and cache["faces_reused"] == 12
    else:
        pairs = []  # Reverse history has no forward hints.
    assert history.tracked() == pairs
    assert history.generation == generation


def _after_grace(solver: ExplicitSolver, last: int) -> int:
    setup, _, _ = solver.contact.runtime.active_inputs()
    cfg = solver.contact.runtime.cfg
    grace = cfg.contact.grace_transits * setup.h_contact / cfg.properties.c_wave
    return last + 3 + int(grace / DT)


def test_expired_spring_restarts_unloaded(solver: ExplicitSolver) -> None:
    sample(solver, 0, 0.0, 0.0)
    old = sample(solver, 1, 0.0, 1.25 * UM)["stored_contact_energy"]
    # Skip beyond both retention windows. Only the next 0.25 micrometres
    # of closure load the new spring, starting from zero force and depth.
    fresh = sample(solver, _after_grace(solver, 1), 0.0, 1.5 * UM)
    stored = fresh["stored_contact_energy"]
    assert old > 0 and fresh["released_E"] == pytest.approx(old, rel=1e-12, abs=0)
    assert stored == pytest.approx(old, rel=3e-11, abs=0)
    for channel in ("area_remark", "onset_weight_n"):
        assert abs(fresh[channel]) < 3e-11 * stored


def test_initial_overlap_has_no_preload(solver: ExplicitSolver) -> None:
    first = sample(solver, 0, 0.0, 1.25 * UM)
    assert first["n_active"] == first["onset_nohist"] == 4
    assert first["stored_contact_energy"] == 0.0
    check_force(solver, 0.0, 0.0)
    state = solver.contact.runtime.state
    np.testing.assert_allclose(
        list(state.engage["g0"].values()), np.full(4, 0.25 * UM), rtol=1e-11, atol=0
    )
    # Only the additional closure enters the spring law.
    sample(solver, 1, 0.0, 1.5 * UM)
    kn = sum(state.engage["Kn"].values())
    assert kn > 0
    check_force(solver, 0.0, kn * 0.25 * UM)


def test_unresolved_friction_interval_and_retry(solver: ExplicitSolver) -> None:
    # Use exact binary corners and quarter points. Projection roundoff
    # in the plane can exceed the one-ulp crossing and reject the pair
    # before the friction law sees it.
    xy = solver.mesh.coordinates[:, :2]
    grid = np.rint(xy / 0.00025) * 2.0**-12
    u = solver.displacement.values
    u[:2] = (grid - xy).T
    np.testing.assert_array_equal(xy + u[:2].T, grid)

    # One representable step past the plane is too small to resolve
    # the positive contact duration after an open gap of 4 micrometres.
    initial = sample(solver, 0, None, -3.0 * UM)
    assert initial["n_active"] == 0
    saved = solver._checkpoint()
    z = solver.mesh.coordinates[:, 2]
    plane = -max(z[z < 0])
    crossing = np.nextafter(plane, np.inf)
    gap = plane + 3.0 * UM
    assert crossing > plane and gap + (crossing - plane) == gap
    with pytest.raises(ValueError, match="friction onset fraction cannot resolve"):
        sample(solver, 1, None, crossing)
    solver._restore(saved)
    assert not solver.contact.runtime.state.engage["last_active"]
    retry = sample(solver, 1, None, plane + 0.25 * UM)
    assert retry["n_active"] == retry["onset_hist"] == 4
    assert retry["stored_contact_energy"] > 0


@pytest.mark.parametrize("removed", [False, True], ids=["live", "deleted"])
def test_closure_prices_only_lost_support(solver: ExplicitSolver, removed: bool) -> None:
    # Withdraw the query cell at fixed coordinates before the surface
    # rebuild. Only simultaneous loss of the master may book removal.
    loaded = load_with_slip(solver)
    runtime = solver.contact.runtime
    setup, topo, _ = runtime.active_inputs()
    assert topo.adjacency is not None
    deleted = np.flatnonzero((topo.adjacency.el_body == int(setup.forward_pass)) | removed)
    runtime.cells.array[deleted] = 0.0
    runtime.note_deletion(2, deleted)
    release = sample(solver, 3, 0.025 * UM, 1.5 * UM)
    check_force(solver, 0.0, 0.0)
    assert release["sep_events"] == 4 and release["released_Et"] > 0
    # Zero endpoint work leaves only the normal spring's energy change.
    assert release["weight_t_remark"] == 0.0
    assert release["weight_n_remark"] == pytest.approx(release["sep_E"], rel=1e-12, abs=0)
    assert release["deletion_measured"]
    assert release["deact_deletion_n"] == (4 if removed else 0)
    assert release["deact_firm_n"] == release["deact_overlap_n"] == (0 if removed else 4)
    stored = loaded["stored_contact_energy"]
    assert release["sep_E"] + release["released_Et"] == pytest.approx(stored, rel=1e-12, abs=0)
    assert release["deletion_E"] == pytest.approx(stored if removed else 0.0, rel=1e-12, abs=0)

    # Repeating closure and then expiring the pair must both be free.
    for step in (4, _after_grace(solver, 2)):
        idle = sample(solver, step, 0.025 * UM, 1.5 * UM)
        assert idle["sep_events"] == idle["released_Et"] == idle["deletion_E"] == 0
    assert not runtime.state.engage["last_active"] and not runtime.state.rev_last_face


def test_incomplete_release_evidence(solver: ExplicitSolver) -> None:
    from dataclasses import replace

    loaded = load_with_slip(solver)
    rt = solver.contact.runtime
    _, topo, kernels = rt.active_inputs()
    adj = topo.adjacency
    assert adj is not None
    x = solver.mesh.coordinates + solver.displacement.values.T
    bodies = nts.node_body_of(topo, len(x))
    live = np.ones(adj.n_el)
    for ids, reason in (((1, 2, 3), "corners"), ((-1, 1, 2, 3), "negative cell")):
        bad = replace(adj, el_verts=(ids, *adj.el_verts[1:]))
        with pytest.raises(RuntimeError, match=reason):
            nts.DeletionContext(bad, live, [], None, x, bodies)
    with pytest.raises(RuntimeError, match="deleted cell id"):
        nts.DeletionContext(adj, live, [adj.n_el], None, x, bodies)
    with pytest.raises(RuntimeError, match="has shape"):
        nts.DeletionContext(adj, live, [], x[:-1], x, bodies)
    with pytest.raises(RuntimeError, match="coordinates' range"):
        nts.DeletionContext(adj, live, [], None, x[:-1], bodies)
    with pytest.raises(RuntimeError, match="node bodies"):
        nts.DeletionContext(adj, live, [], None, x, bodies + 2)
    # Omit different data for three pairs. Only the fourth has its
    # full projection, but no previous coordinates prove a deletion.
    state = rt.state
    nodes = sorted(state.engage["last_active"])
    a, b, c, _ = nodes
    assert nts._contact_close_pair(
        state, -1, np.zeros_like(x), ContactStepAccum(), kernels=kernels
    ) == (0.0, 0.0)
    del state.engage["w"][a]
    state.slip_normal.pop((b, state.engage["face"][b]))
    state.engage["g0"][c] = 1.0
    state.prev_coords[0] = state.prev_damp_force[0] = None
    rt.cells.array[adj.el_body == bodies[a]] = 0.0
    counts = sample(solver, 3, 0.025 * UM, 1.5 * UM)
    assert counts["deact_transfer_loaded_n"] == counts["deact_unclassified_n"] == 1
    assert counts["deact_overlap_passive_n"] == counts["deact_unevaluated_n"] == 1
    assert not counts["deletion_measured"] and counts["deletion_E"] == 0
    assert counts["sep_E"] + counts["released_Et"] == pytest.approx(
        loaded["stored_contact_energy"], rel=16 * np.finfo(float).eps, abs=0.0
    )


def test_removal_cannot_increase_compression(solver: ExplicitSolver) -> None:
    rt = solver.contact.runtime
    z = solver.mesh.coordinates[:, 2]
    plane = -max(z[z < 0])
    sample(solver, 0, 0.0, 0.0)
    initial = sample(solver, 1, 0.0, np.nextafter(plane + 2.0**-21, 0.0))
    old = dict(rt.state.engage["g"])

    # Prescribe the deeper replacement face at a fixed endpoint. The
    # nearest rounded offset would compress the spring past its old depth.
    solver.displacement.values[2, z < 0] = plane + 2.0**-17
    solver.velocity.values.fill(0.0)
    rt.state.prev_coords[0] = solver.mesh.coordinates + solver.displacement.values.T
    result = rt.evaluate(DT, do_viz=False, step=2, time=2 * DT, removal_event=True)
    assert len(old) == result["n_active"] == 4
    raw = result["pen_max"]
    assert raw == pytest.approx(2.0**-17, rel=1e-14, abs=0)
    for node, depth in old.items():
        offset = rt.state.engage["g0"][node]
        assert raw - (raw - depth) > depth
        assert raw - offset == rt.state.engage["g"][node] <= depth
        assert raw - np.nextafter(offset, 0.0) > depth
    energy = result["stored_contact_energy"] + result["deletion_E"]
    assert energy == pytest.approx(initial["stored_contact_energy"], rel=1e-14, abs=0)


def test_transfer_to_an_occupied_face(solver: ExplicitSolver) -> None:
    stored = load_with_slip(solver)["stored_contact_energy"]
    rt = solver.contact.runtime
    state = rt.state
    setup, _, _ = rt.active_inputs()
    retained = dict(state.slip_stored_E)
    # A stale search hint points to a different, more heavily loaded
    # spring. The selected face keeps its own spring on a collision.
    for node, face in retained:
        source = face + 1
        if setup.forward_pass:
            state.last_master_face[0][node] = source
        else:
            state.rev_last_face[node] = source
        state.slip_history[node, source] = 2 * state.slip_history[node, face]
        state.slip_stored_E[node, source] = 4 * retained[node, face]
    solver.velocity.values.fill(0.0)
    result = rt.evaluate(DT, do_viz=False, step=3, time=3 * DT, removal_event=True)
    assert dict(state.slip_stored_E) == pytest.approx(retained, rel=1e-12, abs=0)
    assert result["stored_contact_energy"] == pytest.approx(stored, rel=1e-12, abs=0)
    removed = pytest.approx(4 * sum(retained.values()), rel=1e-12, abs=0)
    assert result["released_Et"] == removed and result["deletion_E"] == removed


def test_removal_unloads_a_live_pair_once(solver: ExplicitSolver) -> None:
    initial = load_with_slip(solver)["stored_contact_energy"]
    runtime = solver.contact.runtime
    state, energy = runtime.state, runtime.energy_transfers
    solver.velocity.values.fill(0.0)
    # Prescribe a transfer at fixed coordinates. The new face leaves
    # 0.0125 micrometres of compression. With mu = Kt/Kn = 1/2, the
    # retained slip at the Coulomb limit equals that depth.
    kn = sum(state.engage["Kn"].values())
    depth = 0.0125 * UM
    for node in state.engage["g"]:
        state.engage["g0"][node] = 0.5 * UM - depth
    # Nearly opposite normals trigger projection. Its loss is part of
    # the tangential energy drop, so adding it again would double count.
    sine = 2.0**-10
    cosine = np.sqrt(1.0 - sine**2)
    for key, slip in state.slip_history.items():
        state.slip_normal[key] = state.slip_normal[key][2] * np.array([sine, 0.0, -cosine])
        state.slip_history[key] = slip[0] * np.array([cosine, 0.0, sine])

    normal = 0.5 * kn * ((0.5 * UM) ** 2 - depth**2)
    tangent = 0.25 * kn * ((0.025 * UM) ** 2 - depth**2)
    retained = 0.75 * kn * depth**2
    for step in (3, 4):
        diag = runtime.evaluate(DT, do_viz=False, step=step, time=step * DT, removal_event=True)
        assert diag["n_active"] == 4 and diag["fric_dD_sum"] == 0.0
        assert diag["stored_contact_energy"] == pytest.approx(retained, rel=5e-11, abs=0)
        if step == 3:
            assert diag["transport_fallback_n"] == 4
            assert diag["transport_loss"] == pytest.approx(
                0.25 * kn * (0.025 * UM * sine) ** 2, rel=1e-9, abs=0
            )
            assert diag["weight_n_remark"] == pytest.approx(normal, rel=5e-11, abs=0)
            assert diag["weight_t_remark"] == pytest.approx(tangent, rel=5e-11, abs=0)
        else:
            assert diag["deletion_E"] <= 4 * np.spacing(retained)
        runtime.book_step(
            DT, step=step, time=step * DT, initial_energy=initial, n_deleted=1, diag=diag
        )
        assert energy.removed_contact == pytest.approx(normal + tangent, rel=5e-11, abs=0)
        assert energy.fric == 0.0 and abs(energy.artif) <= 8 * np.spacing(initial)


@pytest.mark.parametrize("expired", [False, True])
@pytest.mark.parametrize("channel", ["normal", "tangential"])
def test_removal_rejects_invalid_storage(
    solver: ExplicitSolver, channel: str, expired: bool
) -> None:
    stored = load_with_slip(solver)["stored_contact_energy"]
    runtime = solver.contact.runtime
    solver.velocity.values.fill(0.0)
    saved = solver._checkpoint()
    step = _after_grace(solver, 2) if expired else 3
    normal, tangent = runtime.state.engage["E"], runtime.state.slip_stored_E
    storage = normal if channel == "normal" else tangent
    # Refuse the last pair, after staging the earlier pairs' releases.
    storage[list(storage)[-1]] = -1.0
    before = dict(normal), dict(tangent)
    reason = "invalid removed" if expired else "finite nonnegative"
    with pytest.raises(ValueError, match=f"{reason} {channel} storage"):
        runtime.evaluate(DT, do_viz=False, step=step, time=step * DT, removal_event=True)
    assert runtime.energy_transfers.removed_contact == 0.0
    if runtime.active_inputs()[2].contact_step is not None:
        assert (dict(normal), dict(tangent)) == before
    solver._restore(saved)
    retry = runtime.evaluate(DT, do_viz=False, step=step, time=step * DT, removal_event=True)
    assert retry["deletion_E"] == pytest.approx(stored if expired else 0.0, abs=1e-20)
    assert retry["stored_contact_energy"] == pytest.approx(0.0 if expired else stored, abs=1e-20)


def test_damped_removal_refuses_before_changing_history(interface: tuple[GmshMesh, str]) -> None:
    solver = contact_solver(*interface, True, damping_ratio=0.1)
    load_with_slip(solver)
    rt = solver.contact.runtime
    stored = dict(rt.state.engage["E"]), dict(rt.state.slip_stored_E)
    solver.velocity.values.fill(0.0)
    with pytest.raises(ValueError, match="zero-damping"):
        rt.evaluate(DT, do_viz=False, step=3, time=3 * DT, removal_event=True)
    assert (dict(rt.state.engage["E"]), dict(rt.state.slip_stored_E)) == stored


def test_dormant_spring_at_removal(
    solver: ExplicitSolver, capsys: pytest.CaptureFixture[str]
) -> None:
    # A spring and force map without a live normal episode reach final
    # cleanup. Repeated evaluation warns once and never prices them twice.
    runtime = solver.contact.runtime
    runtime.state.slip_history[0, 0] = np.array([0.25, 0.0, 0.0])
    runtime.state.slip_stored_E[0, 0] = 0.125
    runtime.state.normal_force_prev[0] = {0: np.array([0.0, 0.0, 1.0])}
    for step, released in ((0, 0.125), (0, 0.0), (0, 0.0), (1, 0.0)):
        diag = runtime.evaluate(DT, do_viz=False, step=step, time=step * DT, removal_event=True)
        assert diag["released_Et"] == diag["deletion_E"] == released
        assert diag["stored_contact_energy"] == diag["weight_t_remark"] == 0.0
        assert not runtime.state.slip_history and not runtime.state.normal_force_prev
    assert capsys.readouterr().out.count("called twice in one step") == 1


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("policy", ["retain", "freeze"])
def test_surface_loses_query_nodes(
    interface: tuple[GmshMesh, str], tmp_path: Path, native: bool, policy: str
) -> None:
    mesh, role = interface
    solver = contact_solver(
        mesh, role, native, orphan_node_policy=policy, output_directory=tmp_path
    )
    stored = load_with_slip(solver)["stored_contact_energy"]
    runtime = solver.contact.runtime
    setup, topo, _ = runtime.active_inputs()
    state = runtime.state
    faces = dict(state.engage["face"])
    nodes = sorted(faces)
    body = int(setup.forward_pass)
    assert topo.adjacency is not None and runtime.record is not None
    assert len(nodes) == 4 and stored > 0
    runtime.cells.array[topo.adjacency.el_body == body] = 0.0
    assert runtime.refresh_surface(step=3, report=print, time=2 * DT)
    assert not runtime.refresh_surface(step=3, report=print, time=2 * DT)
    rows = runtime.record.rows["lifecycle"]
    if policy == "retain":
        assert set(nodes) <= topo.retained_slaves[body].keys()
        assert dict(state.engage["face"]) == faces and len(state.slip_history) == 4
        assert not rows and runtime.energy_transfers.removed_contact == 0.0
        return
    assert not topo.retained_slaves[body] and len(rows) == 1
    expected = [[3, n, int(setup.reverse_pass), 2, faces[n]] for n in nodes]
    np.testing.assert_array_equal(rows[0][:, :5], expected)
    assert not state.engage["face"] and not state.slip_history and not state.gap_prev
    assert not state.rev_last_face and not state.rev_entry_normal
    assert np.all(state.last_master_face[0][nodes] == -1)
    assert np.all(state.last_master_xieta[0][nodes] == 0.0)
    assert runtime.energy_transfers.removed_contact == pytest.approx(stored, rel=2e-12, abs=0)


def test_surface_release_rollback_and_retry(solver: ExplicitSolver) -> None:
    loaded = load_with_slip(solver)
    runtime = solver.contact.runtime
    setup, topo, _ = runtime.active_inputs()
    assert topo.adjacency is not None
    master = topo.adjacency.el_body == int(setup.reverse_pass)
    assert master.sum() == 1
    original = dict(runtime.state.engage["face"])
    assert len(original) == 4 and loaded["stored_contact_energy"] > 0
    saved = solver._checkpoint()
    for attempt in range(2):
        runtime.cells.array[master] = 0.0
        assert runtime.refresh_surface(step=3, report=print, time=2 * DT)
        assert not runtime.state.engage["face"] and not runtime.state.slip_history
        assert not runtime.refresh_surface(step=3, report=print, time=2 * DT)
        assert runtime.energy_transfers.removed_contact == pytest.approx(
            loaded["stored_contact_energy"], rel=2e-12, abs=0
        )
        if attempt == 0:
            solver._restore(saved)
            assert np.all(runtime.cells.array == 1.0)
            assert dict(runtime.state.engage["face"]) == original
            assert runtime.energy_transfers.removed_contact == 0.0


def test_pair_normal_work_rows(
    solver: ExplicitSolver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    runtime = solver.contact.runtime
    runtime.cfg = replace(runtime.cfg, debug=replace(runtime.cfg.debug, residue_dump_step=2))
    load_with_slip(solver)
    (path,) = tmp_path.glob("residue_dump_step*.txt")
    assert path.name == "residue_dump_step2.txt"
    header, *rows, total = path.read_text().splitlines()
    assert header.startswith("pass node face old_face r_weight")
    assert len(rows) == 4 and total.startswith("# pairs=4 ")
    direction = "rev" if runtime.cfg.contact.role == "plate_slave" else "fwd"
    for row in rows:
        mode, *fields = row.split()
        assert mode == direction
        values = np.array(fields[:13], dtype=float)
        assert np.isfinite(values).all()
        old_force, new_force, old_gap, new_gap = values[7:11]
        assert min(old_force, new_force, old_gap, new_gap) > 0.0
        assert values[6] == pytest.approx(
            0.5 * (old_force + new_force) * (new_gap - old_gap), rel=3e-6
        )


def test_joint_removal_requires_matching_deletion_and_consumes_one_endpoint(
    solver: ExplicitSolver,
) -> None:
    diag = load_with_slip(solver)
    stored = diag["stored_contact_energy"]
    rt = solver.contact.runtime
    rt.publish(diag)
    # The fixture retains orphan inertia. The first body supplies
    # either the master faces (release) or the query nodes (retain).
    releases = rt.active_inputs()[0].forward_pass
    removed = solver.bodies == 0
    end = 3 * DT
    with pytest.raises(ValueError, match="clock"):
        rt.begin_topology_motion(endpoint_step=3, endpoint_time=np.nan, completed_dt=DT)
    with pytest.raises(ValueError, match="interval"):
        rt.begin_topology_motion(endpoint_step=3, endpoint_time=end, completed_dt=-DT)
    with pytest.raises(ValueError, match="mask"):
        rt.begin_topology_motion(
            endpoint_step=3, endpoint_time=end, completed_dt=DT, joint_removal=removed[:-1]
        )

    motion = rt.begin_topology_motion(
        endpoint_step=3, endpoint_time=end, completed_dt=DT, joint_removal=removed.copy()
    )

    def finish(step: int) -> None:
        rt.finish_topology_motion(
            motion, endpoint_step=step, endpoint_time=end, completed_dt=DT, monitor=print
        )

    with pytest.raises(RuntimeError, match="nested"):
        rt.begin_topology_motion(endpoint_step=3, endpoint_time=end, completed_dt=DT)
    with pytest.raises(RuntimeError, match="clock"):
        finish(2)
    with pytest.raises(RuntimeError, match="approved"):
        finish(3)
    rt.cells.array[removed] = 0.0
    with pytest.raises(RuntimeError, match="confirmed"):
        finish(3)
    rt.note_deletion(2, np.flatnonzero(removed))
    assert rt.refresh_surface(step=3, report=print, time=end)
    finish(3)
    loss = rt.energy_transfers.removed_contact
    assert stored > 0
    assert loss == pytest.approx(stored if releases else 0.0, rel=1e-11, abs=1e-20)
    with pytest.raises(RuntimeError, match="token"):
        finish(3)
    with pytest.raises(ValueError, match="positive"):
        rt.evaluate(0.0, do_viz=False, step=3, time=end)
    with pytest.raises(RuntimeError, match="clock"):
        rt.evaluate(DT, do_viz=False, step=4, time=end)
    u = solver.displacement.values
    before = u.copy()
    u[0, 0] = np.nan
    with pytest.raises(FloatingPointError, match="non-finite contact topology"):
        rt.evaluate(DT, do_viz=False, step=3, time=end)
    u[:] = before
    u[0] += UM
    with pytest.raises(RuntimeError, match="geometry moved"):
        rt.evaluate(DT, do_viz=False, step=3, time=end)
    u[:] = before
    cached = rt.evaluate(DT, do_viz=False, step=3, time=end)
    assert cached["stored_contact_energy"] + loss == pytest.approx(stored, rel=1e-11, abs=0)
    assert rt._topology_endpoint is None and rt.energy_transfers.removed_contact == loss


def test_invalid_contact_endpoint_does_not_replace_history(solver: ExplicitSolver) -> None:
    from functools import partial
    from unittest.mock import patch

    runtime = solver.contact.runtime
    state = runtime.state
    u = solver.displacement.values
    for step in (0, 1):
        previous = state.prev_coords[0]
        u[0, 0] = np.nan
        with pytest.raises(FloatingPointError, match="non-finite"):
            runtime.evaluate(DT, do_viz=False, step=step, time=step * DT)
        assert state.prev_coords[0] is previous
        u[0, 0] = 0.0
        if step == 0:
            with patch(
                "imppy.contact.runtime.compute_node_to_segment_contact",
                partial(nts.compute_node_to_segment_contact, book_damping=False),
            ):
                assert sample(solver, 0, 0.0, 0.0)["damp_work"] == 0
            assert state.prev_damp_force[0] is None
            np.testing.assert_array_equal(state.prev_coords[0], solver.mesh.coordinates)
    u[0, 0] = UM
    with pytest.raises(ValueError, match="zero-displacement"):
        runtime.evaluate(DT, do_viz=False, step=1, time=DT, removal_event=True)
    np.testing.assert_array_equal(state.prev_coords[0], solver.mesh.coordinates)


def test_prescribed_contact_endpoints(solver: ExplicitSolver) -> None:
    from functools import partial

    runtime = solver.contact.runtime
    setup, topo, kernels = runtime.active_inputs()
    x = setup.ref_coords
    zero = np.zeros_like(x)
    evaluate = partial(
        nts._compute_node_to_segment_contact_impl,
        runtime.displacement,
        runtime.velocity,
        DT,
        setup=setup,
        state=runtime.state,
        topo=topo,
        contact_force_vec=runtime.force,
        contact_history_force_vec=runtime.history_force,
        penH1=None,
        maskH1=None,
        reactH1=None,
        mlump_arr=runtime.mass,
        active_node_mask=None,
        cfg=runtime.cfg,
        step=0,
        kernels=kernels,
    )
    with pytest.raises(ValueError, match="cur_coords shape"):
        evaluate(zero, cur_coords=x[:-1], t_now=0.0)
    with pytest.raises(ValueError, match="t_now"):
        evaluate(zero, cur_coords=x)
    if kernels.contact_step is None:
        for bad in (x[:-1], np.full_like(x, np.nan)):
            with pytest.raises(ValueError, match="previous contact endpoint"):
                evaluate(zero, previous_coordinates=bad, t_now=0.0)
        with pytest.raises(ValueError, match="zero-displacement"):
            evaluate(np.ones_like(x), t_now=0.0, removal_event=True)
    evaluate(zero, t_now=0.0)
    np.testing.assert_array_equal(solver.contact.force, 0.0)


def test_partition_reference_geometry_matches_scalar_fallback(
    interface: tuple[GmshMesh, str],
) -> None:
    from unittest.mock import patch

    from imppy.contact.distributed import surface

    mesh, role = interface
    setup, topo, _ = contact_solver(mesh, role, False).contact.runtime.active_inputs()
    adj = topo.adjacency
    assert adj is not None
    # Startup face order can differ from adjacency after a loop reversal.
    f = int(np.flatnonzero(adj.body == 1)[0])
    topo.bullet_surf_faces[:] = [list(reversed(adj.loops[f][0]))]
    initial = [{}, {adj.keys[f]: 0}]
    rows = list(surface._reference_side_geometry(adj, topo, setup, initial))
    assert len(rows) == np.count_nonzero(adj.owners >= 0) > 0
    with patch.object(surface, "polygon_normals_newell", side_effect=FloatingPointError) as fault:
        reference = list(surface._reference_side_geometry(adj, topo, setup, initial))
    fault.assert_called()
    for current, scalar in zip(rows, reference, strict=True):
        for value, expected in zip(current, scalar, strict=True):
            np.testing.assert_allclose(
                np.asarray(value), np.asarray(expected), rtol=2e-14, atol=1e-18
            )
