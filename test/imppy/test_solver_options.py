"""Configuration, operator choices and diagnostics on a two-cell mesh."""

import io
import re
from dataclasses import replace
from pathlib import Path
from unittest.mock import DEFAULT, patch

import numpy as np
import numpy.typing as npt
import pytest
from _contact_fixture import contact_from_config
from _mesh_fixture import COMM, configuration, mesh_fixture, run, set_full_damage

from imppy.config import Config
from imppy.contact.distributed.solver import DistributedContactStats
from imppy.contact.features import ContactFeatureRefused
from imppy.geometry.generate import target_layers
from imppy.geometry.mesh import GmshMesh
from imppy.reporting import event_timers
from imppy.reporting.diagnostics import EqvPlastStrainProbe
from imppy.solver import ExplicitSolver
from imppy.tools import contact_capture


@pytest.mark.parametrize(
    ("section", "setting", "value", "reason"),
    [
        ("kernels", "force_integrator", "native_point", "requires execution.use_cpp=true"),
        ("kernels", "mass_assembly", "direct", "mass_assembly=direct requires"),
        ("contact", "bipenalty", True, "nodal contact requires bipenalty=false"),
        ("contact", "forward_slave_zone", "tip", "forward_slave_zone"),
        ("contact", "kn_mode", "global", "volume-based nodal contact"),
        ("contact", "cap_mode", "traction", "cap_mode"),
        ("parallel", "mpi_contact_mode", "replicated", "mpi_contact_mode must be"),
        ("output", "capture", [[2, 1]], "contact_diagnostics"),
        ("contact", "role", "both", "one owning direction"),
        ("contact", "expose_interior", False, "expose_interior"),
        ("contact", "overlap_offset", False, "overlap_offset"),
        ("contact", "face_hysteresis", 1.0, "face_hysteresis"),
        ("contact", "pen_target_fraction", 1.0, "pen_target_fraction"),
        ("model", "var_order", 2, "vertex-only"),
        ("model", "irs_order", 3, "irs_order"),
        ("model", "irs_order", 0, "native kernels"),
        ("regularization", "hourglass_control", "physical", "one-point"),
        ("thermal", "dilatation", True, "requires model.thermal.enable"),
        ("thermal", "theta_max", 1.0, "strictly below"),
        ("time", "dt_growth", 1.01, "nonincreasing"),
        ("time", "dt_acc_budget", 0, "positive energy"),
        ("time", "cfl_safety", 1.0, "cfl_safety"),
        ("limits", "cell_jacobian_max_depth", 9, "cell_jacobian_max_depth"),
        ("limits", "element_deletion_min_failed_points", 0, "min_failed_points"),
        ("limits", "eqp_hardening_cap", 1.0, "must be null"),
        ("distortion", "dc_cell", True, "dc_mode"),
        ("distortion", "corner_force", True, "dc_mode"),
        ("distortion", "dc_r", 1, "dc_r_act"),
        ("distortion", "corner_force_beta", 1e308, "finite"),
        ("distortion", "enable_geometric_erosion", True, "damage-enabled"),
        ("distortion", "geometric_erosion_j_min", 1, "erosion.geometric.j_min"),
        ("distortion", "erode_folded_bullet_cells", True, "requires erosion.geometric.enable"),
        ("solvers", "pgs_dc_relaxation", 2.0, "strictly between"),
        ("solvers", "dc_cell_max_passes", 0, "cell_max_passes"),
        ("solvers", "pgs_kin_max_sweeps", 0, "kin.max_sweeps"),
        ("solvers", "pgs_rtol", 0.0, "convergence bound"),
        ("solvers", "pgs_dbl_eps", 0.0, "pgs_dbl_eps"),
        ("solvers", "pgs_fe_factor", 0.5, "solvers.fe_factor"),
        ("parallel", "contact_query_batch", 0, "contact.query_batch"),
        ("parallel", "contact_peer_window", 0, "max_concurrent_messages"),
        ("parallel", "contact_balance_interval", -1, "contact.balance_interval"),
        ("parallel", "contact_reply_threads", 0, "contact.reply_threads"),
        ("parallel", "contact_lend_bytes", -1, "min_request_bytes"),
        ("parallel", "constitutive_core_lending", "lend", "parallel.lending.contact"),
        ("parallel", "partition", "gp", "requires parallel.use_mpi"),
        ("parallel", "partition_edges", "shared_vertices", "requires parallel.partition"),
        ("parallel", "partition_bullet_front", 1.0, "needs parallel.partition.gp.bullet_weight"),
        ("parallel", "partition_focus_weight", 0.5, "cost factors"),
        ("parallel", "partition_focus_weight", 1.5, "gp partition"),
        ("parallel", "partition_classes", "projectile", "requires parallel.partition"),
        ("parallel", "partition_classes", "projectile,projectile", "distinct classes"),
        ("runtime", "gc_policy", "freeze_periodic", "needs execution.gc.refreeze_steps"),
        ("runtime", "gc_refreeze_steps", 3, "applies only"),
        ("debug", "residue_dump_step", -2, "residue_dump_step"),
        ("output", "mon_every", 0, "mon_every"),
        ("output", "event_timers", -1, "event capacity"),
        ("output", "vtkhdf_gzip", 10, "output.vtk.gzip"),
        ("output", "capture", [[0, 0]], "step >= 1"),
        ("output", "capture", [[1, 0], [1, 0]], "twice"),
        ("output", "capture", False, "got bool"),
        ("output", "capture", [[1, True]], "integer pairs"),
        ("output", "console", "debug", "standard"),
        ("output", "threads", 0, "threads must be"),
        ("time", "t_end", None, "got null"),
        ("time", "t_end", True, "got the boolean"),
        ("time", "t_end", "1.0", "got str"),
        ("time", "t_end", float("inf"), "finite"),
        pytest.param("time", "t_end", 10**400, "finite", id="out-of-range-integer"),
        ("time", "contact_cfl", 1.1, "must be <="),
        ("limits", "enable_element_deletion", True, "requires"),
        ("geometry", "nz_plate", 0, "element count"),
        ("geometry", "core_fraction", 1.0, "FRACTION"),
        ("geometry", "probe_z", 0.01, "no deeper"),
        ("geometry", "probe_x0", 0.1, "probe cylinder"),
        ("geometry", "refinement_zones", [], "at least one zone"),
        ("geometry", "refinement_zones", [{}], "contain exactly"),
        ("geometry", "refinement_zones", [dict(x=0, y=0, r_factor=1, h_factor=1)], "h_factor"),
        ("scenario", "v_bullet", 0, "finite and > 0"),
        ("scenario", "bullet_mass_override", -1.0, "finite and > 0"),
        ("scenario", "bullet_mass_override", 1.0, "rigid-body"),
        ("geometry", "nz_hemi_bullet", 1, "must be >= 2"),
        ("geometry", "ntheta_bullet", 5, "must be >= 6"),
        ("distortion", "enable_dc_impulse", True, "derived"),
        ("parallel", "contact_core_lending", "lend", "between 2"),
        ("model", "constitutive_model", "unknown", "constitutive_model"),
        ("limits", "validity_j_min", 0.0, "j_gp_abort < limits.report.validity_j_min"),
        ("limits", "j_inv_min", 0.0, "finite positive"),
        ("limits", "j_comp_min", 1.5, "j_comp_min <= limits.report.validity"),
        ("limits", "sigma_gp_abort", 1.0, "sigma_gp_abort < limits.report.validity"),
    ],
)
def test_internal_settings_rejected(section: str, setting: str, value: object, reason: str) -> None:
    with pytest.raises(ValueError, match=re.escape(reason)):
        configuration(COMM, **{section: {setting: value}})


@pytest.mark.parametrize(
    ("section", "values", "reason"),
    [
        ("output", dict(capture=[[1, 0]]), "serial-only"),
        ("debug", dict(residue_dump_step=0), "serially"),
        ("debug", dict(opposite_overlap=True), "serially"),
        ("kernels", dict(use_cpp=False), "explicit Python"),
        (
            "parallel",
            dict(contact_core_lending="lend", contact_reply_threads=2, contact_lend_bytes=0),
            "min_request_bytes",
        ),
        (
            "parallel",
            dict(partition="gp", partition_focus_weight=2, partition_focus_radius=0),
            "focus_radius",
        ),
        (
            "parallel",
            dict(partition="gp", partition_classes="projectile", partition_bullet_weight=2),
            "replaces cost factors",
        ),
        ("parallel", dict(threads_per_rank=0), "threads_per_rank"),
        ("scenario", dict(rigid_bullet=True), "serial-only"),
    ],
)
def test_incompatible_mpi_settings(section: str, values: dict, reason: str) -> None:
    options: dict[str, dict] = dict(parallel=dict(use_mpi=True), kernels=dict(use_cpp=True))
    options.setdefault(section, {}).update(values)
    with pytest.raises(ValueError, match=reason):
        configuration(COMM, **options)


@pytest.mark.parametrize(
    ("section", "values", "reason"),
    [
        ("thermal", dict(enable=True, melt_policy="damage"), "requires model.damage"),
        ("thermal", dict(enable=True), "own temperature"),
        ("model", dict(constitutive_model="hyper"), "hypo path"),
        ("model", dict(stress_rate="jaumann"), "GN polar"),
        ("limits", dict(element_deletion_min_failed_points=2), "8 points"),
    ],
)
def test_incompatible_material_modes(section: str, values: dict, reason: str) -> None:
    options: dict[str, dict] = dict(
        kernels=dict(use_cpp=True),
        model=dict(irs_order=0),
        regularization=dict(hourglass_control="material"),
    )
    options.setdefault(section, {}).update(values)
    with pytest.raises(ValueError, match=reason):
        configuration(COMM, **options)


@pytest.mark.parametrize(
    ("profile", "seat", "thickness", "bottom", "upper", "height"),
    [
        ("two_flange", None, 2, 0, 14, 16),
        ("four_flange", None, 2, 0, 24, 26),
        ("four_flange", "centered", 2, -2, 16, 22),
        ("four_flange", "inner_flange", 2, -3, 14, 22),
        ("four_flange", "centered", 4, -1, 16, 22),
        ("four_flange", "inner_flange", 4, -1, 16, 22),
    ],
)
def test_assembly_layer_stack(
    profile: str, seat: str | None, thickness: int, bottom: int, upper: int, height: int
) -> None:
    """Compare plate positions and occupied lengths in millimetres."""
    assembly = dict(
        bushing_profile=profile,
        shaft_length=0.010,
        flange_thickness=0.001,
        flange_pair_gap=0.004,
        centers=[[0.0, 0.0]],
    )
    if seat:
        assembly["plate_seating"] = seat
    cfg = configuration(
        geometry=dict(target="assembly", plate_lx=0.08, plate_ly=0.08, plate_t=thickness / 1000),
        assembly=assembly,
    )
    plan = target_layers(cfg)
    z = 1000 * np.array(plan.levels)
    dz = np.diff(z)
    assert np.all(dz > 0)
    assert cfg.assembly.height(cfg.geometry.plate_t) * 1000 == pytest.approx(height)
    np.testing.assert_allclose(
        [z[0], z[plan.kinds.index("plate_lower")], z[plan.kinds.index("plate_upper")], z[-1]],
        [bottom, 0, upper, bottom + height],
        rtol=0,
        atol=1e-12,
    )
    # Plates surround the post in a seated pair, but cover the core
    # when mounted outside the two end faces.
    plates = 2 * thickness
    flanges, shaft = (2, 10) if profile == "two_flange" else (4, 18)
    expected = {
        "outer": [plates, 0, 0],
        "annular": [plates, flanges, 0],
        "core": [plates if seat is None else 0, flanges, shaft],
    }
    assert plan.occupancy.keys() == expected.keys()
    for zone, material in plan.occupancy.items():
        regions = np.asarray(material, dtype=object)
        length = [dz[regions == key].sum() for key in ("plate", "flange", "shaft")]
        np.testing.assert_allclose(length, expected[zone], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        (dict(bushing_profile="unknown"), "bushing_profile"),
        (dict(plate_seating="loose"), "plate_seating"),
        (dict(shaft_radius=0.010, flange_radius=0.010), "shaft_radius"),
        (dict(nz_flange=0), "nz_flange"),
        (dict(centers=[]), "at least one"),
        (dict(centers=[[0.03, 0.0]], flange_radius=0.01), "fit strictly inside"),
        (dict(centers=[[-0.01, 0.0], [0.01, 0.0]], flange_radius=0.01), "must not overlap"),
        (
            dict(bushing_profile="four_flange", plate_seating="centered", flange_pair_gap=0.001),
            "flange_pair_gap",
        ),
    ],
)
def test_invalid_assembly_fit(settings: dict, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        configuration(
            geometry=dict(target="assembly", plate_lx=0.08, plate_ly=0.08, plate_t=0.002),
            assembly=settings,
        )


@pytest.mark.parametrize("domain", ["contact", "constitutive", "regncontrol"])
def test_missing_native_domain(domain: str) -> None:
    import importlib.util
    from importlib.machinery import ModuleSpec

    missing = f"imppy.{domain}.cpp._{domain}_cpp"
    find_spec = importlib.util.find_spec

    def installed(name: str) -> ModuleSpec | None:
        return None if name == missing else find_spec(name)

    with patch.object(importlib.util, "find_spec", installed):
        with pytest.raises(ValueError, match=f"imppy/{domain}/cpp.*make native"):
            configuration(kernels=dict(use_cpp=True))


def _free_motion(cfg: Config, mesh: GmshMesh, velocity: npt.NDArray[np.float64]) -> ExplicitSolver:
    return ExplicitSolver(
        cfg,
        mesh,
        fixed_boundary=None,
        initial_velocity=velocity,
        contact=False,
        maximum_dt=1e-9,
        monitor=io.StringIO(),
    )


def _shear(integrator: str, assembly: str) -> tuple[npt.NDArray[np.float64], ...]:
    cfg: Config = configuration(
        kernels=dict(use_cpp=True, force_integrator=integrator, mass_assembly=assembly)
    )
    assert cfg.effective_force_integrator == integrator
    assert cfg.kernels.mass_assembly == assembly
    with mesh_fixture(cfg=cfg) as mesh:
        velocity = np.zeros_like(mesh.coordinates)
        velocity[:, 0] = 1000 * mesh.coordinates[:, 1]
        initial = velocity.T.ravel()
        solver = _free_motion(cfg, mesh, initial)
        mass = solver.mass.array.copy()
        momentum = (mass * initial).reshape(3, -1).sum(axis=1)
        run(solver, 3e-9, budget=4)
        assert solver.step == 3
        assert solver.contact.runtime.kernels is None
        np.testing.assert_array_equal(solver.contact.force, 0.0)
        final = solver.velocity.vec.NumPy().copy()
        assert np.linalg.norm(final - initial) > 1e-9
        np.testing.assert_allclose(
            (mass * final).reshape(3, -1).sum(axis=1), momentum, rtol=1e-12, atol=1e-18
        )
        return mass, final, solver.displacement.vec.NumPy().copy()


@pytest.fixture(scope="module")
def symbolic_shear() -> tuple[npt.NDArray[np.float64], ...]:
    return _shear("symbolic", "matrix")


@pytest.mark.parametrize(
    ("integrator", "assembly"),
    [
        ("native_vector", "matrix"),
        ("native_point", "matrix"),
        ("native_table", "matrix"),
        ("symbolic", "direct"),
    ],
)
def test_assembly_matches_symbolic(
    integrator: str, assembly: str, symbolic_shear: tuple[npt.NDArray[np.float64], ...]
) -> None:
    actual = _shear(integrator, assembly)
    for result, reference in zip(actual, symbolic_shear, strict=True):
        np.testing.assert_allclose(
            result, reference, rtol=2e-11, atol=1e-13 * np.max(np.abs(reference))
        )


@pytest.mark.parametrize("handling", ["restore", "invalidate"])
def test_failed_contact_is_terminal(tmp_path: Path, handling: str) -> None:
    cfg: Config = configuration()
    with mesh_fixture(cfg=cfg) as mesh:
        solver = ExplicitSolver(
            cfg,
            mesh,
            fixed_boundary=None,
            monitor=io.StringIO(),
            failure_handling=handling,
            output_directory=tmp_path,
        )
        assert solver.failure_handling == handling
        runtime = solver.contact.runtime
        assert runtime.capture_log is None and runtime.capture_status() is None
        with runtime.failure_boundary(phase="trial", step=solver.step, time=solver.time):
            raise ContactFeatureRefused("invalid test surface")
        failure = runtime.failure
        assert failure is not None
        assert not failure["accounting_complete"] and failure["step"] == solver.step
        assert failure["detail"] == "invalid test surface" and failure["phase"] == "trial"
        assert runtime.failure_run_status == "ABORTED_ERROR"
        with (
            pytest.raises(RuntimeError, match="after a recorded failure"),
            runtime.failure_boundary(phase="retry", step=0, time=0.0),
        ):
            pytest.fail("entered a failed contact runtime")
        assert runtime.failure is failure


@pytest.mark.parametrize("reverse", [False, True])
def test_contact_publication(tmp_path: Path, reverse: bool) -> None:
    role = "plate_slave" if reverse else "bullet_slave"
    requested = [[2, i] for i in range(16)]
    cfg: Config = configuration(
        contact=dict(role=role), output=dict(contact_diagnostics=True, capture=requested)
    )
    with mesh_fixture(cfg=cfg, interior=not reverse, reverse_interior=reverse) as mesh:
        solver = contact_from_config(cfg, mesh, tmp_path)
        row = run(solver, 2e-8, budget=12)
        assert row["stored_contact_energy"] > 0
        runtime = solver.contact.runtime
        status = runtime.capture_status()
        assert status is not None and runtime.capture_log is not None
        assert status["requested"] == requested and status["steps"] == [1, 2]
        assert not status["missing_steps"] and not status["failed"]
        assert [s for s, _, _ in status["written"]] == [1, 2]
        record = runtime.record
        assert record is not None
        record.write()
        with np.load(record.path, allow_pickle=False) as report:
            # The last evaluation closes pending work without advancing.
            assert report["meta"][0] == solver.step + 1
            assert report["meta"][-1] == 1
            assert report["admit_normal"].shape[0] > 0
            np.testing.assert_allclose(
                np.linalg.norm(report["admit_normal"], axis=1), 1.0, atol=1e-13
            )
        for step, consumed, dump in status["written"]:
            _check_dump(Path(record.path).parent / dump, step, consumed, status["run_id"])
        snapshot, _ = contact_capture.read_state(runtime.state)
        replay = contact_capture.build_state(snapshot)
        restored, exports = contact_capture.read_state(replay)
        assert exports == 0
        expected = contact_capture.state_arrays(snapshot, "end")
        observed = contact_capture.state_arrays(restored, "end")
        assert expected.keys() == observed.keys()
        for key in expected:
            np.testing.assert_array_equal(observed[key], expected[key], err_msg=key)
        assert replay.normal_force_prev
        replay.normal_force_prev.clear()
        assert runtime.state.normal_force_prev

        # Purging a frozen topology must only drop reconstructible caches.
        _, topology, _ = runtime.active_inputs()
        marker = contact_capture.NativeObject("projection")
        static = {"raw": [marker], "indices": [1, 2]}
        from imppy.contact.setup import ReferenceGeometryChecks

        checks = ReferenceGeometryChecks((marker,), frozenset())
        frozen = replace(
            topology, fast_static=[static], feature_cache={}, reference_checks=[checks]
        )
        # The unpickler substitutes placeholders for live native handles.
        with patch.dict(frozen.feature_cache, {(1, "test"): (marker,)}):
            assert contact_capture.purge_native(frozen) == [
                "fast_static.raw",
                "feature_cache.(1, 'test')",
                "reference_checks",
            ]
            assert frozen.feature_cache == {} and frozen.reference_checks == [None]
        assert static == {"indices": [1, 2]}
        frozen.fast_static.append({"lost": marker})
        with pytest.raises(ValueError, match="not a rebuilt cache"):
            contact_capture.purge_native(frozen)


def _check_dump(path: Path, step: int, consumed: int, run_id: str) -> None:
    with np.load(path, allow_pickle=False) as arrays:
        assert arrays["step"][0] == step and arrays["consumed"][0] == consumed
        assert arrays["run_id"][0] == run_id
        np.testing.assert_array_equal(arrays["nodes"], np.arange(16))


def test_momentum_accepts_constraint_impulses_once() -> None:
    cfg: Config = configuration()
    with mesh_fixture(cfg=cfg) as mesh:
        account = ExplicitSolver(
            cfg, mesh, fixed_boundary=None, contact=False, monitor=io.StringIO()
        ).momentum
        impulses = np.array([[1.0, 0.0, 0.0], [0.0, -2.0, 0.0]])
        inverse = np.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        account.kin_impulses(impulses, inverse)
        np.testing.assert_array_equal(account.pending_support[0], [-1.0, 0.0, 0.0])
        np.testing.assert_array_equal(account.pending_contact, [-1.0, 2.0, 0.0])
        np.testing.assert_array_equal(account.contact, 0.0)
        assert account.pending_scale == 3.0
        account.accept()
        np.testing.assert_array_equal(account.contact, [-1.0, 2.0, 0.0])
        np.testing.assert_array_equal(account.support[0], [-1.0, 0.0, 0.0])
        np.testing.assert_array_equal(account.pending_contact, 0.0)
        np.testing.assert_array_equal(account.pending_support, 0.0)
        assert account.pending_scale == 0.0


@pytest.mark.parametrize("native", [False, True])
def test_removal_with_contact_disabled(native: bool) -> None:
    cfg: Config = configuration(
        kernels=dict(use_cpp=native), limits=dict(enable_damage=True, enable_element_deletion=True)
    )
    with mesh_fixture(cfg=cfg) as mesh:
        translation = np.array([2.0, -1.0, 0.0])
        initial = np.repeat(translation, len(mesh.coordinates))
        solver = _free_motion(cfg, mesh, initial)
        # Prescribe failure in just the unit-millimetre cube. Its eight
        # nodes lose physical support while retaining numerical inertia.
        set_full_damage(solver, 0)
        runtime = solver.contact.runtime
        with patch.object(runtime, "refresh_surface", wraps=runtime.refresh_surface) as refresh:
            row = run(solver, 3e-9, budget=4)
        refresh.assert_called_once()
        assert runtime.exterior_faces() is None and runtime.kernels is None
        assert row["stored_contact_energy"] == 0.0
        np.testing.assert_array_equal(solver.contact.force, 0.0)
        mass = solver.mass
        audit = mass.audit(solver.velocity.vec.NumPy())
        expected = 1e-9 * cfg.properties.plate.rho
        assert audit["removed_physical_mass"] == pytest.approx(expected, rel=2e-12, abs=0)
        momentum = audit["removed_physical_momentum"]
        assert isinstance(momentum, list) and len(momentum) == 3
        np.testing.assert_allclose(momentum, expected * translation, rtol=2e-12, atol=1e-18)
        nodes = mesh.coordinates[:, 2] >= 0
        assert np.count_nonzero(nodes) == 8
        np.testing.assert_array_equal(mass.physical.reshape(3, -1)[:, nodes], 0.0)
        assert np.all(mass.array > 0) and np.all(mass.physical.reshape(3, -1)[:, ~nodes] > 0)


def test_strain_probe_callback() -> None:
    weights, strain = np.array([1.0, 3.0]), np.zeros(2)
    for volume in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="probe volume"):
            EqvPlastStrainProbe(weights, strain, volume)

    def refresh() -> None:
        strain[:] = [0.125, 0.375]

    probe = EqvPlastStrainProbe(weights, strain, 4.0, refresh=refresh)
    with pytest.raises(ValueError, match="integration callback"):
        probe.evaluate(integrate=None)
    with pytest.raises(RuntimeError, match="prepared reference integral"):
        probe.local_numerator()
    assert probe.evaluate(integrate=np.dot) == 0.3125
    with pytest.raises(RuntimeError, match="invalid"):
        probe.from_numerator(-1.0)


def test_strain_probe_prepared_and_direct_agree() -> None:
    from imppy.reporting.diagnostics import mean_probe_eqv_plast_strain
    from imppy.reporting.monitoring import EqvPlastStrainIntegral

    cfg = configuration()
    with mesh_fixture(cfg=cfg) as mesh:
        solver = _free_motion(cfg, mesh, np.zeros(mesh.coordinates.size))
        strain = solver.material.history.eqp.vec.NumPy()
        weights = np.arange(1, len(strain) + 1, dtype=float)
        selected = weights <= 2
        integral = EqvPlastStrainIntegral(solver, weights * selected)

        def direct() -> float:
            return mean_probe_eqv_plast_strain(
                mesh,
                strain,
                selected,
                weights,
                integrate=lambda values, _: np.sum(values),
                coefficient_function=np.asarray,
            )

        for value in (0.25, 0.5):

            def refresh(value: float = value) -> None:
                strain.fill(4)
                strain[:2] = [0, value]

            probe = EqvPlastStrainProbe(
                mesh, strain, 3, prepared_integral=integral, refresh=refresh
            )
            assert probe.evaluate(integrate=None) == direct() == 2 * value / 3
        selected.fill(False)
        with pytest.raises(RuntimeError, match="probe volume"):
            direct()


def test_event_timer_capacity(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="capacity"):
        event_timers.EventTimers(0)
    timers = event_timers.EventTimers(1)
    timers.begin_step(4)
    timers.phase("work", 0, 100, 200)
    timers.close(event_timers.OUTCOME_FAILED)  # No decision yet.
    timers.begin_step(4)
    timers.phase("work", 0, 2, 5)
    timers.decide(True, 4)
    timers.phase("work", 5, 12, 13)
    # One label is already taken. Two more than fit go to "other".
    for i in range(event_timers.LABEL_CAPACITY + 1):
        timers.phase(str(i), 0, 3, 5)
    stats = DistributedContactStats(search_seconds=1.0)
    for stage, increment in (("begin", 0.125), ("finish", 0.5)):
        timers.stats_open(stats)
        stats.search_seconds += increment
        timers.stats_close(stats, stage)
    timers.close(event_timers.OUTCOME_FAILED)
    timers.begin_step(5)
    timers.decide(True, 5)
    timers.phase("work", 0, 100, 200)
    timers.close(event_timers.OUTCOME_COMMIT)
    timers.begin_step(6)
    timers.phase("work", 1, 3, 4)
    timers.decide(False, 6)
    timers.phase("work", 4, 5, 8)
    timers.close(event_timers.OUTCOME_COMMIT)

    path = tmp_path / "events.npz"
    timers.write(path)
    meta, data = event_timers.read(path)
    assert (meta["undecided"], meta["events"], meta["dropped"]) == (1, 1, 1)
    assert meta["phase_timing_labels"][-1] == "other"
    assert meta["phase_timing_components"] == ["call_count", "local_work_ns", "collective_wait_ns"]
    np.testing.assert_array_equal(data["event_headers"][:, :2], [[4, meta["outcomes"]["failed"]]])
    np.testing.assert_array_equal(data["phase_timings"][0, [0, -1]], [[2, 9, 4], [2, 6, 4]])
    np.testing.assert_array_equal(data["nonremoval_phase_timings"][0], [2, 3, 4])
    metrics = dict(zip(meta["contact_metric_names"], data["contact_metrics"][0], strict=True))
    assert metrics["begin.search_seconds"] == 0.125 and metrics["finish.search_seconds"] == 0.5


def test_capture_retiming_is_atomic(tmp_path: Path) -> None:
    cfg: Config = configuration(output=dict(contact_diagnostics=True, capture=[[2, 0]]))
    with mesh_fixture(cfg=cfg) as mesh:
        runtime = contact_from_config(cfg, mesh, tmp_path).contact.runtime
        observer = runtime.capture_observer
        assert observer is not None
        arrays = {"dt": np.array([0.5])}
        pending = (2, arrays, b"frozen")
        observer._pending_capture = pending
        diag = dict(fric_power=4.0, fric_dD_sum=2.0)
        with pytest.raises(RuntimeError, match="different step contact capture"):
            runtime.retime_evaluation(diag, old_dt=0.5, new_dt=0.25, step=1)
        assert observer._pending_capture is pending and diag["fric_power"] == 4.0
        runtime.retime_evaluation(diag, old_dt=0.5, new_dt=0.25, step=2)
        assert diag == dict(fric_power=8.0, fric_dD_sum=2.0)
        staged = observer.take_pending()
        assert staged is not None and staged[0] == 2 and staged[2] == pending[2]
        assert observer.take_pending() is None
        np.testing.assert_array_equal(staged[1]["dt"], [0.25])
        np.testing.assert_array_equal(arrays["dt"], [0.5])


def test_capture_write_failure_preserves_next_record(tmp_path: Path) -> None:
    cfg: Config = configuration(
        kernels=dict(use_cpp=True),
        limits=dict(enable_damage=True, enable_element_deletion=True),
        output=dict(contact_diagnostics=True, capture=[[2, i] for i in range(16)]),
    )
    with mesh_fixture(cfg=cfg) as mesh:
        solver = contact_from_config(cfg, mesh, tmp_path)
        with patch.object(
            contact_capture,
            "write_dump",
            wraps=contact_capture.write_dump,
            side_effect=[OSError("test dump unavailable"), DEFAULT],
        ) as writer:
            observed = run(solver, 2e-8, budget=12)
        assert observed["stored_contact_energy"] > 0 and writer.call_count == 2
        status = solver.contact.runtime.capture_status()
        assert status is not None
        assert status["missing_steps"] == [1]
        assert status["failed"] == [[1, "write", "OSError('test dump unavailable')"]]
        assert len(status["written"]) == 1
        step, consumed, name = status["written"][0]
        assert step == 2
        record = solver.contact.runtime.record
        assert record is not None
        _check_dump(Path(record.path).parent / name, step, consumed, status["run_id"])


def test_exposure_retry_uses_the_same_endpoint() -> None:
    from unittest.mock import Mock

    from _contact_fixture import contact_solver, sample

    with mesh_fixture(reverse_interior=True) as mesh:
        solver = contact_solver(mesh, "plate_slave", True)
        runtime = solver.contact.runtime
        setup, topo, bundle = runtime.active_inputs()
        faces = topo.bullet_master_el_verts
        xyz = setup.ref_coords
        centre = xyz[sorted(topo.bullet_verts_all)].mean(axis=0)
        target = xyz[list(faces[0])].mean(axis=0)
        point = tuple(0.9 * target + 0.1 * centre)
        # Request a real exposure proof on a convex cell. A second
        # request at the same endpoint must stop the retry.
        step = Mock(
            return_value=dict(exposed_requests=[(7, point)], exposed_active=np.arange(len(faces)))
        )
        runtime.kernels = replace(bundle, contact_step=step)
        with pytest.raises(RuntimeError, match="retry did not complete"):
            sample(solver, 0, 0.0, 0.0)
        assert step.call_count == 2
        (proof,) = step.call_args.args[2]["exposed_faces"]
        assert proof[:3] == (7, 0, point)
        # The witness bounds the squared distance from above. It must
        # separate this face from the centre of the cell.
        assert np.sum((target - point) ** 2) <= proof[3] < np.sum((centre - target) ** 2)
        runtime.kernels = bundle
        sample(solver, 0, 0.0, 0.0)
        np.testing.assert_array_equal(solver.contact.force, 0.0)


def test_residue_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from imppy.contact.operator import publish_residue_dump
    from imppy.contact.record import ResidueRow

    monkeypatch.chdir(tmp_path)
    with mesh_fixture() as mesh:
        runtime = contact_from_config(configuration(), mesh).contact.runtime
        with pytest.raises(RuntimeError, match="open topology"):
            runtime._stage_residue_dump("unopened", "")
        rows: list[ResidueRow] = [("forward", i, 2, 1, (-1.0) ** i * i) for i in range(41)]
        publish_residue_dump(1, rows.copy())
        text = (tmp_path / "residue_dump_step1.txt").read_text()
        lines = text.splitlines()
        assert len(lines) == 42 and lines[1].startswith("forward 40 ")
        assert lines[-1] == "# pairs=41 sum|r|=8.200000e+02 sum r=2.000000e+01"
        runtime._topology_publications = []
        publish_residue_dump(2, rows, runtime._stage_residue_dump)
        saved = tmp_path / "residue_dump_step2.txt"
        assert not saved.exists()
        runtime.publish_topology_records()
        assert saved.read_text() == text
        saved.unlink()
        runtime.publish_topology_records()
        assert not saved.exists()


def test_step_return_rechecked_on_current_constraints() -> None:
    from copy import deepcopy
    from unittest.mock import Mock

    cfg = configuration(
        time=dict(cfl_safety=0.5, use_plastic_adaptive_dt=True), output=dict(timestep_channels=True)
    )
    with mesh_fixture(cfg=cfg) as mesh:
        solver = _free_motion(cfg, mesh, np.zeros(mesh.coordinates.size))
        rt = solver.stability
        dt = solver.initial_dt
        # Refresh the detached bound first. It must leave the published
        # determinant history untouched until the live update.
        rt.points.svd_factors[0] = None
        before = rt.material.kinematics.J[0]
        trial = deepcopy(rt.dt)
        rt.refresh_element_bound(dt, owner=trial)
        assert rt.material.kinematics.J[0] is before
        rt.refresh_element_bound(dt)
        assert rt.dt.lambda_elem[0] == trial.lambda_elem[0] > 0
        # Two large intervals at this stiffness would exceed the 4/3
        # amplification budget even with the short interval in between.
        k = 0.8 / dt**2 - rt.dt.lambda_elem[0]
        assert k > 0
        short = rt.next_increment(dt, dt_step=dt, stable=dt, max_dep=1e6)
        assert short == dt * cfg.time.plastic_reduce_min
        for previous, accepted in [(0.0, dt), (dt, short)]:
            bound = rt.live_step_cap(dt_prev=previous, contact_diag={}, channels=(k, 0.0, 0.0))
            rt.commit_step(accepted, dt_prev=previous, bound=bound)
        trace = Mock()
        offered, _ = rt.select(dt, minJ_now=1.0, dt_prev=short, contact_diag={}, trace=trace)
        trace.assert_called_once()
        assert rt.state.channels[0]["event_cap"] == np.inf
        fresh = rt.live_step_cap(dt_prev=short, contact_diag={}, channels=(k, 0.0, 0.0))
        assert short < fresh.cap < offered <= dt
        with pytest.raises(ValueError, match="pre-kick"):
            rt.commit_step(offered, dt_prev=short, bound=fresh)
        assert rt.state.grid_count[0] == 2
        end = dt + short + fresh.cap
        rt.commit_step(fresh.cap, dt_prev=short, bound=fresh, accepted_interval_end=(3, end))
        assert rt.state.stats["return_first_closed_step"] == 3
        assert rt.state.stats["return_first_closed_time"] == end
        assert rt.regrowth is not None and rt.regrowth.closed
        assert rt.regrowth.gain <= rt.regrowth.gain_max


def test_work_budget_uses_signed_changes_and_stops_before_next_kick() -> None:
    from imppy.regncontrol.stability import update_accuracy_budget

    cfg = configuration(time=dict(dt_composite=True, dt_acc_budget=1.0))
    with mesh_fixture(cfg=cfg) as mesh:
        solver = _free_motion(cfg, mesh, np.zeros(mesh.coordinates.size))
        dt = solver.stability.dt

        def observe(residual: float) -> None:
            update_accuracy_budget(cfg=cfg, dt=dt, dt_step=1e-9, time=2e-9, residual=residual)

        observe(0.25)
        observe(-0.25)
        # The second jump is 0.5 J despite identical magnitudes.
        rate = 0.02 * (0.25 * 0.98 + 0.5) / 1e-9
        assert dt.sdot_ema[0] == pytest.approx(rate)
        cap = 0.75 * 1e-9 / ((cfg.time.t_end - 2e-9) * rate)
        assert dt.acc[0] == pytest.approx(cap, abs=1e-24)
        for residual, reason in [(np.nan, "evidence"), (1e308, "result")]:
            with pytest.raises(FloatingPointError, match=reason):
                observe(residual)
        dt.acc_budget[0] = -1.0
        with pytest.raises(ValueError, match="budget"):
            observe(0.5)
        assert dt.resid_prev[0] == -0.25 and not dt.budget_exhausted[0]
        dt.acc_budget[0] = 1.0
        observe(-1.0)
        assert dt.acc[0] == 0.0 and dt.budget_exhausted[0]
        with pytest.raises(RuntimeError, match="work residual limit reached"):
            solver.advance(1e-9)
        assert solver.step == 0 and solver.time == 0.0
        np.testing.assert_array_equal(solver.velocity.vec.NumPy(), 0.0)


@pytest.mark.parametrize(
    ("body", "rigid", "controls", "reason"),
    [
        ("plate", False, dict(erode_folded_bullet_cells=1), "must be bool"),
        ("plate", False, dict(dc_mode="impulse", dc_bodies="plate"), "body-specific"),
        ("plate", True, {}, "deformable"),
        ("bullet", True, {}, "non-Taylor"),
        ("both", False, {}, "automatic"),
        ("plate", False, dict(dc_mode="impulse", corner_force=True, dc_r=0.0), "activation ratio"),
    ],
)
def test_exclusive_removal_rules(body: str, rigid: bool, controls: dict, reason: str) -> None:
    options = dict(
        enable_geometric_erosion=True, geometric_erosion_bodies=body, erode_folded_bullet_cells=True
    )
    with pytest.raises(ValueError, match=reason):
        configuration(
            scenario=dict(rigid_bullet=rigid),
            limits=dict(enable_damage=True),
            distortion=options | controls,
        )


def _erosion_config(native: bool, *, record: bool = False) -> Config:
    cfg: Config = configuration(
        output=dict(contact_diagnostics=record),
        kernels=dict(use_cpp=native),
        limits=dict(enable_damage=True),
        distortion=dict(
            enable_geometric_erosion=True,
            geometric_erosion_bodies="plate",
            geometric_erosion_j_min=0.5,
            erode_folded_bullet_cells=None,
        ),
    )
    return cfg


@pytest.mark.parametrize("native", [False, True])
def test_cell_proofs_before_activity_commit(native: bool) -> None:
    cfg = _erosion_config(native)
    assert cfg.projectile_fold_rule_applicable and cfg.bullet_fold_erosion
    with mesh_fixture(cfg=cfg) as mesh:
        solver = _free_motion(cfg, mesh, np.zeros(mesh.coordinates.size))
        guard, tx = solver.cell_guard, solver.transactions
        x = mesh.coordinates
        u = solver.displacement.vec.NumPy().reshape(3, -1)
        # A positive Jacobian below the hard floor warrants a warning
        # on the unselected body. Only a proven fold stages its removal.
        for ratio in [guard.min_ratio / 2, -0.25]:
            u[0] = np.where(x[:, 2] < 0, (ratio - 1) * x[:, 0], 0.0)
            assert tx.stage_cell_trial(guard) is None
            if ratio > 0:
                assert tx.state.staged[0] is None
                assert tx.state.erosion["n_bullet_fold_unproved"] == 1
            else:
                np.testing.assert_array_equal(tx.state.staged[0], solver.bodies != 0)
                assert tx.state.geometric_joint[0]
        u[:] = 0
        # An unresolved removal threshold is not sufficient. The
        # retained cell must independently pass the ordinary floor.
        plate = int(np.flatnonzero(solver.bodies == 0)[0])
        inspect = guard.inspect_all

        def undecided(
            displacement: npt.ArrayLike, activity: npt.ArrayLike, *, min_ratio: float | None = None
        ) -> list[dict]:
            if min_ratio == cfg.distortion.geometric_erosion_j_min:
                return [dict(local_element=plate, verdict=0, min_sample=0.5, outcome="unresolved")]
            return inspect(displacement, activity, min_ratio=min_ratio)

        with patch.object(type(guard), "inspect_all", side_effect=undecided):
            assert tx.stage_cell_trial(guard) is None
            assert tx.state.erosion["n_erosion_undecided_retained"] == 1
            u[0] = np.where(x[:, 2] >= 0, -2 * x[:, 0], 0.0)
            failure = tx.stage_cell_trial(guard)
            assert failure is not None and failure["local_element"] == plate
        u[0, 0] = np.nan
        assert tx.stage_cell_trial(guard) is not None
        assert tx.state.staged[0] is None and tx.state.bullet_folds[0] is None
        np.testing.assert_array_equal(solver.cells.array, 1.0)


@pytest.mark.parametrize("body", [0, 1])
def test_inverted_cell_joint_removal(tmp_path: Path, body: int) -> None:
    cfg = _erosion_config(True, record=True)
    with mesh_fixture(cfg=cfg, interior=False) as mesh:
        x = mesh.coordinates
        v = np.zeros_like(x)
        selected = (x[:, 2] < 0) == bool(body)
        dt = 1e-10
        v[selected, 0] = -1.25 * (x[selected, 0] - 0.0005) / dt
        solver = ExplicitSolver(
            cfg,
            mesh,
            fixed_boundary=None,
            initial_velocity=v.T.ravel(),
            maximum_dt=dt,
            monitor=io.StringIO(),
            output_directory=tmp_path,
        )
        solver.advance(dt)
        np.testing.assert_array_equal(solver.cells.array == 0, solver.bodies == body)
        assert solver.dynamics.event is None
        record = solver.contact.runtime.record
        assert record is not None
        keys = record.arrays()["deletion"]
        assert keys.shape == (1 - body, 12)
        if body == 0:
            np.testing.assert_array_equal(keys[0, 2:], [8, 1, *np.flatnonzero(selected)])


@pytest.mark.parametrize("assembly", ["matrix", "direct"])
def test_rigid_cube_mass_is_scaled_once(assembly: str) -> None:
    from imppy.fem.mass import NodalMass

    total = 0.125
    cfg: Config = configuration(
        kernels=dict(use_cpp=assembly == "direct", mass_assembly=assembly),
        scenario=dict(rigid_bullet=True, bullet_mass_override=total),
    )
    with mesh_fixture(cfg=cfg, interior=False) as mesh:
        solver = _free_motion(cfg, mesh, np.zeros(mesh.coordinates.size))
        mass = solver.mass
        rigid = solver.rigid
        assert rigid is not None
        assert rigid.mass == pytest.approx(total)
        expected = np.where(mesh.coordinates[:, 2] < 0, total, cfg.properties.plate.rho * 1e-9) / 8
        np.testing.assert_allclose(mass.array, np.tile(expected, 3), rtol=2e-13)
        physical = np.empty_like(mass.array)
        inertia = mass.relumped(solver.cells, physical_out=physical)
        np.testing.assert_allclose(physical, mass.array, rtol=2e-13)
        np.testing.assert_array_equal(inertia, mass.array)
        with pytest.raises(ValueError, match="component-major"):
            NodalMass.build(cfg, mesh, mass.geometry, solver.bodies, mass.free[:-1])
        with pytest.raises(ValueError, match="assembled"):
            NodalMass.build(cfg, mesh, mass.geometry, np.zeros_like(solver.bodies), mass.free)
        overflow = replace(cfg, scenario=replace(cfg.scenario, bullet_mass_override=1e308))
        with pytest.raises(ValueError, match="mass scale"):
            NodalMass.build(overflow, mesh, mass.geometry, solver.bodies, mass.free)


def test_geometry_minimum_location_requires_matching_cache() -> None:
    from functools import partial

    from imppy.reporting.validity import _minimum_location

    cfg = configuration()
    with mesh_fixture(cfg=cfg) as mesh:
        owner = _free_motion(cfg, mesh, np.zeros(mesh.coordinates.size)).material
        mat, points = owner.runtime, owner.points
        ids = np.arange(len(mat.gp.counts), dtype=np.int64) + 71
        locate = partial(_minimum_location, mat, points, rank=0, element_ids=ids)
        raw = np.ones(len(mat.gp.mat_idx))
        mat.kinematics.J[0] = raw
        points.svd.S[0] = np.ones((len(raw), 3))
        minimum = raw.copy()
        minimum[-1] = 0.125
        points.collapse_minima[0] = (minimum, minimum)
        # A geometric minimum identifies a cell, never a centroid strain.
        for channel in ("J", "sigma"):
            row = locate(channel, 0.125)
            assert row and row["cell_global"] == ids[-1]
            assert row["location_kind"] == "cell_point_minimum"
            assert row["point_in_cell"] is None and "point_values" not in row
        for bad in (ids[:-1], -ids):
            with pytest.raises(ValueError, match="global element ID"):
                locate("J", 0.125, element_ids=bad)
        points.collapse_minima[0] = (minimum, minimum[:-1])
        assert locate("J", 0.125) is None
        points.collapse_minima[0] = None
        points.svd.S[0] = np.ones((len(raw), 2))
        assert locate("sigma", 1.0) is None
        row = locate("J", 1.0)
        assert row and row["point_values"] == {"J": 1.0}
        assert locate("J", np.nan) is None
        mat.kinematics.J[0] = raw[:, None]
        assert locate("J", 1.0) is None
