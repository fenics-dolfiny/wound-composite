"""Damage, geometric removal and the associated mass and work accounts."""

import io
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
from _feature_support import FeatureCase
from _mesh_fixture import COMM, configuration, mesh_fixture, output_directory, run, set_full_damage

from imppy.fem.transactions import CellTransactions
from imppy.output import RunOutput, collective_io
from imppy.reporting import event_timers
from imppy.reporting.validity import model_validity_report
from imppy.solver import ExplicitSolver


class RemovalFeatureTests(FeatureCase):
    """Damage, geometric removal and their mass and work accounts."""

    def test_invalid_activity_dominates_empty_partitions(self) -> None:
        """A corrupt worker must not disappear from the global minimum."""
        cfg = configuration(kernels=dict(use_cpp=True))
        with mesh_fixture(cfg=cfg) as mesh:
            solver = self._solver(cfg, mesh)
            solver.advance(1e-9)
            baseline = solver.measures.minimum()
            activity = solver.cells.array
            saved = activity.copy()
            if COMM.rank == COMM.size - 1:
                activity.fill(np.nan)
            try:
                with self.assertRaisesRegex(RuntimeError, "element-average") as failure:
                    solver.measures.minimum()
                self._check(
                    isinstance(failure.exception.__cause__, FloatingPointError),
                    "corrupt cell treated as empty",
                )
            finally:
                activity[:] = saved
            self._close(solver.measures.minimum(), baseline)

    def test_activity_mass_bounds(self) -> None:
        """Relumping and projection require one valid weight per cell."""
        from dataclasses import replace

        from imppy.fem.cells import CellActivity
        from imppy.fem.fields import ArrayField
        from imppy.fem.mass import NodalMass
        from imppy.fem.operators import build_geometry
        from imppy.fem.quadrature import integration_rules

        with mesh_fixture(mixed=True) as mesh:
            rules = integration_rules(mesh.batches)
            geometry = build_geometry(mesh.coordinates, mesh.batches, rules)
            bodies = np.zeros(geometry.n_cells, dtype=np.int32)
            free = np.ones(3 * geometry.n_vertices, dtype=bool)
            for mode in ("direct", "matrix"):
                cfg = configuration(
                    kernels=dict(use_cpp=True, mass_assembly=mode),
                    limits=dict(enable_damage=True, enable_element_deletion=True),
                )
                mass = NodalMass.build(cfg, mesh, geometry, bodies, free)
                cells = CellActivity.build(cfg, geometry, mesh)
                cells.array.fill(0.5)
                physical = np.empty_like(mass.baseline)
                inertia = mass.relumped(cells, physical_out=physical)
                self._close(physical, 0.5 * mass.baseline)
                self._close(inertia, mass.baseline)

                # Invalid inertia must leave the caller's output untouched.
                mass.inertia_cell.vec.NumPy().fill(1.25)
                physical.fill(-1.0)
                with self.assertRaisesRegex((ValueError, RuntimeError), "cell activity"):
                    mass.relumped(cells, physical_out=physical)
                self._check(np.all(physical == -1.0), "failed relump published mass")

            mirror = self._required(cells.h1, "nodal activity").vec.NumPy()
            malformed = replace(cells, cell=ArrayField(np.zeros(geometry.n_cells + 1)))
            with self.assertRaisesRegex((ValueError, RuntimeError), "cell activity"):
                malformed.sync_h1(comm=COMM)
            self._check(np.all(mirror == 1.0), "failed projection changed nodal activity")
            cells.sync_h1(comm=COMM)
            self._check(np.all(mirror == 0.5), "projection retry lost cell weights")

    def test_damage_and_geometric_removal(self) -> None:
        # Cold thermal damage still evaluates the melt-release decision,
        # including zero-increment damage and an empty MPI coordinator.
        for native in (False, True) if COMM.size == 1 else (True,):
            cfg = configuration(
                kernels=dict(use_cpp=native),
                thermal=dict(enable=True),
                limits=dict(enable_damage=True, enable_element_deletion=False),
            )
            with mesh_fixture() as mesh:
                solver = self._solver(cfg, mesh, dt=1e-10)
                with redirect_stdout(io.StringIO()):
                    run(solver, 1e-10)
                thermal = self._required(solver.material.runtime.thermal, "coupled thermal state")
                self._check(
                    solver.step == 1 and solver.time == 1e-10, "cold thermal damage did not commit"
                )
                self._check(
                    np.array_equal(thermal.temperature, thermal.room),
                    "cold damage changed temperature",
                )
                self._check(
                    np.all(solver.material.history.damage.vec.NumPy() == 0.0),
                    "cold damage changed history",
                )
        with mesh_fixture(interior=False) as mesh:
            cases = (
                ("damage", "retain", 0),
                ("damage", "freeze", 0),
                ("geometry", "retain", 0),
                ("geometry", "retain", 1),
                ("collapse", "retain", 1),
            )
            for mechanism, orphan, body in cases:
                with self.subTest(mechanism=mechanism, orphan=orphan, body=body):
                    distortion = dict(
                        dc_mode="off",
                        dc_cell=False,
                        enable_geometric_erosion=mechanism == "geometry",
                        geometric_erosion_bodies="plate" if body == 0 else "bullet",
                        geometric_erosion_j_min=0.997,
                        delete_collapsed_elements=mechanism == "collapse",
                        collapse_deletion_bodies="bullet",
                        erode_folded_bullet_cells=None,
                    )
                    limits = dict(
                        enable_damage=mechanism == "damage"
                        or (mechanism == "geometry" and body == 0),
                        enable_element_deletion=mechanism == "damage",
                        orphan_node_policy=orphan,
                    )
                    if mechanism == "geometry":
                        limits["validity_j_min"] = 0.9999
                    cfg = configuration(
                        kernels=dict(use_cpp=True), limits=limits, distortion=distortion
                    )
                    x = mesh.coordinates
                    selected = (x[:, 2] < 0.0) == bool(body)
                    v = np.zeros_like(x)
                    v[selected] = [2.0, -1.0, 0.0]
                    if mechanism != "damage":
                        rate = 1e6 if mechanism == "geometry" else 9.6e8
                        v[selected, 0] -= rate * (x[selected, 0] - 0.5e-3)
                    solver = self._solver(cfg, mesh, velocity=v.T.ravel(), contact=True)
                    if mechanism == "damage":
                        set_full_damage(solver, body)
                    with redirect_stdout(io.StringIO()):
                        run(solver, 1e-9 if mechanism == "collapse" else 8e-9)
                    count = COMM.allreduce(
                        int(np.count_nonzero((solver.cells.array == 0.0) & (solver.bodies == body)))
                    )
                    self._check(count == 1, "intended cell was not removed")
                    if mechanism == "geometry":
                        validity = model_validity_report(
                            cfg, solver.validity, accepted_interval_end=(solver.step, solver.time)
                        )
                        self._check(
                            validity["checked"] and validity["crossed"],
                            "accepted deformation crossing was not retained in validity evidence",
                        )
                        crossing = self._required(validity["channels"]["J"], "volume crossing")
                        accepted = self._required(crossing["accepted_step"], "crossing step")
                        location = self._required(crossing["location"], "crossing location")
                        self._check(
                            accepted <= solver.step,
                            "validity event is outside the accepted clock",
                        )
                        self._check(
                            location["body"] == ("plate" if body == 0 else "bullet"),
                            "validity event has the wrong material owner",
                        )
                    audit = solver.mass.audit(solver.velocity.vec.NumPy())
                    density = cfg.properties.plate.rho if body == 0 else cfg.properties.bullet.rho
                    expected = density * 1e-9
                    self._close(audit["removed_physical_mass"], expected, rtol=2e-12, atol=0.0)
                    self._close(
                        audit["removed_physical_momentum"],
                        expected * np.array([2.0, -1.0, 0.0]),
                        rtol=2e-10,
                        atol=1e-16,
                    )
                    if mechanism == "damage":
                        owned_selected = selected & mesh.owned_mask
                        self._check(
                            COMM.allreduce(int(np.count_nonzero(owned_selected))) == 8,
                            "orphan-policy check did not cover the eight removed-cell nodes",
                        )
                        physical = solver.mass.physical.reshape(3, -1)[:, owned_selected]
                        numerical = solver.mass.array.reshape(3, -1)[:, owned_selected]
                        inverse = solver.inverse.reshape(3, -1)[:, owned_selected]
                        velocity = solver.velocity.values[:, owned_selected]
                        self._check(
                            np.all(physical == 0.0), "removed nodes retained physical support"
                        )
                        if orphan == "freeze":
                            self._check(
                                np.all(numerical == 0.0)
                                and np.all(inverse == 0.0)
                                and np.all(velocity == 0.0),
                                "frozen orphan retained inertia or motion",
                            )
                        else:
                            self._check(
                                np.all(numerical > 0.0) and np.all(inverse > 0.0),
                                "retained orphan lost its numerical inertia",
                            )
                            self._close(velocity, v.T[:, owned_selected], rtol=2e-12, atol=1e-14)

    def _reject_rebuild(self, solver: ExplicitSolver, target: float) -> None:
        # Only worker 1 raises in MPI. Every rank must be ready to retry.
        step, time = solver.step, solver.time
        history = solver.stability.transitions
        before = history.prepass
        velocity = solver.velocity.vec.NumPy().copy()
        with patch.object(CellTransactions, "test_fault", (step, "after_prepass")):
            with self.assertRaisesRegex(RuntimeError, "forced failure at after_prepass"):
                solver.advance(target)
        self._check((solver.step, solver.time) == (step, time), "rollback changed the clock")
        self._check(np.all(solver.cells.array > 0), "rollback left a removed cell")
        self._check(history.prepass is before, "rollback published a trial contact bound")
        self._close(solver.velocity.vec.NumPy(), velocity, rtol=0, atol=0)

    def test_damped_surface_rebuild(self) -> None:
        """Remove the far layer while the interface still carries load."""
        cfg = configuration(
            contact=dict(damping_ratio=0.125),
            limits=dict(enable_damage=True, enable_element_deletion=True),
        )
        with mesh_fixture(layered_plate=True, cfg=cfg) as mesh, redirect_stdout(io.StringIO()):
            v = np.zeros_like(mesh.coordinates)
            v[mesh.coordinates[:, 2] < 0, 2] = 100.0
            solver = self._solver(cfg, mesh, velocity=v.T.ravel(), contact=True, dt=2e-9)
            # The initial gap closes in 10 ns.
            for _ in range(7):
                solver.advance(3e-8)
            self._check(solver.contact_diag["n_active"] == 4, "expected four loaded pairs")

            # The fixture tags the three layers 5001 to 5003 from the base.
            material = solver.material
            far_layer = mesh.cell_tags == 5003
            points = np.repeat(far_layer, material.layout.counts)
            for field in (material.history.damage, material.history.damage_init):
                field.vec.NumPy()[points] = 1.0
            self._reject_rebuild(solver, 3e-8)
            solver.advance(3e-8)
            self._check(np.array_equal(solver.cells.array == 0, far_layer), "wrong layer removed")
            history = solver.stability.transitions
            bound = self._required(history.prepass, "rebuilt contact bound")
            rows = self._required(bound.damping_rows, "damping rows")
            # All three components are free with equal nodal mass.
            rate = solver.parallel.global_max(
                float(np.max(rows * solver.inverse[: len(rows)], initial=0.0))
            )
            self._check(rate > 0, "rebuilt interface lost damping")
            # The lagged rows can give the same maximum. Clear them to
            # ensure selection reads the rebuilt surface.
            solver.contact_diag["cnode_acc"] = np.zeros_like(rows)
            solver.advance(3e-8)
            channels = self._required(solver.last_channels, "step selection")
            self._check(channels["prepass"] and history.prepass is None, "unconsumed rebuild")
            self._close(
                [channels["contact_rate"], channels["dt_pairs_now"]],
                [rate, bound.dt_pair_min],
                rtol=1e-13,
            )
            self._check(float(solver.contact_diag["damp_power"]) > 0, "lost damping after retry")
            solver.finish()

    def test_material_point_removal_retry(self) -> None:
        """One failed point removes a cell once across a retry."""
        from contextlib import nullcontext

        from imppy.regncontrol.hourglass_material import MaterialHourglass

        cfg = configuration(
            kernels=dict(use_cpp=True),
            model=dict(irs_order=0),
            regularization=dict(hourglass_control="material"),
            limits=dict(
                enable_damage=True,
                enable_element_deletion=True,
                element_deletion_min_failed_points=1,
            ),
        )
        with mesh_fixture(interior=False, cfg=cfg) as mesh, redirect_stdout(io.StringIO()):
            solver = self._solver(
                cfg, mesh, contact=True, velocity=np.zeros(3 * len(mesh.coordinates))
            )
            material = solver.material.runtime
            hg = self._required(solver.forces.hourglass, "hourglass")
            group = hg.material_group()
            affected = solver.bodies == 0
            self.assertEqual(COMM.allreduce(int(affected.sum())), 1)

            def damage_one_point() -> None:
                if not np.any(affected):
                    return
                assert group is not None
                mh = group["runtime"]
                assert mh is not None
                (cell,) = np.flatnonzero(affected[group["cells"]])
                mh.state["promoted"][cell] = True
                mh.state["D"][cell, 0] = mh.state["omega"][cell, 0] = 1.0

            collective_io(COMM, "damage a promoted cell", damage_one_point)
            key = "cum_material_hg_damage_deleted_cell_count"
            for method in ("prepare", "_promotion", "_step"):
                fault = patch.object(
                    MaterialHourglass, method, side_effect=ArithmeticError("local hourglass fault")
                )
                with fault if np.any(affected) else nullcontext():
                    with self.assertRaisesRegex(
                        (FloatingPointError, RuntimeError), "local hourglass fault"
                    ):
                        solver.advance(3e-9)
                self._check(
                    solver.step == 0 and np.all(solver.cells.array == 1), "failed trial retained"
                )
            self._reject_rebuild(solver, 3e-9)
            self._check(material.trial.damage_stats.get(key, 0) == 0, "counter survived rollback")
            for _ in range(2):
                solver.advance(3e-9)
                self._check(
                    np.array_equal(solver.cells.array == 0, affected), "wrong material removal"
                )
                self._check(
                    material.trial.damage_stats.get(key) == 1, "incorrect material deletion count"
                )
            solver.finish()

    def test_thermal_removal_retry(self) -> None:
        """A rejected removal must preserve stored heat."""
        cfg = configuration(
            thermal=dict(enable=True),
            distortion=dict(dc_mode="impulse", corner_force=True),
            limits=dict(enable_damage=True, enable_element_deletion=True),
        )
        with mesh_fixture(interior=False) as mesh, redirect_stdout(io.StringIO()):
            solver = self._solver(cfg, mesh, contact=True)
            runtime = solver.material.runtime
            thermal = self._required(runtime.thermal, "thermal storage")
            hot = runtime.gp.mat_idx == 0
            thermal.temperature[hot] += 2.0
            thermal.thermal_energy_density[hot] = 2.0 * thermal.capacity[hot]
            stored = 2.0 * float(thermal.weights[hot] @ thermal.capacity[hot])
            self._check(COMM.allreduce(stored) > 0, "no thermal energy")
            set_full_damage(solver, 0)
            self._reject_rebuild(solver, 3e-9)
            self._close(thermal.temperature, thermal.room + 2.0 * hot)
            self._close(thermal.removed_heat, 0.0)
            for _ in range(2):
                solver.advance(3e-9)
                self._close(thermal.removed_heat, stored, atol=0.0, rtol=1e-13)
            solver.finish()

    def test_adiabatic_tangent_after_deletion(self) -> None:
        # Removing a stress-free cell must not heat the remaining material
        # or suppress its contribution to the composite stiffness bound.
        with mesh_fixture(interior=False) as mesh, redirect_stdout(io.StringIO()):
            for model in ("hypo", "hyper"):
                cfg = configuration(
                    model=dict(constitutive_model=model),
                    time=dict(dt_composite=True, dt_acc_budget=1.0),
                    thermal=dict(enable=True, dilatation=True),
                    limits=dict(enable_damage=True, enable_element_deletion=True),
                )
                solver = self._solver(cfg, mesh, velocity=np.zeros(3 * len(mesh.coordinates)))
                material = solver.material.runtime
                thermal = self._required(material.thermal, "adiabatic update")
                set_full_damage(solver, 0)
                floors = material.memory.stats["n_pfloor"]
                self._reject_rebuild(solver, 2e-9)
                self._close(thermal.temperature, thermal.room)
                self._close(material.history.p.vec.NumPy(), 0.0)
                self._check(
                    material.memory.stats["n_pfloor"] == floors,
                    "pressure count changed on rollback",
                )
                for _ in range(2):
                    solver.advance(2e-9)
                    bulk = self._required(material.thermal_bulk_bound(), "thermal tangent")
                    live = material.gp.mat_idx != 0
                    self._check(
                        bool(np.all(np.isfinite(bulk)) and np.all(bulk[live] > 0)),
                        "invalid adiabatic modulus",
                    )
                    self._close(thermal.temperature, thermal.room)
                    self._close(material.history.p.vec.NumPy(), 0.0, atol=1e-3)
                    self._close(thermal.removed_heat, 0.0)
                self._check(
                    COMM.allreduce(int(np.count_nonzero(solver.cells.array == 0))) == 1,
                    "wrong deletion count",
                )
                solver.finish()

    def test_removal_event_history(self) -> None:
        """Rollback and retry occupy two slots for one accepted removal."""
        cfg = configuration(
            limits=dict(enable_damage=True, enable_element_deletion=True),
            output=dict(event_timers=3),
        )
        with mesh_fixture(interior=False) as mesh, output_directory() as folder:
            solver = self._solver(cfg, mesh, contact=True)
            set_full_damage(solver, 0)
            timers = event_timers.EventTimers(cfg.output.event_timers, rank=COMM.rank)
            with patch.object(event_timers, "ACTIVE", timers), redirect_stdout(io.StringIO()):
                self._reject_rebuild(solver, 3e-9)
                run(solver, 3e-9, budget=4)
            RunOutput(cfg, solver, folder, event_timers=timers).close()

            def check_archive() -> None:
                meta, data = event_timers.read(folder / f"event_timers_rank{COMM.rank:03d}.npz")
                self.assertEqual((meta["schema"], meta["rank"], meta["events"]), (4, COMM.rank, 2))
                self.assertEqual(meta["nonremoval_step_count"], solver.step - 1)
                steps, outcomes, kinds, starts = data["event_headers"].T
                codes = meta["outcomes"]
                np.testing.assert_array_equal(steps, [0, 0])
                np.testing.assert_array_equal(outcomes, [codes["rollback"], codes["commit"]])
                np.testing.assert_array_equal(kinds, meta["kinds"]["deletion"])
                ends = data["phase_end_times_ns"].T
                self.assertTrue(np.all((starts <= ends[0]) & (ends[0] <= ends[-1])))
                counts = data["event_counters"]
                for name, value in (("n_deleted", 1), ("plate_removed", 6)):
                    np.testing.assert_array_equal(
                        counts[:, meta["counter_names"].index(name)], value
                    )
                labels = meta["phase_timing_labels"]
                calls = data["phase_timings"][:, :, 0]
                np.testing.assert_array_equal(calls[:, labels.index("commit rollback")], [1, 0])
                np.testing.assert_array_equal(
                    calls[:, labels.index("committed record publication")], [0, 1]
                )
                self.assertTrue(np.all(data["contact_metrics"] >= 0))

            collective_io(COMM, "removal event history", check_archive)

    def test_joint_removal_staging_failure(self) -> None:
        """One bad owner must leave every rank ready to retry."""
        with mesh_fixture(interior=False) as mesh:
            solver = self._solver(configuration(), mesh, contact=True)
            dt = 1e-9
            solver.contact.evaluate(dt, step=0, time=0.0)
            runtime = solver.contact.runtime
            approved = np.zeros_like(runtime.cells.array, dtype=bool)
            diag = runtime.accounting.last_diag
            stored = diag["stored_contact_energy"]
            if COMM.rank == COMM.size - 1:
                diag["stored_contact_energy"] = np.nan
            try:
                with self.assertRaisesRegex(
                    (FloatingPointError, RuntimeError), "finite nonnegative left storage"
                ):
                    runtime.begin_topology_motion(
                        endpoint_step=1, endpoint_time=dt, completed_dt=dt, joint_removal=approved
                    )
            finally:
                diag["stored_contact_energy"] = stored
            self._check(
                runtime._topology_publications is None and runtime._topology_motion is None,
                "failed joint removal left a pending publication or motion",
            )
            motion = runtime.begin_topology_motion(
                endpoint_step=1, endpoint_time=dt, completed_dt=dt, joint_removal=approved
            )
            self._check(motion.joint_removal is not None, "joint removal retry did not stage")

    def test_removed_cell_work(self) -> None:
        """Check removed cells' last-interval work leaves the residual."""
        with mesh_fixture(interior=False) as mesh:
            for orphan in ("retain", "freeze"):
                with self.subTest(orphan=orphan):
                    cfg = configuration(
                        kernels=dict(use_cpp=True),
                        time=dict(dt_composite=True),
                        limits=dict(
                            enable_damage=True,
                            enable_element_deletion=False,
                            orphan_node_policy=orphan,
                            validity_j_min=0.9999,
                        ),
                        distortion=dict(
                            dc_mode="off",
                            dc_cell=False,
                            erode_folded_bullet_cells=None,
                            enable_geometric_erosion=True,
                            geometric_erosion_bodies="plate",
                            geometric_erosion_j_min=0.997,
                        ),
                    )
                    x = mesh.coordinates
                    plate = x[:, 2] >= 0.0
                    v = np.zeros_like(x)
                    v[plate] = [2.0, -1.0, 0.0]
                    v[plate, 0] -= 1e6 * (x[plate, 0] - 0.5e-3)
                    v[plate, 1] -= 4e5 * (x[plate, 1] - 0.5e-3)
                    solver = self._solver(cfg, mesh, velocity=v.T.ravel(), contact=True)
                    et, dt, state = (
                        solver.material.runtime.energy_transfers,
                        solver.stability.dt,
                        solver.transactions.state,
                    )
                    rows = []
                    with redirect_stdout(io.StringIO()):
                        while solver.time < 8e-9 * (1.0 - 1e-12):
                            snap = state.committed_energy[0]
                            stored = COMM.allreduce(
                                float(
                                    np.sum(
                                        np.where(solver.bodies == 0, solver.cells.array * snap, 0.0)
                                    )
                                )
                                if snap is not None
                                else 0.0
                            )
                            solver.advance(8e-9)
                            # the closed residual the step limiter read in
                            # this step, before this step's removal
                            rows.append((dt.resid_prev[0], et.removed_internal, stored))
                    k = next(i for i, row in enumerate(rows) if row[1] > 0.0)
                    removed, stored = rows[k][1], rows[k][2]
                    self._check(
                        k + 1 < len(rows) and stored > 0.0 and abs(removed - stored) > 0.1 * stored,
                        "the removed-cell work check is vacuous",
                    )
                    jump = rows[k + 1][0] - rows[k][0]
                    self._check(
                        abs(jump) <= 1e-12 * removed,
                        f"removed-cell work left in the work residual: {jump!r} J",
                    )
            if COMM.size == 1:
                # material-hourglass hexahedra: the removal operator
                # reproduces the solver's internal-force work (Cauchy part,
                # mean remainder and hourglass force) at a dormant and at a
                # promoted level
                cfg = configuration(
                    kernels=dict(use_cpp=True),
                    model=dict(irs_order=0),
                    regularization=dict(hourglass_control="material"),
                    limits=dict(enable_damage=True),
                    output=dict(plastic_cells=True),
                )
                x = mesh.coordinates
                v = np.zeros_like(x)
                v[:, 0] = -2e6 * (x[:, 0] - 0.5e-3)
                v[:, 2] = 4e3 * (x[:, 0] - 0.5e-3) * (x[:, 1] - 0.5e-3) / 1e-3
                solver = self._solver(cfg, mesh, velocity=v.T.ravel(), contact=True)
                hourglass = self._required(solver.forces.hourglass, "hourglass control")
                group = self._required(hourglass.material_group(), "material group")
                rng = np.random.default_rng(3)
                levels: set[bool] = set()
                with redirect_stdout(io.StringIO()):
                    for _ in range(12):
                        if levels == {False, True}:
                            break
                        solver.advance(2e-8)
                        runtime = self._required(group["runtime"], "material hourglass state")
                        promoted = bool(np.any(runtime.state["promoted"]))
                        if promoted in levels:
                            continue
                        levels.add(promoted)
                        if promoted:
                            # Only damage-enabled points count in a trial.
                            damage = self._required(runtime.damage, "point damage")
                            lanes = damage["lanes"].reshape(runtime.state["D"].shape)
                            failed = lanes.astype(float)
                            trial = runtime.state | {
                                "D": failed,
                                "omega": failed,
                                "promoted": np.ones(runtime.n, bool),
                            }
                            self.assertGreater(lanes.sum(), 0)
                            self.assertEqual(runtime.damage_counts(trial), (lanes.sum(),) * 3)
                            np.testing.assert_array_equal(
                                runtime.failed_cells(trial), lanes.all(axis=1)
                            )
                            mat = solver.material.runtime
                            work = self._required(mat.point_work[0], "plastic work per cell")
                            self.assertGreater(mat.energy_transfers.plastic, 0)
                            np.testing.assert_allclose(
                                work.sum(), mat.energy_transfers.plastic, rtol=1e-13
                            )
                        solver._assemble(0.0)
                        pending = solver.work.displacement_increment.FV().NumPy().copy()
                        du = 1e-9 * rng.standard_normal(len(pending))
                        solver.work.displacement_increment.FV().NumPy()[:] = du
                        u = solver.displacement.vec.NumPy().copy()
                        live = solver.cells.array > 0.0
                        f = solver.internal
                        whole = solver.transactions._interval_work(u, [live])[0]
                        parts = sum(
                            solver.transactions._interval_work(u, [np.arange(len(live)) == c])[0]
                            for c in np.flatnonzero(live)
                        )
                        solver.work.displacement_increment.FV().NumPy()[:] = pending
                        bound = 1e-13 * float(np.dot(np.abs(f), np.abs(du)))
                        self._check(
                            abs(whole - 0.5 * float(np.dot(f, du))) <= bound
                            and abs(parts - whole) <= bound,
                            f"removal operator against the internal force (promoted {promoted}): "
                            f"{whole!r}, {parts!r}, {0.5 * float(np.dot(f, du))!r}",
                        )
                self._check(
                    levels == {False, True}, f"material-hourglass levels exercised: {levels}"
                )
