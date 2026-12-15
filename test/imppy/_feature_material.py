"""Material updates, energy transfers and initial-state consistency."""

import io
import math
import unittest
from contextlib import closing, nullcontext, redirect_stdout
from dataclasses import fields, replace
from typing import Any
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
from _feature_support import FeatureCase
from _material_fixture import material_cells
from _mesh_fixture import COMM, configuration, mesh_fixture, output_directory

from imppy.config import BodyProperties, Config
from imppy.fem.material import MaterialStateAdapter
from imppy.fem.operators import CellBatch, Geometry, build_geometry, standard_rule
from imppy.reporting import validity
from imppy.reporting.monitoring import SimulationMonitor
from imppy.solver import StopRequested


def _rotation_z(angle: float) -> npt.NDArray[np.float64]:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _material(cfg: Config, geometry: Geometry) -> MaterialStateAdapter:
    with redirect_stdout(io.StringIO()):
        return MaterialStateAdapter.build(cfg, geometry, np.array([0], np.int32))


def _first_step(owner: MaterialStateAdapter, u: npt.NDArray[np.float64], dt: float) -> None:
    """Apply a displacement from rest with its matching velocity."""
    owner.runtime.displacement.vec.NumPy()[:] = u.T.ravel()
    owner.runtime.velocity.vec.NumPy()[:] = (u / dt).T.ravel()
    owner.advance(dt)
    owner.accept(step=0, time=0.0)


def _compare_fields(fields: tuple[np.ndarray, ...], reference: tuple[np.ndarray, ...]) -> None:
    # Nominally zero components inherit the scale of the full tensor.
    for value, baseline in zip(fields, reference, strict=True):
        scale = max(float(np.max(np.abs(baseline))), 1.0)
        np.testing.assert_allclose(
            value, baseline, rtol=2e-10, atol=64 * np.finfo(float).eps * scale
        )


def _isentropic_volume(
    body: BodyProperties, delta: float, model: str
) -> tuple[float, float, float]:
    """Invert zero entropy change for J, pressure and energy density."""
    k, alpha = body.kappa, body.alpha_th
    # H is the free thermal volume ratio.
    stretch = 1 + alpha * delta
    H = stretch**3
    entropy = body.rho * body.c_heat * math.log1p(delta / body.t_room)
    coupling = -entropy / (3 * alpha * stretch**2)
    if model == "hypo":
        J = H * (1 + coupling / k)
        pressure = k * math.log(J / H)
        energy = J * pressure - k * (J - H)
    else:
        J = H * math.exp(coupling * H / k)
        pressure = coupling * H / J
        energy = (coupling * H) ** 2 / (2 * k)
    return J, pressure, energy


class MaterialFeatureTests(FeatureCase):
    """Material updates, energy transfers and initial-state consistency."""

    def test_finite_material_motion(self) -> None:
        """Check finite motion: matching displacement/velocity increments.

        Local analytical coupon on every rank; test_initial_state
        separately exercises distributed material ownership.
        """
        x, geometry = material_cells()
        dt = 1e-7
        for native in (False, True) if COMM.size == 1 else (True,):
            for rate in ("gn", "jaumann"):
                cfg = configuration(
                    kernels=dict(use_cpp=native),
                    model=dict(constitutive_model="hypo", stress_rate=rate),
                )
                owner = _material(cfg, geometry)
                owner.history.p.vec.NumPy()[:] = 2e6
                owner.history.s11.vec.NumPy()[:] = 1e6
                owner.history.s22.vec.NumPy()[:] = -1e6
                expected0 = np.diag([3e6, 1e6, 2e6])
                energy = owner.energy_total()
                previous = np.eye(3)
                atol = 512 * np.finfo(float).eps * cfg.properties.plate.kappa
                for step in range(5):
                    rotation = _rotation_z(0.17 * (step + 1))
                    owner.runtime.displacement.vec.NumPy()[:] = (
                        x @ (rotation - np.eye(3)).T
                    ).T.ravel()
                    owner.runtime.velocity.vec.NumPy()[:] = (
                        x @ (rotation - previous).T / dt
                    ).T.ravel()
                    with redirect_stdout(io.StringIO()):
                        owner.advance(dt)
                        owner.accept(step=step, time=step * dt)
                    np.testing.assert_allclose(
                        owner.cauchy_stress(),
                        np.broadcast_to(
                            rotation @ expected0 @ rotation.T, owner.cauchy_stress().shape
                        ),
                        rtol=2e-10,
                        atol=atol,
                    )
                    np.testing.assert_allclose(
                        owner.history.p.vec.NumPy(), 2e6, rtol=0.0, atol=atol
                    )
                    np.testing.assert_array_equal(owner.history.eqp.vec.NumPy(), 0.0)
                    self.assertAlmostEqual(
                        owner.energy_total(), energy, delta=2e-8 * max(energy, 1.0)
                    )
                    self.assertEqual(owner.runtime.energy_transfers.plastic, 0.0)
                    previous_F = self._required(
                        owner.runtime.memory.previous_F, "previous deformation"
                    )
                    self.assertFalse(previous_F.flags.writeable)
                    previous = rotation
                if native:
                    self.assertIsNotNone(
                        self._required(owner.runtime.memory.cache, "material cache").get(
                            "hypo_step"
                        )
                    )
                # The exact constant-K cell-volume integral, not a stored
                # trajectory: compression preserves zero deviatoric stress.
                owner = _material(cfg, geometry)
                with redirect_stdout(io.StringIO()):
                    _first_step(owner, -0.6 * x, dt)
                np.testing.assert_allclose(
                    owner.history.p.vec.NumPy(),
                    cfg.properties.plate.kappa * math.log(0.064),
                    rtol=2e-13,
                    atol=atol,
                )
                self.assertEqual(owner.runtime.energy_transfers.pclamp_events, 0)
            # Taylor suppresses anvil plasticity, not its elastic response.
            cfg = configuration(kernels=dict(use_cpp=native), scenario=dict(taylor=True))
            owner = _material(cfg, geometry)
            u = np.zeros_like(x)
            u[:, 0] = 1e-6 * x[:, 0]
            with redirect_stdout(io.StringIO()):
                _first_step(owner, u, dt)
            K, mu = cfg.properties.plate.kappa, cfg.properties.plate.mu
            strain = math.log1p(1e-6)
            expected = np.diag(
                [(K + 4 * mu / 3) * strain, (K - 2 * mu / 3) * strain, (K - 2 * mu / 3) * strain]
            )
            np.testing.assert_allclose(
                owner.cauchy_stress(),
                np.broadcast_to(expected, owner.cauchy_stress().shape),
                rtol=2e-10,
                atol=512 * np.finfo(float).eps * max(K, mu),
            )
            np.testing.assert_array_equal(owner.history.eqp.vec.NumPy(), 0.0)

    def test_invalid_stress_history(self) -> None:
        """Check rejections before and after native fusion."""
        _, geometry = material_cells()
        dt = 1e-8
        for native in (False, True) if COMM.size == 1 else (True,):
            cfg = configuration(kernels=dict(use_cpp=native))
            with redirect_stdout(io.StringIO()):
                owner = MaterialStateAdapter.build(cfg, geometry, np.array([0], np.int32))
                for step in range(3):
                    if step != 1:
                        for field, bad, reason in (
                            (owner.history.s12, np.nan, "trial stress"),
                            (
                                owner.history.s12,
                                1e200,
                                "plastic-work booking|equivalent trial stress",
                            ),
                            (owner.history.p, np.nan, "mean stress"),
                        ):
                            values = field.vec.NumPy()
                            values[3] = bad
                            with (
                                np.errstate(over="ignore"),
                                self.assertRaisesRegex(FloatingPointError, reason),
                            ):
                                owner.advance(dt)
                            np.testing.assert_equal(values[3], bad)
                            self.assertIsNone(owner.runtime.trial.nonfinite[0])
                            values[3] = 0
                    owner.advance(dt)
                    owner.accept(step=step, time=step * dt)
                    np.testing.assert_array_equal(owner.cauchy_stress(), 0)

    def test_invalid_strain_observation(self) -> None:
        cfg = configuration(debug=dict(store_strain_tensors=True))
        with mesh_fixture() as mesh:
            solver = self._solver(cfg, mesh)
            transactions = solver.transactions
            plastic = self._required(solver.material.history.ep, "plastic strain")
            last = COMM.rank == COMM.size - 1
            if last:
                plastic[5].vec.NumPy()[0] = np.inf
            quiet = transactions.check_finite_fields(3, 0.0, report=False)
            out = io.StringIO()
            with redirect_stdout(out):
                detail = transactions.check_finite_fields(3, 0.0)
            self._check(
                quiet == detail == ("ep13_gp" if last else None), "different failure channel"
            )
            self._check(("ep13_gp" in out.getvalue()) == last, "wrong diagnostic owner")
            verdict = transactions.constitutive_verdict(
                float(COMM.rank), constraint_failed=False, eqp_crossing=False, step=3, time=0.0
            )
            self._check(
                verdict.fields_bad and verdict.max_dep == COMM.size - 1, "lost failed strain"
            )

    def test_material_completion_restores_before_retry(self) -> None:
        """One bad local return must reject the entire trial."""
        from imppy.constitutive.runtime import ConstitutiveWork

        cfg = configuration()
        with mesh_fixture(cfg=cfg) as mesh:
            solver = self._solver(cfg, mesh)
            runtime = solver.material.runtime
            dt = 1e-9
            before = solver.velocity.values.copy()
            update = type(runtime)
            checks = type(solver.transactions)
            failure = ArithmeticError("invalid point weights")
            injected_energy = patch.object(update, "_energy_degradation", side_effect=failure)
            with injected_energy if COMM.rank == COMM.size - 1 else nullcontext():
                if COMM.size == 1:
                    with self.assertRaises(ArithmeticError) as original:
                        runtime.energy_total()
                    self.assertIs(original.exception, failure)
                else:
                    with self.assertRaisesRegex(
                        FloatingPointError, "global strain energy"
                    ) as caught:
                        runtime.energy_total()
                    self.assertIs(
                        caught.exception.__cause__, failure if COMM.rank == COMM.size - 1 else None
                    )
            self._close(runtime.energy_total(), 0.0)
            invalid_plastic = ConstitutiveWork(has_plastic_flow=True, plastic=np.nan)
            invalid_hourglass = ConstitutiveWork(hourglass_work_correction=np.nan)
            cases = [
                (
                    update,
                    "_update_plasticity_local",
                    RuntimeError("local update failed"),
                    "local update failed",
                ),
                (checks, "verdict_lanes", RuntimeError("checks failed"), "checks failed"),
                (checks, "verdict_lanes", [False] * 3, "3 flags, expected 4"),
                (
                    update,
                    "_update_plasticity_local",
                    (0.0, invalid_hourglass),
                    "published-minus-point work",
                ),
                (
                    update,
                    "_update_plasticity_local",
                    (0.0, invalid_plastic),
                    "plastic-work booking",
                ),
            ]
            for owner, method, result, reason in cases:
                # A single side effect either raises or returns one trial.
                injected = patch.object(owner, method, side_effect=[result])
                with injected if COMM.rank == COMM.size - 1 else nullcontext():
                    with self.assertRaisesRegex((RuntimeError, ValueError), reason):
                        solver.advance(dt)
                self._check(solver.step == 0 and solver.time == 0.0, reason)
                self._check(runtime.trial.nonfinite[0] is None, reason)
                self._close(solver.velocity.values, before, atol=0.0, rtol=0.0)
                self._close(solver.displacement.values, 0.0)
            solver.advance(dt)
            solver.finish()
            self._check(solver.step == 1 and solver.time == dt, "clean retry failed")

    def test_plastic_work_failure_restores_shear_trial(self) -> None:
        from imppy.constitutive import runtime

        x, geometry = material_cells()
        dt = 1e-6
        for model in ("hypo", "hyper"):
            cfg = configuration(model=dict(constitutive_model=model))
            with redirect_stdout(io.StringIO()):
                owner = MaterialStateAdapter.build(
                    cfg, geometry, [0], comm=COMM if COMM.size > 1 else None
                )
            displacement = owner.runtime.displacement.vec.NumPy()
            displacement[: len(x)] = 0.05 * x[:, 1]
            owner.runtime.velocity.vec.NumPy()[:] = displacement / dt
            failure = ArithmeticError("invalid point work")
            fault = patch.object(runtime, "_integrate_plastic_work", side_effect=failure)
            with fault if COMM.rank == COMM.size - 1 else nullcontext():
                with self.assertRaisesRegex(
                    RuntimeError, "plastic-energy accounting failed"
                ) as caught:
                    owner.advance(dt)
            if COMM.size == 1:
                self.assertIs(caught.exception.__cause__, failure)
            else:
                self.assertIn("invalid point work", str(caught.exception))
            self._close(owner.history.eqp.vec.NumPy(), 0.0, atol=0, rtol=0)
            self._close(owner.cauchy_stress(), 0.0, atol=0, rtol=0)
            owner.advance(dt)
            owner.accept(step=0, time=0.0)
            self._check(bool(np.all(owner.history.eqp.vec.NumPy() > 0)), "no flow on retry")
            self._check(owner.runtime.energy_transfers.plastic > 0, "no plastic work on retry")

    def test_energy_transfer_groups(self) -> None:
        """Check that history-row groups relabel each booked field once."""
        from imppy.constitutive.energy import PUBLISHED_GROUPS, EnergyTransfers, published

        names = [f.name for f in fields(EnergyTransfers)]
        transfers = EnergyTransfers(
            **{  # type: ignore[arg-type]
                name: (True if name == "kink_warned" else float(i + 2))
                for i, name in enumerate(names)
            }
        )
        value = {name: getattr(transfers, name) for name in names}
        expected = dict(
            dissipation=dict(
                plastic=value["plastic"], damage=value["damage"], friction=value["fric"]
            ),
            viscous_dissip=dict(bulk_viscosity=value["visc"], contact_damping=value["damp"]),
            artificial_work=dict(
                algorithmic=value["artif"],
                distortion_control=value["dc"],
                kinematic_contact=value["kc"],
                corner_force=value["corner_force"],
            ),
            removed_energy=dict(
                internal=value["removed_internal"],
                kinetic=value["removed_kinetic"],
                contact=value["removed_contact"],
            ),
            thermal_exchange=value["thermal_exchange"],
            shares=dict(
                plastic=dict(plate=value["plastic_plate"], bullet=value["plastic_bullet"]),
                removed_internal=dict(
                    damage=value["removed_damage"],
                    collapse=value["removed_collapse"],
                    geometric=value["removed_geometric"],
                ),
                algorithmic=dict(
                    hourglass=value["hourglass"],
                    strain_rate_viscosity=value["strain_rate_viscosity"],
                ),
            ),
            energy_injection=dict(
                bulk_viscosity=value["bulk_injection"],
                strain_rate_viscosity=value["strain_rate_viscosity_injection"],
                hourglass=value["hourglass_injection"],
            ),
            counts=dict(
                nonfinite_increments=value["numerical_nonfinite"],
                pressure_regularization_points=value["pclamp_events"],
                pressure_regularization_steps=value["pclamp_steps"],
            ),
            diagnostics=dict(
                damage_truncated=value["damage_truncated"],
                kink=value["kink_total"],
                kink_warned=value["kink_warned"],
            ),
        )
        self.assertEqual(published(transfers), expected)

        def leaves(spec: str | dict[str, Any]) -> list[str]:
            return (
                [spec] if isinstance(spec, str) else [x for s in spec.values() for x in leaves(s)]
            )

        self.assertEqual(sorted(leaves(PUBLISHED_GROUPS)), sorted(names))
        self.assertEqual(len(set(value.values())), len(names))

    def test_thermal_and_strain_monitor(self) -> None:
        """Extrema follow live points while the probe keeps its volume."""
        cfg = configuration(
            geometry=dict(probe_x0=0.0005, probe_y0=0.0005, probe_r=0.001, probe_z=0.001),
            thermal=dict(enable=True),
            distortion=dict(delete_collapsed_elements=True),
        )
        with mesh_fixture(interior=False) as mesh, output_directory() as folder:
            solver = self._solver(cfg, mesh)
            mat = solver.material.runtime
            state = self._required(mat.thermal, "thermal account")
            plate = mat.gp.mat_idx == 0
            strain = mat.history.eqp.vec.NumPy()
            upper = solver.geometry.reference_points[:, 2] > 0.0005
            strain[:] = np.where(plate, np.where(upper, 0.375, 0.125), 0.0625)
            # Two 1 mm cubes. Heat in joules is volume times rho c dT.
            hot = 1e-9 * 2770 * 875 * 40
            cold = 1e-9 * 7850 * 452 * 10
            active = np.ones_like(strain)
            state.pending[:] = state.capacity * np.where(plate, 40, 10)
            state.commit(state.prepare(active), active)
            state.pending.fill(5.0)  # Trial heat must stay pending.
            with closing(SimulationMonitor(cfg, solver, folder, stream=io.StringIO())) as monitor:
                for body, count, peak, low, high, theta, stored in (
                    (None, 16, 0.375, 303, 333, 40 / 482, hot + cold),
                    (0, 8, 0.0625, 303, 303, 10 / 1500, cold),
                    (1, 0, 0, 0, 0, 0, 0),
                ):
                    if body is not None:
                        solver.cells.array[solver.bodies == body] = 0.0
                        after = mat.gp.active_weights(cfg, solver.cells)
                        state.remove_activity(active, after)
                        active = after
                    row = monitor.observe(replace_last=body is not None)
                    t = self._required(row.thermal, "thermal measurements")
                    readings = row.max_eqv_plast_strain, row.mean_probe_eqv_plast_strain
                    extrema = t.min_temp, t.max_temp, t.max_homologous_temp
                    heat = t.thermal_input_energy, t.stored_thermal_energy, t.removed_thermal_energy
                    self._close(
                        (*readings, t.active_thermal_point_count), (peak, 0.25, count), rtol=2e-14
                    )
                    self._close(extrema, (low, high, theta), rtol=2e-14)
                    self._close(
                        (*heat, t.thermal_energy_residual),
                        (hot + cold, stored, hot + cold - stored, 0),
                        rtol=2e-14,
                        atol=1e-15,
                    )
                self._close(state.pending, 5.0, rtol=0, atol=0)
                self._close(monitor.peeq.evaluate(integrate=None), 0.25, rtol=2e-14)
                if np.any(plate):
                    state.input_heat = np.inf
                with self.assertRaisesRegex(
                    (ValueError, RuntimeError), "non-finite thermal monitor"
                ):
                    monitor.observe(replace_last=True)
                strain[plate] = np.nan
                with self.assertRaisesRegex(
                    RuntimeError, "PEEQ observation|mean_probe_eqv_plast_strain"
                ):
                    monitor.peeq.evaluate(integrate=None)

    def test_strain_limit_coverage(self) -> None:
        """Only finite limits on active points can cause a crossing."""
        cfg = configuration(distortion=dict(delete_collapsed_elements=True))
        plate = replace(cfg.properties.plate, eqp_calib=0.25, eqp_calib_src="card")
        cfg = replace(cfg, properties=replace(cfg.properties, plate=plate))
        with mesh_fixture() as mesh:
            solver = self._solver(cfg, mesh)
            history = solver.validity
            mat = solver.material.runtime
            limits = mat.jc.eqp_calib
            strain = mat.history.eqp.vec.NumPy()
            strain[:] = np.where(mat.gp.mat_idx == 0, 0.25, 1.0)
            self._check(not history.eqp_crossing(limits), "equality or undeclared limit flagged")
            strain[mat.gp.mat_idx == 0] = np.nextafter(0.25, 1.0)
            history.observe_eqp(limits, step=1, time=1e-9, dt_step=1e-9, monitor=io.StringIO())
            solver.cells.array[solver.bodies == 0] = 0.0
            self._check(not history.eqp_crossing(limits), "inactive point flagged")
            for step, end, crossed in ((1, 2e-9, False), (2, 1e-9, False), (2, 2e-9, True)):
                report = validity.model_validity_report(
                    cfg, history, accepted_interval_end=(step, end)
                )
                channel = report["channel_coverage"]["eqp"]
                self.assertEqual(channel["status"], "PARTIAL_LIMIT_COVERAGE")
                self.assertEqual(channel["bodies_with_limit"], ["plate"])
                self.assertEqual(report["crossed"], crossed)

    def test_unbounded_strain_limits(self) -> None:
        # Exercise the large-array shortcut on the two-cell fixture.
        with mesh_fixture() as mesh, patch.object(validity, "UNBOUNDED_STRAIN_MIN_POINTS", 1):
            for mutable in (False, True):
                cfg = configuration(distortion=dict(delete_collapsed_elements=mutable))
                solver = self._solver(cfg, mesh)
                mat = solver.material.runtime
                strain, limits = mat.history.eqp.vec.NumPy(), mat.jc.eqp_calib
                strain.fill(0.5)
                self._check(not solver.validity.eqp_crossing(limits), "undeclared limit flagged")
                report = validity.model_validity_report(
                    cfg, solver.validity, accepted_interval_end=(1, 1e-9)
                )
                channel = report["channel_coverage"]["eqp"]
                self.assertEqual(channel["status"], "LIMIT_UNDECLARED")
                self.assertFalse(channel["checked"])
                # Endpoints stay infinite. A new interior limit must force
                # a scan on each nonempty partition.
                limits[1:2] = 0.25
                self._check(
                    solver.validity.eqp_crossing(limits) == bool(strain.size), "stale limit"
                )

    def test_initial_state(self) -> None:
        # Velocity is an initial datum, not a material increment at t=0.
        # An affine shear also supplies a nonzero first-step control.
        cases = [
            ("hypo", "gn", False, False),
            ("hypo", "jaumann", False, False),
            ("hyper", "gn", False, False),
            ("hypo", "gn", True, True),
        ]
        for native in (False, True) if COMM.size == 1 else (True,):
            for model, rate, thermal, removal in cases:
                with self.subTest(
                    native=native, model=model, rate=rate, thermal=thermal, removal=removal
                ):
                    cfg = configuration(
                        kernels=dict(use_cpp=native),
                        model=dict(constitutive_model=model, stress_rate=rate),
                        thermal=dict(enable=thermal),
                        distortion=dict(delete_collapsed_elements=removal),
                    )
                    with mesh_fixture() as mesh:
                        velocity = np.zeros_like(mesh.coordinates)
                        velocity[:, 0] = 1e3 * mesh.coordinates[:, 1]
                        solver = self._solver(cfg, mesh, velocity=velocity.T.ravel())
                        self._check(
                            solver.time == 0.0 and solver.step == 0,
                            "constructor advanced the clock",
                        )
                        self._close(solver.velocity.values, velocity.T, rtol=0.0, atol=0.0)
                        self._close(
                            self._required(
                                solver.material.runtime.kinematics.preparation.record,
                                "initial kinematics",
                            ).velocity,
                            velocity.T.ravel(),
                            rtol=0.0,
                            atol=0.0,
                        )
                        self._close(solver.material.cauchy_stress(), 0.0, rtol=0.0, atol=0.0)
                        for name in ("eqp", "damage", "damage_init"):
                            self._close(
                                getattr(solver.material.history, name).vec.NumPy(),
                                0.0,
                                rtol=0.0,
                                atol=0.0,
                            )
                        self._check(
                            solver.material.runtime.energy_transfers.plastic == 0.0,
                            "plastic work at time zero",
                        )
                        snapshot = solver.transactions.state.committed_energy[0]
                        if removal:
                            self._check(
                                snapshot is not None, "initial removal-energy snapshot is missing"
                            )
                            self._close(snapshot, 0.0, rtol=0.0, atol=0.0)
                        else:
                            self._check(
                                snapshot is None, "inactive removal allocated an energy snapshot"
                            )
                        if thermal:
                            room = np.where(
                                solver.material.layout.mat_idx == 0,
                                cfg.properties.plate.t_room,
                                cfg.properties.bullet.t_room,
                            )
                            self._close(
                                self._required(
                                    solver.material.history.T, "initial temperature"
                                ).vec.NumPy(),
                                room,
                                rtol=0.0,
                                atol=0.0,
                            )
                        with redirect_stdout(io.StringIO()):
                            solver.advance(1e-9)
                        stress = solver.material.cauchy_stress()
                        peak = solver.parallel.global_max(
                            float(np.max(np.abs(stress), initial=0.0))
                        )
                        self._check(
                            solver.time > 0.0 and solver.step == 1 and peak > 0.0,
                            "first physical shear step did not activate material response",
                        )
                        # One rank's stop request is agreed at the next
                        # admission; the accepted state stays.
                        clock = (solver.time, solver.step)
                        solver.stop_request[0] = 2.0 if COMM.rank == COMM.size - 1 else 0.0
                        with self.assertRaises(StopRequested) as stopped:
                            solver.advance(1e-6)
                        self.assertEqual(
                            (stopped.exception.code, stopped.exception.exit_code), (2, 124)
                        )
                        self._check(
                            (solver.time, solver.step) == clock, "a stop request advanced the clock"
                        )
                        solver.stop_request[0] = 0.0

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_corotated_elastic_trial(self) -> None:
        from imppy.constitutive.kernels import cpp_kernels, python_kernels

        # An equation check, independent of either implementation: an
        # initially unstressed material with D_xy=gamma_dot/2 acquires
        # tau_xy=mu*gamma_dot*dt. Include unequal moduli/rates and
        # prestress rotation, so a missing factor of two cannot pass
        # activation alone.
        R = _rotation_z(0.37)
        rotations = np.stack((np.eye(3), R, np.eye(3)))
        previous = np.array([np.zeros((3, 3)), np.diag([2e6, -2e6, 0.0]), np.zeros((3, 3))])
        rate = np.array(
            [
                [[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[1.0, 0.5, 0.0], [0.5, -0.25, 0.0], [0.0, 0.0, -0.75]],
                [[0.0, 0.0, -3.0], [0.0, 0.0, 0.0], [-3.0, 0.0, 0.0]],
            ]
        )
        mu = np.array([3e9, 8e9, 2e9])
        dt = 1e-7
        expected = (
            rotations @ previous @ rotations.transpose(0, 2, 1) + 2 * mu[:, None, None] * dt * rate
        )
        python_trial = python_kernels().trial_gn(rotations, previous, rate, mu, dt)
        native_trial = cpp_kernels(1).trial_gn(rotations, previous, rate, mu, dt)
        for trial in (python_trial, native_trial):
            np.testing.assert_allclose(trial, expected, rtol=2e-13, atol=1e-8)
        np.testing.assert_allclose(native_trial, python_trial, rtol=2e-13, atol=1e-8)

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_small_strain_elastic_response(self) -> None:
        x, geometry = material_cells()
        # Uniaxial elastic strain pins both K and mu. Hypo gives
        # log1p(eps); hyper gives p=K*log(1+eps)/(1+eps) and deviator
        # proportional to eps*(2+eps)/(1+eps). Their relative linearization
        # errors are O(eps), with leading coefficients <=2. Allow 8*eps
        # plus rounding of the affine geometry/rates at the elastic-modulus
        # scale.
        strain = 1e-6
        dt = 1e-7
        for native in (False, True):
            for model in ("hypo", "hyper"):
                with self.subTest(native=native, model=model, elastic_bulk=True):
                    cfg = configuration(
                        kernels=dict(use_cpp=native),
                        model=dict(constitutive_model=model, stress_rate="gn"),
                    )
                    owner = _material(cfg, geometry)
                    u = np.zeros_like(x)
                    u[:, 0] = strain * x[:, 0]
                    _first_step(owner, u, dt)
                    K, mu = cfg.properties.plate.kappa, cfg.properties.plate.mu
                    expected = np.diag(
                        [
                            (K + 4.0 * mu / 3.0) * strain,
                            (K - 2.0 * mu / 3.0) * strain,
                            (K - 2.0 * mu / 3.0) * strain,
                        ]
                    )
                    tolerance = dict(
                        rtol=8.0 * strain, atol=128.0 * np.finfo(float).eps * max(K, mu)
                    )
                    stress = owner.cauchy_stress()
                    np.testing.assert_allclose(
                        stress, np.broadcast_to(expected, stress.shape), **tolerance
                    )
                    np.testing.assert_allclose(owner.history.p.vec.NumPy(), K * strain, **tolerance)
                    np.testing.assert_array_equal(owner.history.eqp.vec.NumPy(), 0.0)

    def test_excluded_cell_thermal_work(self) -> None:
        """A staged cell stays at its old volume and temperature."""
        from mpi4py import MPI

        x, geometry = material_cells()
        for model in ("hypo", "hyper"):
            for native in (False, True):
                cfg = configuration(
                    MPI.COMM_SELF,
                    kernels=dict(use_cpp=native),
                    model=dict(constitutive_model=model),
                    debug=dict(store_strain_tensors=True),
                    thermal=dict(enable=True, dilatation=True),
                )
                owner = MaterialStateAdapter.build(cfg, geometry, np.array([0], np.int32))
                mat = owner.runtime
                temperature = self._required(owner.history.T, "temperature").vec.NumPy()
                saved = owner.snapshot()
                active = np.ones(mat.gp.n_gp)
                displacement = 0.001 * x.T.ravel()
                mat.displacement.vec.NumPy()[:] = displacement
                mat.velocity.vec.NumPy()[:] = displacement / 1e-6
                mat.trial.excluded[0] = np.ones(mat.gp.n_gp, dtype=bool)
                owner.advance(1e-6)
                proposal = mat.prepare_temperature(active, damage=None, release=None)
                mat.publish_temperature(proposal, active)
                np.testing.assert_array_equal(temperature, cfg.properties.plate.t_room)
                np.testing.assert_array_equal(owner.history.p.vec.NumPy(), 0.0)
                np.testing.assert_array_equal(active, 1.0)
                owner.restore(saved)
                mat.trial.excluded[0] = None
                mat.displacement.vec.NumPy()[:] = displacement
                mat.velocity.vec.NumPy()[:] = displacement / 1e-6
                owner.advance(1e-6)
                owner.accept(step=0, time=0.0)
                self.assertTrue(np.all(temperature < cfg.properties.plate.t_room))
                self.assertTrue(np.all(owner.history.p.vec.NumPy() > 0.0))

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_isentropic_volume_change(self) -> None:
        """Recover temperature and pressure after a volume change."""
        x, geometry = material_cells()
        dt = 1e-6
        for native in (False, True):
            for model in ("hypo", "hyper"):
                cfg = configuration(
                    kernels=dict(use_cpp=native),
                    model=dict(constitutive_model=model),
                    thermal=dict(enable=True, dilatation=True),
                )
                owner = _material(cfg, geometry)
                body = cfg.properties.plate
                for delta in (5.0, -4.0):
                    with self.subTest(model=model, native=native, delta=delta):
                        J, pressure, energy = _isentropic_volume(body, delta, model)
                        saved = owner.snapshot()
                        runtime = owner.runtime
                        _first_step(owner, (J ** (1 / 3) - 1) * x, dt)
                        temperature = self._required(owner.history.T, "temperature").vec.NumPy()
                        self._close(temperature, body.t_room + delta, rtol=0, atol=1e-9)
                        self._close(owner.history.p.vec.NumPy(), pressure, rtol=2e-11, atol=0)
                        self._close(owner.history.eqp.vec.NumPy(), 0.0, rtol=0, atol=0)
                        # The reference volume is one cubic metre.
                        self._close(runtime.memory.w_ref[0], energy, rtol=2e-10, atol=0)
                        self._close(owner.energy_per_element(), [energy], rtol=2e-10, atol=0)
                        self._close(owner.energy_total(), energy, rtol=2e-10, atol=0)
                        owner.restore(saved)
                        self._close(temperature, body.t_room, rtol=0, atol=0)

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_thermal_plastic_response(self) -> None:
        x, geometry = material_cells()
        reference = {}
        for native in (False, True):
            for model, rate in (("hypo", "gn"), ("hypo", "jaumann"), ("hyper", "gn")):
                with self.subTest(native=native, model=model, rate=rate):
                    cfg = configuration(
                        kernels=dict(use_cpp=native),
                        model=dict(constitutive_model=model, stress_rate=rate),
                        thermal=dict(enable=True),
                    )
                    owner = _material(cfg, geometry)
                    room = self._required(owner.history.T, "initial temperature").vec.NumPy().copy()
                    u = np.zeros_like(x)
                    u[:, 0] = 0.05 * x[:, 1]
                    _first_step(owner, u, 1e-5)
                    self.assertGreater(float(owner.history.eqp.vec.NumPy().max()), 0.0)
                    self.assertGreater(owner.runtime.energy_transfers.plastic, 0.0)
                    temperature = self._required(owner.history.T, "updated temperature").vec.NumPy()
                    self.assertGreater(float((temperature - room).max()), 0.0)
                    self.assertTrue(np.isfinite(owner.cauchy_stress()).all())
                    fields = (
                        owner.cauchy_stress().copy(),
                        owner.history.eqp.vec.NumPy().copy(),
                        temperature.copy(),
                    )
                    if not native:
                        reference[model, rate] = fields
                    else:
                        _compare_fields(fields, reference[model, rate])

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_plastic_diagnostics(self) -> None:
        """Check first-step tensor histories and work in simple shear."""
        from imppy.fem.kinematics import sym_from_components

        x, geometry = material_cells()
        displacement = np.zeros_like(x)
        displacement[:, 0] = 0.05 * x[:, 1]
        for native in (False, True):
            cfg = configuration(
                kernels=dict(use_cpp=native),
                debug=dict(pd_probe=True, store_strain_tensors=True, kink_diagnostic=True),
                model=dict(constitutive_model="hypo", stress_rate="gn"),
            )
            with redirect_stdout(io.StringIO()) as output:
                owner = MaterialStateAdapter.build(cfg, geometry, np.array([0], np.int32))
                owner.runtime.displacement.vec.NumPy()[:] = displacement.T.ravel()
                owner.runtime.velocity.vec.NumPy()[:] = displacement.T.ravel() / 1e-5
                saved = owner.snapshot()
                owner.advance(1e-5)
                owner.accept(step=0, time=0.0)
            self.assertIn("plate/bull=8/0", output.getvalue())
            strains = (
                self._required(owner.history.e, "elastic strain"),
                self._required(owner.history.ep, "plastic strain"),
            )
            elastic, plastic = (
                sym_from_components(*(f.vec.NumPy() for f in tensor)) for tensor in strains
            )
            mu = cfg.properties.plate.mu
            p = owner.history.p.vec.NumPy()
            stress = 2 * mu * elastic + p[:, None, None] * np.eye(3)
            self._close(stress, owner.cauchy_stress(), rtol=2e-13, atol=1e-6)
            # With one increment, the accumulated strain is the norm
            # of the plastic tensor. All eight points have equal weight.
            eqp = np.sqrt((2 / 3) * np.sum(plastic**2, axis=(1, 2)))
            self.assertTrue(np.all(eqp > 0))
            self._close(eqp, owner.history.eqp.vec.NumPy(), rtol=2e-12, atol=0)
            # Initial stress is zero and J=1, so the trial stress is
            # 2 mu (elastic + plastic). Contract it with half the flow.
            kink = mu * np.sum((elastic + plastic) * plastic) / len(p)
            self._close(owner.runtime.energy_transfers.kink_total, kink, rtol=2e-12, atol=0)
            owner.restore(saved)
            for tensor in strains:
                for field in tensor:
                    self._close(field.vec.NumPy(), 0.0, rtol=0, atol=0)

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_fused_hypo_reference_agreement(self) -> None:
        x, geometry = material_cells()
        # Five accepted athermal increments pass the two reference startup
        # calls and exercise the native fused hypo step. Mixed extension
        # and shear keep pressure, deviatoric stress and plastic strain
        # live.
        athermal: dict[str, list[tuple[Any, Any, Any]]] = {"gn": [], "jaumann": []}
        dt = 1e-6
        increment = np.array([[0.003, 0.01, 0.0], [0.0, -0.001, 0.0], [0.0, 0.0, 0.002]])
        for native in (False, True):
            for rate in ("gn", "jaumann"):
                cfg = configuration(
                    kernels=dict(use_cpp=native),
                    model=dict(constitutive_model="hypo", stress_rate=rate),
                )
                owner = _material(cfg, geometry)
                for step in range(5):
                    owner.runtime.displacement.vec.NumPy()[:] = (
                        (step + 1) * (x @ increment.T)
                    ).T.ravel()
                    owner.runtime.velocity.vec.NumPy()[:] = (x @ increment.T / dt).T.ravel()
                    owner.advance(dt)
                    owner.accept(step=step, time=step * dt)
                    fields = (
                        owner.cauchy_stress().copy(),
                        owner.history.p.vec.NumPy().copy(),
                        owner.history.eqp.vec.NumPy().copy(),
                    )
                    self.assertGreater(float(np.max(np.abs(fields[1]))), 0.0)
                    self.assertGreater(float(fields[2].max()), 0.0)
                    if not native:
                        athermal[rate].append(fields)
                    else:
                        _compare_fields(fields, athermal[rate][step])
                        if step >= 2:
                            self.assertIsNotNone(
                                self._required(owner.runtime.memory.cache, "material cache").get(
                                    "hypo_step"
                                )
                            )

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_prestress_rotation_objectivity(self) -> None:
        x, geometry = material_cells()
        # A pre-stressed body under rigid rotation must rotate its Cauchy
        # stress without plastic strain: sigma_new = R sigma_old R^T.
        rotation = _rotation_z(0.7)
        for native in (False, True):
            cfg = configuration(
                kernels=dict(use_cpp=native),
                model=dict(constitutive_model="hypo", stress_rate="gn"),
            )
            owner = _material(cfg, geometry)
            owner.history.s11.vec.NumPy()[:] = 1e6
            owner.history.s22.vec.NumPy()[:] = -1e6
            old = owner.cauchy_stress().copy()
            motion = x @ rotation.T - x
            _first_step(owner, motion, 1e-7)
            # Affine reconstruction and decomposition perturb a unit
            # stretch at binary64 rounding scale. The elastic increment
            # multiplies this by K and mu, including on nominally zero
            # components. Use the same modulus-scale allowance as the
            # elastic control above; a tolerance scaled only by the
            # prestress misses that operation.
            rounding = (
                128 * np.finfo(float).eps * max(cfg.properties.plate.kappa, cfg.properties.plate.mu)
            )
            np.testing.assert_allclose(
                owner.cauchy_stress(),
                rotation[None] @ old @ rotation.T[None],
                rtol=2e-12,
                atol=rounding,
            )
            np.testing.assert_array_equal(owner.history.eqp.vec.NumPy(), 0.0)

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_hyperelastic_unloading(self) -> None:
        x, geometry = material_cells()
        # Reversible elastic control for the multiplicative path.
        cfg = configuration(model=dict(constitutive_model="hyper"), kernels=dict(use_cpp=True))
        owner = _material(cfg, geometry)
        owner.runtime.displacement.vec.NumPy()[:] = (
            x @ np.diag([2e-5, -0.5e-5, 0.25e-5])
        ).T.ravel()
        owner.advance(1e-7)
        owner.accept(step=0, time=0.0)
        self.assertGreater(owner.energy_total(), 0.0)
        owner.runtime.displacement.vec.NumPy().fill(0.0)
        owner.advance(1e-7)
        owner.accept(step=1, time=1e-7)
        self.assertLess(float(np.abs(owner.cauchy_stress()).max()), 1e-3)

    def test_material_hourglass_contractions(self) -> None:
        """Check both modal contractions against exact products."""
        from fractions import Fraction as Q

        from imppy.regncontrol.hourglass_material import generalized_forces, matvec12

        rng = np.random.default_rng(20261204)
        matrix = np.ldexp(rng.standard_normal((3, 12, 12)), rng.integers(-300, 301, (3, 12, 12)))
        vector = np.ldexp(rng.standard_normal((3, 12)), rng.integers(-300, 301, (3, 12)))
        matrix[0] = 1.0
        vector[0] = np.tile([1e80, -1e80, 1.0, -1.0], 3)
        unit = Q(np.finfo(float).eps) / 2
        gamma = 24 * unit / (1 - 24 * unit)
        for values, weights in (
            (matrix, vector),
            (matrix[:, ::-1, ::-1], vector[:, ::-1]),
            (matrix[:0], vector[:0]),
        ):
            values.setflags(write=False)
            weights.setflags(write=False)
            before = values.copy(), weights.copy()
            for operation, transpose in ((matvec12, False), (generalized_forces, True)):
                result = operation(values, weights)
                self.assertEqual(result.shape, weights.shape)
                self.assertFalse(
                    np.shares_memory(result, values) or np.shares_memory(result, weights)
                )
                self.assertTrue(np.isfinite(result).all())
                for cell in range(len(values)):
                    for row in range(12):
                        terms = [
                            Q(values[cell, k, row] if transpose else values[cell, row, k])
                            * Q(weights[cell, k])
                            for k in range(12)
                        ]
                        exact = sum(terms, Q())
                        self.assertLessEqual(
                            abs(Q(result[cell, row]) - exact), gamma * sum(map(abs, terms), Q())
                        )
            np.testing.assert_array_equal(values, before[0])
            np.testing.assert_array_equal(weights, before[1])

    def test_kernel_rate_offsets(self) -> None:
        """A shared increment must give the same root as a point array."""
        from imppy.constitutive.kernels import cpp_kernels, python_kernels

        one = np.ones(3)
        zero = np.zeros(3)
        for kernels in (python_kernels(), cpp_kernels(1)):
            solve = kernels.solve_j2_linear
            args = dict(
                q0=2 * one,
                k0=2 * one,
                gmax=one,
                ep=zero,
                y0=one,
                dt=0.1,
                A=one,
                B=zero,
                n=one,
                C=0.1 * one,
                cap=one,
                epsdot0=one,
                use_rate=True,
            )
            expected = solve(**args, g_offset=0.1 * one)
            residual = 1.0 - 2.0 * expected - 0.1 * np.log((expected + 0.1) / 0.1)
            np.testing.assert_allclose(residual, 0.0, atol=2e-10)
            for offset in (0.1, np.array([0.1]), [0.1] * 3):
                np.testing.assert_array_equal(solve(**args, g_offset=offset), expected)
            with self.assertRaises(ValueError):
                solve(**args, g_offset=np.zeros((3, 1)))

    def test_energy_degradation_pair(self) -> None:
        """Check point and mean factors in both energy models."""
        from imppy.constitutive.kernels import cpp_kernels, python_kernels

        weights = np.array([1.0, 1.0, 0.0])
        one = np.ones(3)
        zero = np.zeros(3)
        point = np.array([0.25, 0.75, np.nan])
        mean = np.array([0.5, 0.5, np.nan])
        for kernels in (python_kernels(), cpp_kernels(1)):
            # One unit of shear energy and two of tension or compression.
            for law, args, data in (
                (
                    kernels.strain_energy_points,
                    (weights, np.array([2.0, -2.0, 0.0]), (one, -one, zero, zero, zero, zero)),
                    dict(kappa_gp=one, mu_gp=0.5 * one, mgp_diag=one, gp_J=None),
                ),
                (
                    kernels.hyper_energy_points,
                    (weights, one),
                    dict(
                        w_ref=3.0 * one,
                        w_dev=one,
                        u_plus=np.array([2.0, 0.0, 0.0]),
                        u_minus=np.array([0.0, 2.0, 0.0]),
                    ),
                ),
            ):
                np.testing.assert_array_equal(law(*args, **data), [3.0, 3.0, 0.0])
                np.testing.assert_array_equal(
                    law(*args, **data, d=point, dbar=mean), [1.25, 2.75, 0.0]
                )
                with self.assertRaisesRegex(ValueError, "both d and dbar"):
                    law(*args, **data, dbar=mean)
                with self.assertRaisesRegex(ValueError, "both d and dbar"):
                    law(*args, **data, d=point)
                with self.assertRaisesRegex(ValueError, "real d and dbar"):
                    law(*args, **data, d=point, dbar=one + 1j)

    def test_thermal_publication_and_restore(self) -> None:
        """A rejected update leaves the borrowed fields and heat intact."""
        from imppy.config import ThermalConfig
        from imppy.constitutive.thermal import AdiabaticState
        from imppy.constitutive.thermoelastic import MeanThermoelastic

        room = np.full(2, 300.0)
        temperature = room.copy()
        active = np.ones(2)
        capacity = np.full(2, 4.0)
        state = AdiabaticState.build(
            temperature,
            room,
            np.full(2, 500.0),
            capacity,
            active,
            ThermalConfig(True, True, 1.0, 0.0, 0.99, "abort"),
        )
        uncoupled = state.snapshot()
        law = MeanThermoelastic.build(
            room,
            capacity,
            np.zeros(2),
            active,
            active,
            np.arange(3),
            np.ones(2, dtype=np.int64),
            0.25,
        )
        state.enable_expansion(law, MeanThermoelastic.advance)
        state.stage_plastic(np.array([4.0, 8.0]))
        saved = state.snapshot()
        proposal = state.prepare(active, jacobian=active, degradation=active)
        with self.assertRaisesRegex(ValueError, "missing thermal expansion"):
            state.commit(replace(proposal, jacobian=None), active)
        with self.assertRaisesRegex(ValueError, "point layout"):
            state.commit(replace(proposal, thermal_energy_density=np.zeros(1)), active)
        np.testing.assert_array_equal(temperature, room)
        np.testing.assert_array_equal(state.pending, saved[1])
        self.assertEqual(state.input_heat, 0.0)

        state.commit(proposal, active)
        with self.assertRaisesRegex(ValueError, "missing thermal expansion"):
            state.restore(uncoupled)
        self.assertIs(state.volumetric_response, proposal.volumetric_response)
        np.testing.assert_array_equal(temperature, [301.0, 302.0])
        self.assertEqual(state.input_heat, 12.0)
        state.restore(saved)
        self.assertIs(state.temperature, temperature)
        self.assertIs(state.volumetric_response, saved[8])
        np.testing.assert_array_equal(temperature, room)
        np.testing.assert_array_equal(state.pending, saved[1])
        self.assertEqual(state.input_heat, 0.0)

    def test_thermoelastic_free_energy_derivatives(self) -> None:
        """Check Level-2 thermodynamic derivatives, not a full runtime."""
        from imppy.constitutive.kernels import cpp_kernels
        from imppy.constitutive.thermoelastic import MeanThermoelastic

        weights = 1e-10 * np.array([1.0, 0.8, 1.3, 0.7, 1.1, 0.9, 1.2, 1.0])
        T = np.array([301.0, 310.0, 320.0, 330.0, 340.0, 350.0, 360.0, 370.0])
        d = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
        room = np.full(8, 300.0)
        capacity = np.full(8, 3.6e6)
        alpha = np.full(8, 12e-6)
        kappa = np.full(8, 160e9)
        offsets = np.array([0, 8], np.int64)
        counts = np.array([8], np.int64)
        native = cpp_kernels(1).thermoelastic_advance
        for model in ("hypo", "hyper"):
            law = MeanThermoelastic.build(
                room, capacity, alpha, kappa, weights, offsets, counts, 0.3, model=model
            )
            for center in (0.93, 1.08):
                with self.subTest(model=model, mean_volume=center):
                    J = center + np.linspace(-0.015, 0.015, 8)
                    response = law.evaluate(T, J, d)
                    entropy_fd = np.empty(8)
                    hessian_fd = np.empty((8, 8))
                    delta_T = 0.01
                    for column in range(8):
                        perturbation = np.zeros(8)
                        perturbation[column] = delta_T
                        temp_plus = T + perturbation
                        temp_minus = T - perturbation
                        free_plus = float(np.sum(weights * law.free_energy(temp_plus, J, d)))
                        free_minus = float(np.sum(weights * law.free_energy(temp_minus, J, d)))
                        entropy_fd[column] = -(free_plus - free_minus) / (
                            2 * delta_T * weights[column]
                        )
                        hessian_fd[:, column] = (
                            law.evaluate(temp_plus, J, d).entropy
                            - law.evaluate(temp_minus, J, d).entropy
                        ) / (2 * delta_T)
                    hessian = (
                        np.diag(response.diagonal)
                        - response.rank[:, None]
                        * response.hprime[:, None]
                        * (law.fractions * response.hprime)[None, :]
                    )
                    self._close(entropy_fd, response.entropy, rtol=3e-7, atol=0.02)
                    self._close(hessian_fd, hessian, rtol=3e-7, atol=1e-5)
                    weighted = weights[:, None] * hessian
                    self._close(weighted, weighted.T, rtol=3e-13, atol=1e-20)
                    symmetric = np.sqrt(weights)[:, None] * hessian / np.sqrt(weights)[None, :]
                    self._check(
                        np.linalg.eigvalsh(symmetric).min() > 0.0,
                        "regular thermoelastic coupon has nonpositive heat capacity",
                    )

                    delta_J = 1e-5
                    heat = np.zeros(8)
                    plus_T, plus = law.advance(T, J, d, J + delta_J, d, heat)
                    _, minus = law.advance(T, J, d, J - delta_J, d, heat)
                    self._close(plus.entropy, response.entropy, rtol=3e-10, atol=2e-6)
                    self._close(minus.entropy, response.entropy, rtol=3e-10, atol=2e-6)

                    # bulk_* differentiate degraded pressure;
                    # response.pressure itself stores the effective
                    # (undamaged) pressure.
                    def pressure(value: Any) -> Any:
                        return law.cell_mean(d) * np.maximum(value.pressure, 0.0) + np.minimum(
                            value.pressure, 0.0
                        )

                    bulk_fd = (pressure(plus) - pressure(minus)) / (2 * delta_J)
                    self._close(
                        bulk_fd,
                        response.bulk_isothermal + response.bulk_adiabatic,
                        rtol=5e-7,
                        atol=100.0,
                    )
                    native_T, native_response = native(law, T, J, d, J + delta_J, d, heat)
                    self._close(native_T, plus_T, rtol=0.0, atol=1e-10)
                    self._close(native_response.entropy, plus.entropy, rtol=3e-10, atol=2e-6)
                    self._close(native_response.pressure, plus.pressure, rtol=3e-10, atol=1e-3)

    def test_compression_bound_counts_only_deforming_points(self) -> None:
        from mpi4py import MPI

        x, _ = material_cells()
        pair = build_geometry(
            np.vstack([x, x + 2.0]),
            [CellBatch("hexahedron", np.arange(16).reshape(2, 8))],
            {"hexahedron": standard_rule("hexahedron")},
        )
        # Both sets of points see J=1/8. The second body is rigid:
        # its kinematics must contribute neither pressure nor clamp events.
        dt = 1e-7
        u = np.tile(-0.5 * x, (2, 1)).T.ravel()
        for model in ("hypo", "hyper"):
            for native in (False, True):
                cfg = configuration(
                    MPI.COMM_SELF,
                    kernels=dict(use_cpp=native),
                    model=dict(constitutive_model=model),
                    limits=dict(j_comp_min=0.5),
                    scenario=dict(rigid_bullet=True),
                )
                owner = MaterialStateAdapter.build(cfg, pair, np.array([0, 1], np.int32))
                mat = owner.runtime
                self.assertIsNone(mat.thermal_bulk_bound())
                with self.assertRaisesRegex(ValueError, "finite dt"):
                    mat.update(0.0)
                mat.displacement.vec.NumPy()[:] = u
                mat.velocity.vec.NumPy()[:] = u / dt
                owner.advance(dt)
                owner.accept(step=0, time=0.0)
                k = cfg.properties.plate.kappa
                p = k * math.log(0.5) / 0.5
                values = owner.history.p.vec.NumPy()
                np.testing.assert_allclose(values[:8], p, rtol=2e-13)
                np.testing.assert_array_equal(values[8:], 0.0)
                self.assertEqual(mat.energy_transfers.pclamp_events, 8)
                self.assertEqual(mat.energy_transfers.pclamp_steps, 1)
                self.assertEqual(owner.energy_per_element()[1], 0.0)
                if model == "hyper":
                    expected = 0.5 * k * math.log(0.5) ** 2 + p * (0.125 - 0.5)
                    np.testing.assert_allclose(owner.energy_total(), expected, rtol=2e-13)

                # Without cached Jacobians, recompute from displacement.
                # Only the deformable cell changes its thermal state.
                coupled = configuration(
                    MPI.COMM_SELF,
                    kernels=dict(use_cpp=native),
                    model=dict(constitutive_model=model),
                    thermal=dict(enable=True, dilatation=True),
                    scenario=dict(rigid_bullet=True),
                )
                mat = MaterialStateAdapter.build(coupled, pair, np.array([0, 1], np.int32)).runtime
                mat.displacement.vec.NumPy()[:] = 0.001 * u
                mat.kinematics.J[0] = None
                activity = np.ones(mat.gp.n_gp)
                proposal = mat.prepare_temperature(activity, damage=None, release=None)
                mat.publish_temperature(proposal, activity)
                assert mat.thermal is not None and mat.thermal.jacobian is not None
                np.testing.assert_array_equal(activity, 1.0)
                np.testing.assert_allclose(mat.thermal.jacobian[:8], 0.9995**3, rtol=2e-14)
                np.testing.assert_array_equal(mat.thermal.jacobian[8:], 1.0)
                p_live = mat.history.p.vec.NumPy()
                self.assertTrue(np.all(p_live[:8] < 0))
                np.testing.assert_array_equal(p_live[8:], 0.0)
