"""Integration, hourglass, viscosity and distortion controls."""

import io
import sys
import unittest
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
from _feature_support import FeatureCase
from _mesh_fixture import (
    COMM,
    configuration,
    gmsh_hex_vertices,
    mesh_fixture,
    output_directory,
    run,
    tensor_hex_vertices,
)
from mpi4py import MPI

from imppy.fem.material import MaterialStateAdapter
from imppy.fem.operators import CellBatch, build_geometry, internal_force, standard_rule
from imppy.output import RunOutput
from imppy.regncontrol.stability import PrepassBound

if TYPE_CHECKING:
    from imppy.regncontrol import kernels
    from imppy.regncontrol.distributed import DistributedRegnControl


def _chain_rows(count: int) -> "kernels._Packed":
    from imppy.regncontrol import kernels

    return kernels.pack_impulse_rows(
        [
            (np.array([i, i + 1]), np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]), 2.0, 0.0)
            for i in range(count)
        ]
    )


def _float_warnings() -> np.errstate:
    return np.errstate(divide="warn", over="warn", under="ignore", invalid="warn")


class StabilizationFeatureTests(FeatureCase):
    """Integration, hourglass, viscosity and distortion controls."""

    def test_hourglass_work_channels(self) -> None:
        with mesh_fixture() as mesh, redirect_stdout(io.StringIO()):
            solver = self._solver(configuration(), mesh)
            work = solver.forces.numerical
            terms = work.energy_transfers
            physical = np.arange(1.0, 11.0, dtype=np.float64)
            physical[[2, 4]] *= -1
            viscous = np.array([-11.0, -6.0])
            # A displaced boundary would classify viscous work as storage.
            args = (
                (physical[:-1], np.ones(3)) if COMM.rank == COMM.size - 1 else (physical, viscous)
            )
            with self.assertRaisesRegex(ValueError, "ten kernel and two viscous"):
                work.record_hourglass_interval(*args)
            for scale in (1, 2):
                work.record_hourglass_interval(scale * physical, scale * viscous)
            # Work accumulates. Storage uses the last endpoint.
            expected = 3 * physical
            expected[8:] = 2 * physical[8:]
            invalid = np.array([1.0, np.nan]) if COMM.rank == 0 else viscous
            work.record_hourglass_interval(physical, invalid)
            self.assertEqual(terms.numerical_nonfinite, 1)
            self.assertEqual(terms.hourglass_injection, COMM.size * 3 * (3 + 5 + 11))
            np.testing.assert_array_equal(work.hourglass_physical, COMM.size * expected)
            np.testing.assert_array_equal(work.hourglass_total, COMM.size * 3 * viscous)
            solver.finish()

    def test_exact_cell_witness_domain(self) -> None:
        """A point outside the cell cannot prove a violation."""
        from imppy.fem import fold_certificate as fold
        from imppy.fem import validity

        wedge = np.array(
            [[0, 0, -1], [1, 0, -1], [0, 1, -1], [0, 0, 1], [1, 0, 1], [0, 1, 1]], float
        )
        for reference in (validity._HEX_CORNERS, wedge):
            trial = reference.copy()
            z = reference[:, 2]
            # J = 1 - 3z/4 stays above 0.1 inside, but is negative at z=2.
            trial[:, 0] *= 1 - 0.75 * z
            outside = np.array([-1]), np.array([0.25]), np.array([[0.0, 0.0, 2.0]])
            with patch.object(validity, "cell_witness", return_value=outside) as recover:
                proven, _ = fold.proven_fold(reference, trial, min_ratio=0.1, max_depth=2)
                self.assertFalse(proven)
                self.assertFalse(
                    fold.proven_threshold(reference, trial, min_ratio=0.1, max_depth=2)
                )
                recover.assert_called()

            # J = z² - 1/16 is positive at every corner, negative at z=0.
            trial[:, 0] = reference[:, 0] * (z - 0.25)
            trial[:, 1] = reference[:, 1] * (z + 0.25)
            self.assertEqual(fold.exact_corner_values(reference, trial), [15 / 16] * len(z))
            proven, detail = fold.proven_fold(reference, trial, min_ratio=0.1, max_depth=2)
            self.assertTrue(proven)
            self.assertEqual(detail["point"], "witness")
            self.assertTrue(fold.proven_threshold(reference, trial, min_ratio=0.1, max_depth=2))

            for check in (fold.proven_fold, fold.proven_threshold):
                with self.assertRaises(ValueError):
                    check(reference, trial + 1j, min_ratio=0.1, max_depth=2)
                with self.assertRaises(ValueError):
                    check(reference, trial, min_ratio=0.1, max_depth=-1)

    def test_polar_publication(self) -> None:
        """Only an SVD failure may select the per-point recovery path."""
        from functools import partial
        from unittest.mock import Mock

        import numpy.typing as npt

        from imppy.constitutive.kernels import python_kernels
        from imppy.fem.fields import ArrayField
        from imppy.fem.gauss_points import GpLayout, GpSvd, polar_decomp_svd

        geometry = build_geometry(
            np.vstack((np.zeros(3), np.eye(3))),
            [CellBatch("tetrahedron", np.arange(4)[None, :])],
            {"tetrahedron": standard_rule("tetrahedron", 0)},
        )
        gp = GpLayout(
            1,
            geometry.gp_counts,
            geometry.gp_offsets,
            np.zeros(1, np.int32),
            np.ones(1),
            np.ones(1),
            np.ones(1, bool),
            np.ones(1),
        )
        # Stretch x by 25% on a single linear tetrahedron.
        displacement = np.zeros(12)
        displacement[1] = 0.25
        svd = GpSvd([None], [None], [None])
        jacobians: list[npt.NDArray[np.float64] | None] = [None]
        checked, minimum_j, minimum_s = [False], [2.0], [3.0]
        decompose = partial(
            polar_decomp_svd,
            cfg=configuration(time=dict(dt_composite=True)),
            gp=gp,
            svd=svd,
            n_verts=4,
            u_h=ArrayField(displacement),
            r_old=None,
            gradient_cache_consistency_checked=checked,
            gp_J_all=jacobians,
            gp_J_min=minimum_j,
            gp_sigma_min=minimum_s,
        )
        kernels = python_kernels()
        trial = np.diag([1.25, 1.0, 1.0])[None]
        with self.assertRaisesRegex(RuntimeError, "gradN inconsistent"):
            decompose(np.eye(3)[None], kernels=kernels, geometry=geometry)
        for slot in (svd.S, svd.U, svd.Vt, jacobians):
            self.assertIsNone(slot[0])
        fault = Mock(side_effect=np.linalg.LinAlgError("collapse check failed"))
        with self.assertRaisesRegex(np.linalg.LinAlgError, "collapse check failed"):
            decompose(trial, kernels=replace(kernels, collapse_evidence=fault), geometry=geometry)
        self.assertIsNone(jacobians[0])
        self.assertEqual((checked, minimum_j, minimum_s), ([False], [2.0], [3.0]))
        with redirect_stdout(io.StringIO()):
            decompose(trial, kernels=kernels, geometry=geometry)
        self.assertEqual((checked, minimum_j, minimum_s), ([True], [1.25], [1.0]))
        np.testing.assert_array_equal(jacobians[0], [1.25])
        failed = replace(kernels, polar3=Mock(side_effect=np.linalg.LinAlgError))
        with redirect_stdout(io.StringIO()):
            rotation, factors = decompose(0.5 * trial, kernels=failed, geometry=geometry)
        self.assertIsNone(factors)
        for slot in (svd.S, svd.U, svd.Vt):
            self.assertIsNone(slot[0])
        np.testing.assert_array_equal(rotation[0], np.eye(3))
        self.assertAlmostEqual(minimum_j[0], 1.25 / 8)
        self.assertEqual(minimum_s[0], 0.5)
        self._close(jacobians[0], [1.25 / 8])

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_strain_rate_viscosity_power(self) -> None:
        from imppy.fem.forces import ForceAssembler

        # At F=I these affine fields give known D: pure compression
        # isolates c1 and pure shear isolates c2. Predict integral
        # dissipation from the actual reference weights/scales,
        # independently of force rates.
        x = 1e-3 * tensor_hex_vertices()
        geometry = build_geometry(
            x,
            [CellBatch("hexahedron", np.arange(8)[None, :])],
            {"hexahedron": standard_rule("hexahedron")},
        )
        for native in (False, True):
            for name, c1, c2, gradient in (
                ("compression", 0.125, 0.0, -32.0 * np.eye(3)),
                (
                    "shear",
                    0.0,
                    0.375,
                    np.array([[0.0, 32.0, 0.0], [32.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                ),
            ):
                with self.subTest(native=native, viscosity=name):
                    cfg = configuration(
                        kernels=dict(use_cpp=native),
                        regularization=dict(
                            enable_strain_rate_viscosity=True, strain_rate_c1=c1, strain_rate_c2=c2
                        ),
                    )
                    with redirect_stdout(io.StringIO()):
                        owner = MaterialStateAdapter.build(cfg, geometry, np.array([0], np.int32))
                        forces = ForceAssembler.build(cfg, owner)
                    velocity = x @ gradient.T
                    owner.runtime.velocity.vec.NumPy()[:] = velocity.T.ravel()
                    owner.prepare_metrics()
                    owner.runtime.accept_kinematics(owner.runtime.velocity.vec)
                    result = forces.evaluate()
                    rho, wave, length = forces.constants.T
                    D = 0.5 * (gradient + gradient.T)
                    trace = float(np.trace(D))
                    norm = float(np.linalg.norm(D - trace / 3.0 * np.eye(3)))
                    a = rho * c1 * length * wave
                    b = rho * c2 * length * length
                    expected = float(
                        np.sum(
                            owner.runtime.weights.reference_weights
                            * (a * min(trace, 0.0) ** 2 + b * norm**3)
                        )
                    )
                    self.assertGreater(expected, 0.0)
                    np.testing.assert_allclose(
                        self._required(result.strain_rate_viscosity_power, "viscous power"),
                        expected,
                        rtol=2e-12,
                        atol=0.0,
                    )
                    dt = 2e-7
                    removed = -float(
                        self._required(result.strain_rate_viscosity, "viscous force")
                        @ (dt * velocity.T.ravel())
                    )
                    np.testing.assert_allclose(removed, dt * expected, rtol=2e-12, atol=0.0)
                    self.assertIsNone(result.hourglass)
                    self.assertIsNone(result.hourglass_power)
                    booked = forces.record_dissipation(dt, result)
                    energy_transfers = owner.runtime.energy_transfers
                    np.testing.assert_allclose(
                        self._required(booked.strain_rate_viscosity, "viscous work"),
                        dt * expected,
                        rtol=2e-12,
                        atol=0.0,
                    )
                    self.assertIsNone(booked.bulk)
                    self.assertIsNone(booked.hourglass)
                    self.assertEqual(booked.total, booked.strain_rate_viscosity)
                    self.assertEqual(energy_transfers.artif, booked.total)
                    self.assertEqual(energy_transfers.strain_rate_viscosity, booked.total)
                    self.assertEqual(energy_transfers.hourglass, 0.0)
                    self.assertEqual(energy_transfers.strain_rate_viscosity_injection, 0.0)
                    self.assertEqual(energy_transfers.hourglass_injection, 0.0)

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_integration_and_hourglass_output(self) -> None:
        from imppy.reporting.output import model_scope

        labels = dict(
            viscous="VISCOUS_HOURGLASS_CONTROL",
            physical="HOURGLASS_SATURATION_DECOUPLED_FROM_MEAN_STRESS",
            material="MATERIAL_HOURGLASS_AT_GAUSS_POINTS",
        )
        with mesh_fixture() as mesh:
            x = mesh.coordinates
            for order, mode in (
                (1, "off"),
                (2, "off"),
                (0, "viscous"),
                (0, "physical"),
                (0, "material"),
            ):
                with self.subTest(order=order, mode=mode):
                    cfg = configuration(
                        kernels=dict(use_cpp=True),
                        model=dict(irs_order=order),
                        regularization=dict(hourglass_control=mode),
                        output=dict(vtk=True),
                    )
                    v = np.zeros_like(x)
                    v[:, 0] = 1e6 * x[:, 1] + 10.0 * (2 * x[:, 0] / 1e-3 - 1.0) * (
                        2 * x[:, 1] / 1e-3 - 1.0
                    )
                    solver = self._solver(cfg, mesh, velocity=v.T.ravel())
                    with output_directory() as folder:
                        output = RunOutput(cfg, solver, folder)
                        try:
                            output.observe()
                            with redirect_stdout(io.StringIO()):
                                run(solver, 1e-8)
                            output.observe()
                        finally:
                            output.close()
                        import h5py

                        with h5py.File(folder / "impact.vtkhdf") as handle:
                            data = handle["VTKHDF"]
                            self.assertEqual(data["Steps"].attrs["NSteps"], 2)
                            self.assertTrue(np.isfinite(data["PointData/sigma6"][:]).all())
                            if mode == "material":
                                self.assertEqual(
                                    data["CellData/material_hourglass_sigma6"].shape[1], 48
                                )
                                self.assertGreater(
                                    float(data["CellData/material_hourglass_eqp"][:].max()), 0.0
                                )
                    self.assertGreater(float(np.linalg.norm(solver.material.cauchy_stress())), 0.0)
                    self.assertEqual(
                        set(labels.values()).intersection(model_scope(cfg)),
                        set() if mode == "off" else {labels[mode]},
                    )
                    if mode in ("viscous", "physical"):
                        # No promoted integration points can contribute
                        # even when ordinary fields have nonzero stress.
                        control = solver.forces.hourglass
                        assert control is not None
                        mat = solver.material.runtime
                        self.assertEqual(control.material_field_maxima(mat), (0.0, 0.0))
                        self.assertFalse(control.material_eqp_crossing(mat, mat.jc.eqp_calib))
                        self.assertEqual(control.material_evidence(mat), (0, 0, 0, 0))
                        mask, stored = control.material_stored(mat, solver.cells.array)
                        np.testing.assert_array_equal(mask, np.zeros(mat.gp.n_gp, bool))
                        self.assertEqual(stored.size, 0)
                        minima = control.material_point_minima(
                            mat, mat.gp.active_mask(cfg, mat.cells)
                        )
                        self.assertTrue(all(x.size == 0 for x in minima))
                        self.assertGreater(
                            abs(solver.material.runtime.energy_transfers.hourglass), 0.0
                        )
                    elif mode == "material":
                        hourglass = solver.forces.hourglass
                        if hourglass is None or (group := hourglass.material_group()) is None:
                            self.fail("Expected an active material-hourglass group")
                        runtime = group["runtime"]
                        if runtime is None:
                            self.fail("Material-hourglass state was never initialized")
                        state = runtime.state
                        promoted = int(np.count_nonzero(state["promoted"]))
                        self.assertGreater(promoted, 0)
                        # No promoted cell was removed.
                        self.assertEqual(
                            hourglass.material_evidence(solver.material.runtime),
                            (
                                promoted,
                                promoted,
                                sum(state["cell_steps"]),
                                sum(state["iterations"]),
                            ),
                        )
                        self.assertGreater(solver.material.runtime.energy_transfers.plastic, 0.0)
                    self.assertEqual(
                        solver.material.runtime.energy_transfers.strain_rate_viscosity, 0.0
                    )
                    self.assertTrue(np.isfinite(solver.velocity.values).all())

    @unittest.skipUnless(COMM.size == 1, "serial feature check; run check-features")
    def test_viscous_step_work(self) -> None:
        with mesh_fixture() as mesh:
            x = mesh.coordinates
            for bulk in (False, True):
                cfg = configuration(
                    kernels=dict(use_cpp=True),
                    regularization=dict(
                        enable_bulk_visc=bulk, enable_strain_rate_viscosity=not bulk
                    ),
                    time=dict(dt_composite=True, dt_acc_budget=1e9) if bulk else {},
                )
                solver = self._solver(cfg, mesh, velocity=(-1e3 * x).T.ravel())
                energy_transfers = solver.material.runtime.energy_transfers
                if not bulk:
                    with redirect_stdout(io.StringIO()):
                        run(solver, 3e-9)
                    self.assertGreater(energy_transfers.strain_rate_viscosity, 0.0)
                    continue
                # each evaluation's bulk power P_n = (f_n
                # - f_stress,n).v_(n-1/2) is booked with the kick's
                # weights: 1/2 dt_prev when the preceding interval closes,
                # 1/2 dt for the coming one
                dt_prev = 0.0
                with redirect_stdout(io.StringIO()):
                    for endpoint in range(7):
                        if endpoint == 3:
                            solver.maximum_dt = 5e-10
                        v = solver.velocity.vec.NumPy().copy()
                        f_s = internal_force(
                            solver.forces.geometry,
                            solver.displacement.vec.NumPy().copy(),
                            solver.material.cauchy_stress(),
                            activity=np.asarray(solver.cells.array, dtype=float),
                        )
                        before = energy_transfers.visc
                        if endpoint < 6:
                            controller = solver.stability.dt
                            old_residual, old_ema = controller.resid_prev[0], controller.sdot_ema[0]
                            dt = solver.advance(1e-6)
                            weight = 0.5 * (dt_prev + dt)
                            # The measured residual closes the preceding
                            # interval, including when the coming step
                            # halves.
                            expected_ema = 0.98 * old_ema + 0.02 * abs(
                                controller.resid_prev[0] - old_residual
                            ) / max(dt_prev or dt, 1e-12)
                            self._check(
                                abs(controller.sdot_ema[0] - expected_ema)
                                <= 64 * np.finfo(float).eps * max(1.0, abs(expected_ema)),
                                "composite residual rate uses the closed interval duration",
                            )
                        else:
                            solver.finish()
                            dt = 0.0
                            weight = 0.5 * dt_prev
                        f = solver.internal
                        expected = weight * float(np.dot(f - f_s, v))
                        bound = (
                            weight
                            * 64
                            * np.finfo(float).eps
                            * float(np.dot(np.abs(f) + np.abs(f_s), np.abs(v)))
                        )
                        self._check(
                            expected > 0.0
                            and abs(energy_transfers.visc - before - expected) <= bound,
                            f"bulk-viscous booking at endpoint {endpoint}: "
                            f"{energy_transfers.visc - before!r} vs {expected!r}",
                        )
                        dt_prev = dt

    def test_contact_free_control_coordinates(self) -> None:
        with mesh_fixture(interior=False) as mesh:
            # Contact-free force endpoints still supply geometry to corner
            # force and composite-step diagnostics, including on the empty
            # MPI rank.
            for native in (False, True) if COMM.size == 1 else (True,):
                for corner_force, composite in ((True, False), (False, True), (True, True)):
                    with self.subTest(
                        native=native, corner_force=corner_force, composite=composite, contact=False
                    ):
                        cfg = configuration(
                            kernels=dict(use_cpp=native),
                            time=dict(dt_composite=composite),
                            distortion=dict(dc_mode="impulse", corner_force=corner_force),
                        )
                        velocity = np.tile([2.0, -1.0, 3.0], (len(mesh.coordinates), 1))
                        velocity[:, 0] += 1e3 * mesh.coordinates[:, 1]
                        solver = self._solver(
                            cfg, mesh, velocity=velocity.T.ravel(), dt=1e-10, contact=False
                        )
                        for _ in range(3):
                            endpoint = mesh.coordinates + solver.displacement.values.T
                            with redirect_stdout(io.StringIO()):
                                solver.advance(3e-10)
                            self._close(
                                solver.stability.state.coordinates_prev[0],
                                endpoint,
                                rtol=0.0,
                                atol=0.0,
                            )
                        with redirect_stdout(io.StringIO()):
                            solver.finish()
                        self._check(
                            solver.momentum.finalize(solver.velocity.vec.NumPy(), committed=True)[
                                "passed"
                            ],
                            "contact-free control lost momentum balance",
                        )

    def test_contact_bound_row_agreement(self) -> None:
        """Reject a scalar on one rank and retry on all ranks."""
        with mesh_fixture(interior=False) as mesh:
            cfg = configuration(kernels=dict(use_cpp=COMM.size > 1))
            solver = self._solver(cfg, mesh, contact=False)
            bounds = solver.stability.channel_bounds
            rows = np.zeros(len(mesh.coordinates))
            bad_rank = COMM.rank == COMM.size - 1
            self.assertEqual(bounds(None), (0.0, 0.0, 0.0))
            with self.assertRaisesRegex(ValueError, "contact stiffness"):
                bounds(0.0 if bad_rank else rows, cnode_acc=rows, require_contact=True)
            with self.assertRaisesRegex(ValueError, "contact damping"):
                bounds(rows, cnode_acc=0.0 if bad_rank else rows, require_contact=True)
            stability = solver.stability
            inv = stability.mass.inverse
            old = inv.copy()
            try:
                if bad_rank:
                    inv[0] = np.nan
                with self.assertRaisesRegex(ValueError, "inverse mass"):
                    bounds(rows)
                if bad_rank:
                    inv[0] = 2.0
                with self.assertRaisesRegex(ValueError, "mass-scaled"):
                    bounds(np.full_like(rows, np.finfo(float).max) if bad_rank else rows)
            finally:
                inv[:] = old
            self.assertEqual(bounds(rows, cnode_acc=rows, require_contact=True), (0.0, 0.0, 0.0))
            diag: dict[str, float | np.ndarray] = dict(
                knode_acc=rows, cnode_acc=rows, dt_pair_min=np.nan
            )
            self.assertEqual(stability.live_step_cap(dt_prev=0, contact_diag=diag).cap, 0)
            # A previously clipped interval may be smaller than the
            # floor. Refusing a new cut retains its length for output.
            finalize = stability.finalize_increment
            self.assertEqual(finalize(1, 1, 2, retime_allowed=True), (1, True))
            for cap, allowed in ((0.0, True), (1.0, True), (2.0, False)):
                self.assertEqual(finalize(3, cap, 2, retime_allowed=allowed), (3, False))
            with self.assertRaisesRegex(ValueError, "invalid live"):
                finalize(3, np.nan, 2, retime_allowed=True)

    def test_contact_pair_mass_scaling(self) -> None:
        """Only mass loss after a rebuild rescales its pair timestep."""
        with mesh_fixture(interior=False) as mesh:
            # At f=1/4 (rebuilt) and 1/16 (lagged), use sqrt(f) without
            # damping and the conservative factor f with damping.
            for damping, rebuilt, lagged in ((0.0, 0.5, 0.25), (0.125, 0.25, 0.0625)):
                cfg = configuration(
                    time=dict(contact_cfl=0.5),
                    contact=dict(damping_ratio=damping),
                    distortion=dict(delete_collapsed_elements=True),
                    regularization=dict(enable_bulk_visc=True, bv_b1=0.0625, bv_b2=1.5),
                )
                solver = self._solver(cfg, mesh)
                stability = solver.stability
                history = stability.transitions
                mass = stability.mass.array
                n = len(mesh.coordinates)
                rows = np.zeros(n)
                previous = mass.copy()
                last = COMM.rank == COMM.size - 1
                if last:
                    # Only node 1 carries a spring. Node 0 loses more mass
                    # outside its support. Component 2 limits the pair.
                    rows[1] = 8 * mass[1]
                    previous[0] *= 64
                    previous[2 * n + 1] *= 16
                history.prepass = PrepassBound(6e-10, rows, 4 * mass, damping * rows)
                solver.contact_diag["dt_pair_min"] = 1e-11
                dt = solver.advance(1e-8)
                first = self._required(solver.last_channels, "rebuilt pair selection")
                self._check(history.prepass is None and first["prepass"], "unconsumed rebuild")
                # Rebuilt rows use current mass.
                self._close(
                    [dt, first["lam_c"], first["contact_rate"]],
                    [0.5 * 6e-10 * rebuilt, 8, 8 * damping],
                    rtol=1e-13,
                )
                history.mass_base = previous
                solver.contact_diag.update(
                    dt_pair_min=8e-10, knode_acc=rows, cnode_acc=damping * rows
                )
                # For J = 1, only the last worker saw compression.
                old_J = self._required(history.previous_J, "previous volume ratios")
                old_J.fill(1.001 if last else 1.0)
                xi = (
                    0.0625
                    + 1.5**2 * stability.mesh_length / cfg.properties.c_wave * np.log(1.001) / dt
                )
                dt = solver.advance(1e-8)
                second = self._required(solver.last_channels, "lagged pair selection")
                self._close(
                    [dt, second["f_mass"], second["f_pair"], second["bv_dt_factor"]],
                    [0.5 * 8e-10 * lagged, 1 / 16, lagged, np.hypot(1, xi) - xi],
                    rtol=1e-13,
                )
                self._close(history.mass_base, mass)
                solver.finish()

    def test_contact_pair_retry(self) -> None:
        """Reject one worker's bad input and retry the same rebuild."""
        cfg = configuration(
            time=dict(contact_cfl=0.5), distortion=dict(delete_collapsed_elements=True)
        )
        with mesh_fixture(interior=False) as mesh:
            solver = self._solver(cfg, mesh)
            history = solver.stability.transitions
            mass = solver.stability.mass.array
            rows = np.ones(len(mesh.coordinates))
            worker = COMM.size - 1
            base = 2 * mass
            history.mass_base = base.copy()
            bound = PrepassBound(4e-10, rows, 4 * mass)
            history.prepass = bound
            error = RuntimeError if COMM.size > 1 else ValueError
            solver.contact_diag["knode_acc"] = 0.0 if COMM.rank == worker else rows
            with self.assertRaisesRegex(error, "invalid contact mass transition"):
                solver.advance(1e-8)
            solver.contact_diag["knode_acc"] = rows
            origin = f"rank {worker}: ValueError: " if COMM.size > 1 else ""
            bad_dt = np.nan if COMM.rank == worker else 4e-10
            with (
                patch.object(PrepassBound, "pair_timestep", return_value=bad_dt),
                self.assertRaisesRegex(error, origin + "invalid prepass pair timestep"),
            ):
                solver.advance(1e-8)
            self._check(history.prepass is bound, "lost frozen contact rows on rollback")
            self._close(history.mass_base, base)
            self._check(solver.step == 0 and solver.time == 0, "failed selection advanced time")
            self._close(solver.advance(1e-8), 1e-10, rtol=1e-13)
            solver.finish()

    def test_corner_force_interval(self) -> None:
        """Close removed corner work once on the original drift."""
        cfg = configuration(distortion=dict(dc_mode="impulse", corner_force=True))
        with mesh_fixture() as mesh:
            solver = self._solver(cfg, mesh)
            work = solver.work
            energy = work.energy_transfers
            endpoint = solver.parallel.vector()
            endpoint[:] = 0.0
            local = np.zeros_like(work.displacement_increment.NumPy())
            last = COMM.rank == COMM.size - 1
            if last:
                local[0] = -8
            with self.assertRaisesRegex((ValueError, RuntimeError), "without an interval"):
                work.stage_corner_force_removal(local, 2.0 if last else 0.0)
            work.displacement_increment[:] = 0.25
            work.corner_force_pending = True
            work.accept_interval(0.0, 0.0)
            work.internal_force_prev[:] = 0.0
            work.stage_event_force(endpoint, bulk=4.0 if last else 0.0)
            work.stage_event_force(endpoint, bulk=900.0)
            work.stage_corner_force_removal(local, 2.0 if last else 0.0)
            # Use the first pre-removal bulk power for the half step
            # but keep the new power for the next interval.
            values = work.complete_previous(
                endpoint,
                endpoint,
                corner_force_enabled=True,
                sums=(0.0,),
                prepare_sums=lambda: (1.0,),
                bulk=12.0 if last else 0.0,
                dt_previous=0.25,
            )
            self._close(values, [COMM.size])
            self._close(
                [
                    energy.corner_force,
                    work.corner_force_stats["E_removed"],
                    energy.visc,
                    work.bulk_level,
                ],
                [1.0, 2.0, 0.5, 12.0],
            )
            self._close(work.complete_corner_force(endpoint), 0.0)
            self._close(energy.corner_force, 1.0)
            self._close(work.corner_force_stats["E_removed"], 2.0)
            work.dc_pending[0] = (5.0, 1.0, 0.25)
            self._close(work.complete_cross("dc"), 2.0)
            with self.assertRaisesRegex(ValueError, "absent"):
                work.complete_cross("dc")
            work.discard()
            self._check(not work.corner_force_pending and work.bulk_level is None, "stale interval")

    def test_constraint_force_secants(self) -> None:
        with mesh_fixture(interior=False) as mesh:
            # Manufactured restoring force F=-k*u has force secant k.
            # Changing force at fixed coordinates must still record a
            # zero-motion jump.
            cfg = configuration(
                kernels=dict(use_cpp=True), distortion=dict(dc_mode="impulse", corner_force=True)
            )
            solver = self._solver(cfg, mesh, contact=False)
            nv = len(mesh.coordinates)
            bad = np.zeros(nv)
            if COMM.rank == COMM.size - 1:
                bad[0] = -1
            with self.assertRaisesRegex(ValueError, "CORNER_FORCE"):
                solver.stability.bounds(None, corner_force_rows=bad)
            slope = 8.0
            inverse_max = COMM.allreduce(float(np.max(solver.inverse, initial=0.0)), op=MPI.MAX)
            channels = (2.0 * slope * inverse_max, 2.0 * slope * inverse_max, 0.0)
            for shift in (2.0**-12, 2.0**-11):
                solver.displacement.values[0] = shift
                solver._corner_force.array[:nv] = -slope * shift
                solver.stability.observe_constraints(
                    dt_step=1e-12, dt_prev=1e-12, contact_diag={}, channels=channels
                )
            self._close(
                solver.stability.state.secant_max[0],
                slope,
                rtol=64.0 * np.finfo(float).eps,
                atol=0.0,
            )
            self._check(
                solver.stability.state.stats["transition_samples"] == 1,
                "contact-free force secant was skipped",
            )
            solver._corner_force.array[:nv] -= 1.0
            solver.stability.observe_constraints(
                dt_step=1e-12, dt_prev=1e-12, contact_diag={}, channels=channels
            )
            self._check(
                solver.stability.state.stats["zero_motion_jump"] == 1,
                "contact-free fixed-coordinate force jump was skipped",
            )

            # Deliberately exceed both budgets. The measured secant
            # must be counted separately from the supplied stiffness.
            solver.displacement.values[0] += 2.0**-11
            solver._corner_force.array[:nv] -= 1.0
            stability = solver.stability
            stability.dt.lambda_elem[0] = 16.0
            row = np.full(nv, 16.0 / inverse_max)
            stability.observe_constraints(
                dt_step=1.0, dt_prev=1.0, contact_diag=dict(knode_acc=row, cnode_acc=np.zeros(nv))
            )
            for key in ("elem_viol", "constraint_viol", "total_viol", "secant_capped_step"):
                self.assertEqual(stability.state.stats[key], 1, key)

    def test_distortion_point_map(self) -> None:
        """A point must refer to one local cell in both mask directions."""
        from imppy.regncontrol.body_policy import dc_masks, dc_selection
        from imppy.regncontrol.distortion_control import DistortionReferenceTables

        cfg = configuration(distortion=dict(dc_mode="impulse", dc_cell=True, dc_bodies="plate"))
        labels = np.array([0, 1], dtype=np.int32)
        parents = np.array([1, 0, 1], dtype=np.int64)
        selection = self._required(dc_selection(cfg, labels, parents), "body selection")
        np.testing.assert_array_equal(selection[2], [True, False])
        np.testing.assert_array_equal(selection[3], [False, True, False])
        self.assertFalse(selection[2].flags.writeable)
        self.assertFalse(selection[3].flags.writeable)

        tables = DistortionReferenceTables(
            gradN=np.zeros((3, 4, 3)),
            corner_gradN=None,
            elverts=np.arange(8, dtype=np.int64).reshape(2, 4),
            nvert=np.full(2, 4, dtype=np.int64),
            corner_counts=None,
            gp2el=parents,
            cell_body_labels=None,
            maxn=4,
        )
        points = labels[parents]
        elements, selected = dc_masks(cfg, tables, points)
        np.testing.assert_array_equal(elements, selection[2])
        np.testing.assert_array_equal(selected, selection[3])
        for invalid in (np.array([-1, 0, 1]), np.array([2, 0, 1])):
            with self.assertRaises(ValueError):
                dc_selection(cfg, labels, invalid)
            with self.assertRaises(ValueError):
                dc_masks(cfg, replace(tables, gp2el=invalid), points)
        with self.assertRaises(ValueError):
            dc_selection(cfg, labels, np.array([True, False]))
        with self.assertRaises(ValueError):
            dc_masks(cfg, tables, points[:1])

    def test_distortion_body_selection(self) -> None:
        with mesh_fixture(interior=False) as mesh:
            for selection in ("both", "plate", "bullet"):
                cfg = configuration(
                    kernels=dict(use_cpp=True),
                    distortion=dict(dc_mode="impulse", dc_cell=True, dc_bodies=selection),
                )
                solver = self._solver(cfg, mesh)
                x = mesh.coordinates
                nv = len(x)
                owned = mesh.owned_mask
                solver.displacement.values[0] = -0.91 * x[:, 0]
                solver.velocity.values[0] = -1e4 * x[:, 0]
                solver.material.prepare_metrics()
                if selection == "plate":
                    from imppy.regncontrol import runtime

                    # A failed local decomposition must reach the same
                    # reduction as every successful peer, including root.
                    error = (
                        RuntimeError("forced polar failure") if COMM.rank == COMM.size - 1 else None
                    )
                    with (
                        patch.object(
                            runtime,
                            "prepare_polar_metrics",
                            wraps=runtime.prepare_polar_metrics,
                            side_effect=error,
                        ),
                        self.assertRaisesRegex(RuntimeError, "forced polar failure"),
                    ):
                        solver.stability.update_metrics(dt_step=1e-8, time=0.0, residual=0.0)
                    solver.stability.update_metrics(dt_step=1e-8, time=0.0, residual=0.0)
                    self._close(solver.material.points.sigma_min[0], 0.09)
                solver.material.runtime.accept_kinematics(solver.velocity.vec)
                solver.parallel.publish(solver.displacement.vec.NumPy())
                solver.parallel.publish(solver.velocity.vec.NumPy())
                before = solver.velocity.values.copy()
                mass = solver.mass.array.reshape(3, nv)
                energy = 0.5 * COMM.allreduce(float(np.sum(mass[:, owned] * before[:, owned] ** 2)))
                solver.distortion.apply_impulse(
                    solver.velocity.vec.NumPy(),
                    1e-8,
                    np.zeros(3 * nv),
                    np.zeros(3 * nv),
                    step=0,
                    time=0.0,
                    monitor=io.StringIO(),
                )
                self._check(solver.distortion.dc.pgs_fail[0] is None, "projection failed")
                self._check(solver.distortion.dc.active_count[0] > 0, "projection did not activate")
                for body in (0, 1):
                    nodes = owned & ((x[:, 2] < 0.0) == bool(body))
                    change = COMM.allreduce(
                        float(np.sum((solver.velocity.values[:, nodes] - before[:, nodes]) ** 2))
                    )
                    selected = selection == "both" or selection == (
                        "plate" if body == 0 else "bullet"
                    )
                    self._check(
                        change > 0.0 if selected else change == 0.0,
                        "body selection was not respected",
                    )
                    p0 = COMM.allreduce(np.sum(mass[:, nodes] * before[:, nodes], axis=1))
                    p1 = COMM.allreduce(
                        np.sum(mass[:, nodes] * solver.velocity.values[:, nodes], axis=1)
                    )
                    self._close(p1, p0, rtol=2e-11, atol=1e-13)
                final = 0.5 * COMM.allreduce(
                    float(np.sum(mass[:, owned] * solver.velocity.values[:, owned] ** 2))
                )
                self._check(final <= energy * (1.0 + 1e-12), "projection added kinetic energy")
                self._close(
                    solver.material.runtime.energy_transfers.dc,
                    energy - final,
                    rtol=0.0,
                    atol=1e-10 * energy,
                )

    @unittest.skipUnless(COMM.size == 1, "local kernel check; run check-features")
    def test_cell_jacobians_and_correction_rows(self) -> None:
        from imppy.contact.kernels import cpp_kernels as contact_kernels
        from imppy.fem.admissibility import CellAdmissibility
        from imppy.regncontrol import cell_impulse, kernels

        # Four affine cells activate batched point algebra. Centre,
        # corner and off-centre derivatives have exact dyadic values.
        unit_cube = gmsh_hex_vertices()
        point_reference = np.tile(unit_cube, (4, 1))
        point_cells = np.arange(32, dtype=np.int64).reshape(4, 8)
        point_geometry = point_reference[point_cells]
        with (
            _float_warnings(),
            patch.object(
                cell_impulse, "_cell_jacobians_batched", wraps=cell_impulse._cell_jacobians_batched
            ) as batch,
        ):
            ratios, gradients = cell_impulse.cell_jacobians_reference(
                point_geometry,
                point_geometry * np.array([0.875, 1.0, 1.0]),
                np.array([[0.0, 0.0, 0.0], [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [0.5, 0.0, 0.0]]),
            )
            np.testing.assert_array_equal(ratios, np.full(4, 0.875))
            expected = np.zeros((4, 8, 3))
            expected[0] = (2.0 * unit_cube - 1.0) * np.array([0.25, 0.875 / 4.0, 0.875 / 4.0])
            expected[1, [0, 1, 3, 4]] = [
                [-1.0, -0.875, -0.875],
                [1.0, 0.0, 0.0],
                [0.0, 0.875, 0.0],
                [0.0, 0.0, 0.875],
            ]
            expected[2, [6, 7, 5, 2]] = [
                [1.0, 0.875, 0.875],
                [-1.0, 0.0, 0.0],
                [0.0, -0.875, 0.0],
                [0.0, 0.0, -0.875],
            ]
            expected[3] = expected[0]
            expected[3, :, 1:] *= 1.0 + 0.5 * (2.0 * unit_cube[:, 0, None] - 1.0)
            np.testing.assert_array_equal(gradients, expected)
            batch.assert_called_once()
        # Eight affine cells also activate fresh-witness row algebra.
        point_reference = np.tile(unit_cube, (8, 1))
        point_cells = np.arange(64, dtype=np.int64).reshape(8, 8)
        point_guard = CellAdmissibility.from_connectivity(
            point_reference, point_cells, contact_kernels(1), 0.05
        )
        point_u = np.zeros_like(point_reference)
        point_u[:, 0] = -0.125 * point_reference[:, 0]
        point_v = np.zeros_like(point_reference)
        point_v[:, 0] = -point_reference[:, 0]
        trial = cell_impulse.CellImpulseTrial(
            point_guard, kernels.python_kernels(), point_u.T.ravel(), np.ones(8), np.ones(192), 1.0
        )
        row_prepare = cell_impulse.CellImpulseTrial._new_row_values
        row_batches = []

        def require_rows(row_trial: Any, *args: Any, **kwargs: Any) -> Any:
            values = row_prepare(row_trial, *args, **kwargs)
            if values is None:
                self.fail("trial did not prepare new row values")
            row_batches.append(len(values[0]))
            return values

        with patch.object(cell_impulse.CellImpulseTrial, "_new_row_values", require_rows):
            self.assertTrue(trial.refresh(point_v.T.ravel()))
        self.assertEqual(row_batches, [8])
        self.assertTrue(trial.pending)
        self.assertEqual(len(trial.records), 8)
        for vertices, g, diagonal, target in trial.records.values():
            self.assertGreater(diagonal, 0.0)
            self.assertEqual(target, 0.0)
            np.testing.assert_array_equal(g.sum(axis=0), np.zeros(3))

    @unittest.skipUnless(COMM.size == 1, "local kernel check; run check-features")
    def test_prepared_pair_projection_and_row_products(self) -> None:
        # Interleaved elements and reversed row order activate owner
        # indexing. Identical dyadic rows have the exact projection
        # v=0; the first visited row receives each element's impulse.
        from imppy.regncontrol import kernels, pgs

        pair_nodes = np.tile(np.arange(8).reshape(4, 2), (2, 1))
        pair_gradient = np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]])
        pair_rows = kernels.pack_impulse_rows([(vs, pair_gradient, 1.0, 0.0) for vs in pair_nodes])
        initial = np.zeros(24)
        initial[:8] = [-1.0, 1.0, -2.0, 2.0, -3.0, 3.0, -4.0, 4.0]
        expected = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
        pair_velocity = initial.copy()
        pair_inverse = np.zeros(24)
        pair_inverse[:8] = 2.0
        pair_multipliers = np.zeros(8)
        with patch.object(pgs, "_owner_groups", wraps=pgs._owner_groups) as owner_index:
            applied = pgs.impulse_pair_sweep(
                pair_rows,
                np.arange(7, -1, -1),
                np.tile(np.arange(4), 2),
                0,
                pair_velocity,
                pair_inverse,
                pair_multipliers,
            )
            owner_index.assert_called_once()
        self.assertEqual(applied, 4)
        np.testing.assert_array_equal(pair_velocity, np.zeros(24))
        np.testing.assert_array_equal(pair_multipliers, expected)
        # Prepared nonempty blocks reuse only fixed coefficients:
        # new velocity/multiplier arrays still determine each update.
        python_bundle = kernels.python_kernels()
        prepare_pairs = self._required(python_bundle.prepare_impulse_pairs, "pair preparation")
        prepared_pairs = prepare_pairs(
            python_bundle,
            pair_rows,
            np.arange(7, -1, -1),
            np.tile(np.arange(4), 2),
            0,
            pair_inverse,
            8,
        )
        self.assertIsNotNone(prepared_pairs)
        # Sixteen padded physical rows exercise ordered fixed-product
        # batching. Two copies per owner give exact coupling 1 and
        # v=0, with only the first visited row taking its impulse.
        block_rows = kernels.pack_impulse_rows(
            [
                (np.arange(8) + 8 * (i % 8), np.vstack((pair_gradient, np.zeros((6, 3)))), 1.0, 0.0)
                for i in range(16)
            ]
        )
        block_inverse = np.zeros(192)
        block_inverse[:64].reshape(8, 8)[:, :2] = 2.0
        block_velocity = np.zeros(192)
        block_velocity[:64].reshape(8, 8)[:, :2] = np.arange(1.0, 9.0)[:, None] * [-1.0, 1.0]
        block_lam = np.zeros(16)
        args = (
            python_bundle,
            block_rows,
            range(15, -1, -1),
            np.tile(np.arange(8), 2),
            0,
            block_inverse,
            64,
        )
        # Reconstruct the same ordered impulses if either optional
        # grouping or batched products run out of scratch space.
        for fail in ("", "_pair_cross_batch", "_owner_groups"):
            with patch.object(
                pgs,
                fail or "_pair_cross_batch",
                wraps=pgs._pair_cross_batch,
                side_effect=MemoryError if fail else None,
            ) as batch:
                block_pairs = prepare_pairs(*args)
            self.assertIsNotNone(block_pairs)
            if fail:
                self.assertTrue(batch.called)
            else:
                batch.assert_called_once()
            trial = block_velocity.copy()
            block_lam.fill(0.0)
            self.assertEqual(block_pairs(trial, block_lam), 8)
            np.testing.assert_array_equal(trial, np.zeros(192))
            np.testing.assert_array_equal(block_lam, np.r_[np.zeros(8), np.arange(1.0, 9.0)])
        with patch.object(pgs, "_impulse_pair_coefficients", side_effect=MemoryError):
            self.assertIsNone(prepare_pairs(*args))
        custom = replace(python_bundle, impulse_sweep=lambda *args: None)
        self.assertIsNone(prepare_pairs(custom, *args[1:]))

        with patch.object(
            pgs,
            "_impulse_pair_coefficients",
            side_effect=AssertionError("fixed coefficients recomputed"),
        ):
            for scale in (1.0, 2.0):
                pair_velocity = scale * initial
                pair_multipliers = np.zeros(8)
                self.assertEqual(prepared_pairs(pair_velocity, pair_multipliers), 4)
                np.testing.assert_array_equal(pair_velocity, np.zeros(24))
                np.testing.assert_array_equal(pair_multipliers, scale * expected)
        # The shared row-product batch has exact dyadic values. A
        # nonzero target also checks that gradient/check subtract it
        # once, while the convergence gate still rejects these rows.
        row_target = np.arange(8, dtype=np.float64) * 0.25
        offsets, vertices, gradients, diagonal, _ = pair_rows
        check_rows = (offsets, vertices, gradients, diagonal, row_target)
        check_velocity = initial.copy()
        products_expected = np.tile([-1.0, -2.0, -3.0, -4.0], 2)
        row_workspace = kernels.python_global_impulse_workspace(check_rows, pair_inverse)
        row_output = np.empty(8)
        with (
            _float_warnings(),
            patch.object(
                kernels, "_row_products_uniform", wraps=kernels._row_products_uniform
            ) as row_batch,
        ):
            row_workspace.row_product(check_velocity, row_output)
            np.testing.assert_array_equal(row_output, products_expected)
            row_workspace.gradient(check_velocity, row_output)
            np.testing.assert_array_equal(row_output, products_expected - row_target)
            self.assertEqual(
                kernels._check(
                    check_rows, check_velocity, np.zeros(8), np.zeros(8), np.zeros(8), 0.0
                ),
                (False, 5.75, 0.0, 5.75),
            )
            self.assertEqual(row_batch.call_count, 3)

    @unittest.skipUnless(COMM.size == 1, "local kernel check; run check-features")
    def test_impulse_sweep_order_and_relaxation(self) -> None:
        from imppy.regncontrol import kernels

        # One physical row exercises all components and a fixed DOF.
        # v*=-M^-1 G.T gives the exact solution v=0, lambda=1.
        sweep_row = kernels.pack_impulse_rows(
            [(np.array([0, 1]), np.array([[1.0, 0.5, 0.25], [-1.0, -0.5, -0.25]]), 3.0, 0.0)]
        )
        sweep_inverse = np.array([1.0, 1.0, 2.0, 0.0, 4.0, 4.0])
        sweep_initial = np.array([-1.0, 1.0, -1.0, 0.0, -1.0, 1.0])
        sweep_velocity = sweep_initial.copy()
        sweep_lam = np.zeros(1)
        kernels._sweep(sweep_row, [0], sweep_velocity, sweep_inverse, sweep_lam)
        np.testing.assert_array_equal(sweep_velocity, np.zeros(6))
        np.testing.assert_array_equal(sweep_lam, [1.0])
        sweep_velocity = sweep_initial.copy()
        sweep_lam = np.zeros(1)
        for _ in range(2):
            kernels._sweep(sweep_row, [0], sweep_velocity, sweep_inverse, sweep_lam, 0.5)
        np.testing.assert_array_equal(sweep_velocity, 0.25 * sweep_initial)
        np.testing.assert_array_equal(sweep_lam, [0.75])
        # The second row must read the first row's updated velocity.
        chain = _chain_rows(2)
        chain_velocity = np.zeros(9)
        chain_velocity[:3] = [-1.0, 0.0, 1.0]
        chain_lam = np.zeros(2)
        kernels._sweep(chain, [0, 1], chain_velocity, np.ones(9), chain_lam)
        np.testing.assert_array_equal(chain_velocity, np.r_[[-0.5, 0.25, 0.25], np.zeros(6)])
        np.testing.assert_array_equal(chain_lam, [0.5, 0.75])

    @unittest.skipUnless(COMM.size == 1, "local kernel check; run check-features")
    def test_impulse_preflight_tolerances(self) -> None:
        from imppy.regncontrol import kernels

        # Each rate is 3 and its absolute-term sum is 3. With
        # dt=1/4 and tolerance=1/8, ap=1/2+48*eps and al=ap/2.
        preflight_rows = kernels.pack_impulse_rows(
            [(np.array([i]), np.array([[1.0, 0.5, 0.25]]), 2.0, 0.0) for i in range(8)]
        )
        preflight_velocity = np.r_[np.ones(8), np.full(8, 2.0), np.full(8, 4.0)]
        expected_ap = float.fromhex("0x1.0000000000060p-1")
        with (
            _float_warnings(),
            patch.object(
                kernels, "_preflight_batched", wraps=kernels._preflight_batched
            ) as preflight_batch,
        ):
            with patch.object(
                kernels,
                "PackedImpulseRows",
                side_effect=AssertionError("finite preflight fell back"),
            ):
                good, ap, al = kernels._preflight(
                    preflight_rows, preflight_velocity, 0.25, 0.125, 16.0, 2.0**-52
                )
            self.assertTrue(good)
            preflight_batch.assert_called_once()
            np.testing.assert_array_equal(ap, np.full(8, expected_ap))
            np.testing.assert_array_equal(al, np.full(8, expected_ap / 2.0))
            preflight_rows[3][6] = 0.0
            preflight_rows[1][6] = 10000
            good, ap, al = kernels._preflight(
                preflight_rows, preflight_velocity, 0.25, 0.125, 16.0, 2.0**-52
            )
            self.assertFalse(good)
            np.testing.assert_array_equal(ap, np.full(6, expected_ap))
            np.testing.assert_array_equal(al, np.full(6, expected_ap / 2.0))

    @unittest.skipUnless(COMM.size == 1, "local kernel check; run check-features")
    def test_component_sweeps_and_float_policy(self) -> None:
        from imppy.regncontrol import kernels

        python_bundle = kernels.python_kernels()
        # Eight independent copies activate component fusion. The
        # exact v=0, lambda=1 solution retains the constrained DOF.
        component_rows = kernels.pack_impulse_rows(
            [
                (
                    np.array([2 * i, 2 * i + 1]),
                    np.array([[1.0, 0.5, 0.25], [-1.0, -0.5, -0.25]]),
                    3.0,
                    0.0,
                )
                for i in range(8)
            ]
        )
        component_initial = np.r_[
            np.tile([-1.0, 1.0], 8), np.tile([-1.0, 0.0], 8), np.tile([-1.0, 1.0], 8)
        ]
        component_inverse = np.r_[np.ones(16), np.tile([2.0, 0.0], 8), np.full(16, 4.0)]
        for strict in (False, True):
            component_velocity = component_initial.copy()
            component_lam = np.zeros(8)
            with (
                np.errstate(all="raise") if strict else _float_warnings(),
                patch.object(np, "multiply", wraps=np.multiply) as component_product,
            ):
                kernels._sweep(
                    component_rows, range(8), component_velocity, component_inverse, component_lam
                )
                self.assertEqual(component_product.call_count, 0 if strict else 8)
            np.testing.assert_array_equal(component_velocity, np.zeros(48))
            np.testing.assert_array_equal(component_lam, np.ones(8))
        # The same immutable operator reuses its support maps across
        # relaxed sweeps; live multipliers and velocities remain
        # sequential.
        component_velocity = component_initial.copy()
        component_lam = np.zeros(8)
        with _float_warnings():
            prepare_sweep = self._required(python_bundle.prepare_impulse_sweep, "sweep preparation")
            args = (component_rows, range(8), component_inverse, component_velocity, component_lam)
            custom = replace(python_bundle, impulse_sweep=lambda *args: None)
            self.assertIsNone(prepare_sweep(custom, *args))
            with np.errstate(over="raise"):
                self.assertIsNone(prepare_sweep(python_bundle, *args))
            with patch.object(kernels, "_sweep_component_offsets", side_effect=MemoryError):
                self.assertIsNone(prepare_sweep(python_bundle, *args))
            prepared_sweep = prepare_sweep(python_bundle, *args)
            self.assertIsNotNone(prepared_sweep)
            for _ in range(2):
                prepared_sweep(velocity=component_velocity, lam=component_lam, relaxation=0.5)
            np.testing.assert_array_equal(component_velocity, 0.25 * component_initial)
            np.testing.assert_array_equal(component_lam, np.full(8, 0.75))
            prepared_sweep(velocity=component_velocity, lam=component_lam, relaxation=1.0)
        np.testing.assert_array_equal(component_velocity, np.zeros(48))
        np.testing.assert_array_equal(component_lam, np.ones(8))
        # A warning handler may change floating policy during invalid
        # scalar arithmetic. Preserve component-wise partial state.
        import warnings

        for prepared in (False, True):
            error_rows = kernels.pack_impulse_rows(
                [(np.array([i]), np.array([[1.0, 1e-200, 1.0]]), 1.0, 0.0) for i in range(8)]
            )
            error_rows[3][0] = 0.0
            error_inverse = np.r_[np.ones(8), np.full(8, 1e-200), np.ones(8)]
            error_velocity = np.zeros(24)
            error_lam = np.ones(8)
            apply = (
                prepare_sweep(
                    python_bundle, error_rows, range(8), error_inverse, error_velocity, error_lam
                )
                if prepared
                else None
            )
            if prepared:
                self.assertIsNotNone(apply)

            def strict_warning(*args: Any, **kwargs: Any) -> None:
                np.seterr(all="raise")

            with (
                warnings.catch_warnings(),
                _float_warnings(),
            ):
                warnings.simplefilter("always")
                with (
                    patch.object(warnings, "showwarning", strict_warning),
                    self.assertRaisesRegex(FloatingPointError, "underflow"),
                ):
                    if apply is None:
                        kernels._sweep(
                            error_rows, range(8), error_velocity, error_inverse, error_lam
                        )
                    else:
                        apply(velocity=error_velocity, lam=error_lam)
            np.testing.assert_array_equal(error_velocity, np.r_[-1.0, np.zeros(23)])
            np.testing.assert_array_equal(error_lam, np.r_[0.0, np.ones(7)])

    @unittest.skipUnless(COMM.size == 1, "local kernel check; run check-features")
    def test_impulse_complementarity_limits(self) -> None:
        from imppy.regncontrol import kernels, pgs

        # Each gate has an independently failing row. The last two
        # rows straddle the complementarity boundary by one float.
        kkt_lam = np.tile([0.0, 0.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0], 4)
        kkt_phi = np.tile([1.0, -1.0, 1.0, -2.0, 0.0, 1.0, 1.0, 1.0], 4)
        kkt_al = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25], 4)
        kkt_ap = np.tile(
            [0.0, 0.0, 0.0, 2.0, 0.0, 0.6, np.nextafter(0.6, -np.inf), np.nextafter(0.6, np.inf)], 4
        )
        kkt_diagonal = np.ones(32)
        with _float_warnings():
            checked = pgs._pgs_rows_ok(kkt_lam, kkt_phi, kkt_diagonal, kkt_al, kkt_ap, rtol=1.0)
            if checked is None:
                self.fail("complementarity check did not run")
            np.testing.assert_array_equal(
                checked[0], np.tile([True, False, False, False, True, True, False, True], 4)
            )
            np.testing.assert_array_equal(
                checked[1], np.tile([0.0, 1.0, 1.0, 2.0, 0.0, 1.0, 1.0, 1.0], 4)
            )
            np.testing.assert_array_equal(
                checked[2], np.tile([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 4)
            )
            kkt_rows = kernels.pack_impulse_rows(
                [(np.array([i]), np.array([[1.0, 0.0, 0.0]]), 1.0, 0.0) for i in range(32)]
            )
            kkt_velocity = np.zeros(96)
            kkt_velocity[:32] = kkt_phi
            with patch.object(pgs, "_pgs_rows_ok", wraps=pgs._pgs_rows_ok) as gate_batch:
                self.assertEqual(
                    kernels._check(kkt_rows, kkt_velocity, kkt_lam, kkt_al, kkt_ap, 1.0),
                    (False, 2.0, 2.0, 2.0),
                )
                gate_batch.assert_called_once()

    @unittest.skipUnless(
        COMM.size == 3 and sys.platform.startswith("linux"), "three-rank Linux coarse worker"
    )
    def test_coarse_shared_projection(self) -> None:
        """Shared metrics and warm starts must agree before the solve."""
        from contextlib import closing
        from unittest.mock import Mock

        from _coarse_fixture import DUAL, FINAL, INITIAL, projection

        from imppy.fem.fields import PhysicalExchange
        from imppy.geometry.mesh import GmshMesh
        from imppy.mpi.distributed import collective_phase
        from imppy.mpi.parallel import PhysicalVector
        from imppy.regncontrol import coarse_impulse as coarse
        from imppy.regncontrol.distributed import DistributedRegnControl

        # The coordinator has no rows. Each rank owns one vertex and
        # holds copies of the other two. Vertex 1 couples ranks 1 and 2.
        rows = ((), (0, 1), (2,))[COMM.rank]
        ids = np.arange(3, dtype=np.int64)
        with collective_phase(COMM, "coarse projection fixture"):
            args = projection(rows)
            warm = (INITIAL + FINAL) / 2
            dual = DUAL[list(rows)] / 2
        with closing(PhysicalExchange(COMM, ids, ids)) as exchange:
            mesh = Mock(spec=GmshMesh, vertex_ids=ids, comm=COMM, sum=exchange.sum)
            args["parallel"] = DistributedRegnControl(
                COMM,
                PhysicalVector(np.zeros(9), mesh),
                np.tile(ids == COMM.rank, 3),
                np.asarray(rows, np.int64),
                coarse_identity=(ids, ids, 3),
            )
            # Put the two coupled x constraints on rank 1. Rank 2's
            # single y constraint must wait for the full solve.
            from imppy.regncontrol import kernels

            patch_rows = ((), (0, 2), (1,))[COMM.rank]
            local = projection(patch_rows)
            parent = self._required(args["parallel"], "projection owner")
            trial_patch = parent.fork()
            self._check(
                not np.shares_memory(parent._scratch_array, trial_patch._scratch_array),
                "private projection aliases the accepted scratch",
            )
            for prepared in (False, True):
                velocity = INITIAL.copy()
                multipliers = np.zeros(len(patch_rows))
                trial_patch.patch_sweep(
                    local["packed"],
                    velocity,
                    local["inverse_mass"],
                    multipliers,
                    kernels.cpp_kernels(1),
                    workspace=local["workspace"] if prepared else None,
                )
                self._close(
                    multipliers,
                    DUAL[list(patch_rows)] if COMM.rank == 1 else np.zeros(len(patch_rows)),
                )
                self._close(velocity, np.r_[FINAL[:3], INITIAL[3:]])
            for field in ("mass", "velocity", "prior"):
                bad = args.copy()
                prior = warm.copy()
                bad["current_iterate"] = (prior, dual)
                if COMM.rank == 2:
                    if field == "prior":
                        prior[1] += 0.125
                    elif field == "mass":
                        bad["inverse_mass"] = args["inverse_mass"].copy()
                        bad["inverse_mass"][1] += 0.125
                    else:
                        bad["initial"] = args["initial"].copy()
                        bad["initial"][1] += 0.125
                with self.assertRaisesRegex(RuntimeError, "coarse shared mass"):
                    coarse.try_projection(**bad)

            # Malformed ownership on a single worker cannot proceed to
            # sparse exchange. A private trial must leave the retry intact.
            for vertices, owners, reason in (
                (ids[:-1], ids, "original int64"),
                (2 * ids, ids, "identity or ownership"),
                (ids, ids[::-1], "actual DOF ownership"),
            ):
                candidate = parent.fork()
                if COMM.rank == 2:
                    candidate.coarse_identity = (vertices, owners, 3)
                bad = args.copy()
                bad["parallel"] = candidate
                with self.assertRaisesRegex(RuntimeError, reason):
                    coarse.try_projection(**bad)
            bad = args.copy()
            if COMM.rank == 1:
                bad["previous_velocity"] = warm
            with self.assertRaisesRegex(ValueError, "availability differs"):
                coarse.try_projection(**bad)
            bad["current_iterate"] = (warm, dual[:-1] if COMM.rank == 2 else dual)
            bad.pop("previous_velocity", None)
            with self.assertRaisesRegex(RuntimeError, "paired iterate"):
                coarse.try_projection(**bad)

            # A negative multiplier on one worker invalidates the guess.
            hints = args.copy()
            hints["current_iterate"] = (warm, -dual if COMM.rank == 2 else dual)
            refused = coarse.try_projection(**hints)
            self._check(refused is coarse._COLD_REQUIRED, "all ranks must discard the start")

            for use_hint in (False, True):
                trial = args.copy()
                if use_hint:
                    trial["current_iterate"] = (warm, dual)
                    trial["previous_velocity"] = warm
                answer = coarse.try_projection(**trial)
                self._check(isinstance(answer, tuple), "coarse retry must produce a candidate")
                assert isinstance(answer, tuple)
                self._check(
                    answer[2][0] and answer[3] > 0, "coarse retry failed its physical checks"
                )
                self._close(answer[0], FINAL, rtol=0.0, atol=2.0e-9)
                self._close(answer[1], DUAL[list(rows)], rtol=0.0, atol=2.0e-9)
                self._close(trial["initial"], INITIAL, rtol=0.0, atol=0.0)

            self._expanded_projection(parent)

    def _expanded_projection(self, parent: "DistributedRegnControl") -> None:
        from contextlib import nullcontext

        from _coarse_fixture import DUAL, FINAL, INITIAL, projection

        from imppy.regncontrol import coarse_impulse as coarse
        from imppy.regncontrol import kernels

        rows = tuple(parent.colours.tolist())
        args = projection(rows)
        # Start with the two coupled x constraints. Introduce the
        # independent y row only on the second screen. An expanded
        # solve must recover the same primal and dual even when the
        # optimizer refuses a warm start or returns no candidate.
        from imppy.fem.admissibility import CellAdmissibility
        from imppy.regncontrol import cell_impulse

        op = kernels.cpp_kernels(1)
        fixed = kernels.PackedImpulseRows(*args["packed"])
        guard = CellAdmissibility(np.zeros((3, 3)), np.empty(0, int), (), 0.01)
        cells = cell_impulse.CellImpulseTrial(
            guard, op, np.zeros(9), np.empty(0), args["inverse_mass"], 1.0
        )
        if COMM.rank == 2:
            cells.records[(0,)] = fixed[0]
        base = [fixed[0]] if COMM.rank == 1 else []
        extra = ([fixed[1]], [1]) if COMM.rank == 1 else ([], [])
        cfg = configuration(solvers=dict(pgs_dc_max_sweeps=8))
        propose = coarse.try_projection
        for fallback in ("paired", "cold", "refine", "one_rank_oom"):
            starts: list[tuple[bool, bool]] = []

            def solve(*a: Any, **kw: Any) -> Any:
                starts.append(
                    (kw["previous_velocity"] is not None, kw["current_iterate"] is not None)
                )
                if starts[-1][0]:
                    if fallback == "cold":
                        return coarse._COLD_REQUIRED
                    if fallback == "refine":
                        return None
                return propose(*a, **kw)

            v = INITIAL.copy()
            with (
                patch.object(coarse, "try_projection", solve),
                patch.object(cell_impulse, "_map_accepted_multipliers", side_effect=MemoryError)
                if fallback == "one_rank_oom" and COMM.rank == 2
                else nullcontext(),
            ):
                result = cell_impulse.project_impulses(
                    v,
                    args["inverse_mass"],
                    base,
                    [0] * len(base),
                    dt=1.0,
                    cfg=cfg,
                    kernels=op,
                    parallel=parent,
                    cell_trial=cells,
                    rebuild=lambda _: extra,
                )
            self._check(result.failure is None and result.passes == 2, str(result.failure))
            self._check(starts[1:2] == [(True, fallback != "one_rank_oom")], str(starts))
            if fallback == "cold":
                self._check(starts[2:] == [(True, False), (False, False)], str(starts))
            self._close(v, FINAL, rtol=0.0, atol=2.0e-9)
            self._close(result.multipliers, DUAL[list(rows)], rtol=0.0, atol=2.0e-9)

    @unittest.skipUnless(COMM.size == 1, "local kernel check; run check-features")
    def test_coarse_projection_proposals(self) -> None:
        from unittest.mock import Mock

        from imppy.mpi.execution import CoarseProjectionService
        from imppy.regncontrol import coarse_impulse, kernels

        bundle = kernels.cpp_kernels(1)
        prepare = self._required(bundle.prepare_impulse, "native impulse setup")
        solve = bundle.coarse_projection
        if not isinstance(solve, CoarseProjectionService):
            self.fail("native coarse projection service is missing")

        def project(
            packed: "kernels._Packed",
            initial: np.ndarray,
            count: int,
            labels: Callable[..., object] | None,
            csr: Callable[..., object] | None,
        ) -> np.ndarray:
            inverse = np.ones_like(initial)
            ids = np.arange(count, dtype=np.int64)
            valid, ap, al = bundle.impulse_preflight(
                packed, initial, 0.01, 1e-12, 16.0, np.finfo(float).eps
            )
            self.assertTrue(valid)
            workspace = prepare(packed, inverse, ids, count, [ids], al, ap, 1e-10)
            proposal = coarse_impulse.try_projection(
                packed,
                initial,
                inverse,
                workspace=workspace,
                parallel=None,
                solve_coarse=solve,
                atol_lam=al,
                atol_phi=ap,
                rtol=1e-10,
                budget=2,
                labels_fill=labels,
                csr_fill=csr,
            )
            if not isinstance(proposal, tuple):
                self.fail("coarse solver did not return a proposal")
            self.assertTrue(proposal[2][0])
            np.testing.assert_allclose(proposal[0], 0.0, rtol=0.0, atol=1e-7)
            return proposal[1]

        # Coupled rows force a real sparse proposal and both native fills.
        initial = np.zeros(12)
        initial[:4] = [-1.5, -0.5, 0.5, 1.5]
        labels, csr = Mock(wraps=bundle.coarse_labels), Mock(wraps=bundle.coarse_csr_fill)
        dual = project(_chain_rows(3), initial, 3, labels, csr)
        labels.assert_called_once()
        csr.assert_called_once()
        np.testing.assert_allclose(dual, [1.5, 2.0, 1.5], rtol=0.0, atol=1e-7)
        # Dense coupling exercises long factor-column updates. Dyadic
        # gradients sum to zero; v*=-G.T@1 has the exact KKT solution
        # v=0, lambda=1, with no external momentum input.
        # The first sixteen coefficient columns form I+(1/8)*11.T,
        # so the rows have full rank and lambda=1 is unique.
        gradients = np.full((16, 8, 3), 0.125)
        gradients.reshape(16, -1)[np.arange(16), np.arange(16)] += 1.0
        gradients[:, -1] = -gradients[:, :-1].sum(axis=1)
        packed = kernels.pack_impulse_rows(
            [(np.arange(8), g, float(np.sum(g * g)), 0.0) for g in gradients]
        )
        initial = -gradients.sum(axis=0).T.ravel()
        dual = project(packed, initial, 16, bundle.coarse_labels, bundle.coarse_csr_fill)
        np.testing.assert_allclose(dual, 1.0, rtol=0.0, atol=1e-6)

    @unittest.skipUnless(COMM.size == 1, "local kernel check; run check-features")
    def test_corner_barrier_energy_and_tangent(self) -> None:
        import importlib
        from decimal import Decimal, localcontext

        from imppy.fem.fields import ArrayField
        from imppy.regncontrol.distortion_control import (
            CornerForcePairs,
            CornerForceState,
            _corner_force_barrier_potential,
            evaluate_corner_force_reference,
        )

        native = importlib.import_module("imppy.regncontrol.cpp._regncontrol_cpp")
        # 400 decimal digits retain x^2 and twelve relative digits
        # after cancellation at x=1e-150. At the series switch the
        # log1p branch has O(2*u/x) error; 2e-12 allows several ulps
        # of the platform's vector/libm logarithm. The tiny sign
        # coupons have squares below the binary64 range.
        ratios = np.array(
            [1e-150, 1e-16, 2.0**-10, np.nextafter(2.0**-10, np.inf), 2.0**-7, 0.5, 1.0 - 2.0**-10]
        )
        values = _corner_force_barrier_potential(ratios)
        with localcontext() as context:
            context.prec = 400
            for ratio, value in zip(ratios, values):
                z = Decimal.from_float(float(ratio))
                expected = float(-z - (1 - z).ln())
                self.assertGreater(value, 0.0)
                self.assertAlmostEqual(value / expected, 1.0, delta=2e-12)
        tiny = _corner_force_barrier_potential(np.array([0.0, np.nextafter(0.0, 1.0), 1e-300]))
        self.assertTrue(np.isfinite(tiny).all() and np.all(tiny >= 0.0))
        reference = np.array([[0.25, 0.25, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        pairs = CornerForcePairs(
            pel=np.array([0], dtype=np.int64),
            va=np.array([0], dtype=np.int64),
            vb=np.array([1], dtype=np.int64),
            vd=np.array([2], dtype=np.int64),
            ve=np.array([3], dtype=np.int64),
            L0=np.ones(1),
            sref=np.ones(1),
            Ke=np.ones(1),
        )
        options = configuration(
            distortion=dict(dc_mode="impulse", corner_force=True, dc_r=0.2, dc_r_act=0.4)
        )
        span = 0.2
        switch_drop = span * 2.0**-10
        # A one-ULP change of x at the switch cannot survive X+u
        # and the plane-gap subtraction. These nearby reachable
        # geometries straddle it; the direct coupon above pins the
        # exact switch and its next double. The last state is the
        # denominator-floor join (both limiting tangents required).
        drops = (
            1e-10,
            0.01,
            0.16,
            switch_drop - 64.0 * np.spacing(0.2),
            switch_drop + 64.0 * np.spacing(0.2),
            span * (1.0 - 2.0**-10),
        )
        for drop in drops:
            displacement = np.zeros(12)
            displacement[8] = (0.2 - drop) - 1.0
            stats = CornerForceState.initial_stats()
            force = np.zeros(12)
            rows = np.zeros(4)
            evaluate_corner_force_reference(
                0.01,
                cfg=options,
                pairs=pairs,
                ref_coords=reference,
                n_verts=4,
                knode=rows,
                stats=stats,
                fdc_arr=force,
                u_h=ArrayField(displacement),
                cells=SimpleNamespace(array=np.ones(1)),
                mask_free=np.ones(12, bool),
                monf=io.StringIO(),
                step=0,
                time=0.0,
            )
            current = reference + displacement.reshape(3, 4).T
            forces, native_rows, evidence, status = native.corner_force_pairs(
                current[None], np.ones(1), np.ones(1), np.ones(1), 0.2
            )
            self.assertEqual(int(status[0]) & 4, 0)
            # Eight round-offs at the pair-force scale; 64 for the
            # analytic geometry and twelve-column absolute row sums.
            np.testing.assert_allclose(
                forces[0].T,
                force.reshape(3, 4),
                rtol=0.0,
                atol=8.0 * np.finfo(float).eps * float(np.max(np.abs(force))),
            )
            np.testing.assert_allclose(
                native_rows[0],
                rows,
                rtol=0.0,
                atol=64.0 * np.finfo(float).eps * float(np.max(rows)),
            )
            if drop == drops[-1]:
                self.assertTrue(int(status[0]) & 8)
                self.assertEqual(stats["geom_kink"], 1)
            raw = -(current[0, 2] - 0.2) / 0.2
            if drop == drops[3]:
                self.assertLess(raw, 2.0**-10)
            if drop == drops[4]:
                self.assertGreater(raw, 2.0**-10)
            with localcontext() as context:
                context.prec = 80
                z = Decimal.from_float(raw)
                cap = min(z, Decimal(1) - Decimal(1) / 1024)
                phi = -cap - (1 - cap).ln() + (z - cap) * (z + cap) / (Decimal(2) / 1024)
                expected = float(Decimal.from_float(0.2) ** 2 * phi)
            for value in (stats["E_stored"], float(evidence[0, 4])):
                self.assertGreaterEqual(value, 0.0)
                self.assertAlmostEqual(value / expected, 1.0, delta=2e-12)

    def test_force_barrier_activation(self) -> None:
        """Both barriers store energy under affine compression."""
        with mesh_fixture(interior=False) as mesh:
            x = mesh.coordinates
            for corner_force in (False, True):
                energies = []
                for native in (False, True) if COMM.size == 1 else (True,):
                    cfg = configuration(
                        kernels=dict(use_cpp=native),
                        distortion=dict(
                            dc_mode="impulse" if corner_force else "force",
                            corner_force=corner_force,
                        ),
                    )
                    solver = self._solver(
                        cfg, mesh, velocity=(-8.5e8 * x * np.array([1.0, 0.0, 0.0])).T.ravel()
                    )
                    if corner_force:
                        # Load and unload the corner supplement without
                        # velocity projection. Reuse its active pair cache.
                        state = self._required(
                            solver.distortion.corner_force, "active corner force"
                        )
                        log = io.StringIO()
                        solver.displacement.values[0] = -0.95 * x[:, 0]
                        solver.distortion.evaluate_corner_force(0.0, step=0, time=0.0, monitor=log)
                        stored = state.stats["E_stored"]
                        self._check(state.stats["n_pairs_step"] > 0, "missing active pairs")
                        solver.displacement.values[0] = 0.0
                        solver.distortion.evaluate_corner_force(0.0, step=1, time=0.0, monitor=log)
                        self._close(solver._corner_force.array, 0.0)
                        self._check(state.stats["E_stored"] == 0.0, "stale potential")
                    else:
                        with redirect_stdout(io.StringIO()):
                            run(solver, 1e-9)
                        dc = solver.distortion.dc
                        stored = dc.barrier_potential[0]
                        self._check(dc.active_count[0] > 0, "missing barrier points")
                        self._close(dc.dt_factor[0], 1 / np.sqrt(1 + dc.barrier_stiffness_ratio[0]))
                        # Unloading or losing the cached stretches must
                        # clear every field that could supply a stale load.
                        svd = solver.material.points.svd
                        for released in (np.ones_like(svd.S[0]), None):
                            compressed = svd.S[0]
                            svd.S[0] = released
                            solver.distortion.refresh_barrier()
                            self._check(
                                dc.active_count[0] == 0 and not dc.had_force[0],
                                "stale active barrier",
                            )
                            self._close(dc.barrier_potential[0], 0.0)
                            self._close(dc.barrier_stiffness_ratio[0], 0.0)
                            self._close(dc.dt_factor[0], 1.0)
                            for field in solver.distortion.fields:
                                self._close(field.vec.NumPy(), 0.0)
                            svd.S[0] = compressed
                            solver.distortion.refresh_barrier()
                            self._close(dc.barrier_potential[0], stored)
                    self._check(np.isfinite(stored) and stored > 0.0, "invalid stored energy")
                    self._close(COMM.allgather(stored), stored, atol=0.0)
                    energies.append(stored)
                if COMM.size == 1:
                    self._close(energies[0], energies[1], rtol=1e-12, atol=0.0)
