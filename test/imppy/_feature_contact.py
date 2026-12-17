"""Contact bounds, friction, rigid constraints and reverse ownership."""

import io
import math
from contextlib import redirect_stdout
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn
from unittest.mock import Mock, patch

import numpy as np
from _feature_support import FeatureCase
from _mesh_fixture import COMM, configuration, mesh_fixture, output_directory, run

if TYPE_CHECKING:
    from imppy.contact.exposed import _SceneCell, _SceneFace


class ContactFeatureTests(FeatureCase):
    """Contact bounds, friction, rigid constraints, reverse ownership."""

    def test_distributed_loaded_pair_separation(self) -> None:
        """A loaded pair leaving all search boxes needs a full query."""
        from _contact_fixture import UM, contact_solver, sample
        from mpi4py import MPI

        if COMM.size < 3:
            self.skipTest("requires a coordinator and two contact workers")
        for role in ("bullet_slave", "plate_slave"):
            reverse = role == "plate_slave"
            with mesh_fixture(reverse_interior=reverse) as mesh, redirect_stdout(io.StringIO()):
                solver = contact_solver(mesh, role, True)
                sample(solver, 0, 0.0, 0.0)
                loaded = sample(solver, 1, 0.0, 1.25 * UM)
                self._check(loaded["n_active"] == 4, "expected four loaded interior pairs")
                self._check(loaded["stored_contact_energy"] > 0, "missing spring energy")
                engine = self._required(solver.contact.runtime.engine, "distributed contact")
                boundary = self._required(engine._native_boundary, "native contact")
                controller: Any = boundary.controller
                cache = controller.reverse_cache_debug()
                owners = COMM.allgather((cache["owner_generation"], cache["owner_faces"]))
                self._check(COMM.allreduce(len(cache["peers"])) > 0, "no retained topology")
                self._check(
                    all(
                        generation == owners[peer][0] and all(f in owners[peer][1] for f in faces)
                        for peer, (generation, faces) in cache["peers"].items()
                    ),
                    "retained faces disagree with their physical owner",
                )
                # Translate laterally off the symmetry axes. Cancel the
                # actual mesh gap so the original patches touch exactly,
                # even if the computed interpolation weights round.
                z = mesh.coordinates[:, 2]
                touch = -COMM.allreduce(z[z < 0].max(initial=-np.inf), op=MPI.MAX)
                tangent = sample(solver, 2, 0.07 * UM, touch)
                self._close(tangent["stored_contact_energy"], 0.0, atol=0.0)
                self._close(solver.contact.force, 0.0, atol=0.0)
                reloaded = sample(solver, 3, 0.07 * UM, 1.25 * UM)
                self._check(reloaded["n_active"] == 4, "failed to reload after exact touch")
                # Three millimetres exceeds both search radii. Within
                # grace, even workers without slaves must join the proof.
                phase = "nodal complete nearest support"
                self._check(phase not in controller.metrics["phase_work_by_label"], "early retry")
                opened = sample(solver, 4, 0.07 * UM, -3e-3)
                self._check(phase in controller.metrics["phase_work_by_label"], "missing retry")
                self._check(opened["n_active"] == 0, "loaded contact survived separation")
                self._close(opened["stored_contact_energy"], 0.0, atol=0.0)
                self._close(solver.contact.force, 0.0, atol=0.0)

    def test_distributed_tangential_separation(self) -> None:
        """Stored slip energy or force requires a full query."""
        from _contact_fixture import contact_solver, load_with_slip, sample

        if COMM.size < 3:
            self.skipTest("requires a coordinator and two contact workers")
        with mesh_fixture() as mesh, redirect_stdout(io.StringIO()):
            # Prescribe normal unloading and isolate the two tangential
            # records. Squared energy can underflow before force does.
            for energy, force in ((False, False), (True, False), (False, True)):
                # The controller's phase counters span checkpoint restores.
                solver = contact_solver(mesh, "bullet_slave", True)
                load_with_slip(solver)
                engine = self._required(solver.contact.runtime.engine, "distributed contact")
                state = engine.state
                self._check(COMM.allreduce(sum(state.slip_stored_E.values())) > 0, "missing slip")
                for node in state.engage["face"]:
                    state.engage["E"][node] = state.engage["fn_prev"][node] = 0.0
                state.normal_force_prev.clear()
                if not energy:
                    state.slip_stored_E.clear()
                if not force:
                    state.ft_nodal_prev.clear()
                opened = sample(solver, 3, 0.0, -3e-3)
                boundary = self._required(engine._native_boundary, "native contact")
                work = boundary.controller.metrics["phase_work_by_label"]
                self._check(
                    ("nodal complete nearest support" in work) == (energy or force),
                    "wrong separation proof for tangential history",
                )
                self._check(opened["n_active"] == 0, "contact survived separation")
                self._close(opened["stored_contact_energy"], 0.0, atol=0)
                self._close(solver.contact.force, 0.0, atol=0)

    def test_rigid_projection_rejection(self) -> None:
        """Invalid inertia must leave velocity and pending work intact."""
        from dataclasses import replace

        from _rigid_fixture import rigid_cube

        from imppy.regncontrol.rigid import admitted_inertia

        runtime = rigid_cube(np.array([[0.15, 0.4, 0.7]]))
        cfg = runtime.cfg
        self.assertTrue(cfg.contact.kin_contact)
        velocity = np.zeros(27)
        frame = self._required(runtime.project_velocity(velocity), "cube frame")
        velocity[0] = 0.25
        before = velocity.copy()
        pending = (1.0, 2.0, 3.0)
        runtime.state.cross_term[0] = pending
        impulse = runtime.apply_contact(
            replace(frame, inertia=np.zeros((3, 3))),
            velocity,
            rhs_arr=np.zeros_like(velocity),
            internal_force=np.zeros_like(velocity),
            dt_step=1e-5,
        )
        self.assertEqual(impulse, 0.0)
        self.assertEqual(runtime.pgs_fail[0], "KIN")
        failure = self._required(runtime.pgs_forensic[0], "kinematic failure detail")
        self.assertEqual(failure[:2], ("KIN", "KIN_INVALID_OPERATOR"))
        self.assertEqual(runtime.state.kin["sweeps_max"], 0)
        np.testing.assert_array_equal(velocity, before)
        self.assertIs(runtime.state.cross_term[0], pending)
        self.assertEqual(runtime.energy_transfers.kc, 0.0)
        self.assertIsNone(admitted_inertia(np.ones((3, 2)), cfg.solvers.pgs_i_cond_rel))
        runtime.pgs_fail[0] = None
        self.assertIsNone(runtime.projected_omega(np.eye(3), np.ones((3, 1)), "projection"))
        self.assertEqual(runtime.pgs_fail[0], "KIN")

    def test_contact_bound_accumulation(self) -> None:
        """Check one owner per shared-node restriction and geometry row."""
        from imppy.contact.tangent import ContactStepBounds

        point: Any = SimpleNamespace(
            node=0,
            vertices=(1, 2),
            weights=(0.5, 0.5),
            normal_stiffness=2.0,
            position=np.array([0.0, 0.0, 0.1]),
            normal=np.array([0.0, 0.0, 1.0]),
            xieta=None,
        )
        law: Any = SimpleNamespace(
            friction=np.zeros(3),
            sliding=False,
            spring=10.0,
            total_normal=10.0,
            normal_damping_coefficient=0.0,
            force=np.array([0.0, 0.0, 10.0]),
        )
        coordinates = np.array([[0.0, 0.0, 0.1], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

        def create(*, pairs: int = 0, **overrides: Any) -> Any:
            inputs = dict(
                mass=np.ones(3),
                coordinates=coordinates,
                kernels=SimpleNamespace(),
                mu=0.0,
                tau_max=0.0,
                use_tau=False,
                spring_only=True,
                speculative=False,
                include_geometry=False,
            )
            inputs.update(overrides)
            bounds = ContactStepBounds.create(3, **inputs)
            for _ in range(pairs):
                bounds.add_pair(
                    point,
                    law,
                    normal_coefficient=3.0,
                    tangential_coefficient=0.0,
                    spin=None,
                    complete_bounds=unexpected,
                )
            return bounds

        def unexpected(*args: Any) -> NoReturn:
            self.fail("a frictionless edge requested a surface-chart comparison")

        rows = create(pairs=2)
        # k=3*2; each pair adds (2*k,k,k). The common slave therefore
        # controls the assembled bound, beyond either isolated pair's
        # bound.
        np.testing.assert_array_equal(rows.stiffness, [24.0, 12.0, 12.0])
        np.testing.assert_array_equal(rows.damping, 0.0)
        self.assertEqual(rows.finish(), 2.0 / math.sqrt(24.0))
        fresh = create()
        self.assertFalse(np.shares_memory(fresh.stiffness, rows.stiffness))
        self.assertEqual(fresh.finish(), 1e9)
        fixed = create(pairs=1, mass=np.array([0.0, 1.0, 1.0]))
        self.assertEqual(fixed.finish(), 2.0 / math.sqrt(6.0))
        geometry = Mock(side_effect=[None, np.array([0.25, 0.5, 0.75])])
        geometric = create(
            pairs=2, kernels=SimpleNamespace(geometry_fd_rows=geometry), include_geometry=True
        )
        np.testing.assert_array_equal(geometric.stiffness, [24.25, 12.5, 12.75])
        self.assertEqual(geometric.geometry_failures, 1)
        self.assertEqual(geometric.geometry_row_max, 0.75)
        self.assertEqual(geometric.finish(), 2.0 / math.sqrt(24.25))
        # A supplied material spin retains separate normal/tangential
        # coefficients and the chart comparison's complete nodal support.
        spin = object()
        damped_law = SimpleNamespace(**dict(vars(law), normal_damping_coefficient=0.2))

        complete = Mock(return_value=([0, 1, 1], [3.0, 5.0, 7.0], [0.25, 0.5, 0.75], 0.125))
        connected = create(mu=0.3)
        connected.add_pair(
            point,
            damped_law,
            normal_coefficient=3.0,
            tangential_coefficient=4.0,
            spin=spin,
            complete_bounds=complete,
        )
        complete.assert_called_once_with(point, damped_law, spin, 6.0, 8.0, 0.2, False)
        np.testing.assert_array_equal(connected.stiffness, [3.0, 12.0, 0.0])
        np.testing.assert_array_equal(connected.damping, [0.25, 1.25, 0.0])
        self.assertEqual(connected.finish(), 0.125)
        np.testing.assert_array_equal(point.normal, [0.0, 0.0, 1.0])
        np.testing.assert_array_equal(law.force, [0.0, 0.0, 10.0])

    def test_exposed_boundary_proof(self) -> None:
        from imppy.contact.exposed import _FACES, ExposedBoundaryUnresolved, ExposedScene, _Proof

        def brick(
            lo: tuple[float, float, float], hi: tuple[float, float, float]
        ) -> list[tuple[float, float, float]]:
            return [
                (lo[0], lo[1], lo[2]),
                (hi[0], lo[1], lo[2]),
                (hi[0], hi[1], lo[2]),
                (lo[0], hi[1], lo[2]),
                (lo[0], lo[1], hi[2]),
                (hi[0], lo[1], hi[2]),
                (hi[0], hi[1], hi[2]),
                (lo[0], hi[1], hi[2]),
            ]

        def scene(boxes: list[list[tuple[float, float, float]]]) -> ExposedScene:
            coordinates: dict[int, tuple[float, float, float]]
            cells: list[_SceneCell]
            faces: list[tuple[int, tuple[int, ...]]]
            coordinates, cells, faces = {}, [], []
            for e, points in enumerate(boxes):
                ids = tuple(range(16 * e, 16 * e + len(points)))
                coordinates.update(zip(ids, points))
                boundary: list[_SceneFace] = []
                for f, local in enumerate(_FACES[len(points)]):
                    vertices = tuple(ids[v] for v in local)
                    number = 16 * e + f
                    boundary.append(dict(number=number, vertices=vertices, other_element=-1))
                    faces.append((number, vertices))
                cells.append(dict(number=e, vertices=ids, reference_scale=1.0, faces=boundary))
            return ExposedScene(coordinates, cells, faces)

        exposed = scene([brick((-2, -3, -1), (2, 3, 1)), brick((0.1, -1, -2), (2.1, 1, 2))])
        witness = exposed.resolve(7, (0.0, 0.2, 0.4))
        self.assertEqual(witness.face, 1)
        self.assertGreaterEqual(witness.distance_upper, 0.6**2)
        self.assertLess(witness.distance_upper, 0.60001**2)
        with self.assertRaises(ExposedBoundaryUnresolved):
            scene([brick((-2, -2, -3), (0.5, 2, 3)), brick((-2, -2, -3), (2, 0.5, 3))]).resolve(
                7, (0.0, 0.0, 0.0)
            )
        with patch("imppy.contact.exposed._Proof", side_effect=lambda: _Proof(budget=0)):
            with self.assertRaises(ExposedBoundaryUnresolved):
                exposed.resolve(7, (0.0, 0.2, 0.4))

        # In a unit tet or right prism the closest escape from this
        # point is strictly inside the triangular base.
        base = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        query = (0.25, 0.25, 0.0625)
        for count in (1, 3):
            points = base + [(x, y, 1.0) for x, y, _ in base[:count]]
            boundary = scene([points])
            witness = boundary.resolve(5, query)
            self.assertEqual(witness.face, 0)
            self.assertGreaterEqual(witness.distance_upper, 1 / 256)
            self.assertLess(witness.distance_upper, 0.25**2)
            with self.assertRaises(ExposedBoundaryUnresolved):
                scene(
                    [[base[1], base[0], *points[2:]] if count == 1 else points[3:] + base]
                ).resolve(5, query)
            boundary.cells[0]["faces"].pop()
            with self.assertRaisesRegex(ExposedBoundaryUnresolved, "incomplete"):
                boundary.resolve(5, query)

    def test_nodal_contact_friction_and_constraints(self) -> None:
        from imppy.reporting.monitoring import SimulationMonitor

        with mesh_fixture() as mesh, output_directory() as folder:
            cfg = configuration(
                geometry=dict(probe_x0=0.0005, probe_y0=0.0005, probe_r=0.001, probe_z=0.001)
            )
            velocity = np.tile(
                np.array([2.0, -1.0, 3.0])[:, None], (1, len(mesh.coordinates))
            ).ravel()
            solver = self._solver(cfg, mesh, velocity=velocity, contact=False)
            self.assertIsNone(solver.contact.runtime.exterior_faces())
            self.assertIsNone(solver.contact.runtime.kernels)
            monitor = SimulationMonitor(cfg, solver, folder, stream=io.StringIO())
            try:
                monitor.observe()
                self._check(
                    np.isnan(monitor.observations.local_contact_areas()).all(),
                    "disabled contact fabricated area measurements",
                )
                with redirect_stdout(io.StringIO()):
                    solver.advance(1e-9)
                    solver.finish()
                monitor.observe()
                self._check(
                    solver.observation()["active_pair_count"] == 0,
                    "disabled contact acquired a pair",
                )
            finally:
                monitor.close()
        with mesh_fixture() as mesh:
            cfg = configuration(scenario=dict(mu_fric=0.3))
            v = np.zeros_like(mesh.coordinates)
            v[mesh.coordinates[:, 2] < 0.0] = [200.0, 0.0, 100.0]
            solver = self._solver(cfg, mesh, velocity=v.T.ravel(), contact=True, dt=2e-9)
            with redirect_stdout(io.StringIO()):
                row = run(solver, 3e-8)
            self._check(row["stored_contact_energy"] > 0.0, "normal contact did not load")
            self._check(
                solver.material.runtime.energy_transfers.fric > 0.0, "friction did not activate"
            )
            net = COMM.allreduce(
                np.sum(solver.contact.force.reshape(3, -1)[:, mesh.owned_mask], axis=1)
            )
            scale = COMM.allreduce(
                float(np.abs(solver.contact.force.reshape(3, -1)[:, mesh.owned_mask]).sum())
            )
            self._close(net, np.zeros(3), rtol=0.0, atol=1e-10 * scale + 1e-12)
            modes = ((True, False), (False, True)) if COMM.size == 1 else ((False, True),)
            for rigid, taylor in modes:
                cfg = configuration(scenario=dict(rigid_bullet=rigid, taylor=taylor))
                boundary = cfg.clamped_boundaries if taylor else None
                solver = self._solver(cfg, mesh, contact=True, boundary=boundary, dt=2e-9)
                with redirect_stdout(io.StringIO()):
                    run(solver, 2e-8)
                if taylor:
                    nodes = mesh.boundary_nodes("bottom")
                    self._check(COMM.allreduce(len(nodes)) > 0, "Taylor struck face is empty")
                    self._close(solver.displacement.values[:, nodes], 0.0, rtol=0.0, atol=0.0)
                    self._close(solver.velocity.values[:, nodes], 0.0, rtol=0.0, atol=0.0)
                    load = COMM.allreduce(float(np.linalg.norm(solver.contact.force)))
                    self._check(load > 0.0, "Taylor contact did not load")
                    anvil = solver.material.layout.mat_idx == 0
                    self._close(
                        solver.material.history.eqp.vec.NumPy()[anvil], 0.0, rtol=0.0, atol=0.0
                    )
                else:
                    nodes = solver.mass.bullet_vertices
                    old = mesh.coordinates[nodes]
                    now = old + solver.displacement.values[:, nodes].T
                    self._close(
                        np.linalg.norm(now[:, None] - now[None, :], axis=-1),
                        np.linalg.norm(old[:, None] - old[None, :], axis=-1),
                        rtol=2e-11,
                        atol=1e-14,
                    )

        # Reverse ownership is also a public native MPI path. Put the plate
        # vertices strictly inside the opposing face, away from edge ties.
        with mesh_fixture(reverse_interior=True) as mesh:
            cfg = configuration(kernels=dict(use_cpp=True), contact=dict(role="plate_slave"))
            v = np.zeros_like(mesh.coordinates)
            v[mesh.coordinates[:, 2] < 0.0, 2] = 100.0
            solver = self._solver(cfg, mesh, velocity=v.T.ravel(), contact=True, dt=2e-9)
            with redirect_stdout(io.StringIO()):
                row = run(solver, 3e-8)
            self._check(row["stored_contact_energy"] > 0.0, "reverse normal contact did not load")
            momentum = solver.momentum.finalize(solver.velocity.vec.NumPy(), committed=True)
            self._check(momentum["passed"], "reverse contact momentum did not balance")
