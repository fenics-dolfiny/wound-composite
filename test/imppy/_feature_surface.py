"""Distributed contact surfaces after changes to cell activity."""

import unittest
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from _contact_fixture import UM, sample
from _feature_migration import Episode, live_tasks
from _feature_support import FeatureCase
from _mesh_fixture import COMM, configuration, mesh_fixture

from imppy.contact import ACTIVITY_FLOOR
from imppy.contact.distributed.native import NativeContactBoundary
from imppy.contact.distributed.solver import DistributedContact, DistributedContactStats
from imppy.contact.distributed.surface import DistributedSurface
from imppy.output import collective_io
from imppy.solver import ExplicitSolver


class SurfaceFeatureTests(FeatureCase):
    def test_slide_across_excluded_face(self) -> None:
        """A low-activity cell still bounds the body at the shared edge."""
        for role, left, sign in (("bullet_slave", 5001, -1), ("plate_slave", 1009, 1)):
            cfg = configuration(
                kernels=dict(use_cpp=True),
                contact=dict(role=role),
                limits=dict(enable_damage=True, enable_element_deletion=True),
            )
            reverse = role == "plate_slave"
            with mesh_fixture(reverse_interior=reverse, split_master=True, cfg=cfg) as mesh:
                solver = self._solver(cfg, mesh, contact=True)
                solver.cells.array[mesh.cell_tags == left] = ACTIVITY_FLOOR
                # Two query nodes project left of the seam. The eligible
                # edge lies a quarter micrometre away in both x and z.
                dx = sign * 0.25 * UM
                sample(solver, 0, dx, 0.0)
                loaded = sample(solver, 1, dx, 1.25 * UM)
                self._check(loaded["n_active"] == 2, "excluded face admitted a pair")
                if COMM.size == 1:  # The serial solver also publishes rim diagnostics.
                    rim = loaded["rim"]["reverse" if reverse else "forward"]
                    self.assertEqual(rim[2], 2)
                    self._close(rim[3], (np.sqrt(2) - 1) * abs(dx), atol=2e-18, rtol=0)

                # An exact tie remains excluded. Entering the eligible
                # face starts two unloaded springs at the current depth.
                for step, shift, count in ((2, 0.0, 2), (3, -dx, 4)):
                    diag = sample(solver, step, shift, 1.25 * UM)
                    self._check(diag["n_active"] == count, "wrong contact count at the seam")
                    self._close(diag["stored_contact_energy"], loaded["stored_contact_energy"])
                deeper = sample(solver, 4, -2 * dx, 1.5 * UM)
                self._check(
                    deeper["stored_contact_energy"] > loaded["stored_contact_energy"],
                    "no spring loading",
                )
                with self.assertRaisesRegex(RuntimeError, "loaded pair.*shadow reason 0"):
                    sample(solver, 5, dx, 1.5 * UM)

    @unittest.skipUnless(COMM.size == 3, "requires a coordinator and two contact workers")
    def test_reverse_boundary_retry(self) -> None:
        """Resolve the nearest feature before committing history."""
        from imppy.contact.exposed import distributed_witnesses
        from imppy.contact.state import OnsetObservation

        cfg = configuration(contact=dict(role="plate_slave"))
        with mesh_fixture(reverse_interior=True, split_master=True, cfg=cfg) as mesh:
            solver = self._solver(cfg, mesh, contact=True)
            engine = self._required(solver.contact.runtime.engine, "contact engine")
            # Keep all eight queries on one task host and inside the
            # search box so a single reply splits into two ranges.
            engine.migrate_slaves(
                {n: 1 for n in engine.part.assigned_slave_areas if COMM.rank != 1}
            )
            boundary = NativeContactBoundary.build(engine)
            data, policy, law = NativeContactBoundary.inputs(engine)
            params: dict[str, object] = dict(
                law, dt=2e-9, time=0.0, step=0, viz=False, speculative=False, dump=False
            )
            history = boundary.extension.NativeHistoryStore(engine.state, OnsetObservation)
            generation = history.generation
            u = np.zeros_like(mesh.coordinates)
            fields = (u, np.zeros_like(u), np.ones_like(u), solver.cells.array)

            u[mesh.coordinates[:, 2] > 0, 2] = -0.9e-3
            with self.assertRaisesRegex(RuntimeError, "configuration differs across ranks"):
                boundary.extension.NativeDistributedContact(
                    COMM.py2f(), data, policy | dict(reply_threads=2 if COMM.rank == 2 else 1)
                )
            split = policy | dict(reply_threads=2, query_batch=8)
            threaded = boundary.extension.NativeDistributedContact(COMM.py2f(), data, split)

            # Reverse just the left top face in the feature halo. The
            # two sides now traverse the seam in the same direction.
            ref, loops = data["feature_reference"], data["feature_loops"]
            assert isinstance(ref, np.ndarray) and isinstance(loops, list)
            for i, face in enumerate(loops):
                points = ref[list(face)]
                if points[:, 0].min() == 0 and np.all(points[:, 2] == ref[:, 2].max()):
                    loops[i] = face[::-1]
            broken = boundary.extension.NativeDistributedContact(COMM.py2f(), data, split)
            with self.assertRaisesRegex(RuntimeError, "nonmanifold shared contact edge"):
                broken.evaluate(history, params, *fields)
            self._check(history.generation == generation, "published an unresolved feature")

            # Shift off the seam. Four interior projections now have
            # independent witnesses from the complete master volume.
            u[mesh.coordinates[:, 2] < 0] = [UM, 0, 1.25 * UM]
            tasks = engine.part.assigned_slave_metadata
            queries = [
                (n, tasks[n][1]) for n in engine.part.assigned_slave_areas if tasks[n][1][2] == 0
            ]
            choices, frozen, active = distributed_witnesses(engine, u, solver.cells.array, queries)
            params.update(exposed_displacement=frozen, exposed_activity=active)
            params["exposed_faces"] = [(n, f + 10000, p, b) for n, f, p, b in choices]
            with self.assertRaisesRegex(RuntimeError, "admitted interior facet"):
                boundary.controller.evaluate(history, params, *fields)
            params["exposed_faces"] = [(n, f, p, b / 2) for n, f, p, b in choices]
            with self.assertRaisesRegex(RuntimeError, "does not enclose"):
                boundary.controller.evaluate(history, params, *fields)
            self._check(history.generation == generation, "published an invalid distance bound")
            params["exposed_faces"] = choices
            other = threaded.evaluate(history.clone(), params, *fields)
            result = boundary.controller.evaluate(history, params, *fields)
            self._check(result["diagnostics"]["n_active"] == 4, "incomplete boundary retry")
            self._check(history.generation == generation + 1, "wrong retry history generation")
            self.assertGreater(COMM.allreduce(threaded.metrics["reply_regions"]), 0)
            for key in ("owner_rows", "owner_values", "nodes"):
                self._close(other[key], result[key], rtol=0, atol=0)

    def test_reference_exterior_area(self) -> None:
        from imppy.contact.carea import ExteriorFaces, carea_parts

        with self.assertRaisesRegex(ValueError, "3 or 4"):
            ExteriorFaces.build([[0, 1]], [0], [0])
        cfg = configuration(limits=dict(enable_damage=True, enable_element_deletion=True))
        with mesh_fixture(layered_plate=True, cfg=cfg) as mesh:
            solver = self._solver(cfg, mesh, contact=True)
            rt = solver.contact.runtime
            exterior = self._required(rt.exterior_faces(), "layered exterior")
            x = mesh.coordinates
            cells = solver.cells.array
            with self.assertRaisesRegex(ValueError, "aligned"):
                carea_parts(exterior, cells, x, np.zeros(len(x) + 1, bool))
            # A half-width prism and a unit cube split into three layers
            # (mm). Loading only their left sides touches five of the six
            # outer faces of each solid and fully covers just one.
            for mask, expected in (
                (np.ones(len(x), bool), [2.5, 2.5, 6.0, 6.0]),
                (x[:, 0] < 0.0005, [2.0, 0.5, 5.0, 1.0]),
            ):
                values = carea_parts(exterior, cells, x, mask)
                self._close(np.sum(COMM.allgather(values), axis=0) * 1e6, expected, atol=1.0e-13)

    def test_contact_retiming_rejections(self) -> None:
        cfg = configuration()
        with mesh_fixture(cfg=cfg) as mesh:
            rt = self._solver(cfg, mesh, contact=True).contact.runtime
            diag = dict(fric_power=4.0, fric_dD_sum=2.0)
            for dt, reason, error in (
                (0.6, "nonincreasing", ValueError),
                (1.0e-310, "non-finite retimed", FloatingPointError),
            ):
                with self.assertRaisesRegex(RuntimeError if COMM.size > 1 else error, reason):
                    rt.retime_evaluation(diag, old_dt=0.5, new_dt=dt, step=0)
            if COMM.size > 1:
                with self.assertRaisesRegex(RuntimeError, "increments disagree"):
                    rt.retime_evaluation(
                        diag, old_dt=0.5, new_dt=0.25 if COMM.rank else 0.125, step=0
                    )
            self.assertEqual(diag["fric_power"], 4.0)
            rt.retime_evaluation(diag, old_dt=0.5, new_dt=0.25, step=0)
            self.assertEqual(diag["fric_power"], 8.0)

    @contextmanager
    def _layered_pair(
        self, role: str, friction: float = 0.0
    ) -> Iterator[tuple[ExplicitSolver, DistributedContact, DistributedSurface]]:
        reverse = role == "plate_slave"
        cfg = configuration(
            contact=dict(role=role),
            scenario=dict(mu_fric=friction),
            limits=dict(enable_damage=True, enable_element_deletion=True),
        )
        with mesh_fixture(reverse_interior=reverse, layered_plate=True, cfg=cfg) as mesh:
            solver = self._solver(cfg, mesh, contact=True)
            engine = self._required(solver.contact.runtime.engine, "contact engine")
            surface = self._required(engine.surface, "distributed surface")
            yield solver, engine, surface

    def _layers(self, surface: DistributedSurface) -> tuple[int, int]:
        # Find the middle layer by its two neighbours, independently of
        # cell numbering and which worker owns each layer.
        ids = surface.part.element_ids
        adjacent = [
            int(ids[side.element])
            for side in surface.part.sides
            if side.body == 0 and side.other_element >= 0
        ]
        degree = Counter(g for group in COMM.allgather(adjacent) for g in group)
        self.assertEqual(sorted(degree.values()), [1, 1, 2])
        middle = next(g for g in degree if degree[g] == 2)
        end = min(g for g in degree if g != middle)
        return middle, end

    @unittest.skipUnless(COMM.size == 3, "requires a coordinator and two contact workers")
    def test_exposed_boundary_across_internal_layers(self) -> None:
        """A point in layer two projects onto the base of layer one."""
        from imppy.contact.exposed import distributed_witnesses

        with self._layered_pair("bullet_slave") as (_, engine, _):
            part = engine.part
            u = np.zeros_like(part.setup.ref_coords)
            activity = np.ones(len(part.mesh.element_ids))
            point = (5e-4, 5e-4, 3.6e-4)
            # Only one worker asks, but every owner contributes its cells.
            with self.assertRaisesRegex(RuntimeError, "no exposed original facet"):
                distributed_witnesses(
                    engine, u, None, [(7, (0.0, 0.0, -1.0))] if COMM.rank == 1 else []
                )
            requests = [(7, point)] if COMM.rank == 1 else []
            choices, frozen, live = distributed_witnesses(engine, u, activity, requests)
            live = self._required(live, "frozen cell activity")
            for snapshot, source in ((frozen, u), (live, activity)):
                self._check(
                    not snapshot.flags.writeable and not np.shares_memory(snapshot, source),
                    "retry must retain a detached read-only endpoint",
                )
                self._close(snapshot, source)
            self._check(len(choices) == len(requests), "another worker received the witness")
            node, face, location, bound = COMM.bcast(choices, root=1)[0]
            self.assertEqual((node, location), (7, point))
            self.assertGreaterEqual(bound, point[2] ** 2)
            self.assertLess(bound, (point[2] + 1e-10) ** 2)
            heights = [
                part.setup.ref_coords[engine.local_of[v], 2]
                for f in part.faces
                if f.number == face
                for v in f.vertices
            ]
            self._close([z for row in COMM.allgather(heights) for z in row], np.zeros(4))

    @unittest.skipUnless(COMM.size == 3, "requires a coordinator and two contact workers")
    def test_surface_refresh_after_layer_removal(self) -> None:
        for role, end_first in (
            ("bullet_slave", False),
            ("plate_slave", False),
            ("plate_slave", True),
        ):
            reverse = role == "plate_slave"
            with self._layered_pair(role) as (_, engine, surface):
                reference = collective_io(
                    COMM,
                    "build control surface",
                    lambda: DistributedSurface(
                        COMM,
                        surface.part,
                        engine.part.mesh.vertex_ids,
                        engine.part.faces,
                        initial_areas=engine.part.assigned_slave_areas,
                        retain_orphans=True,
                    ),
                )
                self._compare_refreshes(surface, reference, reverse, end_first)

        self._compare_migrated_routes()

    def _compare_migrated_routes(self) -> None:
        # Relocate the query nodes, then expose two faces and finally
        # orphan one end layer. After the first reordering, changed rows
        # alone must produce the same result as rerouting the whole table.
        with self._layered_pair("plate_slave") as (solver, engine, surface):
            tasks = dict(engine.part.assigned_slave_areas)
            # Before any evaluation there are tasks but no history slots.
            # Both backends must transfer custody from this empty state.
            plan = {g: 3 - COMM.rank for g in tasks}
            by_rank = COMM.allgather(tasks)
            expected = by_rank[-COMM.rank]
            saved = solver._checkpoint()
            reference = replace(engine.kernels, distributed_contact=None)
            bad_rank = next(i for i, t in enumerate(by_rank) if t)
            for kernels in (engine.kernels, reference):
                # A bool is an int subclass but never a valid rank. Refuse
                # one worker's bad plan before publishing any custody.
                with patch.object(engine, "kernels", kernels):
                    self._check(not engine.migrate_slaves({}), "empty transfer changed custody")
                    bad: dict[int, int] = {min(tasks): True} if COMM.rank == bad_rank else plan
                    with self.assertRaisesRegex(RuntimeError, f"rank {bad_rank}"):
                        engine.migrate_slaves(bad)
                    self._check(
                        engine.part.assigned_slave_areas == tasks, "failed transfer committed"
                    )
            with patch.object(engine, "kernels", reference):
                self._check(engine.migrate_slaves(plan), "no reference transfer")
                self._check(engine.part.assigned_slave_areas == expected, "reference custody")
            solver._restore(saved)
            self._check(engine.migrate_slaves(plan), "no native transfer")
            self._check(engine.part.assigned_slave_areas == expected, "native custody")
            solver.advance(1e-10)
            ids = surface.part.element_ids
            cells = solver.cells.array
            for number in self._layers(surface):
                cells[ids == number] = 0.0
                solver.contact.runtime.refresh_surface(
                    step=solver.step, time=solver.time, report=lambda *_: None
                )
                home = self._required(engine._route_record, "surface route")
                areas, effective, entries, volume = engine._routed_task_tables(*home)
                part = engine.part
                self._check(areas == part.assigned_slave_areas, "changed surface area")
                self._check(effective == engine.effective_slave_areas, "changed support")
                self._check(entries == part.assigned_slave_entries, "changed interpolation")
                self._check(volume == part.assigned_slave_volume, "changed volume support")
            moved = COMM.allreduce(engine.stats.task_rows_routed)
            self._check(0 < moved < 16, f"expected a partial exchange, got {moved} rows")

    def _compare_refreshes(
        self,
        surface: DistributedSurface,
        reference: DistributedSurface,
        reverse: bool,
        end_first: bool,
    ) -> None:
        ids = surface.part.element_ids
        middle, end = self._layers(surface)
        stats, control_stats = DistributedContactStats(), DistributedContactStats()
        threshold = ACTIVITY_FLOOR + 1e-8
        activity = np.ones(len(ids))
        # Element, new activity, plate faces lost, gained and remaining.
        # Removing the middle layer exposes both neighbouring end faces.
        # Remove from an end instead to keep live shared nodes on the
        # second deletion. Their areas must be recomputed incrementally.
        first, second = (end, middle) if end_first else (middle, end)
        for cell, value, lost, added, count in (
            (middle, 1.0, 0, 0, 14),
            (middle, 0.75, 0, 0, 14),
            (first, 0.0, 5, 1, 10) if end_first else (first, 0.0, 4, 2, 12),
            (second, 0.5, 0, 0, 10 if end_first else 12),
            (second, 0.0, 5, 1, 6) if end_first else (second, 0.0, 6, 0, 6),
            (second, 0.0, 0, 0, 6),
        ):
            if added:
                # A nonfinite value on the affected layer's owner must
                # stop all ranks before they publish a new generation.
                record = surface.incremental
                bad = activity.copy()
                bad[ids == cell] = np.nan
                message = ""
                try:
                    surface.refresh(bad, threshold, stats)
                except RuntimeError as error:
                    message = str(error)
                self._check("distributed surface activity" in message, message)
                self._check(surface.incremental is record, "failed refresh was published")
            activity[ids == cell] = value
            faces, areas, effective, delta, entries = surface.refresh(activity, threshold, stats)
            full = reference.refresh(activity, threshold, control_stats, full=True)

            def compare() -> None:
                self.assertEqual(faces, full[0])
                self.assertEqual(areas, full[1])
                self.assertEqual(effective, full[2])
                np.testing.assert_array_equal(delta, full[3])
                self.assertEqual(entries, full[4])
                self.assertEqual(entries.faces, full[4].faces)
                self.assertEqual(surface.live_faces, reference.live_faces)
                self.assertEqual(surface.feature_loops, reference.feature_loops)
                self.assertEqual(surface.feature_owner_of, reference.feature_owner_of)
                self.assertEqual(surface.feature_hosts, reference.feature_hosts)
                self.assertEqual(surface.feature_numbers, reference.feature_numbers)
                self.assertEqual(surface.master_activity, reference.master_activity)
                self.assertEqual(surface.master_boundary, reference.master_boundary)
                self.assertEqual(surface.home_volume, reference.home_volume)
                self.assertEqual(surface.retained, reference.retained)

            collective_io(COMM, "compare surface refresh", compare)
            self._close(delta, [[lost, added, count], [0, 0, 6]], atol=0.0, rtol=0.0)
            owned = [face.number for face in faces]
            master_ids = [number for group in COMM.allgather(owned) for number in group]
            self.assertEqual(len(master_ids), 6 if reverse else count)
            self.assertEqual(len(set(master_ids)), len(master_ids))
            # The narrower body has a square 0.5 mm cross section. Its
            # live surface excludes any stored areas of orphan nodes.
            live_area = COMM.allreduce(
                sum(a for n, a in areas.items() if n not in surface.retained)
            )
            expected = {14: 2.5, 12: 7 / 3, 10: 11 / 6, 6: 7 / 6}[count] if reverse else 2.5
            self.assertAlmostEqual(live_area * 1e6, expected, places=12)
            self.assertEqual(
                COMM.allreduce(len(surface.retained)), {6: 8, 10: 4}.get(count, 0) if reverse else 0
            )
        self._check(stats.surface_refreshes_incremental > 0, "incremental refresh never ran")
        self._check(control_stats.surface_refreshes_incremental == 0, "control reused a refresh")

    @unittest.skipUnless(COMM.size == 3, "requires a coordinator and two contact workers")
    def test_surface_publication_rollback_and_retry(self) -> None:
        for role in ("bullet_slave", "plate_slave"):
            with self._layered_pair(role, friction=0.5) as (solver, engine, surface):
                self._publication(solver, engine, surface)

    @unittest.skipUnless(COMM.size == 3, "requires a coordinator and two contact workers")
    def test_removed_master_handoff(self) -> None:
        """Close a migrated pair on the fixed deletion endpoint."""
        from _contact_fixture import DT

        with self._layered_pair("bullet_slave", friction=0.5) as (solver, engine, _):
            stored = self._load_and_migrate(solver, engine)
            runtime = solver.contact.runtime
            solver.velocity.values.fill(0.0)
            solver.cells.array[solver.mesh.cell_tags == 5001] = 0.0
            u = solver.displacement.values
            closure, _ = engine.refresh_surface(
                solver.cells.array, u.ravel(), step=3, defer_body=True
            )
            self._check(self._required(closure, "deferred closure").deletion_E == 0, "early charge")
            self.assertEqual(
                COMM.allreduce(list(engine.state.engage["face"].values()).count(-1)), 4
            )

            moving = solver.mesh.coordinates[:, 2] < 0
            saved = u[:, moving].copy()
            u[2, moving] += UM
            with self.assertRaisesRegex(RuntimeError, "same physical endpoint"):
                runtime.evaluate(DT, do_viz=False, step=3, time=3 * DT, removal_event=True)
            u[:, moving] = saved
            for step, released in ((3, stored), (4, 0.0)):
                diag = runtime.evaluate(
                    DT, do_viz=False, step=step, time=step * DT, removal_event=step == 3
                )
                self._close(diag["deletion_E"], released, rtol=2e-12, atol=0)
                self._check(diag["n_active"] == 0, "deleted layer still carries force")
                self._close(solver.contact.force, 0.0, atol=0)

    def _load_and_migrate(self, solver: ExplicitSolver, engine: DistributedContact) -> float:
        moving = solver.mesh.coordinates[:, 2] < 0
        dt = 2.0e-9
        displacement = solver.displacement.values
        for step, (x, z) in enumerate(((0.0, 0.0), (0.0, 1.25), (0.025, 1.5))):
            position = np.array([x, 0.0, z])[:, None] * 1e-6
            solver.velocity.values[:, moving] = (position - displacement[:, moving]) / dt
            displacement[:, moving] = position
            diag = solver.contact.runtime.evaluate(dt, do_viz=False, step=step, time=step * dt)
        self._check(
            diag["n_active"] == 4 and diag["stored_contact_energy"] > 0,
            "expected four loaded pairs",
        )
        tasks = collective_io(COMM, "inspect pairs", lambda: live_tasks(engine))
        active = COMM.allgather([node for node, (_, _, pair) in tasks.items() if pair is not None])
        owner = next(rank for rank in (1, 2) if active[rank])
        node = min(active[owner])
        self._check(
            engine.migrate_slaves({node: 3 - owner} if COMM.rank == owner else {}),
            "transfer did not run",
        )
        self._check(
            (node in engine.part.assigned_slave_areas) == (COMM.rank == 3 - owner),
            "wrong task host",
        )
        return float(diag["stored_contact_energy"])

    def _publication(
        self, solver: ExplicitSolver, engine: DistributedContact, surface: DistributedSurface
    ) -> None:
        # Removing the middle layer changes the face inventory without
        # disturbing the loaded interface. Then remove its actual support.
        energy = self._load_and_migrate(solver, engine)
        runtime = solver.contact.runtime
        # A missing input binding requires a complete refresh after
        # migration. A worker rejecting publication must not consume it.
        boundary = self._required(engine._native_boundary, "native boundary")
        original = solver._checkpoint()
        boundary.partition = replace(engine.part)
        boundary.input_binding = None
        before_step = engine.state.last_step[0]
        with self.assertRaisesRegex(RuntimeError, "contact visualization"):
            runtime.evaluate(2e-9, do_viz=True, step=3, time=6e-9)
        self._check(
            boundary.input_binding is None and engine.state.last_step[0] == before_step,
            "failed step published",
        )
        solver.velocity.values.fill(0)
        retried = runtime.evaluate(2e-9, do_viz=False, step=3, time=6e-9)
        self._check(
            retried["n_active"] == 4 and boundary.input_binding is not None, "failed to rebind"
        )
        self._close([retried["stored_contact_energy"]], [energy], atol=0, rtol=1e-12)
        solver._restore(original)
        ids = surface.part.element_ids
        middle, _ = self._layers(surface)
        before = collective_io(COMM, "snapshot pairs", lambda: live_tasks(engine))

        def episodes() -> dict[int, Episode]:
            return {n: pair for n, (_, _, pair) in live_tasks(engine).items() if pair is not None}

        local = {n: pair for n, (_, _, pair) in before.items() if pair is not None}
        loaded = set().union(*COMM.allgather({pair.face for pair in local.values()}))
        owners = {int(ids[s.element]) for s in surface.part.sides if s.number in loaded}
        (support,) = set().union(*COMM.allgather(owners))
        self.assertNotEqual(middle, support)

        def remove(cell: int) -> bool:
            runtime.cells.array[ids == cell] = 0.0
            return runtime.refresh_surface(step=3, report=lambda *_: None, time=4e-9)

        # Fail on a worker only after the new face metadata is visible.
        saved = solver._checkpoint()
        original_faces = engine.part.faces
        original_events = engine.surface_events.copy()
        failure = ""
        injected = patch.object(
            NativeContactBoundary,
            "lifecycle_inputs",
            side_effect=ValueError("injected post-publication fault"),
        )
        with injected if COMM.rank == 2 else nullcontext():
            try:
                remove(middle)
            except RuntimeError as err:
                failure = str(err)
        self._check("rank 2" in failure and "injected post-publication fault" in failure, failure)
        self._check(surface.reordered[0], "failed before publishing the plate change")
        solver._restore(saved)
        self._check(
            engine.part.faces == original_faces and engine.surface_events == original_events,
            "stale surface",
        )
        self._check(
            not surface.reordered[0] and np.all(runtime.cells.array == 1.0), "stale cell activity"
        )
        self._check(
            collective_io(COMM, "restored pairs", lambda: live_tasks(engine)) == before,
            "failed rollback",
        )
        self._check(remove(middle), "retry did not publish")
        self._check(
            collective_io(COMM, "retained pairs", episodes) == local, "unaffected pair changed"
        )
        self._check(runtime.energy_transfers.removed_contact == 0.0, "unaffected contact charged")
        self._check(engine.surface_events["faces_exposed"] == 2, "wrong exposed face count")

        # Compare reference and native closure from the same loaded
        # endpoint, then retry the native event after rollback.
        reference = replace(engine.kernels, distributed_contact=None)
        reference_work = None
        for mode in ("reference", "native", "retry"):
            saved = solver._checkpoint()
            with (
                patch.object(engine, "kernels", reference) if mode == "reference" else nullcontext()
            ):
                self._check(remove(support), "support change not published")
                self._check(not remove(support), "duplicate rebuild")
            self._check(
                not engine.state.engage["face"] and not engine.state.slip_history,
                "lost support still engaged",
            )
            events = engine.surface_events
            self._check(
                events["pairs_closed"] == 4 and events["rebuilds"] == 2, "wrong closure count"
            )
            self._check(events["released_Et"] > 0, "tangential energy missing")
            self._close(
                [
                    runtime.energy_transfers.removed_contact,
                    events["released_E"] + events["released_Et"],
                ],
                energy,
                rtol=2e-12,
                atol=0.0,
            )
            work = events["released_E"], events["released_Et"]
            if reference_work is None:
                reference_work = work
            else:
                self._close(work, reference_work, rtol=2e-12, atol=0.0)
            if mode != "retry":
                solver._restore(saved)
                self._check(
                    collective_io(COMM, "restored after closure", episodes) == local,
                    "pairs not restored",
                )
                self._check(
                    runtime.energy_transfers.removed_contact == 0.0,
                    "removal charge survived rollback",
                )
