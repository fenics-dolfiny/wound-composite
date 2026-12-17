"""State restoration, input validation and output failure handling."""

import io
import json
import math
import unittest
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn
from unittest.mock import Mock, create_autospec, patch

import numpy as np
from _feature_support import FeatureCase
from _mesh_fixture import COMM, configuration, mesh_fixture, output_directory
from mpi4py import MPI

from imppy.output import ParallelVTKHDFOutput, RunOutput, collective_io

if TYPE_CHECKING:
    from imppy.reporting.monitoring import SimulationMonitor


def _output_solver() -> Any:
    from imppy.solver import ExplicitSolver

    return create_autospec(
        ExplicitSolver,
        instance=True,
        mesh=SimpleNamespace(comm=COMM),
        terminal_failure=None,
        contact=None,
        last_channels={"dt": 1e-9},
    )


class RuntimeFeatureTests(FeatureCase):
    """State restoration, input validation and output failure handling."""

    def test_regional_kinetic_inputs(self) -> None:
        """Plain and wrapped velocities give the same owned energies."""
        from imppy.fem.fields import ArrayVector, NumpyVec
        from imppy.reporting.diagnostics import ke_bullet, ke_plate, ke_regions, physical_kinetic

        # Two nodes, component-major layout. Node 1 is the projectile.
        mass = np.arange(1.0, 7.0, dtype=np.float64)
        velocity = np.array([1.0, 1.0, -2.0, 1.0, 0.5, -1.0])
        nodes = np.array([1], dtype=np.int64)
        owned = np.array([True, True, False, True, True, False])
        for vector in (velocity, ArrayVector(velocity), NumpyVec(velocity)):
            for mask, expected in ((None, (7.125, 6.0)), (owned, (1.125, 3.0))):
                self.assertEqual(ke_regions(mass, vector, nodes, 2, mask), expected)
                self.assertEqual(ke_plate(mass, vector, nodes, 2, mask), expected[0])
                self.assertEqual(ke_bullet(mass, vector, nodes, 2, mask), expected[1])
                self.assertEqual(physical_kinetic(mass, velocity, mask), sum(expected))
        for invalid, reason in (([-1], "in-range"), ([2], "in-range"), ([1, 1], "distinct")):
            with self.assertRaisesRegex(ValueError, reason):
                ke_regions(mass, velocity, np.asarray(invalid), 2)
        velocity[1] = 1e20
        self.assertEqual(ke_plate(mass, velocity, nodes, 2), 7.125)
        velocity[1] = np.inf
        with np.errstate(invalid="ignore"):
            self.assertTrue(np.isnan(ke_plate(mass, velocity, nodes, 2)))

    def test_frozen_probe_weights(self) -> None:
        """A 1:3 mass split survives rescaling and live field updates."""
        from imppy.fem.fields import NodalField
        from imppy.reporting.diagnostics import ProjectileProbe

        comm = COMM if COMM.size > 1 else None
        with mesh_fixture(interior=False, cfg=configuration()) as mesh:
            v = NodalField(mesh).vec
            u = NodalField(mesh).vec
            nodes = np.flatnonzero(mesh.coordinates[:, 2] < 0.0)
            n = len(mesh.vertex_ids)
            right = mesh.coordinates[:, 0] > 5e-4
            owners = np.tile(mesh.owned_mask, 3) if comm is not None else None
            for scale in (1.0, 1e-40):
                mass = scale * np.tile(np.where(right, 3.0, 1.0), 3)
                v.NumPy().fill(0.0)
                u.NumPy().fill(0.0)
                probe = ProjectileProbe.build(mass, nodes, n, v, u, owned=owners, comm=comm)
                mass.fill(0.0)
                v.NumPy()[:n] = np.where(right, 6.0, 2.0)
                v.NumPy()[2 * n :] = np.where(right, 4.0, -4.0)
                u.NumPy()[:n] = np.where(right, 4.0, 0.0)
                u.NumPy()[2 * n :] = np.where(right, 1.0, -3.0)
                expected = (2.0, 0.0, 5.0, 3.0)
                self._close(probe.sample(), expected, atol=1e-15)
                self._close((probe.vz(), probe.uz(), probe.vx(), probe.ux()), expected, atol=1e-15)
                with self.assertRaisesRegex(FloatingPointError, "positive total"):
                    ProjectileProbe.build(mass, nodes, n, v, u, owned=owners, comm=comm)

    def test_probe_failure_agreement(self) -> None:
        from imppy.fem.fields import NodalField
        from imppy.reporting.diagnostics import PlateDispProbe, StartupMassWeights

        comm = COMM if COMM.size > 1 else None
        with mesh_fixture(interior=False) as mesh:
            displacement = NodalField(mesh)
            n = len(mesh.vertex_ids)
            indices = np.flatnonzero(mesh.coordinates[:, 2] < 0.0)
            plate = PlateDispProbe.build(displacement, indices, n, comm=comm)
            other = PlateDispProbe.build(
                displacement, np.array([*indices, -1, n], dtype=np.int64), n, comm=comm
            )
            np.testing.assert_array_equal(other.z_dofs, plate.z_dofs)
            values = displacement.vec.NumPy()
            values[plate.z_dofs] = -2.0
            # Empty ranks cannot mask a negative maximum or a failed read.
            self._close(plate.u3_max(), -2.0)
            culprit = max(COMM.allgather(COMM.rank if plate.z_dofs.size else -1))
            if COMM.rank == culprit:
                values[plate.z_dofs[0]] = np.nan
            with self.assertRaisesRegex(RuntimeError if comm else ValueError, "non-finite plate"):
                plate.u3_max()
            values.fill(0.0)
            self._close(plate.u3_max(), 0.0)
        for invalid, reason, error in (
            (np.array([-1.0, 1.0]), "nonnegative", ValueError),
            (np.full(2, np.finfo(float).max), "finite range", FloatingPointError),
        ):
            mass = invalid if COMM.rank == 0 else np.ones(2)
            with self.assertRaisesRegex(RuntimeError if comm else error, reason):
                StartupMassWeights.build(mass, np.arange(2), np.ones(2, bool), comm)

        initial = np.array([3.0, 5.0])
        reversed_dofs = np.array([1, 0], dtype=np.int64)
        owned = np.full(2, COMM.rank == 0)
        if comm:
            with self.assertRaisesRegex(RuntimeError, "DOF ownership"):
                StartupMassWeights.build(
                    initial, np.arange(2), owned[:1] if COMM.rank == 0 else owned, comm
                )
        frozen = StartupMassWeights.build(initial, reversed_dofs, owned, comm)
        initial.fill(0)
        self._close(frozen.weights, [5, 3])
        self.assertEqual(frozen.total, 8)

    def test_initial_debug_observations(self) -> None:
        """One of two 1 mm cubes moves. Some ranks own no nodes."""
        from imppy.reporting.diagnostics import DebugDiagnostics, ProjectileProbe

        cfg = configuration(debug=dict(debug_norms=True))
        output = io.StringIO()
        with mesh_fixture(interior=False, cfg=cfg) as mesh, redirect_stdout(output):
            solver = self._solver(cfg, mesh)
            mass = solver.mass
            nodes = mass.bullet_vertices
            n = solver.geometry.n_vertices
            v = solver.velocity.vec
            u = solver.displacement
            debug = DebugDiagnostics(cfg, mass, v, u, nodes, mesh.coordinates, n)
            obs = self._required(debug.initial_norms(), "initial observations")
            rho = cfg.properties.bullet.rho
            expected = 0.5 * rho * 1e-9 * 100**2
            self._close(
                [obs["kinetic"], obs["vz_max"], obs["displacement"], obs["bullet_nodes"]],
                [expected, 100.0, 0.0, 8],
                rtol=1e-12,
                atol=0.0,
            )
            probe = ProjectileProbe.build(
                mass.array, nodes, n, v, u.vec, comm=mass.comm, owned=mass.owned
            )
            debug.initial_kinetic(0.0, expected, probe)
            debug.initial_stress(solver.material.history)
            debug.force_norms(0, u.vec, u.vec, dict(n_active=0, pen_max=0.0))
            debug.pre_constitutive(85, solver.measures)
            for label in ("projectile_mean_vel_z=100.0", "n_active=0", "minJ="):
                self._check(label in output.getvalue(), label)
            # Sample only local bad DOFs, including ranks with no nodes.
            v.NumPy()[:1] = np.nan
            u.vec.NumPy()[-1:] = np.inf
            debug.pre_constitutive(86, solver.measures)
            for message in ("v NaN DOFs: [0]", f"u NaN DOFs: [{3 * n - 1}]"):
                self._check((message in output.getvalue()) == bool(n), message)

    @unittest.skipUnless(COMM.size > 1, "distributed partition summary")
    def test_mesh_summary_failure_is_agreed(self) -> None:
        """Check a root console failure is broadcast before meshing."""

        def unavailable(*args: Any, **kwargs: Any) -> None:
            if args and str(args[0]).startswith("[Gmsh partition]"):
                raise OSError("partition console unavailable")

        with (
            patch("builtins.print", side_effect=unavailable),
            patch("dolfinx.mesh.create_mesh") as create,
        ):
            with self.assertRaisesRegex(RuntimeError, "partition console unavailable"):
                with mesh_fixture(cfg=configuration()):
                    pass
            create.assert_not_called()

    @unittest.skipUnless(COMM.size > 1, "distributed optional performance report")
    def test_performance_failures_are_agreed(self) -> None:
        """Check local preparation and root formatting fail together."""
        from imppy.contact.distributed.solver import DistributedContact
        from imppy.reporting.runtime import collect_performance

        def collect(
            counts: dict[str, Any],
            points: list[int],
            *,
            loop: float = 1.0,
            engine: DistributedContact | None = None,
        ) -> None:
            collect_performance(
                comm=COMM,
                timing={"loop": loop},
                plastic_points=points,
                engine=engine,
                counts=counts,
                rank_rows=[],
                step=1,
            )

        for phase, reason in (
            ("prepare", "IndexError"),
            ("summary", "bad summary"),
            ("print", "performance console"),
        ):

            def unavailable(*args: Any, **kwargs: Any) -> None:
                if phase == "print" and args and str(args[0]).startswith("[rank-timing]"):
                    raise OSError("performance console unavailable")

            counts: dict[str, Any] = {}
            points = [] if phase == "prepare" and COMM.rank == COMM.size - 1 else [0]
            summary = patch(
                "imppy.reporting.runtime._performance_summary",
                side_effect=ValueError("bad summary"),
            )
            with (
                patch("builtins.print", side_effect=unavailable),
                summary if phase == "summary" else nullcontext(),
                self.assertRaisesRegex(RuntimeError, reason),
            ):
                collect(counts, points)
            self.assertNotIn("measured", counts)
        with redirect_stdout(io.StringIO()):
            collect(counts, [COMM.rank], loop=float(COMM.rank + 1))
        self.assertEqual(counts["measured"]["plastic_points_per_rank"], list(range(COMM.size)))
        self.assertEqual(
            counts["measured"]["timing_s"]["loop"]["per_rank"], list(range(1, COMM.size + 1))
        )
        # Native metric preparation may return an unusable scalar on one
        # rank.
        engine: DistributedContact = create_autospec(
            DistributedContact,
            instance=True,
            stats=SimpleNamespace(
                ghost_vertices_peak=object() if COMM.rank == COMM.size - 1 else 0, received_bytes=0
            ),
            part=SimpleNamespace(global_faces=1, global_slaves=1),
        )
        with (
            patch("imppy.reporting.runtime._contact_performance_metrics", return_value={}),
            patch("imppy.reporting.runtime._print_contact_performance"),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "performance contact counts"):
                collect({}, [0], engine=engine)

    def test_source_archive_contains_capture_runtime(self) -> None:
        """Check source archives keep code and omit generated files."""
        import imppy.output as output
        from imppy.output import archive_inputs

        package = Path(output.__file__).resolve().parent
        names = ("contact_capture.py", "contact_capture_runtime.py", "contact_surface_witness.py")
        cfg = configuration()
        self.assertEqual(Path(cfg.provenance.src_dir).resolve(), package)
        for name in names:
            self.assertTrue((package / "tools" / name).is_file(), name)
        with TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            keep = {"__init__.py", "NOTICE", "cpp/CMakeLists.txt", "cpp/data.hpp", "materials.json"}
            keep.update(f"tools/{name}" for name in names)
            skip = {
                ".local.py",
                "cpp/cpython-314/temporary.cpp",
                "cpp/extension.so",
                "cpp/build_manifest.json",
                "cpp/_imppy_limit_exec",
                "private.json",
            }
            for name in keep | skip:
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            (source / "link.py").symlink_to(source / "private.json")
            destination = Path(folder) / "result"
            destination.mkdir()
            cfg = replace(
                cfg,
                output=replace(cfg.output, archive_sources=True),
                provenance=replace(cfg.provenance, src_dir=str(source)),
            )
            manifest: dict[str, Any] = {}
            archive_inputs(cfg, destination, manifest)
            archive = destination / "imppy"
            files = {
                p.relative_to(archive).as_posix(): p.read_text()
                for p in archive.rglob("*")
                if p.is_file()
            }
            self.assertEqual(files, {name: name for name in keep})
            self.assertIn("imppy/", manifest["archived_sources"])
            self.assertFalse(
                [entry for entry in manifest["archived_sources"] if entry.startswith("tools/")]
            )
            self.assertEqual(json.loads((destination / "run_setup.json").read_text()), manifest)

    def test_cell_activity_array_conversion(self) -> None:
        """Check copies, conversions and views obey the NumPy contract."""
        from imppy.fem.cells import CellActivity
        from imppy.fem.fields import ArrayField

        activity_values = np.array([1.0, 0.5, 0.0])
        activity = CellActivity(ArrayField(activity_values), None)
        for copy in (None, False):
            view = np.array(activity, dtype=np.float64, copy=copy)
            self.assertTrue(np.shares_memory(view, activity_values))
        for dtype in (np.float64, np.float32):
            independent = np.array(activity, dtype=dtype, copy=True)
            self.assertFalse(np.shares_memory(independent, activity_values))
            np.testing.assert_array_equal(independent, [1.0, 0.5, 0.0])
        converted = np.asarray(activity, dtype=np.float32)
        self.assertEqual(converted.dtype, np.float32)
        self.assertFalse(np.shares_memory(converted, activity_values))
        with self.assertRaises(ValueError):
            np.array(activity, dtype=np.float32, copy=False)

    def test_checkpoint_restores_aliases(self) -> None:
        """Check that restoring accepted values keeps object aliases."""
        from imppy.fem.checkpoint import StateCheckpoint
        from imppy.fem.fields import ArrayVector

        @dataclass(frozen=True)
        class Record:
            vector: object
            data: dict
            sequence: list
            grid_hash: dict
            authority: object
            optional: dict[str, int] | None = None

        vector = ArrayVector(np.array([2.0, 3.0]))
        record = Record(vector, {"value": [5.0]}, [7.0], {11: 13}, object())
        dictionary, sequence = record.data, record.sequence
        node = SimpleNamespace(
            regrowth={"gain": [17.0]}, acceleration=ArrayVector(np.array([19.0, 23.0]))
        )
        mirror = np.array([29.0, 31.0])
        order = []

        class Owner:
            def __init__(self, name: str) -> None:
                self.name = name
                self.value = [37.0]

            def snapshot(self) -> list[float]:
                return self.value.copy()

            def restore(self, image: list[float]) -> None:
                order.append(self.name)
                self.value[:] = image

        first, second = Owner("first"), Owner("second")
        image = StateCheckpoint()
        image.owner(first)
        image.owner(second)
        image.record(record, omit=("authority",))
        image.attributes(node, "regrowth", deep=("regrowth",), recopy=("regrowth",))
        image.attribute_buffer(node, "acceleration")
        image.array(mirror)
        first.value[:] = [-1.0]
        second.value[:] = [-2.0]
        vector.NumPy()[:] = -3.0
        record.data["value"][0] = -5.0
        record.sequence[:] = [-7.0]
        trial_data, trial_sequence = {"trial": 1}, [2.0]
        object.__setattr__(record, "data", trial_data)
        object.__setattr__(record, "sequence", trial_sequence)
        object.__setattr__(record, "optional", {"temporary": 3})
        record.grid_hash[11] = -13
        node.regrowth["gain"][0] = -17.0
        node.acceleration = ArrayVector(np.zeros(2))
        mirror[:] = -29.0
        image.restore()
        self.assertEqual(order, ["first", "second"])
        self.assertEqual(first.value, [37.0])
        self.assertEqual(second.value, [37.0])
        self.assertIs(record.vector, vector)
        self.assertIs(record.data, dictionary)
        self.assertIs(record.sequence, sequence)
        self.assertIsNone(record.optional)
        self.assertEqual(trial_data, {"trial": 1})
        self.assertEqual(trial_sequence, [2.0])
        np.testing.assert_array_equal(vector.NumPy(), [2.0, 3.0])
        self.assertEqual(record.data, {"value": [5.0]})
        self.assertEqual(record.sequence, [7.0])
        self.assertEqual(record.grid_hash, {11: 13})
        self.assertEqual(node.regrowth, {"gain": [17.0]})
        np.testing.assert_array_equal(node.acceleration.NumPy(), [19.0, 23.0])
        np.testing.assert_array_equal(mirror, [29.0, 31.0])
        record.data["value"].clear()
        record.sequence.clear()
        image.restore()
        self.assertEqual(dictionary, {"value": [5.0]})
        self.assertEqual(sequence, [7.0])

    def test_coarse_projection_forwarding(self) -> None:
        """Check forwarding of the requested workspace and reuse."""
        from imppy.mpi.execution import CoarseProjectionService

        for persistent in (False, True):
            calls = []

            def operation(*args: Any, **kwargs: Any) -> str:
                calls.append((args, kwargs))
                return "value"

            service = CoarseProjectionService(
                operation, operation, operation, workspace_bytes=4096, persistent=persistent
            )
            self.assertEqual(service(1, 2), "value")
            self.assertEqual(service.with_dual(3, 4), "value")
            self.assertEqual(service.batch((5, 6)), "value")  # type: ignore[misc]
            options = {"workspace_bytes": 4096}
            if persistent:
                options["persistent"] = True
            self.assertEqual(calls, [((1, 2), options), ((3, 4), options), (((5, 6),), options)])

    def test_completion_lending_window(self) -> None:
        """Count a completion window only after its operation succeeds."""
        from collections import Counter

        from imppy.mpi.distributed import COMMUNICATION
        from imppy.mpi.execution import CompletionLendingWindow

        comm = MPI.COMM_SELF
        calls: list[int] = []
        with patch.object(COMMUNICATION, "mpi", Counter()):
            window = CompletionLendingWindow.bind(calls.append, comm)
            window()
            self.assertEqual(calls, [comm.py2f()])
            self.assertEqual(COMMUNICATION.mpi["Ibarrier"], 1)

            def failed(handle: int) -> NoReturn:
                raise RuntimeError("window failed")

            window = CompletionLendingWindow.bind(failed, comm)
            with self.assertRaisesRegex(RuntimeError, "window failed"):
                window()
            self.assertEqual(COMMUNICATION.mpi["Ibarrier"], 1)

    def test_duplicate_input_paths(self) -> None:
        """Check JSON path spellings cannot hide a repeated setting."""
        from imppy.config import ConfigInput

        with TemporaryDirectory() as folder, patch.dict("os.environ", clear=True):
            path = Path(folder) / "input.json"
            for first, second in (("gn", "jaumann"), ("jaumann", "gn"), ("gn", "gn")):
                nested = ("model", {"stress_rate": first})
                dotted = ("model.stress_rate", second)
                for entries in ((nested, dotted), (dotted, nested)):
                    path.write_text(json.dumps(dict(entries)))
                    with self.assertRaisesRegex(
                        ValueError, r"duplicate configuration parameter model\.stress_rate"
                    ):
                        ConfigInput.load(path)
            for document in (
                {"model": {"thermal": {"enable": False}}, "model.thermal.enable": False},
                {"model": {"thermal": {"enable": False}, "thermal.enable": False}},
            ):
                path.write_text(json.dumps(document))
                with self.assertRaisesRegex(
                    ValueError, r"duplicate configuration parameter model\.thermal\.enable"
                ):
                    ConfigInput.load(path)

    def test_geometry_input_bounds(self) -> None:
        """Check finite authored factors yield usable mesh quantities."""
        from copy import deepcopy

        from imppy.config import ConfigInput, build_config

        with patch.dict("os.environ", clear=True):
            defaults = ConfigInput.load()

            def resolve(section: str, values: dict[str, Any]) -> Any:
                raw = deepcopy(defaults.raw)
                raw[section].update(values)
                explicit = frozenset((section, key) for key in values)
                return build_config(inputs=ConfigInput(raw, explicit))

            def zone(x: float, radius: float, size: float) -> dict[str, Any]:
                return dict(refinement_zones=[dict(x=x, y=0.0, r_factor=radius, h_factor=size)])

            outside = dict(zone(0.0, 1e-210, 1e-220), impact_x0=1e-200)
            for section, values, message in (
                ("geometry", dict(h_outer_plate_factor=5e-324), "finite positive"),
                ("geometry", dict(h_divisor=5e-324), "finite positive"),
                ("geometry", zone(0.0, 1e-320, 5e-324), "finite positive"),
                ("geometry", dict(bullets_zones=[dict(x=10**400, y=0.0)]), "finite numeric"),
                ("geometry", zone(10**400, 2.5, 0.2), "finite numeric"),
                ("assembly", dict(centers=[[10**400, 0.0]]), "finite numeric"),
                ("geometry", outside, "outside every refinement zone"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    resolve(section, values)
            cfg = resolve("geometry", zone(0.0, 1e308, 0.2))
            self.assertTrue(math.isfinite(cfg.mesh.refinement_zones[0][2]))

    def test_material_catalogue_validation(self) -> None:
        """Check an edited catalogue cannot silently overwrite a value."""
        from imppy.config import _load_material_catalogue

        with TemporaryDirectory() as folder:
            path = Path(folder) / "materials.json"
            valid = {"plates": {}, "bullets": {}, "_README": "catalogue metadata"}
            path.write_text(json.dumps(valid))
            self.assertEqual(_load_material_catalogue(path), valid)  # type: ignore[arg-type]
            for document in (
                '{"plates":{},"plates":{},"bullets":{}}',
                '{"plates":{"steel":{},"steel":{}},"bullets":{}}',
                '{"plates":{"steel":{"E":1,"E":2}},"bullets":{}}',
                '{"plates":{"steel":{"jc_strength":{"A":1,"A":2}}},"bullets":{}}',
            ):
                path.write_text(document)
                with self.assertRaisesRegex(ValueError, "duplicate JSON object key") as caught:
                    _load_material_catalogue(path)  # type: ignore[arg-type]
                self.assertIn(str(path), str(caught.exception))
            for document in (None, [], {"plates": None}, {"bullets": []}):  # type: ignore[assignment]
                path.write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "must (hold|be) a JSON object") as caught:
                    _load_material_catalogue(path)  # type: ignore[arg-type]
                self.assertIn(str(path), str(caught.exception))

    def test_closed_output_contracts(self) -> None:
        """Check closed reports refuse before sampling, MPI, buffering."""
        from imppy.reporting.monitoring import SimulationMonitor

        class NoAccess:
            def __getattribute__(self, name: str) -> NoReturn:
                raise AssertionError("closed output accessed its solver or communicator")

        def fail() -> None:
            if COMM.rank == COMM.size - 1:
                raise OSError("deliberate close failure")

        for channels, failed_close in product((False, True), repeat=2):
            with output_directory() as folder:
                solver = _output_solver()
                solver.step, solver.time, solver.finished = 0, 0.0, False
                solver.observation.side_effect = lambda: {"step": 0, "time": 0.0}
                cfg = configuration(output=dict(timestep_channels=channels))
                monitor = create_autospec(SimulationMonitor, instance=True, spec_set=True)
                if failed_close:
                    monitor.close.side_effect = lambda: collective_io(
                        COMM, "test monitor close", fail
                    )
                else:
                    monitor.close.return_value = None
                reports = RunOutput(cfg, solver, folder, monitor=monitor)
                reports.step()
                reports.observe()
                solver.terminal_failure = {"error": "test terminal state"}
                with patch(
                    "imppy.output.collective_io",
                    side_effect=AssertionError("terminal sample entered MPI"),
                ):
                    for action in (reports.step, reports.observe):
                        with self.assertRaisesRegex(RuntimeError, "live state is unavailable"):
                            action()
                solver.terminal_failure = None
                if failed_close:
                    with self.assertRaisesRegex(RuntimeError, "deliberate close failure"):
                        reports.close()
                else:
                    reports.close()
                self.assertTrue(reports.closed)
                if COMM.rank == 0:
                    if reports.history is None:
                        self.fail("history stream was never opened")
                    self.assertTrue(reports.history.closed)
                    if channels:
                        if reports.channels is None:
                            self.fail("timestep stream was never opened")
                        self.assertTrue(reports.channels.closed)
                        self.assertEqual(
                            len((folder / "timestep_terms.jsonl").read_text().splitlines()), 1
                        )
                before = solver.observation.call_count, tuple(reports.channel_buffer)
                with (
                    patch.object(reports, "solver", NoAccess()),
                    patch.object(reports, "comm", NoAccess()),
                ):
                    for action in (reports.step, reports.observe):
                        with self.assertRaisesRegex(RuntimeError, "run output is closed"):
                            action()
                    reports.close()
                self.assertEqual(
                    (solver.observation.call_count, tuple(reports.channel_buffer)), before
                )

    def test_output_cleanup_failures(self) -> None:
        """Keep the original write error and both stream close errors."""
        solver = _output_solver()
        cfg = configuration(output=dict(timestep_channels=True))
        with output_directory() as folder:
            # The second open fails. All ranks retain that error even
            # when closing the first stream fails too.
            partial_history = Mock()
            partial_history.close.side_effect = OSError("history cleanup failed")
            with (
                patch.object(
                    Path, "open", side_effect=[partial_history, OSError("channel open failed")]
                ),
                self.assertRaisesRegex(RuntimeError, "channel open failed") as caught,
            ):
                RunOutput(cfg, solver, folder)
            self.assertIn("history cleanup failed", str(caught.exception.__notes__))
            self.assertEqual(partial_history.close.call_count, int(COMM.rank == 0))

            reports = RunOutput(cfg, solver, folder)
            with (
                patch.object(solver, "last_channels", None),
                self.assertRaisesRegex(RuntimeError, "consumed selection channels"),
            ):
                reports.step()
            self.assertFalse(reports.channel_buffer)
            reports.step()
            if COMM.rank == 0:
                with (
                    patch.object(reports, "channels", None),
                    self.assertRaisesRegex(RuntimeError, "open channel stream"),
                ):
                    reports._flush_channels()
                self.assertEqual(len(reports.channel_buffer), 1)
            for stream in (reports.history, reports.channels):
                if stream is not None:
                    stream.close()
            history, channels = Mock(), Mock()
            channels.write.side_effect = OSError("channel write failed")
            history.close.side_effect = OSError("history close failed")
            channels.close.side_effect = OSError("channel close failed")
            with (
                patch.object(reports, "history", history),
                patch.object(reports, "channels", channels),
            ):
                with self.assertRaises(RuntimeError) as caught:
                    reports.close()
                reports.close()
            message = str(caught.exception)
            self.assertIn("channel write failed", message.splitlines()[0])
            self.assertIn("history close failed", message)
            self.assertIn("channel close failed", message)
            self.assertEqual(history.close.call_count, int(COMM.rank == 0))
            self.assertEqual(channels.close.call_count, int(COMM.rank == 0))

    def test_output_name_validation(self) -> None:
        """Check topology before opening and names before writing."""
        import h5py

        from imppy.geometry.mesh import CellTable, GlobalMeshData
        from imppy.output import VTKHDFOutput

        reference = GlobalMeshData(
            coordinates=np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            ),
            node_tags=np.arange(1, 5),
            cell_blocks=(
                CellTable(
                    cell_type="tetrahedron",
                    global_cell_ids=np.array([0]),
                    cells=np.array([[0, 1, 2, 3]]),
                    cell_tags=np.array([1]),
                    material_tags=np.array([1]),
                ),
            ),
            boundary_blocks=(),
            physical_groups={},
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fields.vtkhdf"
            block = reference.cell_blocks[0]
            for invalid in (
                replace(block, global_cell_ids=np.array([-1])),
                replace(block, cells=np.array([[0, 1, 1, 3]])),
                replace(block, cells=np.array([[0, 1, 2, 4]])),
            ):
                with self.assertRaises(ValueError):
                    VTKHDFOutput(path, replace(reference, cell_blocks=(invalid,)))
                self.assertFalse(path.exists())
            # "\u03c3" is the Greek sigma: a deliberately non-ASCII field
            # name.
            writer = VTKHDFOutput(
                path, reference, gzip=0, point_aliases={"\u03c3_alias": "\u03c3".encode()}
            )
            for name in ("bad\0name", ".", "\ud800", "bad/name", ""):
                with self.assertRaisesRegex(ValueError, "fields require"):
                    writer.append(
                        0.0,
                        point_fields={
                            name: np.arange(4, dtype=np.float64),
                            "\u03c3": np.arange(4, dtype=np.float64),
                        },
                        cell_fields={},
                    )
                self.assertFalse(writer.failed)
                self.assertEqual(writer.times, [])
            fields = {name: np.arange(4, dtype=np.float64) for name in ("\u03c3", ".stress", "..")}
            writer.append(0.0, point_fields=fields, cell_fields={})
            for time, data, message in (
                (np.nan, fields, "finite"),
                (0.0, fields, "increase"),
                (1.0, {}, "schema"),
                (1.0, {**fields, ".stress": np.full(4, np.inf)}, "finite"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    writer.append(time, point_fields=data, cell_fields={})
                self.assertEqual(writer.times, [0.0])
            writer.append(0.0, point_fields=fields, cell_fields={}, replace_last=True)
            writer.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                writer.append(1.0, point_fields=fields, cell_fields={})
            with h5py.File(path) as handle:
                self.assertEqual(set(handle["VTKHDF/PointData"]), {*fields, "\u03c3_alias"})
                self.assertEqual(handle["VTKHDF/Steps"].attrs["NSteps"], 1)
                self.assertEqual(
                    handle["VTKHDF/PointData/\u03c3_alias"].id, handle["VTKHDF/PointData/\u03c3"].id
                )
            invalid_aliases: tuple[dict[str, bytes | str], ...] = (
                {"alias\0lost": "\u03c3"},
                {"alias": "\u03c3\0lost"},
                {"alias": b"\xff"},
                {"alias": "\u03c3\0lost".encode()},
            )
            for index, aliases in enumerate(invalid_aliases):
                writer = VTKHDFOutput(
                    Path(folder) / f"alias-{index}.vtkhdf", reference, point_aliases=aliases
                )
                with self.assertRaisesRegex(ValueError, "point-field alias"):
                    writer.append(0.0, point_fields=fields, cell_fields={})
                self.assertTrue(writer.failed)
                writer.close()

    def test_cli_stdout_cleanup(self) -> None:
        """Check that cleanup preserves the caller's first error."""
        import ctypes

        from imppy import driver

        for explicit in (False, True):
            with self.subTest(explicit_stdout_restore=explicit):
                actions = []

                class NativeFlush:
                    def __call__(self, pointer: Any) -> int:
                        actions.append("native_flush")
                        return int(actions.count("native_flush") > 1)

                class Pointer:
                    @classmethod
                    def in_dll(cls, library: Any, name: str) -> object:
                        return object()

                sink = SimpleNamespace(
                    flush=lambda: actions.append("sink_flush"),
                    close=lambda: actions.append("sink_close"),
                    fileno=lambda: 456,
                )
                previous = SimpleNamespace(flush=lambda: actions.append("previous_flush"))
                stream_state = SimpleNamespace(stdout=previous, platform="linux")
                comm = create_autospec(MPI.Intracomm, instance=True, spec_set=True)
                comm.size, comm.rank = 2, 1
                comm.allgather.side_effect = lambda error: [None, error]
                native = SimpleNamespace(fflush=NativeFlush())
                with (
                    patch.object(driver, "sys", stream_state),
                    patch.object(driver, "open", return_value=sink, create=True),
                    patch.object(ctypes, "CDLL", return_value=native),
                    patch.object(ctypes, "c_void_p", Pointer),
                    patch.object(driver.os, "dup", return_value=123),
                    patch.object(
                        driver.os, "dup2", side_effect=lambda a, b: actions.append("dup2")
                    ),
                    patch.object(
                        driver.os,
                        "close",
                        side_effect=lambda fd: actions.append("descriptor_close"),
                    ),
                ):
                    if explicit:
                        with driver._root_stdout(comm) as restore:
                            with self.assertRaisesRegex(OSError, "native stdout restoration"):
                                restore()
                            # A failed first attempt still owns/closes each
                            # descriptor once.
                            restore()
                    else:
                        first = RuntimeError("original solver failure")
                        with self.assertRaises(RuntimeError) as caught:
                            with driver._root_stdout(comm):
                                raise first
                        self.assertIs(caught.exception, first)
                        self.assertIn("CLI stdout restoration failed", first.__notes__[0])
                    self.assertIs(stream_state.stdout, previous)
                    self.assertEqual(actions.count("native_flush"), 2)
                    self.assertEqual(actions.count("dup2"), 2)
                    self.assertEqual(actions[-2:], ["descriptor_close", "sink_close"])

    def test_cli_diagnostics_publication(self) -> None:
        """Check a worker's detached-record error reaches every rank."""
        from imppy.constitutive.energy import EnergyTransfers
        from imppy.contact.accounting import ContactAccounting
        from imppy.driver import _record_numerical_diagnostics
        from imppy.reporting.output import projectile_fold_rule, removal_account
        from imppy.solver import ExplicitSolver

        cfg = configuration()
        ns = SimpleNamespace
        erosion = dict.fromkeys(
            (
                "removed_mass_damage",
                "removed_mass_collapse",
                "removed_mass_geometric",
                "n_deleted_collapse",
                "n_deleted_collapse_bullet",
                "n_deleted_geometric",
                "n_deleted_geometric_bullet",
                "n_bullet_fold_eroded",
                "n_bullet_fold_declared",
                "n_bullet_fold_unproved",
                "n_bullet_certificate_unresolved",
            ),
            0,
        )
        solver: ExplicitSolver = create_autospec(
            ExplicitSolver,
            instance=True,
            terminal_failure=None,
            initial_energy=1.0,
            mesh=ns(batches=[]),
            velocity=ns(vec=ns(NumPy=lambda: np.zeros(3))),
            momentum=ns(finalize=lambda *a, **k: dict(checked=True, passed=True)),
            transactions=ns(state=ns(erosion=erosion)),
            stability=ns(state=ns(stats={})),
            distortion=ns(dc=ns(stats={}, n_floor=[0]), corner_force=None),
            material=ns(
                runtime=ns(
                    energy_transfers=EnergyTransfers(), trial=ns(damage_stats={"n_deleted": 0})
                )
            ),
            contact=ns(runtime=ns(accounting=ContactAccounting(), state=ns(damp_stats={}))),
            rigid_constraint_state=ns(kin={}, pose={}, dissipation=0.0),
        )
        for failing in (False, True):
            status: dict[str, Any] = dict(state_available=True, removal_rules={})

            def decode(*args: Any, **kwargs: Any) -> Any:
                if failing and COMM.rank == COMM.size - 1:
                    raise ValueError("injected terminal evidence conversion failure")
                return removal_account(*args, **kwargs)

            error = None
            with patch("imppy.reporting.output.removal_account", side_effect=decode):
                try:
                    _record_numerical_diagnostics(
                        cfg, solver, status, (1e-9, 1, 1e-9), COMM, projectile_fold_rule
                    )
                except Exception as exc:
                    error = str(exc)
            # Join before asserting, so missing agreement fails cleanly
            # rather than letting successful ranks leave while a worker
            # still tests.
            errors = COMM.allgather(error)
            if failing:
                self._check(
                    all(
                        message is not None and "injected terminal evidence" in message
                        for message in errors
                    ),
                    "a worker evidence error was not agreed",
                )
            else:
                self._check(all(message is None for message in errors), str(errors))
                self.assertEqual(status["removal"]["damage"]["cells"], 0)

    def _contact_assessment_inputs(self) -> tuple[Any, dict[str, Any]]:
        """Return fresh contact accounts for terminal-assessment checks."""
        from imppy.contact.accounting import ContactAccounting
        from imppy.reporting.output import contact_consistency_report

        evidence: dict[str, Any] = {
            name: {}
            for name in (
                "operator",
                "dc",
                "corner_force",
                "energy_transfers",
                "contact_geometry",
                "contact_quality",
                "contact_damping",
                "kin",
                "rigid",
                "erosion",
            )
        }
        evidence["contact_integrity"] = contact_consistency_report(ContactAccounting())
        return configuration(), evidence

    def test_progress_hourglass_work(self) -> None:
        """Only finite work ratios contribute to the sampled maximum."""
        from imppy.driver import _CliProgress

        progress = _CliProgress(0.0, 1.0, hourglass="viscous")
        shares = {"algorithmic": {"hourglass": -2.0}}
        with redirect_stdout(io.StringIO()) as console:
            for step, (internal, ratio) in enumerate(
                ((0.0, None), (-8.0, 0.25), (16.0, 0.125), (1e-310, None))
            ):
                progress.sample(
                    dict(step=step, time=step / 4, shares=shares, internal_work=internal)
                )
                record = progress.quality["hourglass"]
                self.assertEqual(record["signed_work"], -2.0)
                self.assertEqual(record["abs_work_ratio"], ratio)
            self.assertEqual(record["max_sampled_abs_work_ratio"], 0.25)
            self.assertEqual(console.getvalue().count("(advisory)"), 2)

            material = _CliProgress(0.0, 1.0, hourglass="material")
            material.sample(dict(step=0, time=0.0))
            self.assertNotIn("abs_work_ratio", material.quality["hourglass"])
            self.assertIn("internal-work enhancement", console.getvalue())

    def test_progress_contact_quality(self) -> None:
        # Repeated samples must retain the peak penetration ratio and its
        # sampling time, but print the warning only once.
        from imppy.driver import _CliProgress

        progress = _CliProgress(0.0, 1.0, clock=lambda: 0.0)
        progress.h_contact = 0.002
        row = dict(step=1, time=0.25, max_penetration=0.003, contact_sample_time=0.2)
        with redirect_stdout(io.StringIO()) as console:
            progress.sample(row)
            progress.sample(dict(row, step=2, time=0.5))
        self.assertEqual(console.getvalue().count("[quality]"), 1)
        self.assertIn("p/h=1.5", console.getvalue())
        self.assertEqual(progress.quality["contact"]["max_sampled_penetration_ratio"], 1.5)
        self.assertEqual(progress.quality["contact"]["contact_sample_time"], 0.2)

    @unittest.skipUnless(COMM.size > 1, "distributed check; run check-features-mpi")
    def test_communicator_kernel_isolation(self) -> None:
        from imppy.contact.kernels import python_kernels
        from imppy.mpi.distributed import select_rank_local_kernels

        class InvalidThreadCount(int):
            def __int__(self) -> int:
                raise ValueError("unreadable kernel thread count")

        # A failed fingerprint on one rank must let every peer retry.
        cfg = configuration()
        if COMM.rank == COMM.size - 1:
            cfg = replace(cfg, output=replace(cfg.output, threads=InvalidThreadCount(1)))
        with self.assertRaisesRegex(RuntimeError, "unreadable kernel thread count"):
            select_rank_local_kernels(cfg, python_kernels, "functional check", comm=COMM)

        with self.assertRaisesRegex(RuntimeError, "fingerprints differ"):
            select_rank_local_kernels(
                configuration(),
                lambda: replace(python_kernels(), source_sha256=str(COMM.rank)),
                "functional check",
                comm=COMM,
            )
        group = COMM.Split(int(COMM.rank == COMM.size - 1), -COMM.rank)
        try:
            label = "group-" + str(int(COMM.rank == COMM.size - 1))
            if not isinstance(group, MPI.Intracomm):
                self.fail("splitting COMM_WORLD must return an intracommunicator")
            bundle = select_rank_local_kernels(
                configuration(),
                lambda: replace(python_kernels(), name=label, source_sha256=label),
                "functional check",
                comm=group,
            )
            self.assertEqual(bundle.name, label)
        finally:
            group.Free()

    def test_owned_vector_norm(self) -> None:
        """Count shared nodes once without changing the input vector."""
        from imppy.fem.fields import ArrayVector
        from imppy.mpi.distributed import (
            barrier_timed,
            mark_cumulated,
            publish_owned,
            status_of,
            vector_norm,
        )
        from imppy.mpi.parallel import PhysicalVector

        with mesh_fixture(mixed=True) as mesh:
            values = mesh.owned_mask.astype(np.float64)
            vector = PhysicalVector(values.copy(), mesh, components=1)
            expected = math.sqrt(mesh.global_vertices)
            self.assertGreaterEqual(barrier_timed(COMM), 0.0)
            if COMM.size > 1:
                for entry, mask, reason in (
                    (ArrayVector(values), None, "physical vector"),
                    (vector, np.ones(vector.size + 1, dtype=bool), "ownership flag"),
                ):
                    with self.assertRaisesRegex(RuntimeError, reason):
                        vector_norm(
                            COMM,
                            entry if COMM.rank == 0 else vector,
                            mask if COMM.rank == 0 else None,
                        )
                if COMM.rank == COMM.size - 1:
                    vector.SetParallelStatus("DISTRIBUTED")
                with self.assertRaisesRegex(ValueError, "assembly status"):
                    vector_norm(COMM, vector, mesh.owned_mask)
                vector.SetParallelStatus("DISTRIBUTED")
            status = vector.GetParallelStatus()
            self._close(vector_norm(COMM, vector, None), expected)
            self._check(vector.GetParallelStatus() == status, "norm changed assembly status")
            self._close(vector.NumPy(), values, rtol=0.0, atol=0.0)
            self.assertIs(publish_owned(vector), vector)
            self._close(vector.NumPy(), np.ones_like(values))
            self.assertIs(mark_cumulated(vector), vector)
            self.assertEqual(status_of(vector), "CUMULATED" if COMM.size > 1 else "NOT_PARALLEL")
            self._close(vector_norm(COMM, vector, mesh.owned_mask), expected)

    @unittest.skipUnless(COMM.size > 1, "distributed check; run check-features-mpi")
    def test_mixed_reduction_keeps_nan(self) -> None:
        # A NaN in a MAX lane survives wherever the reduction places its
        # rank; the verdict is reduced so that every rank continues alike.
        from imppy.mpi.distributed import MixedReduction, reduce_mixed

        with self.assertRaisesRegex(ValueError, "widths"):
            MixedReduction(COMM, 1, -1)
        with self.assertRaisesRegex(ValueError, "backend"):
            MixedReduction(COMM, 1, 1, backend="unknown")
        kept = []
        for owner in range(COMM.size):
            plan = MixedReduction(COMM, 1, 1)
            plan.sums[:] = 0.0
            plan.maxima[:] = float("nan") if COMM.rank == owner else 1.0
            kept.append(math.isnan(reduce_mixed(plan)[1][0]))
        self.assertEqual(COMM.allreduce(int(all(kept)), op=MPI.MIN), 1)

    def test_source_archive_destination(self) -> None:
        # Source archiving must refuse physical or symlinked descendants
        # before writing anything, while a disabled source copy stays
        # inert.
        from imppy.config_layout import validate_output_destination
        from imppy.output import archive_inputs

        with TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.mkdir()
            nested = source / "results"
            nested.mkdir()
            cfg = configuration()
            archived = replace(
                cfg,
                output=replace(cfg.output, archive_sources=True),
                provenance=replace(cfg.provenance, src_dir=str(source)),
            )
            with patch("imppy.output.shutil.copytree") as copy:
                with self.assertRaisesRegex(ValueError, "outside the library source tree"):
                    archive_inputs(archived, nested, {}, driver=__file__)
                copy.assert_not_called()
            self.assertFalse(list(nested.iterdir()))
            link = Path(folder) / "linked"
            link.symlink_to(source, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "outside the library source tree"):
                validate_output_destination(archived, link / "results")
            disabled = replace(archived, output=replace(archived.output, archive_sources=False))
            self.assertEqual(validate_output_destination(disabled, nested), nested.resolve())

    def test_authored_keys_and_environment(self) -> None:
        from imppy.config import ConfigInput, build_config
        from imppy.config_layout import public_schema

        # Errors quote the actual authored key; resolved-owner translation
        # must not relabel a valid public key as the unknown input.
        with TemporaryDirectory() as folder, patch.dict("os.environ", clear=True):
            path = Path(folder) / "input.json"
            for section, key, public in (
                ("limits", "enable_damage", "model.damage.enable"),
                ("scenario", "taylor", "benchmark.case"),
                ("geometry", "bullets_zones", "geometry.impact.bullets"),
            ):
                path.write_text(json.dumps({section: {key: False}}))
                for load in (ConfigInput.load, build_config):
                    with self.assertRaises(KeyError) as refused:
                        load(path)
                    self.assertIn(
                        "parameter '" + section + "." + key + "'", refused.exception.args[0]
                    )
                    self.assertIn("use '" + public + "'", refused.exception.args[0])
            path.write_text(json.dumps({"output": {"vtk": False}}))
            with self.assertRaisesRegex(TypeError, r"^output\.vtk must be an object$"):
                ConfigInput.load(path)
            path.write_text(json.dumps({"contact": {"search": {"face_hysteresis": 0.0}}}))
            with self.assertRaisesRegex(KeyError, "contact.search.face_hysteresis"):
                ConfigInput.load(path)
            for value in ("bullet_r", "rigid_bullet", "limits.enable_damage"):
                path.write_text(json.dumps({"materials": {"plate": value}}))
                with self.assertRaises(ValueError) as refused:  # type: ignore[assignment]
                    build_config(path)
                self.assertIn(repr(value), str(refused.exception))
            path.write_text("{}")
            unavailable = public_schema()["unsupported_environment"]
            self.assertEqual(len(unavailable), 8)
            for variable in unavailable:
                for value in ("0", "1"):
                    with patch.dict("os.environ", {variable: value}):
                        with self.assertRaisesRegex(ValueError, variable + " is unavailable"):
                            ConfigInput.load(path)
            # A misspelled override is refused with the nearest name;
            # runtime variables read outside the input pair are admitted.
            with patch.dict("os.environ", {"IMPY_TEDN": "1e-7"}):
                with self.assertRaisesRegex(
                    ValueError, r"IMPY_TEDN is not a recognized .*did you mean IMPY_TEND\?"
                ):
                    ConfigInput.load(path)
            for variable in ("IMPY_", "IMPY_QQQQ", "IMPY_FOO", "IMPY_QQQQQQQQQQQQ"):
                with patch.dict("os.environ", {variable: "1"}):
                    with self.assertRaises(ValueError) as refused:  # type: ignore[assignment]
                        ConfigInput.load(path)
                    self.assertIn(
                        variable + " is not a recognized IMPY_* variable. Unset it",
                        str(refused.exception),
                    )
                    self.assertNotIn("did you mean", str(refused.exception))
            for value in ("bogus", "auto", "inherit"):
                with patch.dict("os.environ", {"OMP_WAIT_POLICY": value}):
                    with self.assertRaises(ValueError) as refused:  # type: ignore[assignment]
                        ConfigInput.load(path)
                    self.assertEqual(
                        str(refused.exception),
                        f"OMP_WAIT_POLICY must be ACTIVE or PASSIVE; got {value!r}",
                    )
            for value in ("ACTIVE", "PASSIVE"):
                with patch.dict("os.environ", {"OMP_WAIT_POLICY": value}):
                    self.assertEqual(ConfigInput.load(path).parallel.omp_wait_policy, value.lower())
            from imppy.config_layout import RUNTIME_ENVIRONMENT

            for variable in RUNTIME_ENVIRONMENT:
                with patch.dict("os.environ", {variable: "0"}):
                    ConfigInput.load(path)

    def test_solver_communicator_contract(self) -> None:
        # Library callers and the CLI share the same communicator contract.
        from imppy.solver import check_capabilities

        cfg = configuration()
        mpi_cfg = replace(cfg, parallel=replace(cfg.parallel, use_mpi=True))
        for ranks in (1, 2):
            with self.assertRaisesRegex(ValueError, "at least three MPI ranks"):
                check_capabilities(mpi_cfg, ranks=ranks)
        serial_cfg = replace(cfg, parallel=replace(cfg.parallel, use_mpi=False))
        with self.assertRaisesRegex(ValueError, "MPI launch requires"):
            check_capabilities(serial_cfg, ranks=3)

    def test_scope_and_measured_failures(self) -> None:
        from imppy.reporting.output import complete_cli_assessment, model_scope, numerical_reasons

        cfg, data = self._contact_assessment_inputs()
        for law, reason in (
            ("hypo", "HYPO_PRESSURE_CLAMP_ENGAGED"),
            ("hyper", "HYPER_PRESSURE_FLOOR_ENGAGED"),
        ):
            coupling = configuration(
                model=dict(constitutive_model=law), thermal=dict(enable=True, dilatation=True)
            )
            scope = model_scope(coupling)
            self.assertIn("FIRST_ORDER_SPLIT_THERMOMECHANICAL_COUPLING", scope)
            self.assertEqual("HYPOELASTIC_DEVIATOR_ENERGY_APPROXIMATE" in scope, law == "hypo")
            self.assertEqual(
                numerical_reasons(
                    coupling, dict(data, energy_transfers=dict(pclamp_steps=1)), initial_energy=1.0
                ),
                [reason],
            )

        measured = dict(data, rigid=dict(ke_gain=1.0, dissipation=1.0))
        self.assertEqual(numerical_reasons(cfg, measured, initial_energy=1.0), [])
        rigid = replace(cfg, scenario=replace(cfg.scenario, rigid_bullet=True))
        self.assertEqual(
            numerical_reasons(rigid, measured, initial_energy=1.0),
            ["RIGID_PROJECTION_DISSIPATION_EXCEEDED", "RIGID_PROJECTION_KE_INJECTION"],
        )
        for checked in (False, True):
            done = complete_cli_assessment(
                cfg, dict(status="COMPLETED", momentum=dict(checked=checked, passed=False))
            )
            self.assertEqual(
                done["stability_reasons"], ["MOMENTUM_BALANCE_EXCEEDED"] if checked else []
            )
            self.assertEqual(
                done["status"], "COMPLETED_CHECKS_NOT_PASSED" if checked else "COMPLETED"
            )

    def test_contact_integrity_and_nonfinite_history(self) -> None:
        cfg, evidence = self._contact_assessment_inputs()
        from imppy.contact.accounting import ContactAccounting
        from imppy.reporting.output import contact_consistency_report, numerical_reasons

        self.assertEqual(numerical_reasons(cfg, evidence, initial_energy=1.0), [])
        for field, reason in (
            ("phantom_energy", "CONTACT_INACTIVE_PAIR_STORED_ENERGY"),
            ("forward_rejected_engaged", "CONTACT_REJECTED_PAIR_ENGAGED"),
            ("reverse_rejected_engaged", "CONTACT_REJECTED_PAIR_ENGAGED"),
            ("hybrid_contradictions", "CONTACT_HYBRID_BOUND_VIOLATION"),
            ("forward_deep_skips", "CONTACT_DEEP_CANDIDATE_UNRESOLVED"),
        ):
            with self.subTest(contact_assessment=field):
                changed = dict(
                    evidence, contact_integrity=dict(evidence["contact_integrity"], **{field: 1.0})
                )
                self.assertEqual(numerical_reasons(cfg, changed, initial_energy=1.0), [reason])
        changed = dict(
            evidence,
            contact_integrity=dict(evidence["contact_integrity"], phantom_energy=float("nan")),
        )
        self.assertEqual(
            numerical_reasons(cfg, changed, initial_energy=1.0), ["NONFINITE_NUMERICAL_DIAGNOSTIC"]
        )
        # Book through the real owner, then a later finite sample.
        # Nonfinite extrema must survive until the terminal evidence reader
        # sees them.
        for field in ("phantom_E", "offset_max", "pen_max", "overlap_accepted_max"):
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(booked_nonfinite=(field, value)):
                    accounting = ContactAccounting()
                    for step, record in enumerate(({field: value}, {field: 0.0})):
                        accounting._book_evidence(
                            record, step=step, time=step * 1e-9, initial_energy=1.0, h_contact=1.0
                        )
                    changed = dict(
                        evidence,
                        contact_integrity=contact_consistency_report(accounting),
                        contact_quality=accounting.contact_quality_stats,
                    )
                    self.assertIn(
                        "NONFINITE_NUMERICAL_DIAGNOSTIC",
                        numerical_reasons(cfg, changed, initial_energy=1.0),
                    )
        # The producer keeps a NaN birth depth in the per-event maximum it
        # hands that owner.
        from imppy.contact.state import ContactStepAccum, engage_update
        from imppy.contact.work import engage_state_new

        accum = ContactStepAccum()
        engage_update(
            engage_state_new(),
            0,
            float("nan"),
            0,
            1,
            1e-9,
            acc=accum,
            grace_time=0.0,
            swept=0.0,
            crossing=True,
            nodal=lambda: 1.0,
        )
        self.assertTrue(math.isnan(accum.overlap_accepted_max))

    def test_prestepping_sigterm(self) -> None:
        # The pre-stepping SIGTERM handler is one-shot and carries exit
        # code 143.
        import signal

        from imppy.driver import TerminationSignal, _terminate

        previous = signal.getsignal(signal.SIGTERM)
        try:
            with self.assertRaises(TerminationSignal) as stopped:
                _terminate(signal.SIGTERM, None)
            self.assertEqual(
                (stopped.exception.code, str(stopped.exception)), (143, "SIGTERM received")
            )
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
        finally:
            signal.signal(signal.SIGTERM, previous)

    def test_empty_cli_overrides(self) -> None:
        # Empty overrides must not silently select different
        # geometry/supports.
        from contextlib import redirect_stderr

        from imppy.driver import _parse_arguments

        base = [
            "--config",
            "standard.json",
            "--advanced-config",
            "advanced.json",
            "--output",
            "results",
        ]
        for option in ("--mesh", "--fixed-boundary"):
            with self.subTest(option=option), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as rejected:
                    _parse_arguments([*base, option, ""])
                self.assertEqual(rejected.exception.code, 2)
        _, args = _parse_arguments(base)
        self.assertIsNone(args.mesh)
        self.assertIsNone(args.fixed_boundary)

    def test_atomic_status_publication(self) -> None:
        from imppy.driver import _publish_json, _write_run_status

        # A partial temporary write or a failed replacement must keep the
        # previous status readable; success must publish the new record.
        writers = (
            ("run_status.json", _write_run_status),
            (
                "run_setup.json",
                lambda output, record: _publish_json(
                    output / "run_setup.json", json.dumps(record, indent=2, allow_nan=False) + "\n"
                ),
            ),
        )
        for filename, publish in writers:
            with self.subTest(record=filename), TemporaryDirectory() as folder:
                output = Path(folder)
                target = output / filename
                temporary = output / (filename + ".tmp")
                publish(output, dict(status="INITIALIZING"))
                initial = target.read_bytes()
                write_text = Path.write_text

                def partial_write(path: Path, text: str, *args: Any, **kwargs: Any) -> int:
                    if path == temporary:
                        write_text(path, text[:8], *args, **kwargs)
                        raise OSError("injected partial record write")
                    return write_text(path, text, *args, **kwargs)

                for operation, replacement in (
                    ("write_text", partial_write),
                    ("replace", OSError("injected record replacement failure")),
                ):
                    options = (
                        {"side_effect": replacement}
                        if isinstance(replacement, Exception)
                        else {"new": replacement}
                    )
                    with (
                        self.subTest(operation=operation),
                        patch.object(Path, operation, **options),
                    ):
                        with self.assertRaises(OSError):
                            publish(output, dict(status="COMPLETED", time=1e-7))
                    self.assertEqual(target.read_bytes(), initial)
                if filename == "run_setup.json":
                    with self.assertRaises(ValueError):
                        publish(output, dict(time=float("nan")))
                    self.assertEqual(target.read_bytes(), initial)
                else:
                    publish(output, dict(time=float("nan")))
                    self.assertEqual(json.loads(target.read_text()), dict(time="nan"))
                publish(output, dict(status="COMPLETED", time=1e-7))
                self.assertEqual(
                    json.loads(target.read_text()), dict(status="COMPLETED", time=1e-7)
                )
                self.assertFalse(temporary.exists())

    def test_completion_assessments_and_scope(self) -> None:
        cfg = configuration()
        from imppy.reporting.output import complete_cli_assessment

        # Model choices do not suppress measured findings or judge
        # calibration.
        clean = complete_cli_assessment(
            cfg, dict(status="COMPLETED", model_validity=dict(crossed=True))
        )
        self.assertEqual(clean["status"], "COMPLETED")
        self.assertIn("MODEL_VALIDITY_ENVELOPE_EXCEEDED", clean["reporting_flags"])
        self.assertNotIn("physical_validation", clean)
        self.assertNotIn("impact_adequacy", clean)
        self.assertNotIn("prediction_limitations", clean)
        self.assertIn("model_scope", clean)
        self.assertEqual(clean["consistency_limitations"], [])
        reason = "CONTACT_INACTIVE_PAIR_STORED_ENERGY"

        def assess(status: str) -> dict[str, Any]:
            return complete_cli_assessment(cfg, dict(status=status, numerical_reasons=[reason]))

        bad = assess("COMPLETED")
        self.assertEqual(bad["status"], "COMPLETED_CHECKS_NOT_PASSED")
        self.assertIn(reason, bad["stability_reasons"])
        aborted = assess("ABORTED_INTERRUPTED")
        self.assertEqual(aborted["status"], "ABORTED_INTERRUPTED")

    def test_removal_reporting(self) -> None:
        cfg, evidence = self._contact_assessment_inputs()
        from imppy.reporting.output import complete_cli_assessment, model_scope, numerical_reasons

        # Configured numerical removal is model scope and a removal record,
        # not a stability reason; retained unproved or unresolved folds
        # are.
        removed = dict(
            evidence,
            erosion=dict(
                n_deleted_collapse=2,
                n_deleted_collapse_bullet=1,
                n_deleted_geometric=3,
                n_bullet_fold_eroded=1,
            ),
        )
        self.assertEqual(numerical_reasons(cfg, removed, initial_energy=1.0), [])
        from imppy.reporting.output import removal_account

        self.assertEqual(
            removal_account(
                dict(
                    removed_mass_damage=0.25,
                    removed_mass_collapse=0.5,
                    removed_mass_geometric=0.125,
                    n_deleted_collapse=2,
                    n_deleted_collapse_bullet=1,
                    n_deleted_geometric=3,
                    n_deleted_geometric_bullet=0,
                    n_bullet_fold_eroded=1,
                ),
                4,
            ),
            dict(
                damage=dict(cells=4, mass=0.25),
                collapse=dict(cells=2, bullet_cells=1, mass=0.5),
                geometric=dict(cells=3, bullet_cells=0, bullet_fold_cells=1, mass=0.125),
            ),
        )
        for counts, expected in (
            ((3, 0, 0), []),
            ((3, 1, 0), ["BULLET_FOLD_NOT_CONFIRMED_RETAINED"]),
            ((3, 0, 1), ["BULLET_CELL_CHECK_NOT_PASSED_RETAINED"]),
        ):
            with self.subTest(fold_certificates=counts):
                folded = complete_cli_assessment(
                    cfg,
                    dict(
                        status="COMPLETED",
                        removal_rules=dict(
                            projectile_fold_rule=dict(
                                whole_cell_check=dict(
                                    zip(
                                        (
                                            "failed_evaluations",
                                            "folds_not_confirmed",
                                            "not_passed_retained",
                                        ),
                                        counts,
                                    )
                                )
                            )
                        ),
                    ),
                )
                self.assertEqual(folded["stability_reasons"], expected)
                self.assertEqual(
                    folded["status"], "COMPLETED_CHECKS_NOT_PASSED" if expected else "COMPLETED"
                )
        for bodies, present in (("both", True), ("plate", False)):
            with self.subTest(collapse_bodies=bodies):
                collapse = configuration(
                    distortion=dict(delete_collapsed_elements=True, collapse_deletion_bodies=bodies)
                )
                self.assertEqual(
                    "BULLET_REMOVAL_WITHOUT_FAILURE_MODEL_CONFIGURED" in model_scope(collapse),
                    present,
                )
                self.assertIn("NUMERICAL_REMOVAL_CONFIGURED", model_scope(collapse))
                self.assertIn("RETAINED_DELETED_INERTIA", model_scope(collapse))

    def test_monitor_open_failure(self) -> None:
        """A secondary close failure cannot hide an existing output."""
        from imppy.reporting import monitoring

        cfg = configuration(
            output=dict(console="full"),
            geometry=dict(probe_x0=0.0, probe_y0=0.0, probe_r=0.001, probe_z=0.001),
        )
        with mesh_fixture(interior=False) as mesh, output_directory() as folder:
            solver = self._solver(cfg, mesh)
            path = folder / "plastic_work_by_body.csv"
            collective_io(COMM, "fixture", lambda: path.write_text("original"), root_only=True)
            channel = Mock()
            channel.close.side_effect = OSError("secondary close")
            with (
                io.StringIO() as stream,
                patch.object(monitoring, "open_channels", return_value=channel),
            ):
                with self.assertRaisesRegex(RuntimeError, "FileExistsError") as error:
                    monitoring.SimulationMonitor(cfg, solver, folder, stream=stream)
                self._check(not stream.closed, "borrowed stream closed on failure")
                self._check("secondary close" in str(error.exception.__notes__), "lost close error")
                self._check(channel.close.call_count == 1, "wrong channel close count")
            self._check(COMM.rank != 0 or path.read_text() == "original", "output overwritten")
            solver.finish()

    def _check_field_recovery(self, monitor: "SimulationMonitor", material: bool) -> None:
        from imppy.reporting.runtime import FieldDiagnostics

        obs = monitor.observations
        with self.assertRaisesRegex((ValueError, RuntimeError), "prepared probes"):
            FieldDiagnostics.build(
                obs, monitor.plate, replace(monitor.peeq, prepared_integral=None)
            )
        fields = FieldDiagnostics.build(obs, monitor.plate, monitor.peeq)
        peak = float("nan") if COMM.rank == 0 else 0.0
        with patch.object(type(obs), "local_field_maxima", return_value=(0.0, peak)):
            with self.assertRaisesRegex((ValueError, RuntimeError), "non-finite monitor field"):
                fields.sample()
        self._close(fields.sample()[:2], obs.field_maxima())
        if material:
            # Internal work includes a signed hourglass correction.
            # Contact energy lost on removal enters both totals once.
            correction = obs.material.material_hg_work_corr
            with patch.object(obs.material.energy_transfers, "removed_contact", 3.0):
                saved, correction[0] = correction[0], -2.0
                try:
                    totals = obs.energy(8, 6, -2, 4, 1)
                finally:
                    correction[0] = saved
            self._close([totals.accounted_energy, totals.total_from_internal_work], [14, 14])

    def test_full_monitor_replacement(self) -> None:
        """A replaced observation must align all optional columns."""
        from contextlib import closing

        from _contact_fixture import contact_from_config

        from imppy.reporting.monitoring import SimulationMonitor

        for material in (False, True):
            cfg = configuration(
                output=dict(console="full", contact_diagnostics=True),
                geometry=dict(probe_x0=0.0005, probe_y0=0.0005, probe_r=0.001, probe_z=0.001),
                kernels=dict(use_cpp=True),
                thermal=dict(enable=not material),
                model=dict(irs_order=0 if material else 1),
                regularization=dict(hourglass_control="material" if material else "off"),
            )
            with mesh_fixture(interior=False) as mesh, output_directory() as folder:
                solver = contact_from_config(cfg, mesh, folder)
                with closing(SimulationMonitor(cfg, solver, folder)) as monitor:
                    with self.assertRaisesRegex(ValueError, "no monitor row"):
                        monitor.observe(replace_last=True)
                    obs = monitor.observations
                    if COMM.size > 1:
                        if not material:
                            with self.assertRaisesRegex(RuntimeError, "packed"):
                                obs.thermal_sample()
                        with (
                            patch.object(
                                type(obs),
                                "local_kinetic",
                                autospec=True,
                                side_effect=ValueError("kinetic fault") if COMM.rank == 1 else None,
                                return_value=(0.0, 0.0),
                            ),
                            self.assertRaisesRegex(
                                RuntimeError, "rank 1: ValueError: kinetic fault"
                            ),
                        ):
                            obs.row_sums()
                    self._check_field_recovery(monitor, material)
                    full, _, count = obs.row_sums()
                    sample = obs.nodal_sample(monitor.projectile, solver.displacement.vec)
                    self._close(
                        [
                            sample.kinetic_plate,
                            sample.kinetic_bullet,
                            sample.kinetic_orphan,
                            sample.kinetic_physical,
                        ],
                        full,
                    )
                    self._close(sample.projectile, monitor.projectile.sample())
                    self.assertEqual(sample.displacement_norm, 0.0)
                    small, areas, _ = obs.row_sums(energy_channels=False)
                    self._close(small[:2], full[:2])
                    self._check(np.isnan((*small[2:], *areas)).all(), "optional fields measured")
                    self.assertEqual(count, 0)
                    monitor.observe()
                    solver.advance(1e-9)
                    monitor.observe()
                    monitor.observe(replace_last=True)

                def check_rows() -> None:
                    for filename in ("impact_monitor.txt", "energy_channels.txt"):
                        header, first, last = (
                            line.split(",")
                            for line in (folder / filename).read_text().splitlines()
                            if not line.startswith("#")
                        )
                        self.assertEqual(len(header), len(first))
                        row = dict(zip(header, last, strict=True))
                        if filename == "impact_monitor.txt":
                            self.assertEqual(int(row["orphan_node_count"]), 0)
                            self.assertEqual("material_hg_work_corr" in row, material)
                            if not material:
                                self.assertEqual(int(row["active_thermal_point_count"]), 16)

                collective_io(COMM, "full monitor", check_rows, root_only=True)

    def test_cell_work_and_temperature_output(self) -> None:
        """Compare cell work with the global plastic account."""
        from imppy.solver import ExplicitSolver

        cfg = configuration(
            thermal=dict(enable=True),
            output=dict(vtk=True, contact_diagnostics=True, plastic_cells=True),
        )
        with mesh_fixture() as mesh, output_directory() as folder, redirect_stdout(io.StringIO()):
            v = np.zeros_like(mesh.coordinates)
            v[:, 0] = 5e6 * mesh.coordinates[:, 1]
            solver = ExplicitSolver(
                cfg,
                mesh,
                initial_velocity=v.T.ravel(),
                maximum_dt=1e-9,
                fixed_boundary=None,
                monitor=io.StringIO(),
                output_directory=folder,
            )
            output = RunOutput(cfg, solver, folder)
            try:
                with (
                    patch.object(output, "writer", None),
                    self.assertRaisesRegex(RuntimeError, "requires a writer"),
                ):
                    output.observe()
                with (
                    patch.object(output, "history", None),
                    self.assertRaisesRegex(RuntimeError, "history stream"),
                ):
                    output.observe()
                self.assertIsNone(output.last_observation)
                sampler = self._required(output.sampler, "frame sampler")
                # Hydrostatic stress has zero von Mises stress even when
                # summing three rounded thirds would overflow.
                count = solver.material.layout.n_gp
                pressure = np.full(count, np.finfo(float).max)
                pressure[1::2] *= -1.0
                stress = pressure[:, None, None] * np.eye(3)
                with np.errstate(over="raise", invalid="raise"):
                    sigma, mises = sampler._stress_values(stress, np.ones(count))
                np.testing.assert_array_equal(sigma[:, 0], pressure)
                np.testing.assert_array_equal(mises, 0.0)
                with self.assertRaisesRegex(ValueError, "terminal refresh"):
                    output.observe(replace_last=True)
                output.observe()
                solver.advance(1e-9)
                solver.finish()
                row = output.observe()
            finally:
                output.close()
            diagnostics = row["contact_diagnostics"]
            self._check(
                isinstance(diagnostics, dict) and diagnostics["orphan_node_count"] == 0,
                "unexpected orphan",
            )

            def read_local() -> float:
                with np.load(folder / f"plastic_cells_rank{COMM.rank}.npz") as data:
                    np.testing.assert_array_equal(data["element_ids"], mesh.element_ids)
                    self.assertEqual(data["work"].shape, mesh.element_ids.shape)
                    self.assertEqual(data["time"], solver.time)
                    return float(data["work"].sum())

            total = COMM.allreduce(collective_io(COMM, "read cell work", read_local))
            self._check(total > 0, "expected active flow")
            self._close(
                total, solver.material.runtime.energy_transfers.plastic, rtol=1e-12, atol=0.0
            )

            def read_frames() -> None:
                import h5py

                with h5py.File(folder / "impact.vtkhdf") as handle:
                    temperature = handle["VTKHDF/PointData/temperature"][:]
                    first, last = np.split(temperature, 2)
                    self.assertTrue(np.all(last >= first) and np.any(last > first))

            collective_io(COMM, "read frames", read_frames, root_only=True)

    def test_accepted_contact_intervals(self) -> None:
        from imppy.reporting.output import accepted_contact_timestep_report, timestep_assessment

        cfg = configuration()
        limit = cfg.time.stability_contact_cfl_max
        stats = dict(
            committed_steps=2.0,
            contact_pair_checked_steps=1.0,
            contact_pair_max_dt=limit,
            contact_pair_max_critical=1.0,
            contact_pair_max_step=3.0,
            contact_pair_max_time=1.5,
        )
        # A partial series can demonstrate excess, never compliance.
        partial = accepted_contact_timestep_report(cfg, stats)
        self.assertIsNone(partial["exceeded"])
        self.assertIsNone(partial["maximum_interval_end"])
        stats.update(
            contact_pair_max_dt=2 * limit,
            contact_pair_first_exceeded_step=2.0,
            contact_pair_first_exceeded_time=1.0,
            contact_pair_first_exceeded_limit=limit,
        )
        self.assertTrue(accepted_contact_timestep_report(cfg, stats)["exceeded"])
        for end in (None, (1, 1.0), (2, 0.5), (2, math.nan), (2, 1.0)):
            report = accepted_contact_timestep_report(
                cfg, stats, state_available=False, accepted_interval_end=end
            )
            self.assertIsNone(report["maximum"])
            self.assertIs(report["exceeded"], True if end == (2, 1.0) else None)
        stats.update(dt_floor=1.0)
        reasons, flags = timestep_assessment(cfg, stats)
        self.assertIn("TIMESTEP_BELOW_CONFIGURED_FLOOR", reasons)
        self.assertIn("CONTACT_PAIR_STEP_NOT_CHECKED", reasons)
        self.assertEqual(flags, ["CONTACT_STEP_RESOLUTION_FLAG_EXCEEDED"])

    def test_energy_assessment_at_closed_levels(self) -> None:
        from imppy.reporting.output import energy_assessment

        cfg = configuration()
        with mesh_fixture() as mesh:
            work = self._solver(cfg, mesh).work
            limit = cfg.time.energy_closure_tol
            samples = dict(count=2, maximum_abs=limit, last_at=(1, 1.0))

            def assess() -> dict[str, Any]:
                return dict(
                    energy_assessment(
                        cfg,
                        1.0,
                        samples,
                        work,
                        state_available=True,
                        accepted_interval_end=(1, 1.0),
                    )
                )

            self.assertIsNone(assess()["passed"])
            work.pending = True
            with self.assertRaisesRegex(RuntimeError, "completed endpoint"):
                work.record_residual(step=1, time=1.0)
            work.pending = False
            with patch.object(type(work), "residual", return_value=-limit):
                work.record_residual(step=1, time=1.0)
                work.record_residual(step=1, time=1.0)
            self.assertTrue(assess()["passed"])
            samples["maximum_abs"] = work.residual_abs_max = math.nextafter(limit, math.inf)
            self.assertEqual(
                assess()["reasons"],
                ["SAMPLED_ENERGY_DRIFT_LIMIT_EXCEEDED", "WORK_BALANCE_RESIDUAL_LIMIT_EXCEEDED"],
            )
            work.residual_abs_max = 0.0
            samples["maximum_abs"] = math.nan
            failed = assess()
            self.assertFalse(failed["checked"])
            self.assertIs(failed["passed"], False)
            self.assertIn("ENERGY_BALANCE_NONFINITE", failed["reasons"])

    def test_control_work_assessment(self) -> None:
        from imppy.constitutive.energy import EnergyTransfers
        from imppy.reporting.output import numerical_reasons
        from imppy.reporting.runtime import record_corner_force_observation

        off, data = self._contact_assessment_inputs()
        cfg = configuration(distortion=dict(dc_mode="impulse", corner_force=True))
        stats = data["corner_force"]
        stats.update(n_pairs_max=1, np_min=math.inf, E_stored=0.25, E_removed=0.125)
        energy = EnergyTransfers(corner_force=0.375)
        monitor = io.StringIO()

        def observe() -> list[str]:
            record_corner_force_observation(
                enabled=True, stats=stats, energy_transfers=energy, time=1.0, monitor=monitor
            )
            return numerical_reasons(cfg, data, initial_energy=1.0)

        self.assertIn(
            "CORNER_FORCE_NON_INJECTION_MARGIN_NOT_MEASURED",
            numerical_reasons(cfg, data, initial_energy=1.0),
        )
        self.assertEqual(observe(), [])
        self.assertIn("corner_force_energy_margin=0.000000e+00", monitor.getvalue())
        energy.corner_force = 0.25
        self.assertEqual(observe(), ["CORNER_FORCE_NON_INJECTION_MARGIN_EXCEEDED"])
        energy.corner_force = math.nan
        self.assertEqual(observe(), ["NONFINITE_NUMERICAL_DIAGNOSTIC"])
        data["dc"].update(ke_gain_events=1, KEinj_dc=0.1)
        self.assertEqual(observe(), ["DC_IMPULSE_KE_INJECTION", "NONFINITE_NUMERICAL_DIAGNOSTIC"])
        self.assertEqual(numerical_reasons(off, data, initial_energy=1.0), [])

    def test_contact_reporting_flags(self) -> None:
        cfg, evidence = self._contact_assessment_inputs()
        from imppy.contact.accounting import ContactAccounting
        from imppy.reporting.output import (
            complete_cli_assessment,
            contact_consistency_report,
            model_scope,
            numerical_reasons,
        )

        # Onset depth above its reporting threshold is a flag, not a
        # stability reason.
        changed = dict(evidence, contact_quality=dict(accepted_ratio_max=0.5))
        self.assertEqual(numerical_reasons(cfg, changed, initial_energy=1.0), [])
        for quality, flagged in (
            (dict(checked=True, onset_ratio_max=0.5, onset_limit=0.1), True),
            (dict(checked=False, onset_ratio_max=None, onset_limit=0.1), False),
            (dict(checked=True, onset_ratio_max=0.1, onset_limit=0.1), False),
        ):
            with self.subTest(onset=quality):
                done = complete_cli_assessment(
                    cfg, dict(status="COMPLETED", contact_quality=quality)
                )
                self.assertEqual(done["status"], "COMPLETED")
                self.assertEqual("CONTACT_ONSET_DEPTH_EXCEEDED" in done["reporting_flags"], flagged)
        # Unloaded candidates dropped for invalid geometry are counted and
        # flagged, never reasons.
        accounting = ContactAccounting()
        accounting._book_evidence(
            {"candidate_invalid": 2}, step=0, time=0.0, initial_energy=1.0, h_contact=1.0
        )
        self.assertEqual(contact_consistency_report(accounting)["invalid_candidates"], 2)
        changed = dict(evidence, contact_integrity=contact_consistency_report(accounting))
        self.assertEqual(numerical_reasons(cfg, changed, initial_energy=1.0), [])
        done = complete_cli_assessment(
            cfg,
            dict(
                status="COMPLETED",
                contact_quality=dict(
                    checked=True, onset_ratio_max=0.0, onset_limit=0.1, candidates_rejected=True
                ),
            ),
        )
        self.assertEqual(
            (done["status"], done["reporting_flags"]),
            ("COMPLETED", ["CONTACT_INVALID_CANDIDATE_REJECTED"]),
        )
        profile = configuration(
            materials=dict(plate_card="AL2024-T3", bullet_card="B32APICORE"),
            distortion=dict(dc_mode="impulse", dc_cell=True),
            limits=dict(
                enable_damage=True,
                enable_bullet_damage=False,
                enable_element_deletion=True,
                element_deletion_min_failed_points=1,
            ),
        )
        self.assertTrue(
            {
                "WHOLE_CELL_IMPULSE_CORRECTION",
                "FAILED_POINT_COUNT_DELETION",
                "RETAINED_DELETED_INERTIA",
            }
            <= set(model_scope(profile))
        )
        self.assertFalse(
            any(
                token in value
                for value in model_scope(profile)
                for token in ("UNCALIBRATED", "UNVALIDATED", "EXPERIMENTAL", "UNVERIFIED")
            )
        )
        force_cfg = configuration(distortion=dict(dc_mode="force"))
        self.assertIn("FORCE_DISTORTION_CONTROL", model_scope(force_cfg))

    def test_retired_controls_are_rejected(self) -> None:
        from imppy.config import ConfigInput

        # Authored old keys must refuse even when false/zero; use the
        # public JSON loader rather than bypassing its schema through a
        # fixture.
        retired = (
            ("enable_hg", False),
            ("enable_hg", True),
            ("hg_c1", 0.0),
            ("hg_c2", 0.0),
            ("enable_artificial_visc", False),
            ("enable_artificial_visc", True),
            ("av_c1", 0.0),
            ("av_c2", 0.0),
        )
        with TemporaryDirectory() as folder, patch.dict("os.environ", clear=True):
            path = Path(folder) / "retired.json"
            for key, value in retired:
                with self.subTest(retired=key, value=value):
                    path.write_text(json.dumps({"regularization": {key: value}}))
                    with self.assertRaisesRegex(KeyError, key):
                        ConfigInput.load(path)

    def test_configuration_sources(self) -> None:
        """Check optional limits and collector setting sources."""
        from typing import assert_type, get_type_hints

        from imppy.config import Config, ConfigInput, build_config

        self.assertIs(get_type_hints(ConfigInput.load)["return"], ConfigInput)
        self.assertIs(get_type_hints(build_config)["return"], Config)
        with TemporaryDirectory() as folder, patch.dict("os.environ", clear=True):
            defaults = assert_type(build_config(), Config)
            self.assertIsNone(defaults.time.dt_acc_budget)
            self.assertIsNone(defaults.runtime.gc_refreeze_steps)
            self.assertEqual(defaults.runtime.gc_policy_source, "default")
            self.assertEqual(defaults.runtime.gc_refreeze_steps_source, "default")

            path = Path(folder) / "advanced.json"
            path.write_text(json.dumps({"execution.gc.mode": "freeze_periodic"}))
            with patch.dict("os.environ", {"IMPY_GC_REFREEZE_STEPS": "7"}):
                inputs = assert_type(ConfigInput.load(advanced_json=path), ConfigInput)
            runtime = build_config(inputs=inputs).runtime
            self.assertEqual(runtime.gc_policy, "freeze_periodic")
            self.assertEqual(runtime.gc_refreeze_steps, 7)
            self.assertEqual(runtime.gc_policy_source, "config file")
            self.assertEqual(runtime.gc_refreeze_steps_source, "environment")

    def test_split_configuration_leaves(self) -> None:
        from imppy.config import ConfigInput

        # Nested input leaves remain distinct even when their parent
        # objects are split across the standard and advanced files.
        with TemporaryDirectory() as folder, patch.dict("os.environ", clear=True):
            standard, advanced = Path(folder) / "standard.json", Path(folder) / "advanced.json"
            standard.write_text(
                json.dumps(
                    {
                        "model": {"thermal": {"enable": False}},
                        "geometry": {"bullet": {"preset": "b32core", "radius": None}},
                    }
                )
            )
            advanced.write_text(json.dumps({"model": {"thermal": {"beta": 0.75}}}))
            inputs = ConfigInput.load(standard, advanced_json=advanced)
            self.assertEqual(inputs.raw["thermal"]["beta"], 0.75)
            self.assertNotIn(("geometry", "bullet_r"), inputs.explicit)
            advanced.write_text(json.dumps({"model": {"thermal": {"enable": False}}}))
            with self.assertRaisesRegex(
                ValueError, "duplicate configuration parameter model.thermal.enable"
            ):
                ConfigInput.load(standard, advanced_json=advanced)

    def test_model_option_compatibility(self) -> None:
        from imppy.config_layout import validate_mesh, validate_public

        cfg = configuration()
        with self.assertRaisesRegex(ValueError, "choose gn or jaumann"):
            validate_public(replace(cfg, model=replace(cfg.model, stress_rate="invalid-rate")))
        reduced = replace(cfg, model=replace(cfg.model, irs_order=0))
        from imppy.fem.operators import CellBatch
        from imppy.geometry.mesh import GmshMesh

        mesh = create_autospec(GmshMesh, instance=True)
        mesh.batches = (CellBatch("hexahedron", np.arange(8)[None, :]),)
        with self.assertRaisesRegex(ValueError, "requires regularization.hourglass_control"):
            validate_mesh(reduced, mesh)
        mesh.batches = (CellBatch("tetrahedron", np.arange(4)[None, :]),)
        validate_mesh(reduced, mesh)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            configuration(
                regularization=dict(enable_bulk_visc=True, enable_strain_rate_viscosity=True)
            )
        with self.assertRaisesRegex(ValueError, "one-point element"):
            configuration(
                model=dict(irs_order=0), regularization=dict(enable_strain_rate_viscosity=True)
            )
        with self.assertRaisesRegex(ValueError, "damper-inclusive Coulomb limit"):
            configuration(
                scenario=dict(mu_fric=0.3),
                contact=dict(damping_ratio=0.1, friction_use_spring_only=False),
            )
        with self.assertRaisesRegex(ValueError, "hourglass_control"):
            configuration(regularization=dict(hourglass_control="unsupported"))
        thermal = dict(enable=True, melt_policy="damage")
        cards = dict(plate_card="AL2024-T3", bullet_card="B32APICORE-MELTPROXY")
        for bullet, enabled in (("B32APICORE", True), ("B32APICORE-MELTPROXY", False)):
            with self.assertRaisesRegex(ValueError, "thermal.melt_treatment=damage.*bullet"):
                configuration(
                    thermal=thermal,
                    materials=dict(cards, bullet_card=bullet),
                    limits=dict(enable_damage=True, enable_bullet_damage=enabled),
                )
        admitted = configuration(
            thermal=thermal,
            materials=cards,
            limits=dict(
                enable_damage=True, enable_bullet_damage=True, enable_element_deletion=False
            ),
        )
        self.assertEqual(admitted.properties.bullet.fracture, "complete")
        self.assertFalse(admitted.limits.enable_element_deletion)
        if COMM.size > 1:
            with self.assertRaisesRegex(ValueError, "explicit Python kernel request"):
                configuration(kernels=dict(use_cpp=False))

    def test_vtk_owner_failures_before_publication(self) -> None:
        with mesh_fixture() as mesh, output_directory() as folder:
            path = folder / "test.vtkhdf"
            with (
                patch.object(mesh, "reference", None),
                self.assertRaisesRegex(RuntimeError, "global reference"),
            ):
                ParallelVTKHDFOutput(path, mesh)
            with self.assertRaisesRegex(RuntimeError, "gzip level"):
                ParallelVTKHDFOutput(path, mesh, gzip=-1)
            writer = ParallelVTKHDFOutput(path, mesh)
            owner = int(np.argmax(COMM.allgather(len(mesh.element_ids))))
            here = COMM.rank == owner

            def write(t: float = 0.0, scale: float = 1.0) -> None:
                values = np.full(len(mesh.element_ids), scale if here else 1.0)
                writer.append(t, point_fields={}, cell_fields={"scalar": values})

            try:
                with self.assertRaisesRegex(RuntimeError, "authoritative output"):
                    write(scale=np.inf)
                with self.assertRaisesRegex(RuntimeError, "rank-local VTKHDF"):
                    writer.append(
                        0.0,
                        point_fields={},
                        cell_fields={"bad": np.zeros(len(mesh.element_ids) + int(here))},
                    )
                if COMM.size > 1:
                    with self.assertRaisesRegex(RuntimeError, "ranks disagree"):
                        write(float(here))
                ids = mesh.element_ids
                for rows, reason in (
                    (np.r_[ids, ids[:1]], "duplicate"),
                    (ids[1:], "missing owner"),
                ):
                    with (
                        patch.object(mesh, "element_ids", rows if here else ids),
                        self.assertRaisesRegex(RuntimeError, reason),
                    ):
                        write()
                self.assertEqual(writer.times, [])
                write()
                with self.assertRaisesRegex(RuntimeError, "increase strictly"):
                    write()
                self.assertEqual(writer.times, [0.0])
            finally:
                writer.close()
            writer.close()
            with self.assertRaisesRegex(RuntimeError, "collective writer is closed"):
                write(1.0)

    def test_failed_advance_restoration_and_invalidation(self) -> None:
        with mesh_fixture() as mesh:
            with output_directory() as folder:
                with self.assertRaisesRegex(RuntimeError, "VTKHDF initialization"):
                    ParallelVTKHDFOutput(folder / "absent" / "refused.vtkhdf", mesh)
            for handling in ("restore", "invalidate"):
                solver = self._solver(configuration(), mesh, failure_handling=handling)
                solver.advance(3e-9)
                before = solver.displacement.values.copy()
                clock = (solver.time, solver.step)
                evidence_keys = (
                    "residual_abs_max",
                    "residual_max_at",
                    "residual_last_at",
                    "residual_levels",
                    "residual_nonfinite",
                )
                evidence = tuple(getattr(solver.work, key) for key in evidence_keys)
                original = solver._advance

                def refused(*args: Any) -> NoReturn:
                    original(*args)
                    raise RuntimeError("deliberate smoke refusal")

                with patch.object(solver, "_advance", refused):
                    with self.assertRaisesRegex(RuntimeError, "deliberate smoke refusal"):
                        solver.advance(3e-9)
                if handling == "restore":
                    self.assertEqual((solver.time, solver.step), clock)
                    self._close(solver.displacement.values, before, rtol=0.0, atol=0.0)
                    self.assertEqual(
                        tuple(getattr(solver.work, key) for key in evidence_keys), evidence
                    )
                    solver.advance(3e-9)
                    solver.finish()
                    self.assertEqual(solver.work.residual_levels, solver.step)
                    self.assertEqual(solver.work.residual_last_at, (solver.step, solver.time))
                else:
                    self.assertIsNotNone(solver.terminal_failure)
                    with patch(
                        "imppy.solver.ds.collective_phase",
                        side_effect=AssertionError("terminal refusal entered a collective"),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "state is unavailable"):
                            solver.advance(3e-9)

    @contextmanager
    def _mesh_cleanup_faults(
        self, *, close_error_rank: int | None = None, finalize_error: bool = False
    ) -> Iterator[list[str]]:
        """Fake backend resources; the real fixture owns MPI agreement."""
        calls = []

        def close() -> None:
            calls.append("mesh")
            if COMM.rank == close_error_rank:
                raise OSError("injected mesh close")

        def finalize() -> None:
            calls.append("gmsh")
            if finalize_error:
                raise OSError("injected gmsh finalize")

        backend = SimpleNamespace(
            model=object(),
            initialize=lambda **kwargs: None,
            option=SimpleNamespace(setNumber=lambda *args: None),
            finalize=finalize,
        )
        with (
            patch.dict("sys.modules", {"gmsh": backend}),
            patch("_mesh_fixture.build_pair_model"),
            patch("_mesh_fixture.GmshMesh.from_model", return_value=SimpleNamespace(close=close)),
        ):
            yield calls

    def test_mesh_fixture_cleanup_agrees_and_finalizes(self) -> None:
        with self._mesh_cleanup_faults(close_error_rank=COMM.size - 1) as calls:
            with self.assertRaisesRegex(RuntimeError, "injected mesh close"):
                with mesh_fixture():
                    pass
        expected = ["mesh", "gmsh"] if COMM.rank == 0 else ["mesh"]
        self._check(calls == expected, "Gmsh finalization was skipped after mesh cleanup failed")

    def test_mesh_fixture_cleanup_preserves_primary_error(self) -> None:
        failure = ValueError("injected fixture body")
        with self._mesh_cleanup_faults(
            close_error_rank=COMM.size - 1, finalize_error=True
        ) as calls:
            with self.assertRaises(ValueError) as caught:
                with mesh_fixture():
                    raise failure
        self.assertIs(caught.exception, failure)
        notes = "\n".join(getattr(failure, "__notes__", []))
        self._check(
            "injected mesh close" in notes and "injected gmsh finalize" in notes,
            "cleanup failures were lost from the primary error",
        )
        expected = ["mesh", "gmsh"] if COMM.rank == 0 else ["mesh"]
        self._check(calls == expected, "not every cleanup operation was attempted")

    def test_directory_fixture_cleanup_preserves_primary_error(self) -> None:
        import shutil

        for body_fails in (False, True):
            folder = None
            primary = ValueError("injected directory body") if body_fails else None
            try:
                with patch(
                    "_mesh_fixture.shutil.rmtree", side_effect=OSError("injected directory cleanup")
                ):
                    with self.assertRaises(ValueError if body_fails else RuntimeError) as caught:
                        with output_directory() as folder:
                            if body_fails:
                                raise primary  # type: ignore[misc]
                if body_fails:
                    self.assertIs(caught.exception, primary)
                    self.assertIn(
                        "injected directory cleanup", "\n".join(getattr(primary, "__notes__", []))
                    )
                else:
                    self.assertIn("injected directory cleanup", str(caught.exception))
            finally:
                if folder is not None:
                    COMM.barrier()
                    collective_io(
                        COMM, "fixture test recovery", lambda: shutil.rmtree(folder), root_only=True
                    )

    def test_configuration_fixture_snapshot_isolation(self) -> None:
        import copy

        import _mesh_fixture as fixtures

        with patch.dict("os.environ", clear=True):
            snapshot = fixtures.ConfigInput.load(
                fixtures.ROOT / "demo/imppy/gmsh_dolfiny/plate_projectile.json",
                advanced_json=fixtures.ROOT
                / "demo/imppy/gmsh_dolfiny/plate_projectile.advanced.json",
            )
        original = copy.deepcopy(snapshot.raw)
        with (
            patch.object(fixtures.ConfigInput, "load", return_value=snapshot),
            patch.object(fixtures, "build_config", wraps=fixtures.build_config) as build,
        ):
            first = configuration(model=dict(stress_rate="jaumann"), thermal=dict(enable=True))
            second = configuration(model=dict(stress_rate="gn"))
        self.assertEqual(snapshot.raw, original)
        self.assertEqual(first.model.stress_rate, "jaumann")
        self.assertEqual(second.model.stress_rate, "gn")
        self.assertFalse(second.thermal.enable)
        self.assertIsNot(first.model, second.model)
        self.assertEqual(build.call_count, 2)
        for call in build.call_args_list:
            authored = call.kwargs["inputs"].raw
            self.assertIsNot(authored, snapshot.raw)
            for name, section in authored.items():
                self.assertIsNot(section, snapshot.raw[name])
