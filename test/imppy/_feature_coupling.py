"""Bushing load histories for the skin-core coupling."""

import io
import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
from _feature_support import FeatureCase
from _mesh_fixture import COMM, ROOT, _cleanup_fixture, configuration, output_directory

from imppy.config import Config
from imppy.coupling import BushingLoads, assembly_bushing_labels
from imppy.geometry.mesh import GmshMesh
from imppy.output import collective_io
from imppy.solver import ExplicitSolver

MM = 1e-3
CUBE = np.array(
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    dtype=float,
)


def build_bonded_model(gmsh: ModuleType) -> None:
    """Build a plate cell, a bonded flange cell and a free projectile."""
    gmsh.model.add("imppy_bonded_bushing")
    plate = CUBE * MM
    flange_top = (CUBE[4:] + np.array([0.0, 0.0, 1.0])) * MM
    bullet = (0.5 * CUBE + [0.25, 0.25, -0.501]) * MM
    coordinates = np.vstack((plate, flange_top, bullet))
    for entity in (1, 2, 3):
        gmsh.model.addDiscreteEntity(3, entity)
    gmsh.model.mesh.addNodes(3, 1, np.arange(1, 21), coordinates.ravel())
    gmsh.model.mesh.addElementsByType(1, 5, [101], np.arange(1, 9))
    gmsh.model.mesh.addElementsByType(2, 5, [102], np.r_[5:9, 9:13])
    gmsh.model.mesh.addElementsByType(3, 5, [103], np.arange(13, 21))
    for entity, name in ((1, "plate"), (2, "flange"), (3, "bullet")):
        tag = gmsh.model.addPhysicalGroup(3, [entity])
        gmsh.model.setPhysicalName(3, tag, name)
    tag = gmsh.model.addPhysicalGroup(3, [3])
    gmsh.model.setPhysicalName(3, tag, "projectile_instance_0")
    for entity, nodes, name in (
        (20, [9, 10, 11, 12], "flange_top"),
        (21, [1, 4, 3, 2], "bottom_outer"),
    ):
        gmsh.model.addDiscreteEntity(2, entity)
        gmsh.model.mesh.addElementsByType(entity, 3, [900 + entity], nodes)
        tag = gmsh.model.addPhysicalGroup(2, [entity])
        gmsh.model.setPhysicalName(2, tag, name)


@contextmanager
def bonded_mesh(cfg: Any) -> Iterator[GmshMesh]:
    """Yield the bonded three-cell mesh on every rank."""
    gmsh: ModuleType | None = None
    mesh: GmshMesh | None = None
    try:

        def create() -> None:
            nonlocal gmsh
            import gmsh as module

            gmsh = module
            gmsh.initialize(interruptible=False)
            gmsh.option.setNumber("General.Terminal", 0)
            build_bonded_model(gmsh)

        collective_io(COMM, "bonded mesh construction", create, root_only=True)
        mesh = GmshMesh.from_model(None if gmsh is None else gmsh.model, COMM, cfg=cfg)
        yield mesh
    finally:

        def close_mesh() -> None:
            if mesh is not None:
                mesh.close()

        def finalize_gmsh() -> None:
            if gmsh is not None:
                gmsh.finalize()

        _cleanup_fixture(
            COMM,
            (
                ("bonded mesh cleanup", close_mesh, False),
                ("bonded Gmsh finalization", finalize_gmsh, True),
            ),
        )


def assembly_configuration() -> Config:
    """Return a small assembly whose post covers the flange cell."""
    cfg: Config = configuration(
        geometry=dict(target="assembly"),
        assembly=dict(
            centers=((0.5 * MM, 0.5 * MM),),
            flange_radius=0.8 * MM,
            shaft_radius=0.2 * MM,
        ),
    )
    return cfg


def region_labels(mesh: GmshMesh, groups: dict[str, int]) -> npt.NDArray[np.int64]:
    """Return per-cell labels from the volume region names."""
    names = {tag: name for name, (dim, tag) in mesh.physical_groups.items() if dim == 3}
    batches = [np.asarray(batch.material_tags) for batch in mesh.batches]
    tags = np.concatenate(batches) if batches else np.empty(0, dtype=np.int64)
    return np.asarray([groups.get(names[int(tag)], -1) for tag in tags], dtype=np.int64)


def stretching_velocity(mesh: GmshMesh) -> npt.NDArray[np.float64]:
    """Return a nonuniform component-major velocity: stretch and spin."""
    x = np.asarray(mesh.coordinates)
    centre = np.array([0.5, 0.5, 1.0]) * MM
    omega = np.array([0.0, 0.0, 2.0e3])
    velocity = np.cross(omega, x - centre)
    velocity[:, 2] += 10.0 * x[:, 2] / MM
    velocity[x[:, 2] < -1e-9] = 0.0
    return np.ascontiguousarray(velocity.T).ravel()


def hourglass_velocity(mesh: GmshMesh) -> npt.NDArray[np.float64]:
    """Return spin, stretch and a bilinear field for hourglass modes."""
    velocity = stretching_velocity(mesh).reshape(3, -1)
    x = np.asarray(mesh.coordinates)
    pattern = (2.0 * x[:, 0] / MM - 1.0) * (2.0 * x[:, 1] / MM - 1.0) * (x[:, 2] > -1e-9)
    velocity += np.array([5.0, -4.0, 3.0])[:, None] * pattern
    return np.ascontiguousarray(velocity).ravel()


def rigid_velocity(
    mesh: GmshMesh, omega: npt.ArrayLike, drift: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return a rigid velocity of plate and flange; the bullet rests."""
    x = np.asarray(mesh.coordinates)
    velocity = np.cross(np.asarray(omega), x - np.array([0.5, 0.5, 1.0]) * MM) + drift
    velocity[x[:, 2] < -1e-9] = 0.0
    return np.ascontiguousarray(velocity.T).ravel()


# Integration paths whose internal forces must leave a free body's momentum
# and angular momentum unchanged. The last one enables damage, removal and
# erosion as in the assembly runs; this small motion triggers none of them.
BALANCE_VARIANTS: dict[str, dict[str, Any]] = {
    "standard": dict(model=dict(irs_order=1)),
    "one-point viscous": dict(
        model=dict(irs_order=0),
        regularization=dict(hourglass_control="viscous"),
        kernels=dict(use_cpp=True),
    ),
    "one-point physical": dict(
        model=dict(irs_order=0),
        regularization=dict(hourglass_control="physical"),
        kernels=dict(use_cpp=True),
    ),
    "damage enabled, not triggered": dict(
        model=dict(irs_order=1, stress_rate="gn"),
        regularization=dict(enable_bulk_visc=True),
        limits=dict(enable_damage=True, enable_element_deletion=True),
        distortion=dict(delete_collapsed_elements=True, enable_geometric_erosion=True),
        kernels=dict(use_cpp=True),
    ),
}


class CouplingFeatureTests(FeatureCase):
    """Bushing force and moment from the bushing momentum balance."""

    def _bonded_solver(
        self,
        cfg: Config,
        mesh: GmshMesh,
        *,
        velocity: npt.NDArray[np.float64] | None = None,
        boundary: str | None = None,
    ) -> ExplicitSolver:
        with redirect_stdout(io.StringIO()):
            return ExplicitSolver(
                cfg,
                mesh,
                initial_velocity=stretching_velocity(mesh) if velocity is None else velocity,
                contact=False,
                fixed_boundary=boundary,
                maximum_dt=2e-9,
                monitor=io.StringIO(),
            )

    def test_coupling_bushing_load_balance(self) -> None:
        """Check that bushing and plate impulses balance."""
        cfg = assembly_configuration()
        with bonded_mesh(cfg) as mesh:
            solver = self._bonded_solver(cfg, mesh)
            bushing = BushingLoads(solver)
            groups = BushingLoads(
                solver, region_labels(mesh, dict(flange=0, plate=1)), ("flange", "plate")
            )
            self._check(bushing.names == ("bushing_0",), "default bushing names")
            lower = 0.0
            for _ in range(12):
                with redirect_stdout(io.StringIO()):
                    solver.advance(1.0)
                own, pair = bushing.record(), groups.record()
                self._close(own.impulse[0], pair.impulse[0], rtol=0.0, atol=0.0)
                self._close(own.angular_impulse[0], pair.angular_impulse[0], rtol=0.0, atol=0.0)
                self._close(own.lower, lower, rtol=1e-12, atol=0.0)
                self._close(own.force, own.impulse / (own.upper - own.lower), rtol=1e-15)
                lower = own.upper
            arrays = groups.arrays()
            # The stress-free start transmits nothing; later increments do.
            scale = float(np.abs(arrays["impulse"]).max())
            self._check(scale > 0.0, "the bonded interface transmitted no load")
            self._close(arrays["impulse"].sum(axis=1), 0.0, rtol=0.0, atol=1e-12 * scale)
            # Total angular impulse about the origin vanishes as well.
            about_origin = arrays["angular_impulse"] + np.cross(arrays["centre"], arrays["impulse"])
            spin = float(np.abs(about_origin).max())
            self._check(spin > 0.0, "no angular impulse was transmitted")
            self._close(about_origin.sum(axis=1), 0.0, rtol=0.0, atol=1e-9 * spin)
            self._check(arrays["impulse"].shape == (12, 2, 3), "history shape")
            target = solver.mass.array.reshape(3, -1)[0]
            owned = np.asarray(mesh.owned_mask).copy()
            owned[solver.mass.bullet_vertices] = False
            total = COMM.allreduce(float(target[owned].sum()))
            self._close(arrays["mass"][-1].sum(), total, rtol=1e-13)

    def test_coupling_bushing_moment_balance(self) -> None:
        """Check free-body and paired loads on every integration path."""
        for name, options in BALANCE_VARIANTS.items():
            cfg = configuration(
                geometry=dict(target="assembly"),
                assembly=dict(
                    centers=((0.5 * MM, 0.5 * MM),), flange_radius=0.8 * MM, shaft_radius=0.2 * MM
                ),
                **options,
            )
            with self.subTest(name), bonded_mesh(cfg) as mesh:
                solver = self._bonded_solver(cfg, mesh, velocity=hourglass_velocity(mesh))
                whole = BushingLoads(
                    solver, region_labels(mesh, dict(flange=0, plate=0)), ("body",)
                )
                pair = BushingLoads(
                    solver, region_labels(mesh, dict(flange=0, plate=1)), ("flange", "plate")
                )
                for _ in range(20):
                    with redirect_stdout(io.StringIO()):
                        solver.advance(1.0)
                    whole.record()
                    pair.record()
                body, parts = whole.arrays(), pair.arrays()
                impulse = parts["impulse"]
                about_origin = parts["angular_impulse"] + np.cross(parts["centre"], impulse)
                scale = float(np.abs(impulse).max())
                spin = float(np.abs(about_origin).max())
                self._check(scale > 0.0 and spin > 0.0, f"{name}: no load was transmitted")
                self._close(body["impulse"], 0.0, rtol=0.0, atol=1e-12 * scale)
                self._close(body["angular_impulse"], 0.0, rtol=0.0, atol=1e-12 * spin)
                self._close(impulse.sum(axis=1), 0.0, rtol=0.0, atol=1e-12 * scale)
                self._close(about_origin.sum(axis=1), 0.0, rtol=0.0, atol=1e-12 * spin)

    def test_coupling_bushing_rigid_state(self) -> None:
        """Recover mass, inertia and rigid motion; flag deformation."""
        cfg = assembly_configuration()
        omega, drift = np.array([300.0, -200.0, 2.0e3]), np.array([1.0, -2.0, 3.0])
        with bonded_mesh(cfg) as mesh:
            solver = self._bonded_solver(cfg, mesh, velocity=rigid_velocity(mesh, omega, drift))
            labels = region_labels(mesh, dict(flange=0, plate=0))
            loads = BushingLoads(solver, labels, ("body",))
            # Reference mass and inertia from the solver's own nodal mass.
            mass = solver.mass.array.reshape(3, -1)[0]
            owned = np.asarray(mesh.owned_mask).copy()
            owned[solver.mass.bullet_vertices] = False
            x = np.asarray(mesh.coordinates)[owned]
            m = mass[owned]
            sums = np.concatenate(([m.sum()], m @ x, ((m[:, None] * x).T @ x).ravel()))
            sums = COMM.allreduce(sums)
            centre = sums[1:4] / sums[0]
            second = sums[4:].reshape(3, 3) - sums[0] * np.outer(centre, centre)
            inertia = np.trace(second) * np.eye(3) - second
            self._close(loads.reference_mass[0], sums[0], rtol=1e-13)
            self._close(loads.reference_centre[0], centre, rtol=1e-12)
            self._close(loads.reference_inertia[0], inertia, rtol=1e-9, atol=1e-12 * inertia.max())
            self._close(loads.axis[0], [0.0, 0.0, 1.0], rtol=0.0, atol=0.0)
            for _ in range(10):
                with redirect_stdout(io.StringIO()):
                    solver.advance(1.0)
                increment = loads.record()
            # The linear field is rigid to first order in the rotation
            # angle (below 1e-4 here); the fit recovers it to that order.
            angle = omega * increment.time
            theta = float(np.linalg.norm(angle))
            self._check(0.0 < theta < 1e-4, "small rotation angle")
            self._close(increment.angular_velocity[0], omega, rtol=10.0 * theta)
            expected = drift + np.cross(omega, loads.reference_centre[0] - [0.5 * MM, 0.5 * MM, MM])
            self._close(increment.velocity[0], expected, rtol=1e-6, atol=1e-9)
            kinetic = float(increment.kinetic_energy[0])
            self._check(kinetic > 0.0, "a moving body has kinetic energy")
            self._check(
                abs(float(increment.nonrigid_kinetic_energy[0])) < 10.0 * theta**2 * kinetic,
                "rigid motion has no kinetic energy beyond the rigid fit",
            )
            self._check(
                float(increment.nonrigid_displacement[0]) < 10.0 * theta**2 * MM,
                "rigid motion fits the rigid placement",
            )
            skew = np.array(
                [[0.0, -angle[2], angle[1]], [angle[2], 0.0, -angle[0]], [-angle[1], angle[0], 0.0]]
            )
            rotation = np.eye(3) + skew + 0.5 * skew @ skew
            self._close(increment.rotation[0], rotation, rtol=0.0, atol=1e-9)
            self._close(increment.removed_mass[0], 0.0, rtol=0.0, atol=0.0)
            # Removed bushing cells are counted at their startup mass. The
            # activity is changed between the step and its record only.
            with redirect_stdout(io.StringIO()):
                solver.advance(1.0)
            activity = solver.cells.array
            region = region_labels(mesh, dict(flange=0))
            activity[region == 0] = 0.0
            removed = COMM.allreduce(float(solver.mass.cell_mass[region == 0].sum()))
            self._check(removed > 0.0, "the flange cell has mass")
            self._close(loads.record().removed_mass[0], removed, rtol=1e-14)
            activity[region == 0] = 1.0
        with bonded_mesh(cfg) as mesh:
            solver = self._bonded_solver(cfg, mesh)
            loads = BushingLoads(solver, region_labels(mesh, dict(flange=0, plate=0)), ("body",))
            for _ in range(10):
                with redirect_stdout(io.StringIO()):
                    solver.advance(1.0)
                increment = loads.record()
            # Stretching is deformation: energy and distance off the fit.
            self._check(
                float(increment.nonrigid_kinetic_energy[0])
                > 1e-3 * float(increment.kinetic_energy[0]),
                "stretching carries kinetic energy beyond the rigid fit",
            )
            self._check(float(increment.nonrigid_displacement[0]) > 0.0, "stretching deforms")

    def test_coupling_bushing_load_contact_balance(self) -> None:
        """Check target loads against the solver's contact impulse."""
        cfg = assembly_configuration()
        with bonded_mesh(cfg) as mesh:
            x = np.asarray(mesh.coordinates)
            velocity = np.zeros_like(x)
            velocity[x[:, 2] < -1e-9, 2] = 50.0  # projectile towards the plate
            with redirect_stdout(io.StringIO()):
                solver = ExplicitSolver(
                    cfg,
                    mesh,
                    initial_velocity=np.ascontiguousarray(velocity.T).ravel(),
                    contact=True,
                    fixed_boundary=None,
                    maximum_dt=2e-9,
                    monitor=io.StringIO(),
                )
            groups = BushingLoads(
                solver, region_labels(mesh, {"flange": 0, "plate": 1}), ("flange", "plate")
            )
            for _ in range(40):
                with redirect_stdout(io.StringIO()):
                    solver.advance(1.0)
                groups.record()
            target = groups.arrays()["impulse"].sum(axis=(0, 1))
            contact = COMM.allreduce(np.asarray(solver.momentum.contact, dtype=float))
            self._check(abs(contact[2]) > 0.0, "the projectile did not reach the plate")
            scale = float(np.abs(contact).max())
            self._close(target, -contact, rtol=0.0, atol=1e-9 * scale)
            flange = groups.arrays()["impulse"][:, 0, 2].sum()
            self._check(flange > 0.0, "the bonded flange received no load")

    def test_coupling_bushing_load_removal_and_refusals(self) -> None:
        """Follow removed inertia; refuse fixed bushings and bad labels."""
        cfg = assembly_configuration()
        with bonded_mesh(cfg) as mesh:
            solver = self._bonded_solver(cfg, mesh)
            loads = BushingLoads(solver)
            with redirect_stdout(io.StringIO()):
                solver.advance(1.0)
            before = loads.record().mass[0]
            labels, _ = assembly_bushing_labels(solver)
            activity = solver.mass.inertia_cell.vec.NumPy()
            activity[labels == 0] = 0.5
            with redirect_stdout(io.StringIO()):
                solver.advance(1.0)
            self._close(loads.record().mass[0], 0.5 * before, rtol=1e-14)
            activity[labels == 0] = 1.0
            with self.assertRaises(RuntimeError):
                loads.record()
            # A fully inactive share has no impulse and no rigid state.
            with redirect_stdout(io.StringIO()):
                solver.advance(1.0)
            activity[labels == 0] = 0.0
            inactive = loads.record()
            activity[labels == 0] = 1.0
            self._close(inactive.mass, [0.0])
            self._close(inactive.centre, loads.reference_centre)
            self._close(inactive.rotation, np.eye(3)[None])
            self._close(inactive.force, np.zeros((1, 3)))
            self._close(inactive.moment, np.zeros((1, 3)))
            for axis in ([1, 0], [0, 0, 0], [np.nan, 0, 0]):
                with self.assertRaises(ValueError):
                    BushingLoads(solver, axes=axis)
            with self.assertRaises(ValueError):
                BushingLoads(solver, np.zeros(2, dtype=np.int64), ("a",))
            with self.assertRaises(ValueError):
                BushingLoads(solver, labels)
            fixed = self._bonded_solver(cfg, mesh, boundary="flange_top")
            with self.assertRaises(ValueError):
                BushingLoads(fixed)
        stub = cast(ExplicitSolver, SimpleNamespace(cfg=configuration()))
        with self.assertRaises(ValueError):
            assembly_bushing_labels(stub)

    def test_coupling_record_retry(self) -> None:
        """Keep the previous state when a single rank fails to observe."""
        cfg = assembly_configuration()
        with bonded_mesh(cfg) as mesh, redirect_stdout(io.StringIO()):
            solver = self._bonded_solver(cfg, mesh)
            labels, names = assembly_bushing_labels(solver)
            with self.assertRaises(ValueError):
                BushingLoads(solver, labels, ("../bad",))
            if COMM.size > 1:
                with self.assertRaises(ValueError):
                    BushingLoads(solver, labels, names if COMM.rank else ("other",))
            retry = BushingLoads(solver, axes=[0, 0, 2])
            control = BushingLoads(solver)
            with self.assertRaises(RuntimeError):
                retry.record()
            solver.advance(1.0)
            control.record()
            fault = patch("imppy.coupling._rigid_fit", side_effect=RuntimeError("fit failed"))
            with fault if COMM.rank == COMM.size - 1 else nullcontext():
                with self.assertRaisesRegex(RuntimeError, "fit failed"):
                    retry.record()
            self.assertFalse(retry.records)
            retry.record()
            solver.advance(1.0)
            control.record()
            retry.record()
            observed = retry.arrays()
            for name, values in control.arrays().items():
                self._close(observed[name], values, rtol=0.0, atol=0.0)
            solver.advance(1.0)
            solver.advance(1.0)
            with self.assertRaises(RuntimeError):
                retry.record()

    def test_coupling_driver_option(self) -> None:
        """Run the driver with --bushing-loads; refuse plate targets."""
        from imppy import driver
        from imppy.tools import bushing_loads as tool

        demo = ROOT / "demo/imppy/gmsh_dolfiny"
        with output_directory() as folder:

            def create_inputs() -> None:
                standard = json.loads((demo / "plate_projectile.json").read_text())
                standard.setdefault("geometry", {})["target"] = "assembly"
                standard["geometry"]["assembly"] = {
                    "centers": [[0.5 * MM, 0.5 * MM]],
                    "flange_radius": 0.8 * MM,
                    "shaft_radius": 0.2 * MM,
                }
                standard["parallel"] = {"use_mpi": COMM.size > 1}
                standard["execution"] = {"use_cpp": COMM.size > 1, "threads": 1}
                standard["time"]["t_end"] = 1e-9
                (folder / "case.json").write_text(json.dumps(standard))
                shutil.copy(demo / "plate_projectile.advanced.json", folder / "case.advanced.json")
                import gmsh

                gmsh.initialize(interruptible=False)
                gmsh.option.setNumber("General.Terminal", 0)
                try:
                    build_bonded_model(gmsh)
                    gmsh.write(str(folder / "bonded.msh"))
                finally:
                    gmsh.finalize()

            collective_io(COMM, "bonded driver inputs", create_inputs, root_only=True)
            pair = [
                "--config",
                str(folder / "case.json"),
                "--advanced-config",
                str(folder / "case.advanced.json"),
            ]

            diagnostics = io.StringIO()

            def run(name: str, *extra: str) -> int:
                with redirect_stdout(diagnostics), redirect_stderr(diagnostics):
                    return driver.main(
                        [
                            *pair,
                            "--mesh",
                            str(folder / "bonded.msh"),
                            "--fixed-boundary",
                            "bottom_outer",
                            "--output",
                            str(folder / name),
                            "--bushing-loads",
                            *extra,
                        ]
                    )

            self.assertEqual(run("run"), 0, diagnostics.getvalue())

            def verify() -> None:
                setup = json.loads((folder / "run" / "run_setup.json").read_text())
                self.assertIs(setup["command_line"]["bushing_loads"], True)
                arrays = tool.load(folder / "run" / "bushing_loads.npz")
                self.assertEqual(list(arrays["names"]), ["bushing_0"])
                self.assertGreater(len(arrays["time"]), 0)
                self.assertEqual(json.loads(str(arrays["metadata"]))["status"], "completed")

            collective_io(COMM, "bonded driver output", verify, root_only=True)
            if COMM.size > 1:
                # A mixed request must fail before entering the recorder.
                option = [] if COMM.rank == 0 else ["--bushing-loads"]
                with redirect_stderr(io.StringIO()):
                    code = driver.main([*pair, "--output", str(folder / "mixed"), *option])
                self._check(code == 2 and not (folder / "mixed").exists(), "mixed recorder flags")

                return
            with self.assertRaises(SystemExit) as stopped:
                run("stop", "--wall-limit", "1e-12")
            self.assertEqual(stopped.exception.code, 124)
            stopped_loads = tool.load(folder / "stop" / "bushing_loads.npz")
            self.assertEqual(stopped_loads["impulse"].shape, (0, 1, 3))
            self.assertEqual(json.loads(str(stopped_loads["metadata"]))["status"], "interrupted")
            with patch("imppy.output.RunOutput.step", side_effect=RuntimeError("output failed")):
                with self.assertRaisesRegex(RuntimeError, "output failed"):
                    run("partial")
                partial = tool.load(folder / "partial" / "bushing_loads.npz")
                self.assertEqual(len(partial["time"]), 1)
                info = json.loads(str(partial["metadata"]))
                self.assertEqual((info["status"], info["accepted_steps"]), ("aborted", 1))
                with patch.object(BushingLoads, "save", side_effect=OSError("archive failed")):
                    with self.assertRaisesRegex(RuntimeError, "output failed"):
                        run("double")
                status = json.loads((folder / "double" / "run_status.json").read_text())
                self.assertIn("archive failed", status["bushing_loads_error"])
                self.assertEqual(status["status"], "ABORTED_ERROR")
            plate = [
                "--config",
                str(demo / "plate_projectile.json"),
                "--advanced-config",
                str(demo / "plate_projectile.advanced.json"),
            ]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                refused = driver.main([*plate, "--output", str(folder / "no"), "--bushing-loads"])
            self.assertEqual(refused, 2)

    def test_coupling_bushing_load_file(self) -> None:
        """Write, read back and export the load file."""
        import dolfinx

        from imppy.loads import BushingLoads as LoadHistory
        from imppy.loads import assign_vertex_values
        from imppy.tools import bushing_loads as tool

        cfg = assembly_configuration()
        with bonded_mesh(cfg) as mesh, output_directory() as folder:
            solver = self._bonded_solver(cfg, mesh)
            loads = BushingLoads(solver)
            for _ in range(3):
                with redirect_stdout(io.StringIO()):
                    solver.advance(1.0)
                loads.record()
            path = loads.write(folder / "loads.npz", metadata=dict(case="bonded"))
            COMM.barrier()
            arrays = tool.load(Path(path))
            received = LoadHistory.read(path)
            self._check(received.names == loads.names, "archived bushing order")
            self._check(received.metadata["recorded_steps"] == 3, "recorded increments")
            for record, moment in zip(
                loads.records, received.moment_about(np.zeros(3)), strict=True
            ):
                self._close(record.moment_about(np.zeros(3)), moment, rtol=1e-14)
            for name, values in loads.arrays().items():
                self._close(arrays[name], values, rtol=0.0, atol=0.0)
                self._close(getattr(received, name), values, rtol=0.0, atol=0.0)
            self._check(list(arrays["names"]) == ["bushing_0"], "names round trip")

            # Place one measured force on a shared core vertex. The owner
            # contributes once, and every ghost must see the same value.
            cube = dolfinx.mesh.create_unit_cube(COMM, 2, 2, 2)
            space = dolfinx.fem.functionspace(cube, ("P", 1, (3,)))
            field = dolfinx.fem.Function(space)
            point, force = np.zeros((1, 3)), received.force[-1]
            self._check(np.any(force), "a nonzero force is needed to verify transfer")
            assign_vertex_values(field, point, force)
            nodal = field.x.array.reshape(-1, 3)
            owned = space.dofmap.index_map.size_local
            self._close(COMM.allreduce(nodal[:owned].sum(axis=0)), force[0])
            at_origin = np.linalg.norm(space.tabulate_dof_coordinates(), axis=1) < 1e-14
            self._close(nodal, at_origin[:, None] * force)
            if COMM.size > 1:
                with self.assertRaisesRegex(ValueError, "must agree"):
                    assign_vertex_values(field, point, force + COMM.rank)
                self._close(nodal, at_origin[:, None] * force)

            def export() -> None:
                written = tool.export_csv(arrays, folder / "csv")
                table = np.loadtxt(written[0], delimiter=",", skiprows=1, ndmin=2)
                assert table.shape == (3, 26)
                np.testing.assert_allclose(table[:, 9:12], arrays["impulse"][:, 0], rtol=1e-9)
                text = tool.summary(arrays)
                assert "bushing_0" in text and "3 increments" in text
                with redirect_stdout(io.StringIO()):
                    assert tool.main([str(path), "--csv", str(folder / "cli")]) == 0
                assert (folder / "cli" / "bushing_0.csv").exists()
                with self.assertRaises(ValueError):
                    tool.export_csv({**arrays, "names": np.array(["../escape"])}, folder / "csv")
                assert not (folder / "escape.csv").exists()
                original = path.read_bytes()
                with patch("numpy.savez", side_effect=OSError("short write")):
                    with self.assertRaisesRegex(OSError, "short write"):
                        loads.save(path)
                assert path.read_bytes() == original

            collective_io(COMM, "load file export", export, root_only=True)
            empty = BushingLoads(solver)
            self._check(empty.arrays()["impulse"].shape == (0, 1, 3), "empty history")
            empty.write(folder / "empty.npz")
            blank = tool.load(folder / "empty.npz")
            self._check("0 increments" in tool.summary(blank), "empty load summary")
            self._check(len(LoadHistory.read(folder / "empty.npz").time) == 0, "empty archive")
