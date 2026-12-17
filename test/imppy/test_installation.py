"""Dependency, manufactured dynamics and MPI installation checks."""

import importlib
import io
import unittest
from contextlib import redirect_stdout

import numpy as np
from _mesh_fixture import configuration, mesh_fixture, output_directory, run
from mpi4py import MPI

from imppy.geometry.mesh import GmshMesh
from imppy.output import ParallelVTKHDFOutput, collective_io
from imppy.solver import ExplicitSolver

COMM = MPI.COMM_WORLD


class InstallationTests(unittest.TestCase):
    def test_dependencies_and_native_extensions(self) -> None:
        import dolfinx

        dependencies: tuple[str, ...] = ("dolfinx", "basix", "gmsh", "h5py", "mpi4py")
        if dolfinx.has_petsc:
            dependencies += ("dolfiny",)
        for name in dependencies:
            with self.subTest(package=name):
                importlib.import_module(name)
        for domain in ("contact", "constitutive", "regncontrol"):
            with self.subTest(native=domain):
                importlib.import_module("imppy." + domain + ".kernels").cpp_kernels(1)

    def _translation_and_output(self, mesh: GmshMesh, comm: MPI.Intracomm) -> None:
        import h5py

        cfg = configuration(comm)
        with redirect_stdout(io.StringIO()):
            solver = ExplicitSolver(
                cfg,
                mesh,
                fixed_boundary=None,
                contact=False,
                initial_velocity_expression=(2.0, -1.0, 3.0),
                maximum_dt=2e-8,
            )
        v0 = np.array([2.0, -1.0, 3.0])
        target = 1e-7
        with output_directory(comm) as folder:
            path = folder / "translation.vtkhdf"
            writer = ParallelVTKHDFOutput(path, mesh, gzip=0, asynchronous=comm.size > 1)
            try:
                for time in (0.0, target):
                    if time:
                        with redirect_stdout(io.StringIO()):
                            run(solver, target)
                    writer.append(
                        time,
                        point_fields={
                            "displacement": solver.displacement.values.T,
                            "node_id": mesh.vertex_ids.astype(float),
                        },
                        cell_fields={"cell_id": mesh.element_ids.astype(float)},
                    )
            finally:
                writer.close()
            collective_io(
                comm,
                "translation solution check",
                lambda: np.testing.assert_allclose(
                    solver.displacement.values.T,
                    np.broadcast_to(target * v0, mesh.coordinates.shape),
                    rtol=2e-12,
                    atol=1e-19,
                ),
            )
            momentum = solver.momentum.finalize(solver.velocity.vec.NumPy(), committed=True)
            self.assertTrue(momentum["passed"], momentum)

            def readback() -> None:
                with h5py.File(path, "r") as h:
                    r = h["VTKHDF"]
                    n = mesh.global_vertices
                    cells = mesh.global_cell_count
                    self.assertEqual(int(r["Steps"].attrs["NSteps"]), 2)
                    np.testing.assert_array_equal(r["Steps/Values"][:], [0.0, target])
                    np.testing.assert_array_equal(np.sort(r["Types"][:]), [10, 12, 13])
                    np.testing.assert_array_equal(r["Points"][:], mesh.reference.coordinates)  # type: ignore[union-attr]
                    for frame, time in enumerate((0.0, target)):
                        np.testing.assert_allclose(
                            r["PointData/displacement"][frame * n : (frame + 1) * n],
                            np.broadcast_to(time * v0, (n, 3)),
                            rtol=2e-12,
                            atol=1e-19,
                        )
                        np.testing.assert_array_equal(
                            r["PointData/node_id"][frame * n : (frame + 1) * n], np.arange(n)
                        )
                        np.testing.assert_array_equal(
                            r["CellData/cell_id"][frame * cells : (frame + 1) * cells],
                            np.arange(cells),
                        )

            collective_io(comm, "VTKHDF installed readback", readback, root_only=True)

    @unittest.skipUnless(COMM.size == 1, "serial case is run by check-install")
    def test_mixed_mesh_translation_and_visualization(self) -> None:
        with mesh_fixture(MPI.COMM_SELF, mixed=True) as mesh:
            self._translation_and_output(mesh, MPI.COMM_SELF)

    @unittest.skipUnless(COMM.size > 1, "run check-install-mpi with three ranks")
    def test_mpi_owner_and_ghost_values(self) -> None:
        with mesh_fixture(COMM, mixed=True) as mesh:
            all_ids = COMM.allgather(mesh.vertex_ids.tolist())
            factors = np.array(
                [
                    sum(rank + 1 for rank, ids in enumerate(all_ids) if int(gid) in ids)
                    for gid in mesh.vertex_ids
                ]
            )
            values = ((COMM.rank + 1) * (mesh.vertex_ids + 1)).astype(float)
            mesh.sum(values, components=1)
            mesh.forward(values, components=1)
            collective_io(
                COMM,
                "owner and ghost values",
                lambda: np.testing.assert_array_equal(values, (mesh.vertex_ids + 1) * factors),
            )
            # Installed paired reductions must also use the native MPI
            # callback.
            from imppy.mpi import distributed as ds

            plan = ds.MixedReduction(COMM, 2, 2)
            plan.sums[:] = [COMM.rank + 1.0, 0.25 * (COMM.rank + 1)]
            plan.maxima[:] = [-COMM.rank, float(COMM.rank)]
            before = ds.COMMUNICATION.mpi["Allreduce"]
            totals, maxima = ds.reduce_mixed(plan)
            expected = COMM.size * (COMM.size + 1) / 2
            collective_io(
                COMM,
                "installed mixed reduction",
                lambda: (
                    np.testing.assert_array_equal(totals, [expected, 0.25 * expected]),  # type: ignore[func-returns-value]
                    np.testing.assert_array_equal(maxima, [0.0, COMM.size - 1.0]),  # type: ignore[func-returns-value]
                ),
            )
            self.assertEqual(ds.COMMUNICATION.mpi["Allreduce"] - before, 1)
            self._translation_and_output(mesh, COMM)
