"""Mesh generation and distributed graph partitioning."""

import io
import unittest
from contextlib import redirect_stdout
from dataclasses import replace

import numpy as np
from _feature_support import FeatureCase
from _mesh_fixture import COMM, configuration, mesh_fixture, output_directory
from mpi4py import MPI

from imppy.geometry.generate import generate_impact_mesh
from imppy.geometry.mesh import CellTable, GlobalMeshData, GmshMesh


class GeometryFeatureTests(FeatureCase):
    """Mesh generation and distributed graph partitioning."""

    def test_partition_material_inventory(self) -> None:
        """Costs and class weights require one material per global cell."""
        from imppy.fem.partition import gp_costs, partition_class_weights

        cfg = configuration()
        cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
        block = CellTable(
            "tetrahedron", cells, np.array([1, 0]), np.array([1, 2]), np.array([3, 4])
        )
        mesh = GlobalMeshData(
            np.vstack((np.zeros(3), np.eye(3), np.ones(3))),
            np.arange(1, 6),
            (block,),
            (),
            {"plate": (3, 3), "bullet": (3, 4)},
        )
        # A malformed inventory on one rank must be rejected everywhere,
        # before any distributed mesh or exchange is created.
        for invalid_mesh, reason in (
            (replace(mesh, cell_blocks=()), "one volume cell"),
            (replace(mesh, coordinates=mesh.coordinates[:, :2]), "reference coordinates"),
        ):
            with self.assertRaisesRegex(RuntimeError, reason):
                GmshMesh(invalid_mesh if COMM.rank == COMM.size - 1 else mesh, COMM)
        costs = gp_costs(mesh, cfg)
        np.testing.assert_array_equal(costs, [1.0, 1.0])
        _, weights, _ = partition_class_weights(mesh, cfg, ("projectile",), 1, costs)
        np.testing.assert_array_equal(weights[:, 0], [1.0, 0.0])
        for invalid in (
            replace(block, material_tags=np.array([3])),
            replace(block, material_tags=np.array([3, 4, 3])),
            replace(block, material_tags=np.array([3, 5])),
            replace(block, global_cell_ids=np.array([1, 1])),
        ):
            bad = replace(mesh, cell_blocks=(invalid,))
            with self.assertRaises(ValueError):
                gp_costs(bad, cfg)
            with self.assertRaises(ValueError):
                partition_class_weights(bad, cfg, ("projectile",), 1, costs)

    @unittest.skipUnless(COMM.size > 1, "graph partitioning is run by check-features-mpi")
    def test_graph_partition(self) -> None:
        cfg = configuration(parallel=dict(partition="gp"), kernels=dict(use_cpp=True))
        with mesh_fixture(cfg=cfg) as mesh:
            self._check(
                mesh.partition_info["method"] == "metis-gp", "graph partitioner did not activate"
            )
            self._check(mesh.partition_info["coordinator_empty"], "coordinator owns physical cells")
            cells = COMM.allgather(mesh.element_ids.tolist())
            self._check(
                sorted(cell for rank in cells for cell in rank)
                == list(range(mesh.global_cell_count)),
                "graph partition lost or duplicated cells",
            )
            velocity = np.tile([2.0, -1.0, 3.0], (len(mesh.coordinates), 1))
            solver = self._solver(cfg, mesh, velocity=velocity.T.ravel())
            with redirect_stdout(io.StringIO()):
                solver.advance(1e-9)
            self._close(solver.displacement.values.T, 1e-9 * velocity, rtol=2e-12, atol=1e-19)
            momentum = solver.momentum.finalize(solver.velocity.vec.NumPy(), committed=True)
            self._check(momentum["passed"], "graph-partition translation momentum is not balanced")

    @unittest.skipUnless(COMM.size == 1, "serial CAD case is run by check-features")
    def test_configured_geometry(self) -> None:
        for target in ("plate", "assembly"):
            cfg = configuration(
                geometry=dict(
                    target=target,
                    plate_lx=0.012,
                    plate_ly=0.012,
                    plate_t=0.001,
                    bullet_r=0.0005,
                    l_bullet=0.001,
                    nose_len=0.001,
                    tip_r=0.00025,
                    nz_plate=2,
                    nr_bullet=2,
                    ntheta_bullet=8,
                    nz_cyl_bullet=2,
                    bullets_zones=[dict(x=-0.003, y=0.0, z=-1e-5), dict(x=0.003, y=0.0, z=-1e-5)],
                    h_outer_plate_factor=1.5,
                    refinement_zones=[
                        dict(x=-0.003, y=0.0, r_factor=1.5, h_factor=1.0),
                        dict(x=0.003, y=0.0, r_factor=1.5, h_factor=1.0),
                    ],
                ),
                assembly=dict(
                    flange_radius=0.002,
                    shaft_radius=0.001,
                    flange_thickness=0.001,
                    shaft_length=0.002,
                    centers=[[0.0, 0.0]],
                    nz_flange=1,
                    nz_shaft=2,
                    nz_pair_clearance=1,
                    n_shaft=3,
                    n_flange=3,
                ),
            )
            with output_directory() as folder:
                path = generate_impact_mesh(cfg, folder / "geometry.msh")
                with GmshMesh.read(path, MPI.COMM_SELF, cfg=cfg) as mesh:
                    names = {
                        name
                        for name, (dim, _) in mesh.physical_groups.items()
                        if dim == 3 and not name.startswith("projectile_instance_")
                    }
                    self.assertEqual(
                        names,
                        {"plate", "bullet"}
                        if target == "plate"
                        else {"plate", "flange", "shaft", "bullet"},
                    )
                    self.assertEqual(set(mesh.instance_ids[mesh.instance_ids >= 0]), {0, 1})
                    self.assertGreater(mesh.global_cell_count, 0)
