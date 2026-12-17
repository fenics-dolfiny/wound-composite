"""FEM interpolation and typed graph partitioning on this platform."""

import importlib
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import ufl
from _mesh_fixture import configuration, mesh_fixture, tensor_hex_vertices
from mpi4py import MPI

from imppy.config_layout import validate_environment
from imppy.fem import operators, partition
from imppy.fem.fields import NodalField
from imppy.fem.partition import _metis
from imppy.mpi.distributed import match_vertices, vertex_matcher


def test_tagged_mesh_inventory() -> None:
    from imppy.geometry.mesh import extract_gmsh

    # Scrambled node IDs, including an unused control point. The triangle
    # loop must survive conversion to the sorted volume-node numbering.
    model = Mock()
    nodes = np.array([50, 20, 90, 10, 30])
    model.mesh.getNodes.return_value = (nodes, np.eye(5, 3)[[2, 0, 4, 3, 1]], [])
    names = {(3, 1): "solid", (2, 2): ""}
    model.getPhysicalGroups.return_value = names.keys()
    model.getPhysicalName.side_effect = lambda dim, tag: names[dim, tag]
    model.getPhysicalGroupsForEntity.return_value = [1]
    model.getEntities.return_value = [(3, 7)]
    model.getEntitiesForPhysicalGroup.return_value = [8]
    blocks = {3: ([4], [[99]], [[10, 20, 30, 50]]), 2: ([2], [[12]], [[50, 10, 30]])}
    model.mesh.getElements.side_effect = lambda dim, tag: blocks[dim]
    mesh = extract_gmsh(model)
    nodes[0] = 20
    np.testing.assert_array_equal(mesh.node_tags, [10, 20, 30, 50])
    assert mesh.boundary_blocks[0].name == "physical_2_2"
    np.testing.assert_array_equal(mesh.boundary_blocks[0].cells, [[3, 0, 2]])
    with pytest.raises(ValueError, match="node inventory"):
        extract_gmsh(model)
    nodes[0] = 50
    for extra, groups, reason in (
        ({(3, 1): ""}, [1], "must have names"),
        ({(2, 2): "solid"}, [1], "ambiguous"),
        ({(3, 2): "other"}, [1, 2], "one named material"),
        ({(3, 2): "projectile_instance_0"}, [1, 2], "only bullet material"),
        ({(3, 2): "projectile_instance_2147483648"}, [1, 2], "int32"),
        (
            {(3, 2): "projectile_instance_0", (3, 3): "projectile_instance_1"},
            [1, 2, 3],
            "ambiguous projectile",
        ),
    ):
        with (
            patch.dict(names, extra),
            patch.object(model, "getPhysicalGroupsForEntity", return_value=groups),
            pytest.raises(ValueError, match=reason),
        ):
            extract_gmsh(model)

    for dim, invalid, reason in (
        (3, ([], [], []), "must be present"),
        (2, ([2], [[1]], [[10, 20, 30] * 2]), "element-tag"),
        (3, ([11], [[1]], [[]]), "volume type"),
        (3, ([4], [[0]], [[10, 20, 30, 50]]), "element-tag"),
        (3, ([4], [[1]], [[10, 20, 30, 60]]), "missing Gmsh node"),
        (2, ([2], [[1]], [[50, 10, 90]]), "not attached"),
        (2, ([9], [[1]], [[]]), "boundary type"),
        (2, ([2], [[1, 1]], [[10, 20, 30] * 2]), "duplicate element"),
        (3, ([4, 4], [[99]], [[10, 20, 30, 50]]), "zip"),
        (2, ([2], [[0]], [[10, 20, 30]]), "element-tag"),
    ):
        with patch.dict(blocks, {dim: invalid}), pytest.raises(ValueError, match=reason):
            extract_gmsh(model)


def test_mesh_startup_failure_precedes_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    from imppy.geometry import mesh

    extract = Mock(return_value=b"mesh")
    for failure in (ModuleNotFoundError(name="dependency"), OSError("ABI mismatch")):
        with (
            patch.object(importlib, "import_module", side_effect=failure),
            pytest.raises(RuntimeError, match="PETSc startup admission"),
        ):
            mesh.GmshMesh._from_root_reference(None, extract, cfg=None, refusal="startup")

    finalized = Mock()
    finalized.Sys.isFinalized.return_value = True
    with (
        patch.object(importlib, "import_module"),
        patch.dict(sys.modules, {"petsc4py.PETSc": finalized}),
        pytest.raises(RuntimeError, match="finalized"),
    ):
        mesh.GmshMesh._from_root_reference(MPI.COMM_SELF, extract, cfg=None, refusal="startup")
    extract.assert_not_called()

    # Reject oversized root metadata before building a mesh on any rank.
    monkeypatch.setattr(mesh, "_REFERENCE_LIMIT", 1)
    with pytest.raises(RuntimeError, match=r"startup: .*reference metadata"):
        mesh.GmshMesh._from_root_reference(MPI.COMM_SELF, extract, cfg=None, refusal="startup")
    extract.assert_called_once_with()


def test_vertex_matching_freezes_reference_ids() -> None:
    """Reusing a caller's ID buffer must leave prepared maps intact."""
    ids = np.array([3, 12, 8, 12, 99], dtype=np.int64)
    reference = np.array([12, 8], dtype=np.int64)
    match = vertex_matcher(reference)
    reference[:] = 0
    np.testing.assert_array_equal(match(ids), [-1, 0, 1, 0, -1])

    empty = np.empty(0, dtype=np.int64)
    match = vertex_matcher(empty)
    assert match_vertices(empty, ids).shape == (0,)
    np.testing.assert_array_equal(match_vertices(ids, empty), [-1] * len(ids))
    empty.resize(1, refcheck=False)
    empty[0] = 8
    np.testing.assert_array_equal(match(ids), [-1] * len(ids))
    np.testing.assert_array_equal(match_vertices(ids, empty), [-1, -1, 0, -1, -1])


def test_activity_mirror_distinguishes_projection_from_support() -> None:
    from imppy.fem.active_cells import ActiveCells
    from imppy.fem.fields import ArrayField

    values = np.array([0.75, 0.25])

    class Mirror(ArrayField):
        def Set(self, coefficient: object) -> None:
            if coefficient is not values:
                raise ValueError("unrecognized coefficient")
            self.vec.NumPy()[:] = np.mean(values)

    mirror = Mirror(np.full(3, np.nan))
    cells = ActiveCells(ArrayField(values), values, mirror)
    cells.array[0] = 0.5
    cells.sync_h1()
    np.testing.assert_array_equal(mirror.vec.NumPy(), 0.375)
    mask = np.array([True, False, True])
    cells.sync_h1(mask=mask)
    mask[:] = False
    for invalid in (mask[:2], mask.astype(float)):
        with pytest.raises(ValueError, match="physical support mask"):
            cells.sync_h1(mask=invalid)
    with pytest.raises(RuntimeError, match="projection failed") as failure:
        replace(cells, cf=1).sync_h1()
    assert isinstance(failure.value.__cause__, ValueError)
    replace(cells, h1=None).sync_h1()
    np.testing.assert_array_equal(mirror.vec.NumPy(), [1, 0, 1])


def test_quadrature_packer_requires_independent_permutation() -> None:
    from imppy.fem.assembly import _packed_coefficients, _quadrature_point_map

    swap = np.array([1, 0])
    shape = np.array([[0.75, 0.25], [0.25, 0.75]])
    weights = np.ones(2)
    np.testing.assert_array_equal(_quadrature_point_map(shape, weights, swap, 1e-14), swap)
    with pytest.raises(ValueError, match="weights"):
        _quadrature_point_map(shape, np.array([1.0, 0.5]), swap, 1e-14)
    with pytest.raises(ValueError, match="biject"):
        _quadrature_point_map(np.full_like(shape, 0.5), weights, swap, 1e-14)

    # A rejected pack must still clear all temporary tensor labels.
    fem, form, tensor = Mock(), Mock(), Mock()
    fem.pack_constants.return_value = np.empty(0)
    tensor.function_space.element.needs_dof_transformations = False
    values = tensor.x.array = np.zeros((2, 9))
    key = (fem.IntegralType.cell, 0)
    for result, reason in (
        ({}, "one packed cell"),
        ({key: np.zeros((2, 9))}, "layout"),
        ({key: np.ones((2, 9))}, "biject"),
        ({key: values}, "independent storage"),
    ):
        fem.pack_coefficients.return_value = result
        with pytest.raises(ValueError, match=reason):
            _packed_coefficients(fem, form, tensor, swap, swap, 2, 2, 1)
        np.testing.assert_array_equal(values, 0)


def test_reference_quadrature_domain_and_measure() -> None:
    for kind, volume in (("tetrahedron", 1 / 6), ("prism", 0.5), ("hexahedron", 1.0)):
        centroid = operators.standard_rule(kind, 0)
        higher = operators.standard_rule(kind)
        np.testing.assert_allclose(higher.weights @ higher.points, volume * centroid.points[0])
        for points, weights, reason in (
            (centroid.points.ravel(), [volume], "nonempty"),
            (centroid.points, [np.nan], "finite"),
            (centroid.points, [-volume], "positive"),
            (centroid.points, [volume / 2], "reference volume"),
        ):
            with pytest.raises(ValueError, match=reason):
                operators.ReferenceRule(kind, points, weights)
        if kind != "hexahedron":
            with pytest.raises(ValueError, match="outside"):
                operators.ReferenceRule(kind, [[0.75, 0.75, 0.25]], [volume])
    with pytest.raises(ValueError, match="supported cells"):
        operators.ReferenceRule("triangle", [[0, 0, 0]], [0.5])
    with pytest.raises(ValueError, match="explicit"):
        operators.standard_rule("prism", 2)


def test_matrix_mass_across_chunk_boundary() -> None:
    """Each corner integrates to one quarter of its tetrahedron volume."""
    from imppy.fem.mass import _matrix_unit_rows

    cells = np.tile(np.arange(4), (1025, 1))
    cells[-1, 3] = 4
    mesh = Mock(batches=[operators.CellBatch("tetrahedron", cells)])
    geometry = Mock(reference_coordinates=np.vstack((np.zeros(3), np.eye(3), [0.0, 0.0, 2.0])))
    rows = _matrix_unit_rows(mesh, geometry)
    np.testing.assert_allclose(rows[:-1, :4], 1 / 24)
    np.testing.assert_allclose(rows[-1, :4], 1 / 12)
    np.testing.assert_array_equal(rows[:, 4:], 0)

    # A bad last chunk must reject the entire batch.
    cells[-1, 3] = 0
    with pytest.raises(ValueError, match="Jacobian"):
        _matrix_unit_rows(mesh, geometry)


def test_reference_cell_mapping_rejects_bad_connectivity() -> None:
    x = tensor_hex_vertices()
    kind = "hexahedron"
    rules = {kind: operators.standard_rule(kind)}
    for cells, reason in (
        ([list(range(7))], "vertex table"),
        ([list(range(1, 9))], "outside"),
        ([[0] * 8], "repeats"),
    ):
        with pytest.raises(ValueError, match=reason):
            operators.build_geometry(x, [operators.CellBatch(kind, np.array(cells))], rules)
    batch = operators.CellBatch(kind, np.arange(8)[None])
    with pytest.raises(ValueError, match="cell type"):
        operators.build_geometry(
            x, [batch], rules, mass_rules={kind: operators.standard_rule("prism")}
        )
    with pytest.raises(ValueError, match="shape"):
        operators.build_geometry(x.T, [batch], rules)


def test_operator_shape_and_range_limits() -> None:
    x = tensor_hex_vertices()
    kind = "hexahedron"
    batch = operators.CellBatch(kind, np.arange(8)[None])
    geo = operators.build_geometry(4 * x, [batch], {kind: operators.standard_rule(kind)})
    u = np.zeros(3 * len(x))
    sigma = np.eye(3)
    for rho in (-1.0, [1.0, 2.0], 1j):
        with pytest.raises(ValueError, match="reference density"):
            operators.lumped_mass(geo, rho)
    with pytest.raises(ValueError, match="component-major"):
        operators.deformation_gradient(geo, u.reshape(3, -1))
    with pytest.raises(ValueError, match="Gauss point"):
        operators.integrate(geo, np.ones(geo.n_gp + 1))
    with pytest.raises(ValueError, match="cofactor"):
        operators.cofactor(sigma.ravel())
    with pytest.raises(ValueError, match="Piola stress"):
        operators.assemble_piola(geo, sigma[:2])
    with pytest.raises(ValueError, match="Cauchy stress"):
        operators.internal_force(geo, u, sigma[:2])
    with pytest.raises(ValueError, match="prepared cofactor"):
        operators.internal_force(geo, u, sigma, prepared_cofactor=sigma)

    # Finite inputs exceed binary64 after volume or area weighting.
    large = np.finfo(float).max
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(FloatingPointError, match="lumped mass"):
            operators.lumped_mass(geo, large)
        with pytest.raises(FloatingPointError, match="reference integral"):
            operators.integrate(geo, np.full(geo.n_gp, large))
        with pytest.raises(FloatingPointError, match="internal force"):
            operators.assemble_piola(geo, large * sigma)
        with pytest.raises(FloatingPointError, match="cofactor"):
            operators.cofactor(large * sigma)


def test_affine_virtual_work() -> None:
    """Compare both stress measures with unit-cube tractions."""
    x = tensor_hex_vertices()
    batch = operators.CellBatch("hexahedron", np.arange(8)[None])
    geo = operators.build_geometry(
        x, [batch], {batch.cell_type: operators.standard_rule(batch.cell_type)}
    )
    mapped = x @ np.array([[2, 0, 0], [1, 3, 0], [0, 0, 1]])
    u = (mapped - x).T.ravel()
    f, j, inverse, grad = operators.current_geometry(geo, u)
    np.testing.assert_allclose(j, 6)
    identity = np.broadcast_to(np.eye(3), f.shape)
    np.testing.assert_allclose(f @ inverse, identity, atol=1e-14)
    np.testing.assert_allclose(mapped.T @ grad, identity, atol=1e-14)
    np.testing.assert_allclose(operators.integrate(geo, f, activity=[0.5]), f[0] / 2, atol=1e-14)
    np.testing.assert_allclose(operators.lumped_mass(geo, 8), 1)

    sigma = np.diag([2.0, 3.0, 1.0])
    cof = np.array([[3.0, 0, 0], [-1.0, 2.0, 0], [0, 0, 6.0]])
    piola = sigma @ cof
    expected = (piola @ (2 * x - 1).T).ravel() / 4
    np.testing.assert_allclose(operators.assemble_piola(geo, piola), expected)
    np.testing.assert_allclose(operators.internal_force(geo, u, sigma), expected)

    # Only deleted cells may retain stale tensors.
    with pytest.raises(ValueError, match="nonpositive"):
        operators.current_geometry(geo, (-2 * x).T.ravel())
    stale = np.full_like(f, np.nan)
    np.testing.assert_array_equal(operators.assemble_piola(geo, stale, activity=[0]), 0)
    np.testing.assert_array_equal(
        operators.internal_force(geo, u, stale, activity=[0], prepared_cofactor=stale), 0
    )
    with pytest.raises(ValueError, match="Piola stress"):
        operators.assemble_piola(geo, stale)
    with pytest.raises(ValueError, match="Cauchy stress"):
        operators.internal_force(geo, u, stale)
    with pytest.raises(ValueError, match="prepared cofactor"):
        operators.internal_force(geo, u, sigma, prepared_cofactor=stale)


class FemPortabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Per-rank COMM_SELF meshes require world-wide initialization
        # first.
        importlib.import_module("dolfinx")

    def test_mixed_affine_constant_and_aliased_donor_interpolation(self) -> None:
        with mesh_fixture(MPI.COMM_SELF, mixed=True) as mesh:
            field = NodalField(mesh, components=3, name="affine")
            expressions = {}
            for kind, piece in mesh.submeshes.items():
                point = ufl.SpatialCoordinate(piece.mesh)
                expressions[kind] = (
                    2.0 * point[0] - point[1] + 3.0,
                    point[1] + 4.0 * point[2],
                    7.0,
                )
            field.interpolate(expressions)
            x = mesh.coordinates.T
            expected = np.array([2 * x[0] - x[1] + 3.0, x[1] + 4 * x[2], np.full(x.shape[1], 7.0)])
            np.testing.assert_allclose(field.values, expected, rtol=0.0, atol=2e-14)
            field.push_functions()
            field.interpolate(
                {kind: tuple(functions) for kind, functions in field.functions.items()}
            )
            np.testing.assert_allclose(field.values, expected, rtol=0.0, atol=2e-14)

    def test_vector_interpolation_and_rejected_updates(self) -> None:
        import dolfinx

        with mesh_fixture(MPI.COMM_SELF) as mesh:
            with self.assertRaisesRegex(ValueError, "positive component"):
                NodalField(mesh, components=0)
            field = NodalField(mesh)
            by_type = {
                kind: ufl.SpatialCoordinate(piece.mesh) for kind, piece in mesh.submeshes.items()
            }
            # Exercise the DOLFINx fallback with a vector expression
            # and with existing scalar coefficients.
            with patch.object(dolfinx, "has_petsc", False):
                field.interpolate(by_type)
                np.testing.assert_allclose(field.values, mesh.coordinates.T, atol=1e-16)
                field.interpolate(field.functions)
            expected = field.values.copy()
            with self.assertRaisesRegex(ValueError, "each cell type"):
                field.interpolate({})
            for bad, reason in (
                (1.0, "count"),
                ((1.0, 2.0, np.inf), "finite"),
                ((1.0, 2.0, ufl.as_vector([1.0, 2.0])), "scalar"),
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    field.interpolate(dict.fromkeys(mesh.submeshes, bad))
                np.testing.assert_array_equal(field.values, expected)
            with self.assertRaisesRegex(KeyError, "unknown physical boundary"):
                mesh.boundary_nodes("missing")

    def test_incompatible_shared_traces_preserve_physical_values(self) -> None:
        with mesh_fixture(MPI.COMM_SELF, mixed=True) as mesh:
            field = NodalField(mesh, components=1)
            field.values[:] = 13.0
            with self.assertRaises(ValueError):
                field.interpolate({kind: float(index) for index, kind in enumerate(mesh.submeshes)})
            np.testing.assert_array_equal(field.values, 13.0)

    def test_partition_costs_in_global_cell_order(self) -> None:
        cfg = configuration(MPI.COMM_SELF)
        with mesh_fixture(MPI.COMM_SELF, mixed=True) as mesh:
            assert mesh.reference is not None
            # One-point costs use full-rule counts for PRISM6, TET4, HEX8.
            for order in (0, 1):
                case = replace(cfg, model=replace(cfg.model, irs_order=order))
                np.testing.assert_array_equal(partition.gp_costs(mesh.reference, case), [6, 1, 8])

    def test_partition_inventory_and_class_admission(self) -> None:
        cfg = configuration(MPI.COMM_SELF)
        with mesh_fixture(MPI.COMM_SELF) as mesh:
            ref = mesh.reference
            assert ref is not None
            first, *rest = ref.cell_blocks
            for block, reason in (
                (replace(first, cells=first.cells.astype(float)), "linear cells"),
                (replace(first, cells=np.zeros_like(first.cells)), "repeated vertex"),
                (
                    replace(first, global_cell_ids=first.global_cell_ids + ref.cell_count),
                    "unique and dense",
                ),
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    partition.partition_reference(replace(ref, cell_blocks=(block, *rest)), 1)

            local = replace(
                cfg,
                contact=replace(cfg.contact, surf_all=False),
                parallel=replace(
                    cfg.parallel,
                    partition="gp",
                    partition_classes="contact_faces,impact_zone",
                    partition_focus_radius=0.0,
                ),
            )
            p = local.parallel
            for invalid, reason in (
                (replace(p, partition="unknown"), "partition policy"),
                (
                    replace(p, partition="dolfinx", partition_edges="shared_vertices"),
                    "GP partition",
                ),
                (replace(p, partition_focus_weight=2), "both cost factors"),
                (replace(p, partition_focus_radius=np.nan), "focus/front costs"),
                (replace(p, partition_bullet_front=1), "cost above one"),
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    partition.partition_reference(ref, 1, replace(local, parallel=invalid))
            with self.assertRaisesRegex(ValueError, "one cell per worker"):
                partition.partition_reference(ref, ref.cell_count + 1, local)
            plan = partition.partition_reference(ref, 1, local)
            assert plan.class_report is not None
            self.assertEqual(plan.class_report["classes"], [])
            self.assertEqual(
                [x["name"] for x in plan.class_report["dropped"]], ["contact_faces", "impact_zone"]
            )
            self.assertEqual(plan.class_report["edge_cut"], 0)
            for names, cost in (
                (("impact_zone", "impact_zone"), [1.0, 1.0]),
                (("impact_zone",), [1.0, np.nan]),
            ):
                with self.assertRaises(ValueError):
                    partition.partition_class_weights(ref, local, names, 1, cost)

    def test_layered_partition_loads(self) -> None:
        cfg = configuration(
            MPI.COMM_SELF,
            kernels=dict(use_cpp=True),
            parallel=dict(
                use_mpi=True,
                partition="gp",
                partition_focus_radius=1.0,
                partition_classes="projectile,contact_faces,impact_zone",
            ),
        )
        with mesh_fixture(MPI.COMM_SELF, layered_plate=True) as mesh:
            ref = mesh.reference
            assert ref is not None
            # A projectile cell and three bricks with 5, 4, 5 outer faces.
            with patch.object(partition, "_metis") as metis:
                assign = metis.return_value.partition
                assign.return_value = (np.array([0, 1, 0, 0], dtype=np.int32), 1)
                plan = partition.partition_reference(ref, 2, cfg)
                classes = assign.call_args.kwargs["classes"]
                np.testing.assert_array_equal(classes, [[0, 0], [5, 8], [4, 8], [5, 8]])
                assign.return_value = (np.zeros(4, dtype=np.int32), 0)
                with self.assertRaisesRegex(RuntimeError, "empty worker"):
                    partition.partition_reference(ref, 2, cfg)
            report = plan.class_report
            assert report is not None
            self.assertEqual([item["name"] for item in report["dropped"]], ["projectile"])
            self.assertEqual(
                report["class_loads"], {"contact_faces": [9, 5], "impact_zone": [16, 8]}
            )
            np.testing.assert_allclose(report["limits"], [1 + 10 / 14, 1 + 2 / 3])
            np.testing.assert_array_equal(plan.loads, [24, 8])
            # The projectile centroid is 0.5 mm behind its front.
            for depth, cost in ((0.0004, 8), (0.0006, 24)):
                weights = replace(
                    cfg.parallel,
                    partition_classes="",
                    partition_focus_weight=2,
                    partition_bullet_weight=3,
                    partition_bullet_front=depth,
                )
                costs = partition.gp_costs(ref, replace(cfg, parallel=weights))
                np.testing.assert_array_equal(costs, [cost, 16, 16, 16])

    def test_metis_graph_and_class_partition(self) -> None:
        rows = [np.arange(index, index + 4) for index in range(4)]
        owner = _metis()
        with self.assertRaises(ValueError):
            owner.pointer(np.arange(8, dtype=owner.dtype)[::2])
        with self.assertRaises(ValueError):
            owner.pointer(
                np.arange(4, dtype=np.int64)
                if owner.dtype == np.int32
                else np.arange(4, dtype=np.int32)
            )
        for size, workers, costs, reason in (
            (7, 5, np.ones(4), "one cell per worker"),
            (7, 2, np.zeros(4), "positive finite cost"),
            (7, 2, np.full(4, 1e308), "total cost"),
            (2**64, 2, np.ones(4), "index/weight range"),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                owner.partition(rows, size, costs, workers, True)

        lib = owner.library
        for routine, reason in (
            ("METIS_SetDefaultOptions", "initialization failed"),
            ("METIS_MeshToDual", "graph construction failed"),
        ):
            with (
                patch.object(lib, routine, return_value=-1),
                self.assertRaisesRegex(RuntimeError, reason),
            ):
                owner.partition(rows, 7, np.ones(4), 2, True)
        # Release both graph arrays even when partitioning fails.
        with (
            patch.object(lib, "METIS_Free", wraps=lib.METIS_Free) as free,
            patch.object(lib, "METIS_PartGraphKway", return_value=-1),
            self.assertRaisesRegex(RuntimeError, "weighted work partition"),
        ):
            owner.partition(rows, 7, np.ones(4), 2, True)
        self.assertEqual(free.call_count, 2)
        plain = owner.partition(rows, 7, np.ones(4), 2, True)
        if not isinstance(plain, np.ndarray):
            self.fail("unweighted partition must return the owner array")
        self.assertEqual(plain.dtype, np.dtype("int32"))
        self.assertEqual(set(plain), {0, 1})
        classes = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        with (
            patch.object(owner, "real_dtype", np.dtype("float32")),
            self.assertRaisesRegex(ValueError, "real ABI"),
        ):
            owner.partition(
                rows,
                7,
                np.ones(4),
                2,
                True,
                classes=classes,
                tolerances=[np.nextafter(1.0, 2.0), 2.0],
            )
        result = owner.partition(
            rows, 7, np.ones(4), 2, True, classes=classes, tolerances=[2.0, 2.0]
        )
        if not isinstance(result, tuple):
            self.fail("class partition must report owners and the cut")
        assignment, cut = result
        self.assertEqual(set(assignment), {0, 1})
        self.assertGreaterEqual(cut, 0)
        self.assertLessEqual(cut, 9)

        for invalid, bounds, reason in (
            (None, [2.0], "require classes"),
            (classes, [2.0, 1.0], "above one"),
            (np.zeros_like(classes), [2.0, 2.0], "class totals"),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                owner.partition(rows, 7, np.ones(4), 2, True, classes=invalid, tolerances=bounds)
        for weights in ([0.0, 0.0], [-1.0, 2.0], [np.inf, 1.0], [1e308, 1e308]):
            with self.assertRaises(ValueError):
                partition.partition_class_tolerance(weights, 2)

    def test_reference_hex_vertex_orderings(self) -> None:
        from _mesh_fixture import gmsh_hex_vertices

        expected = np.array(
            [
                (0, 0, 0),
                (1, 0, 0),
                (1, 1, 0),
                (0, 1, 0),
                (0, 0, 1),
                (1, 0, 1),
                (1, 1, 1),
                (0, 1, 1),
            ],
            dtype=float,
        )
        for factory, order in (
            (tensor_hex_vertices, [0, 1, 3, 2, 4, 5, 7, 6]),
            (gmsh_hex_vertices, list(range(8))),
        ):
            with self.subTest(order=factory.__name__):
                vertices = factory()
                self.assertEqual(vertices.dtype, np.dtype("float64"))
                np.testing.assert_array_equal(vertices, expected[order])
                self.assertFalse(np.shares_memory(vertices, factory()))
                vertices[0] = 9.0
                np.testing.assert_array_equal(factory(), expected[order])


class MetisDiscoveryTests(unittest.TestCase):
    """METIS prefix search and ABI resolution without installed METIS."""

    # The configured-header form used by PETSc's METIS: both widths are
    # defined in each branch of an #ifdef whose macro the header leaves
    # unset.
    CONDITIONAL_HEADER = (
        "/* #undef METIS_USE_LONGINDEX */\n"
        "#ifdef METIS_USE_LONGINDEX\n#define IDXTYPEWIDTH 64\n#else\n#define "
        "IDXTYPEWIDTH 32\n#endif\n"
        "/* #undef METIS_USE_DOUBLEPRECISION */\n"
        "#ifdef METIS_USE_DOUBLEPRECISION\n#define REALTYPEWIDTH 64\n#else\n#define "
        "REALTYPEWIDTH 32\n#endif\n"
        "#define METIS_VER_MAJOR 5\n#define METIS_VER_MINOR 1\n"
    )

    def prefix(self, folder: str) -> Path:
        prefix = Path(folder)
        (prefix / "include").mkdir()
        (prefix / "lib").mkdir()
        (prefix / "include/metis.h").write_text(self.CONDITIONAL_HEADER)
        (prefix / "lib/libmetis.so").write_bytes(b"")
        return prefix

    def test_explicit_prefix_replaces_search(self) -> None:
        with patch.dict(
            os.environ, {"IMPY_METIS_PREFIX": "/opt/metis", "PETSC_DIR": "/p", "PETSC_ARCH": "a"}
        ):
            self.assertEqual(partition._metis_prefixes(), (Path("/opt/metis"),))

    def test_petsc_installation_follows_python_prefix(self) -> None:
        with patch.dict(os.environ, {"PETSC_DIR": "/p", "PETSC_ARCH": "arch"}):
            os.environ.pop("IMPY_METIS_PREFIX", None)
            self.assertEqual(partition._metis_prefixes(), (Path(sys.prefix), Path("/p/arch")))

    def test_multiple_petsc_architectures_are_not_a_prefix(self) -> None:
        with patch.dict(os.environ, {"PETSC_DIR": "/p", "PETSC_ARCH": "real:complex"}):
            os.environ.pop("IMPY_METIS_PREFIX", None)
            self.assertEqual(partition._metis_prefixes(), (Path(sys.prefix),))

    def test_metis_prefix_is_an_accepted_runtime_variable(self) -> None:
        validate_environment({"IMPY_METIS_PREFIX": "/opt/metis"}, {})

    def test_incomplete_metis_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as outside:
            prefix = self.prefix(folder)
            with patch.object(partition, "_preprocessed_macros", return_value={}):
                with self.assertRaisesRegex(RuntimeError, "METIS_VER_MAJOR"):
                    partition._Metis(prefix)
            library = prefix / "lib/libmetis.so"
            moved = library.rename(Path(outside) / library.name)
            with patch.dict(os.environ, {"IMPY_METIS_PREFIX": folder}):
                with self.assertRaisesRegex(RuntimeError, "headers and library"):
                    _metis.__wrapped__()
                if os.name == "posix":
                    library.symlink_to(moved)
                    with self.assertRaisesRegex(RuntimeError, "must belong"):
                        _metis.__wrapped__()

    def test_preprocessor_resolves_configured_widths(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            macros = partition._preprocessed_macros(self.prefix(folder) / "include/metis.h")
        if macros is None:
            self.skipTest("no C preprocessor available")
        self.assertEqual((macros["IDXTYPEWIDTH"], macros["REALTYPEWIDTH"]), ("32", "32"))

    def test_conditional_widths_refused_without_preprocessor(self) -> None:
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(partition, "_preprocessed_macros", return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, "conditionally"):
                partition._Metis(self.prefix(folder))

    def test_preprocessor_exhaustion(self) -> None:
        with (
            patch.dict(os.environ, {"CC": "  "}),
            patch("shutil.which", side_effect=[None, "gcc", "clang"]),
            patch("subprocess.run", side_effect=[OSError(), Mock(returncode=1)]),
        ):
            self.assertIsNone(partition._preprocessed_macros(Path("metis.h")))

    def test_metis_header_abi(self) -> None:
        # Commented names must never shift the option slots.
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(partition, "_preprocessed_macros", return_value=None),
            patch("ctypes.CDLL") as load,
        ):
            prefix = self.prefix(folder)
            header = prefix / "include/metis.h"
            abi = (
                "#define METIS_VER_MAJOR 5\n#define METIS_VER_MINOR 1\n"
                "#define IDXTYPEWIDTH 64\n#define REALTYPEWIDTH 32\n#define METIS_NOPTIONS 40\n"
            )
            options = (
                "typedef enum { /* METIS_OPTION_OLD = 4 */ METIS_OPTION_SEED,\n"
                "METIS_OPTION_NUMBERING, // METIS_OPTION_OLD\n"
                "METIS_OPTION_CONTIG, METIS_OPTION_NCUTS } moptions_et;"
            )
            for text, reason in (
                ("", "METIS_VER_MAJOR"),
                (abi.replace("MAJOR 5", "MAJOR 4"), "C API"),
                (abi.replace("64", "16"), "index or real ABI"),
                (abi, "option enumeration"),
                (abi + options.replace("SEED,", "SEED = 1,"), "explicitly valued"),
                (abi + options.replace("NCUTS", "OTHER"), "METIS_OPTION_NCUTS"),
            ):
                header.write_text(text)
                with self.assertRaisesRegex(RuntimeError, reason):
                    partition._Metis(prefix)
            load.assert_not_called()
            header.write_text(abi + options)
            owner = partition._Metis(prefix)
            self.assertEqual(owner.options["METIS_OPTION_NCUTS"], 3)
            self.assertEqual(owner.pointer(np.arange(2, dtype=np.int64))[1], 1)


def test_import_rejects_mismatched_cells_and_scalar_vertices() -> None:
    from dolfinx import fem, mesh

    from imppy.geometry.mesh import GmshMesh

    with mesh_fixture() as source:
        ref = source.reference
        assert ref is not None
        (block,) = ref.cell_blocks
        space = Mock()
        space.dofmap.index_map.configure_mock(size_local=len(ref.coordinates), num_ghosts=0)
        space.dofmap.cell_dofs.side_effect = block.cells.__getitem__
        native = Mock()
        index = native.topology.index_map.return_value
        index.configure_mock(num_ghosts=0, size_local=2)
        native.topology.original_cell_index = np.arange(2)
        native.geometry.configure_mock(
            x=ref.coordinates,
            input_global_indices=np.arange(len(ref.coordinates)),
            dofmaps=[block.cells],
        )
        # Each probe changes one part of a two-cell import. A valid
        # coordinate table alone cannot establish the vertex mapping.
        with (
            patch.object(mesh, "create_mesh", return_value=native) as create,
            patch.object(fem, "functionspace", return_value=space),
        ):
            for owner, key, value, reason in (
                (index, "num_ghosts", 1, "ghost cells"),
                (native.topology, "original_cell_index", [0, 2], "original cell"),
                (native.geometry, "x", ref.coordinates + 1, "coordinates"),
                (native.geometry, "dofmaps", [block.cells[::-1]], "connectivity"),
                (space.dofmap, "cell_dofs", lambda i: block.cells[i, :-1], "layouts differ"),
                (space.dofmap, "cell_dofs", lambda i: block.cells[0], "aliases distinct"),
                (
                    space.dofmap.index_map,
                    "size_local",
                    len(ref.coordinates) + 1,
                    "no physical vertex",
                ),
            ):
                with patch.object(owner, key, value), pytest.raises(RuntimeError, match=reason):
                    GmshMesh(ref, MPI.COMM_SELF)
            partition = create.call_args.args[-1]
            for rank, size, n, ghost, reason in (
                (0, 2, 2, False, "communicator"),
                (0, 1, 2, True, "unexpected request"),
                (0, 1, 1, False, "root cell graph"),
                (1, 1, 1, False, "only the root"),
            ):
                with pytest.raises(ValueError, match=reason):
                    partition(Mock(rank=rank), size, Mock(num_nodes=n), ghosting=ghost)
