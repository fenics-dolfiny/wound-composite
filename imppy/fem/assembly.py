"""Compiled CG1 force assembly at the existing material quadrature samples.

The coefficients are physical first-Piola tensors supplied by the material
and damping owners. Each type mesh contributes only its owned-cell
partials; the driver retains the single physical-node MPI
assembly/publication.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from imppy.fem.operators import _activity, _basis
from imppy.fem.quadrature import integration_rule
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from typing import Protocol

    from dolfinx.fem import IntegralType
    from dolfinx.fem.forms import Form
    from dolfinx.fem.function import Function, FunctionSpace
    from dolfinx.la import Vector

    from imppy.fem.operators import Geometry, ReferenceRule
    from imppy.geometry.mesh import GmshMesh, Submesh

    _Coefficients = dict[tuple[IntegralType, int], npt.NDArray[np.float64]]

    class _ArrayAssembly(Protocol):
        """Fill the supplied array. The caller ignores the return value."""

        def __call__(
            self,
            values: npt.NDArray[np.float64],
            form: Form,
            /,
            *,
            constants: npt.NDArray[np.float64],
            coeffs: _Coefficients,
        ) -> object: ...


@dataclass(slots=True)
class _Part:
    physical_dofs: npt.NDArray[np.int64]
    coefficient: Function
    point_rows: npt.NDArray[np.int64]
    coefficients: _Coefficients
    constants: npt.NDArray[np.float64]
    form: Form
    vector: Vector


def _quadrature_point_map(
    shape: npt.NDArray[np.float64],
    quadrature_weights: npt.NDArray[np.float64],
    permutation: npt.NDArray[np.int64],
    allowance: float,
) -> npt.NDArray[np.int64]:
    """Prove the sample bijection for one reference-vertex permutation."""
    weights = np.empty_like(shape)
    weights[:, permutation] = shape
    distances = np.max(np.abs(weights[:, None, :] - shape[None, :, :]), axis=2)
    point_map = np.asarray(np.argmin(distances, axis=1), dtype=np.int64)
    # A singleton centroid has no second neighbour; its distance and
    # bijection checks below already establish the unique sample map.
    if (
        len(np.unique(point_map)) != len(shape)
        or np.any(distances[np.arange(len(shape)), point_map] > allowance)
        or (len(shape) > 1 and np.min(np.partition(distances, 1, axis=1)[:, 1]) <= 4 * allowance)
    ):
        raise ValueError("native quadrature does not biject to the material samples")
    if not np.array_equal(quadrature_weights, quadrature_weights[point_map]):
        raise ValueError("native cell permutation changes quadrature weights")
    return point_map


def _quadrature_rows(
    mesh: GmshMesh,
    geometry: Geometry,
    batch_index: int,
    shape: npt.NDArray[np.float64],
    quadrature_weights: npt.NDArray[np.float64],
) -> npt.NDArray[np.int64]:
    """Map native cells/samples to the canonical material point identity.

    Match reference basis weights after the exact vertex permutation,
    rather than comparing rounded physical coordinates. The small
    reference-table allowance covers Basix tabulation and stored IRS
    decimal roundoff only; a separated bijection is mandatory, so distinct
    material samples cannot be merged. No physical geometry or numerical
    force is altered.
    """
    batch = mesh.batches[batch_index]
    piece = mesh.submeshes[batch.cell_type]
    count = piece.mesh.topology.index_map(3).size_local
    if count != len(batch.cells) or piece.mesh.topology.index_map(3).num_ghosts:
        raise ValueError("compiled assembly needs exactly the declared owned cells")
    lookup = {tuple(sorted(cell)): row for row, cell in enumerate(batch.cells)}
    if len(lookup) != len(batch.cells):
        raise ValueError("compiled assembly has ambiguous physical cells")
    cell_offset = geometry.cell_slices[batch_index].start
    seen, rows = [], []
    point_maps: dict[
        tuple[int, ...], npt.NDArray[np.int64]
    ] = {}  # At most 64 maps, confined to this shape/weight table and call.
    allowance = 256 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(shape))))
    for native_cell in range(count):
        physical = piece.dof_to_physical[piece.space.dofmap.cell_dofs(native_cell)]
        canonical = lookup[tuple(sorted(physical))]
        seen.append(canonical)
        vertices = batch.cells[canonical]
        permutation = np.array(
            [int(np.flatnonzero(vertices == node)[0]) for node in physical], dtype=np.int64
        )
        indices = permutation.tolist()
        if sorted(indices) != list(range(len(vertices))):
            raise ValueError("native cell vertices do not biject to the material cell")
        key = tuple(indices)
        point_map = point_maps.get(key)
        if point_map is None:
            point_map = _quadrature_point_map(shape, quadrature_weights, permutation, allowance)
            if len(point_maps) < 64:
                try:
                    point_maps[key] = point_map
                except MemoryError:
                    pass  # Recompute later; optional reuse must not reject a valid map.
        start = geometry.gp_offsets[cell_offset + canonical]
        rows.extend(start + point_map)
    if sorted(seen) != list(range(len(batch.cells))):
        raise ValueError("native-to-material cell map is not a permutation")
    return np.asarray(rows, dtype=np.int64)


def _packed_coefficients(
    fem: ModuleType,
    form: Form,
    coefficient: Function,
    rows: npt.NDArray[np.int64],
    points: npt.NDArray[np.int64],
    n_gp: int,
    n_cells: int,
    n_points: int,
) -> tuple[_Coefficients, npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Qualify the provided packer's layout once, using exact labels.

    The quadrature element has identity DOF transformations. The public
    packer therefore gathers coefficient entries without arithmetic. Exact
    GP/component labels prove its entity ordering and component blocks;
    subsequent assembly supplies that same buffer explicitly. The symbolic
    Function remains the form's owner, not a second live material field.
    """
    if coefficient.function_space.element.needs_dof_transformations:
        raise ValueError("compiled force packing requires identity quadrature DOF transformations")
    if n_gp > (2**53 - 9) // 9:
        raise ValueError("compiled force point labels exceed exact binary64 integer range")
    constants = fem.pack_constants(form)
    if constants.dtype != np.float64 or constants.size:
        raise ValueError("compiled force form must have no mutable constants")
    values = coefficient.x.array.reshape(-1, 9)
    labels = 9 * points[:, None] + np.arange(9, dtype=np.int64) + 1
    try:
        values[rows] = labels
        coefficients = fem.pack_coefficients(form)
        if len(coefficients) != 1:
            raise ValueError("compiled force requires one packed cell integral")
        key, packed = next(iter(coefficients.items()))
        if (
            key[0] != fem.IntegralType.cell
            or packed.dtype != np.float64
            or packed.shape != (n_cells, 9 * n_points)
            or not packed.flags.c_contiguous
            or not packed.flags.writeable
            or not np.all(np.isfinite(packed))
            or np.any(packed < 1.0)
            or np.any(packed > 9 * n_gp)
        ):
            raise ValueError("compiled force packed coefficient layout is unsupported")
        codes = packed.reshape(-1, 9).astype(np.int64)
        packed_points = (codes[:, 0] - 1) // 9
        if (
            not np.array_equal(packed.reshape(-1, 9), codes)
            or not np.array_equal(codes, 9 * packed_points[:, None] + np.arange(9) + 1)
            or not np.array_equal(np.sort(packed_points), np.sort(points))
        ):
            raise ValueError("compiled force packer does not biject to material tensor samples")
        if np.shares_memory(packed, coefficient.x.array):
            raise ValueError("compiled force packed coefficients must have independent storage")
    finally:
        coefficient.x.array.fill(0.0)
    packed.fill(0.0)
    packed_points.setflags(write=False)
    constants.setflags(write=False)
    return coefficients, packed_points, constants


def _validate_force_geometry(
    mesh: GmshMesh, geometry: Geometry, rules: dict[str, ReferenceRule]
) -> list[npt.NDArray[np.float64]]:
    """Validate physical inputs and return the checked basis shapes."""
    with ds.collective_phase(mesh.comm, "compiled force input layout"):
        basis_shapes = []
        if geometry.n_vertices != len(mesh.vertex_ids) or geometry.n_cells != len(mesh.element_ids):
            raise ValueError("compiled force geometry belongs to another physical mesh")
        if not np.array_equal(geometry.reference_coordinates, mesh.coordinates):
            raise ValueError("compiled force geometry coordinates differ from the physical mesh")
        if len(geometry.cell_slices) != len(mesh.batches) or len(geometry.gp_slices) != len(
            mesh.batches
        ):
            raise ValueError("compiled force geometry batch layout differs from the physical mesh")
        cell_start = point_start = 0
        for index, batch in enumerate(mesh.batches):
            rule = rules[batch.cell_type]
            supported = (integration_rule(batch.cell_type, order) for order in (1, 2))
            if not any(
                np.array_equal(rule.points, expected.points)
                and np.array_equal(rule.weights, expected.weights)
                for expected in supported
            ):
                raise ValueError("compiled force requires the supported IRS1 or IRS2 rule")
            nc, nq = len(batch.cells), len(rule.weights)
            cells, points = (
                slice(cell_start, cell_start + nc),
                slice(point_start, point_start + nc * nq),
            )
            expected_cells = np.zeros((nc, geometry.maxn), dtype=np.int64)
            expected_cells[:, : batch.cells.shape[1]] = batch.cells
            if (
                geometry.cell_slices[index] != cells
                or geometry.gp_slices[index] != points
                or not np.array_equal(geometry.elverts[cells], expected_cells)
                or np.any(geometry.nvert[cells] != batch.cells.shape[1])
            ):
                raise ValueError(
                    "compiled force geometry connectivity differs from the physical mesh"
                )
            shape, _ = _basis(batch.cell_type, rule.points)
            expected_shape = np.zeros((nq, geometry.maxn))
            expected_shape[:, : batch.cells.shape[1]] = shape
            actual_shape = geometry.shapes[points].reshape(nc, nq, geometry.maxn)
            if (
                np.any(geometry.gp_counts[cells] != nq)
                or not np.array_equal(
                    geometry.gp_offsets[cell_start : cell_start + nc + 1],
                    point_start + nq * np.arange(nc + 1),
                )
                or not np.array_equal(
                    geometry.gp2el[points], np.repeat(np.arange(cell_start, cell_start + nc), nq)
                )
                or not np.array_equal(
                    actual_shape, np.broadcast_to(expected_shape, actual_shape.shape)
                )
                or not np.array_equal(
                    geometry.weights[points].reshape(nc, nq),
                    geometry.reference_jacobian[points].reshape(nc, nq) * rule.weights,
                )
            ):
                raise ValueError(
                    "compiled force geometry quadrature layout differs from the supplied rule"
                )
            cell_start += nc
            point_start += nc * nq
            basis_shapes.append(shape)
    return basis_shapes


def _sample_layout(
    mesh: GmshMesh,
    geometry: Geometry,
    index: int,
    space: FunctionSpace,
    coefficient: Function,
    shape: npt.NDArray[np.float64],
    rule: ReferenceRule,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return local material-point and quadrature-DOF maps."""
    batch = mesh.batches[index]
    piece = mesh.submeshes[batch.cell_type]
    if space.dofmap.index_map_bs != 9 or space.dofmap.index_map.num_ghosts:
        raise ValueError("unexpected owned quadrature tensor layout")
    if len(np.unique(piece.dof_to_physical)) != len(piece.dof_to_physical):
        raise ValueError("CG1 space aliases distinct physical nodal entries")
    points = _quadrature_rows(mesh, geometry, index, shape, rule.weights)
    n_cells = piece.mesh.topology.index_map(3).size_local
    by_cell = np.empty((n_cells, len(rule.points)), dtype=np.int64)
    for cell in range(n_cells):
        dofs = space.dofmap.cell_dofs(cell)
        if dofs.shape != (len(rule.points),) or dofs.dtype.kind not in "iu":
            raise ValueError("quadrature needs one integer DOF per material sample")
        by_cell[cell] = dofs
    rows = by_cell.ravel()
    unique = np.unique(rows)
    if (
        len(unique) != len(rows)
        or len(rows) * 9 != len(coefficient.x.array)
        or (len(unique) and (unique[0] != 0 or unique[-1] != len(rows) - 1))
    ):
        raise ValueError("quadrature tensor DOFs are not exclusively cell-owned")
    return rows, points


def _vector_physical_dofs(piece: Submesh, vector_space: FunctionSpace) -> npt.NDArray[np.int64]:
    """Validate the vector-CG1 bijection to physical nodes, with ghosts."""
    if vector_space.dofmap.index_map_bs != 3:
        raise ValueError("compiled force needs three components per CG1 node")
    index_map = vector_space.dofmap.index_map
    physical = np.full(index_map.size_local + index_map.num_ghosts, -1, dtype=np.int64)
    for cell in range(piece.mesh.topology.index_map(3).size_local):
        vector_rows = vector_space.dofmap.cell_dofs(cell)
        expected = piece.dof_to_physical[piece.space.dofmap.cell_dofs(cell)]
        if len(vector_rows) != len(expected):
            raise ValueError("scalar and vector CG1 vertex layouts differ")
        previous = physical[vector_rows]
        if np.any((previous >= 0) & (previous != expected)):
            raise ValueError("a vector CG1 block aliases distinct physical nodes")
        physical[vector_rows] = expected
    if np.any(physical < 0) or len(np.unique(physical)) != len(physical):
        raise ValueError("vector CG1 blocks do not biject to physical nodal entries")
    physical.setflags(write=False)
    return physical


class CompiledAssembly:
    """Cached DOLFINx linear forms for the selected IRS1/2 CG1 integration.

    IRS0 uses an integrated uniform gradient, which is a different operator
    from ordinary centroid evaluation; it deliberately stays with its
    existing table assembler. Construction is collective, evaluation is
    rank-local.
    """

    def __init__(self, mesh: GmshMesh, geometry: Geometry, rules: dict[str, ReferenceRule]) -> None:
        import basix.ufl
        import ufl
        from dolfinx import fem

        self.mesh, self.geometry, self._parts = mesh, geometry, []
        # Select the in-place overload once. The form overload allocates
        # a vector and takes a different set of positional arguments.
        self._assemble_vector: _ArrayAssembly = fem.assemble_vector.dispatch(np.ndarray)
        basis_shapes = _validate_force_geometry(mesh, geometry, rules)

        for index, batch in enumerate(mesh.batches):
            piece, rule = mesh.submeshes[batch.cell_type], rules[batch.cell_type]
            element = basix.ufl.quadrature_element(
                batch.cell_type, value_shape=(3, 3), points=rule.points, weights=rule.weights
            )
            space = fem.functionspace(piece.mesh, element)
            coefficient = fem.Function(space)
            with ds.collective_phase(mesh.comm, "compiled force sample layout"):
                rows, points = _sample_layout(
                    mesh, geometry, index, space, coefficient, basis_shapes[index], rule
                )

            # A blocked vector test field evaluates all three force
            # components in one cell integral and one coefficient pack. It
            # introduces no additional physical unknown or independent
            # interface state.
            vector_element = basix.ufl.element(
                "Lagrange",
                batch.cell_type,
                1,
                lagrange_variant=basix.LagrangeVariant.equispaced,
                shape=(3,),
                dtype=np.float64,
            )
            vector_space = fem.functionspace(piece.mesh, vector_element)
            with ds.collective_phase(mesh.comm, "compiled force vector layout"):
                physical = _vector_physical_dofs(piece, vector_space)
            test = ufl.TestFunction(vector_space)
            measure = ufl.Measure(
                "dx",
                domain=piece.mesh,
                metadata={
                    "quadrature_rule": "custom",
                    "quadrature_points": rule.points,
                    "quadrature_weights": rule.weights,
                },
            )
            form = fem.form(ufl.inner(coefficient, ufl.grad(test)) * measure)
            with ds.collective_phase(mesh.comm, "compiled force output layout"):
                vector = fem.create_vector(vector_space)
                coefficients, packed_points, constants = _packed_coefficients(
                    fem,
                    form,
                    coefficient,
                    rows,
                    points,
                    geometry.n_gp,
                    len(batch.cells),
                    len(rule.points),
                )
                self._parts.append(
                    _Part(
                        physical, coefficient, packed_points, coefficients, constants, form, vector
                    )
                )

    def assemble(
        self, piola: npt.ArrayLike, activity: npt.NDArray[np.float64] | None = None
    ) -> npt.NDArray[np.float64]:
        """Return positive internal-force partials; never perform MPI SUM.

        Inactive rows may retain nonfinite material state and are not read.
        Activity multiplies the physical tensor exactly once, as in the
        table assembler. The caller retains validation and failure/rollback
        ordering.
        """
        tensor = np.asarray(piola)
        if tensor.dtype.kind not in "fiu" or tensor.shape not in (
            (3, 3),
            (self.geometry.n_gp, 3, 3),
        ):
            raise ValueError("Piola stress must have shape (3,3) or (ngp,3,3)")
        tensor = np.broadcast_to(np.asarray(tensor, dtype=np.float64), (self.geometry.n_gp, 3, 3))
        active = _activity(self.geometry, activity)[self.geometry.gp2el]
        live = active > 0.0
        if not np.all(np.isfinite(tensor if np.all(live) else tensor[live])):
            raise ValueError("Piola stress on existing material must be finite")
        result = np.zeros((3, self.geometry.n_vertices))
        for part in self._parts:
            points = part.point_rows
            selected = live[points]
            all_selected = bool(np.all(selected))
            selected_points = points if all_selected else points[selected]
            # Compute before writing scratch: even an input view of a
            # packed buffer cannot be overwritten before its active values
            # are read.
            weighted = tensor[selected_points]  # Integer indexing owns a private gather.
            weighted *= active[selected_points, None, None]
            weighted = weighted.reshape(-1, 9)
            packed = next(iter(part.coefficients.values())).reshape(-1, 9)
            if all_selected:
                packed[:] = weighted
            else:
                packed[~selected] = 0.0
                packed[selected] = weighted
            values = part.vector.array
            values.fill(0.0)
            self._assemble_vector(
                values, part.form, constants=part.constants, coeffs=part.coefficients
            )
            # Native blocks are interleaved components of one CG1 node.
            # Ghosts still carry local owned-cell partials: only the
            # physical owner performs their SUM, never a second DOLFINx
            # scatter.
            result[:, part.physical_dofs] += values.reshape(-1, 3).T
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("compiled internal force is unrepresentable")
        return result.ravel()
