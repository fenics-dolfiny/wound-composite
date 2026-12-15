"""Reference-configuration FEM operators for vertex-based HEX8/WEDGE6/TET4.

Basix supplies the first-order basis: trilinear on hexahedra, a linear
triangle times a linear interval on wedges, and affine on tetrahedra.
Nodal vectors store all x components, then y, then z. Connectivity uses
Basix reference-vertex order; the mesh adapter owns MPI assembly.
Material quadrature is selected explicitly in fem.quadrature.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from basix.finite_element import FiniteElement

    from imppy.fem.assembly import CompiledAssembly
    from imppy.geometry.mesh import CellTable
    from imppy.regncontrol.distortion_control import DistortionReferenceTables

_VERTICES = {"tetrahedron": 4, "prism": 6, "hexahedron": 8}
_REFERENCE_VOLUME = {"tetrahedron": 1.0 / 6.0, "prism": 0.5, "hexahedron": 1.0}


def _readonly(value: npt.ArrayLike, dtype: npt.DTypeLike = None) -> npt.NDArray[Any]:
    array = np.array(value, dtype=dtype, copy=True, order="C")
    array.setflags(write=False)
    return array


def _real(value: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(name + " must contain real numbers")
    array = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(name + " must be finite")
    return array


@dataclass(frozen=True, slots=True)
class ReferenceRule:
    """One positive quadrature rule in Basix reference coordinates."""

    cell_type: str
    points: npt.NDArray[np.float64]
    weights: npt.NDArray[np.float64]

    def __init__(self, cell_type: str, points: npt.ArrayLike, weights: npt.ArrayLike) -> None:
        if cell_type not in _VERTICES:
            raise ValueError("supported cells are tetrahedron, prism and hexahedron")
        points = _real(points, "quadrature points")
        weights = _real(weights, "quadrature weights")
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or weights.shape != (len(points),)
            or not len(points)
        ):
            raise ValueError("quadrature needs nonempty (nq,3) points and (nq,) weights")
        if np.any(weights <= 0.0) or np.any(points < 0.0) or np.any(points > 1.0):
            raise ValueError(
                "quadrature needs positive weights and points inside the reference cell"
            )
        if cell_type == "tetrahedron" and np.any(points.sum(axis=1) > 1.0):
            raise ValueError("tetrahedron quadrature point is outside the reference cell")
        if cell_type == "prism" and np.any(points[:, :2].sum(axis=1) > 1.0):
            raise ValueError("prism quadrature point is outside the reference cell")
        volume = _REFERENCE_VOLUME[cell_type]
        if abs(float(weights.sum()) - volume) > 64 * np.finfo(float).eps * len(weights) * volume:
            raise ValueError("quadrature weights do not integrate the reference volume")
        object.__setattr__(self, "cell_type", cell_type)
        object.__setattr__(self, "points", _readonly(points))
        object.__setattr__(self, "weights", _readonly(weights))


def standard_rule(cell_type: str, order: int = 1) -> ReferenceRule:
    """Centroid (0) or positive reference rule (1).

    The degree-two rules have 4/6/8 points on tetrahedra/prisms/hexahedra.
    These rules also support mass integration. Production constitutive
    rules are in quadrature.py and use one point for linear tetrahedra. The
    ordered prism rule uses triangle edge midpoints rather than the
    interior degree-two rule: changing those samples changes material
    history on a nonaffine wedge. Higher-order rules must be supplied
    explicitly.
    """
    if cell_type not in _VERTICES or type(order) is not int or order not in (0, 1):
        raise ValueError("provide an explicit ReferenceRule for this cell/order")
    if order == 0:
        centre = {
            "tetrahedron": (0.25, 0.25, 0.25),
            "prism": (1.0 / 3.0, 1.0 / 3.0, 0.5),
            "hexahedron": (0.5, 0.5, 0.5),
        }[cell_type]
        return ReferenceRule(cell_type, [centre], [_REFERENCE_VOLUME[cell_type]])
    q = (0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0))
    if cell_type == "hexahedron":
        points = [(x, y, z) for x in q for y in q for z in q]
        weights = np.full(8, 1.0 / 8.0)
    elif cell_type == "prism":
        points = [(x, y, z) for z in q for x, y in ((0.0, 0.5), (0.5, 0.0), (0.5, 0.5))]
        weights = np.full(6, 1.0 / 12.0)
    else:
        a = (5.0 - np.sqrt(5.0)) / 20.0
        b = 1.0 - 3.0 * a
        points = [(b, a, a), (a, b, a), (a, a, b), (a, a, a)]
        weights = np.full(4, 1.0 / 24.0)
    return ReferenceRule(cell_type, points, weights)


@dataclass(frozen=True, slots=True)
class CellBatch:
    """Convenience batch; mesh adapters may supply the same attributes."""

    cell_type: str
    cells: np.ndarray


@dataclass(frozen=True, slots=True)
class Geometry:
    """Reference tables for owned cells and cell-major quadrature points.

    elverts is padded local-vertex connectivity; nvert gives true cell
    widths, and maxn is storage capacity. gp_counts, gp_offsets and gp2el
    define point counts, cell intervals and point-to-cell indices.
    shapes and gradN store basis values and reference-physical gradients
    [1/m] per point/vertex slot; padding contributes zero.

    weights are reference integration volumes [m^3] for the constitutive
    rule. volumes and nodal_unit_mass use the separate mass rule: cell
    volumes and per-cell nodal integration volumes, without density.
    build_geometry supplies read-only arrays; direct construction preserves
    the caller's supplied storage and requires the same layout contract.

    reference_points are physical reference positions [m], unlike the
    dimensionless natural coordinates in ReferenceRule.points.
    reference_jacobian stores the reference-map determinant at those
    samples [m^3], not the deformation volume ratio det(F).
    """

    reference_coordinates: np.ndarray
    elverts: np.ndarray
    nvert: np.ndarray
    gp_counts: np.ndarray
    gp_offsets: np.ndarray
    gp2el: np.ndarray
    shapes: np.ndarray
    gradN: np.ndarray
    weights: np.ndarray
    volumes: np.ndarray
    nodal_unit_mass: np.ndarray
    reference_points: np.ndarray
    reference_jacobian: np.ndarray
    cell_slices: tuple[slice, ...]
    gp_slices: tuple[slice, ...]
    dc_tables: DistortionReferenceTables | None = None
    hel: np.ndarray | None = None

    @property
    def maxn(self) -> int:
        return int(self.elverts.shape[1])

    @property
    def n_vertices(self) -> int:
        return len(self.reference_coordinates)

    @property
    def n_cells(self) -> int:
        return len(self.nvert)

    @property
    def n_gp(self) -> int:
        return len(self.weights)


def _reference_element(cell_type: str) -> FiniteElement[np.float64]:
    """Construct and validate the scalar vertex element for a cell type."""
    import basix

    cell = getattr(basix.CellType, cell_type)
    element = basix.create_element(
        basix.ElementFamily.P, cell, 1, basix.LagrangeVariant.equispaced, dtype=np.float64
    )
    if element.dim != _VERTICES[cell_type] or element.value_size != 1:
        raise RuntimeError("Basix did not provide the requested scalar vertex-nodal element")
    # Verify the ordering consumed by the mesh adapter against the actual
    # FE.
    corners = np.asarray(basix.geometry(cell))
    at_corners = element.tabulate(0, corners)[0, :, :, 0]
    if not np.allclose(at_corners, np.eye(len(corners)), rtol=0.0, atol=64 * np.finfo(float).eps):
        raise RuntimeError("Basix basis DOFs are not in reference-vertex order")
    return element


def _tabulate_basis(
    element: FiniteElement[np.float64], points: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    table = element.tabulate(1, points)
    return table[0, :, :, 0], np.transpose(table[1:4, :, :, 0], (1, 2, 0))


def _basis(
    cell_type: str, points: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    return _tabulate_basis(_reference_element(cell_type), points)


def _same_reference_points(first: object, second: object) -> bool:
    """Admit reuse only for read-only, contiguous, bit-identical points."""
    return (
        isinstance(first, np.ndarray)
        and isinstance(second, np.ndarray)
        and first.dtype == second.dtype == np.dtype(np.float64)
        and first.ndim == 2
        and first.shape == second.shape
        and first.flags.c_contiguous
        and second.flags.c_contiguous
        and not first.flags.writeable
        and not second.flags.writeable
        and np.array_equal(first.view(np.uint64), second.view(np.uint64))
    )


def _mapped(
    coordinates: npt.NDArray[np.float64],
    cells: npt.NDArray[np.integer[Any]],
    shape: npt.NDArray[np.float64],
    derivatives: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    corners = coordinates[cells]
    centred = corners - corners[:, :1, :]
    jacobian = np.einsum("eai,qaj->eqij", centred, derivatives, optimize=True)
    determinant = np.linalg.det(jacobian)
    if not np.all(np.isfinite(determinant)) or np.any(determinant <= 0.0):
        raise ValueError("reference cell has a nonpositive or nonfinite quadrature Jacobian")
    inverse = np.linalg.inv(jacobian)
    gradient = np.einsum("qaj,eqji->eqai", derivatives, inverse, optimize=True)
    points = corners[:, :1, :] + np.einsum("qa,eai->eqi", shape, centred, optimize=True)
    if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(points)):
        raise ValueError("reference cell mapping is unrepresentable")
    return determinant, gradient, points


def build_geometry(
    coordinates: npt.ArrayLike,
    batches: Iterable[CellBatch | CellTable],
    rules: Mapping[str, ReferenceRule],
    *,
    mass_rules: Mapping[str, ReferenceRule] | None = None,
    uniform_gradient: bool = False,
) -> Geometry:
    """Build immutable rank-local tables, keeping input batch/cell order.

    Only owned cells belong in ``batches``; physical-node arrays may
    include ghosts. Nodal mass uses separate full P1/Q1 rules, independent
    of the constitutive quadrature. ``uniform_gradient=True`` is the
    one-point model: the GP weight is the integrated volume and gradN its
    integrated mean. Quadrature positivity at these samples is not a
    whole-cell certificate.
    """
    coordinates = _real(coordinates, "reference coordinates")
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("reference coordinates must have shape (nv,3)")
    if type(uniform_gradient) is not bool:
        raise ValueError("uniform_gradient must be boolean")
    connectivity, sizes, counts, shapes, gradients = [], [], [], [], []
    weights, volumes, unit_mass, physical_points, reference_jacobian = [], [], [], [], []
    cell_slices, gp_slices = [], []
    ne, ngp = 0, 0
    for batch in batches:
        kind, cells = batch.cell_type, np.asarray(batch.cells)
        if (
            kind not in _VERTICES
            or cells.dtype.kind not in "iu"
            or cells.ndim != 2
            or cells.shape[1] != _VERTICES[kind]
        ):
            raise ValueError("each cell batch needs its supported type and integer vertex table")
        if np.any(cells < 0) or np.any(cells >= len(coordinates)):
            raise ValueError("cell connectivity is outside the physical-node array")
        if len(cells) and np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0):
            raise ValueError("a volume cell repeats a vertex")
        rule = rules[kind]
        mass_rule = standard_rule(kind) if mass_rules is None else mass_rules[kind]
        if rule.cell_type != kind or mass_rule.cell_type != kind:
            raise ValueError("quadrature rule does not match the cell type")
        reference_points = rule.points
        element = _reference_element(kind)
        shape, dshape = _tabulate_basis(element, reference_points)
        mass_points = mass_rule.points
        same_points = _same_reference_points(reference_points, mass_points)
        mshape, mdshape = (shape, dshape) if same_points else _tabulate_basis(element, mass_points)
        det, grad, point = _mapped(coordinates, cells, shape, dshape)
        reference_jacobian.append(det.ravel())
        mdet, mgrad, _ = (
            (det, grad, point) if same_points else _mapped(coordinates, cells, mshape, mdshape)
        )
        mw = mdet * mass_rule.weights[None, :]
        volume = mw.sum(axis=1)
        if not np.all(np.isfinite(volume)) or np.any(volume <= 0.0):
            raise ValueError("reference cell volume must be positive and finite")
        w = det * rule.weights[None, :]
        if uniform_gradient:
            if len(rule.points) != 1:
                raise ValueError("uniform-gradient mode requires one constitutive point per cell")
            grad = (
                np.einsum("eq,eqai->eai", mw, mgrad, optimize=True)[:, None, :, :]
                / volume[:, None, None, None]
            )
            w = volume[:, None]
        n, nq, nv = len(cells), len(rule.points), cells.shape[1]
        padded = np.zeros((n, 8), dtype=np.int64)
        padded[:, :nv] = cells
        padded_mass = np.zeros((n, 8))
        padded_mass[:, :nv] = np.einsum("qa,eq->ea", mshape, mw, optimize=True)
        padded_shape = np.zeros((n, nq, 8))
        padded_shape[:, :, :nv] = shape[None, :, :]
        padded_grad = np.zeros((n, nq, 8, 3))
        padded_grad[:, :, :nv, :] = grad
        connectivity.append(padded)
        sizes.append(np.full(n, nv, dtype=np.int64))
        counts.append(np.full(n, nq, dtype=np.int64))
        shapes.append(padded_shape.reshape(-1, 8))
        gradients.append(padded_grad.reshape(-1, 8, 3))
        weights.append(w.ravel())
        volumes.append(volume)
        unit_mass.append(padded_mass)
        physical_points.append(point.reshape(-1, 3))
        cell_slices.append(slice(ne, ne + n))
        gp_slices.append(slice(ngp, ngp + n * nq))
        ne += n
        ngp += n * nq

    def join(
        values: Sequence[npt.NDArray[Any]], shape: tuple[int, ...], dtype: npt.DTypeLike = float
    ) -> npt.NDArray[Any]:
        # These fresh buffers own their storage; only layout/dtype
        # conversion can need another allocation. Caller-owned arrays still
        # use _readonly.
        array = np.concatenate(values, axis=0) if values else np.empty(shape, dtype=dtype)
        array = np.ascontiguousarray(array, dtype=dtype)
        array.setflags(write=False)
        return array

    gp_counts = join(counts, (0,), np.int64)
    offsets = np.r_[0, np.cumsum(gp_counts)]
    offsets.setflags(write=False)
    gp2el = np.repeat(np.arange(ne, dtype=np.int64), gp_counts)
    gp2el.setflags(write=False)
    return Geometry(
        _readonly(coordinates),
        join(connectivity, (0, 8), np.int64),
        join(sizes, (0,), np.int64),
        gp_counts,
        offsets,
        gp2el,
        join(shapes, (0, 8)),
        join(gradients, (0, 8, 3)),
        join(weights, (0,)),
        join(volumes, (0,)),
        join(unit_mass, (0, 8)),
        join(physical_points, (0, 3)),
        join(reference_jacobian, (0,)),
        tuple(cell_slices),
        tuple(gp_slices),
    )


def _activity(geometry: Geometry, activity: npt.ArrayLike | None) -> npt.NDArray[np.float64]:
    if activity is None:
        return np.ones(geometry.n_cells)
    value = _real(activity, "cell activity")
    if value.shape != (geometry.n_cells,) or np.any(value < 0.0) or np.any(value > 1.0):
        raise ValueError("cell activity must have shape (ne,) and lie in [0,1]")
    return value


def scalar_lumped_mass(
    geometry: Geometry, density: npt.ArrayLike, *, activity: npt.ArrayLike | None = None
) -> npt.NDArray[np.float64]:
    """Scalar local mass partials; the MPI adapter owns reverse SUM."""
    rho = _real(density, "reference density")
    if rho.ndim == 0:
        if float(rho) <= 0.0:
            raise ValueError("reference density must be positive")
        rho = np.full(geometry.n_cells, float(rho))
    if rho.shape != (geometry.n_cells,) or np.any(rho <= 0.0):
        raise ValueError("reference density must be a positive scalar or (ne,) array")
    scale = rho * _activity(geometry, activity)
    result = np.zeros(geometry.n_vertices)
    np.add.at(result, geometry.elverts.ravel(), (geometry.nodal_unit_mass * scale[:, None]).ravel())
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("lumped mass is unrepresentable")
    return result


def lumped_mass(
    geometry: Geometry, density: npt.ArrayLike, *, activity: npt.ArrayLike | None = None
) -> npt.NDArray[np.float64]:
    """Return component-major local mass partials; MPI adapter owns SUM."""
    return np.tile(scalar_lumped_mass(geometry, density, activity=activity), 3)


def _nodal(geometry: Geometry, value: npt.ArrayLike) -> npt.NDArray[np.float64]:
    array = _real(value, "component-major nodal field")
    if array.shape != (3 * geometry.n_vertices,):
        raise ValueError("nodal field must have shape (3*nv,) in component-major order")
    return array.reshape(3, geometry.n_vertices).T


def deformation_gradient(
    geometry: Geometry, displacement: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return F = I + Grad_X(u) from the reference gradient tables."""
    nodes = _nodal(geometry, displacement)
    values = nodes[geometry.elverts[geometry.gp2el]]
    result: npt.NDArray[np.float64] = np.eye(3)[None, :, :] + np.einsum(
        "gai,gaj->gij", values, geometry.gradN, optimize=True
    )
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("deformation gradient is unrepresentable")
    return result


def cofactor(tensors: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the polynomial cofactor, including singular matrices."""
    a = _real(tensors, "tensor")
    if a.ndim < 2 or a.shape[-2:] != (3, 3):
        raise ValueError("cofactor requires (...,3,3) tensors")
    result = np.stack(
        (
            np.cross(a[..., :, 1], a[..., :, 2]),
            np.cross(a[..., :, 2], a[..., :, 0]),
            np.cross(a[..., :, 0], a[..., :, 1]),
        ),
        axis=-1,
    )
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("cofactor is unrepresentable")
    return result


def assemble_piola(
    geometry: Geometry, piola: npt.ArrayLike, *, activity: npt.ArrayLike | None = None
) -> npt.NDArray[np.float64]:
    """Return component-major partials of integral P:Grad_X(test) [N].

    ``piola`` is a (3,3) tensor or one tensor per material point [Pa]. Cell
    activity weights each contribution once; inactive stress is not read.
    The caller sums shared-node partials and subtracts this positive
    internal force from the momentum right-hand side.
    """
    p = np.asarray(piola)
    if p.dtype.kind not in "fiu" or p.shape not in ((3, 3), (geometry.n_gp, 3, 3)):
        raise ValueError("Piola stress must have shape (3,3) or (ngp,3,3)")
    p = np.broadcast_to(np.asarray(p, dtype=float), (geometry.n_gp, 3, 3))
    a = _activity(geometry, activity)[geometry.gp2el]
    live = np.flatnonzero(a > 0.0)
    if not np.all(np.isfinite(p[live])):
        raise ValueError("Piola stress on existing material must be finite")
    result = np.zeros((geometry.n_vertices, 3))
    if live.size:
        local = np.einsum("gij,gaj->gai", p[live], geometry.gradN[live], optimize=True)
        local *= (geometry.weights[live] * a[live])[:, None, None]
        vertices = geometry.elverts[geometry.gp2el[live]].ravel()
        for component in range(3):
            np.add.at(result[:, component], vertices, local[:, :, component].ravel())
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("internal force is unrepresentable")
    return result.T.ravel()


def internal_force(
    geometry: Geometry,
    displacement: npt.ArrayLike,
    cauchy_stress: npt.ArrayLike,
    *,
    activity: npt.ArrayLike | None = None,
    prepared_cofactor: npt.ArrayLike | None = None,
    assembler: CompiledAssembly | None = None,
) -> npt.NDArray[np.float64]:
    """Return internal force from physical Cauchy stress, P=sigma Cof(F).

    Damage/viscosity belongs in the supplied stress exactly once. Inactive
    cells contribute zero without evaluating their possibly stale stress.
    ``prepared_cofactor`` can supply the cofactor from an accepted
    kinematic record. Its owner must check that the record matches the
    current nodal fields; otherwise this function reconstructs the
    deformation from the nodal field.
    """
    stress = np.asarray(cauchy_stress)
    if stress.dtype.kind not in "fiu" or stress.shape not in ((3, 3), (geometry.n_gp, 3, 3)):
        raise ValueError("Cauchy stress must have shape (3,3) or (ngp,3,3)")
    stress = np.broadcast_to(np.asarray(stress, dtype=float), (geometry.n_gp, 3, 3))
    a = _activity(geometry, activity)
    live = np.flatnonzero(a[geometry.gp2el] > 0.0)
    full = bool(live.size) and live.size == geometry.n_gp
    selected = slice(None) if full and stress.flags.c_contiguous else live
    if not np.all(np.isfinite(stress[selected])):
        raise ValueError("Cauchy stress on existing material must be finite")
    # A deleted cell may retain arbitrarily distorted geometry. Contract
    # only live rows; zero activity is not multiplication by a NaN.
    if prepared_cofactor is None:
        nodes = _nodal(geometry, displacement)
        if live.size:
            values = nodes[geometry.elverts[geometry.gp2el[live]]]
            f = np.eye(3)[None] + np.einsum(
                "gai,gaj->gij", values, geometry.gradN[live], optimize=True
            )
            factors = cofactor(f)
    else:
        cached = np.asarray(prepared_cofactor)
        if cached.dtype.kind not in "fiu" or cached.shape != (geometry.n_gp, 3, 3):
            raise ValueError("prepared cofactor must have shape (ngp,3,3)")
        if not np.all(np.isfinite(cached if full else cached[live])):
            raise ValueError("prepared cofactor on existing material must be finite")
        if live.size:
            # Keep the original gathered layout for strided inputs: NumPy's
            # contraction kernels can otherwise change their summation
            # order.
            factors = cached if full and cached.flags.c_contiguous else cached[live]
    # Fully live material needs no zero tensor or indexed result copy.
    local = None
    if live.size:
        local = np.einsum("gik,gkj->gij", stress[selected], factors, optimize=False)
        del factors
    if full and local is not None:
        p = np.ascontiguousarray(local, dtype=float)
    else:
        p = np.zeros((geometry.n_gp, 3, 3))
        if local is not None:
            p[live] = local
    del local
    return (
        assemble_piola(geometry, p, activity=a)
        if assembler is None
        else assembler.assemble(p, activity=a)
    )


def current_geometry(
    geometry: Geometry, displacement: npt.ArrayLike
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.float64],
]:
    """Admit positive J pointwise; return F, det(F), F^-1 and gradients.

    A separate whole-cell certificate is still required by the solver.
    """
    f = deformation_gradient(geometry, displacement)
    determinant = np.linalg.det(f)
    if not np.all(np.isfinite(determinant)) or np.any(determinant <= 0.0):
        raise ValueError("current material point has nonpositive or nonfinite det(F)")
    inverse = np.linalg.inv(f)
    gradient = np.einsum("gaj,gji->gai", geometry.gradN, inverse, optimize=True)
    if not np.all(np.isfinite(inverse)) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("current geometry is unrepresentable")
    return f, determinant, inverse, gradient


def integrate(
    geometry: Geometry, values: npt.ArrayLike, *, activity: npt.ArrayLike | None = None
) -> npt.NDArray[np.float64]:
    """Reference-volume integral of scalar/vector/tensor GP samples."""
    values = _real(values, "point samples")
    if values.ndim == 0 or values.shape[0] != geometry.n_gp:
        raise ValueError("point samples must have one leading entry per Gauss point")
    weights = geometry.weights * _activity(geometry, activity)[geometry.gp2el]
    result = np.tensordot(weights, values, axes=(0, 0))
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("reference integral is unrepresentable")
    return result
