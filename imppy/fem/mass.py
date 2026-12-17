"""Lumped reference mass and retained numerical inertia on physical nodes.

Mass uses its own full quadrature, independent of material integration.
NodalMass sums owned-cell partials across ranks before publishing
shared-node values. MassPolicy supplies inverse mass and removal
accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import ArrayField
from imppy.fem.mass_policy import MassPolicy
from imppy.fem.operators import _activity, _basis, _mapped, scalar_lumped_mass, standard_rule
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.fem.cells import CellActivity
    from imppy.fem.operators import Geometry, ReferenceRule
    from imppy.geometry.mesh import GmshMesh
    from imppy.mpi.parallel import PhysicalVector


def _matrix_rows(
    coordinates: npt.NDArray[np.float64],
    cells: npt.NDArray[np.int64],
    rule: ReferenceRule,
    shapes: npt.NDArray[np.float64],
    derivatives: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return one consistent-matrix block, including mapping validation."""
    jacobian, _, _ = _mapped(coordinates, cells, shapes, derivatives)
    local = np.einsum("eq,qa,qb->eab", jacobian * rule.weights[None, :], shapes, shapes)
    block = np.zeros((len(cells), 8))
    block[:, : cells.shape[1]] = local.sum(axis=2)
    return block


def _matrix_unit_rows(mesh: GmshMesh, geometry: Geometry) -> npt.NDArray[np.float64]:
    """Return consistent-matrix rows, with bounded mapping scratch."""
    rows = []
    chunk_cells = 1024
    for batch in mesh.batches:
        rule = standard_rule(batch.cell_type, 1)
        shapes, derivatives = _basis(batch.cell_type, rule.points)
        coordinates = geometry.reference_coordinates
        cells = batch.cells
        if (
            not isinstance(cells, np.ndarray)
            or cells.ndim != 2
            or len(cells) <= chunk_cells
            or cells.dtype.kind not in "iu"
            or not cells.flags.c_contiguous
            or not isinstance(coordinates, np.ndarray)
            or coordinates.dtype != np.float64
            or coordinates.ndim != 2
            or not coordinates.flags.c_contiguous
        ):
            block = _matrix_rows(coordinates, cells, rule, shapes, derivatives)
        else:
            block = np.empty((len(cells), 8))
            try:
                # Do not publish partial rows or duplicate caller FP
                # warnings.
                with np.errstate(all="raise"):
                    for begin in range(0, len(cells), chunk_cells):
                        end = begin + chunk_cells
                        block[begin:end] = _matrix_rows(
                            coordinates, cells[begin:end], rule, shapes, derivatives
                        )
            except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError):
                # Preserve full-batch validation priority and the caller's
                # FP policy on unusual data; only ordinary success is
                # bounded.
                block = _matrix_rows(coordinates, cells, rule, shapes, derivatives)
        rows.append(block)
    return np.concatenate(rows) if rows else np.empty((0, 8))


def _matrix_partials(
    geometry: Geometry, unit_rows: npt.NDArray[np.float64], density: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Scatter local physical-node partials; the caller owns MPI SUM."""
    scalar = np.zeros(geometry.n_vertices)
    np.add.at(scalar, geometry.elverts.ravel(), (unit_rows * density[:, None]).ravel())
    return scalar


@dataclass(slots=True)
class NodalMass(MassPolicy):
    """Physical mass and numerical inertia on physical-node DOFs [kg].

    array is the numerical diagonal used by the velocity update; physical
    is the mass of remaining material. The retention rule can keep inertia
    after physical mass is removed. baseline is the startup numerical mass;
    inverse is the reciprocal of array on free positive-mass DOFs, zero on
    blocked or zero-mass DOFs. inertia_cell controls retained cell inertia.
    cell_mass contains startup cell masses for removal accounting.
    """

    cfg: Config
    mesh: GmshMesh
    geometry: Geometry
    bodies: np.ndarray
    density: np.ndarray
    vector: PhysicalVector
    array: np.ndarray
    baseline: np.ndarray
    inverse: np.ndarray
    free: np.ndarray
    owned: np.ndarray | None
    bullet_vertices: np.ndarray
    bullet_scale: float
    physical: np.ndarray
    inertia_cell: ArrayField
    cell_mass: np.ndarray
    removed: np.ndarray
    comm: Intracomm | None = None
    assembly: str = "physical_row_sum"
    matrix_unit_mass: np.ndarray | None = None

    @property
    def space(self) -> SimpleNamespace:
        return SimpleNamespace(mesh=SimpleNamespace(nv=self.geometry.n_vertices))

    @classmethod
    def build(
        cls,
        cfg: Config,
        mesh: GmshMesh,
        geometry: Geometry,
        bodies: npt.NDArray[np.int32],
        free: npt.NDArray[np.bool_],
    ) -> NodalMass:
        """Assemble mass from densities and a free-DOF mask, collectively.

        ``bodies`` labels each owned cell (0 target, 1 projectile);
        ``free`` is a component-major boolean array of shape
        (3*n_vertices,). Direct integration and consistent-matrix row sums
        use the same mass rule. Startup physical and numerical mass
        coincide, including any configured rigid-projectile mass scaling.
        """
        comm = mesh.comm if mesh.comm.size > 1 else None
        with ds.collective_phase(comm, "nodal mass input"):
            bodies, free = np.asarray(bodies), np.asarray(free)
            if (
                bodies.shape != (geometry.n_cells,)
                or bodies.dtype.kind not in "iu"
                or np.any((bodies != 0) & (bodies != 1))
                or free.shape != (3 * geometry.n_vertices,)
                or free.dtype.kind != "b"
            ):
                raise ValueError("mass needs cell bodies and a component-major boolean free mask")
            rho = np.where(bodies == 0, cfg.properties.plate.rho, cfg.properties.bullet.rho)
            mode = cfg.kernels.mass_assembly
            mode = ("direct" if cfg.kernels.use_cpp else "matrix") if mode == "auto" else mode
            matrix_unit = None
            if mode == "matrix":
                matrix_unit = _matrix_unit_rows(mesh, geometry)
                scalar = _matrix_partials(geometry, matrix_unit, rho)
            else:
                scalar = scalar_lumped_mass(geometry, rho)
            cell_mass = rho * geometry.nodal_unit_mass.sum(axis=1)
        # Cartesian inertia is the same scalar row sum in each direction.
        # Reduce and publish it once, then expand independent component
        # storage.
        mesh.sum(scalar, components=1, forward=True)
        vertices = [
            row[:width]
            for row, width, body in zip(geometry.elverts, geometry.nvert, bodies)
            if body == 1
        ]
        bullet = np.unique(np.concatenate(vertices)) if vertices else np.empty(0, np.int64)
        local_mass = np.sum(scalar[mesh.owned_mask])
        total = float(ds.reduce_sum(comm, local_mass))
        exact = float(ds.reduce_sum(comm, float(cell_mass.sum())))
        if not np.isfinite(total) or not np.isfinite(exact) or abs(total - exact) > 1e-10 * exact:
            raise RuntimeError("physical mass does not satisfy partition of unity")
        scale = 1.0
        if cfg.scenario.bullet_mass_override:
            current = float(
                ds.reduce_sum(comm, float(np.sum(scalar[bullet][mesh.owned_mask[bullet]])))
            )
            if not np.isfinite(current) or current <= 0.0:
                raise ValueError(
                    "rigid mass override needs finite positive assembled projectile mass"
                )
            scale = cfg.scenario.bullet_mass_override / current
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError("projectile mass scale is not finite positive")
            scalar[bullet] *= scale
            cell_mass[bodies == 1] *= scale
        with ds.collective_phase(comm, "inverse nodal mass"):
            values = np.tile(scalar, 3)
            owned = np.tile(mesh.owned_mask, 3) if comm is not None else None
            if np.any(free & (values <= 0.0)):
                raise ValueError("initial free DOFs require positive mass")
            inverse = cls.inverse_values(values, free)
        # Reuse the physical vector class when the parallel adapter
        # supplies it.
        from imppy.mpi.parallel import PhysicalVector

        vector = PhysicalVector(values.copy(), mesh)
        return cls(
            cfg,
            mesh,
            geometry,
            bodies.copy(),
            rho,
            vector,
            vector.NumPy(),
            values.copy(),
            inverse,
            free.copy(),
            owned,
            bullet,
            scale,
            values.copy(),
            ArrayField(np.ones(geometry.n_cells), "inertia_activity"),
            cell_mass,
            np.zeros(15),
            comm,
            mode,
            matrix_unit,
        )

    def _assemble(self, activity: npt.ArrayLike) -> npt.NDArray[np.float64]:
        with ds.collective_phase(self.comm, "nodal mass relumping"):
            values_by_cell = np.asarray(activity)
            if self.matrix_unit_mass is None:
                scalar = scalar_lumped_mass(self.geometry, self.density, activity=values_by_cell)
            else:
                weights = _activity(self.geometry, values_by_cell)
                scalar = _matrix_partials(
                    self.geometry, self.matrix_unit_mass, self.density * weights
                )
            # Allocate the eventual vector before communication, inside the
            # existing error-agreement phase; filling it later cannot
            # allocate.
            values = np.empty(3 * self.geometry.n_vertices)
        self.mesh.sum(scalar, components=1, forward=True)
        if self.bullet_scale != 1.0:
            scalar[self.bullet_vertices] *= self.bullet_scale
        values.reshape(3, self.geometry.n_vertices)[:] = scalar
        return values

    def relumped(
        self, activity: CellActivity, *, physical_out: npt.NDArray[np.float64] | None = None
    ) -> npt.NDArray[np.float64]:
        """Return numerical inertia after the cell activity, collectively.

        Surviving physical mass is assembled from ``activity`` and
        optionally copied into ``physical_out``. Numerical inertia uses
        ``inertia_cell``; the freeze rule zeros it only at nodes with zero
        surviving mass. The caller stores the returned inertia and books
        removal.
        """
        physical = self._assemble(activity)
        inertia_activity = self.inertia_cell.vec.NumPy()
        undeleted = bool(np.all(inertia_activity == 1.0))
        if self.comm is not None:
            undeleted = not ds.reduce_max(self.comm, float(not undeleted))
        inertia = self.baseline.copy() if undeleted else self._assemble(inertia_activity)
        with ds.collective_phase(self.comm, "nodal inertia rule"):
            if (
                not np.all(np.isfinite(physical))
                or not np.all(np.isfinite(inertia))
                or np.any(physical < 0.0)
                or np.any(inertia < 0.0)
            ):
                raise FloatingPointError("invalid physical or retained inertia mass")
            if physical_out is not None:
                physical_out[:] = physical
            if self.cfg.limits.orphan_node_policy == "freeze":
                inertia[physical == 0.0] = 0.0
        return inertia
