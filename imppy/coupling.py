"""One-way load transfer from bonded bushings to a structural model.

At each accepted kick, sum the change in velocity at each node
multiplied by the bushing's share of its numerical inertia. The first
moment of these impulses about the current centre gives the angular
impulse. Internal forces cancel in the resultant. The record includes
all sources of acceleration, including constraints and numerical
corrections. It cannot separate the tractions on individual interfaces.

Each interval runs from the preceding velocity half step to the next.
Changing inertia weights changes the nodes' contributions. The impulse
excludes momentum carried away by a change in mass alone. Retained
inertia can include detached material. A prescribed motion would hide
the support reaction, so the recorder rejects constrained nodes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.loads import FORMAT, VERSION, increment_shapes, validate_names
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from imppy.config import Config
    from imppy.fem.mass import NodalMass
    from imppy.solver import ExplicitSolver

BUSHING_REGIONS = ("flange", "shaft")
FILE_NAME = "bushing_loads.npz"

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

UNITS = {
    "time": "s",
    "lower": "s",
    "upper": "s",
    "impulse": "N s",
    "angular_impulse": "N m s",
    "force": "N",
    "moment": "N m",
    "centre": "m",
    "velocity": "m/s",
    "mass": "kg",
    "inertia": "kg m^2",
    "angular_velocity": "rad/s",
    "rotation": "1",
    "kinetic_energy": "J",
    "nonrigid_kinetic_energy": "J",
    "nonrigid_displacement": "m",
    "removed_mass": "kg",
    "reference_centre": "m",
    "reference_mass": "kg",
    "reference_inertia": "kg m^2",
    "axis": "1",
}

DEFINITION = (
    "Per accepted increment n: linear and angular impulse on each bushing over "
    "[lower, upper] = [t_n - h_(n-1)/2, t_n + h_n/2]. The impulse is the change of "
    "velocity weighted by each node's share of bushing inertia. "
    "Angular impulse is about the bushing centre at t_n. "
    "Force = impulse / (upper - lower); moment likewise. State at t_n: centre, mass "
    "and inertia (about the centre, lumped nodal masses); rotation of the "
    "mass-weighted best rigid fit to the start of the record; after the kick: "
    "velocity of the centre, least-squares rigid angular velocity, "
    "kinetic energy and its part beyond the rigid motion; rms distance of the "
    "nodes from the rigid fit; startup mass of removed bushing cells. "
    "At zero numerical mass the reference centre and identity rotation are "
    "placeholders and the load is zero."
)


@dataclass(frozen=True, slots=True)
class LoadIncrement:
    """Loads of all bushings over one accepted increment.

    ``time`` is the integer time level of the kick. ``lower`` and
    ``upper`` bound the interval over which ``impulse`` and
    ``angular_impulse`` act. ``centre``, ``mass``, ``inertia`` (about
    ``centre``) and ``rotation`` describe the bushing at ``time``;
    ``velocity`` (of the centre), ``angular_velocity`` and the kinetic
    energies follow the kick. ``nonrigid_kinetic_energy`` is the kinetic
    energy beyond the rigid motion with the same momentum and angular
    momentum; ``nonrigid_displacement`` is the mass-weighted rms distance
    of the nodes from the best rigid placement of the start of the record.
    ``removed_mass`` is the startup mass of removed bushing cells. Arrays
    are indexed by bushing.
    """

    time: float
    lower: float
    upper: float
    impulse: FloatArray
    angular_impulse: FloatArray
    centre: FloatArray
    velocity: FloatArray
    mass: FloatArray
    inertia: FloatArray
    angular_velocity: FloatArray
    rotation: FloatArray
    kinetic_energy: FloatArray
    nonrigid_kinetic_energy: FloatArray
    nonrigid_displacement: FloatArray
    removed_mass: FloatArray

    @property
    def force(self) -> FloatArray:
        """Return the mean force, shape (bushings, 3) [N]."""
        return self.impulse / (self.upper - self.lower)

    @property
    def moment(self) -> FloatArray:
        """Return the mean moment about the centre of mass [N m]."""
        return self.angular_impulse / (self.upper - self.lower)

    def moment_about(self, points: npt.ArrayLike) -> FloatArray:
        """Return moments about fixed points in the source frame [N m]."""
        reference = np.asarray(points, dtype=np.float64)
        if reference.shape not in ((3,), self.centre.shape) or not np.isfinite(reference).all():
            raise ValueError("provide a finite point or one point per bushing")
        shifted: FloatArray = self.angular_impulse + np.cross(self.centre - reference, self.impulse)
        return shifted / (self.upper - self.lower)


def assembly_bushing_labels(solver: ExplicitSolver) -> tuple[IntArray, tuple[str, ...]]:
    """Label the local cells of each bushing of a generated assembly.

    A cell belongs to bushing ``i`` when its mesh region is a flange or a
    shaft and its reference centroid lies within the flange radius of
    ``assembly.centers[i]``. Other cells get ``-1``. Bushings are named
    ``bushing_0``, ``bushing_1``, ... in the order of the configured
    centres.
    """
    cfg = solver.cfg
    if cfg.geometry.target != "assembly":
        raise ValueError("bushing loads need an assembly target")
    regions = [
        tag
        for name, (dimension, tag) in solver.mesh.physical_groups.items()
        if dimension == 3 and name in BUSHING_REGIONS
    ]
    centres = np.asarray(cfg.assembly.centers, dtype=np.float64).reshape(-1, 2)
    if not len(centres):
        raise ValueError("the assembly has no bushing centres")
    batches = [batch.material_tags for batch in solver.mesh.batches]
    tags = np.concatenate(batches) if batches else np.empty(0, dtype=np.int64)
    labels = np.full(len(tags), -1, dtype=np.int64)
    cells = np.flatnonzero(np.isin(tags, regions))
    if len(cells):
        vertices = solver.geometry.elverts[cells]
        widths = solver.geometry.nvert[cells]
        valid = np.arange(vertices.shape[1])[None, :] < widths[:, None]
        xy = solver.mesh.coordinates[np.where(valid, vertices, 0), :2]
        centroids = np.sum(xy * valid[:, :, None], axis=1) / widths[:, None]
        # Bound scratch by the number of flange/shaft cells.
        radius = cfg.assembly.flange_radius * (1.0 + 1e-6)
        for index, centre in enumerate(centres):
            matches = cells[np.linalg.norm(centroids - centre, axis=1) <= radius]
            if np.any(labels[matches] != -1):
                raise ValueError("a flange or shaft cell matches multiple bushings")
            labels[matches] = index
        if np.any(labels[cells] == -1):
            raise ValueError("a flange or shaft cell lies outside every configured bushing")
    return labels, tuple(f"bushing_{i}" for i in range(len(centres)))


def _rigid_fit(cross: FloatArray) -> FloatArray:
    """Return the rotation R that maximises trace(R^T cross) (Kabsch)."""
    u, _, vt = np.linalg.svd(cross)
    sign = 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0
    rotation: FloatArray = u @ np.diag([1.0, 1.0, sign]) @ vt
    return rotation


def _inertia(second: FloatArray) -> FloatArray:
    """Return the inertia tensor of a second-moment tensor sum m r r^T."""
    inertia: FloatArray = np.trace(second) * np.eye(3) - second
    return inertia


def _bushing_axes(axes: npt.ArrayLike | None, count: int) -> FloatArray:
    """Return unit bushing axes, shape (count, 3); default the z axis."""
    values = np.asarray((0.0, 0.0, 1.0) if axes is None else axes, dtype=np.float64)
    values = np.broadcast_to(values, (count, 3)) if values.shape == (3,) else values
    if values.shape != (count, 3) or not np.isfinite(values).all():
        raise ValueError("bushing axes need one finite nonzero 3-vector per bushing")
    scale = np.max(np.abs(values), axis=1, keepdims=True)
    if np.any(scale == 0.0):
        raise ValueError("bushing axes must be nonzero")
    scaled = values / scale
    unit: FloatArray = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
    return unit


@dataclass(frozen=True, slots=True)
class _Support:
    """Lumped mass contributions of a rank's own cells at local nodes.

    The solver publishes velocities to ghosts. A shared node may be
    owned by a rank with no adjacent bushing cells. Sum cell partials
    here and reduce the resulting moments, never filter by node owner.
    """

    cells: IntArray
    nodes: IntArray
    corner_cell: IntArray
    corner_node: IntArray
    corner_mass: FloatArray

    @classmethod
    def build(cls, mass: NodalMass, cells: IntArray) -> _Support:
        geometry = mass.geometry
        unit = mass.matrix_unit_mass
        if unit is None:
            unit = geometry.nodal_unit_mass
        vertices = geometry.elverts[cells]
        row, column = np.nonzero(np.arange(vertices.shape[1]) < geometry.nvert[cells, None])
        nodes, inverse = np.unique(vertices[row, column], return_inverse=True)
        corner_cell = cells[row]
        weights = unit[corner_cell, column] * mass.density[corner_cell]
        if mass.bullet_scale != 1.0:
            weights[mass.bodies[corner_cell] == 1] *= mass.bullet_scale
        return cls(cells, nodes, corner_cell, inverse, weights)

    def lumped(self, mass: NodalMass) -> FloatArray:
        activity = mass.inertia_cell.vec.NumPy()[self.corner_cell]
        partial = np.bincount(
            self.corner_node, weights=self.corner_mass * activity, minlength=len(self.nodes)
        ).astype(np.float64, copy=False)
        # Frozen orphan nodes have zero effective inertia, even when
        # their last nonzero cell activity was retained.
        partial[mass.array[self.nodes] == 0.0] = 0.0
        return partial


class BushingLoads:
    """Record the force and moment history of each bushing.

    Construct it collectively after the solver, then call :meth:`record`
    after every accepted ``advance``. ``labels`` gives, for every local
    cell in solver order, the bushing index or ``-1``; by default it is
    derived from the configured assembly (:func:`assembly_bushing_labels`).
    ``axes`` gives each bushing's axis in the reference configuration
    (default: the z axis, that of the generated assemblies).

    The state at construction is the reference of the record:
    ``reference_centre``, ``reference_mass`` and ``reference_inertia``
    (about ``reference_centre``) describe each bushing then.
    """

    def __init__(
        self,
        solver: ExplicitSolver,
        labels: npt.ArrayLike | None = None,
        names: Sequence[str] | None = None,
        axes: npt.ArrayLike | None = None,
    ) -> None:
        self._solver = solver
        self._comm = solver.comm
        self._automatic = labels is None
        self._step = solver.step
        self._time = solver.time
        self._lower = self._time - 0.5 * solver.previous_dt
        self.records: list[LoadIncrement] = []
        # Agree on the shape and order before any array reduction. Empty
        # partitions still participate in every bushing.
        error = ""
        description = None
        try:
            if labels is None:
                labels, defaults = assembly_bushing_labels(solver)
                if names is None:
                    names = defaults
            if names is None or isinstance(names, str):
                raise ValueError("explicit bushing labels need their names")
            self.names = tuple(names)
            validate_names(self.names)
            self.axis = _bushing_axes(axes, self.count)
            values = np.asarray(labels)
            if values.shape != (solver.geometry.n_cells,) or values.dtype.kind not in "iu":
                raise ValueError("bushing labels need one integer per local cell")
            if np.any(values < -1) or np.any(values >= self.count):
                raise ValueError("bushing labels must lie in [-1, number of bushings)")
            self._parts = [
                _Support.build(solver.mass, np.flatnonzero(values == i)) for i in range(self.count)
            ]
            free = solver.free.reshape(3, -1)
            if any(not free[:, part.nodes].all() for part in self._parts):
                raise ValueError("bushing nodes with prescribed motion have unknown reactions")
            self._reference, self._velocity = self._kinematics()
            self._position = self._reference
            description = (
                self.names,
                self.axis.tolist(),
                self._step,
                self._time,
                self._lower,
                self._automatic,
            )
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        local = error, description
        gathered = [local] if self._comm is None else self._comm.allgather(local)
        errors = dict.fromkeys(message for message, _ in gathered if message)
        if errors:
            raise ValueError("; ".join(errors))
        if any(other != description for _, other in gathered):
            raise ValueError("ranks disagree on bushing names, axes, labelling or start time")
        self.reference_centre, self.reference_mass, self.reference_inertia = self._reference_state()

    @property
    def count(self) -> int:
        """Return the number of bushings."""
        return len(self.names)

    def _kinematics(self) -> tuple[list[FloatArray], list[FloatArray]]:
        """Snapshot selected nodes, including synchronised ghosts."""
        solver = self._solver
        x, u, v = solver.mesh.coordinates, solver.displacement.values, solver.velocity.values
        position = [x[p.nodes] + u[:, p.nodes].T for p in self._parts]
        velocity = [v[:, p.nodes].T for p in self._parts]
        return position, velocity

    def _sum(self, local: FloatArray) -> FloatArray:
        total = ds.reduce_sum(self._comm, local)
        if not np.isfinite(total).all():
            raise ValueError("nonfinite bushing mass, motion or load")
        return total

    def _reference_state(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return the initial centre, mass and inertia of each bushing."""
        with ds.collective_phase(self._comm, "bushing reference mass"):
            weights = [part.lumped(self._solver.mass) for part in self._parts]
            first = np.empty((self.count, 4))
            for i, mass in enumerate(weights):
                first[i, 0] = mass.sum()
                first[i, 1:] = mass @ self._reference[i]
        first = self._sum(first)
        if np.any(first[:, 0] <= 0.0):
            raise ValueError("every bushing needs cells with positive mass")
        with ds.collective_phase(self._comm, "bushing reference inertia"):
            centre = first[:, 1:] / first[:, :1]
            tensors = np.empty((self.count, 3, 3))
            for i, mass in enumerate(weights):
                offset = self._reference[i] - centre[i]
                tensors[i] = _inertia((mass[:, None] * offset).T @ offset)
        return centre, first[:, 0].copy(), self._sum(tensors)

    def record(self) -> LoadIncrement:
        """Record one accepted advance collectively. Retry on failure."""
        solver = self._solver
        with ds.collective_phase(self._comm, "bushing linear impulse"):
            h = solver.previous_dt
            upper = self._time + 0.5 * h
            if (
                solver.terminal_failure is not None
                or solver.step != self._step + 1
                or not math.isfinite(h)
                or h <= 0.0
                or not self._lower <= self._time < upper
                or not math.isclose(solver.time, self._time + h, rel_tol=1e-14)
            ):
                raise RuntimeError("record once after each accepted advance")
            position, velocity = self._kinematics()
            weights = [part.lumped(solver.mass) for part in self._parts]
            change = [v - previous for v, previous in zip(velocity, self._velocity, strict=True)]
            first = np.empty((self.count, 14))
            for i, mass in enumerate(weights):
                cells = self._parts[i].cells
                first[i, 0] = mass.sum()
                first[i, 1:4] = mass @ self._position[i]
                first[i, 4:7] = mass @ self._reference[i]
                first[i, 7:10] = mass @ change[i]
                first[i, 10:13] = mass @ velocity[i]
                first[i, 13] = solver.mass.cell_mass[cells] @ (1.0 - solver.cells.array[cells])
        first = self._sum(first)
        with ds.collective_phase(self._comm, "bushing angular impulse"):
            total = first[:, 0]
            active = total > 0.0
            divisor = np.where(active, total, 1.0)[:, None]
            centre = first[:, 1:4] / divisor
            centre[~active] = self.reference_centre[~active]
            start = first[:, 4:7] / divisor
            mean = first[:, 10:13] / divisor
            # Centre before taking products. Subtracting absolute second
            # moments loses precision when a body is far from the origin.
            second = np.empty((self.count, 25))
            for i, mass in enumerate(weights):
                r = self._position[i] - centre[i]
                mr = mass[:, None] * r
                second[i, :9] = _inertia(mr.T @ r).ravel()
                second[i, 9:18] = (mr.T @ (self._reference[i] - start[i])).ravel()
                second[i, 18:21] = mass @ np.cross(r, change[i])
                second[i, 21:24] = mass @ np.cross(r, velocity[i] - mean[i])
                second[i, 24] = 0.5 * mass @ np.einsum("ij,ij->i", velocity[i], velocity[i])
        second = self._sum(second)
        with ds.collective_phase(self._comm, "bushing rigid fit"):
            inertia = second[:, :9].reshape(-1, 3, 3)
            rotation = np.repeat(np.eye(3)[None], self.count, axis=0)
            omega = np.zeros_like(mean)
            residuals = np.zeros((self.count, 2))
            for i in np.flatnonzero(active):
                omega[i] = np.linalg.lstsq(inertia[i], second[i, 21:24], rcond=None)[0]
                rotation[i] = _rigid_fit(second[i, 9:18].reshape(3, 3))
                r = self._position[i] - centre[i]
                dx = r - (self._reference[i] - start[i]) @ rotation[i].T
                dv = velocity[i] - mean[i] - np.cross(omega[i], r)
                # Compute small residuals directly, not by subtracting
                # nearly equal total and rigid kinetic energies.
                residuals[i, 0] = weights[i] @ np.einsum("ij,ij->i", dx, dx)
                residuals[i, 1] = 0.5 * weights[i] @ np.einsum("ij,ij->i", dv, dv)
        residuals = self._sum(residuals)
        increment = LoadIncrement(
            time=self._time,
            lower=self._lower,
            upper=upper,
            impulse=first[:, 7:10],
            angular_impulse=second[:, 18:21],
            centre=centre,
            velocity=mean,
            mass=total,
            inertia=inertia,
            angular_velocity=omega,
            rotation=rotation,
            kinetic_energy=second[:, 24],
            nonrigid_kinetic_energy=residuals[:, 1],
            nonrigid_displacement=np.sqrt(residuals[:, 0] / divisor[:, 0]),
            removed_mass=first[:, 13],
        )
        self.records.append(increment)
        self._position, self._velocity = position, velocity
        self._time, self._lower, self._step = solver.time, upper, solver.step
        return increment

    def arrays(self) -> dict[str, FloatArray]:
        """Return the history as (increment, bushing, ...) arrays."""
        records = self.records
        result: dict[str, FloatArray] = dict(
            time=np.array([record.time for record in records]),
            lower=np.array([record.lower for record in records]),
            upper=np.array([record.upper for record in records]),
        )
        for name, shape in increment_shapes(self.count).items():
            result[name] = (
                np.stack([getattr(record, name) for record in records])
                if records
                else np.zeros((0, *shape))
            )
        return result

    def save(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> Path:
        """Write the history to ``path`` (.npz); call on one rank only."""
        target = Path(path)
        info: dict[str, Any] = dict(
            units=UNITS,
            frame="global inertial frame of the impact model",
            moment_reference="bushing centre of mass at each time level",
            inertia_reference="bushing centre of mass; lumped nodal masses",
            rotation_reference="bushing nodes at the start of the record",
            axis="bushing axis at the start of the record",
            definition=DEFINITION,
            time_origin="t = 0 at the start of the impact simulation",
        )
        info.update(impact_metadata(self._solver.cfg))
        if not self._automatic:
            info.pop("bushing_centres", None)
        info["recorded_steps"] = len(self.records)
        if metadata:
            if info.keys() & metadata.keys():
                raise ValueError("load metadata cannot override recorder definitions")
            info.update(metadata)
        encoded = json.dumps(info, allow_nan=False)
        temporary = NamedTemporaryFile(dir=target.parent, delete=False)
        staging = Path(temporary.name)
        try:
            with temporary as stream:
                np.savez(
                    stream,
                    allow_pickle=False,
                    format=np.array(FORMAT),
                    version=np.array(VERSION),
                    names=np.array(self.names),
                    reference_centre=self.reference_centre,
                    reference_mass=self.reference_mass,
                    reference_inertia=self.reference_inertia,
                    axis=self.axis,
                    metadata=np.array(encoded),
                    **self.arrays(),
                )
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
        return target

    def write(self, path: str | Path, metadata: Mapping[str, Any] | None = None) -> Path:
        """Write collectively from rank zero; return the path."""
        from imppy.output import collective_io

        target = Path(path)
        collective_io(
            self._comm,
            "bushing load file",
            lambda: self.save(target, metadata),
            root_only=True,
        )
        return target


def impact_metadata(cfg: Config) -> dict[str, Any]:
    """Return the impact conditions recorded beside a load history."""
    geometry = cfg.geometry
    impact: dict[str, Any] = dict(
        speed=float(cfg.scenario.v_bullet),
        projectiles=int(cfg.projectile.count),
        x0=float(geometry.impact_x0),
        y0=float(geometry.impact_y0),
        tip_z=float(geometry.bullet_tip_z),
        tilt_deg=float(geometry.tilt_deg),
        material_plate=str(cfg.materials.plate_card),
        material_projectile=str(cfg.materials.bullet_card),
        stress_rate=str(cfg.model.stress_rate),
        end_time=float(cfg.time.t_end),
    )
    if cfg.geometry.target != "assembly":
        return dict(impact=impact)
    # Nominal bushing centres: plan position and mid-height of the layers
    # that hold bushing material on the bushing axis.
    from imppy.geometry.generate import target_layers

    plan = target_layers(cfg)
    rows = [k for k, region in enumerate(plan.occupancy["core"]) if region in BUSHING_REGIONS]
    if not rows:
        return dict(impact=impact)
    middle = 0.5 * (float(plan.levels[rows[0]]) + float(plan.levels[rows[-1] + 1]))
    centres = [[float(x), float(y), middle] for x, y in cfg.assembly.centers]
    return dict(impact=impact, bushing_centres=centres)
