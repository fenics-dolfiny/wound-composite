"""Prepare bushing forces and moments for one-way load transfer.

Use ``BushingLoads.read`` to open ``bushing_loads.npz`` without importing
either solver. The ``force`` and ``moment`` properties divide each impulse
by its interval duration. Moments refer to each bushing's moving centre
of mass unless a fixed reference point is specified.

These resultants include numerical inertia, which can retain detached
material. Check removed mass and deviations from rigid motion before
using a rigid-body representation.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy import typing as npt

if TYPE_CHECKING:
    import dolfinx

__all__ = ["BushingLoads", "assign_vertex_values", "match_centres"]

FORMAT = "bushing-loads"
VERSION = 2

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class BushingLoads:
    """Impulse history and state of the bushings of an impact model.

    ``time`` marks each velocity update. ``lower`` and ``upper`` bound the
    interval used to convert impulses to mean forces and moments.
    Load and motion arrays are indexed first by increment and then by
    bushing. Vector and tensor components use the remaining axes.

    At the start of the record: ``reference_centre`` (centre of mass),
    ``reference_mass``, ``reference_inertia`` (about that centre) and
    ``axis`` (unit bushing axis).

    At each time level: ``centre``, ``mass``, ``inertia`` (about
    ``centre``), ``rotation`` (best rigid fit to the start of the record)
    and ``nonrigid_displacement`` (rms distance from the fit). Velocity,
    angular velocity and kinetic energies follow the velocity update.
    ``removed_mass`` counts the startup mass of removed cells. At zero
    numerical mass the reference centre and identity rotation are
    placeholders. Units are SI.
    """

    names: tuple[str, ...]
    reference_centre: FloatArray
    reference_mass: FloatArray
    reference_inertia: FloatArray
    axis: FloatArray
    time: FloatArray
    lower: FloatArray
    upper: FloatArray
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
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check identifiers, shapes, intervals and finite load data."""
        if (
            not self.names
            or isinstance(self.names, str)
            or not all(isinstance(s, str) and s.strip() for s in self.names)
            or len(set(self.names)) != len(self.names)
        ):
            raise ValueError("bushing names must be nonempty and unique")
        if not isinstance(self.metadata, dict):
            raise ValueError("load metadata must be a JSON object")
        if np.ndim(self.time) != 1:
            raise ValueError("time must have shape (increments,)")
        n, nb = len(self.time), len(self.names)
        for name, shape in history_shapes(n, nb).items():
            value = np.asarray(getattr(self, name))
            if value.shape != shape or value.dtype.kind not in "iuf":
                raise ValueError(f"{name} must be real with shape {shape}, got {value.shape}")
            numbers = value.astype(np.float64, copy=False)
            if not np.all(np.isfinite(numbers)):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, numbers)
        width = self.upper - self.lower
        # Allow for roundoff at shared half-step boundaries.
        if (
            np.any(width <= 0.0)
            or not np.isfinite(width).all()
            or np.any(self.lower[1:] < self.upper[:-1] - 1e-9 * width[:-1])
            or np.any(self.time < self.lower)
            or np.any(self.time > self.upper)
            or np.any(np.diff(self.time) <= 0.0)
            or np.any(np.diff(self.lower) <= 0.0)
            or np.any(np.diff(self.upper) <= 0.0)
        ):
            raise ValueError("load intervals must be positive and ordered around their time levels")
        if (
            np.any(self.reference_mass <= 0)
            or np.any(self.mass < 0)
            or np.any(self.removed_mass < 0)
        ):
            raise ValueError("invalid bushing mass")
        if not np.allclose(np.linalg.norm(self.axis, axis=1), 1.0, atol=1e-10, rtol=0.0):
            raise ValueError("bushing axes must have unit length")

    @classmethod
    def read(cls, path: str | Path) -> BushingLoads:
        """Read a bushing load archive without unpickling objects."""
        fields = history_shapes(0, 0)
        with np.load(Path(path), allow_pickle=False) as data:
            version = np.asarray(data.get("version"))
            if (
                str(data.get("format")) != FORMAT
                or version.shape != ()
                or version.dtype.kind not in "iu"
                or version.item() != VERSION
            ):
                raise ValueError(f"{path} is not a version {VERSION} bushing load file")
            missing = [k for k in ("names", "metadata", *fields) if k not in data.files]
            if missing:
                raise ValueError(f"{path} lacks {', '.join(missing)}")
            names = data["names"]
            if names.ndim != 1 or names.dtype.kind != "U":
                raise ValueError("expected a vector of bushing names")
            return cls(
                names=tuple(names.tolist()),
                metadata=json.loads(str(data["metadata"])),
                **{name: data[name] for name in fields},
            )

    def save(self, path: str | Path) -> None:
        """Replace the history file only after the new archive closes."""
        target = Path(path)
        stream = NamedTemporaryFile(dir=target.parent, delete=False)
        temporary = Path(stream.name)
        try:
            with stream as file:
                np.savez(
                    file,
                    allow_pickle=False,
                    format=np.array(FORMAT),
                    version=np.array(VERSION),
                    names=np.array(self.names),
                    metadata=np.array(json.dumps(self.metadata, allow_nan=False)),
                    **{name: getattr(self, name) for name in history_shapes(0, 0)},
                )
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    @property
    def force(self) -> FloatArray:
        """Return the mean force of each increment [N]."""
        return self.impulse / (self.upper - self.lower)[:, None, None]

    @property
    def moment(self) -> FloatArray:
        """Return the mean moment about the centre of mass [N m]."""
        return self.angular_impulse / (self.upper - self.lower)[:, None, None]

    def moment_about(self, points: npt.ArrayLike) -> FloatArray:
        """Return the mean moment of each increment about points [N m].

        ``points`` has one row per bushing, for example
        ``reference_centre``: M_p = M + (centre - p) x F.
        """
        return self._angular_impulses(points) / (self.upper - self.lower)[:, None, None]

    def _angular_impulses(self, points: npt.ArrayLike | None) -> FloatArray:
        if points is None:
            return self.angular_impulse
        reference = np.asarray(points, dtype=np.float64)
        if reference.shape not in ((3,), (len(self.names), 3)) or not np.isfinite(reference).all():
            raise ValueError("provide a finite point or one point per bushing")
        shifted: FloatArray = self.angular_impulse + np.cross(self.centre - reference, self.impulse)
        return shifted

    @property
    def displacement(self) -> FloatArray:
        """Return the centre-of-mass displacements, (n, bushings, 3)."""
        moved: FloatArray = self.centre - self.reference_centre[None, :, :]
        return moved

    @property
    def current_axis(self) -> FloatArray:
        """Return the axis turned by the rigid fit, (n, bushings, 3)."""
        axis: FloatArray = np.einsum("nbij,bj->nbi", self.rotation, self.axis)
        return axis

    @property
    def removed_fraction(self) -> FloatArray:
        """Return removed mass divided by the reference mass."""
        fraction: FloatArray = self.removed_mass / self.reference_mass[None, :]
        return fraction

    def total_impulse(self) -> FloatArray:
        """Return the total linear impulse, shape (bushings, 3)."""
        total: FloatArray = self.impulse.sum(axis=0)
        return total

    def resample(
        self, edges: npt.ArrayLike, *, points: npt.ArrayLike | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Average force and moment over successive bins of a time grid.

        Split each impulse in proportion to overlap. A covering grid
        preserves the total. By default moments follow the moving
        centres. For a fixed receiving point per bushing, give its
        coordinates in the source frame so each impulse is shifted
        before averaging. Uncovered portions of a bin contribute zero.
        """
        grid = np.asarray(edges, dtype=np.float64)
        if grid.ndim != 1 or len(grid) < 2 or not np.all(np.isfinite(grid)):
            raise ValueError("edges must be a finite increasing grid of at least two times")
        width = np.diff(grid)
        if np.any(width <= 0.0) or not np.isfinite(width).all():
            raise ValueError("edges must be strictly increasing")
        # Store only overlapping pairs. A dense bins-by-increments
        # matrix can take gigabytes even for a single bushing.
        first = np.maximum(0, np.searchsorted(grid, self.lower, side="right") - 1)
        stop = np.minimum(len(width), np.searchsorted(grid, self.upper, side="left"))
        count = stop - first
        src = np.repeat(np.arange(len(count)), count)
        dst = np.arange(len(src)) + np.repeat(first - (np.cumsum(count) - count), count)
        low = np.maximum(grid[dst], self.lower[src])
        high = np.minimum(grid[dst + 1], self.upper[src])
        share = (high - low) / (self.upper[src] - self.lower[src])

        def means(impulses: FloatArray) -> FloatArray:
            result = np.zeros((len(width), len(self.names), 3))
            np.add.at(result, dst, impulses[src] * share[:, None, None])
            result /= width[:, None, None]
            return result

        return means(self.impulse), means(self._angular_impulses(points))

    def at(self, time: float) -> tuple[FloatArray, FloatArray]:
        """Return loads on [lower, upper) and zero elsewhere."""
        if not np.isfinite(time):
            raise ValueError("load query time must be finite")
        n = int(np.searchsorted(self.lower, time, side="right")) - 1
        if n < 0 or time >= self.upper[n]:
            zero = np.zeros((len(self.names), 3))
            return zero, zero.copy()
        width = self.upper[n] - self.lower[n]
        return self.impulse[n] / width, self.angular_impulse[n] / width

    def match(
        self,
        centres: npt.ArrayLike,
        *,
        translation: npt.ArrayLike = (0.0, 0.0, 0.0),
        tolerance: float = 1e-3,
    ) -> IntArray:
        """Return, for each bushing, the index of the matching core centre.

        :func:`match_centres` uses each bushing's reference centre of mass
        in the source model.
        """
        return match_centres(
            self.reference_centre, centres, translation=translation, tolerance=tolerance
        )


def validate_names(names: Sequence[str]) -> None:
    """Require distinct labels that are safe as CSV file stems."""
    if not names or any(
        not isinstance(name, str)
        or not name.strip()
        or name in (".", "..")
        or any(c in name for c in "/\\:\x00")
        for name in names
    ):
        raise ValueError("expected nonempty bushing names without path components")
    if len(set(names)) != len(names):
        raise ValueError("bushing names must be unique")


def increment_shapes(count: int) -> dict[str, tuple[int, ...]]:
    """Per-increment field shapes after the three scalar time columns."""
    vector, tensor, scalar = (count, 3), (count, 3, 3), (count,)
    return dict(
        impulse=vector,
        angular_impulse=vector,
        centre=vector,
        velocity=vector,
        mass=scalar,
        inertia=tensor,
        angular_velocity=vector,
        rotation=tensor,
        kinetic_energy=scalar,
        nonrigid_kinetic_energy=scalar,
        nonrigid_displacement=scalar,
        removed_mass=scalar,
    )


def history_shapes(n: int, nb: int) -> dict[str, tuple[int, ...]]:
    """Return the array fields of a load history and their shapes."""
    return {
        "reference_centre": (nb, 3),
        "reference_mass": (nb,),
        "reference_inertia": (nb, 3, 3),
        "axis": (nb, 3),
        "time": (n,),
        "lower": (n,),
        "upper": (n,),
        **{name: (n, *shape) for name, shape in increment_shapes(nb).items()},
    }


def match_centres(
    bushings: npt.ArrayLike,
    centres: npt.ArrayLike,
    *,
    translation: npt.ArrayLike = (0.0, 0.0, 0.0),
    tolerance: float = 1e-3,
) -> IntArray:
    """Return, for each bushing position, the index of its core centre.

    Add ``translation`` to the source positions to express them in the
    receiving frame. The axes must be parallel. Two components select
    in-plane matching. Each translated centre of mass must lie within
    ``tolerance`` (default 1 mm) of exactly one receiving centre. Each
    receiving centre may be used once. The tolerance allows for mesh
    discretization of the bushing.
    """
    shift = np.asarray(translation, dtype=np.float64)
    if shift.shape not in ((2,), (3,)) or not np.isfinite(shift).all():
        raise ValueError("translation needs two or three finite components")
    dims = len(shift)
    source = _points(bushings, dims) + shift
    core = _points(centres, dims)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("matching tolerance must be finite and nonnegative")
    if len(source) == 0:
        return np.empty(0, dtype=np.int64)
    distance = np.linalg.norm(source[:, None, :] - core[None, :, :], axis=2)
    hits = distance <= tolerance
    if np.any(hits.sum(axis=1) != 1):
        raise ValueError("every bushing must match exactly one core centre")
    index: IntArray = np.argmax(hits, axis=1).astype(np.int64)
    if len(np.unique(index)) != len(index):
        raise ValueError("two bushings match the same core centre")
    return index


def _points(values: npt.ArrayLike, dims: int) -> FloatArray:
    coords = np.asarray(values, dtype=np.float64)
    if coords.ndim != 2 or not dims <= coords.shape[1] <= 3 or not np.isfinite(coords).all():
        raise ValueError(f"expected a finite point array with {dims} coordinates per point")
    return coords[:, :dims]


def assign_vertex_values(
    function: dolfinx.fem.Function,
    centres: npt.ArrayLike,
    values: npt.ArrayLike,
    *,
    tolerance: float = 1e-9,
) -> None:
    """Set a vector P1 function at the given vertices collectively.

    Supply the same (k, 3) arrays of centres and forces or moments on
    every rank. Each centre needs one distinct owned vertex. All other
    entries are set to zero.
    """
    space = function.function_space
    comm = space.mesh.comm
    error = ""
    selected: list[IntArray] = []
    try:
        element = space.element.basix_element
        if space.dofmap.index_map_bs != 3 or element.degree != 1 or element.discontinuous:
            raise ValueError("bushing loads need a continuous three-component P1 space")
        points = _points(centres, 3)
        raw = np.asarray(values)
        if raw.shape != points.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
            raise ValueError("provide one finite three-component value per centre")
        if np.any(np.abs(raw) > np.finfo(function.x.array.dtype).max):
            raise ValueError("the load exceeds the field's numeric range")
        data = raw.astype(np.float64, copy=False)
        # A view of this field would be erased when we clear unused DOFs.
        if np.may_share_memory(data, function.x.array):
            data = data.copy()
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("matching tolerance must be finite and nonnegative")
        owned = space.dofmap.index_map.size_local
        coords = space.tabulate_dof_coordinates()[:owned]
        for point in points:
            selected.append(np.flatnonzero(np.linalg.norm(coords - point, axis=1) <= tolerance))
        indices = np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)
        if len(np.unique(indices)) != len(indices):
            raise ValueError("two loads map to the same core vertex")
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    if comm.size > 1:
        errors = comm.allgather(error)
        error = next((message for message in errors if message), "")
    if error:
        raise ValueError(error)
    counts = np.asarray([len(rows) for rows in selected], dtype=np.int64)
    if comm.size > 1:
        requests = comm.allgather((points, data, tolerance, counts))
        for x, v, tol, _ in requests:
            if tolerance != tol or not np.array_equal(points, x) or not np.array_equal(data, v):
                raise ValueError("centres, tolerance and loads must agree across the core mesh")
        counts = np.sum([row[3] for row in requests], axis=0)
    if np.any(counts != 1):
        raise ValueError("each centre must match exactly one owned core vertex")
    # Keep the previous field untouched until all matches are valid.
    array = function.x.array.reshape(-1, 3)
    array.fill(0.0)
    for rows, value in zip(selected, data, strict=True):
        array[rows] = value
    function.x.scatter_forward()
