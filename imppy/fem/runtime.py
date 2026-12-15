"""Shared point-metric preparation and live element-volume measures."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.constitutive.kernels import ConstitutiveKernels
    from imppy.constitutive.runtime import ConstitutiveRuntime
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import NodalField
    from imppy.fem.gauss_points import GpLayout, GpWeights
    from imppy.fem.operators import Geometry
    from imppy.geometry.mesh import GmshMesh
    from imppy.regncontrol.distortion_control import DistortionReferenceTables
    from imppy.regncontrol.hourglass import HourglassRuntime
    from imppy.regncontrol.runtime import DeformationMetrics


@dataclass(frozen=True, slots=True)
class PreparedKinematics:
    """Immutable raw point outputs and the exact nodal input state."""

    displacement: np.ndarray
    velocity: np.ndarray
    geometry: "Geometry"
    F: np.ndarray
    inverse: np.ndarray
    L: np.ndarray | None
    trace: np.ndarray
    deviator: np.ndarray
    cofactor: np.ndarray
    determinant: np.ndarray
    force_diagonal: np.ndarray | None

    def matches(
        self,
        displacement: npt.NDArray[np.float64],
        velocity: npt.NDArray[np.float64] | None = None,
        *,
        geometry: "Geometry | None" = None,
    ) -> bool:
        if geometry is not None and geometry is not self.geometry:
            return False
        for current, saved in ((displacement, self.displacement), (velocity, self.velocity)):
            if current is None:
                continue
            current = np.asarray(current)
            if (
                current.dtype != np.float64
                or current.shape != saved.shape
                or not np.array_equal(current.view(np.uint64), saved.view(np.uint64))
            ):
                return False
        return True


@dataclass(slots=True)
class KinematicPreparation:
    """One trial/accepted cache; explicit invalidation, stale-field checks.

    Source snapshots are private so native GIL release never borrows a
    changing nodal input. They also detect out-of-band edits, including
    signed zeros. A failed preparation/acceptance cannot leave old force
    data marked valid.
    """

    record: PreparedKinematics | None = None
    accepted: bool = False
    generation: int = 0

    def snapshot(self) -> "tuple[PreparedKinematics | None, bool, int]":
        """Retain the record and its acceptance/generation by reference.

        Callers own their rollback scope and the matching nodal
        beforeimage.
        """
        return self.record, self.accepted, self.generation

    def restore(self, snapshot: "tuple[PreparedKinematics | None, bool, int]") -> None:
        """Restore the same preparation owner, without recomputation."""
        self.record, self.accepted, self.generation = snapshot

    def invalidate(self) -> None:
        self.accepted = False
        self.record = None

    def prepare(
        self,
        kernels: "ConstitutiveKernels",
        displacement: npt.NDArray[np.float64],
        velocity: npt.NDArray[np.float64],
        nv: int,
        geometry: "Geometry",
        offsets: npt.NDArray[np.int64],
        floor: float,
        *,
        keep_L: bool,
        keep_force_diagonal: bool = True,
    ) -> "PreparedKinematics":
        self.invalidate()
        u, v = (
            np.array(a, dtype=np.float64, order="C", copy=True) for a in (displacement, velocity)
        )
        outputs = kernels.gp_prepared(
            u,
            v,
            nv,
            geometry.elverts,
            geometry.gp2el,
            geometry.gradN,
            offsets,
            floor,
            need_velocity_gradient=keep_L,
            need_force_diagonal=keep_force_diagonal,
        )
        for array in (u, v, *outputs):
            if array is not None:
                array.setflags(write=False)
        self.record = PreparedKinematics(u, v, geometry, *outputs)
        self.generation += 1
        return self.record

    def accept(
        self, displacement: npt.NDArray[np.float64], velocity: npt.NDArray[np.float64]
    ) -> None:
        self.accepted = False
        if self.record is None or not self.record.matches(displacement, velocity):
            raise RuntimeError("kinematic acceptance requires the prepared nodal state")
        self.accepted = True

    def force_state(
        self,
        displacement: npt.NDArray[np.float64],
        velocity: npt.NDArray[np.float64],
        geometry: "Geometry",
    ) -> "PreparedKinematics":
        if (
            not self.accepted
            or self.record is None
            or not self.record.matches(displacement, velocity, geometry=geometry)
        ):
            self.accepted = False
            raise RuntimeError("force requires current accepted prepared kinematics")
        return self.record


@dataclass(frozen=True, slots=True)
class KinematicFields:
    """Shared one-item lists: F, its inverse, J, GN rotation increment.

    Consumers retain these lists while the runtime replaces their entries.
    They are storage references, not mesh cells; preparation owns raw
    inputs.
    """

    rotation: list = field(default_factory=lambda: [None])
    # the GN polar rotation R_n+1 itself, published with its increment by
    # update_metrics
    polar: list = field(default_factory=lambda: [None])
    J: list = field(default_factory=lambda: [None])
    F: list = field(default_factory=lambda: [None])
    inverse: list = field(default_factory=lambda: [None])
    preparation: KinematicPreparation = field(default_factory=KinematicPreparation)


def prepare_polar_metrics(
    material: "ConstitutiveRuntime",
    points: "DeformationMetrics",
    geometry: "DistortionReferenceTables | Geometry | None",
    decompose: Callable[..., Any],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Prepare polar metrics, normalizing only published deleted-point F.

    Raw prepared outputs stay immutable. Callers supply their
    geometry/provider and retain MPI agreement, damping refresh and
    rotation publication.
    """
    deformation = material.deformation()
    live = material.gp.active_mask(material.cfg, material.cells)
    if not np.all(live):
        deformation[~live] = np.eye(3)
    rotation, factors = decompose(
        deformation,
        cfg=material.cfg,
        svd=points.svd,
        geometry=geometry,
        gp=material.gp,
        n_verts=material.n_vertices,
        u_h=material.displacement,
        r_old=points.rotation_prev,
        gradient_cache_consistency_checked=points.gradient_consistency_checked,
        gp_J_all=material.kinematics.J,
        gp_J_min=points.J_min,
        gp_sigma_min=points.sigma_min,
        kernels=material.kernels,
        exist=live,
    )
    points.svd_factors[0] = factors
    return rotation, live


def fold_point_minima(
    stretch: npt.ArrayLike,
    J: npt.ArrayLike,
    point_indices: npt.NDArray[np.int64],
    hourglass_J_min: npt.NDArray[np.float64],
    hourglass_stretch_min: npt.NDArray[np.float64],
    J_min: float,
    sigma_min: float,
) -> tuple[tuple[npt.NDArray[np.float64], ...], float, float]:
    """Combine point minima with the material-hourglass cells' minima.

    point_indices selects centroid entries in the ordinary point layout.
    hourglass_J_min and hourglass_stretch_min are cellwise minima over each
    selected hexahedron's eight geometric Gauss points: finite for existing
    cells, +inf for inactive cells. Return copies of stretch/J and minima
    of the supplied scalars and arrays, without MPI. Centroid rotations,
    rates and volumes stay unchanged; this does not prove validity between
    samples.
    """
    combined_stretch = np.array(stretch, dtype=float, copy=True)
    combined_J = np.array(J, dtype=float, copy=True)
    combined_stretch[point_indices] = np.minimum(
        combined_stretch[point_indices], hourglass_stretch_min
    )
    combined_J[point_indices] = np.minimum(combined_J[point_indices], hourglass_J_min)
    return (
        (combined_stretch, combined_J),
        min(float(J_min), float(np.min(hourglass_J_min))),
        min(float(sigma_min), float(np.min(hourglass_stretch_min))),
    )


def merge_material_hourglass_minima(
    material: "ConstitutiveRuntime",
    points: "DeformationMetrics",
    hg_material: "HourglassRuntime",
    live: npt.NDArray[np.bool_],
) -> None:
    """Merge material-hourglass minima after availability/reset checks."""
    point_indices, jacobian, stretch = hg_material.material_point_minima(material, live)
    if len(point_indices):
        points.collapse_minima[0], points.J_min[0], points.sigma_min[0] = fold_point_minima(
            points.svd.S[0][:, 2],
            material.kinematics.J[0],
            point_indices,
            jacobian,
            stretch,
            points.J_min[0],
            points.sigma_min[0],
        )


@dataclass(frozen=True, slots=True)
class ElementMeasures:
    """Quadrature-based element measures from published point Jacobians.

    The integral is sum_q(reference_weights[q] * J[q]); dividing by the
    reference volume gives the observed element mean. With uniform-gradient
    one-point kinematics, this is det(F_mean), which can differ from the
    geometric current/reference volume ratio of a nonaffine cell.
    """

    cfg: "Config"
    mesh: "GmshMesh"
    identity: object
    displacement: "NodalField"
    determinant: object
    reference_volumes: npt.NDArray[np.float64]
    kinematics: KinematicFields
    gp: "GpLayout"
    weights: "GpWeights"
    cells: "CellActivity"
    kernels: "ConstitutiveKernels"
    comm: "Intracomm | None" = None
    cache_step: list = field(default_factory=lambda: [-1])
    cache_volumes: list = field(default_factory=lambda: [None])
    cache_integrals: list = field(default_factory=lambda: [None])

    def integrals(
        self, force_recompute: bool = False, *, step: int | None = None
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Sum reference-weighted point det(F) within each owned cell.

        An accepted-step key allows repeated reads to share the reduction.
        Without a key, reduce the current point data on every call.
        No MPI collective is performed here. Activity is used by minimum(),
        not by these integrals; the current cell map is not reintegrated.
        """
        if (
            step is None
            or force_recompute
            or self.cache_step[0] != step
            or self.cache_volumes[0] is None
        ):
            J = self.kinematics.J[0]
            if J is None or self.reference_volumes is None or len(J) != self.gp.n_gp:
                raise RuntimeError(
                    "element measures require current point Jacobians and reference volumes"
                )
            v_arr = self.reference_volumes
            j_arr = np.add.reduceat(
                self.weights.reference_weights * J, self.gp.offsets[:-1].astype(int)
            )
            if step is None:
                return v_arr, j_arr
            self.cache_volumes[0] = v_arr
            self.cache_integrals[0] = j_arr
            self.cache_step[0] = step
        return self.cache_volumes[0], self.cache_integrals[0]

    def minimum(self, force_recompute: bool = False, *, step: int | None = None) -> float:
        """Return the minimum element-averaged det(F) of EXISTING elements.

        The reference-volume and det(F) integrals are not
        activity-weighted. Activity > 0 selects existing cells, including
        cells selected for later deletion. Empty partitions are neutral;
        any local preparation failure makes the global result invalid
        through the existing MIN. Failure must not mimic J=1.
        """
        try:
            try:
                v_arr, j_arr = self.integrals(force_recompute=force_recompute, step=step)
                # Existing cells contribute their mean; an empty partition
                # is neutral.
                _mj, _n_exist = self.kernels.element_J_min_parts(self.cells.array, v_arr, j_arr)
                empty = _n_exist == 0
            except Exception:
                if self.comm is None:
                    raise
                # Carry local preparation failures through the same MIN as
                # invalid cell evidence. Peers must not enter that
                # collective on their own.
                _mj, empty = float("-inf"), False
            if self.comm is not None:
                # Only existence, not the count, is consumed. MIN(empty) is
                # true iff EVERY rank is empty; keep it independent of
                # J_min.
                _mj, empty = ds.reduce_min(self.comm, [float(_mj), float(empty)])
            if empty and _mj == np.inf:
                raise RuntimeError("no existing positive-volume element remains")
            if not np.isfinite(_mj):
                raise FloatingPointError("invalid existing element-average det(F) evidence")
            return float(_mj)
        except Exception as exc:
            raise RuntimeError("element-average det(F) evaluation failed") from exc
