"""Objective finite material increments, accepted to trial configuration.

For f=F1 F0^-1=V Q, log(V) is a spatial strain increment at endpoint1. GN
transports the old stress with the total-polar increment; Jaumann uses Q.
Both converge to their declared continuous rate and transform exactly under
independent proper observer rotations at the two endpoints. No nodal
velocity is reinterpreted here: instantaneous force/viscosity rates retain
their owner.

The athermal B-bar pressure uses log(Vcell1/Vcell0), with the same
reference quadrature at both ends. Inactive/staged cells are identity
placeholders, not logarithms of removed forensic geometry. This module owns
no committed history.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from imppy.fem.kinematics import _mm, cofactor3

if TYPE_CHECKING:
    from imppy.constitutive.kernels import ConstitutiveKernels


@dataclass(frozen=True, slots=True)
class MaterialIncrement:
    """Finite material increment as equivalent rates and transport.

    trace is the cell-projected logarithmic volume increment / dt [s^-1]
    (zero when volumetric=False). deviator is dev(log(V_relative)) / dt
    [s^-1]. These are step-equivalent rates, separate from instantaneous
    nodal-velocity gradients used by forces and viscosity. rotation
    transports old stress with the total-polar increment for GN or
    relative-polar Q for Jaumann. Arrays follow the material
    integration-point layout.
    """

    trace: np.ndarray
    deviator: np.ndarray
    rotation: np.ndarray


def objective_increment(
    kernels: "ConstitutiveKernels",
    current: npt.ArrayLike,
    previous: npt.ArrayLike | None,
    dt: float,
    weights: npt.NDArray[np.float64],
    offsets: npt.ArrayLike,
    counts: npt.ArrayLike,
    enabled: npt.ArrayLike,
    *,
    rate: str,
    total_rotation: npt.ArrayLike | None = None,
    volumetric: bool = True,
) -> "MaterialIncrement":
    """Return equivalent rates and stress transport, mutating no input.

    Rates have units s^-1 and are passed to the existing reference/fused
    return kernels with their real dt. `enabled` must be uniform over each
    material cell: partial damage changes stress degradation, not material
    existence. current/previous have shape (n, 3, 3); previous=None selects
    identity. weights are fixed reference quadrature volumes, and
    offsets/counts partition the point batch into contiguous cells. For GN,
    total_rotation supplies R_new*R_old^T, not the absolute R_new; Jaumann
    ignores it. Invalid included endpoints or a failed decomposition refuse
    before history publication. Empty MPI coordinator partitions are valid.
    A state-based thermal hydrostat passes volumetric=False to omit its
    unused volume-rate reduction; the deviatoric material increment remains
    geometric.
    """
    F1 = np.asarray(current, dtype=float)
    enabled = np.asarray(enabled, dtype=bool)
    dt = float(dt)
    if (
        F1.ndim != 3
        or F1.shape[1:] != (3, 3)
        or enabled.shape != (len(F1),)
        or not np.isfinite(dt)
        or dt <= 0.0
        or rate not in ("gn", "jaumann")
    ):
        raise ValueError("objective material increment: invalid shape, timestep or stress rate")
    F0 = (
        np.broadcast_to(np.eye(3), F1.shape)
        if previous is None
        else np.asarray(previous, dtype=float)
    )
    if F0.shape != F1.shape:
        raise ValueError("objective material increment: previous endpoint layout changed")
    offsets, counts = np.asarray(offsets), np.asarray(counts)
    from imppy.constitutive.element_means import block_indices

    start, counts = block_indices(len(F1), offsets, counts)
    if len(F1) and np.any(
        np.logical_or.reduceat(enabled, start) != np.logical_and.reduceat(enabled, start)
    ):
        raise ValueError("objective material existence/staging must be uniform within a cell")
    old = np.where(enabled[:, None, None], F0, np.eye(3))
    new = np.where(enabled[:, None, None], F1, np.eye(3))
    j0 = kernels.det3_closed(old)
    j1 = kernels.det3_closed(new)
    if (
        not np.all(np.isfinite(old))
        or not np.all(np.isfinite(new))
        or not np.all(np.isfinite(j0) & (j0 > 0.0))
        or not np.all(np.isfinite(j1) & (j1 > 0.0))
    ):
        raise FloatingPointError(
            "objective material increment requires finite positive live endpoint Jacobians"
        )
    # The cofactor buffer is private; reuse it for the true endpoint
    # inverse.
    inverse = cofactor3(old).transpose(0, 2, 1)
    np.divide(inverse, j0[:, None, None], out=inverse)
    # Share the fixed-order pointwise product with the kinematics kernels.
    # Vectorized component arrays avoid a separate BLAS call per 3x3
    # matrix; the reduction order can differ in the last bits from NumPy
    # matmul.
    relative = _mm(new, inverse)
    Q, s, jrel, U, _ = kernels.polar3(np.ascontiguousarray(relative))
    if not np.all(np.isfinite(s) & (s > 0.0)) or not np.all(np.isfinite(jrel) & (jrel > 0.0)):
        raise FloatingPointError("objective material increment has an unresolved relative stretch")
    logarithm = np.log(s)
    strain = _mm(U * logarithm[:, None, :], U.transpose(0, 2, 1))
    strain = 0.5 * (strain + strain.transpose(0, 2, 1))
    dev = strain - np.trace(strain, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3.0
    if rate == "gn":
        if total_rotation is None:
            # Standalone callers need not own the metric cache. Production
            # reuses its already admitted total-polar increment.
            R1 = kernels.polar3(new)[0]
            R0 = kernels.polar3(old)[0]
            rotation = _mm(R1, R0.transpose(0, 2, 1))
        else:
            rotation = np.asarray(total_rotation, dtype=float)
            if rotation.shape != F1.shape or not np.all(np.isfinite(rotation[enabled])):
                raise ValueError("objective material increment: invalid total-polar transport")
    else:
        rotation = Q
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        trace = np.zeros(len(F1))
        if volumetric:
            mean0 = kernels.element_mean_J(j0, weights, offsets, counts, 0.0)
            mean1 = kernels.element_mean_J(j1, weights, offsets, counts, 0.0)
            if not np.all(np.isfinite(mean0) & (mean0 > 0.0) & np.isfinite(mean1) & (mean1 > 0.0)):
                raise FloatingPointError(
                    "objective material increment requires positive cell volumes"
                )
            ratio = (mean1 - mean0) / mean0
            log_volume = np.log(mean1) - np.log(mean0)
            near = np.abs(ratio) < 0.5
            log_volume[near] = np.log1p(ratio[near])
            trace = np.where(enabled, log_volume / dt, 0.0)
        deviator = np.where(enabled[:, None, None], dev / dt, 0.0)
    if not np.all(np.isfinite(trace)) or not np.all(np.isfinite(deviator)):
        raise FloatingPointError("objective material rates are not representable")
    return MaterialIncrement(
        trace,
        np.ascontiguousarray(deviator),
        np.ascontiguousarray(np.where(enabled[:, None, None], rotation, np.eye(3))),
    )
