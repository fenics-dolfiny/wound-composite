"""Gauss-point layout, reference weights, histories and polar factors.

GpLayout fixes the cell-block quadrature ordering and per-point elastic
parameters; GpWeights holds reference integration volumes for B-bar and
energy integrals. GpState carries evolving material history. Polar
decomposition also provides the unflipped singular vectors required by
distortion control.

Kinematics are evaluated from cached shape gradients in fem.kinematics.
ConstitutiveRuntime owns the material update; no material law is chosen
here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array

if TYPE_CHECKING:
    from imppy.config import Config
    from imppy.constitutive.kernels import ConstitutiveKernels
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import ArrayField, NodalField
    from imppy.fem.operators import Geometry
    from imppy.regncontrol.distortion_control import DistortionReferenceTables


@dataclass(frozen=True, slots=True)
class GpSvd:
    """Raw SVD factors of F, replaced by each batched polar evaluation.

    Trial geometry updates can refresh these slots more than once in an
    accepted step. The distortion barrier reads active singular values and
    their u_i outer v_i dyads; composite timestep bounds use the factors to
    rotate reference gradients into the current frame.

    These are the raw singular vectors, not a proper-rotation
    factorization. The kernel returns the corrected R separately. Both
    consumers share these read-only arrays; a new decomposition replaces
    the stored arrays without mutating factors retained by a previous
    reader.

    S, U and Vt are one-item lists shared by readers. Replacing their
    entries updates those readers; S[0] = None marks the absence of usable
    factors.
    """

    S: list  # [array (n_gp, 3)]: singular values, descending
    U: list  # [array (n_gp, 3, 3)]: left singular vectors, UNFLIPPED
    Vt: list  # [array (n_gp, 3, 3)]: right singular vectors, transposed


@dataclass(frozen=True, slots=True)
class GpLayout:
    """Fixed Gauss-point layout and elastic parameters from material IDs.

    The Johnson-Cook parameters have their own JcGpParams record on both
    material paths. Evolving activity and det(F) weights are not part of
    this fixed layout. all_active_mask and all_active_weight are shared,
    non-writeable stand-ins for runs with immutable activity; the mutable
    path produces fresh expanded arrays.
    """

    n_gp: int  # total points in the cell-block quadrature layout
    counts: npt.NDArray[np.int64]  # Gauss points per element (mixed meshes vary)
    offsets: npt.NDArray[np.int64]  # prefix sum of counts; element e owns [o[e], o[e+1])
    mat_idx: npt.NDArray[np.int32]  # 0 = plate, 1 = bullet
    mu: npt.NDArray[np.float64]  # shear modulus per Gauss point
    kappa: npt.NDArray[np.float64]  # bulk modulus per Gauss point
    all_active_mask: npt.NDArray[np.bool_]
    all_active_weight: npt.NDArray[np.float64]

    def active_weights(self, cfg: Config, cells: CellActivity) -> npt.NDArray[np.float64]:
        """Return GP activity weights: 1.0 unless elements can deactivate.

        Immutable activity returns the shared read-only all-ones array.
        When damage, collapse or geometric removal can change activity,
        return a fresh array repeating each cell value over its point
        slots. Neither path changes activity or selects a removal
        criterion.
        """
        if not cfg.active_cells_mutable:
            return self.all_active_weight
        return np.repeat(cells.array, self.counts)

    def active_mask(self, cfg: Config, cells: CellActivity) -> npt.NDArray[np.bool_]:
        """Select material points whose parent cell has positive activity.

        Zero activity means deletion. Rigid-body and plastic-flow
        exclusions use separate masks. Force, physical mass and energy use
        activity weights; numerical inertia follows its retention/freeze
        rule. As in active_weights, immutable activity returns shared
        read-only storage; mutable activity produces a fresh boolean array.
        """
        if not cfg.active_cells_mutable:
            return self.all_active_mask
        activity = cells.array
        if (
            type(activity) is np.ndarray
            and activity.dtype.kind in "bfiu"
            and type(self.counts) is np.ndarray
            and self.counts.dtype.kind in "iu"
            and isinstance(self.n_gp, (int, np.integer))
            and self.n_gp > activity.size
            and np.all(np.isfinite(activity))
        ):
            return np.repeat(activity > 0.0, self.counts)
        # One-point layouts avoid the extra scan; nonfinite/custom inputs
        # keep repeat-before-comparison behavior.
        return np.repeat(activity, self.counts) > 0.0


@dataclass(frozen=True, slots=True)
class GpWeights:
    """Reference-volume quadrature weights [m^3], no density or activity.

    Ordinary mapped rules multiply reference-element weights by
    det(J_reference). Uniform-gradient one-point cells instead use their
    integrated reference volume. The array follows GpLayout's cell-block
    point order; these are integration volumes, not dimensionless rule
    weights or nodal masses. B-bar means, energy integrals and
    characteristic lengths use this array.
    """

    reference_weights: npt.NDArray[np.float64]


# -------------------------------------------------------------------------
# Both constitutive paths use the history fields below. The multiplicative
# path's additional inverse plastic metric belongs to the material runtime.
# -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GpState:
    """Per-Gauss-point history fields exposing the array vector protocol.

    Frozen because the CONTAINER never changes -- the same history-field
    objects live for the whole run. Their contents change every step; that
    is what they are for. Nothing here is a copy.

    Scratch arrays may share a point field's shape without depending on
    that field's physical meaning. History writes remain with the owning
    runtime. The s-components hold effective deviatoric Cauchy stress [Pa];
    p holds tension-positive mean normal stress [Pa]. Mechanical
    degradation is applied when forming the force stress, not by rescaling
    these histories.
    """

    s11: ArrayField
    s22: ArrayField
    s33: ArrayField
    s12: ArrayField
    s23: ArrayField
    s13: ArrayField
    p: ArrayField  # mean normal Cauchy stress [Pa], positive in tension
    seq: ArrayField  # trial von Mises
    eqp: ArrayField  # equivalent plastic strain
    damage: ArrayField  # the stiffness degradation D in [0, 1] (imppy/constitutive/damage.py)
    damage_init: ArrayField  # the Johnson-Cook initiation index omega in [0, 1]
    e: tuple[ArrayField, ...] | None = None  # 6 elastic deviatoric strain components, or None
    ep: tuple[ArrayField, ...] | None = None  # 6 plastic deviatoric strain components, or None
    T: ArrayField | None = None  # absolute temperature [K], opt-in adiabatic state


# -------------------------------------------------------------------------
# Polar decomposition fills GpSvd with raw factors; the returned proper
# rotation includes a handedness correction when det(U Vt) is negative.
# The timestep controller and validity checks read the point metrics.
# -------------------------------------------------------------------------
def collapse_evidence(
    sigma3: npt.NDArray[np.float64],
    J: npt.NDArray[np.float64],
    exist: npt.NDArray[np.bool_] | None = None,
) -> tuple[float | None, float | None]:
    """Dimensionless (minimum stretch, signed det F) over existing points.

    exist selects points of elements with activity > 0; deleted geometry is
    excluded. Return (None, None) for an empty selection. Callers choose a
    global-MIN identity or a raw-minimum fallback; this function stores no
    previous value. Nonfinite existing data gives stretch 0.0 or J -inf so
    the collapse check cannot overlook it.
    """
    if exist is not None:
        sigma3 = sigma3[exist]
        J = J[exist]
    fs = np.isfinite(sigma3)
    fj = np.isfinite(J)
    sig = None if sigma3.size == 0 else (float(sigma3.min()) if fs.all() else 0.0)
    jm = None if J.size == 0 else (float(J.min()) if fj.all() else -math.inf)
    return sig, jm


def collapsed_points(
    sigma3: npt.ArrayLike, J: npt.ArrayLike, *, j_abort: float, sigma_abort: float
) -> npt.NDArray[np.bool_] | np.bool_:
    """Flag nonfinite values and points below either collapse threshold.

    The caller excludes deleted points. Scalar inputs return a scalar flag.
    """
    sigma3 = np.asarray(sigma3, dtype=float)
    J = np.asarray(J, dtype=float)
    flags: npt.NDArray[np.bool_] | np.bool_ = (
        ~np.isfinite(sigma3) | (sigma3 < sigma_abort) | ~np.isfinite(J) | (J < j_abort)
    )
    return flags


def existing_field_stats(
    exist: npt.ArrayLike, s6: tuple[npt.NDArray[np.float64], ...], eqp: npt.ArrayLike
) -> tuple[float, float]:
    """Return the monitor's field maxima over points of EXISTING elements.

    A deleted point keeps its history as the record of its failure and is
    never a maximum. Zeros when no point exists.
    """
    exist = np.asarray(exist, dtype=bool)
    # Keep this reader's original six-component grouping in the ordinary
    # range; only finite exceptional points need the scaled tensor
    # invariant.
    components = tuple(np.asarray(c, dtype=float) for c in s6)
    # Read matching contiguous fields directly when no point is excluded.
    unmasked = (
        exist.ndim == 1
        and bool(np.all(exist))
        and all(
            value.ndim == 1 and value.shape == exist.shape and value.flags.c_contiguous
            for value in components
        )
    )
    if not unmasked:
        components = tuple(a[exist] for a in components)
    a, b, c, d, e, f = components
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ss_ex = a * a + b * b + c * c + 2.0 * (d * d + e * e + f * f)
        square = 1.5 * ss_ex
    if any(component.shape != a.shape for component in components[1:]):
        # Refuse mixed shapes rather than admitting component broadcasting.
        np.stack(components)
    recover = np.isfinite(a)
    for component in components[1:]:
        recover &= np.isfinite(component)
    recover &= (square < np.finfo(float).tiny) | ~np.isfinite(square)
    eqp = np.asarray(eqp, dtype=float)
    eqp_ex = (
        eqp
        if unmasked and eqp.ndim == 1 and eqp.shape == exist.shape and eqp.flags.c_contiguous
        else eqp[exist]
    )
    if np.any(recover):
        from .kinematics import sym_from_components, von_mises

        values = np.sqrt(square)
        values[recover] = von_mises(sym_from_components(*(a[recover] for a in components)))
        vm_max = float(np.max(values))
    else:
        vm_max = float(np.sqrt(1.5 * np.max(ss_ex))) if ss_ex.size else 0.0
    eqp_max = float(np.max(eqp_ex)) if eqp_ex.size else 0.0
    return vm_max, eqp_max


def beyond_validity_fraction(exist: npt.ArrayLike, J: npt.ArrayLike, j_min: float) -> float:
    """Fraction of existing points below the advisory det(F) threshold.

    Deleted points are excluded from both counts. This is a point-count
    fraction, not a volume fraction or an abort criterion; empty input
    gives 0.
    """
    exist = np.asarray(exist, dtype=bool)
    n = int(np.count_nonzero(exist))
    if n == 0:
        return 0.0
    return float(np.count_nonzero((np.asarray(J, dtype=float) < j_min) & exist)) / n


def _gradient_cache_error(
    displacement: npt.NDArray[np.float64],
    F: npt.NDArray[np.float64],
    geometry: DistortionReferenceTables | Geometry,
    offsets: npt.NDArray[np.int64],
    n_vertices: int,
    *,
    exist: npt.ArrayLike | None = None,
    chunk_points: int = 4096,
) -> float:
    """Return the error of a separate NumPy contraction of the gradients.

    Evaluate I + U_e.T @ gradN_q with the original true vertex counts. This
    checks contraction/storage consistency, not the shared gradients' FE
    semantics. Deleted points' F may have been normalized to I for the SVD;
    omit them using exist. No selected points returns zero error, not
    evidence that a live cache was checked.
    """
    if exist is not None:
        exist = np.asarray(exist)
        if exist.shape != (len(F),) or exist.dtype.kind != "b":
            raise ValueError("gradient cache check requires a matching boolean existence mask")
    error = 0.0
    identity = np.eye(3)
    nodal = displacement.reshape(3, n_vertices)
    for begin in range(0, len(F), chunk_points):
        end = min(begin + chunk_points, len(F))
        points = np.arange(begin, end)
        if exist is not None:
            points = points[exist[begin:end]]
            if not len(points):
                continue
        elements = np.searchsorted(offsets[1:], points, side="right")
        vertices = geometry.elverts[elements]
        valid = np.arange(vertices.shape[1])[None, :] < geometry.nvert[elements, None]
        # Padding is not a vertex, even if its cached gradient is nonzero.
        vertices = np.where(valid, vertices, 0)
        values = np.where(valid[:, None, :], nodal[:, vertices].transpose(1, 0, 2), 0.0)
        gradients = np.where(valid[:, :, None], geometry.gradN[points], 0.0)
        difference = float(np.max(np.abs(identity + values @ gradients - F[points])))
        if not np.isfinite(difference):
            return np.inf
        error = max(error, difference)
    return error


def _polar_fallback(
    F_arr: npt.NDArray[np.float64],
    r_old: npt.NDArray[np.float64] | None,
    exist: npt.NDArray[np.bool_] | None,
    previous_J: npt.NDArray[np.float64] | None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float, float]:
    """Recover rotations per point and return current collapse evidence.

    A failed point retains its previous rotation (identity without history)
    and previous J (one without matching history). Only existing points
    contribute to the minima. The caller publishes metrics and clears the
    batched factors, which this recovery cannot supply.
    """
    n = F_arr.shape[0]
    rotations = np.zeros_like(F_arr)
    jacobians = previous_J.copy() if previous_J is not None and len(previous_J) == n else np.ones(n)
    live = np.ones(n, dtype=bool) if exist is None else np.asarray(exist, dtype=bool)
    smin, jmin = np.inf, np.inf
    for i in range(n):
        F = F_arr[i]
        if np.all(np.isfinite(F)):
            try:
                U, S, Vt = np.linalg.svd(F)
                R = U @ Vt
                if np.linalg.det(R) < 0:
                    U[:, -1] *= -1
                    R = U @ Vt
                rotations[i] = R
                Ji = float(np.linalg.det(F))
                jacobians[i] = Ji
                if live[i]:
                    smin = min(smin, float(S[-1]) if np.isfinite(S[-1]) else 0.0)
                    jmin = min(jmin, Ji if np.isfinite(Ji) else -math.inf)
                continue
            except np.linalg.LinAlgError:
                pass
        rotations[i] = r_old[i] if r_old is not None else np.eye(3)
        if live[i]:
            smin = min(smin, 0.0)
            jmin = min(jmin, 0.0)
    return rotations, jacobians, smin, jmin


@cache
def _warn_polar_fallback() -> None:
    """Report the first batched SVD failure in this process."""
    print(
        "WARNING: batched SVD failed; per-GP fallback engaged "
        "(failed GPs keep previous rotation, J weight 1.0/previous)."
    )


def polar_decomp_svd(
    F_arr: npt.NDArray[np.float64],
    *,
    cfg: Config,
    svd: GpSvd,
    geometry: DistortionReferenceTables | Geometry | None,
    gp: GpLayout,
    n_verts: int,
    u_h: ArrayField | NodalField,
    r_old: npt.NDArray[np.float64] | None,
    gradient_cache_consistency_checked: list[bool],
    gp_J_all: list[npt.NDArray[np.float64] | None],
    gp_J_min: list[float],
    gp_sigma_min: list[float],
    kernels: ConstitutiveKernels,
    exist: npt.NDArray[np.bool_] | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None,
]:
    """SVD-based polar decomposition for array of deformation gradients.

    For F of shape (n,3,3), the SVD is F = U diag(S) Vt. Return the proper
    rotation R = U diag(1,1,s) Vt, with s = -1 if det(U Vt) < 0 else +1,
    while retaining unflipped U and Vt for directional bounds. Producing R
    does not validate singular/inverted F. The selected bundle supplies
    polar3: NumPy SVD on the Python path and a native Jacobi decomposition
    otherwise. The explicit fallback handles failures and nonfinite states.
    Singular or inverted F is not a valid material state.

    Reference: Higham, N.J. (1986). SIAM J. Sci. Stat. Comput. 7(4),
    1160-1174. DOI: 10.1137/0907079

    Returns:
        (R_arr, factors), where R_arr has shape (n, 3, 3) and is a proper
        rotation. factors is (S, U, Vt), with descending singular values
        and unflipped vectors, or None after the guarded per-point
        fallback.

    Evaluates a batched SVD over all material points and records the
    per-call minimum singular value of F and minimum signed det(F) over
    existing points into the shared one-item lists gp_sigma_min/gp_J_min,
    which the controller uses to see directional (isochoric-shear) and
    single-GP collapse that the element-averaged det(F) proxy alone cannot
    resolve.

    """
    # The native Jacobi sweeps can start from the previous right singular
    # vectors. The NumPy backend ignores this optional starting basis.
    previous = svd.Vt[0]
    start = previous if previous is not None and previous.shape == F_arr.shape else None
    try:
        rotation, S, J, U, Vt = kernels.polar3(F_arr, v_start=start)
    except np.linalg.LinAlgError:
        # A failed point keeps its old rotation, so its increment
        # is identity. The batch has no usable factors for this step.
        _warn_polar_fallback()
        rotation, J, smin, jmin = _polar_fallback(F_arr, r_old, exist, gp_J_all[0])
        gp_J_all[0] = np.where(np.isfinite(J), J, 1.0)
        gp_sigma_min[0], gp_J_min[0] = smin, jmin
        svd.S[0] = svd.U[0] = svd.Vt[0] = None
        return rotation, None

    # Check only live gradients. Empty or fully deleted partitions leave
    # the check pending, as do states with negligible displacement.
    gradient_error = None
    if (
        cfg.distortion.enable_dc_impulse or cfg.time.dt_composite
    ) and not gradient_cache_consistency_checked[0]:
        displacement = as_array(u_h.vec)
        if (
            len(F_arr)
            and displacement.size
            and float(np.abs(displacement).max()) > 1e-9
            and (exist is None or np.any(exist))
        ):
            if geometry is None:
                raise RuntimeError("gradient cache check requires reference geometry")
            gradient_error = _gradient_cache_error(
                displacement, F_arr, geometry, gp.offsets, n_verts, exist=exist
            )
            if not gradient_error < 1e-9:
                raise RuntimeError(f"shared gradN inconsistent with current F: {gradient_error}")

    # Keep the old factors and minima together if either check fails.
    # An empty selection contributes the identity for the global minimum.
    stretch, determinant = getattr(kernels, "collapse_evidence", collapse_evidence)(
        S[:, -1], J, exist
    )
    weights = np.where(np.isfinite(J), J, 1.0)
    factors = (S, U, Vt)
    for factor in factors:
        factor.flags.writeable = False
    if gradient_error is not None:
        print(f"(shared) gradN/F consistency verified: {gradient_error:.2e}")
        gradient_cache_consistency_checked[0] = True
    svd.S[0], svd.U[0], svd.Vt[0] = factors
    gp_sigma_min[0] = math.inf if stretch is None else stretch
    gp_J_min[0] = math.inf if determinant is None else determinant
    gp_J_all[0] = weights
    return rotation, factors
