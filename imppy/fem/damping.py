"""Read-only damping and geometric-bound inputs from table kinematics.

ForceAssembler supplies the independent force-coefficient evaluation. No
history, force, mass, or communication state is cached here; only immutable
material/mesh scales. Force/damping readers require acceptance; geometric
validation can inspect an exact-current prepared trial without publishing
or accepting its force state.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array

if TYPE_CHECKING:
    from collections.abc import Callable

    from imppy.config import Config
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import ArrayField
    from imppy.fem.gauss_points import GpLayout, GpWeights
    from imppy.fem.operators import Geometry
    from imppy.fem.runtime import KinematicPreparation, PreparedKinematics
    from imppy.regncontrol.kernels import RegnControlKernels


def viscous_geometric_modulus(
    pressure: npt.NDArray[np.float64],
    slope: npt.NDArray[np.float64],
    frob: npt.NDArray[np.float64],
    trace_l: npt.NDArray[np.float64],
    absj: npt.NDArray[np.float64],
    denom: npt.NDArray[np.float64],
    floored: npt.NDArray[np.bool_],
    clipped_trace: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return the per-point bulk viscosity geometric stiffness coefficient.

    sigma_v = p_v I acts through f_a = int p_v Cof grad_X N_a. At fixed
    velocity, with g = F^-T grad_X N, m = (sign Cof/denom) grad_X N and J
    > 0: d(Cof grad N_a) = J sum_b (g_a g_b^T - g_b g_a^T) du_b, the
    operator v -> (g_b x g_a) x v of norm <= |g_a||g_b|, so |p_v| J
    |g_a||g_b|; d tr D = -sum_b (L_f^T g_b) · du_b (exact rank one) gives
    |p'| J |g_a| |L_f^T g_b| <= |p'| ||L_f||_F J |g_a||g_b|; below the
    inverse floor tr D_f = (J/j_inv_min) tr(Gv F^-1) adds |tr L_f| through
    dJ = J sum_b g_b · du_b. The force length h=h_ref sigma_min(F) is
    refreshed at every endpoint. Its relative directional derivative is
    bounded by |g_b||du_b|, including a repeated positive minimum singular
    value. Since h dp/dh = clipped_trace p', it adds |clipped_trace| p'
    even when the rate is clipped. In m, J |g_a||g_b| = (denom^2/J)
    |m_a||m_b|. This is a local coefficient majorant, not a changing-step
    stability theorem.
    """
    modulus = np.abs(pressure) + slope * (
        frob + np.where(floored, np.abs(trace_l), 0.0) + np.abs(clipped_trace)
    )
    coefficient: npt.NDArray[np.float64] = denom * (denom / absj) * modulus
    return coefficient


def geometric_point_values(
    velocity: npt.NDArray[np.float64],
    vertices: npt.NDArray[np.int64],
    gp2el: npt.NDArray[np.int64],
    grad: npt.NDArray[np.float64],
    cofactor: npt.NDArray[np.float64],
    determinant: npt.NDArray[np.float64],
    force_diagonal: npt.NDArray[np.float64],
    constants: npt.NDArray[np.float64],
    stretch: npt.NDArray[np.float64],
    activity: npt.NDArray[np.float64],
    reference_weights: npt.NDArray[np.float64],
    j_inv_min: float,
    rate_cap: float,
    b1: float,
    b2: float,
    strain_rate_c1: float = 0.0,
    strain_rate_c2: float = 0.0,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return per-point geometric stiffness inputs and damping diagnostics.

    The matrix is sign(J)*Cof(F)/denom. A live point with a nonpositive
    determinant is refused. imppy/regncontrol/cpp/bounds.hpp
    geometric_points uses the same statement association: grad_v sums
    sequentially over element nodes, L uses (t0+t2)+t1, the Frobenius
    square uses two ordered partial sums, and diagonal/trace sums are left
    to right. No implicit einsum, sum or trace reduction order is assumed.

    velocity has shape (3,n_nodes) in component-major storage; vertices,
    gp2el and grad describe the damping rows; constants carry (rho,c,L) per
    point. Return (matrix, coefficient, damping_diagnostics). The
    diagnostic vector contains [stress-operator norm upper bound, max |tr
    D|, max ||L_f||_F, -min |J|] over existing points, with units [Pa,
    s^-1, s^-1, 1]. Its empty value [0, 0, 0, -inf] is neutral under
    componentwise MAX.
    """
    if (
        not all(np.isfinite(x) and x >= 0.0 for x in (b1, b2, strain_rate_c1, strain_rate_c2))
        or not (np.isfinite(j_inv_min) and j_inv_min > 0.0)
        or not (np.isfinite(rate_cap) and rate_cap > 0.0)
    ):
        raise ValueError("invalid geometric-point damping controls")
    if not np.all(np.isfinite(activity)) or np.any(activity < 0.0):
        raise ValueError("damping activity must be finite and nonnegative")
    live = activity > 0.0
    if not np.all(live):
        # Validate topology before ignoring retained values in deleted
        # cells. The native binding checks these complete immutable tables
        # as well.
        if (
            np.any(gp2el < 0)
            or np.any(gp2el >= len(vertices))
            or np.any(vertices < 0)
            or np.any(vertices >= velocity.shape[1])
        ):
            raise ValueError("geometric-point topology index out of range")
        matrix = np.zeros_like(cofactor)
        coefficient = np.zeros(len(activity))
        damping_diagnostics = np.array([0.0, 0.0, 0.0, -np.inf])
        if np.any(live):
            active = geometric_point_values(
                velocity,
                vertices,
                gp2el[live],
                grad[live],
                cofactor[live],
                determinant[live],
                force_diagonal[live],
                constants[live],
                stretch[live],
                activity[live],
                reference_weights[live],
                j_inv_min,
                rate_cap,
                b1,
                b2,
                strain_rate_c1,
                strain_rate_c2,
            )
            matrix[live], coefficient[live], damping_diagnostics = active
        return matrix, coefficient, damping_diagnostics
    if not len(activity):
        return np.zeros_like(cofactor), np.zeros(0), np.array([0.0, 0.0, 0.0, -np.inf])
    if np.any(live & ~(determinant > 0.0)):
        raise FloatingPointError(
            "viscous geometric bound: a live point has a nonpositive determinant"
        )
    absj = np.where(live, np.abs(determinant), 1.0)
    denom = np.maximum(absj, j_inv_min)
    sign = np.where(determinant > 0.0, 1.0, -1.0)
    matrix = (1.0 / np.maximum(np.abs(determinant), j_inv_min))[:, None, None] * (
        sign[:, None, None] * cofactor
    )
    # L_f = Gv Finv_reg, Finv_reg = sign Cof^T / denom: the force's spatial
    # velocity gradient.
    L = _spatial_gradient(_velocity_gradient(velocity, vertices[gp2el], grad), matrix)
    frob = _frobenius(L)
    trace = (force_diagonal[:, 0] + force_diagonal[:, 1]) + force_diagonal[:, 2]
    clipped = np.clip(trace, -rate_cap, rate_cap)
    rho, wave, length = constants.T
    bulk = length * stretch
    kappa1 = rho * b1 * wave * bulk
    kappa2 = rho * (b2 * b2) * (bulk * bulk)
    compression = clipped < 0.0
    pressure = kappa1 * clipped + np.where(compression, kappa2 * np.abs(clipped) * clipped, 0.0)
    slope = kappa1 + np.where(compression, 2.0 * kappa2 * np.abs(clipped), 0.0)
    modulus = viscous_geometric_modulus(
        pressure,
        slope,
        frob,
        (L[:, 0, 0] + L[:, 1, 1]) + L[:, 2, 2],
        absj,
        denom,
        absj < j_inv_min,
        clipped,
    )
    if strain_rate_c1 != 0.0 or strain_rate_c2 != 0.0:
        # Internal dissipative stress: a min(tr L,0) I + b |dev D| dev D.
        # At fixed v, dL=-L du (x) g; below the inverse floor add
        # (g.du)L. Cofactor geometry contributes ||sigma||_op, bounded
        # by a max(-tr L,0)+b |dev D|^2. No velocity clipping is used.
        trace_l = (L[:, 0, 0] + L[:, 1, 1]) + L[:, 2, 2]
        dev = 0.5 * (L + L.transpose(0, 2, 1)) - (trace_l / 3.0)[:, None, None] * np.eye(3)
        d = _frobenius(dev)
        a = rho * strain_rate_c1 * wave * length
        b = rho * strain_rate_c2 * length * length
        stress_upper = a * np.maximum(-trace_l, 0.0) + b * d * d
        floored = absj < j_inv_min
        inner = (
            stress_upper
            + a * (frob + np.where(floored, np.abs(trace_l), 0.0))
            + 2.0 * b * d * frob * (1.0 + floored)
        )
        modulus = modulus + denom * (denom / absj) * inner
        pressure = np.abs(pressure) + stress_upper
        trace = trace_l
    coefficient = reference_weights * (activity * np.where(live, modulus, 0.0))
    damping_diagnostics = np.array(
        [
            float(np.max(np.where(live, np.abs(pressure), 0.0))),
            float(np.max(np.where(live, np.abs(trace), 0.0))),
            float(np.max(np.where(live, frob, 0.0))),
            float(np.max(np.where(live, -absj, -np.inf))),
        ]
    )
    return matrix, coefficient, damping_diagnostics


def _velocity_gradient(
    velocity: npt.NDArray[np.float64], corners: npt.NDArray[np.int64], grad: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return grad_v[q, i, j] summed over the nodes a in node order."""
    out = velocity[:, corners[:, 0]].T[:, :, None] * grad[:, 0, None, :]
    for a in range(1, corners.shape[1]):
        out = out + velocity[:, corners[:, a]].T[:, :, None] * grad[:, a, None, :]
    return out


def _spatial_gradient(
    grad_v: npt.NDArray[np.float64], matrix: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return L[q, i, j] = sum_k grad_v[q, i, k] matrix[q, j, k]."""
    t = [grad_v[:, :, None, k] * matrix[:, None, :, k] for k in range(3)]
    # Each product owns its buffer; retain the association without new
    # sums.
    t[0] += t[2]
    t[0] += t[1]
    return t[0]


def _frobenius(L: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return ||L||_F as two ordered partial sums of row-major squares."""
    s = (L * L).reshape(-1, 9)
    return np.sqrt(
        ((((s[:, 6] + s[:, 4]) + s[:, 2]) + s[:, 0]) + s[:, 8])
        + (((s[:, 7] + s[:, 5]) + s[:, 3]) + s[:, 1])
    )


def damping_point_values(
    record: "PreparedKinematics",
    activity: npt.NDArray[np.float64],
    constants: npt.NDArray[np.float64],
    stretch: npt.NDArray[np.float64] | None,
    reference_weights: npt.NDArray[np.float64],
    cfg: "Config",
    rate_cap: float,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return per-point damping row inputs (sign Cof/denom, coefficient).

    The specification of DampingTables.local_rows. Its bulk-viscosity
    coefficient has a native mirror (imppy/regncontrol/cpp/bounds.hpp
    geometric_points, damping output), qualified externally against these
    statements bit for bit: the expressions and their association orders
    below are the definition. record carries determinant, cofactor,
    force_diagonal (and deviator for strain-rate viscosity) of the prepared
    kinematics; constants (rho, c, L) per point; stretch is read with bulk
    viscosity only.
    """
    live = activity > 0.0
    # A zero coefficient must not leave an inverse/cofactor NaN for the
    # transformed-gradient reader. Reference topology is still validated
    # by that reader even when every point has been deleted.
    masked = not np.all(live)
    # Match the force graph's strict sign, inverse floor and rate cap on
    # finite geometry. NaNs propagate here for bound refusal.
    jac = np.where(live, record.determinant, 1.0) if masked else record.determinant
    cofactor = np.where(live[:, None, None], record.cofactor, 0.0) if masked else record.cofactor
    denom = np.maximum(np.abs(jac), cfg.limits.j_inv_min)
    matrix = (1.0 / denom)[:, None, None] * (
        np.where(jac > 0.0, 1.0, -1.0)[:, None, None] * cofactor
    )
    rho, wave, length = constants.T
    r = cfg.regularization
    viscosity = np.zeros(len(jac))
    if r.enable_strain_rate_viscosity:
        d = np.where(live[:, None, None], record.deviator, 0.0) if masked else record.deviator
        norm = np.sqrt(np.einsum("qij,qij->q", d, d))
        viscosity += rho * (
            3 * r.strain_rate_c1 * length * wave + 2 * r.strain_rate_c2 * length * length * norm
        )
    if r.enable_bulk_visc:
        # sigma_v = p_v(tr D) I with tr D = sum_b v_b · m_b: the velocity
        # block C_ab = w p' sign denom m_a m_b^T is rank one, of norm w
        # |p'| denom |m_a||m_b| with p' = kappa1 + 2 kappa2 |tr D| H(-tr
        # D), bounded here by kappa1 + 2 kappa2 |tr D|: factor 1, not ||I
        # (x) I|| = 3.
        if record.force_diagonal is None or stretch is None:
            raise RuntimeError("bulk damping requires prepared diagonal rates and stretch")
        diagonal = (
            np.where(live[:, None], record.force_diagonal, 0.0) if masked else record.force_diagonal
        )
        # Left to right, written out: np.sum over the three columns starts
        # from +0 and differs from this only for a (-0, -0, -0) row, in the
        # sign of a zero that the absolute value below removes, so the rate
        # is the same on every input and no reduction order of NumPy is
        # assumed.
        trace = (diagonal[:, 0] + diagonal[:, 1]) + diagonal[:, 2]
        rate = np.abs(np.clip(trace, -rate_cap, rate_cap))
        bulk = length * (np.where(live, stretch, 0.0) if masked else stretch)
        viscosity += rho * (r.bv_b1 * bulk * wave + 2 * r.bv_b2 * r.bv_b2 * bulk * bulk * rate)
    coefficient = reference_weights * (activity * denom * viscosity)
    return matrix, coefficient


def _same_bits(first: npt.ArrayLike, second: npt.ArrayLike) -> bool:
    """Compare float64 inputs exactly; an identical array needs no scan."""
    first, second = np.asarray(first), np.asarray(second)
    return (
        first.dtype == np.float64
        and second.dtype == np.float64
        and first.shape == second.shape
        and (
            first is second
            or np.array_equal(
                np.ascontiguousarray(first).view(np.uint64),
                np.ascontiguousarray(second).view(np.uint64),
            )
        )
    )


@dataclass(frozen=True, slots=True)
class PreparedDampingRows:
    """Numerical-damping rows formed with the geometric rows, plus inputs.

    record, geometry, weights and kernels are compared by identity, the
    vertex count by value, the activity and the stretch (a private copy of
    the values read) bit for bit. Only a reader presenting the same inputs
    may use the rows; any other reader evaluates its own. Activity is a
    fresh expanded array or a shared read-only stand-in from GpLayout; this
    prepared record owns the stretch snapshot.
    """

    record: "PreparedKinematics"
    activity: np.ndarray
    stretch: np.ndarray
    geometry: "Geometry"
    weights: "GpWeights"
    kernels: "RegnControlKernels"
    n_vertices: int
    rows: np.ndarray

    def serves(
        self,
        record: "PreparedKinematics",
        activity: npt.NDArray[np.float64],
        stretch: npt.NDArray[np.float64],
        geometry: "Geometry",
        weights: "GpWeights",
        kernels: "RegnControlKernels",
        n_vertices: int,
    ) -> bool:
        return (
            self.record is record
            and self.geometry is geometry
            and self.weights is weights
            and self.kernels is kernels
            and self.n_vertices == n_vertices
            and np.shape(self.rows) == (n_vertices,)
            and _same_bits(self.activity, activity)
            and _same_bits(self.stretch, stretch)
        )


def _gradient_rows(
    kernels: "RegnControlKernels",
    matrix: npt.NDArray[np.float64],
    geometry: "Geometry",
    coefficient: npt.NDArray[np.float64],
    n_vertices: int,
) -> npt.NDArray[np.float64]:
    bound = kernels.transformed_gradient_bound
    if bound is None:
        raise RuntimeError("damping requires the transformed gradient kernel")
    rows: npt.NDArray[np.float64] = bound(
        matrix, geometry.gradN, geometry.elverts, geometry.gp2el, coefficient, n_vertices
    )
    return rows


@dataclass(frozen=True, slots=True)
class DampingTables:
    cfg: "Config"
    preparation: "KinematicPreparation"
    displacement: "ArrayField"
    velocity: "ArrayField"
    constants: np.ndarray
    layout: "GpLayout"
    cells: "CellActivity"
    rate_cap: float
    stretch: "ArrayField | None"  # sigma_min(F) per point; scales the BULK length only

    def _bulk_stretch(self) -> npt.NDArray[np.float64]:
        if self.stretch is None:
            raise RuntimeError("bulk damping requires the stretch field")
        return as_array(self.stretch.vec)

    def local_rows(
        self,
        geometry: "Geometry",
        weights: "GpWeights",
        kernels: "RegnControlKernels",
        n_vertices: int,
        prepared: "PreparedDampingRows | None" = None,
    ) -> npt.NDArray[np.float64]:
        """Return local numerical-damping row bounds [N s/m].

        prepared: a PreparedDampingRows left by geometric_rows, which can
        form these rows with its own in one pass over the mapped gradients.
        They are returned only when the accepted record, the activity, the
        stretch, the geometry, the weights, the kernels and the vertex
        count are the ones they were formed from; otherwise, and after
        every refusal of that pass, the rows are evaluated here.
        """
        record = self.preparation.force_state(
            as_array(self.displacement.vec), as_array(self.velocity.vec), geometry
        )
        activity = self.layout.active_weights(self.cfg, self.cells)
        if not np.all(np.isfinite(activity)) or np.any(activity < 0.0):
            raise ValueError("damping activity must be finite and nonnegative")
        stretch = self._bulk_stretch() if self.cfg.regularization.enable_bulk_visc else None
        if (
            prepared is not None
            and stretch is not None
            and prepared.serves(record, activity, stretch, geometry, weights, kernels, n_vertices)
        ):
            return prepared.rows
        matrix, coefficient = damping_point_values(
            record,
            activity,
            self.constants,
            stretch,
            weights.reference_weights,
            self.cfg,
            self.rate_cap,
        )
        return _gradient_rows(kernels, matrix, geometry, coefficient, n_vertices)

    def geometric_points(
        self,
        geometry: "Geometry",
        weights: "GpWeights",
        kernels: "RegnControlKernels | None" = None,
        damping: bool = False,
        used: list[Any] | None = None,
    ) -> tuple[npt.NDArray[np.float64], ...] | None:
        """Return (sign Cof/denom, coefficient, diagnostics), or None.

        Current prepared record, including an unaccepted trial inside a
        cell transaction: validating the new material/activity bound
        precedes final force acceptance. Exact u/v bits and geometry
        identity still have to match. Reading this bound does not accept
        the trial or publish a force. The coefficient is the GP weight
        times current activity times viscous_geometric_modulus. A live
        point with J <= 0 refuses, as the material bound does. Diagnostics
        use the vector order and units defined by geometric_point_values;
        MAX combines independent components, not quantities with common
        units. Computed by the kernels' native mirror when they carry one,
        else by geometric_point_values. damping: also return, as a fourth
        value, the bulk viscosity's damping coefficient of
        damping_point_values from the native mirror (bulk viscosity alone;
        the caller asks only when the bundle has that mirror). used: a list
        of the caller that receives [activity, a private copy of the
        stretch] as read here.
        """
        record = self.preparation.record
        if record is None or not record.matches(
            as_array(self.displacement.vec), as_array(self.velocity.vec), geometry=geometry
        ):
            raise RuntimeError("geometric bound requires current prepared kinematics")
        r = self.cfg.regularization
        if not (r.enable_bulk_visc or r.enable_strain_rate_viscosity):
            return None
        activity = self.layout.active_weights(self.cfg, self.cells)
        if not np.all(np.isfinite(activity)) or np.any(activity < 0.0):
            raise ValueError("damping activity must be finite and nonnegative")
        if not np.any(activity > 0.0):
            return None
        native_points = getattr(kernels, "geometric_points", None)
        if damping and native_points is None:
            raise ValueError("the combined damping request requires native geometric points")
        compute: Callable[..., tuple[npt.NDArray[np.float64], ...]] = (
            native_points or geometric_point_values
        )
        common = (
            as_array(self.velocity.vec).reshape(3, -1),
            geometry.elverts,
            geometry.gp2el,
            geometry.gradN,
            record.cofactor,
            record.determinant,
        )
        if r.enable_bulk_visc:
            if record.force_diagonal is None:
                raise RuntimeError("geometric bound requires prepared bulk diagonal rates")
            stretch = self._bulk_stretch()
            if used is not None:
                used[:] = [activity, np.array(stretch, dtype=np.float64, copy=True)]
            return compute(
                *common,
                record.force_diagonal,
                self.constants,
                stretch,
                activity,
                weights.reference_weights,
                self.cfg.limits.j_inv_min,
                self.rate_cap,
                r.bv_b1,
                r.bv_b2,
                **({"with_damping": True} if damping else {}),
            )
        # HG does not allocate the independently optional BV rate/stretch
        # fields. Its geometric bound uses the force's spatial L directly.
        arguments = (
            *common,
            np.zeros((len(activity), 3)),
            self.constants,
            np.ones(len(activity)),
            activity,
            weights.reference_weights,
            self.cfg.limits.j_inv_min,
            self.rate_cap,
            0.0,
            0.0,
            r.strain_rate_c1,
            r.strain_rate_c2,
        )
        return compute(*arguments)

    def geometric_rows(
        self,
        geometry: "Geometry",
        weights: "GpWeights",
        kernels: "RegnControlKernels",
        n_vertices: int,
        damping_rows: list[PreparedDampingRows | None] | None = None,
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Return geometric-stiffness row bounds [N/m] and diagnostics.

        Zero rows when neither bulk nor strain-rate viscosity is selected.
        damping_rows: a one-slot list of the caller. With bulk viscosity
        alone and a bundle that carries the pair kernel, the
        numerical-damping rows of the same prepared record are formed in
        the same pass (one mapping, two coefficient arrays; each row array
        is bit for bit the one its own call returns) and left in the slot
        as a PreparedDampingRows for local_rows. Without that shared
        evaluation the slot stays empty and local_rows evaluates its own
        rows.
        """
        r = self.cfg.regularization
        pair = getattr(kernels, "transformed_gradient_bound_pair", None)
        fused = (
            damping_rows is not None
            and pair is not None
            and r.enable_bulk_visc
            and not r.enable_strain_rate_viscosity
            and getattr(kernels, "geometric_points", None) is not None
        )
        used: list[npt.NDArray[np.float64]] | None = [] if fused else None
        points = self.geometric_points(geometry, weights, kernels, damping=fused, used=used)
        if points is None:
            return np.zeros(n_vertices), np.array([0.0, 0.0, 0.0, -np.inf])
        if used is not None and pair is not None and damping_rows is not None:
            matrix, coefficient, damping_diagnostics, damping = points
            rows, other = pair(
                matrix,
                geometry.gradN,
                geometry.elverts,
                geometry.gp2el,
                coefficient,
                damping,
                n_vertices,
            )
            if other is not None:
                record = self.preparation.record
                if record is None:
                    raise RuntimeError("lost prepared kinematics during damping evaluation")
                damping_rows[0] = PreparedDampingRows(
                    record,
                    used[0],
                    used[1],
                    geometry,
                    weights,
                    kernels,
                    n_vertices,
                    other,
                )
            return rows, damping_diagnostics
        matrix, coefficient, damping_diagnostics = points
        rows = _gradient_rows(kernels, matrix, geometry, coefficient, n_vertices)
        return rows, damping_diagnostics
