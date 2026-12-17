"""Per-step spectral budgets for variable-step central difference.

The staggered-coordinate step has trace 2-q_n*lambda, with
q_n=0.5*dt_n*(dt_(n-1)+dt_n). In synchronous velocity the step is the
velocity-Verlet map of interval dt_n, with trace 2-dt_n^2*lambda. Its
frozen undamped condition is dt_n^2*lambda<4. The q form implies this
condition for decreases, whereas the constant-step form is stricter under
growth.

The assembled element and constraint bounds share one safety budget:
q*(lam_elem + lam_constraint) <= (2*CFL)^2 < 4. No fixed channel partition
reserves unused material budget when contact dominates. The constraint
budget is mandatory, not an accuracy-policy option. Default contact rows
include their supplied spring, friction and geometric comparisons. Optional
CORNER_FORCE/composite secants sample event directions; they do not bound
arbitrary future contact transitions. Admission also applies the equal-step
stiffness/damping envelope at startup, with returns enabled, or with
positive damping, through runtime._coupled_inventory_step_cap.

This is a LOCAL frozen-operator check, not a stability theorem for a
product of variable-step updates. Even an undamped linear oscillator can
have an unstable periodic product while every step satisfies the q budget.
With bounded returns disabled, accepted increments cannot regrow. For fixed
positive mass and a fixed symmetric positive-semidefinite stiffness,
nonincreasing steps with h_first^2*lambda_max < 4 have a bounded discrete
energy (see nonincreasing_step_cap). That argument alone does not establish
stability for nonlinear or frictional adaptive dynamics or assign a
run-status label.

The default nodal bounded-return policy spends a finite fixed-operator norm
budget; it does not certify nonlinear impacts or interpret that budget as
physical work. Scalar budget helpers are pure. Current element bounds and
composite hooks also assemble owner-local nodal stiffness through
DistributedRegnControl under MPI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.fem.fields import as_array

from .bound_math import gradient_values, norm3, positive_product

if TYPE_CHECKING:
    from fractions import Fraction

    from imppy.config import Config
    from imppy.fem.gauss_points import GpLayout, GpState, GpWeights
    from imppy.fem.mass import NodalMass
    from imppy.fem.operators import Geometry
    from imppy.regncontrol.distributed import DistributedRegnControl
    from imppy.regncontrol.kernels import RegnControlKernels


@dataclass(frozen=True, slots=True)
class ReferenceWaveBound:
    """Reference elastic bound; not a nonlinear/variable-step certificate.

    For isotropic elasticity, ||K_ij(q)||_2 <= (|lambda|+2*mu) |grad N_i|
    |grad N_j| w_q. Assembled block row sums bound the mass-scaled
    spectrum. B-bar is an elementwise orthogonal projection of the
    volumetric strain and cannot increase its reference elastic energy.
    Free-component inverse masses handle constraints; a rigid projectile
    has no elastic rows. Subsequent deformation/contact caps remain
    independent. element_dt is a constant-step reference ceiling; actual
    selection also applies the live unequal-step material/coupled cap using
    dt_previous.
    """

    edge_dt: float
    element_dt: float
    lambda_reference: float
    # Includes rigid-projectile rows: its ordinary inverse masses are
    # nonzero. The pose projection normally leaves its barrier inactive,
    # but that is not a reason to omit it from a guaranteed reference
    # bound.
    lambda_barrier_reference: float | None = None

    @property
    def timestep(self) -> float:
        return min(self.edge_dt, self.element_dt)

    @classmethod
    def build(
        cls,
        cfg: Config,
        gp: GpLayout,
        geometry: Geometry,
        weights: GpWeights,
        mass: NodalMass,
        kernels: RegnControlKernels,
        edge_dt: float,
        activity: npt.NDArray[np.float64] | None = None,
    ) -> ReferenceWaveBound:
        from contextlib import nullcontext

        from imppy.mpi import distributed as ds

        nv = len(mass.array) // 3
        comm = mass.comm
        with (
            ds.collective_phase(comm, "reference wave rows") if comm is not None else nullcontext()
        ):
            modulus = np.abs(gp.kappa - (2.0 / 3.0) * gp.mu) + 2.0 * gp.mu
            if cfg.scenario.rigid_bullet:
                barrier_coefficient = (
                    positive_product(weights.reference_weights, modulus)
                    if activity is None
                    else positive_product(modulus, activity, weights.reference_weights)
                )
                barrier_rows = kernels.nodal_gradient_bound(
                    geometry.gradN, geometry.elverts, geometry.gp2el, barrier_coefficient, nv
                )
                modulus = np.where(gp.mat_idx == 0, modulus, 0.0)
            coefficient = (
                positive_product(weights.reference_weights, modulus)
                if activity is None
                else positive_product(modulus, activity, weights.reference_weights)
            )
            rows = kernels.nodal_gradient_bound(
                geometry.gradN, geometry.elverts, geometry.gp2el, coefficient, nv
            )
        if comm is not None:
            scratch = mass.vector.CreateVector()
            as_array(scratch)[:] = 0.0
            as_array(scratch)[:nv] = rows
            if cfg.scenario.rigid_bullet:
                as_array(scratch)[nv : 2 * nv] = barrier_rows
            ds.cumulate_partials(scratch)
            rows = as_array(scratch)[:nv]
            if cfg.scenario.rigid_bullet:
                barrier_rows = as_array(scratch)[nv : 2 * nv]
        inverse = mass.inverse.reshape(3, nv).max(axis=0)
        lam = _mass_scaled_max(rows, inverse)
        barrier_lam = _mass_scaled_max(barrier_rows, inverse) if cfg.scenario.rigid_bullet else lam
        # Carry invalid evidence in the same MAX collective, including rank
        # 0.
        if not math.isfinite(lam) or lam < 0.0:
            lam = math.inf
        if not math.isfinite(barrier_lam) or barrier_lam < 0.0:
            barrier_lam = math.inf
        if comm is not None:
            lam, barrier_lam = map(float, ds.reduce_max(comm, [lam, barrier_lam]))
        if not math.isfinite(lam) or not math.isfinite(barrier_lam):
            raise FloatingPointError("non-finite reference elastic wave bound")
        cap = 2.0 * cfg.time.cfl_safety / math.sqrt(lam) if lam > 0.0 else math.inf
        return cls(float(edge_dt), cap, lam, barrier_lam)


@dataclass(frozen=True, slots=True)
class TimestepSelection:
    """Diagnostic snapshot of an offered step, before end-time clipping.

    Values are the controller's already agreed scalars. Observing this
    record must not add agreements or feed a different timestep back into
    selection.
    """

    requested: float
    previous: float
    reference_wave: float
    deformation_wave: float
    element_J_min: float
    point_stretch_min: float
    composite: bool
    bulk_factor: float
    barrier_factor: float
    mass_factor: float
    contact_static: float
    contact_pairs: float
    constraint: float
    stable: float
    selected: float
    floor: float
    damping: float = math.inf
    material_barrier: float = math.inf
    # Assembled material-element cap, applied before channel selection and
    # copied here as detached evidence. It is not read back as live state.
    # deformation_wave is a separate reference/deformation proxy.
    s5_elem: float = math.inf
    # Diagnostic min(minJ**(1/3), sigma_min); not applied to the selected
    # step.
    det_scale: float = math.inf
    # Actual split-kick old inventory; no event leaves this lane inactive.
    old_inventory: float = math.inf
    # False for assembled nodal selection (the null-factor default);
    # contact_pairs is then the unscaled descriptive pair step, not a
    # competing ceiling.
    pair_ceiling: bool = True
    step_growth: bool = False

    @property
    def limiter(self) -> str:
        if self.selected < self.stable:
            return "proposal"  # request/accepted-interval policy, not a spectral channel
        bounds = {
            (
                "wave_viscosity_barrier" if self.pair_ceiling else "deformation_wave"
            ): self.deformation_wave * self.bulk_factor,
            "material_barrier": self.material_barrier,
            "contact_static": self.contact_static,
            "constraint": self.constraint,
            ("assembled_inventory" if self.step_growth else "numerical_damping"): self.damping,
        }
        if self.pair_ceiling:
            bounds["contact_pairs"] = self.contact_pairs
        bounds["old_inventory"] = self.old_inventory
        return min(bounds, key=bounds.__getitem__)


@dataclass(frozen=True, slots=True)
class DtState:
    """Mandatory material bound and optional composite accuracy memory.

    Holds residual history, its smoothed slope, accuracy-budget state and
    spectral caps. Selection refreshes s5_elem from every accepted material
    endpoint, independently of the accuracy toggle. Invalid bounds raise;
    no negative sentinel is an admissible timestep. acc_budget starts
    unresolved and is derived from the run when no explicit budget is
    supplied.
    """

    s5_elem: list  # cell: the S5 element-stability dt bound
    acc_budget: list  # cell: the accuracy budget, or None until resolved
    acc: list = field(default_factory=lambda: [1e9])
    lambda_elem: list = field(default_factory=lambda: [0.0])
    resid_prev: list = field(default_factory=lambda: [0.0])
    sdot_ema: list = field(default_factory=lambda: [0.0])
    budget_exhausted: list = field(default_factory=lambda: [False])
    warned: list = field(default_factory=lambda: [False])
    reference_wave: list = field(default_factory=lambda: [None])
    # evidence of the last element bound: (max material rows alone, max
    # viscous geometric rows alone, *the geometric rows' MAX evidence
    # lanes); lambda_elem is the max of their sum
    lambda_parts: list = field(default_factory=lambda: [None])


@dataclass(frozen=True, slots=True)
class PrepassBound:
    """Detached contact rows and pair timestep after a surface rebuild.

    contact_rows and damping_rows are owner-complete local-vertex rows
    [N/m] and [N*s/m], NOT mass-scaled bounds. Selection combines stiffness
    with current CORNER_FORCE rows and contracts both against current
    inverse mass. Only the already mass-scaled pair timestep [s] needs the
    stored mass baseline. Arrays are copied and read-only, so transaction
    rollback can retain this record by identity even after live contact
    buffers have been reused.
    """

    dt_pair_min: float
    contact_rows: np.ndarray
    mass: np.ndarray
    damping_rows: np.ndarray | None = None

    def __post_init__(self) -> None:
        rows = np.array(self.contact_rows, dtype=float, copy=True)
        mass = np.array(self.mass, dtype=float, copy=True)
        damping = (
            np.zeros_like(rows)
            if self.damping_rows is None
            else np.array(self.damping_rows, dtype=float, copy=True)
        )
        if (
            mass.ndim != 1
            or mass.size % 3
            or rows.shape != (mass.size // 3,)
            or damping.shape != rows.shape
        ):
            raise ValueError("prepass rows must use local vertex numbering")
        if (
            not np.isfinite(self.dt_pair_min)
            or self.dt_pair_min < 0.0
            or not np.all(np.isfinite(rows))
            or not np.all(np.isfinite(mass))
            or not np.all(np.isfinite(damping))
            or np.any(damping < 0.0)
            or np.any(mass < 0.0)
        ):
            raise ValueError("non-finite or invalid contact prepass")
        np.maximum(rows, 0.0, out=rows)
        rows.setflags(write=False)
        damping.setflags(write=False)
        mass.setflags(write=False)
        object.__setattr__(self, "contact_rows", rows)
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "damping_rows", damping)

    def __deepcopy__(self, memo: dict[int, Any]) -> PrepassBound:
        # Checkpoints can share this frozen record. NumPy deep copies
        # would make the restored rows and mass baseline writable.
        return self

    def pair_timestep(
        self,
        m_now: npt.NDArray[np.float64],
        live: npt.NDArray[np.bool_],
        n_verts: int,
        *,
        damped: bool = True,
    ) -> float:
        """Rescale the pair bound after relumps at the oscillator's power.

        `damped` selects it: k h^2 + 2 c h = 4 m gives h = 2 sqrt(m/k) with
        no damping, so the bound follows sqrt(f), and h ~ 2m/c when damping
        dominates, which follows f. The default stays the damped floor, and
        the caller -- which is the only place that knows the contact
        damping ratio -- opts out. The live bound in
        StabilityRuntime.select applies the same rule, so the two cannot
        disagree about the same pair.
        """
        f = mass_transition_factor(self.mass, m_now, live, n_verts, stiffness=self.contact_rows)
        return self.dt_pair_min * (f if damped else math.sqrt(f))


@dataclass(slots=True)
class StepTransitions:
    """Shared selection history, apart from current mass and GP kinematics.

    Contact publishes prepass after a surface rebuild; selection consumes
    it once. mass_base spans ALL relumps since the last selection.
    previous_J stores the previous selection's determinant for the viscous
    increment cap. Relumps mark constraint rows dirty on every rank.
    Transactions restore that flag and prepass; they do not advance either
    selection baseline.
    """

    prepass: PrepassBound | None = None
    mass_base: np.ndarray | None = None
    previous_J: np.ndarray | None = None
    constraint_rows_dirty: bool = False
    # A successful transaction already validated this accepted endpoint for
    # this previous-step size. Consumed once by selection; invalidated when
    # new metrics start, before the ensuing constitutive return.
    element_bound_step: float | None = None


def barrier_stiffness_bound(ratio: float, reference: ReferenceWaveBound) -> float:
    """Return the frozen GP barrier bound from its elastic majorant.

    ratio = max ||dP_dc/dF||/(K+4mu/3), dimensionless. The reference
    block-row coefficient |K-2mu/3|+2mu >= K+4mu/3, so its assembled,
    current-mass bound times ratio dominates the barrier operator. This
    global product is deliberately conservative. Transactions
    refresh/restore the reference bound with mass/activity; no
    current-deformation factor belongs here. It is not a proof through
    future activation or changing timesteps.
    """
    ratio = float(ratio)
    if not math.isfinite(ratio) or ratio < 0:
        raise ValueError("invalid barrier stiffness ratio")
    if ratio == 0:
        return 0.0
    if reference is None or reference.lambda_barrier_reference is None:
        raise ValueError("active barrier requires its reference stiffness bound")
    bound = ratio * reference.lambda_barrier_reference
    if not math.isfinite(bound) or bound < 0:
        raise ValueError("invalid barrier reference stiffness bound")
    return bound


def _mass_scaled_max(rows: npt.NDArray[np.float64], inverse: npt.NDArray[np.float64]) -> float:
    # Invalid evidence must reach the existing MAX agreement, rather than
    # throwing locally after shared-row accumulation and stranding its
    # peers.
    if (
        np.any(~np.isfinite(rows))
        or np.any(rows < 0.0)
        or np.any(~np.isfinite(inverse))
        or np.any(inverse < 0.0)
    ):
        return math.inf
    return float(np.max(positive_product(rows, inverse))) if len(rows) else 0.0


def nodal_gradient_bound(
    grad: npt.ArrayLike,
    vertices: npt.ArrayLike,
    gp2el: npt.ArrayLike,
    coefficient: npt.ArrayLike,
    n_vertices: int,
) -> npt.NDArray[np.float64]:
    """Ordered Python reference for positive GP block-row contributions.

    Bounded scratch (4096 points); zero-padded gradients have zero weight.
    This geometry kernel has no constitutive or communication policy.
    """
    grad, vertices, gp2el = gradient_values(grad), np.asarray(vertices), np.asarray(gp2el)
    coefficient = gradient_values(coefficient)
    if (
        type(n_vertices) is not int
        or n_vertices < 0
        or grad.ndim != 3
        or vertices.ndim != 2
        or grad.shape[1:] != (vertices.shape[1], 3)
        or not 1 <= vertices.shape[1] <= 8
        or gp2el.shape != (len(grad),)
        or coefficient.shape != (len(grad),)
    ):
        raise ValueError("invalid gradient-bound shapes")
    if (
        vertices.dtype.kind not in "iu"
        or gp2el.dtype.kind not in "iu"
        or np.any(gp2el < 0)
        or np.any(gp2el >= len(vertices))
        or np.any(vertices < 0)
        or np.any(vertices >= n_vertices)
    ):
        raise ValueError("invalid gradient-bound connectivity")
    if (
        not np.all(np.isfinite(grad))
        or not np.all(np.isfinite(coefficient))
        or np.any(coefficient < 0)
    ):
        raise ValueError("gradient bound requires finite gradients and nonnegative coefficients")
    out = np.zeros(n_vertices)
    for begin in range(0, len(grad), 4096):
        sl = slice(begin, begin + 4096)
        g = grad[sl]
        norms = norm3(g)
        total = np.zeros(len(g))
        for j in range(g.shape[1]):
            total += norms[:, j]
        values = positive_product(coefficient[sl, None], norms, total[:, None])
        np.add.at(out, vertices[gp2el[sl]].ravel(), values.ravel())
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("non-finite gradient-bound rows")
    return out


_NORMAL_MIN = float.fromhex("0x1p-1022")


def _normal_or_zero(value: float, zero: bool) -> bool | np.bool_:
    return math.isfinite(value) and (value == 0.0 if zero else value >= _NORMAL_MIN)


def _fraction_bound(value: Fraction, *, upward: bool) -> float:
    """Convert a nonnegative exceptional-range value to float, directed."""
    try:
        result = float(value)
    except OverflowError:
        return math.inf if upward else math.nextafter(math.inf, 0.0)
    if not math.isfinite(result):
        return result if upward else math.nextafter(math.inf, 0.0)
    from fractions import Fraction

    represented = Fraction(result)
    if upward and represented < value:
        return math.nextafter(result, math.inf)
    if not upward and represented > value:
        return math.nextafter(result, 0.0)
    return result


def _exceptional_step_cap(
    lam: float,
    rate: Fraction | float,
    target: float,
    previous: float,
    *,
    undamped_cap: float | None = None,
) -> float:
    """Largest finite float satisfying A*d*d+B*d<=R from original dyadics.

    Time scaling keeps both positive coefficients at most one and one at
    least one quarter. Only the bounded square root uses floating
    arithmetic; the final bracket is checked against the exact original
    polynomial.
    """
    from fractions import Fraction

    p, c = Fraction(previous), Fraction(rate)
    if undamped_cap is None:
        a = Fraction(lam) / 2
    elif math.isinf(undamped_cap):
        a = Fraction(0)
    else:
        cap = Fraction(undamped_cap)
        a = 4 / (cap * (p + cap))
    b, remainder = a * p + c, Fraction(target) - p * c
    return _exceptional_quadratic_cap(a, b, remainder)


def _exceptional_quadratic_cap(a: Fraction, b: Fraction, remainder: Fraction) -> float:
    """Return the original exact positive quadratic root/bracket."""
    from fractions import Fraction

    if remainder <= 0:
        return 0.0
    if not a and not b:
        return math.nextafter(math.inf, 0.0)

    def floor_log2(value: Fraction) -> int:
        numerator, denominator = value.numerator, value.denominator
        exponent = numerator.bit_length() - denominator.bit_length()
        if (
            (numerator < (denominator << exponent))
            if exponent >= 0
            else ((numerator << -exponent) < denominator)
        ):
            exponent -= 1
        return exponent

    powers = []
    if b:
        powers.append(floor_log2(remainder / b))
    if a:
        powers.append(floor_log2(remainder / a) // 2)
    exponent = min(powers)
    scale = Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)
    aa, bb = float(a * scale * scale / remainder), float(b * scale / remainder)
    root = 2.0 / (bb + math.hypot(bb, 2.0 * math.sqrt(aa)))
    try:
        result = math.ldexp(root, exponent)
    except OverflowError:
        result = math.nextafter(math.inf, 0.0)
    if not math.isfinite(result):
        result = math.nextafter(math.inf, 0.0)

    def admitted(value: float) -> bool:
        x = Fraction(value)
        return (a * x + b) * x <= remainder

    while result > 0.0 and not admitted(result):
        result = math.nextafter(result, 0.0)
    following = math.nextafter(result, math.inf)
    while math.isfinite(following) and admitted(following):
        result = following
        following = math.nextafter(result, math.inf)
    return result


def bulk_viscosity_factor(
    linear: float, quadratic: float, length: float, wave: float, compression: float
) -> float:
    """Wave cap, without cancellation or intermediate range loss.

    The current assembled damping bound remains independently mandatory.
    This only evaluates sqrt(1+xi**2)-xi, xi=b1+b2**2*(L/c)*compression.
    Ordinary xi<=1 retains the original operation associations. Exceptional
    original coefficients use an exact polynomial root, never a tiny floor.
    """
    linear, quadratic, length, wave, compression = map(
        float, (linear, quadratic, length, wave, compression)
    )
    if (
        not all(
            math.isfinite(x) and x >= 0.0 for x in (linear, quadratic, length, wave, compression)
        )
        or wave == 0.0
    ):
        raise ValueError(
            "bulk viscosity factor requires finite nonnegative scales and positive wave speed"
        )
    ordinary = True
    if quadratic == 0.0 or length == 0.0 or compression == 0.0:
        xi = linear
    else:
        try:
            square = quadratic**2
            ratio = length / wave
            weighted = square * ratio
            term = weighted * compression
            xi = linear + term
            ordinary = all(_normal_or_zero(x, False) for x in (square, ratio, weighted, term, xi))
        except OverflowError:
            ordinary = False
    if ordinary:
        if xi <= 1.0:
            return math.sqrt(1.0 + xi * xi) - xi
        reciprocal = 1.0 / xi
        factor = reciprocal / (math.hypot(1.0, reciprocal) + 1.0)
        if _normal_or_zero(factor, False):
            return factor
    # Each input is finite, even if the intermediate xi is not
    # representable. The positive factor solves y*y+2*xi*y=1; the existing
    # exact root bracket accepts rational coefficients too. Zero means no
    # positive float fits.
    from fractions import Fraction

    xi_exact = Fraction(linear) + Fraction(quadratic) ** 2 * Fraction(length) * Fraction(
        compression
    ) / Fraction(wave)
    return _exceptional_step_cap(2.0, 2 * xi_exact, 1.0, 0.0)


def _damping_remainder(budget: float, previous: float, rate: float) -> float | None:
    """Return the fast-path budget or defer to the exact step solver.

    Subtracting a rounded product can lose most of a small remainder.
    When the remainder is at least as large as the product, subtraction
    cannot amplify the product's relative error. Otherwise the caller
    forms the polynomial from the original operands.
    """
    used = previous * rate
    remaining = budget - used
    if remaining < used or remaining < _NORMAL_MIN:
        return None
    return remaining if _normal_or_zero(used, previous == 0.0 or rate == 0.0) else None


def damped_step_cap(undamped_cap: float, previous: float, rate: float) -> float:
    """Frozen kick/drift budget q*lambda + 2*h*rate <= 4.

    h=(previous+dt)/2, q=h*dt. Infer the conservative stiffness budget from
    the already selected undamped cap. A previous half interval that alone
    exhausts damping leaves no positive step: return zero, never floor.
    This is not a stability proof for an arbitrary variable-step sequence.
    """
    undamped_cap, previous, rate = map(float, (undamped_cap, previous, rate))
    if not (
        math.isfinite(rate)
        and rate >= 0.0
        and previous >= 0.0
        and math.isfinite(previous)
        and undamped_cap >= 0.0
    ):
        raise ValueError("invalid damped timestep inputs")
    # A different safety channel may already have exhausted its budget.
    # Preserve the stop cap; do not divide by it or replace it with a
    # floor.
    if undamped_cap == 0.0:
        return 0.0
    if rate == 0.0:
        return undamped_cap
    remainder = _damping_remainder(4.0, previous, rate)
    if remainder is not None:
        span = previous + undamped_cap
        denominator = undamped_cap * span
        if _normal_or_zero(denominator, False):
            lam = 8.0 / denominator
            half = 0.5 * lam
            term = half * previous
            b = term + rate
            square = (2.0 * lam) * remainder
            if (
                _normal_or_zero(lam, False)
                and _normal_or_zero(half, False)
                and _normal_or_zero(term, previous == 0.0)
                and _normal_or_zero(b, False)
                and _normal_or_zero(square, False)
            ):
                divisor = b + math.hypot(b, math.sqrt(square))
                numerator = 2.0 * remainder
                if _normal_or_zero(divisor, False) and _normal_or_zero(numerator, False):
                    result = numerator / divisor
                    if _normal_or_zero(result, False):
                        return min(undamped_cap, result)
    return min(
        undamped_cap, _exceptional_step_cap(0.0, rate, 4.0, previous, undamped_cap=undamped_cap)
    )


def coupled_step_cap(
    lambda_bound: float, damping_rate: float, budget: float, dt_prev: float
) -> float:
    """Largest frozen kick/drift step with q*lambda + 2*h*rate <= budget.

    Here h=(dt_prev+dt)/2 and q=h*dt. Stiffness has units 1/s^2, damping
    has units 1/s. Their SUM receives one dimensionless budget; separate
    undamped and damped caps cannot establish this inequality. At constant
    step, budget <= 4 gives the usual sufficient scalar/SPD frozen-operator
    bound. It does not certify changing-step products, nonlinear contact
    transitions, or a nonconservative tangent's positivity. Nonfinite
    operator bounds refuse the step. No positive step is available if the
    previous half interval already exhausts the damping budget.
    """
    lam, rate, target, previous = map(float, (lambda_bound, damping_rate, budget, dt_prev))
    if not (
        math.isfinite(target) and target >= 0.0 and math.isfinite(previous) and previous >= 0.0
    ):
        raise ValueError("invalid coupled timestep budget or previous step")
    if not (math.isfinite(lam) and lam >= 0.0 and math.isfinite(rate) and rate >= 0.0):
        return 0.0
    remainder = _damping_remainder(target, previous, rate)
    if remainder is not None:
        if lam == 0.0:
            if rate == 0.0:
                return 1e9
            result = remainder / rate
            if _normal_or_zero(result, False):
                return result
        else:
            half = 0.5 * lam
            term = half * previous
            b = term + rate
            # Retain the original square-root and division associations.
            radical = math.sqrt(2.0) * math.sqrt(lam) * math.sqrt(remainder)
            denominator = b + math.hypot(b, radical)
            quotient = remainder / denominator if denominator else 0.0
            if (
                _normal_or_zero(half, False)
                and _normal_or_zero(term, previous == 0.0)
                and _normal_or_zero(b, previous == 0.0 and rate == 0.0)
                and _normal_or_zero(radical, False)
                and _normal_or_zero(denominator, False)
                and _normal_or_zero(quotient, False)
            ):
                result = 2.0 * quotient
                if _normal_or_zero(result, False):
                    return result
    if lam == 0.0 and rate == 0.0:
        return 1e9 if target > 0.0 else 0.0
    return _exceptional_step_cap(lam, rate, target, previous)


def _exceptional_event_cap(
    lam_old: float, lam_new: float, rate_old: float, rate_new: float, target: float, previous: float
) -> float:
    """Solve the exact old/new polynomial, keeping the original bracket."""
    from imppy.cpp._exact_binary64 import binary64

    p = binary64(previous)
    a = binary64(lam_new) / 2
    b = binary64(lam_old) / 2 * p + binary64(rate_new)
    remainder = binary64(target) - p * binary64(rate_old)
    return _exceptional_quadratic_cap(a, b, remainder)


def event_step_cap(
    lambda_old: float,
    lambda_new: float,
    rate_old: float,
    rate_new: float,
    budget: float,
    dt_prev: float,
) -> float:
    """Return the largest step x after an event with an old-inventory kick.

    With a pending event the kick is
    v += (dt_prev/2) a_old + (x/2) a_new, both forces at the completed
    endpoint (NodalDynamics.kick). The frozen split kick's coefficient
    budget, in the row-sum convention of coupled_step_cap, is
        E(x) = x/2 (dt_prev lambda_old + x lambda_new)
               + dt_prev rate_old + x rate_new,
    old rows over half the completed step, new rows over half the next one.
    This returns the largest x with E(x) <= budget: the statements of the
    one-inventory cap with the old rows where the old half kick enters,
        remainder = budget - dt_prev rate_old,
        b = (lambda_old/2) dt_prev + rate_new,
        quadratic coefficient lambda_new/2,
    so that old = new is that cap, operation for operation. E is a row-sum
    coefficient budget of the frozen split kick, not an amplification,
    passivity, or general changing-step stability proof.
    E(0) = dt_prev rate_old: exhaustion refuses a positive step unless the
    polynomial is constant and equals the budget. Nonfinite or negative
    rows refuse. lambda_new = 0 < lambda_old is the linear case.
    """
    lo, ln, ro, rn, target, previous = map(
        float, (lambda_old, lambda_new, rate_old, rate_new, budget, dt_prev)
    )
    # Unchanged rows use the same bound as a step without an event.
    if lo == ln and ro == rn:
        return coupled_step_cap(lo, ro, target, previous)
    if not (
        math.isfinite(target) and target >= 0.0 and math.isfinite(previous) and previous >= 0.0
    ):
        raise ValueError("invalid coupled timestep budget or previous step")
    if not (
        math.isfinite(lo)
        and lo >= 0.0
        and math.isfinite(ln)
        and ln >= 0.0
        and math.isfinite(ro)
        and ro >= 0.0
        and math.isfinite(rn)
        and rn >= 0.0
    ):
        return 0.0
    # A constant polynomial permits every step even at exact budget
    # equality. Test original operands, not a product that can underflow to
    # zero.
    if ln == 0.0 and (lo == 0.0 or previous == 0.0) and rn == 0.0:
        from imppy.cpp._exact_binary64 import binary64

        return 1e9 if binary64(previous) * binary64(ro) <= binary64(target) else 0.0
    remainder = _damping_remainder(target, previous, ro)
    if remainder is not None:
        if ln == 0.0 and lo == 0.0:
            if rn == 0.0:
                return 1e9
            result = remainder / rn
            if _normal_or_zero(result, False):
                return result
        elif ln == 0.0:
            # Linear case, with the underflow guards of the quadratic
            # branch.
            half = 0.5 * lo
            term = half * previous
            slope = term + rn
            result = remainder / slope if slope else 0.0
            if (
                _normal_or_zero(half, False)
                and _normal_or_zero(term, previous == 0.0)
                and _normal_or_zero(slope, False)
                and _normal_or_zero(result, False)
            ):
                return result
        else:
            half = 0.5 * lo
            term = half * previous
            b = term + rn
            # Retain the original square-root and division associations.
            radical = math.sqrt(2.0) * math.sqrt(ln) * math.sqrt(remainder)
            denominator = b + math.hypot(b, radical)
            quotient = remainder / denominator if denominator else 0.0
            if (
                _normal_or_zero(half, lo == 0.0)
                and _normal_or_zero(term, previous == 0.0 or lo == 0.0)
                and _normal_or_zero(b, (previous == 0.0 or lo == 0.0) and rn == 0.0)
                and _normal_or_zero(radical, False)
                and _normal_or_zero(denominator, False)
                and _normal_or_zero(quotient, False)
            ):
                result = 2.0 * quotient
                if _normal_or_zero(result, False):
                    return result
    return _exceptional_event_cap(lo, ln, ro, rn, target, previous)


def nonincreasing_step_cap(cap: float, previous: float) -> float:
    """Cap against the last accepted interval; previous=0 is startup.

    This closes the periodic step-regrowth oscillator, without changing
    force or rescaling velocity. In synchronous velocity w, the fixed-M/K
    undamped update is velocity Verlet and preserves, for each constant h,
      E_h = (w.T M w + q.T (K-h*h*K M^-1 K/4) q)/2.
    If K is symmetric positive semidefinite, lambda_max <= L and h0*h0*L<4,
    gamma(h)=1-h*h*L/4 is positive. A decrease h_old -> h_new changes E_h
    by (h_old^2-h_new^2)*q.T K M^-1 K q/8, at most
    (gamma_new/gamma_old-1)*E_old. Thus E_h/gamma(h) never increases at
    step changes, and bounds physical kinetic plus elastic energy
    uniformly. Zero-stiffness modes may still drift. Changing M/K, damping,
    indefinite tangents and nonlinear/frictional dynamics require separate
    reasoning; a physical instability is never suppressed by this policy.
    """
    cap, previous = float(cap), float(previous)
    if math.isnan(cap) or cap < 0.0 or not math.isfinite(previous) or previous < 0.0:
        raise ValueError("invalid nonincreasing timestep cap or previous interval")
    return min(cap, previous) if previous > 0.0 else cap


def _regrowth_level_upper(dt: float, lam: float) -> float:
    """Return an outward binary64 upper bound of 1/(1-dt^2*L/4)."""
    if lam == 0.0:
        return 1.0
    square = math.nextafter(float(dt) * float(dt), math.inf)
    z = math.nextafter(square * float(lam), math.inf) * 0.25
    gamma = math.nextafter(1.0 - z, -math.inf)
    return math.nextafter(1.0 / gamma, math.inf) if gamma > 0.0 else math.inf


@dataclass(slots=True)
class StepRegrowth:
    """Bounded timestep returns with O(1) storage and a gain budget.

    For fixed positive M and symmetric PSD K, synchronous velocity Verlet
    preserves E_h=(w'Mw+u'(K-h^2 KM^-1 K/4)u)/2. With gamma(h)=1-h^2 L/4,
    gamma H<=E_h<=H. A decrease does not increase E_h/gamma; an increase
    a->b costs gamma(a)/gamma(b). The upward gain carrier never refills.
    Changed M/K, damping and nonsmooth laws invalidate a global trajectory
    theorem; known mass/activity changes cancel offers and retain the spent
    budget.

    target [s] is fixed by the first accepted step, reference-wave ceiling
    and caller's maximum. The production selector offers a return only when
    its available ceiling reaches that target. budget_cap can give a
    smaller final return when the remaining gain budget cannot fund the
    target. gain never decreases; metric_change cancels an offer without
    refilling it.
    """

    gain_max: float
    target: float = 0.0
    gain: float = 1.0
    started: bool = False
    closed: bool = False
    offer: tuple | None = None  # (offered dt, selection L, closing)
    last_lam: float = -1.0

    @classmethod
    def build(cls, cfl: float) -> StepRegrowth:
        from fractions import Fraction

        c = Fraction(float(cfl))
        if not 0 < c < 1:
            raise ValueError("step return requires 0 < CFL < 1")
        return cls(_fraction_bound(1 / (1 - c * c), upward=False))

    def may_grow(self, previous: float) -> bool:
        return (
            self.started
            and not self.closed
            and self.gain < self.gain_max
            and 0.0 < previous < self.target
        )

    def _gain_after(self, previous: float, dt: float, lam: float) -> Fraction | None:
        """Exact-binary comparison only at startup or a growth decision."""
        from fractions import Fraction

        p, d, L = map(Fraction, (float(previous), float(dt), float(lam)))
        numerator, denominator = 1 - p * p * L / 4, 1 - d * d * L / 4
        if numerator <= 0 or denominator <= 0:
            return None
        return Fraction(self.gain) * numerator / denominator

    def budget_cap(self, previous: float, lam: float, ceiling: float) -> float:
        """Form an analytic candidate, admit gain exactly, round down."""
        from fractions import Fraction

        previous, lam, ceiling = map(float, (previous, lam, ceiling))
        if not (
            math.isfinite(previous)
            and previous >= 0.0
            and math.isfinite(lam)
            and lam >= 0.0
            and math.isfinite(ceiling)
            and ceiling > 0.0
        ):
            return 0.0
        upper = Fraction(self.gain_max)
        value = self._gain_after(previous, ceiling, lam)
        if value is not None and value <= upper:
            return ceiling
        if lam == 0.0:
            return previous
        gamma = 1 - Fraction(previous) ** 2 * Fraction(lam) / 4
        square = 4 * (1 - Fraction(self.gain) * gamma / upper) / Fraction(lam)
        if gamma <= 0 or square <= 0:
            return previous
        candidate = min(ceiling, math.sqrt(_fraction_bound(square, upward=False)))
        for _ in range(16):
            value = self._gain_after(previous, candidate, lam)
            if value is not None and value <= upper:
                return candidate
            candidate = math.nextafter(candidate, 0.0)
        # Optional growth cannot make a previously valid step refuse.
        return previous

    def propose(self, previous: float, lam: float) -> tuple[float, bool]:
        """Return (offered interval [s], close-on-acceptance flag).

        The caller checks the current physical/operator ceiling separately.
        This offer uses the stored target and the remaining amplification
        budget.
        """
        cap = self.budget_cap(previous, lam, self.target)
        return cap, cap < self.target

    def metric_change(self) -> None:
        self.offer = None

    def commit(
        self,
        previous: float,
        dt: float,
        lam: float,
        wave: float,
        maximum: float,
        *,
        admission: tuple[float, float, bool] | None = None,
    ) -> None:
        previous, dt, lam = map(float, (previous, dt, lam))
        was_started = self.started
        if not self.started:
            value = self._gain_after(0.0, dt, lam)
            if value is None or value > self.gain_max:
                raise ValueError("initial step exceeds its return amplification budget")
            self.gain = _fraction_bound(value, upward=True)
            self.target = min(float(wave), dt, float(maximum))
            self.started = True
        elif dt > previous:
            offer = self.offer if admission is None else admission
            if offer is None or dt > offer[0]:
                raise ValueError("step return has no matching controller offer")
            value = self._gain_after(previous, dt, max(lam, offer[1]))
            if value is None or value > self.gain_max:
                raise ValueError("step return exceeds its cumulative amplification budget")
            self.gain = _fraction_bound(value, upward=True)
            self.closed = self.closed or offer[2]
        # A changed operator comparison can close growth, never replenish
        # it. It supplies no global physical-energy certificate across that
        # change.
        if was_started and lam != self.last_lam:
            level = _regrowth_level_upper(dt, lam)
            if level > self.gain_max:
                self.closed = True
            else:
                self.gain = max(self.gain, level)
        self.last_lam = lam
        self.closed = self.closed or self.gain >= self.gain_max
        self.offer = None


@dataclass(frozen=True, slots=True)
class FrozenStepBound:
    """Fresh pre-kick coefficient evidence, no trajectory certificate."""

    cap: float
    lambda_bound: float
    damping_rate: float
    budget: float
    previous: float
    old_lambda: float | None = None
    old_rate: float | None = None
    ordinary_cap: float = math.inf
    event_cap: float = math.inf
    admitted: float = 0.0  # explicit bounded-return offer, never config alone
    equal_step: bool = False  # growth/startup use max(previous,dt) envelope
    return_lambda: float = 0.0  # selection/live maximum used by the gain charge
    return_closing: bool = False
    # Report-only current contact inventory: None is unmeasured, +inf means
    # the producer counted no admitted pairs. Never a timestep restriction.
    contact_pair_step: float | None = None

    def ordinary_measure(self, dt: float) -> float:
        dt = float(dt)
        previous = max(self.previous, dt) if self.equal_step else self.previous
        span = previous + dt
        half = 0.5 * span
        stiffness = dt * self.lambda_bound
        damping = 2.0 * self.damping_rate
        coefficient = stiffness + damping
        result = half * coefficient
        values = (dt, previous, self.lambda_bound, self.damping_rate)
        if not all(math.isfinite(v) and v >= 0.0 for v in values):
            return result  # Invalid original evidence is never replayed as finite.
        if (
            _normal_or_zero(span, dt == 0.0 and self.previous == 0.0)
            and _normal_or_zero(half, dt == 0.0 and self.previous == 0.0)
            and _normal_or_zero(stiffness, dt == 0.0 or self.lambda_bound == 0.0)
            and _normal_or_zero(damping, self.damping_rate == 0.0)
            and _normal_or_zero(coefficient, stiffness == 0.0 and damping == 0.0)
            and _normal_or_zero(result, span == 0.0 or coefficient == 0.0)
        ):
            return result
        from fractions import Fraction

        exact = (
            (Fraction(previous) + Fraction(dt))
            * (Fraction(dt) * Fraction(self.lambda_bound) + 2 * Fraction(self.damping_rate))
            / 2
        )
        return _fraction_bound(exact, upward=True)

    def event_measure(self, dt: float) -> float | None:
        """Return the event measure E(dt) of event_step_cap.

        None without the old rows of a pending event. Formed as (A_old
        + A_new)/2 with A_old = previous (dt old_lambda + 2 old_rate) and
        A_new = dt (dt lambda + 2 rate); outside the normal range of any
        intermediate, the exact value rounded upward.
        """
        if self.old_lambda is None or self.old_rate is None:
            return None
        dt = float(dt)
        old_stiffness = dt * self.old_lambda
        old_damping = 2.0 * self.old_rate
        old_coefficient = old_stiffness + old_damping
        old = self.previous * old_coefficient
        stiffness = dt * self.lambda_bound
        damping = 2.0 * self.damping_rate
        coefficient = stiffness + damping
        new = dt * coefficient
        total = old + new
        result = 0.5 * total
        values = (
            dt,
            self.previous,
            self.lambda_bound,
            self.damping_rate,
            self.old_lambda,
            self.old_rate,
        )
        if not all(math.isfinite(v) and v >= 0.0 for v in values):
            return result  # Invalid original evidence is never replayed as finite.
        if (
            _normal_or_zero(old_stiffness, dt == 0.0 or self.old_lambda == 0.0)
            and _normal_or_zero(old_damping, self.old_rate == 0.0)
            and _normal_or_zero(old_coefficient, old_stiffness == 0.0 and old_damping == 0.0)
            and _normal_or_zero(old, self.previous == 0.0 or old_coefficient == 0.0)
            and _normal_or_zero(stiffness, dt == 0.0 or self.lambda_bound == 0.0)
            and _normal_or_zero(damping, self.damping_rate == 0.0)
            and _normal_or_zero(coefficient, stiffness == 0.0 and damping == 0.0)
            and _normal_or_zero(new, dt == 0.0 or coefficient == 0.0)
            and _normal_or_zero(total, old == 0.0 and new == 0.0)
            and _normal_or_zero(result, total == 0.0)
        ):
            return result
        from fractions import Fraction

        x, p = Fraction(dt), Fraction(self.previous)
        exact = (
            p * (x * Fraction(self.old_lambda) + 2 * Fraction(self.old_rate))
            + x * (x * Fraction(self.lambda_bound) + 2 * Fraction(self.damping_rate))
        ) / 2
        return _fraction_bound(exact, upward=True)

    def measure(self, dt: float) -> float:
        """Return the measure the acceptance test bounds."""
        ordinary = self.ordinary_measure(dt)
        event = self.event_measure(dt)
        if event is None:
            return ordinary
        if math.isnan(ordinary) or math.isnan(event):
            return math.nan
        return max(ordinary, event)

    def accepts(self, dt: float) -> bool | np.bool_:
        dt = float(dt)
        tol = 256.0 * np.finfo(float).eps
        rows: tuple[float, ...] = (self.previous, self.lambda_bound, self.damping_rate, self.budget)
        if self.old_lambda is not None or self.old_rate is not None:
            if self.old_lambda is None or self.old_rate is None:
                return False
            rows = (*rows, self.old_lambda, self.old_rate)
        admissible = (
            math.isfinite(dt)
            and dt > 0.0
            and self.cap > 0.0
            and all(math.isfinite(v) and v >= 0.0 for v in rows)
            and math.isfinite(self.admitted)
            and self.admitted >= 0.0
            and (self.previous == 0.0 or dt <= max(self.previous, self.admitted))
            and dt <= self.cap * (1.0 + tol)
        )
        if not admissible:
            return False
        measured = self.measure(dt)
        return math.isfinite(measured) and measured <= self.budget * (1.0 + tol)


def stability_budget_values(
    dt: float,
    lambda_elem: float,
    lambda_constraint: float,
    cfl: float,
    dt_prev: float | None = None,
) -> tuple[float, ...]:
    """Return the staggered-variable q_n*lambda reporting measures.

    With
      v_(n+1/2) = v_(n-1/2) + 0.5*(dt_(n-1)+dt_n)*a_n
      u_(n+1)   = u_n + dt_n*v_(n+1/2),
    the staggered-coordinate trace uses q_n*lambda, where
    q_n = 0.5*dt_n*(dt_(n-1)+dt_n). It reduces to dt^2*lambda at constant
    step. The total operator receives (2*CFL)^2; the returned constraint
    allowance is its residual after the realized element contribution.
    Admission also applies the equal-step envelope where required; these
    reporting measures alone do not certify a variable-step trajectory.
    """
    dt_n = max(float(dt), 0.0)
    dt_m = dt_n if dt_prev is None else max(float(dt_prev), 0.0)
    half = 0.5 * dt_n
    span = dt_m + dt_n
    qn = half * span
    le = max(float(lambda_elem), 0.0)
    lc = max(float(lambda_constraint), 0.0)
    elem_limit = (2.0 * float(cfl)) ** 2
    element, constraint, total_operator = qn * le, qn * lc, le + lc
    total = qn * total_operator
    constraint_limit = max(elem_limit - element, 0.0)
    ordinary = (element, constraint, total, elem_limit, constraint_limit)
    if not all(math.isfinite(v) and v >= 0.0 for v in (dt_n, dt_m, le, lc, elem_limit)):
        return ordinary
    if (
        _normal_or_zero(half, dt_n == 0.0)
        and _normal_or_zero(span, dt_m == 0.0 and dt_n == 0.0)
        and _normal_or_zero(qn, dt_n == 0.0)
        and _normal_or_zero(element, dt_n == 0.0 or le == 0.0)
        and _normal_or_zero(constraint, dt_n == 0.0 or lc == 0.0)
        and _normal_or_zero(total_operator, le == 0.0 and lc == 0.0)
        and _normal_or_zero(total, dt_n == 0.0 or (le == 0.0 and lc == 0.0))
    ):
        return ordinary
    from fractions import Fraction

    q_exact = Fraction(dt_n) * (Fraction(dt_m) + Fraction(dt_n)) / 2
    element_exact, constraint_exact = q_exact * Fraction(le), q_exact * Fraction(lc)
    available = max(Fraction(elem_limit) - element_exact, Fraction(0))
    return (
        _fraction_bound(element_exact, upward=True),
        _fraction_bound(constraint_exact, upward=True),
        _fraction_bound(element_exact + constraint_exact, upward=True),
        elem_limit,
        _fraction_bound(available, upward=False),
    )


def constraint_channel_caps(
    lam_combined: float,
    lam_corner_force_only: float,
    dt_prev: float,
    cfl: float,
    beta: float,
    corner_force_on: bool,
    any_channel_on: bool,
    *,
    lambda_element: float = 0.0,
) -> float:
    """Return one cap for material/barrier plus contact/CORNER_FORCE rows.

    The sum of the nonnegative channel bounds encloses the coupled
    spectrum. Give that sum (2*cfl)^2. Products of these frozen-operator
    updates need not be stable when the step changes. A disabled constraint
    channel leaves the separate element cap authoritative (the sentinel
    remains 1e9).

    CORNER_FORCE rows contribute to lam_combined. The quantity 4*beta is
    the barrier's design-resolution target, not a separate stability cap.
    StabilityRuntime measures q_n*lambda_corner_force on the realized step
    above it in corner_force_target_viol. The CLI publishes the raw values
    within stability_operator; they do not provide a separate stability
    theorem.

    lam_corner_force_only, beta and corner_force_on are accepted
    compatibility arguments and do not alter this coupled cap.
    """
    if not any_channel_on:
        return 1e9
    return _variable_step_dt_cap(lambda_element + lam_combined, (2.0 * cfl) ** 2, dt_prev)


def _variable_step_dt_cap(lambda_bound: float, budget: float, dt_prev: float) -> float:
    """Largest dt with 0.5*dt*(dt_prev+dt)*lambda_bound <= budget."""
    lam = float(lambda_bound)
    target = max(float(budget), 0.0)
    dt_m = max(float(dt_prev), 0.0)
    if not np.isfinite(lam) or lam < 0.0:
        return 0.0
    if lam == 0.0:
        return 1e9
    if target == 0.0:
        return 0.0
    a = target / lam
    # Stable positive root of dt^2 + dt_prev*dt - 2*a = 0.
    if not math.isfinite(target) or not math.isfinite(dt_m):
        return float((4.0 * a) / (np.sqrt(dt_m * dt_m + 8.0 * a) + dt_m))
    square, four, eight = dt_m * dt_m, 4.0 * a, 8.0 * a
    discriminant = square + eight
    if (
        _normal_or_zero(a, False)
        and _normal_or_zero(square, dt_m == 0.0)
        and _normal_or_zero(four, False)
        and _normal_or_zero(eight, False)
        and _normal_or_zero(discriminant, False)
    ):
        denominator = np.sqrt(discriminant) + dt_m
        if _normal_or_zero(denominator, False):
            # Avoid a NumPy underflow exception before the exact replay can
            # recover the root; ordinary binary64 division is unchanged.
            result = np.float64(four / float(denominator))
            if _normal_or_zero(result, False):
                return result
    return _exceptional_step_cap(lam, 0.0, target, dt_m)


def record_committed_step(stats: dict[str, float], dt: float) -> None:
    """Track accepted steps, excluding half-kick startup and rollbacks.

    Any actual change counts, including end-time clipping. This is
    descriptive evidence: a change alone violates no bound. The fixed-M/K
    undamped sequence theorem has the scope documented by
    nonincreasing_step_cap and StepRegrowth.
    """
    dt = float(dt)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("committed timestep must be finite and positive")
    if stats["committed_steps"] and dt != stats["last_committed_dt"]:
        stats["step_changes"] += 1
    stats["committed_steps"] += 1
    stats["last_committed_dt"] = dt


def step_sequence_reasons(stats: dict[str, float]) -> list[Any]:
    """Report missing sequence evidence; changes alone are no violation."""
    if stats.get("committed_steps", 0) < 1 or "step_changes" not in stats:
        return ["TIMESTEP_SEQUENCE_NOT_RECORDED"]
    return []


def mass_transition_factor(
    m_base: npt.ArrayLike,
    m_now: npt.ArrayLike,
    live: npt.ArrayLike,
    n_verts: int,
    *,
    stiffness: float | npt.NDArray[np.float64] | None = None,
) -> float:
    """Return the CUMULATIVE mass transition since the last selection.

    Every relump between two selections (damage deletion, collapse
    deletion) is inside it, because the baseline is the mass at the
    previous selection and not the mass before the last relump: two
    reductions of 0.8 give 0.64, where keeping only the smallest single
    ratio gave 0.8. A damped pair increment scales by at least f.
    Constraint rows are instead combined against the current inverse mass;
    do not apply f again to a refreshed bound. Orphaned nodes (not live)
    are excluded; the mass floor keeps them finite. If stiffness is
    supplied, only its positive rows participate: contact publishes
    positive rows at the slave and every master node with nonzero weight
    for each oscillator entering its pair bound. Mass changes outside that
    support cannot change those oscillators.
    """
    n = int(n_verts)
    m_base = np.asarray(m_base, dtype=float)
    m_now = np.asarray(m_now, dtype=float)
    live = np.asarray(live, dtype=bool)
    if stiffness is not None:
        stiffness = np.asarray(stiffness, dtype=float)
        if stiffness.shape != (n,) or not np.all(np.isfinite(stiffness)) or np.any(stiffness < 0.0):
            raise ValueError("mass transition: invalid contact stiffness rows")
        live = live & (stiffness > 0.0)
    ratio = np.ones(n)
    for c in range(3):
        mb = m_base[c * n : (c + 1) * n]
        mn = m_now[c * n : (c + 1) * n]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.minimum(ratio, np.where(mb > 0.0, mn / mb, 1.0))
    f = float(np.min(np.where(live, ratio, 1.0))) if n else 1.0
    if not np.isfinite(f):
        raise FloatingPointError("mass transition: non-finite ratio")
    return max(min(f, 1.0), 0.0)


def transformed_gradient_bound(
    matrix: npt.ArrayLike,
    grad: npt.ArrayLike,
    vertices: npt.NDArray[np.int64],
    gp2el: npt.NDArray[np.int64],
    coefficient: npt.NDArray[np.float64],
    n_vertices: int,
) -> npt.NDArray[np.float64]:
    """Map independently in NumPy, then fold rows in reference order."""
    # Validate the original operands before NumPy infers a common dtype.
    # A narrow product can lose a finite row before rescaling.
    matrix, grad = gradient_values(matrix), gradient_values(grad)
    if grad.ndim != 3 or grad.shape[2] != 3 or not 1 <= grad.shape[1] <= 8:
        raise ValueError("invalid gradient-bound shapes")
    if matrix.shape != (len(grad), 3, 3):
        raise ValueError("gradient-bound transform must have shape (points,3,3)")
    # Fixed three-term grouping mirrors the native lane kernel. The
    # retained coefficient-graph witness is independent of this arithmetic
    # mirror.
    mapped = (
        matrix[:, None, :, 0] * grad[:, :, 0, None] + matrix[:, None, :, 1] * grad[:, :, 1, None]
    ) + matrix[:, None, :, 2] * grad[:, :, 2, None]
    return nodal_gradient_bound(mapped, vertices, gp2el, coefficient, n_vertices)


def element_stability_bound(
    S: npt.NDArray[np.float64],
    U: npt.NDArray[np.float64],
    Vt: npt.NDArray[np.float64],
    *,
    cfg: Config,
    dt: DtState,
    gp: GpLayout,
    dcv: Geometry,
    hist: GpState,
    mgp_diag: npt.NDArray[np.float64],
    minv_arr: npt.NDArray[np.float64],
    gp_J_all: list[npt.NDArray[np.float64]],
    n_verts: int,
    dt_step: float,
    weights: npt.NDArray[np.float64] | None = None,
    parallel: DistributedRegnControl | None = None,
    kernels: RegnControlKernels | None = None,
    thermal_bulk: npt.NDArray[np.float64] | None = None,
    extra_rows: npt.ArrayLike | None = None,
    extra_lanes: npt.ArrayLike | None = None,
) -> None:
    """Compute the S5 element-stability bound alone and its dt cap.

    A relumping can re-evaluate it from the cached raw SVD with the new
    inverse mass and activity weights before the next increment is
    selected: damage, collapse or geometric deletion changes M^-1 K
    discontinuously, and the one-step lag that is right for a smoothly
    evolving operator is not proven conservative across them. Raises like
    the channel; the callers decide the fallback.

    extra_rows: further local stiffness rows of the same nodes (the bulk
    viscosity's geometric stiffness), added to the material rows BEFORE the
    node maximum (a row sum of a sum is at most the sum of row sums);
    assembled in the same cumulate as a second component and reduced in the
    same MAX with the material and the extra maxima and extra_lanes (MAX
    lanes are exact). Without them the arithmetic is unchanged.
    """
    from contextlib import nullcontext

    from imppy.mpi.distributed import collective_phase
    from imppy.regncontrol.kernels import python_kernels

    kernels = python_kernels() if kernels is None else kernels
    with (
        collective_phase(parallel.comm, "composite element rows")
        if parallel is not None
        else nullcontext()
    ):
        _knode = kernels.element_stiffness(
            S,
            U,
            Vt,
            cfg=cfg,
            gp=gp,
            dcv=dcv,
            hist=hist,
            mgp_diag=mgp_diag,
            gp_J_all=gp_J_all,
            n_verts=n_verts,
            weights=weights,
            thermal_bulk=thermal_bulk,
        )
        _kgeo = None
        if extra_rows is not None:
            _kgeo = np.asarray(extra_rows, dtype=float)
            if (
                _kgeo.shape != np.shape(_knode)
                or not np.all(np.isfinite(_kgeo))
                or np.any(_kgeo < 0.0)
            ):
                raise ValueError("extra element rows must be finite nonnegative local vertex rows")
    _minv_node = np.maximum.reduce(
        [minv_arr[:n_verts], minv_arr[n_verts : 2 * n_verts], minv_arr[2 * n_verts :]]
    )
    # main's _mass_scaled_max (invalid evidence reaches the MAX agreement
    # as inf; positive_product equals the plain product whenever the result
    # is normal) carries every lane, N1's three included; without extra
    # rows this is the reference summation order. A bundle with its native
    # mirror (kernels.mass_scaled_maxima: the same pre-check, per-node
    # product and exact maximum, bit for bit) takes the lanes there;
    # _mass_scaled_max stays the reference.
    maxima = getattr(kernels, "mass_scaled_maxima", None)
    if _kgeo is None:
        if parallel is not None:
            _knode = parallel.assemble_nodes(_knode)
        _lam_hat = (
            float(maxima(_knode, None, _minv_node)[0])
            if maxima is not None
            else _mass_scaled_max(_knode, _minv_node)
        )
        if parallel is not None:
            _lam_hat = float(parallel.maximum(_lam_hat))
        dt.lambda_elem[0] = _lam_hat
        dt.lambda_parts[0] = None
    else:
        if parallel is not None:
            _knode, _kgeo = parallel.assemble_node_pair(_knode, _kgeo)
        lanes = np.zeros(0) if extra_lanes is None else np.asarray(extra_lanes, dtype=float).ravel()
        three = (
            maxima(_knode, _kgeo, _minv_node)
            if maxima is not None
            else (
                _mass_scaled_max(_knode + _kgeo, _minv_node),
                _mass_scaled_max(_knode, _minv_node),
                _mass_scaled_max(_kgeo, _minv_node),
            )
        )
        parts = np.array([*three, *lanes])
        if parallel is not None:
            parts = np.asarray(parallel.maximum(parts), dtype=float)
        _lam_hat = float(parts[0])
        dt.lambda_elem[0] = _lam_hat
        dt.lambda_parts[0] = tuple(float(x) for x in parts[1:])
    dt.s5_elem[0] = _variable_step_dt_cap(_lam_hat, (2.0 * cfg.time.cfl_safety) ** 2, dt_step)


def element_nodal_stiffness(
    S: npt.NDArray[np.float64],
    U: npt.NDArray[np.float64],
    Vt: npt.NDArray[np.float64],
    *,
    cfg: Config,
    gp: GpLayout,
    dcv: Geometry,
    hist: GpState,
    mgp_diag: npt.NDArray[np.float64],
    gp_J_all: list[npt.NDArray[np.float64]],
    n_verts: int,
    weights: npt.NDArray[np.float64],
    thermal_bulk: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Local live-element contributions before shared-node assembly.

    Deleted/rigid cells may retain rejected forensic geometry. Exclude them
    before validating or evaluating the constitutive bound, without
    changing those caches. Live lanes stay strict.
    """
    activity = np.ones(gp.n_gp) if weights is None else np.asarray(weights)
    if activity.shape != (gp.n_gp,) or np.any(~np.isfinite(activity)) or np.any(activity < 0.0):
        raise ValueError("invalid material stiffness activity")
    mask = np.ones(gp.n_gp, bool) if not cfg.scenario.rigid_bullet else (gp.mat_idx == 0)
    live = mask & (activity > 0.0)
    selected = slice(None) if np.all(live) else live
    S, U, Vt = S[selected], U[selected], Vt[selected]
    grad, elements = dcv.gradN[selected], dcv.gp2el[selected]
    kappa, mu, mgp_diag = gp.kappa[selected], gp.mu[selected], mgp_diag[selected]
    hyper = cfg.model.constitutive_model == "hyper"
    if thermal_bulk is not None and not cfg.thermal.dilatation:
        raise ValueError("adiabatic bulk override requires thermal.dilatation")
    if np.any(~np.isfinite(S)) or np.any(S <= 0.0):
        raise ValueError("stiffness bound requires positive finite stretches")
    _Sf = S
    _tmp = np.einsum("gja,gma->gjm", grad, Vt) / _Sf[:, None, :]
    _bv = np.einsum("gjm,gim->gji", _tmp, U)
    _bn = norm3(_bv)  # (n_gp, 8)
    J = np.asarray(gp_J_all[0])[selected]
    if np.any(~np.isfinite(J)) or np.any(J <= 0.0):
        raise ValueError("stiffness bound requires positive finite determinants")
    _snorm = math.sqrt(2.0 / 3.0) * as_array(hist.seq.vec)[selected]
    _pcur = as_array(hist.p.vec)[selected]
    # Frozen hypo trial: isotropic elastic block bound plus objective-rate
    # transport and cofactor variation. The B-bar projection is contractive
    # in current-volume energy. The bulk modulus is the material-card
    # value.
    elastic = np.abs(kappa - (2.0 / 3.0) * mu) + 2.0 * mu
    # GN polar spin <= sqrt(2)|H| and Jaumann spin <= |H|. The conservative
    # transport/cofactor coefficient (3+2sqrt(3))|s| bounds both retained
    # rates. Pressure geometry <=2|p|; the existing numerical bound is
    # unchanged.
    _Mbound = J * (elastic + (3.0 + 2.0 * math.sqrt(3.0)) * _snorm + 2.0 * np.abs(_pcur))
    if cfg.thermal.dilatation:
        if thermal_bulk is None or np.shape(thermal_bulk) != (gp.n_gp,):
            raise ValueError("Level 2 requires an accepted adiabatic bulk tangent")
        thermal_bulk = np.asarray(thermal_bulk)[selected]
        if np.any(~np.isfinite(thermal_bulk)) or np.any(thermal_bulk < 0):
            raise ValueError("invalid adiabatic bulk tangent")
        if not hyper:
            # State-based volume potential, with the unchanged hypo
            # deviator. The deviatoric projector has norm one, hence 2*mu.
            # Do not reuse the hyperelastic shear tangent or the rate-law
            # K_eff.
            _Mbound = (
                J * (2.0 * mu + (3.0 + 2.0 * math.sqrt(3.0)) * _snorm + 2.0 * np.abs(_pcur))
                + 3.0 * thermal_bulk * J * J
            )
    if hyper:
        # Mean-volume Hessian bounded by weighted Cauchy-Schwarz. Do not
        # replace the point J by its clipped value or by the element mean.
        from imppy.constitutive.element_means import positive_label_mean

        mean = positive_label_mean(J, mgp_diag, elements)
        jc = np.maximum(mean, cfg.limits.j_comp_min)
        bulk = np.where(
            mean >= cfg.limits.j_comp_min, kappa * np.abs(1.0 - np.log(jc)) / (jc * jc), 0.0
        )
        if thermal_bulk is not None:
            bulk = thermal_bulk
        # det(bbar)=det(Cp^-1) <= 1+1e-6 in the admitted material domain.
        # min eigenvalue <= 1.000001; mean <= that + sqrt(2/3)|dev bbar|.
        tau = J * _snorm
        center = mu * 1.000001 + math.sqrt(2.0 / 3.0) * tau
        mu_bnorm = np.sqrt(tau * tau + 3.0 * center * center)
        _Mbound = (
            (2.0 + 4.0 / math.sqrt(3.0)) * mu_bnorm
            + tau
            + 3.0 * bulk * J * J
            + 2.0 * J * np.abs(_pcur)
        )
    _Ssum = _bn.sum(axis=1)
    _contrib = positive_product(
        mgp_diag[:, None],
        np.maximum(_Mbound, 0.0)[:, None],
        activity[selected, None],
        _bn,
        _Ssum[:, None],
    )
    _knode = np.zeros(n_verts)
    _ev = dcv.elverts[elements]
    np.add.at(_knode, _ev.ravel(), _contrib.ravel())
    if np.any(~np.isfinite(_knode)) or np.any(_knode < 0.0):
        raise FloatingPointError("invalid material stiffness rows")
    return _knode


def composite_dt_channel(
    S: npt.NDArray[np.float64],
    U: npt.NDArray[np.float64],
    Vt: npt.NDArray[np.float64],
    *,
    cfg: Config,
    dt: DtState,
    gp: GpLayout,
    dcv: Geometry,
    hist: GpState,
    mgp_diag: npt.NDArray[np.float64],
    minv_arr: npt.NDArray[np.float64],
    gp_J_all: list[npt.NDArray[np.float64]],
    n_verts: int,
    dt_step: float,
    time: float,
    residual: float,
    weights: npt.NDArray[np.float64] | None = None,
    parallel: DistributedRegnControl | None = None,
    kernels: RegnControlKernels | None = None,
    thermal_bulk: npt.NDArray[np.float64] | None = None,
) -> None:
    """Run the retained combined reference adapter, not production metrics.

    This combined adapter has no in-tree caller. The production runtime
    separates accuracy tracking from material-stiffness refresh at accepted
    endpoints and mass transactions. Direct calls request both operations.
    Invalid evidence raises; a negative sentinel is not a stability
    fallback. Activity weights apply to material rows.
    """
    if cfg.time.dt_composite and dcv.gradN is not None:
        element_stability_bound(
            S,
            U,
            Vt,
            cfg=cfg,
            dt=dt,
            gp=gp,
            dcv=dcv,
            hist=hist,
            mgp_diag=mgp_diag,
            minv_arr=minv_arr,
            gp_J_all=gp_J_all,
            n_verts=n_verts,
            dt_step=dt_step,
            weights=weights,
            parallel=parallel,
            kernels=kernels,
            thermal_bulk=thermal_bulk,
        )
        update_accuracy_budget(cfg=cfg, dt=dt, dt_step=dt_step, time=time, residual=residual)


def update_accuracy_budget(
    *, cfg: Config, dt: DtState, dt_step: float, time: float, residual: float
) -> None:
    """Update only the composite residual limit; no geometry or stiffness.

    `residual` is the closed-level work-split residual
    (DeferredWork.residual()): stress-power work not stored, dissipated,
    removed or exchanged. `dt_step` is the duration of that closed
    interval, rather than a newly selected step. Preserve the signed
    residual, EMA and remaining-budget arithmetic. The production caller
    agrees failures; invalid evidence never disables safety. This measures
    a diagnostic residual, not an independent error bound.
    """
    if not cfg.time.dt_composite:
        return
    values = (dt_step, time, residual, dt.resid_prev[0], dt.sdot_ema[0])
    if not all(math.isfinite(v) for v in values) or dt_step < 0.0:
        raise FloatingPointError("invalid composite accuracy evidence")
    slope = abs(residual - dt.resid_prev[0]) / max(dt_step, 1e-12)
    ema = 0.98 * dt.sdot_ema[0] + 0.02 * slope
    budget = dt.acc_budget[0]
    if budget is not None and (not math.isfinite(budget) or budget < 0.0):
        raise ValueError("invalid composite accuracy budget")
    left = math.inf if budget is None else budget - abs(residual)
    if left <= 0.0:
        accuracy = 0.0
    elif ema > 1e-12:
        accuracy = left / (max(cfg.time.t_end - time, 1e-9) * ema) * dt_step
    else:
        accuracy = 1e9
    if not math.isfinite(residual) or not math.isfinite(ema) or math.isnan(accuracy):
        raise FloatingPointError("non-finite composite accuracy result")
    dt.resid_prev[0], dt.sdot_ema[0], dt.acc[0] = residual, ema, accuracy
    if left <= 0.0:
        dt.budget_exhausted[0] = True
