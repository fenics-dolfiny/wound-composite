"""Step stability selection, GP/DC evidence and committed-grid accounting.

The driver retains phase order and abort disposition. This runtime
references existing material/mass/DC owners; it neither changes
configuration nor commits damage. Collective entry points include
empty-master participation.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

from imppy.config import contact_ceiling_factor, uses_assembled_contact_step
from imppy.fem.fields import as_array
from imppy.fem.gauss_points import GpSvd, polar_decomp_svd

# Keep the shared point-minimum operation importable from this module.
from imppy.fem.runtime import (
    merge_material_hourglass_minima,
    prepare_polar_metrics,
)
from imppy.mpi import distributed as ds
from imppy.regncontrol.distortion_control import CornerForceState, update_dc_fields
from imppy.regncontrol.stability import (
    DtState,
    FrozenStepBound,
    ReferenceWaveBound,
    StepRegrowth,
    StepTransitions,
    TimestepSelection,
    _variable_step_dt_cap,
    barrier_stiffness_bound,
    bulk_viscosity_factor,
    constraint_channel_caps,
    coupled_step_cap,
    damped_step_cap,
    element_stability_bound,
    event_step_cap,
    mass_transition_factor,
    nonincreasing_step_cap,
    record_committed_step,
    stability_budget_values,
    update_accuracy_budget,
)
from imppy.reporting.diagnostics import local_abs_max as _mxabs

if TYPE_CHECKING:
    from typing import TypeVar

    from imppy.config import Config
    from imppy.constitutive.runtime import ConstitutiveRuntime
    from imppy.contact.distributed.solver import DistributedContact
    from imppy.contact.state import ContactState
    from imppy.fem.damping import PreparedDampingRows
    from imppy.fem.fields import ArrayField
    from imppy.fem.forces import ForceAssembler
    from imppy.fem.mass import NodalMass
    from imppy.mpi.parallel import PhysicalVector
    from imppy.regncontrol.distortion_control import DistortionControlState
    from imppy.regncontrol.distributed import DistributedRegnControl
    from imppy.regncontrol.kernels import RegnControlKernels
    from imppy.regncontrol.stability import PrepassBound
    from imppy.solver import ExplicitSolver

    _EventScalar = TypeVar("_EventScalar", np.float64, np.bool_)


def _coupled_inventory_step_cap(
    lam: float, rate: float, budget: float, previous: float, *, equal_step: bool = False
) -> float:
    """One damping policy for lagged selection and fresh pair admission.

    Retain the equal-step envelope at startup and when damping is present.
    The initial half kick must not admit twice the squared-step budget of
    the subsequent frozen-operator sequence. This envelope does not bound
    future coefficients or changing-step products.
    """
    cap = coupled_step_cap(lam, rate, budget, previous)
    if rate > 0.0 or equal_step or previous == 0.0:
        cap = min(cap, coupled_step_cap(lam, rate, 0.5 * budget, 0.0))
    return cap


def _fresh_contact_pair_step(
    cfg: Config, diag: dict[str, float | npt.NDArray[np.float64]]
) -> float | None:
    """Fresh free-DOF row bound, with a standalone raw-oscillator fallback.

    Both nodal producers count admitted pairs after constructing their
    tangent, even at zero force. The complete driver supplies the
    contact-only bound on its actual free subspace. Low-level callers
    without that mass projection retain their raw pair/accumulated-node
    evidence. Missing inputs stay unmeasured.
    """
    if getattr(cfg.contact, "kn_mode", None) != "nodal":
        return None
    try:
        count = float(diag["n_active"])
        key = "_free_contact_step" if "_free_contact_step" in diag else "dt_pair_min"
        critical = float(diag[key])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not (
        math.isfinite(count)
        and count >= 0.0
        and count.is_integer()
        and math.isfinite(critical)
        and critical > 0.0
    ):
        return None
    return math.inf if count == 0.0 else critical


def _contact_ratio_exceeds(numerator: float, critical: float, limit: float) -> bool:
    """Resolve only a rounded threshold tie with exact arithmetic."""
    ratio = numerator / critical
    if ratio != limit:
        return ratio > limit
    from fractions import Fraction

    return Fraction(numerator) > Fraction(limit) * Fraction(critical)


def _accepted_interval_end(
    value: tuple[int, float] | None, expected_step: int
) -> tuple[int, float] | None:
    """Return an optional reporting stamp, never inventing an epoch."""
    if value is None:
        return None
    try:
        step, time = map(float, value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(step) or step != expected_step or not math.isfinite(time) or time < 0.0:
        return None
    return int(step), time


def _record_contact_pair_step(
    stats: dict[str, float | None],
    dt: float,
    critical: float | None,
    *,
    previous: float,
    stamp: tuple[int, float] | None,
    limit: float | None,
) -> None:
    """Book the accepted interval envelope; event clocks name its end."""
    if critical is None:
        return
    if not (math.isfinite(previous) and previous >= 0.0):
        return
    dt = max(previous, dt)
    checked, empty = stats["contact_pair_checked_steps"], stats["contact_pair_no_pair_steps"]
    old_dt, old_critical = stats["contact_pair_max_dt"], stats["contact_pair_max_critical"]
    if checked is None or empty is None or old_dt is None or old_critical is None:
        raise ValueError("uninitialized contact step counters or maximum")
    stats["contact_pair_checked_steps"] = checked + 1
    if math.isinf(critical):
        stats["contact_pair_no_pair_steps"] = empty + 1
        return
    replace = old_critical == 0.0
    if not replace and (dt != old_dt or critical != old_critical):
        ratio, old_ratio = dt / critical, old_dt / old_critical
        replace = ratio > old_ratio
        if ratio == old_ratio:
            from fractions import Fraction

            replace = Fraction(dt) * Fraction(old_critical) > Fraction(old_dt) * Fraction(critical)
    if replace:
        stats["contact_pair_max_dt"], stats["contact_pair_max_critical"] = float(dt), critical
        stats["contact_pair_max_step"] = None if stamp is None else stamp[0]
        stats["contact_pair_max_time"] = None if stamp is None else stamp[1]
    if (
        stamp is not None
        and stats["contact_pair_first_exceeded_step"] is None
        and limit is not None
        and math.isfinite(limit)
        and limit > 0.0
        and _contact_ratio_exceeds(dt, critical, limit)
    ):
        stats["contact_pair_first_exceeded_step"], stats["contact_pair_first_exceeded_time"] = stamp
        stats["contact_pair_first_exceeded_limit"] = float(limit)


def _event_inventory_step_cap(
    event: EventKick | None,
    lam: float,
    rate: float,
    budget: float,
    previous: float,
    *,
    equal_step: bool = False,
) -> tuple[float, ...]:
    """Original ordinary cap plus the actual old/new split-kick cap.

    Taking their minimum retains every existing MAIN limit. The event
    without old rows (the unchanged material hand-off) contributes no
    additional cap.
    """
    ordinary = _coupled_inventory_step_cap(lam, rate, budget, previous, equal_step=equal_step)
    if event is None or event.stiffness_bound is None:
        return ordinary, math.inf
    if event.damping_rate is None:
        raise ValueError("a pre-event stiffness bound requires its damping rate")
    if event.dt != previous:
        raise RuntimeError("event bound belongs to a different completed step")
    return ordinary, event_step_cap(
        event.stiffness_bound, lam, event.damping_rate, rate, budget, previous
    )


@dataclass(frozen=True, slots=True)
class EventKick:
    """The first pre-event endpoint, kept until its old half kick is used.

    Arrays are detached and read-only. Mass and the essential free mask are
    numerical authorities; this receipt does not center removed physical
    mass.
    """

    step: int
    time: float
    dt: float
    acceleration: npt.NDArray[np.float64]
    rhs: npt.NDArray[np.float64]
    contact: npt.NDArray[np.float64]
    mass: npt.NDArray[np.float64]
    free: npt.NDArray[np.bool_]
    force_scale: float
    # Same old endpoint/activity/mass/boundary as the retained force.
    stiffness_bound: float | None = None
    damping_rate: float | None = None

    def authorizes(self, previous: EventKick) -> bool:
        """Check that this exact endpoint owns the old-half kick."""
        return self is previous


@dataclass(slots=True)
class DynamicsScratch:
    """Live velocity and reusable acceleration vectors for nodal kicks."""

    velocity: PhysicalVector
    acceleration: PhysicalVector


@dataclass(slots=True)
class NodalDynamics:
    """Initial conditions and acceleration/kick adapters over nodal owners.

    No constraint solve, drift, rollback or time advance is hidden here.
    The selected rank-local kernel retains the Python/C++ reference switch.
    """

    cfg: Config
    mass: NodalMass
    fields: ExplicitSolver
    scratch: DynamicsScratch
    space: object
    kernels: RegnControlKernels
    event: EventKick | None = None

    def check_event_mass(self) -> None:
        """Reject a pending split whose mass or free mask changed."""
        event = self.event
        if event is not None and (
            np.asarray(self.mass.array).dtype != np.dtype(float)
            or np.asarray(self.mass.free).dtype != np.dtype(bool)
            or not np.array_equal(event.mass, self.mass.array)
            or not np.array_equal(event.free, self.mass.free)
        ):
            raise RuntimeError("event kick requires unchanged numerical mass and free mask")

    def stage_event(
        self,
        rhs: npt.NDArray[np.float64],
        contact: PhysicalVector,
        *,
        step: int,
        time: float,
        dt: float,
        force_channels: tuple[PhysicalVector, PhysicalVector, PhysicalVector | None] | None = None,
        old_rows: tuple[float, ...] | None = None,
    ) -> EventKick:
        """Capture the complete old RHS at the endpoint before mutation.

        Repeated zero-motion events retain the first endpoint force and its
        row bounds. The caller owns collective failure agreement,
        capability checks and rollback. Both old and new viscous forces use
        the existing incoming velocity stage.
        """
        if (
            not isinstance(step, (int, np.integer))
            or step < 0
            or not math.isfinite(time)
            or not math.isfinite(dt)
            or dt <= 0.0
        ):
            raise ValueError(
                "event kick requires a finite endpoint clock and positive completed step"
            )
        force = np.asarray(rhs if isinstance(rhs, np.ndarray) else as_array(rhs))
        contact_force = np.asarray(
            contact if isinstance(contact, np.ndarray) else as_array(contact)
        )
        mass = np.asarray(self.mass.array)
        free = np.asarray(self.mass.free)
        inverse = np.asarray(self.mass.inverse)
        if (
            force.ndim != 1
            or force.size % 3
            or contact_force.shape != force.shape
            or mass.shape != force.shape
            or free.shape != force.shape
            or inverse.shape != force.shape
            or free.dtype != np.dtype(bool)
            or any(a.dtype != np.dtype(float) for a in (force, contact_force, mass, inverse))
            or not all(np.all(np.isfinite(a)) for a in (force, contact_force, mass, inverse))
            or np.any(mass < 0.0)
            or np.any(inverse < 0.0)
        ):
            raise ValueError("invalid event kick nodal forces, mass or free mask")
        if self.event is not None:
            if self.event.step != step or self.event.time != time or self.event.dt != dt:
                raise RuntimeError("pending event kick belongs to a different endpoint")
            self.check_event_mass()
            return self.event
        stiffness_bound = damping_rate = None
        if old_rows is not None:
            stiffness_bound, damping_rate = map(float, old_rows)
            if not (
                math.isfinite(stiffness_bound)
                and stiffness_bound >= 0.0
                and math.isfinite(damping_rate)
                and damping_rate >= 0.0
            ):
                raise FloatingPointError(
                    "non-finite or negative row bound of the pre-event inventory"
                )
        acceleration = np.zeros_like(force, dtype=float)
        acceleration[free] = force[free] * inverse[free]
        if not np.all(np.isfinite(acceleration)):
            raise FloatingPointError("non-finite pre-event endpoint acceleration")
        owned = self.mass.owned
        if owned is not None:
            owned = np.asarray(owned)
            if owned.shape != force.shape or owned.dtype != np.dtype(bool):
                raise ValueError("invalid event kick ownership mask")
        nv = force.size // 3
        channels = (force,) if force_channels is None else force_channels
        force_scale = 0.0
        for channel in channels:
            if channel is None:
                continue
            values = np.asarray(channel if isinstance(channel, np.ndarray) else as_array(channel))
            if (
                values.shape != force.shape
                or values.dtype != np.dtype(float)
                or not np.all(np.isfinite(values))
            ):
                raise ValueError("invalid pre-event force channel")
            magnitudes = np.abs(values).reshape(3, nv)
            if owned is not None:
                magnitudes = np.where(owned.reshape(3, nv), magnitudes, 0.0)
            force_scale += float(magnitudes.sum(axis=1).sum())
        if not math.isfinite(force_scale):
            raise FloatingPointError("pre-event impulse scale exceeds finite range")

        def snapshot(values: npt.NDArray[_EventScalar]) -> npt.NDArray[_EventScalar]:
            result = np.array(values, order="C", copy=True)
            result.flags.writeable = False
            return result

        self.event = EventKick(
            int(step),
            float(time),
            float(dt),
            snapshot(acceleration),
            snapshot(force),
            snapshot(contact_force),
            snapshot(mass),
            snapshot(free),
            force_scale,
            stiffness_bound=stiffness_bound,
            damping_rate=damping_rate,
        )
        return self.event

    def event_for(self, *, step: int, time: float, dt_previous: float) -> EventKick | None:
        """Authorize the old half kick only at its exact endpoint."""
        event = self.event
        if event is not None:
            if event.step != step or event.time != time or event.dt != dt_previous:
                raise RuntimeError("event kick clock differs from the accepted endpoint")
            self.check_event_mass()
        return event

    def kick(
        self,
        rhs: PhysicalVector,
        effective_inverse: npt.NDArray[np.float64],
        *,
        dt_prev: float,
        dt_step: float,
        admission: FrozenStepBound | None = None,
    ) -> tuple[npt.NDArray[np.float64], ...]:
        """Update free nodal velocities; return (velocity, force) views.

        Ordinary levels use a_n = M_eff^-1 rhs and the kick weight
        (dt_prev+dt_step)/2. A staged topology event instead applies the
        old acceleration for dt_prev/2 and the new one for dt_step/2, then
        clears that event. Acceleration and velocity are updated in place.
        Growth requires the matching FrozenStepBound; the caller owns
        rollback.
        """
        # Final invariant before any acceleration/velocity mutation,
        # including callers that bypass configuration, selection or the
        # nodal live guard.
        admitted = 0.0
        if admission is not None:
            if (
                not isinstance(admission, FrozenStepBound)
                or admission.previous != dt_prev
                or not admission.accepts(dt_step)
            ):
                raise ValueError("kick admission does not certify this interval")
            admitted = admission.admitted
        if (
            not math.isfinite(dt_step)
            or dt_step <= 0.0
            or not math.isfinite(dt_prev)
            or dt_prev < 0.0
            or not math.isfinite(admitted)
            or admitted < 0.0
            or dt_step != nonincreasing_step_cap(dt_step, max(dt_prev, admitted))
            or (self.event is not None and dt_prev > 0.0 and dt_step > dt_prev)
        ):
            raise ValueError(
                "central-difference kick requires a positive nonincreasing timestep or "
                "its matching explicit admission"
            )
        free = self.mass.free
        acceleration, force = as_array(self.scratch.acceleration), as_array(rhs)
        event = self.event
        if event is not None:
            if event.dt != dt_prev:
                raise RuntimeError("event kick completed step differs from the previous interval")
            self.check_event_mass()
            inverse = np.asarray(effective_inverse)
            if (
                force.shape != event.rhs.shape
                or inverse.shape != force.shape
                or force.dtype != np.dtype(float)
                or inverse.dtype != np.dtype(float)
                or not np.array_equal(inverse, self.mass.inverse)
                or not np.all(np.isfinite(force))
                or not np.all(np.isfinite(inverse))
                or np.any(inverse < 0.0)
            ):
                raise ValueError("invalid post-event endpoint force or inverse mass")
            next_acceleration = np.zeros_like(force, dtype=float)
            next_acceleration[free] = force[free] * inverse[free]
            if not np.all(np.isfinite(next_acceleration)):
                raise FloatingPointError("non-finite post-event endpoint acceleration")
            velocity = as_array(self.scratch.velocity)
            acceleration[:] = next_acceleration
            self.kernels.velocity_kick(velocity, event.acceleration, free, 0.5 * dt_prev)
            self.kernels.velocity_kick(velocity, acceleration, free, 0.5 * dt_step)
            self.event = None
            return velocity, force
        acceleration[free] = force[free] * effective_inverse[free]
        acceleration[~free] = 0.0
        velocity = as_array(self.scratch.velocity)
        self.kernels.velocity_kick(velocity, acceleration, free, 0.5 * (dt_prev + dt_step))
        return velocity, force


@dataclass(frozen=True, slots=True)
class DeformationMetrics:
    """Polar-rotation history and deformation minima for numerical control.

    rotation_prev is the last accepted polar rotation for the Green-Naghdi
    increment; rotation_current holds the latest evaluated rotation until
    commit, then clears. Both are unused for the other constitutive rates.
    svd_factors retains the raw published SVD tuple.
    gradient_consistency_checked marks the independent nodal-gradient
    check, not a distortion verdict. collapse_minima optionally includes
    the material-hourglass points' minima; it holds (smallest stretch, det
    F) arrays, not a cell-removal decision.
    """

    rotation_prev: npt.NDArray[np.float64] | None
    rotation_current: list = field(default_factory=lambda: [None])
    J_min: list = field(default_factory=lambda: [1.0])
    sigma_min: list = field(default_factory=lambda: [1.0])
    svd_factors: list = field(default_factory=lambda: [None])
    svd: GpSvd = field(default_factory=lambda: GpSvd([None], [None], [None]))
    gradient_consistency_checked: list = field(default_factory=lambda: [False])
    # Material hourglass: (smallest stretch, det F) per ordinary point,
    # with each selected hex's entry replaced by its 2x2x2 geometric-point
    # minima (fold_point_minima), used for collapse staging and
    # surviving-point minima; None without material hourglass (they read
    # svd / kinematics.J then). Refreshed each step with the metrics.
    collapse_minima: list = field(default_factory=lambda: [None])

    @classmethod
    def build(cls, cfg: Config, n_gp: int) -> DeformationMetrics:
        gn = cfg.model.constitutive_model == "hypo" and cfg.model.stress_rate == "gn"
        return cls(np.broadcast_to(np.eye(3), (n_gp, 3, 3)).copy() if gn else None)


class _GridHash(Protocol):
    def update(self, data: bytes, /) -> None: ...
    def copy(self) -> _GridHash: ...


@dataclass(frozen=True, slots=True)
class StabilityState:
    """Live constraint bounds, force history and timestep records."""

    selection: list = field(default_factory=lambda: [None])
    combined: list = field(default_factory=lambda: [0.0])
    corner_force_only: list = field(default_factory=lambda: [0.0])
    force_prev: list = field(default_factory=lambda: [None])
    coordinates_prev: list = field(default_factory=lambda: [None])
    secant_max: list = field(default_factory=lambda: [0.0])
    # Selection and the live contact evaluation read the same u_n,
    # v_(n-1/2) and mass. Reuse this rate in the pre-kick check, without
    # reassembling numerical damping or adding a second damping collective.
    numerical_damping_rate: list = field(default_factory=lambda: [0.0])
    # the last selection's consumed values, for output.timestep_channels
    # (detached; never read back)
    channels: list = field(default_factory=lambda: [None])
    grid_hash: _GridHash = field(default_factory=hashlib.sha256)
    grid_count: list = field(default_factory=lambda: [0])
    stats: dict = field(
        default_factory=lambda: {
            "committed_steps": 0,
            "step_changes": 0,
            "last_committed_dt": 0.0,
            "contact_pair_checked_steps": 0,
            "contact_pair_no_pair_steps": 0,
            "contact_pair_max_dt": 0.0,
            "contact_pair_max_critical": 0.0,
            "contact_pair_max_step": None,
            "contact_pair_max_time": None,
            "contact_pair_first_exceeded_step": None,
            "contact_pair_first_exceeded_time": None,
            "contact_pair_first_exceeded_limit": None,
            "return_first_closed_step": None,
            "return_first_closed_time": None,
            "elem_vmax": 0.0,
            "constraint_vmax": 0.0,
            "total_vmax": 0.0,
            "elem_viol": 0,
            "constraint_viol": 0,
            "total_viol": 0,
            "zero_motion_jump": 0,
            "transition_samples": 0,
            "secant_capped": 0,  # transition secants above the tangent bound
            "secant_capped_step": 0,  # the same, for THIS step only
            "dt_floor": 0,  # computed bound below minimum_dt; stop, never override
            "corner_force_vmax": 0.0,  # max q_n*lambda_corner_force_only vs its 4*beta target
            "corner_force_target_viol": 0,  # realized steps exceeding the 4*beta DESIGN target
            "event_steps": 0,  # split kicks carrying their original inventory rows
            "event_vmax": 0.0,  # actual old/new stiffness+damping measure
            "event_viol": 0,  # event measure above the original frozen budget
        }
    )


@dataclass(frozen=True, slots=True)
class StabilityRuntime:
    """Select, inspect and record the explicit accepted timestep.

    select proposes from current material, constraint and damping evidence;
    live_step_cap rechecks freshly evaluated contact before kick. A legal
    return needs the policy's matching offer. commit_step records only an
    accepted interval. Bound construction and observations can be
    collective; every rank follows the same configured phase order,
    including empty ranks. The resulting coefficients are frozen-operator
    evidence, not nonlinear trajectory or physical-accuracy certificates.
    """

    material: ConstitutiveRuntime
    mass: NodalMass
    dc_state: DistortionControlState
    dt: DtState
    points: DeformationMetrics
    state: StabilityState
    dc_fields: tuple[ArrayField, ...]
    dc_kappa: npt.NDArray[np.float64] | None
    mechanics: DistributedRegnControl | None
    kernels: RegnControlKernels
    transitions: StepTransitions
    corner_force_state: CornerForceState
    contact_state: ContactState
    contact_engine: DistributedContact | None
    contact_force: PhysicalVector
    mesh_length: float
    wave_dt: float
    contact_dt: float
    minimum_dt: float
    damping: ForceAssembler | None = None
    # extra element stiffness rows outside the material bound: [None] or
    # [callable() -> local partial nodal rows (n_vertices,)], set by the
    # driver on every rank (the physical hourglass law)
    extra_element_rows: list = field(default_factory=lambda: [None])
    # the largest share the extra rows added to the material bound,
    # lambda_extra / lambda_material
    extra_element_share: list = field(default_factory=lambda: [0.0])
    regrowth: StepRegrowth | None = None
    return_maximum: float = math.inf

    def _return_policy(self) -> StepRegrowth | None:
        cfg = self.material.cfg
        if not getattr(getattr(cfg, "time", None), "step_regrowth", False):
            return None
        if getattr(self, "regrowth", None) is None:
            # The frozen runtime owns mutable components. Publish this
            # optional component once; its subsequent accepted state lives
            # inside it.
            object.__setattr__(self, "regrowth", StepRegrowth.build(cfg.time.cfl_safety))
        return self.regrowth

    def initialize_accuracy_budget(self, initial_energy: float) -> None:
        """Resolve the residual budget once global initial KE [J] is known.

        Default policy: 80% of max(2% KE0, 0.5 J). These are
        user-overridable engineering choices, not a scale-invariant
        temporal error estimate.
        """
        cfg = self.material.cfg
        if cfg.time.dt_composite:
            budget = cfg.time.dt_acc_budget
            self.dt.acc_budget[0] = (
                0.8 * max(0.02 * initial_energy, 0.5) if budget is None else float(budget)
            )
            print(
                f"Composite work-residual limit: {self.dt.acc_budget[0]:.6e} J "
                f"({'scaled from KE0' if budget is None else 'user supplied'})"
            )

    def next_increment(
        self, current: float, *, dt_step: float, stable: float, max_dep: float
    ) -> float:
        """Propose the next increment only, not selection/clipping/commit.

        max_dep must already be globally reduced. This operation changes no
        accepted state and adds no communication or timestep evidence.
        """
        cfg = self.material.cfg
        if cfg.time.use_plastic_adaptive_dt and max_dep > cfg.time.plastic_tol:
            reduction = max(cfg.time.plastic_reduce_min, cfg.time.plastic_tol / (max_dep + 1e-12))
            proposed = max(self.minimum_dt, dt_step * reduction)
        else:
            if StabilityRuntime._return_policy(self) is not None:
                return float(stable)
            proposed = min(stable, max(self.minimum_dt, current * cfg.time.dt_growth))
        # A finalized fresh/terminal clip may be below the old proposal
        # cell. The accepted interval, including a legal below-floor clip,
        # controls regrowth even for a dataclass that bypassed
        # configuration validation.
        return nonincreasing_step_cap(proposed, min(current, dt_step))

    def update_metrics(
        self, *, dt_step: float, time: float, residual: float, residual_dt: float | None = None
    ) -> None:
        """Update rotations at u_{n+1} before the constitutive trial.

        1. Evaluate F(u_{n+1}) at the Gauss points (F^-1 retained for the
           transaction image)
        2. R_{n+1} = polar(F) via batched SVD (also refreshes the dt
           controller's per-GP sigma_min / det(F) metrics and the
           current-volume weights)
        3. dR = R_{n+1} @ R_n^T, stored for the Green-Naghdi trial update
        4. Stash R_{n+1}; commit_rotation() moves it into R_old after the
           constitutive update (so R_n stays frozen during the step).
        """
        metric_error = ""
        try:
            self.transitions.element_bound_step = None
            R_new, existing_points = prepare_polar_metrics(
                self.material, self.points, self.material.geometry.dc_tables, polar_decomp_svd
            )
            # the bulk-viscosity length reads sigma_min from THIS SVD: the
            # force is next assembled at this displacement, and every path
            # that restores u_n ends the run (the collapse rollback
            # re-enters here first), so the length is never lagged.
            if self.damping is not None:
                self.damping.refresh_bulk_stretch(self.points.svd.S[0])
            # material hourglass: the 'material' hexahedra's geometric
            # point checks at the 2x2x2 Gauss points of the trilinear map
            # (full integration's points): their minima join the raw
            # existing-point minima (validity, verdict, abort) and the
            # per-point copies the collapse staging reads; the centroid's
            # svd and kinematics.J are left as every other reader uses them
            # (rotation, bulk viscosity, damage, volumes). Local errors
            # join the metric reduction.
            collapse_minima = getattr(
                self.points, "collapse_minima", None
            )  # optional holder for expanded point minima
            material_hourglass = getattr(self.material, "hg_material", [None])[0]
            if collapse_minima is not None:
                collapse_minima[0] = None
            # the polar's LinAlgError fallback leaves svd.S None: the
            # existing orderly path (the collapse abort) decides then
            if (
                collapse_minima is not None
                and material_hourglass is not None
                and self.points.svd.S[0] is not None
                and self.material.kinematics.J[0] is not None
            ):
                merge_material_hourglass_minima(
                    self.material, self.points, material_hourglass, existing_points
                )
            if self.points.rotation_prev is not None:
                # Reuse only increment storage. R_old remains frozen until
                # commit_rotation.
                dR = self.material.kernels.rotation_increment(
                    R_new, self.points.rotation_prev, out=self.material.kinematics.rotation[0]
                )
                self.material.kinematics.rotation[0] = dR
                self.material.kinematics.polar[0] = (
                    R_new  # material frame A=R_(n+1)A0 of the eight-point hexahedra
                )
                self.points.rotation_current[0] = R_new
            else:
                self.points.rotation_current[0] = None
            body_labels = None
            if self.material.cfg.distortion.enable_dc and (
                getattr(self.material.cfg.distortion, "dc_bodies", "both") != "both"
                or self.material.cfg.scenario.rigid_bullet
            ):
                body_labels = self.material.gp.mat_idx[self.material.gp.offsets[:-1].astype(int)]
        except Exception as exc:
            if self.material.comm is None:
                raise
            metric_error = f"rank {self.material.comm.rank}: {type(exc).__name__}: {exc}"
        if self.material.comm is not None:
            # Carry a failed local preparation in the existing MIN packet;
            # peers must not confuse an outer failure phase with this
            # reduction.
            parts = (
                [0.0, 0.0, -1.0]
                if metric_error
                else [self.points.J_min[0], self.points.sigma_min[0], 0.0]
            )
            values = ds.reduce_min(self.material.comm, np.asarray(parts))
            if values[2] < 0.0:
                errors = self.material.comm.allgather(metric_error)
                ds.COMMUNICATION.mpi["allgather"] += 1
                raise RuntimeError(
                    "material metric preparation: " + "; ".join(x for x in errors if x)
                )
            self.points.J_min[0], self.points.sigma_min[0] = map(float, values[:2])
        if self.material.cfg.time.dt_composite:
            # Accuracy consumes only globally booked residuals. Material
            # rows belong to selection after the new constitutive stress is
            # accepted, not this pre-return geometry phase. Relump refresh
            # remains separate.
            with ds.collective_phase(self.material.comm, "composite accuracy"):
                # Geometry belongs to the coming material trial; the
                # residual belongs to the interval that has just closed.
                update_accuracy_budget(
                    cfg=self.material.cfg,
                    dt=self.dt,
                    dt_step=dt_step if residual_dt is None else residual_dt,
                    time=time,
                    residual=residual,
                )
        if self.material.cfg.distortion.enable_dc:
            update_dc_fields(
                cfg=self.material.cfg,
                state=self.dc_state,
                cells=self.material.cells,
                dc_kappa_gp=self.dc_kappa,
                pdc_gf=self.dc_fields,
                dhat=self.material.cfg.distortion.dc_r_act - self.material.cfg.distortion.dc_r,
                mgp_diag=self.material.weights.reference_weights,
                gp_counts=self.material.gp.counts,
                svd=self.points.svd,
                parallel=self.mechanics,
                kernels=self.kernels,
                body_labels=body_labels,
            )

    def commit_rotation(self) -> None:
        """Commit R_{n+1} -> R_old after the constitutive update."""
        if (self.points.rotation_prev is not None) and self.points.rotation_current[0] is not None:
            self.points.rotation_prev[:] = self.points.rotation_current[0]
            self.points.rotation_current[0] = None

    def bounds(
        self,
        knode_acc: float | npt.NDArray[np.float64] | None,
        *,
        corner_force_rows: npt.NDArray[np.float64] | None = None,
    ) -> tuple[float, ...]:
        """Return (combined, CORNER_FORCE-only) bounds at the CURRENT mass.

        knode_acc is the contact result's local-vertex array, already
        cumulated under MPI, or None before contact evaluation. Add its
        nonnegative rows to CORNER_FORCE stiffness, then maximize against
        each node's largest inverse mass component. Live and speculative
        calls use the same calculation; neither input is modified.
        Malformed inputs and overflow are refused collectively.
        """
        return StabilityRuntime.channel_bounds(
            self, knode_acc, corner_force_rows=corner_force_rows
        )[:2]

    def channel_bounds(
        self,
        knode_acc: float | npt.NDArray[np.float64] | None,
        *,
        cnode_acc: float | npt.NDArray[np.float64] | None = None,
        corner_force_rows: npt.NDArray[np.float64] | None = None,
        require_contact: bool = False,
        contact_diag: dict[str, float | npt.NDArray[np.float64]] | None = None,
    ) -> tuple[float, ...]:
        """Return constraint/CORNER_FORCE stiffness and contact damping.

        Contact rows are owner-complete local arrays, in N/m and N*s/m.
        Carry all bounds and validation bits in one shared MAX reduction.
        With ``contact_diag``, publish a contact-only assessment bound
        using the actual inverse mass (zero on constrained components).
        Python and native producers supply the same conservative block-row
        contract; no contact force, pair ceiling or accepted-step selection
        is changed. ``require_contact`` distinguishes missing live evidence
        from the legitimate absence of contact rows before the first force
        evaluation.
        """
        corner_force_rows = (
            self.corner_force_state.knode if corner_force_rows is None else corner_force_rows
        )
        shape = (self.material.n_vertices,)

        def invalid_rows(rows: npt.NDArray[np.float64]) -> bool | np.bool_:
            return rows.shape != shape or not np.all(np.isfinite(rows)) or np.any(rows < 0.0)

        # A scalar in a mixed diagnostic record is a malformed row.
        # Let all ranks reach the existing reduction before rejecting it.
        if knode_acc is not None and not isinstance(knode_acc, np.ndarray):
            knode_acc = np.asarray(knode_acc)
        if cnode_acc is not None and not isinstance(cnode_acc, np.ndarray):
            cnode_acc = np.asarray(cnode_acc)
        invalid_shape = (require_contact and knode_acc is None) or (
            knode_acc is not None and invalid_rows(knode_acc)
        )
        invalid_damping = (require_contact and cnode_acc is None) or (
            cnode_acc is not None and invalid_rows(cnode_acc)
        )
        invalid_corner_force = self.material.cfg.distortion.corner_force and invalid_rows(
            corner_force_rows
        )
        invalid_mass = (
            self.mass.inverse.shape != (3 * self.material.n_vertices,)
            or not np.all(np.isfinite(self.mass.inverse))
            or np.any(self.mass.inverse < 0.0)
        )
        # Do not index malformed rows before the shared failure bit is
        # reduced.
        if invalid_corner_force:
            corner_force_rows = np.zeros(self.material.n_vertices)
        node_inverse = (
            np.zeros(self.material.n_vertices)
            if invalid_mass
            else np.maximum.reduce(self.mass.inverse.reshape(3, -1), axis=0)
        )
        # The ordinary nodal rows are already complete. Their bound only
        # reads them; a CORNER_FORCE sum and nonstandard array arithmetic
        # retain the original private float64 carrier.
        _borrow_contact = (
            not self.material.cfg.distortion.corner_force
            and not invalid_shape
            and type(knode_acc) is np.ndarray
            and knode_acc.dtype == np.dtype(float)
        )
        _kconstraint = (
            knode_acc
            if _borrow_contact and knode_acc is not None
            else corner_force_rows.copy()
            if self.material.cfg.distortion.corner_force
            else np.zeros(self.material.n_vertices, dtype=float)
        )
        # CORNER_FORCE-channel-only nodal bound before contact is merged.
        # Compare it with the 4*beta design target for
        # corner_force_target_viol; it never caps a step.
        _lambda_corner_force_only = 0.0
        _contact_rate = 0.0
        with np.errstate(over="ignore", invalid="ignore"):
            if self.material.cfg.distortion.corner_force:
                _lambda_corner_force_only = float(
                    np.max(corner_force_rows * node_inverse, initial=0.0)
                )
            if knode_acc is not None and not invalid_shape and not _borrow_contact:
                _kconstraint += knode_acc
            _lambda_constraint = float(np.max(_kconstraint * node_inverse, initial=0.0))
            if _borrow_contact and knode_acc is not None and _lambda_constraint == 0.0:
                # A zero MAX can retain a signed-zero tie. Preserve the old
                # association only here; positive bounds cannot see that
                # sign.
                _kconstraint = np.zeros(self.material.n_vertices, dtype=float)
                _kconstraint += knode_acc
                _lambda_constraint = float(np.max(_kconstraint * node_inverse, initial=0.0))
            if cnode_acc is not None and not invalid_damping:
                _contact_rate = float(np.max(cnode_acc * node_inverse, initial=0.0))
        # A nodal block row bounds every Cartesian component. Multiplying
        # by the largest FREE inverse mass bounds M_free^-1 K on the free
        # subspace; retaining fixed columns only makes this conservative.
        # Reuse the usual constraint result unless a CORNER_FORCE channel
        # was merged.
        _contact_lambda = _lambda_constraint
        if self.material.cfg.distortion.corner_force:
            with np.errstate(over="ignore", invalid="ignore"):
                _contact_lambda = (
                    0.0
                    if knode_acc is None or invalid_shape
                    else float(np.max(knode_acc * node_inverse, initial=0.0))
                )
        invalid_bound = not (
            math.isfinite(_contact_lambda)
            and math.isfinite(_lambda_constraint)
            and math.isfinite(_lambda_corner_force_only)
            and math.isfinite(_contact_rate)
        )
        if invalid_bound:
            # MPI MAX does not reliably propagate NaNs. Carry a finite
            # fault flag instead; no rank may return before this shared
            # agreement.
            _lambda_constraint = _lambda_corner_force_only = _contact_rate = _contact_lambda = 0.0
        if self.material.comm is not None:
            # Carry validation with the existing bound reduction: a bad
            # local result must not strand peers in that collective or add
            # a new one.
            (
                _lambda_constraint,
                _lambda_corner_force_only,
                _contact_rate,
                _contact_lambda,
                invalid_shape,
                invalid_damping,
                invalid_corner_force,
                invalid_mass,
                invalid_bound,
            ) = ds.reduce_max(
                self.material.comm,
                np.asarray(
                    [
                        _lambda_constraint,
                        _lambda_corner_force_only,
                        _contact_rate,
                        _contact_lambda,
                        invalid_shape,
                        invalid_damping,
                        invalid_corner_force,
                        invalid_mass,
                        invalid_bound,
                    ]
                ),
            )
        if invalid_shape:
            raise ValueError("contact stiffness must use finite nonnegative local vertex rows")
        if invalid_damping:
            raise ValueError("contact damping must use finite nonnegative local vertex rows")
        if invalid_corner_force:
            raise ValueError("CORNER_FORCE stiffness must use finite nonnegative local vertex rows")
        if invalid_mass:
            raise ValueError(
                "constraint inverse mass must use finite nonnegative component-blocked DOFs"
            )
        if invalid_bound:
            raise ValueError("constraint mass-scaled stiffness and damping must remain finite")
        if contact_diag is not None:
            # Constant-step sufficient bound: dt^2*lambda + 2*dt*rate <= 4.
            # coupled_step_cap uses h=(previous+dt)/2, hence previous=0 and
            # budget=2 express this same inequality after multiplication by
            # 2.
            contact_diag["_free_contact_step"] = coupled_step_cap(
                _contact_lambda, _contact_rate, 2.0, 0.0
            )
        return _lambda_constraint, _lambda_corner_force_only, _contact_rate

    def live_step_cap(
        self,
        *,
        dt_prev: float,
        contact_diag: dict[str, float | npt.NDArray[np.float64]],
        channels: tuple[float, ...] | None = None,
        event: EventKick | None = None,
    ) -> FrozenStepBound:
        """Fresh assembled bound BEFORE applying this endpoint's kick.

        Selection can lag newly admitted pairs. This check uses every
        pair's actual current rows, including their many-pair master
        accumulation; it needs no speculative search or all-body
        future-pair envelope. The driver must refuse an excessive proposed
        increment before kick. It may first book the already accepted
        interval ending at u_n. Neither contact history nor a preceding
        material trial is rolled back here. The result covers only the
        supplied frozen coefficient bounds.
        """
        if channels is None:
            channels = StabilityRuntime.channel_bounds(
                self,
                contact_diag.get("knode_acc"),
                cnode_acc=contact_diag.get("cnode_acc"),
                require_contact=True,
                contact_diag=contact_diag,
            )
        constraint, _, contact_rate = channels
        lam = (
            self.dt.lambda_elem[0]
            + barrier_stiffness_bound(
                self.dc_state.barrier_stiffness_ratio[0], self.dt.reference_wave[0]
            )
            + constraint
        )
        rate = contact_rate + self.state.numerical_damping_rate[0]
        budget = (2.0 * self.material.cfg.time.cfl_safety) ** 2
        regrowth = StabilityRuntime._return_policy(self)
        equal_step = regrowth is not None or dt_prev == 0.0
        pair_step = _fresh_contact_pair_step(self.material.cfg, contact_diag)
        old_lambda = old_rate = None
        ordinary = event_cap = math.inf
        if event is not None and event.stiffness_bound is not None:
            old_lambda, old_rate = event.stiffness_bound, event.damping_rate
            ordinary, event_cap = _event_inventory_step_cap(
                event, lam, rate, budget, dt_prev, equal_step=regrowth is not None
            )
            cap = min(1e9, ordinary, event_cap)
        else:
            cap = min(
                1e9,
                _coupled_inventory_step_cap(
                    lam, rate, budget, dt_prev, equal_step=regrowth is not None
                ),
            )
        # A positive authored factor keeps its possibly stricter ceiling on
        # this NEW inventory. The assembled-only path still validates the
        # pair evidence; the finite 1e9 no-pair sentinel remains valid.
        if "dt_pair_min" in contact_diag:
            pair = float(contact_diag["dt_pair_min"])
            factor = contact_ceiling_factor(self.material.cfg)
            if not (math.isfinite(pair) and pair > 0.0 and math.isfinite(factor) and factor > 0.0):
                cap = 0.0
            elif not uses_assembled_contact_step(self.material.cfg):
                cap = min(cap, factor * pair)
        admitted = 0.0
        return_lam, return_closing = 0.0, False
        if regrowth is not None and not regrowth.started:
            cap = min(cap, regrowth.budget_cap(0.0, lam, cap)) if cap > 0.0 else cap
        elif regrowth is not None and regrowth.offer is not None and event is None:
            offered, selected_lam, return_closing = regrowth.offer
            return_lam = max(lam, selected_lam)
            admitted = regrowth.budget_cap(dt_prev, return_lam, offered)
            return_closing = return_closing or admitted < offered
            cap = nonincreasing_step_cap(cap, max(dt_prev, admitted))
        else:
            cap = nonincreasing_step_cap(cap, dt_prev)
        return FrozenStepBound(
            cap,
            float(lam),
            float(rate),
            budget,
            float(dt_prev),
            old_lambda=old_lambda,
            old_rate=old_rate,
            ordinary_cap=ordinary,
            event_cap=event_cap,
            admitted=admitted,
            equal_step=equal_step,
            return_lambda=return_lam,
            return_closing=return_closing,
            contact_pair_step=pair_step,
        )

    def restrict_live_step(
        self,
        dt_step: float,
        *,
        bound: FrozenStepBound,
        contact_diag: Mapping[str, float | npt.NDArray[np.float64]],
    ) -> tuple[float, ...]:
        """Publish a smaller fresh-inventory proposal in the trace."""
        selected = min(float(dt_step), bound.cap)
        record = self.state.selection[0]
        if record is not None and selected < float(dt_step):
            constraint = _variable_step_dt_cap(bound.lambda_bound, bound.budget, bound.previous)
            damping = (
                _coupled_inventory_step_cap(
                    bound.lambda_bound,
                    bound.damping_rate,
                    bound.budget,
                    bound.previous,
                    equal_step=bound.equal_step,
                )
                if bound.damping_rate > 0.0 or bound.equal_step
                else math.inf
            )
            pair = float(contact_diag.get("dt_pair_min", 1e9))
            if record.pair_ceiling:
                pair *= contact_ceiling_factor(self.material.cfg)
            self.state.selection[0] = replace(
                record,
                selected=selected,
                stable=min(record.stable, bound.cap),
                constraint=min(record.constraint, constraint),
                damping=min(record.damping, damping),
                contact_pairs=min(record.contact_pairs, pair),
                old_inventory=min(record.old_inventory, bound.event_cap),
            )
        return selected, min(record.stable, bound.cap) if record is not None else bound.cap

    @staticmethod
    def finalize_increment(
        offered: float, cap: float, floor: float, *, retime_allowed: bool
    ) -> tuple[float, bool]:
        """Admit a prior terminal clip below floor, not a NEW reduction.

        On refusal return the original positive interval for closing its
        normalized contact outputs, together with an explicit no-kick bit.
        """
        offered, cap, floor = map(float, (offered, cap, floor))
        if not (
            math.isfinite(offered)
            and offered > 0.0
            and math.isfinite(cap)
            and cap >= 0.0
            and math.isfinite(floor)
            and floor > 0.0
        ):
            raise ValueError("invalid live increment or stop threshold")
        if offered <= cap:
            return offered, True
        if cap == 0.0 or cap < floor or not retime_allowed:
            return offered, False
        return cap, True

    def live_nodes(self) -> npt.NDArray[np.bool_]:
        """Return the nodes with an existing element (activity mirror > 0).

        Orphaned nodes cannot pair and are no part of the mass transition.
        """
        if self.material.cells.h1 is None:
            return np.ones(self.material.n_vertices, dtype=bool)
        return np.asarray(as_array(self.material.cells.h1.vec))[: self.material.n_vertices] > 0.0

    def recompute_element_bound(self, *, dt_step: float, report: Callable[..., Any]) -> None:
        """Refresh material bounds after a mass/activity transaction.

        A failed refresh must reject the transaction, not publish a
        sentinel that could disable a safety channel. The accuracy-policy
        toggle does not control this material stiffness bound.
        """
        self.transitions.element_bound_step = None
        regrowth = getattr(self, "regrowth", None)
        if regrowth is not None:
            regrowth.metric_change()
        reference = self.dt.reference_wave[0]
        if reference is not None:
            with ds.collective_phase(self.material.comm, "reference activity refresh"):
                activity = self.material.gp.active_weights(self.material.cfg, self.material.cells)
            self.dt.reference_wave[0] = ReferenceWaveBound.build(
                self.material.cfg,
                self.material.gp,
                self.material.geometry,
                self.material.weights,
                self.mass,
                self.kernels,
                reference.edge_dt,
                activity=activity,
            )
        self.refresh_element_bound(dt_step)
        self.transitions.element_bound_step = dt_step

    def commit_step(
        self,
        accepted_dt: float,
        *,
        bound: FrozenStepBound | None = None,
        dt_prev: float | None = None,
        accepted_interval_end: tuple[int, float] | None = None,
    ) -> None:
        """Record an accepted interval; consume its matched return offer.

        accepted_dt is the interval actually taken [s], checked against its
        matched pre-kick bound before the return budget and time-grid
        record. Unmatched increases, a stale previous interval, or budget
        overrun refuse. The caller owns mechanical commit and any atomic
        rollback.
        """
        cfg = getattr(getattr(self, "material", None), "cfg", None)
        regrowth = StabilityRuntime._return_policy(self) if cfg is not None else None
        was_closed = regrowth is not None and regrowth.closed
        stamp = _accepted_interval_end(
            accepted_interval_end, self.state.stats["committed_steps"] + 1
        )
        if regrowth is not None:
            if (
                bound is None
                or dt_prev is None
                or bound.previous != dt_prev
                or not bound.accepts(accepted_dt)
            ):
                raise ValueError("accepted step return requires its current pre-kick certificate")
            regrowth.commit(
                dt_prev,
                accepted_dt,
                bound.lambda_bound,
                self.wave_dt,
                getattr(self, "return_maximum", math.inf),
                admission=(bound.admitted, bound.return_lambda, bound.return_closing),
            )
        record_committed_step(self.state.stats, accepted_dt)
        self.state.grid_hash.update(struct.pack("<d", float(accepted_dt)))
        self.state.grid_count[0] += 1
        if regrowth is not None and regrowth.closed and not was_closed:
            self.state.stats["return_first_closed_step"] = None if stamp is None else stamp[0]
            self.state.stats["return_first_closed_time"] = None if stamp is None else stamp[1]
        _record_contact_pair_step(
            self.state.stats,
            float(accepted_dt),
            None if bound is None else bound.contact_pair_step,
            previous=0.0 if bound is None else float(bound.previous),
            stamp=stamp,
            limit=getattr(getattr(cfg, "time", None), "stability_contact_cfl_max", None),
        )

    def refresh_element_bound(
        self,
        dt_step: float,
        *,
        owner: DtState | None = None,
        damping_rows: list[PreparedDampingRows | None] | None = None,
    ) -> None:
        """Refresh the endpoint bound, independent of the accuracy policy.

        Metrics precede the constitutive return, so their old-stress bound
        is not authoritative at the next force endpoint for either material
        law. Invalid/missing live data must fail closed, not select a
        nominal estimate. An optional detached owner receives the bound
        without writing the published dt cells, point determinants or
        hourglass share.
        """
        with ds.collective_phase(self.material.comm, "material endpoint bound"):
            target = self.dt if owner is None else owner
            determinants = self.material.kinematics.J
            weights = self.material.gp.active_weights(self.material.cfg, self.material.cells)
            factors = self.points.svd_factors[0]
            if factors is None:
                F = self.material.deformation().copy()
                active = self.material.gp.active_mask(self.material.cfg, self.material.cells)
                F[~active] = np.eye(3)
                U, S, Vt = np.linalg.svd(F)
                factors = (S, U, Vt)
                if owner is None:
                    self.material.kinematics.J[0] = self.material.kernels.det3_closed(
                        F
                    )  # polar3's J formula
                else:
                    determinants = [self.material.kernels.det3_closed(F)]
            thermal_bulk = (
                self.material.thermal_bulk_bound() if self.material.cfg.thermal.dilatation else None
            )
            # the bulk viscosity's geometric stiffness joins the material
            # rows: the same accepted kinematic record as the damping rate
            # (imppy/fem/damping.py), current activity; errors agree in
            # this phase
            geometric = lanes = None
            damping = getattr(self, "damping", None)
            if damping is not None and (
                self.material.cfg.regularization.enable_bulk_visc
                or self.material.cfg.regularization.enable_strain_rate_viscosity
            ):
                if damping_rows is None:
                    geometric, lanes = damping.geometric_rows(
                        self.material.geometry,
                        self.material.weights,
                        self.kernels,
                        self.material.n_vertices,
                    )
                else:
                    geometric, lanes = damping.geometric_rows(
                        self.material.geometry,
                        self.material.weights,
                        self.kernels,
                        self.material.n_vertices,
                        damping_rows=damping_rows,
                    )
        element_stability_bound(
            *factors,
            cfg=self.material.cfg,
            dt=target,
            gp=self.material.gp,
            dcv=self.material.geometry,
            hist=self.material.history,
            mgp_diag=self.material.weights.reference_weights,
            minv_arr=self.mass.inverse,
            gp_J_all=determinants,
            n_verts=self.material.n_vertices,
            dt_step=dt_step,
            weights=weights,
            parallel=self.mechanics,
            kernels=self.kernels,
            thermal_bulk=thermal_bulk,
            extra_rows=geometric,
            extra_lanes=lanes,
        )
        rows_of = self.extra_element_rows[0]
        if rows_of is not None:
            # The physical hourglass stiffness is not in the material rows.
            # K_1pt <= diag(k1) (x) I and K_hg <= diag(kh) (x) I
            # (HourglassRuntime.stiffness_rows), so lambda(M^-1 K) <= max_a
            # (k1_a + kh_a)/m_a <= lambda_elem + max_a kh_a/m_a: add the
            # second term and re-derive the cap with the same rule. Without
            # it the stabilized cell exceeds the material bound on strongly
            # distorted cells.
            parallel = self.mechanics
            n_verts = self.material.n_vertices
            with ds.collective_phase(self.material.comm, "hourglass element rows"):
                rows = np.asarray(rows_of(), dtype=float)
                if rows.shape != (n_verts,) or not np.all(np.isfinite(rows)) or np.any(rows < 0.0):
                    raise ValueError(
                        "hourglass stiffness rows must be finite nonnegative local vertex rows"
                    )
            if parallel is not None:
                rows = parallel.assemble_nodes(rows)
            minv = self.mass.inverse
            node_inverse = np.maximum.reduce(
                [minv[:n_verts], minv[n_verts : 2 * n_verts], minv[2 * n_verts :]]
            )
            lam_hg = float(np.max(rows * node_inverse)) if rows.size else 0.0
            if parallel is not None:
                lam_hg = float(parallel.maximum(lam_hg))
            if owner is None and self.dt.lambda_elem[0] > 0.0:
                self.extra_element_share[0] = max(
                    self.extra_element_share[0], lam_hg / self.dt.lambda_elem[0]
                )
            target.lambda_elem[0] += lam_hg
            target.s5_elem[0] = _variable_step_dt_cap(
                target.lambda_elem[0], (2.0 * self.material.cfg.time.cfl_safety) ** 2, dt_step
            )

    def old_inventory_rows(
        self, *, dt_step: float, contact_rows: tuple[float | npt.NDArray[np.float64] | None, ...]
    ) -> tuple[float, ...]:
        """Return PRESENT-inventory stiffness [1/s^2] and damping [1/s].

        Called where an event kick is staged: the old-boundary contact
        evaluation at this endpoint is made, the kinematics are accepted,
        and activity, mass and contact boundary are still those of the
        force the kick retains. The two values bound that force in the step
        that uses it (event_step_cap): element rows (material, geometric,
        hourglass where configured) + barrier + the old boundary's contact
        rows, and numerical damping rate + contact damping rate, each
        against the present inverse mass. contact_rows: (stiffness rows,
        damping rows) of that contact evaluation, owner-complete local
        arrays. Every published cell is left as it is (the bound goes to a
        detached holder). A row that cannot be formed raises: the caller's
        transaction is rejected, a bound is never replaced by a sentinel.
        """
        with ds.collective_phase(self.material.comm, "old inventory bound preparation"):
            holder = DtState(s5_elem=[0.0], acc_budget=[None])
            stiffness_rows, damping_rows = contact_rows
            needs_damping = (
                self.material.cfg.regularization.enable_strain_rate_viscosity
                or self.material.cfg.regularization.enable_bulk_visc
                or self.material.cfg.regularization.hourglass_control != "off"
            )
            if needs_damping and self.damping is None:
                raise RuntimeError("numerical viscosity requires its current damping bound")
            # Reuse select's paired viscosity rows only within this
            # capture.
            viscosity_rows: list[PreparedDampingRows | None] | None = (
                [None] if needs_damping else None
            )
            barrier = barrier_stiffness_bound(
                self.dc_state.barrier_stiffness_ratio[0], self.dt.reference_wave[0]
            )
        self.refresh_element_bound(dt_step, owner=holder, damping_rows=viscosity_rows)
        rate = 0.0
        if viscosity_rows is not None and self.damping is not None:
            rate = float(
                self.damping.damping_rate(
                    self.material.geometry,
                    self.material.weights,
                    self.mass,
                    self.kernels,
                    local_rows=viscosity_rows[0],
                )
            )
        constraint, _, contact_rate = StabilityRuntime.channel_bounds(
            self, stiffness_rows, cnode_acc=damping_rows, require_contact=True
        )
        with ds.collective_phase(self.material.comm, "old inventory bound result"):
            stiffness, damping = (
                float(holder.lambda_elem[0]) + barrier + constraint,
                rate + contact_rate,
            )
            if not (
                math.isfinite(stiffness)
                and stiffness >= 0.0
                and math.isfinite(damping)
                and damping >= 0.0
            ):
                raise FloatingPointError("non-finite or negative old inventory bound")
        return stiffness, damping

    def _advance_contact_mass(
        self, contact_diag: Mapping[str, float | npt.NDArray[np.float64]], *, pair_ceiling: bool
    ) -> tuple[float, ...]:
        """Advance the selection mass baseline after the MIN agreement."""
        # The lagged pair-oscillator bound includes assembled stiffness and
        # damping. Scale it by cumulative mass loss on contact support
        # since selection, including EVERY intervening relump, not just the
        # last mass ratio. A rebuilt surface supplies a new pair inventory
        # below; it is not a mass-only transition of the old inventory.
        mass_factor = 1.0
        constraint_factor = 1.0
        if self.material.cfg.active_cells_mutable:
            try:
                if self.transitions.mass_base is None:
                    self.transitions.mass_base = self.mass.array.copy()
                live = self.live_nodes()
                constraint_factor = mass_transition_factor(
                    self.transitions.mass_base, self.mass.array, live, self.material.n_vertices
                )
                if pair_ceiling:
                    mass_factor = mass_transition_factor(
                        self.transitions.mass_base,
                        self.mass.array,
                        live,
                        self.material.n_vertices,
                        stiffness=contact_diag.get("knode_acc"),
                    )
            except (ValueError, FloatingPointError):
                # Encode refusal in the existing MIN so a bad worker cannot
                # strand its peers or add a validation collective per step.
                mass_factor = constraint_factor = -1.0
            if self.material.comm is not None:
                mass_factor, constraint_factor = map(
                    float,
                    ds.reduce_min(self.material.comm, np.array([mass_factor, constraint_factor])),
                )
            if mass_factor < 0.0 or constraint_factor < 0.0:
                raise ValueError("invalid contact mass transition on a rank")
            if self.transitions.mass_base is None:
                raise RuntimeError("contact mass baseline was not initialized")
            self.transitions.mass_base[:] = self.mass.array
        return mass_factor, constraint_factor

    def _contact_pair_bound(
        self,
        contact_diag: Mapping[str, float | npt.NDArray[np.float64]],
        *,
        pair_ceiling: bool,
        mass_factor: float,
    ) -> tuple[PrepassBound | None, float, float]:
        """Evaluate the pair bound without consuming the prepass."""
        # contact.law.oscillator_step solves k h^2 + 2 c h = 4 m.
        # With c = 0, h = 2 sqrt(m/k), so a mass ratio f gives sqrt(f).
        # With damping, h approaches 2m/c; use the conservative floor f.
        # The configured nonnegative damping ratio is constant during a run
        # (setup.cn = 2 zeta sqrt(kn rho h)); no new collective is needed.
        pair_factor = 1.0
        # The speculative pair bound has its own mass baseline: only
        # relumps AFTER that evaluation apply to it. Its stiffness rows
        # remain unscaled.
        prepass = self.transitions.prepass
        if pair_ceiling:
            damped_pairs = self.material.cfg.contact.damping_ratio != 0.0
            pair_factor = mass_factor if damped_pairs else math.sqrt(mass_factor)
            pair_step = (
                contact_ceiling_factor(self.material.cfg)
                * float(contact_diag.get("dt_pair_min", 1e9))
                * pair_factor
            )
            if prepass is not None:
                prepass_error = ""
                try:
                    prepass_step = float(
                        prepass.pair_timestep(
                            self.mass.array,
                            self.live_nodes(),
                            self.material.n_vertices,
                            damped=damped_pairs,
                        )
                    )
                    if math.isnan(prepass_step) or prepass_step < 0.0:
                        raise ValueError("invalid prepass pair timestep")
                except Exception as exc:
                    if self.material.comm is None:
                        raise
                    prepass_error = f"rank {self.material.comm.rank}: {type(exc).__name__}: {exc}"
                    prepass_step = -1.0
                if self.material.comm is not None:
                    prepass_step = float(ds.reduce_min(self.material.comm, prepass_step))
                    if prepass_step < 0.0:
                        errors = self.material.comm.allgather(prepass_error)
                        ds.COMMUNICATION.mpi["allgather"] += 1
                        raise ValueError(
                            "contact prepass pair bound: "
                            + "; ".join(error for error in errors if error)
                        )
                # A rebuilt topology replaces the old pair inventory.
                pair_step = contact_ceiling_factor(self.material.cfg) * prepass_step
        else:
            # Descriptive raw pair step only: current assembled rows, not
            # this lagged oscillator, limit the nodal inventory at its
            # current mass.
            pair_step = float(
                prepass.dt_pair_min if prepass is not None else contact_diag.get("dt_pair_min", 1e9)
            )
        return prepass, pair_step, pair_factor

    def select(
        self,
        current: float,
        *,
        minJ_now: float,
        dt_prev: float,
        contact_diag: Mapping[str, float | npt.NDArray[np.float64]],
        trace: Callable[..., Any] | None = None,
        refresh_corner_force: Callable[..., Any] | None = None,
        event: EventKick | None = None,
    ) -> tuple[float, ...]:
        """Propose (selected_dt, current_ceiling) collectively, no commit.

        Contact inventory may be lagged here; the freshly evaluated
        pre-kick bound must still admit the chosen interval. An optional
        trace receives detached selection evidence rather than ownership of
        live histories.
        """
        requested = current
        nodal_contact = getattr(self.material.cfg.contact, "kn_mode", None) == "nodal"
        pair_ceiling = not uses_assembled_contact_step(self.material.cfg)
        regrowth = StabilityRuntime._return_policy(self)
        if regrowth is not None:
            regrowth.offer = None
        # Only this select call owns the prepared local rows. Ineligible
        # bundles keep their original calls; no slot is retained by
        # detached event bounds.
        viscosity_rows: list[PreparedDampingRows | None] | None = None
        if self.transitions.element_bound_step != dt_prev:
            if (
                self.material.cfg.regularization.enable_bulk_visc
                and not self.material.cfg.regularization.enable_strain_rate_viscosity
                and getattr(self.kernels, "transformed_gradient_bound_pair", None) is not None
                and getattr(self.kernels, "geometric_points", None) is not None
            ):
                viscosity_rows = [None]
                self.refresh_element_bound(dt_prev, damping_rows=viscosity_rows)
            else:
                self.refresh_element_bound(dt_prev)
        self.transitions.element_bound_step = None
        reference = self.dt.reference_wave[0]
        barrier_lambda = barrier_stiffness_bound(
            self.dc_state.barrier_stiffness_ratio[0], reference
        )
        material_barrier_cap = _variable_step_dt_cap(
            self.dt.lambda_elem[0] + barrier_lambda,
            (2.0 * self.material.cfg.time.cfl_safety) ** 2,
            dt_prev,
        )
        wave_dt = min(self.wave_dt, reference.timestep) if reference is not None else self.wave_dt
        # det_scale is trace evidence only. Step selection uses s5_elem
        # from stability.element_stability_bound, including crushed cells
        # through current gradients and inertia in the assembled nodal
        # comparison.
        minJ_clamped = max(min(minJ_now, 1.0), 1e-6)
        sigma_scale = max(min(self.points.sigma_min[0], 1.0), 0.01)
        det_scale = min(minJ_clamped ** (1.0 / 3.0), sigma_scale)
        if self.material.cfg.time.dt_composite and self.dt.s5_elem[0] > 0.0:
            # three derived channels replace the global det_scale:
            # Wave-speed ceiling, element-stability bound, ACC
            # constitutive-accuracy budget; the other branch has no ACC
            # cap.
            DT_wave_cur = min(wave_dt, self.dt.acc[0])
        else:
            # No accuracy budget: the wave ceiling and the element bound
            # alone. No guard on s5_elem is needed here, unlike the branch
            # above -- the cap on the next line is unconditional, so a
            # failed bound (0.0) zeroes the step and the run stops at the
            # floor whether or not the heuristic was applied first.
            DT_wave_cur = wave_dt
        DT_wave_cur = min(DT_wave_cur, self.dt.s5_elem[0])
        _f_mass, _f_constraints = StabilityRuntime._advance_contact_mass(
            self, contact_diag, pair_ceiling=pair_ceiling
        )
        _pre, _dt_pairs_now, _f_pair = StabilityRuntime._contact_pair_bound(
            self, contact_diag, pair_ceiling=pair_ceiling, mass_factor=_f_mass
        )
        # Damped-oscillator stable-increment factor:
        # xi = b1 + b2^2*(Le/c)*max(0,-trD);
        # dt_factor = sqrt(1+xi^2) - xi.
        # trD estimated per GP from the batched J history over the last
        # interval (one-step lag — the available information for an
        # explicit bound).
        _bv_dt_factor = 1.0
        _trD_est = None
        if (
            pair_ceiling
            and self.material.cfg.regularization.enable_bulk_visc
            and self.material.kinematics.J[0] is not None
        ):
            # xi = b1 + b2^2 (Le/c) max(0, -trD). The linear viscous term
            # damps both expansion and compression; only the quadratic term
            # is conditional on compression.
            _trD_comp = 0.0
            quadratic = self.material.cfg.regularization.bv_b2 != 0.0
            if (
                quadratic
                and self.transitions.previous_J is not None
                and len(self.transitions.previous_J) == len(self.material.kinematics.J[0])
                and dt_prev > 0.0
            ):
                with np.errstate(divide="ignore", invalid="ignore"):
                    _trD_est = (
                        np.log(
                            np.maximum(self.material.kinematics.J[0], 1e-6)
                            / np.maximum(self.transitions.previous_J, 1e-6)
                        )
                        / dt_prev
                    )
                # the compressive rate over the points of EXISTING
                # elements: a deleted element's points, carried by their
                # neighbours, would throttle dt on a phantom volume rate
                _trD_ex = _trD_est[
                    self.material.gp.active_mask(self.material.cfg, self.material.cells)
                ]
                _trD_comp = float(max(0.0, -np.min(_trD_ex))) if _trD_ex.size else 0.0
            if quadratic and self.material.comm is not None:
                _trD_comp = ds.reduce_max(
                    self.material.comm, _trD_comp
                )  # the strongest compression anywhere
            # Retain the wave ceiling independently of the current
            # assembled damping budget below. A minimum edge/global rate
            # does not establish that budget; cancellation must not zero
            # this cap.
            _bv_dt_factor = bulk_viscosity_factor(
                self.material.cfg.regularization.bv_b1,
                self.material.cfg.regularization.bv_b2,
                self.mesh_length,
                self.material.cfg.properties.c_wave,
                _trD_comp,
            )
            if quadratic:
                self.transitions.previous_J = self.material.kinematics.J[0].copy()
        # Material/barrier and constraint rows share one (2*CFL)^2 budget.
        # CORNER_FORCE alone also has a design target 4*beta; ordinary
        # contact must not inherit that tighter target. These frozen
        # endpoint budgets do not prove stability through variable steps or
        # contact branch transitions.
        fresh_constraints = (
            _pre is not None or self.transitions.constraint_rows_dirty or nodal_contact
        )
        lam_c, lam_d = self.state.combined[0], self.state.corner_force_only[0]
        contact_rate = 0.0
        if fresh_constraints:
            # Refresh current CORNER_FORCE rows after activity changes: the
            # force endpoint and pending work must not be overwritten here.
            corner_force_rows = None
            if self.material.cfg.distortion.corner_force:
                if refresh_corner_force is None:
                    raise RuntimeError(
                        "constraint refresh requires a private CORNER_FORCE row evaluator"
                    )
                corner_force_rows = refresh_corner_force()
            contact_rows = _pre.contact_rows if _pre is not None else contact_diag.get("knode_acc")
            if nodal_contact:
                # The guard and selector use the same contraction at
                # CURRENT mass. A rebuilt inventory carries its damping
                # rows too; neither channel may retain the removed
                # inventory's inertia.
                damping_rows = (
                    _pre.damping_rows if _pre is not None else contact_diag.get("cnode_acc")
                )
                lam_c, lam_d, contact_rate = StabilityRuntime.channel_bounds(
                    self, contact_rows, cnode_acc=damping_rows, corner_force_rows=corner_force_rows
                )
            else:
                lam_c, lam_d = self.bounds(contact_rows, corner_force_rows=corner_force_rows)
        _dt_constraint_cap = constraint_channel_caps(
            lam_c,
            lam_d,
            dt_prev,
            self.material.cfg.time.cfl_safety,
            self.material.cfg.distortion.corner_force_beta,
            self.material.cfg.distortion.corner_force,
            True,
            lambda_element=self.dt.lambda_elem[0] + barrier_lambda,
        )
        if not fresh_constraints:
            _dt_constraint_cap *= _f_constraints  # includes lagged CORNER_FORCE support
        self.transitions.prepass = None
        self.transitions.constraint_rows_dirty = False
        _dt_others = (
            min(DT_wave_cur * _bv_dt_factor, material_barrier_cap, self.contact_dt, _dt_pairs_now)
            if pair_ceiling
            else min(DT_wave_cur, material_barrier_cap, self.contact_dt)
        )
        if self.material.cfg.distortion.corner_force and _dt_constraint_cap < _dt_others:
            self.corner_force_state.stats["dtcap"] += 1
        DT_stable_cur = min(_dt_others, _dt_constraint_cap)
        damping_cap = math.inf
        rate = 0.0
        if (
            self.material.cfg.regularization.enable_strain_rate_viscosity
            or self.material.cfg.regularization.enable_bulk_visc
            or self.material.cfg.regularization.hourglass_control != "off"
        ):
            if self.damping is None:
                raise RuntimeError("numerical viscosity requires its current damping bound")
            if viscosity_rows is None:
                rate = self.damping.damping_rate(
                    self.material.geometry, self.material.weights, self.mass, self.kernels
                )
            else:
                rate = self.damping.damping_rate(
                    self.material.geometry,
                    self.material.weights,
                    self.mass,
                    self.kernels,
                    local_rows=viscosity_rows[0],
                )
            if not nodal_contact:
                damping_cap = damped_step_cap(DT_stable_cur, dt_prev, rate)
                DT_stable_cur = min(DT_stable_cur, damping_cap)
        if nodal_contact and (rate + contact_rate > 0.0 or regrowth is not None or dt_prev == 0.0):
            # Use the guard's exact budget and CFL convention, rather than
            # inferring a safety-scaled stiffness from an independent cap.
            # That inference applies CFL to stiffness but not damping, and
            # disagrees with the guard whenever CFL != 1 and damping != 0.
            lam = self.dt.lambda_elem[0] + barrier_lambda + lam_c
            total_rate = rate + contact_rate
            budget = (2.0 * self.material.cfg.time.cfl_safety) ** 2
            damping_cap = _coupled_inventory_step_cap(
                lam, total_rate, budget, dt_prev, equal_step=regrowth is not None
            )
            DT_stable_cur = min(DT_stable_cur, damping_cap)
        self.state.numerical_damping_rate[0] = float(rate)
        event_cap = math.inf
        event_lambda_old = event_rate_old = None
        if (event is not None) and (event.stiffness_bound is not None):
            _, event_cap = _event_inventory_step_cap(
                event,
                self.dt.lambda_elem[0] + barrier_lambda + lam_c,
                rate + contact_rate,
                (2.0 * self.material.cfg.time.cfl_safety) ** 2,
                dt_prev,
                equal_step=regrowth is not None,
            )
            DT_stable_cur = min(DT_stable_cur, event_cap)
            if event_cap != math.inf:
                event_lambda_old, event_rate_old = event.stiffness_bound, event.damping_rate
        current = nonincreasing_step_cap(min(current, DT_stable_cur), dt_prev)
        if (
            regrowth is not None
            and event is None
            and regrowth.may_grow(dt_prev)
            and min(requested, DT_stable_cur, getattr(self, "return_maximum", math.inf))
            >= regrowth.target
        ):
            lam = self.dt.lambda_elem[0] + barrier_lambda + lam_c
            returned, closing = regrowth.propose(dt_prev, lam)
            if returned > dt_prev:
                regrowth.offer = (returned, lam, closing)
                current = returned
        # The floor is a stop threshold, never permission to exceed a
        # bound. Preserve the offered value for tracing; the driver stops
        # before kick.
        if current < self.minimum_dt:
            self.state.stats["dt_floor"] += 1

        selection = TimestepSelection(
            requested,
            dt_prev,
            wave_dt,
            DT_wave_cur,
            minJ_now,
            self.points.sigma_min[0],
            bool(self.material.cfg.time.dt_composite and self.dt.s5_elem[0] > 0.0),
            _bv_dt_factor,
            self.dc_state.dt_factor[0],
            _f_mass,
            self.contact_dt,
            _dt_pairs_now,
            _dt_constraint_cap,
            DT_stable_cur,
            current,
            self.minimum_dt,
            damping_cap,
            material_barrier_cap,
            float(self.dt.s5_elem[0]),
            float(det_scale),
            float(event_cap),
            pair_ceiling,
            regrowth is not None,
        )
        self.state.selection[0] = selection
        # every value the selection consumed, as consumed: the replay calls
        # the same cap functions on them
        channels = getattr(
            self.state, "channels", None
        )  # namespace fixtures may omit the detached cell
        if channels is not None:
            channels[0] = dict(
                requested=float(requested),
                dt_prev=float(dt_prev),
                minimum_dt=float(self.minimum_dt),
                lambda_elem=float(self.dt.lambda_elem[0]),
                lambda_parts=getattr(self.dt, "lambda_parts", [None])[0],
                s5_elem=float(self.dt.s5_elem[0]),
                barrier_lambda=float(barrier_lambda),
                material_barrier_cap=float(material_barrier_cap),
                wave_dt=float(wave_dt),
                DT_wave_cur=float(DT_wave_cur),
                bv_dt_factor=float(_bv_dt_factor),
                det_scale=float(det_scale),
                contact_dt=float(self.contact_dt),
                dt_pair_min=float(contact_diag.get("dt_pair_min", 1e9)),
                f_mass=float(_f_mass),
                f_pair=float(_f_pair),
                dt_pairs_now=float(_dt_pairs_now),
                prepass=_pre is not None,
                lam_c=float(lam_c),
                lam_d=float(lam_d),
                contact_rate=float(contact_rate),
                constraint_cap=float(_dt_constraint_cap),
                dt_others=float(_dt_others),
                numerical_rate=float(rate),
                damping_cap=float(damping_cap),
                budget=float((2.0 * self.material.cfg.time.cfl_safety) ** 2),
                stable=float(DT_stable_cur),
                selected=float(current),
                nodal_contact=bool(nodal_contact),
                fresh_constraints=bool(fresh_constraints),
                pair_ceiling=bool(pair_ceiling),
            )
            if regrowth is not None:
                channels[0].update(
                    step_regrowth=True,
                    return_admitted=0.0 if regrowth.offer is None else regrowth.offer[0],
                )
            if getattr(getattr(self.material.cfg, "output", None), "timestep_channels", False):
                channels[0].update(
                    event_cap=float(event_cap),
                    event_lambda_old=event_lambda_old,
                    event_rate_old=event_rate_old,
                )
        if trace is not None:
            trace(self, selection, _trD_est)
        return current, DT_stable_cur

    def observe_constraints(
        self,
        *,
        dt_step: float,
        dt_prev: float,
        contact_diag: dict[str, float | npt.NDArray[np.float64]],
        channels: tuple[float, ...] | None = None,
        event: EventKick | None = None,
    ) -> FrozenStepBound | None:
        """Inspect the realized frozen budget; retain its scalar evidence.

        Supplied channels must belong to this force endpoint. Otherwise the
        current nodal rows are assembled/reduced here on every rank. This
        observation does not replace pre-kick admission or prove event
        stability.
        """
        # The material cap is mandatory, independently of the optional
        # contact geometry/composite diagnostics. Never report its live
        # contribution as zero merely because the accuracy controller is
        # disabled.
        _lambda_e = self.dt.lambda_elem[0] + barrier_stiffness_bound(
            self.dc_state.barrier_stiffness_ratio[0], self.dt.reference_wave[0]
        )
        envelope_prev = (
            max(dt_prev, dt_step) if StabilityRuntime._return_policy(self) is not None else dt_prev
        )
        _Ve, _, _, _Ve_lim, _ = stability_budget_values(
            dt_step, _lambda_e, 0.0, self.material.cfg.time.cfl_safety, dt_prev=envelope_prev
        )
        _vtol = 256.0 * np.finfo(float).eps
        self.state.stats["elem_vmax"] = max(self.state.stats["elem_vmax"], _Ve)
        if _Ve > _Ve_lim * (1.0 + _vtol):
            self.state.stats["elem_viol"] += 1
        # Nominal assembled contact rows exist in every mode. Their budget
        # cannot depend on the optional accuracy/geometry diagnostics.
        _live_check = getattr(self.material.cfg.contact, "kn_mode", None) == "nodal"
        if _live_check:
            if channels is None:
                channels = StabilityRuntime.channel_bounds(
                    self,
                    contact_diag.get("knode_acc"),
                    cnode_acc=contact_diag.get("cnode_acc"),
                    require_contact=True,
                )
            _lambda_constraint, _lambda_corner_force_only, _contact_rate = channels
        else:
            _lambda_constraint, _lambda_corner_force_only = self.bounds(
                contact_diag.get("knode_acc")
            )
        # Runtime central-difference stability evidence for the opt-in
        # CORNER_FORCE and composite controllers. Smooth branches use
        # assembled absolute Jacobian row sums: the CORNER_FORCE
        # contribution differentiates its barrier, evolving normal, signed
        # perpendicular-foot weights, and force distribution; contact
        # differentiates the selected face normal, closest point, area,
        # tangential projection, and distribution. Inactive CORNER_FORCE
        # pairs carry their one-sided onset tangent.

        # Face changes, engagement changes, and history-map changes are
        # nonsmooth: no classical derivative exists at those events. Their
        # realized full-force secant is retained as an event-direction
        # sample. The local operator bound and event secant are both
        # mass-scaled before checking the exact variable-step combined
        # budget with q_n = 0.5*dt_n*(dt_(n-1)+dt_n):
        # q_n lambda_elem <= (2*CFL)^2,
        # q_n lambda_constraint <= (2*CFL)^2 - q_n lambda_elem,
        # q_n (lambda_elem + lambda_constraint) <= (2*CFL)^2.
        # These frozen-coefficient checks are not a nonlinear trajectory
        # theorem. Step changes are descriptive evidence; the fixed-M/K
        # undamped sequence statement belongs to nonincreasing_step_cap and
        # StepRegrowth, and a change alone is not a violated bound. A
        # per-STEP cap count beside the running one. The correlation this
        # exists for -- was a secant capped on the same step a pair opened?
        # -- cannot be read from a cumulative total, which only differences
        # correctly when every step is written, and the trace cadence is a
        # configuration choice.
        self.state.stats["secant_capped_step"] = 0
        if self.material.cfg.distortion.corner_force or self.material.cfg.time.dt_composite:
            # The same nodewise contraction as selection, now with the live
            # contact result and the CORNER_FORCE force endpoint for this
            # increment. Realized force secant over the completed
            # coordinate increment. This catches the actual nonsmooth
            # face/active/history transitions which cannot be represented
            # by a single branch Jacobian.
            _fgeom = as_array(self.contact_force).copy()
            if self.material.cfg.distortion.corner_force:
                _fgeom += self.corner_force_state.array
            _xgeom = (
                self.contact_engine.previous_mesh_coords
                if self.material.comm is not None and self.contact_engine is not None
                else self.contact_state.prev_coords[0]
            )
            if _xgeom is None and self.contact_engine is None:
                # With contact disabled, no contact evaluation stores
                # geometry. Sample the same pre-kick force endpoint from
                # the material's local/ghost reference coordinates and
                # current displacement.
                _xgeom = (
                    self.material.geometry.reference_coordinates
                    + as_array(self.material.displacement.vec).reshape(3, -1).T
                )
            if (
                _xgeom is not None
                and self.state.force_prev[0] is not None
                and self.state.coordinates_prev[0] is not None
            ):
                _dfgeom = _fgeom - self.state.force_prev[0]
                _dfinf = _mxabs(_dfgeom)
                _dxinf = _mxabs(_xgeom - self.state.coordinates_prev[0])
                _xscale = max(_mxabs(_xgeom), _mxabs(self.state.coordinates_prev[0]), 1.0)
                _fscale = max(_mxabs(_fgeom), _mxabs(self.state.force_prev[0]), 1.0)
                if self.material.comm is not None:
                    _dfinf, _dxinf, _xscale, _fscale = ds.reduce_max(
                        self.material.comm, [_dfinf, _dxinf, _xscale, _fscale]
                    )
                _xtol = 64.0 * np.finfo(float).eps * _xscale
                _ftol = 256.0 * np.finfo(float).eps * _fscale
                if _dxinf > _xtol:
                    if _dfinf > _ftol:
                        _dfnode = np.maximum.reduce(
                            [
                                np.abs(_dfgeom[: self.material.n_vertices]),
                                np.abs(
                                    _dfgeom[self.material.n_vertices : 2 * self.material.n_vertices]
                                ),
                                np.abs(
                                    _dfgeom[
                                        2 * self.material.n_vertices : 3 * self.material.n_vertices
                                    ]
                                ),
                            ]
                        )
                        _nzdf = np.nonzero(_dfnode > _ftol)[0]
                        _lambda_secant = 0.0
                        if _nzdf.size:
                            _minv_sec = np.maximum.reduce(
                                [
                                    self.mass.inverse[_nzdf],
                                    self.mass.inverse[_nzdf + self.material.n_vertices],
                                    self.mass.inverse[_nzdf + 2 * self.material.n_vertices],
                                ]
                            )
                            _lambda_secant = float(np.max(_dfnode[_nzdf] * _minv_sec)) / _dxinf
                        if self.material.comm is not None:
                            _lambda_secant = float(
                                ds.reduce_max(self.material.comm, _lambda_secant)
                            )
                        if _lambda_secant > 0:
                            # A reselection/transition force jump is a
                            # discontinuity, not a tangent stiffness: as dt
                            # shrinks, dF stays O(1) and the raw secant
                            # diverges as 1/|dx| — feeding it into the dt
                            # cap can contract dt geometrically. The dt
                            # budget accepts the secant only up to the
                            # assembled smooth branch-tangent bound already
                            # in _lambda_constraint; beyond it the event is
                            # COUNTED (secant_capped) and inspected
                            # separately through transition and energy
                            # evidence, not treated as a spectral stiffness
                            # bound.
                            if _lambda_secant > _lambda_constraint:
                                self.state.stats["secant_capped"] += 1
                                self.state.stats["secant_capped_step"] += 1
                            else:
                                _lambda_constraint = max(_lambda_constraint, _lambda_secant)
                            self.state.secant_max[0] = max(
                                self.state.secant_max[0], _dfinf / _dxinf
                            )
                            self.state.stats["transition_samples"] += 1
                            if self.material.cfg.distortion.corner_force:
                                self.corner_force_state.stats["geom_secant_n"] += 1
                elif _dfinf > _ftol:
                    # A finite force jump at a numerically zero
                    # displacement has unbounded secant stiffness and
                    # cannot be certified.
                    self.state.stats["zero_motion_jump"] += 1
            self.state.force_prev[0] = _fgeom
            self.state.coordinates_prev[0] = None if _xgeom is None else _xgeom.copy()

        _, _Vc, _Vtot, _, _Vc_lim = stability_budget_values(
            dt_step,
            _lambda_e,
            _lambda_constraint,
            self.material.cfg.time.cfl_safety,
            dt_prev=envelope_prev,
        )
        self.state.stats["constraint_vmax"] = max(self.state.stats["constraint_vmax"], _Vc)
        self.state.stats["total_vmax"] = max(self.state.stats["total_vmax"], _Vtot)
        # The residual can approach zero; scale roundoff by the total
        # budget, not by that vanishing remainder.
        if _Vc > _Vc_lim + _vtol * _Ve_lim:
            self.state.stats["constraint_viol"] += 1
        if _Vtot > _Ve_lim * (1.0 + _vtol):
            self.state.stats["total_viol"] += 1
        self.state.combined[0] = _lambda_constraint
        self.state.corner_force_only[0] = _lambda_corner_force_only
        if self.material.cfg.distortion.corner_force:
            vd = 0.5 * dt_step * (max(envelope_prev, 0.0) + dt_step) * _lambda_corner_force_only
            self.state.stats["corner_force_vmax"] = max(self.state.stats["corner_force_vmax"], vd)
            if vd > 4.0 * self.material.cfg.distortion.corner_force_beta * (1.0 + _vtol):
                self.state.stats["corner_force_target_viol"] += 1
            self.corner_force_state.stats["guard_vmax"] = max(
                self.corner_force_state.stats["guard_vmax"], _Vc
            )
            if _Vc > _Vc_lim + _vtol * _Ve_lim:
                self.corner_force_state.stats["dtviol"] += 1
        if _live_check:
            bound = StabilityRuntime.live_step_cap(
                self,
                dt_prev=dt_prev,
                contact_diag=contact_diag,
                channels=(_lambda_constraint, _lambda_corner_force_only, _contact_rate),
                event=event,
            )
            measured = bound.event_measure(dt_step)
            if measured is not None:
                self.state.stats["event_steps"] += 1
                self.state.stats["event_vmax"] = max(self.state.stats["event_vmax"], measured)
                if not measured <= bound.budget * (1.0 + _vtol):
                    self.state.stats["event_viol"] += 1
            return bound
        return None
