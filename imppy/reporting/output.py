"""Measured numerical assessments and neutral model-scope information."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

# `from __future__ import annotations` above makes EVERY annotation lazy,
# so `cfg: Config` never evaluates Config at run time and needs no quotes.
# The import exists only for readers and type checkers.
if TYPE_CHECKING:
    from typing import TypedDict

    from imppy.config import Config
    from imppy.contact.work import ContactAccounting
    from imppy.regncontrol.runtime import StabilityRuntime
    from imppy.regncontrol.work import DeferredWork

    class _ContactStep(TypedDict):
        required: bool
        checked: bool
        maximum: float | None
        limit: float
        exceeded: bool | None
        no_pairs: bool | None
        coverage: dict[str, int | None]
        maximum_interval_end: dict[str, float] | None
        first_known_exceedance_interval_end: dict[str, float] | None
        scope: str
        state_available: bool

    class _StepRecovery(TypedDict):
        state_available: bool
        initialized: bool
        amplification: float | None
        limit_reached: bool | None
        target: float | None
        limit_reached_interval_end: dict[str, float] | None

    class _EnergyAssessment(TypedDict):
        checked: bool
        exceeded: bool | None
        passed: bool | None
        state_available: bool
        reference_energy: float | None
        unmeasured_reason: str | None
        closure_tolerance: float
        sampled_drift_max: float | None
        sampled_drift_max_at: dict[str, float] | None
        sampled_rows: int | None
        sampled_drift_scope: str
        work_balance_residual_max: float | None
        work_balance_residual_max_at: dict[str, float] | None
        work_balance_closed_levels: int | None
        work_balance_unmeasured_reason: str | None
        work_balance_scope: str
        reasons: list[str]

    class _FoldRule(TypedDict):
        raw: bool | None
        resolved: bool
        source: str
        whole_cell_check: dict[str, int | str | None]


# -------------------------------------------------------------------------
# accepted endpoint and timestep assessment
# -------------------------------------------------------------------------


def reached_target_time(time: float, target: float) -> bool:
    """Recognize an integrated endpoint within the clock's roundoff.

    The budget scales with the actual simulation time, never with a
    one-second floor. This does not advance the state or replace its
    accepted clock.
    """
    return bool(
        math.isfinite(time)
        and math.isfinite(target)
        and target > 0.0
        and time >= 0.0
        and abs(time - target) <= 64 * math.ulp(max(target, time))
    )


def _reported_interval_end(stats: dict[str, float], stem: str) -> dict[str, float] | None:
    """Read a recorded event step/time, inferring no earlier clock."""
    step, time = stats.get(stem + "_step"), stats.get(stem + "_time")
    if step is None or time is None:
        return None
    if (
        not math.isfinite(step)
        or step < 1
        or int(step) != step
        or not math.isfinite(time)
        or time < 0.0
    ):
        return None
    return dict(step=int(step), time=float(time))


def _accepted_interval_end(
    value: tuple[int, float] | None,
) -> tuple[float, float] | tuple[None, None]:
    """Return validated float (step count, time), or (None, None).

    Zero completed steps is permitted for initial-state reports. This
    validates the separately accepted clock; it never infers it from a
    reporting history.
    """
    if value is None:
        return None, None
    try:
        step, time = map(float, value)
    except (TypeError, ValueError, OverflowError):
        return None, None
    if (
        math.isfinite(step)
        and step >= 0.0
        and step == int(step)
        and math.isfinite(time)
        and time >= 0.0
    ):
        return step, time
    return None, None


def _within_accepted_prefix(
    event: dict[str, float] | None, accepted_interval_end: tuple[int, float] | None
) -> bool:
    if event is None or accepted_interval_end is None:
        return False
    step, time = _accepted_interval_end(accepted_interval_end)
    return bool(
        step is not None and time is not None and event["step"] <= step and event["time"] <= time
    )


def accepted_contact_timestep_report(
    cfg: Config,
    stats: dict[str, float],
    *,
    state_available: bool = True,
    accepted_interval_end: tuple[int, float] | None = None,
) -> _ContactStep:
    """Report max(previous dt, current dt) / fresh contact critical step.

    The driver uses owner-complete stiffness/damping comparison rows and
    current free-DOF inverse mass; fully constrained nodes do not limit it.
    Low-level callers without that projection retain raw pair/node
    measurements. Material and distortion-control contributions are
    excluded. Only the nodal policies use this as a reporting verdict; it
    is not a general nonlinear or changing-contact stability certificate.
    """
    accepted = int(stats.get("committed_steps", 0)) if state_available else 0
    covered = int(stats.get("contact_pair_checked_steps", 0)) if state_available else 0
    no_pair = int(stats.get("contact_pair_no_pair_steps", 0)) if state_available else 0
    numerator = float(stats.get("contact_pair_max_dt", 0.0)) if state_available else 0.0
    critical = float(stats.get("contact_pair_max_critical", 0.0)) if state_available else 0.0
    measured = (
        covered > no_pair
        and math.isfinite(numerator)
        and numerator > 0.0
        and math.isfinite(critical)
        and critical > 0.0
    )
    complete = bool(
        state_available
        and accepted > 0
        and 0 <= no_pair <= covered == accepted
        and (no_pair == accepted or measured)
    )
    maximum = numerator / critical if measured else None
    limit = float(cfg.time.stability_contact_cfl_max)
    first = _reported_interval_end(stats, "contact_pair_first_exceeded")
    first_limit = stats.get("contact_pair_first_exceeded_limit")
    first_proven = (
        first is not None
        and first_limit is not None
        and math.isfinite(first_limit)
        and first_limit >= limit
    )
    if state_available:
        first_proven = first_proven and first is not None and first["step"] <= accepted
        if accepted_interval_end is not None:
            first_proven = first_proven and _within_accepted_prefix(first, accepted_interval_end)
    else:
        # A completed private commit can precede a failed public advance.
        # Only a recorded event inside the retained accepted intervals
        # survives; never read the failed tail's maximum, gain or coverage.
        first_proven = first_proven and _within_accepted_prefix(first, accepted_interval_end)
    exceeded = None
    if measured:
        from imppy.regncontrol.runtime import _contact_ratio_exceeds

        exceeded = _contact_ratio_exceeds(numerator, critical, limit)
        if not exceeded and not complete:
            exceeded = None
    elif complete and no_pair == accepted:
        exceeded = False
    elif not state_available and first_proven:
        exceeded = True
    maximum_end = (
        _reported_interval_end(stats, "contact_pair_max") if state_available and measured else None
    )
    if maximum_end is not None and maximum_end["step"] > accepted:
        maximum_end = None
    return dict(
        required=getattr(cfg.contact, "formulation", "nodal") == "nodal",
        checked=complete,
        maximum=maximum if maximum is None or math.isfinite(maximum) else None,
        limit=limit,
        exceeded=exceeded,
        no_pairs=(no_pair == accepted if complete else None),
        coverage=dict(
            accepted_steps=accepted if state_available else None,
            checked_steps=covered if state_available else None,
            with_pairs_steps=covered - no_pair if state_available else None,
            no_pair_steps=no_pair if state_available else None,
        ),
        maximum_interval_end=maximum_end,
        first_known_exceedance_interval_end=first if first_proven else None,
        scope="accepted_interval_envelope_over_fresh_contact_critical_step",
        state_available=bool(state_available),
    )


def timestep_recovery_report(
    stability: StabilityRuntime, *, state_available: bool = True
) -> _StepRecovery:
    """Read the existing policy; never initialize it or count returns."""
    policy = getattr(stability, "regrowth", None) if state_available else None
    stats = getattr(getattr(stability, "state", None), "stats", {}) if state_available else {}
    return dict(
        state_available=bool(state_available),
        initialized=policy is not None,
        amplification=None if policy is None else float(policy.gain),
        limit_reached=None if policy is None else bool(policy.closed),
        target=None if policy is None or policy.target is None else float(policy.target),
        limit_reached_interval_end=(
            _reported_interval_end(stats, "return_first_closed") if state_available else None
        ),
    )


def timestep_assessment(
    cfg: Config,
    stats: dict[str, float],
    *,
    state_available: bool = True,
    accepted_interval_end: tuple[int, float] | None = None,
) -> tuple[list[str], list[str]]:
    """Return reasons and reporting flags from timestep measurements."""
    from imppy.regncontrol.stability import step_sequence_reasons

    reasons, flags = [], []
    if cfg.time.cfl_safety > cfg.time.stability_cfl_max * (1.0 + 1e-12):
        reasons.append("TIME_STEP_STABILITY_LIMIT_EXCEEDED")
    if getattr(cfg.contact, "formulation", "nodal") == "nodal":
        pair = accepted_contact_timestep_report(
            cfg, stats, state_available=state_available, accepted_interval_end=accepted_interval_end
        )
        if pair["exceeded"] is True:
            flags.append("CONTACT_STEP_RESOLUTION_FLAG_EXCEEDED")
        if not pair["checked"]:
            reasons.append("CONTACT_PAIR_STEP_NOT_CHECKED")
    reasons.extend(
        step_sequence_reasons(stats) if state_available else ["TIMESTEP_SEQUENCE_NOT_RECORDED"]
    )
    if state_available and stats.get("dt_floor", 0):
        reasons.append("TIMESTEP_BELOW_CONFIGURED_FLOOR")
    return reasons, flags


def energy_assessment(
    cfg: Config,
    initial_energy: float,
    samples: Mapping[str, Any] | None,
    work: DeferredWork,
    *,
    state_available: bool,
    accepted_interval_end: tuple[int, float],
) -> _EnergyAssessment:
    """Assess sampled staggered energy and separately closed-level work.

    This reads scalar measurements only. A zero/nonfinite reference cannot
    define a relative tolerance. Failed terminal trials have no live-state
    verdict. Neither diagnostic establishes passivity or nonlinear impact
    accuracy.
    """
    limit = float(cfg.time.energy_closure_tol)
    scale = abs(float(initial_energy))
    reference_valid = math.isfinite(scale) and scale > 0.0
    available = bool(state_available)
    work_available = available
    samples = samples or {}

    def relative(value: float | None) -> float | None:
        if not (available and reference_valid and value is not None):
            return None
        result = float(value) / scale
        return result if math.isfinite(result) else None

    drift = relative(samples.get("maximum_abs") if samples.get("count", 0) else None)
    levels = int(work.residual_levels) if work_available else 0
    residual = relative(work.residual_abs_max if levels else None)
    endpoint = tuple(accepted_interval_end)
    sampled_end = samples.get("last_at")
    closed_end = work.residual_last_at if work_available else None
    nonfinite = bool(
        available
        and (
            samples.get("nonfinite", False)
            or (work_available and work.residual_nonfinite)
            or (
                reference_valid
                and ((samples.get("count", 0) and drift is None) or (levels and residual is None))
            )
        )
    )
    complete = bool(
        available
        and reference_valid
        and not nonfinite
        and samples.get("count", 0) >= 2
        and sampled_end == endpoint
        and levels == endpoint[0]
        and closed_end == endpoint
        and drift is not None
        and residual is not None
    )
    reasons = []
    if nonfinite:
        reasons.append("ENERGY_BALANCE_NONFINITE")
    if drift is not None and drift > limit:
        reasons.append("SAMPLED_ENERGY_DRIFT_LIMIT_EXCEEDED")
    if residual is not None and residual > limit:
        reasons.append("WORK_BALANCE_RESIDUAL_LIMIT_EXCEEDED")
    exceeded = True if reasons else False if complete else None
    if not complete:
        reasons.append("ENERGY_ASSESSMENT_INCOMPLETE")

    def at(value: tuple[int, float] | None) -> dict[str, float] | None:
        return (
            None
            if not available or value is None
            else dict(step=int(value[0]), time=float(value[1]))
        )

    return dict(
        checked=complete,
        exceeded=exceeded,
        passed=False if exceeded else True if complete else None,
        state_available=available,
        reference_energy=scale if reference_valid else None,
        unmeasured_reason=None
        if reference_valid
        else "initial kinetic energy is zero or nonfinite",
        closure_tolerance=limit,
        sampled_drift_max=drift,
        sampled_drift_max_at=at(samples.get("maximum_at")),
        sampled_rows=int(samples.get("count", 0)) if available else None,
        sampled_drift_scope="existing staggered monitor rows; pending work may use the preceding "
        "level",
        work_balance_residual_max=residual,
        work_balance_residual_max_at=at(work.residual_max_at if work_available else None),
        work_balance_closed_levels=levels if work_available else None,
        work_balance_unmeasured_reason=(None if work_available else "state unavailable"),
        work_balance_scope="completed endpoint work before the next material update",
        reasons=reasons,
    )


def projectile_fold_rule(cfg: Config, erosion: dict[str, int] | None = None) -> _FoldRule:
    """Return the projectile-fold rule, its source and whole-cell checks.

    Positive-J geometric projectile erosion bypasses this automatic rule.
    """
    return dict(
        raw=cfg.bullet_fold_erosion_authored,
        resolved=bool(cfg.bullet_fold_erosion),
        source=cfg.bullet_fold_erosion_source,
        whole_cell_check=dict(
            applicable=bool(cfg.projectile_fold_rule_applicable),
            failed_evaluations=None
            if erosion is None
            else int(erosion.get("n_bullet_fold_declared", 0)),
            folds_not_confirmed=None
            if erosion is None
            else int(erosion.get("n_bullet_fold_unproved", 0)),
            not_passed_retained=None
            if erosion is None
            else int(erosion.get("n_bullet_certificate_unresolved", 0)),
            scope="global cell-evaluation counts; a failed evaluation does not "
            "confirm an inversion",
        ),
    )


# -------------------------------------------------------------------------
# model scope and numerical assessments
# -------------------------------------------------------------------------


NUMERICAL_REASON_CODES = (
    "MATERIAL_ELEMENT_BOUND_VIOLATION",
    "COUPLED_CONSTRAINT_BOUND_VIOLATION",
    "COUPLED_TOTAL_BOUND_VIOLATION",
    "CONTACT_TRANSITION_SECANT_ABOVE_TANGENT_BOUND",
    "CONTACT_GEOMETRY_ZERO_MOTION_FORCE_JUMP",
    "CONTACT_GEOMETRY_JACOBIAN_FAILURE",
    "CONTACT_PENETRATION_TARGET_EXCEEDED",
    "CONTACT_DAMPING_ENERGY_INJECTION",
    "CONTACT_INACTIVE_PAIR_STORED_ENERGY",
    "CONTACT_REJECTED_PAIR_ENGAGED",
    "CONTACT_HYBRID_BOUND_VIOLATION",
    "CONTACT_DEEP_CANDIDATE_UNRESOLVED",
    "NONFINITE_NUMERICAL_DIAGNOSTIC",
    "BULK_ENERGY_INJECTION",
    "STRAIN_RATE_VISCOSITY_ENERGY_INJECTION",
    "HOURGLASS_ENERGY_INJECTION",
    "NONFINITE_NUMERICAL_DISSIPATION",
    "DC_IMPULSE_PGS_OVERFLOW",
    "DC_IMPULSE_KE_INJECTION",
    "DC_IMPULSE_SCREEN_MISS",
    "DC_BARRIER_REGULARIZATION_ENGAGED",
    "CORNER_FORCE_BARRIER_REGULARIZATION_ENGAGED",
    "CORNER_FORCE_GEOMETRY_JACOBIAN_FAILURE",
    "CORNER_FORCE_CONSTRAINT_BOUND_VIOLATION",
    "CORNER_FORCE_DEGENERATE_CONTACT_GEOMETRY",
    "CORNER_FORCE_NON_INJECTION_MARGIN_EXCEEDED",
    "CORNER_FORCE_NON_INJECTION_MARGIN_NOT_MEASURED",
    "HYPO_PRESSURE_CLAMP_ENGAGED",
    "HYPER_PRESSURE_FLOOR_ENGAGED",
    "KINEMATIC_CONTACT_KE_INJECTION",
    "RIGID_PROJECTION_KE_INJECTION",
    "RIGID_PROJECTION_DISSIPATION_EXCEEDED",
)


def removal_account(erosion: dict[str, float], damage_deleted: int) -> dict[str, dict[str, float]]:
    """Return cells and physical mass [kg] removed, by criterion.

    geometric.mass covers threshold and proved-fold removal together;
    geometric.cells excludes the cells counted in bullet_fold_cells.
    """
    return dict(
        damage=dict(cells=int(damage_deleted), mass=float(erosion["removed_mass_damage"])),
        collapse=dict(
            cells=int(erosion["n_deleted_collapse"]),
            bullet_cells=int(erosion["n_deleted_collapse_bullet"]),
            mass=float(erosion["removed_mass_collapse"]),
        ),
        geometric=dict(
            cells=int(erosion["n_deleted_geometric"]),
            bullet_cells=int(erosion["n_deleted_geometric_bullet"]),
            bullet_fold_cells=int(erosion["n_bullet_fold_eroded"]),
            mass=float(erosion["removed_mass_geometric"]),
        ),
    )


def contact_consistency_report(accounting: ContactAccounting) -> dict[str, float]:
    """Read the accumulated contact checks once at terminal assessment.

    Search retries and masked geometry are not accepted-state violations. A
    deep skip rejects an unloaded candidate without a continuation proof;
    loaded pairs refuse before this counter increments. This function
    performs no communication or new pair traversal.
    """
    return dict(
        phantom_energy=accounting.phantom_E_max,
        maximum_offset=accounting.offset_max_run,
        forward_rejected_engaged=accounting.fwd_rejected_engaged_cum,
        reverse_rejected_engaged=accounting.rev_rejected_engaged_cum,
        hybrid_contradictions=accounting.hyb_cum["violation"],
        forward_deep_skips=accounting.deep_skip_cum[0],
        invalid_candidates=accounting.candidate_invalid_cum,
    )


def _corner_force_margin_reason(
    corner_force: dict[str, float], energy_transfers: dict[str, float], defect: float
) -> str | None:
    """Classify the corner-force non-injection margin, when enabled.

    Positive infinity is the unused-margin sentinel. With recorded pairs or
    work, that sentinel or a missing margin is reported as unmeasured.
    """
    margin = corner_force.get("np_min")
    if corner_force.get("np_nonfinite", False) or (
        margin is not None and (math.isnan(margin) or margin == -math.inf)
    ):
        return "NONFINITE_NUMERICAL_DIAGNOSTIC"
    if (margin is None or margin == math.inf) and (
        corner_force.get("n_pairs_max", 0) > 0
        or energy_transfers.get("corner_force", 0.0) != 0.0
        or corner_force.get("E_removed", 0.0) != 0.0
    ):
        return "CORNER_FORCE_NON_INJECTION_MARGIN_NOT_MEASURED"
    if margin is not None and math.isfinite(margin) and margin < -defect:
        return "CORNER_FORCE_NON_INJECTION_MARGIN_EXCEEDED"
    return None


def numerical_reasons(
    cfg: Config, measurements: Mapping[str, Any], *, initial_energy: float
) -> list[str]:
    """Read detached measurements; combine rank-local reasons once at exit.

    The flags are numerical assessment results, not a nonlinear stability
    or physical-accuracy proof. Missing inactive channels do not become
    data.
    """
    reasons = []
    scale = abs(float(initial_energy))
    defect, roundoff = 1e-6 * scale, 1e-10 * scale

    def check_metric(
        table: dict[str, float], key: str, code: str | None = None, threshold: float = 0.0
    ) -> None:
        # A missing code requests only the finite-value check.
        value = table.get(key)
        if value is None:
            return
        if not math.isfinite(float(value)):
            reasons.append("NONFINITE_NUMERICAL_DIAGNOSTIC")
        elif code is not None and value > threshold:
            reasons.append(code)

    op, dc, corner_force = (
        measurements["operator"],
        measurements["dc"],
        measurements["corner_force"],
    )
    energy_transfers = measurements["energy_transfers"]

    # Operator and contact checks.
    for key, code in (
        ("elem_viol", "MATERIAL_ELEMENT_BOUND_VIOLATION"),
        ("constraint_viol", "COUPLED_CONSTRAINT_BOUND_VIOLATION"),
        ("total_viol", "COUPLED_TOTAL_BOUND_VIOLATION"),
        ("secant_capped", "CONTACT_TRANSITION_SECANT_ABOVE_TANGENT_BOUND"),
        ("zero_motion_jump", "CONTACT_GEOMETRY_ZERO_MOTION_FORCE_JUMP"),
    ):
        check_metric(op, key, code)
    check_metric(measurements["contact_geometry"], "fd_fail", "CONTACT_GEOMETRY_JACOBIAN_FAILURE")
    check_metric(
        measurements["contact_quality"],
        "pen_ratio_max",
        "CONTACT_PENETRATION_TARGET_EXCEEDED",
        1.0 * (1.0 + 1e-8),
    )
    check_metric(measurements["contact_quality"], "accepted_ratio_max")
    check_metric(
        measurements["contact_damping"],
        "injection_energy",
        "CONTACT_DAMPING_ENERGY_INJECTION",
        defect,
    )
    integrity = measurements.get("contact_integrity", {})
    check_metric(integrity, "maximum_offset")
    for key, code in (
        ("phantom_energy", "CONTACT_INACTIVE_PAIR_STORED_ENERGY"),
        ("forward_rejected_engaged", "CONTACT_REJECTED_PAIR_ENGAGED"),
        ("reverse_rejected_engaged", "CONTACT_REJECTED_PAIR_ENGAGED"),
        ("hybrid_contradictions", "CONTACT_HYBRID_BOUND_VIOLATION"),
        ("forward_deep_skips", "CONTACT_DEEP_CANDIDATE_UNRESOLVED"),
    ):
        check_metric(integrity, key, code)

    # Dissipation and distortion-control checks.
    for channel in ("bulk", "strain_rate_viscosity", "hourglass"):
        check_metric(
            energy_transfers, channel + "_injection", channel.upper() + "_ENERGY_INJECTION", defect
        )
    check_metric(energy_transfers, "numerical_nonfinite", "NONFINITE_NUMERICAL_DISSIPATION")
    if cfg.distortion.enable_dc_impulse:
        for key, code in (
            ("pgs_overflow", "DC_IMPULSE_PGS_OVERFLOW"),
            ("miss", "DC_IMPULSE_SCREEN_MISS"),
            ("ke_gain_events", "DC_IMPULSE_KE_INJECTION"),
        ):
            check_metric(dc, key, code)
        check_metric(dc, "KEinj_dc", "DC_IMPULSE_KE_INJECTION", defect)
    check_metric(dc, "floor_events", "DC_BARRIER_REGULARIZATION_ENGAGED")
    if cfg.distortion.corner_force:
        for key, code in (
            ("floor_events", "CORNER_FORCE_BARRIER_REGULARIZATION_ENGAGED"),
            ("geom_exact_fail", "CORNER_FORCE_GEOMETRY_JACOBIAN_FAILURE"),
            ("dtviol", "CORNER_FORCE_CONSTRAINT_BOUND_VIOLATION"),
            ("ndegen", "CORNER_FORCE_DEGENERATE_CONTACT_GEOMETRY"),
        ):
            check_metric(corner_force, key, code)
        margin_reason = _corner_force_margin_reason(corner_force, energy_transfers, defect)
        if margin_reason is not None:
            reasons.append(margin_reason)

    # Pressure regularization and kinematic/rigid projections.
    if energy_transfers.get("pclamp_steps", 0):
        reasons.append(
            "HYPO_PRESSURE_CLAMP_ENGAGED"
            if cfg.model.constitutive_model == "hypo"
            else "HYPER_PRESSURE_FLOOR_ENGAGED"
        )
    check_metric(measurements["kin"], "KEinj_kc", "KINEMATIC_CONTACT_KE_INJECTION", defect)
    if cfg.scenario.rigid_bullet:
        check_metric(measurements["rigid"], "ke_gain", "RIGID_PROJECTION_KE_INJECTION", defect)
        check_metric(
            measurements["rigid"],
            "dissipation",
            "RIGID_PROJECTION_DISSIPATION_EXCEEDED",
            cfg.time.energy_closure_tol * scale + roundoff,
        )
    return sorted(set(reasons))


def complete_cli_assessment(cfg: Config, status: dict[str, Any]) -> dict[str, Any]:
    """Attach measured reasons, model scope and coverage limits.

    A proof limitation describes coverage, not an observed numerical
    failure. Model selections alone do not change the completion status.
    """
    flags = list(status.get("reporting_flags", ()))
    if status.get("model_validity", {}).get("crossed") is True:
        flags.append("MODEL_VALIDITY_ENVELOPE_EXCEEDED")
    quality = status.get("contact_quality", {})
    if quality.get("checked") and quality["onset_ratio_max"] > quality["onset_limit"] * (
        1.0 + 1e-8
    ):
        flags.append("CONTACT_ONSET_DEPTH_EXCEEDED")
    if quality.get("candidates_rejected"):
        flags.append("CONTACT_INVALID_CANDIDATE_REJECTED")
    reasons = list(status.get("numerical_reasons", ()))
    reasons.extend(status.get("timestep_reasons", ()))
    reasons.extend(status.get("energy", {}).get("reasons", ()))
    momentum = status.get("momentum", {})
    if momentum.get("checked") and momentum.get("passed") is False:
        reasons.append("MOMENTUM_BALANCE_EXCEEDED")
    fold_check = (
        status.get("removal_rules", {}).get("projectile_fold_rule", {}).get("whole_cell_check", {})
    )
    if fold_check.get("folds_not_confirmed", 0):
        reasons.append("BULLET_FOLD_NOT_CONFIRMED_RETAINED")
    if fold_check.get("not_passed_retained", 0):
        reasons.append("BULLET_CELL_CHECK_NOT_PASSED_RETAINED")
    status["reporting_flags"] = sorted(set(flags))
    status["stability_reasons"] = sorted(set(reasons))
    status["model_scope"] = model_scope(cfg)
    status["consistency_limitations"] = (
        ["CONTACT_GEOMETRIC_ROWS_NOT_UPPER_BOUNDS"]
        if cfg.distortion.corner_force or cfg.time.dt_composite
        else []
    )
    status["numerical_assessment_scope"] = (
        "measured operator, work, momentum, removal and control accounts"
    )
    if status.get("status") == "COMPLETED" and reasons:
        status["status"] = "COMPLETED_CHECKS_NOT_PASSED"
    return status


def model_scope(cfg: Config) -> list[str]:
    """Facts about selected laws and omissions, not calibration verdicts.

    These entries describe configuration. Event counts, measured numerical
    violations and mathematical coverage limits are reported separately.
    """
    scope: list[str] = []
    if cfg.thermal.enable:
        scope.extend(
            (
                (
                    "CONDUCTION_LATENT_HEAT_DISABLED"
                    if cfg.thermal.dilatation
                    else "THERMAL_EXPANSION_CONDUCTION_LATENT_HEAT_DISABLED"
                ),
                "FRICTION_VISCOUS_HEAT_NOT_TRANSFERRED",
            )
        )
        if cfg.thermal.dilatation:
            scope.append("FIRST_ORDER_SPLIT_THERMOMECHANICAL_COUPLING")
            if cfg.model.constitutive_model == "hypo":
                scope.append("HYPOELASTIC_DEVIATOR_ENERGY_APPROXIMATE")
        if cfg.thermal.melt_policy == "damage":
            scope.append("MELT_AS_DAMAGE_SURROGATE")
    else:
        scope.append("THERMOMECHANICAL_COUPLING_DISABLED")
    if not cfg.scenario.taylor and not (
        cfg.limits.enable_damage and cfg.limits.enable_element_deletion
    ):
        scope.append("FRACTURE_OR_DELETION_DISABLED")
    if cfg.limits.enable_damage:
        if not cfg.scenario.taylor and cfg.properties.plate.fracture == "declared-none":
            scope.append("FRACTURE_MODEL_NONE_PLATE")
        if not cfg.scenario.rigid_bullet:
            if not cfg.limits.enable_bullet_damage:
                scope.append("BULLET_DAMAGE_DISABLED_BY_CONFIGURATION")
            elif cfg.properties.bullet.fracture == "declared-none":
                scope.append("FRACTURE_MODEL_NONE_CORE")
    if cfg.regularization.enable_strain_rate_viscosity and (
        cfg.regularization.strain_rate_c1 > 0.0 or cfg.regularization.strain_rate_c2 > 0.0
    ):
        scope.append("STRAIN_RATE_VISCOSITY_ACTIVE")
    d = cfg.distortion
    if d.enable_dc:
        scope.append("FORCE_DISTORTION_CONTROL")
    if d.enable_geometric_erosion:
        bodies = getattr(d, "geometric_erosion_bodies", "plate")
        if bodies in ("plate", "both"):
            scope.append("PLATE_GEOMETRIC_EROSION_CONFIGURED")
        if bodies in ("bullet", "both"):
            scope.append("BULLET_GEOMETRIC_EROSION_CONFIGURED")
    if d.dc_cell and d.enable_dc_impulse:
        scope.append("WHOLE_CELL_IMPULSE_CORRECTION")
    if (
        cfg.limits.enable_element_deletion
        and cfg.limits.element_deletion_min_failed_points != "all"
    ):
        scope.append("FAILED_POINT_COUNT_DELETION")
    if cfg.active_cells_mutable:
        scope.append("RETAINED_DELETED_INERTIA")
    hourglass = cfg.regularization.hourglass_control
    if hourglass == "viscous":
        scope.append("VISCOUS_HOURGLASS_CONTROL")
    if hourglass == "physical":
        scope.extend(
            (
                "HOURGLASS_SATURATION_DECOUPLED_FROM_MEAN_STRESS",
                "HOURGLASS_DISSIPATION_NOT_IN_MATERIAL_STATE",
                "HOURGLASS_SKEW_SENSITIVE",
                "WEDGE_VISCOUS_HOURGLASS_CONTROL",
            )
        )
    if hourglass == "material":
        scope.extend(
            (
                "MATERIAL_HOURGLASS_AT_GAUSS_POINTS",
                "HOURGLASS_PLANE_STRESS_LEAK_COMBINED_PLASTIC",
                "HOURGLASS_SKEW_SENSITIVE",
                "WEDGE_VISCOUS_HOURGLASS_CONTROL",
            )
        )
    bullet_geometric = d.enable_geometric_erosion and getattr(
        d, "geometric_erosion_bodies", "plate"
    ) in ("bullet", "both")
    if d.delete_collapsed_elements or d.enable_geometric_erosion or cfg.bullet_fold_erosion:
        scope.append("NUMERICAL_REMOVAL_CONFIGURED")
    bullet_fracture = (
        cfg.limits.enable_damage
        and cfg.limits.enable_bullet_damage
        and cfg.properties.bullet.fracture == "complete"
    )
    if (
        not cfg.scenario.rigid_bullet
        and not bullet_fracture
        and (
            (
                d.delete_collapsed_elements
                and getattr(d, "collapse_deletion_bodies", "both") in ("bullet", "both")
            )
            or bullet_geometric
            or cfg.bullet_fold_erosion
        )
    ):
        scope.append("BULLET_REMOVAL_WITHOUT_FAILURE_MODEL_CONFIGURED")
    if (
        not (cfg.scenario.rigid_bullet or cfg.scenario.taylor)
        and not cfg.bullet_fold_erosion
        and not bullet_geometric
    ):
        scope.append("PROJECTILE_FOLD_RULE_INACTIVE")
    return sorted(set(scope))
