"""Coupled mass-metric QP recovery under the original fixed-row KKT gates.

Rows/multipliers remain with their owners; only original nodal impulses and
scalar products communicate. Projected gradients identify bounds. Private
CG stays feasible and returns at the first boundary hit; zero-length
blockers pivot its working face without removing any original KKT
constraint.

The caller may schedule recovery first for a later expanded QP after direct
coarse acceptance; each local and recovery stage remains separately
bounded. The recovery budget counts search directions, including its cold
first SOR. HVPs and zero pivots jointly consume at most the initial global
free dimension per reduced solve. Rejected outer lines halve until accepted
or finite representation stops progress. Original row KKT remains the sole
pass gate; the caller retains local fallback after bounded recovery
nonconvergence.
"""

import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from imppy.regncontrol.distributed import DistributedRegnControl
    from imppy.regncontrol.kernels import ImpulseOperator, PreparedImpulse, RegnControlKernels


def refine_projection(
    packed: tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ],
    velocity: npt.NDArray[np.float64],
    inverse_mass: npt.NDArray[np.float64],
    multipliers: npt.NDArray[np.float64],
    *,
    workspace: "PreparedImpulse | None",
    kernels: "RegnControlKernels",
    atol_lam: npt.NDArray[np.float64],
    atol_phi: npt.NDArray[np.float64],
    rtol: float,
    parallel: "DistributedRegnControl | None",
    budget: int,
    previous_check: list[bool | float] | tuple[bool, float, float, float],
) -> tuple[bool, int, float, float, float]:
    """Refine fixed-row mass-metric projection against original KKT gates.

    velocity and multipliers are mutable trial buffers; workspace owns the
    reusable row products. With parallel set, all ranks enter the same
    shared phases. Bounded search effort can return nonconvergence; only
    the returned original-row check permits the caller to publish a
    correction.
    """
    from imppy.regncontrol.distributed import impulse_phase

    def agreed(flag: bool) -> bool:
        return parallel.agree(flag) if parallel is not None else bool(flag)

    def total(value: float) -> float:
        return parallel.sum(value) if parallel is not None else value

    def row_dot(left: npt.NDArray[np.float64], right: npt.NDArray[np.float64]) -> float:
        with impulse_phase(parallel, "DC reduced-face row scalar product"):
            local = float(np.dot(left, right))
            if not math.isfinite(local):
                raise FloatingPointError("nonfinite reduced-face row product")
        value = float(total(local))
        if not math.isfinite(value):
            raise FloatingPointError("nonfinite reduced-face row reduction")
        return value

    last_check, used = previous_check, 1

    def finish(success: bool) -> tuple[bool, int, float, float, float]:
        return (success, used, *last_check[1:])

    with impulse_phase(parallel, "DC reduced-face private workspace"):
        if workspace is None:
            from imppy.regncontrol.kernels import python_global_impulse_workspace

            operator: ImpulseOperator = python_global_impulse_workspace(packed, inverse_mass)
        else:
            operator = workspace
        scales = operator.global_scales()
        if not np.isfinite(scales).all() or np.any(scales <= 0.0):
            raise FloatingPointError("invalid reduced-face scaling")
        raw_gradient = np.empty_like(multipliers)
        gradient = np.empty_like(multipliers)
        row_values = np.empty_like(multipliers)
        hproduct = np.empty_like(multipliers)
        nodal = np.empty_like(velocity)
        mass_action = np.empty_like(velocity)
        z = scales * multipliers
        if not np.isfinite(z).all() or np.any(z < 0.0):
            raise FloatingPointError("invalid reduced-face multipliers")

    def refresh_gradient() -> None:
        with impulse_phase(parallel, "DC reduced-face actual velocity gradient"):
            operator.gradient(velocity, raw_gradient)
            np.divide(raw_gradient, scales, out=gradient)
            if not np.isfinite(raw_gradient).all() or not np.isfinite(gradient).all():
                raise FloatingPointError("nonfinite reduced-face gradient")

    def assemble(row_weights: npt.NDArray[np.float64]) -> None:
        with impulse_phase(parallel, "DC reduced-face original stencil transpose"):
            operator.transpose(row_weights, nodal)
            if not np.isfinite(nodal).all():
                raise FloatingPointError("nonfinite reduced-face nodal impulse")
        if parallel is not None:
            parallel.assemble_vector(nodal)

    def nodal_curvature() -> float:
        with impulse_phase(parallel, "DC reduced-face physical mass action"):
            np.multiply(inverse_mass, nodal, out=mass_action)
            if not np.isfinite(mass_action).all():
                raise FloatingPointError("nonfinite reduced-face mass action")
            local = float(
                np.dot(nodal[parallel.owned], mass_action[parallel.owned])
                if parallel is not None
                else np.dot(nodal, mass_action)
            )
            if not math.isfinite(local) or local < 0.0:
                raise FloatingPointError("invalid local reduced-face curvature")
        value = float(total(local))
        if not math.isfinite(value) or value < 0.0:
            raise FloatingPointError("invalid global reduced-face curvature")
        return value

    def direction_curvature(
        direction: npt.NDArray[np.float64], free: npt.NDArray[np.bool_] | None = None
    ) -> float:
        with impulse_phase(parallel, "DC reduced-face scaled direction"):
            np.divide(direction, scales, out=row_values)
            if not np.isfinite(row_values).all():
                raise FloatingPointError("nonfinite reduced-face direction")
        assemble(row_values)
        value = nodal_curvature()
        if free is not None:
            with impulse_phase(parallel, "DC reduced-face raw Hessian product"):
                operator.row_product(mass_action, hproduct)
                np.divide(hproduct, scales, out=hproduct)
                hproduct[~free] = 0.0
                if not np.isfinite(hproduct).all():
                    raise FloatingPointError("nonfinite reduced-face Hessian product")
        return value

    def inner_done(residual: npt.NDArray[np.float64], free: npt.NDArray[np.bool_]) -> bool:
        # This is an inner effort criterion, not a substitute KKT
        # certificate. Raw free-row residual and its diagonal step use the
        # existing ap/al.
        with impulse_phase(
            parallel, "DC reduced-face existing row residual scales", max_count=1
        ) as verdict:
            raw = scales * residual
            step = np.abs(raw / packed[3])
            if not np.isfinite(raw).all() or not np.isfinite(step).all():
                raise FloatingPointError("nonfinite reduced-face inner residual")
            verdict[0] = float(np.any(free & ((np.abs(raw) > atol_phi) | (step > atol_lam))))
        return not bool(verdict[0])

    def reduced_direction(
        free: npt.NDArray[np.bool_], free_gradient: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        with impulse_phase(parallel, "DC truncated-face global free dimension"):
            local_count = int(np.count_nonzero(free))
        remaining = int(
            total(local_count)
        )  # Hessian products and zero-bound pivots share this budget.
        with impulse_phase(parallel, "DC truncated-face CG initialization"):
            working = free.copy()
            accumulated = np.zeros_like(z)
            residual = -free_gradient
            search = residual.copy()
        if remaining == 0 or inner_done(residual, working):
            return accumulated
        rho = row_dot(residual, residual)
        while remaining > 0 and rho > 0.0:
            with impulse_phase(parallel, "DC truncated-face first feasible bound"):
                position = z + accumulated
                if not np.isfinite(position).all() or np.any(position < 0.0):
                    raise FloatingPointError("infeasible truncated-face private iterate")
                negative = search < 0.0
                ratios = np.full(len(z), np.inf)
                ratios[negative] = position[negative] / (-search[negative])
                if np.isnan(ratios).any() or np.any(ratios < 0.0):
                    raise FloatingPointError("invalid truncated-face blocking ratio")
                bound = float(ratios.min(initial=np.inf))
            bound = float(parallel.minimum(bound) if parallel is not None else bound)
            if bound == 0.0:
                # A blocked coordinate must change the private face, not
                # send a zero Newton step back to GP. No row is removed
                # from KKT.
                with impulse_phase(parallel, "DC truncated-face zero-bound pivot"):
                    blockers = negative & (ratios == 0.0)
                    changed_local = bool(np.any(working & blockers))
                    working[blockers] = False
                    accumulated[blockers] = -z[blockers]
                if not agreed(changed_local):
                    return accumulated
                remaining -= 1
                if remaining <= 0:
                    return accumulated
                with impulse_phase(parallel, "DC truncated-face restart custody"):
                    nonzero_local = bool(np.any(accumulated != 0.0))
                restart = bool(agreed(nonzero_local))
                if restart:
                    # A true residual restart is charged as another HVP.
                    direction_curvature(accumulated, working)
                    remaining -= 1
                with impulse_phase(
                    parallel,
                    "DC truncated-face restarted residual"
                    if restart
                    else "DC truncated-face zero-origin residual",
                ):
                    if restart:
                        residual = -free_gradient - hproduct
                        residual[~working] = 0.0
                    else:
                        residual = -np.where(working, free_gradient, 0.0)
                    search = residual.copy()
                if inner_done(residual, working):
                    return accumulated
                rho = row_dot(residual, residual)
                continue

            value = direction_curvature(search, working)
            remaining -= 1
            # Exact zero or unrepresentably large unconstrained alpha still
            # permits a FINITE first-bound step, without a curvature
            # cutoff.
            alpha_cg = rho / value if value > 0.0 else math.inf
            alpha = min(alpha_cg, bound)
            if not math.isfinite(alpha) or alpha <= 0.0:
                return accumulated
            hit = bound <= alpha_cg
            with impulse_phase(parallel, "DC truncated-face feasible CG advance"):
                candidate = accumulated + alpha * search
                position = z + candidate
                clamp = position < 0.0
                if hit:
                    clamp |= negative & (ratios == bound)
                candidate[clamp] = -z[clamp]
                rounding_hit_local = bool(np.any(clamp))
                if not np.isfinite(candidate).all() or not np.isfinite(z + candidate).all():
                    raise FloatingPointError("nonfinite truncated-face CG iterate")
                accumulated = candidate
                if not hit:
                    residual -= alpha * hproduct
                    if not np.isfinite(residual).all():
                        raise FloatingPointError("nonfinite truncated-face CG residual")
            if hit or agreed(rounding_hit_local):
                return accumulated
            if inner_done(residual, working):
                return accumulated
            if remaining <= 0:
                return accumulated
            next_rho = row_dot(residual, residual)
            if next_rho <= 0.0:
                return accumulated
            with impulse_phase(parallel, "DC truncated-face private CG conjugacy"):
                search = residual + (next_rho / rho) * search
                search[~working] = 0.0
                if not np.isfinite(search).all():
                    raise FloatingPointError("nonfinite truncated-face CG conjugacy")
            rho = next_rho
        return accumulated

    def original_check() -> tuple[bool, tuple[bool, float, float, float]]:
        with impulse_phase(parallel, "DC reduced-face original KKT", max_count=1) as verdict:
            checked = (
                workspace.check(velocity, multipliers)
                if workspace is not None
                else kernels.impulse_check(packed, velocity, multipliers, atol_lam, atol_phi, rtol)
            )
            verdict[0] = float(not checked[0])
        return not bool(verdict[0]), checked

    def projected_line_search(direction: npt.NDArray[np.float64], alpha: float) -> float | None:
        """Return the accepted line reduction, or None if none is accepted.

        Trial arrays stay local; the decrease test updates the solver
        iterate. The caller still owns the original-row KKT check. A
        rounded zero reduction is an accepted outcome, distinct from None.
        """
        nonlocal z
        while True:
            with impulse_phase(parallel, "DC reduced-face projected line candidate"):
                unprojected_scaled = z + alpha * direction
                trial_scaled = np.maximum(0.0, unprojected_scaled)
                trial_multipliers = trial_scaled / scales
                np.subtract(trial_multipliers, multipliers, out=row_values)
                if (
                    not np.isfinite(unprojected_scaled).all()
                    or not np.isfinite(trial_scaled).all()
                    or not np.isfinite(trial_multipliers).all()
                    or np.any(trial_multipliers < 0.0)
                    or not np.isfinite(row_values).all()
                ):
                    raise FloatingPointError("nonfinite reduced-face candidate")
                changed_local = bool(np.any(row_values != 0.0))
            if not agreed(changed_local):
                return None
            linear = row_dot(raw_gradient, row_values)
            assemble(row_values)
            quadratic = nodal_curvature()
            if linear < 0.0 and 0.5 * quadratic <= -0.75 * linear:
                reduction = -linear - 0.5 * quadratic
                with impulse_phase(parallel, "DC reduced-face accepted original impulse"):
                    np.add(velocity, mass_action, out=velocity)
                    multipliers[:] = trial_multipliers
                    z = scales * multipliers
                    if not np.isfinite(velocity).all() or not np.isfinite(z).all():
                        raise FloatingPointError("nonfinite reduced-face update")
                return reduction
            next_alpha = alpha * 0.5
            # IEEE binary64 exponent/significand range bounds this search.
            # No guessed minimum line length or tunable evaluation cap.
            if not (0.0 < next_alpha < alpha):
                return None
            alpha = next_alpha

    refresh_gradient()
    mode, pg_best = "gp", 0.0
    while used < budget:
        # One new search direction is ONE major step. The original SOR
        # already consumed step1; its line evaluations do not consume
        # additional major directions. Non-descent attempts still count.
        used += 1
        with impulse_phase(parallel, "DC reduced-face working set"):
            free = (z > 0.0) | (gradient < 0.0)
            free_gradient = np.where(free, gradient, 0.0)
            if mode == "gp":
                direction = -free_gradient
        if mode == "newton":
            direction = reduced_direction(free, free_gradient)
        gd = row_dot(gradient, direction)
        if gd >= 0.0:
            if mode == "gp":
                return finish(False)
            mode, pg_best = "gp", 0.0
            continue
        if mode == "gp":
            value = direction_curvature(direction)
            # A zero-curvature projected-gradient seed is a finite unit
            # trial, not an assertion of infeasibility. Armijo/KKT still
            # decide it.
            alpha = -gd / value if value > 0.0 else 1.0
            if not math.isfinite(alpha) or alpha <= 0.0:
                return finish(False)
        else:
            # The accumulated reduced solve is the Newton-like direction;
            # project ONE full candidate, not every inner CG advance.
            alpha = 1.0

        reduction = projected_line_search(direction, alpha)
        if reduction is None:
            if mode == "gp":
                return finish(False)
            mode, pg_best = "gp", 0.0
            continue
        passed, last_check = original_check()
        if passed:
            return finish(True)
        refresh_gradient()
        with impulse_phase(parallel, "DC reduced-face refreshed working set"):
            new_free = (z > 0.0) | (gradient < 0.0)
            changed_local = not np.array_equal(free, new_free)
        changed = agreed(changed_local)
        if mode == "gp":
            pg_best = max(pg_best, reduction)
            if changed and reduction > 0.25 * pg_best:
                continue
            mode, pg_best = "newton", 0.0
        else:
            # Every reduced solve is followed by a fresh identification
            # phase; no conjugacy is carried across projection or a changed
            # face.
            mode, pg_best = "gp", 0.0
    return finish(False)
