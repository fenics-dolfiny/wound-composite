"""The consistency solve of the J2 return map with the Johnson-Cook law.

ONE SOLVER, TWO STRESS MODELS. The unknown is g, the equivalent plastic
strain increment of the step; the equation is

    f(g) = q(g) - sigma_y(ep + g, g / dt) = 0

where q(g) is the equivalent (von Mises) stress the elastic state carries
after a plastic strain g is removed along the flow direction, and sigma_y
is the rate-dependent Johnson-Cook yield of
imppy/constitutive/johnson_cook.py. The hypoelastic radial return has the
LINEAR model q(g) = q_trial - 3 mu g. The multiplicative path evaluates
q(g) through the exponential map in the principal axes of the trial elastic
tensor, where it is nonlinear. The solver takes q and dq/dg as callables so
that the rate-consistent initial guess, the safeguarded Newton, the line
search and the bracketed fail-closed fallback are written once.

THE CALLER'S CONTRACT. On every lane, f(0) > 0 (the trial is above the
static yield: the caller builds the plastic mask), q is non-increasing on
[0, gmax], and f(gmax) <= 0. With a continuous non-increasing q and
non-decreasing sigma_y, this brackets a root. Strict decrease of f gives
uniqueness. The reference-rate clamp supplies zero rate slope below its
reference rate. Finite-precision acceptance still requires the final
residual check; a lane that fails it is refused before state publication.

Newton iterations and line searches are lane-local. A lane that misses its
residual target uses a bracketed fallback before the final acceptance
check. Batch composition therefore does not determine another lane's
stopping state.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from imppy.constitutive.johnson_cook import (
    _jc_hardening,
    _jc_thermal_factor,
    jc_dsigma_vec,
    jc_sigma_vec,
)

_Points = npt.NDArray[np.float64]
_Parameter = float | _Points


def _jc_log_rate_scale(dt: npt.ArrayLike, epsdot0: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return log(dt*epsdot0) without overflow or subnormal rounding."""
    dt, epsdot0 = np.broadcast_arrays(np.asarray(dt, dtype=float), np.asarray(epsdot0, dtype=float))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        product = dt * epsdot0
    ordinary = np.isfinite(product) & (product >= np.finfo(float).tiny)
    out: _Points = np.empty_like(product)
    np.log(product, out=out, where=ordinary)
    if np.any(~ordinary):
        md, ed = np.frexp(dt[~ordinary])
        me, ee = np.frexp(epsdot0[~ordinary])
        out[~ordinary] = np.log(md * me) + (ed + ee) * np.log(2.0)
    return out


def jc_ln_rate(
    g: npt.ArrayLike, dt: npt.ArrayLike, epsdot0: npt.ArrayLike, out: _Points | None = None
) -> npt.NDArray[np.float64]:
    """Return ln(max(g / (dt*epsdot0), 1)), the Johnson-Cook rate argument.

    Zero where g <= 0, and zero below the reference rate: the configured
    strength law keeps its rate multiplier at one below epsdot0.
    Ordinary finite normal products retain the division/log operand order.
    Exceptional products or overflowing ratios use binary mantissas and
    exponents; every configured positive reference rate is honored.
    An optional writable float64 output must match the broadcast shape.
    Input views that overlap this buffer are read before it is cleared.
    """
    g, step, epsdot0 = np.broadcast_arrays(
        np.asarray(g, dtype=float), np.asarray(dt, dtype=float), np.asarray(epsdot0, dtype=float)
    )
    if out is None:
        out = np.zeros_like(g)
    else:
        if out.shape != g.shape or out.dtype != np.float64 or not out.flags.writeable:
            raise ValueError("rate output must be writable float64 with the broadcast shape")
        if np.may_share_memory(out, g):
            g = g.copy()
        if np.may_share_memory(out, step):
            step = step.copy()
        if np.may_share_memory(out, epsdot0):
            epsdot0 = epsdot0.copy()
        out[...] = 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        product = step * epsdot0
        ordinary = np.isfinite(product) & (product >= np.finfo(float).tiny)
        np.divide(g, product, out=out, where=(g > 0.0) & ordinary)
    exceptional = (g > 0.0) & (~ordinary | ~np.isfinite(out))
    np.maximum(out, 1.0, out=out)
    np.log(out, out=out)
    if np.any(exceptional):
        mg, eg = np.frexp(g[exceptional])
        md, ed = np.frexp(step[exceptional])
        me, ee = np.frexp(epsdot0[exceptional])
        out[exceptional] = np.maximum(np.log(mg / (md * me)) + (eg - ed - ee) * np.log(2.0), 0.0)
    return out


def jc_rate_tangent(
    strength: npt.NDArray[np.float64],
    C: _Parameter,
    g: npt.NDArray[np.float64],
    active: npt.NDArray[np.bool_],
    thermal: float | npt.NDArray[np.float64] = 1.0,
) -> npt.NDArray[np.float64]:
    """strength*(C/g)*thermal on the active branch, with no strain floor.

    Scale only exceptional intermediate products/quotients. An actually
    unrepresentable tangent may be infinite and uses the solver's fallback.
    """
    strength, sensitivity, g, active, thermal = np.broadcast_arrays(strength, C, g, active, thermal)
    live = active & (g > 0.0) & (strength != 0.0) & (sensitivity != 0.0) & (thermal != 0.0)
    rate = np.zeros_like(g, dtype=float)
    first = np.zeros_like(rate)
    out = np.zeros_like(rate)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        np.divide(sensitivity, g, out=rate, where=live)
        np.multiply(strength, rate, out=first, where=live)
        np.multiply(first, thermal, out=out, where=live)
    tiny = np.finfo(float).tiny
    exceptional = live & (
        (rate < tiny)
        | ~np.isfinite(rate)
        | (first < tiny)
        | ~np.isfinite(first)
        | (out < tiny)
        | ~np.isfinite(out)
    )
    if np.any(exceptional):
        ms, es = np.frexp(strength[exceptional])
        mc, ec = np.frexp(sensitivity[exceptional])
        mg, eg = np.frexp(g[exceptional])
        mt, et = np.frexp(thermal[exceptional])
        with np.errstate(over="ignore", under="ignore"):
            out[exceptional] = np.ldexp(((ms * mc) / mg) * mt, es + ec - eg + et)
    return out


def solve_j2_consistency(
    *,
    q_fn: Callable[[_Points], _Points],
    dq_fn: Callable[[_Points], _Points],
    q0: npt.NDArray[np.float64],
    k0: npt.NDArray[np.float64],
    gmax: npt.NDArray[np.float64],
    ep: npt.NDArray[np.float64],
    y0: npt.NDArray[np.float64],
    dt: _Parameter,
    A: npt.NDArray[np.float64],
    B: npt.NDArray[np.float64],
    n: npt.NDArray[np.float64],
    C: _Parameter,
    m: _Parameter,
    cap: _Parameter,
    epsdot0: _Parameter | None,
    use_rate: bool,
    g_offset: npt.NDArray[np.float64] | None = None,
    subset_q_fn: Callable[[_Points, npt.NDArray[np.intp]], _Points] | None = None,
    theta_star: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Return g solving q(g) = sigma_y(ep + g, (g + g_offset)/dt) or raise.

    The Newton tangent differentiates the evaluated residual. The rate
    slope is C/G on the active rate branch and zero below the reference
    rate; hardening is evaluated down to zero accumulated plastic strain.

    Every lane has its own initial guess, line search and convergence mask.
    The Newton residual target is 1e-10 of the stress scale; the final
    acceptance check uses 1e-6. Unresolved lanes use bracketed bisection
    and are refused if the final check still fails. A stopping decision
    never depends on another lane's residual.

    Bisection stops at the 1e-10 residual target only when its relative
    bracket width is also at most 1e-10. This bounds plastic-increment
    uncertainty even for a nearly flat residual. Otherwise it continues to
    adjacent floats, retaining the final acceptance check.

    The bracket and every fallback residual must be finite. A lane that
    violates the final check is refused before state publication.
    g_offset adds plastic increments from earlier rays to the rate term;
    the caller also includes those increments in ep for hardening.

    q_fn(g), dq_fn(g)  the stress model and its derivative on the lanes
    subset_q_fn(g, indices) optional identical stress model on selected
                       lanes; permits compact fallback without changing
                       Newton or the full-batch final residual check
    q0                 q_fn(0), the trial equivalent stress
    k0                 -dq_fn(0), the initial effective modulus of the
                       guess
    gmax               the upper bracket, f(gmax) <= 0 by the caller's
                       contract
    ep, y0             equivalent plastic strain and the static yield there
    A, B, n, C, m, cap, epsdot0   Johnson-Cook parameters broadcast to q0
    use_rate           require epsdot0 and evaluate the rate term when
                       enabled. Otherwise ignore the reference rate.
    """
    # The residual is a difference of the current trial and softened yield
    # stresses. Raw A and fixed Pa floors do not measure that equation.
    stress_scale = np.maximum(q0, y0)
    if not np.all(np.isfinite(stress_scale) & (stress_scale > 0.0)):
        raise RuntimeError("J2 consistency solve requires a positive finite stress scale")
    if use_rate and epsdot0 is None:
        raise ValueError("J2 rate dependence requires a reference strain rate")
    reference_rate = epsdot0 if use_rate else None

    def selected_points(
        value: _Parameter, selection: npt.NDArray[np.bool_] | npt.NDArray[np.intp]
    ) -> _Points:
        """Select in the full point layout, including broadcast values."""
        values: _Points = np.broadcast_to(value, q0.shape)
        return values[selection]

    # Initial estimate: invert the virgin hardening law when its slope is
    # infinite (0<n<1), although the strength itself remains finite.
    # For a positive thermal factor, R>=1 and decreasing q, g_H bounds the
    # root while it lies below the hardening cap. Beyond the cap use gmax.
    # Log evaluation avoids overflowing the power before applying gmax.
    if theta_star is None:
        seed_thermal = np.ones_like(q0)
    else:
        seed_thermal = np.broadcast_to(_jc_thermal_factor(theta_star, m), q0.shape)
    # The static tangent includes the same frozen thermal factor as y0.
    with np.errstate(invalid="ignore"):
        H0 = jc_dsigma_vec(ep, B=B, n=n, cap=cap) * seed_thermal
    H0 = np.where(seed_thermal == 0.0, 0.0, H0)
    initial_slope = k0 + np.maximum(H0, 0.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        g: _Points = np.clip((q0 - y0) / initial_slope, 0.0, gmax)
    virgin = (
        (np.asarray(ep) == 0.0)
        & (np.asarray(B) > 0.0)
        & (np.asarray(n) < 1.0)
        & (seed_thermal > 0.0)
    )
    if np.any(virgin):
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            log_h = (
                np.log(q0[virgin] / seed_thermal[virgin] - selected_points(A, virgin))
                - np.log(selected_points(B, virgin))
            ) / selected_points(n, virgin)
            virgin_max = selected_points(gmax, virgin)
            log_max = np.log(virgin_max)
            log_seed = np.minimum(log_h, log_max)
            seed = np.exp(log_seed)
        g[virgin] = np.where(log_h > np.log(selected_points(cap, virgin)), virgin_max, seed)
    # Rate-only inverse upper bound, using the SAME thermal static yield as
    # the residual. C=0 or zero-strength lanes have no rate bound. Bounding
    # the exponent before exp avoids both overflow and an arbitrary log
    # cap.
    if reference_rate is not None:
        rate_lanes = (np.asarray(C) > 0.0) & (y0 > 0.0) & (seed_thermal > 0.0)
        if np.any(rate_lanes):
            offset = (
                np.zeros(np.count_nonzero(rate_lanes))
                if g_offset is None
                else selected_points(g_offset, rate_lanes)
            )
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                log_rate_bound = _jc_log_rate_scale(
                    selected_points(dt, rate_lanes), selected_points(reference_rate, rate_lanes)
                ) + (q0[rate_lanes] / y0[rate_lanes] - 1.0) / selected_points(C, rate_lanes)
                rate_bound = np.exp(
                    np.minimum(log_rate_bound, np.log(selected_points(gmax, rate_lanes) + offset))
                )
            g[rate_lanes] = np.minimum(g[rate_lanes], np.maximum(rate_bound - offset, 0.0))

    def total_increment(gv: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the rate term's increment, earlier rays included."""
        return gv if g_offset is None else gv + g_offset

    # Newton and backtracking freeze each lane on its residual alone.
    newton_tolerance = 1e-10
    final_tolerance = 1e-6
    log_rate_work = np.empty(q0.shape[0], dtype=float) if reference_rate is not None else None

    def yield_stress(gv: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if reference_rate is not None:
            jc_ln_rate(total_increment(gv), dt, reference_rate, out=log_rate_work)
        return jc_sigma_vec(
            ep + gv,
            log_rate_work,
            theta_star,
            A=A,
            B=B,
            n=n,
            C=C,
            m=m,
            cap=cap,
        )

    # Frozen theta* has zero derivative with respect to g. Reuse its
    # initial factor; the coupled thermal tangent is not part of this
    # staggered solve.
    thermal_factor = 1.0 if theta_star is None else seed_thermal
    unconverged = np.ones(q0.shape[0], dtype=bool)
    for _ in range(25):
        ep_new = ep + g
        current_yield = yield_stress(g)
        residual = q_fn(g) - current_yield
        relative_residual = np.abs(residual) / stress_scale
        # A converged lane freezes; a NaN residual stays unconverged.
        unconverged &= ~(relative_residual <= newton_tolerance)
        if not np.any(unconverged):
            break
        # Saturate hardening at this lane's supplied cap, so the Jacobian
        # is consistent with the saturated residual (jc_sigma_vec).
        positive_strain = np.maximum(ep_new, 0.0)
        hardening = _jc_hardening(positive_strain, A=A, B=B, n=n, cap=cap)
        hardening_slope = jc_dsigma_vec(ep_new, B=B, n=n, cap=cap)
        if log_rate_work is not None:
            rate_factor = 1.0 + C * log_rate_work
            rate_factor = np.maximum(rate_factor, 1.0)
            rate_increment = total_increment(g)
            rate_active = log_rate_work > 0.0
        else:
            rate_factor = 1.0
        # A thermally zero-strength lane has zero hardening, including at
        # virgin strain: avoid the indeterminate infinity*0 product.
        with np.errstate(invalid="ignore"):
            H_total = (hardening_slope * rate_factor * thermal_factor) + (
                jc_rate_tangent(hardening, C, rate_increment, rate_active, thermal_factor)
                if log_rate_work is not None
                else 0.0
            )
        H_total = np.where(np.asarray(thermal_factor) == 0.0, 0.0, H_total)
        residual_slope = dq_fn(g) - H_total
        valid_slope = np.isfinite(residual_slope) & (residual_slope != 0.0)
        correction = np.zeros_like(g)
        correction[valid_slope] = residual[valid_slope] / residual_slope[valid_slope]
        # Backtracking accepts each lane where its residual does not grow.
        previous_increment = g.copy()
        accepted = np.zeros(g.shape[0], dtype=bool)
        step_fraction = 1.0
        for _ in range(3):
            trial_increment = previous_increment - step_fraction * correction
            np.clip(trial_increment, 0.0, gmax, out=trial_increment)
            trial_residual = q_fn(trial_increment) - yield_stress(trial_increment)
            trial_relative_residual = np.abs(trial_residual) / stress_scale
            take = (
                unconverged
                & ~accepted
                & np.isfinite(trial_relative_residual)
                & (trial_relative_residual <= relative_residual)
            )
            g = np.where(take, trial_increment, g)
            accepted |= take
            step_fraction *= 0.5
        unaccepted = unconverged & ~accepted
        if np.any(unaccepted):
            # one bisection step towards a smaller residual, per lane
            clipped_increment = np.clip(previous_increment - correction, 0.0, gmax)
            mid_increment = 0.5 * (previous_increment + clipped_increment)
            mid_residual = q_fn(mid_increment) - yield_stress(mid_increment)
            mid_relative_residual = np.abs(mid_residual) / stress_scale
            take = (
                unaccepted
                & np.isfinite(mid_relative_residual)
                & (mid_relative_residual < relative_residual)
            )
            g = np.where(take, mid_increment, g)
            # otherwise the lane keeps its iterate; the fallback below will
            # bracket it

    # Recheck the Newton target, then resolve both stress residual and
    # strain bracket on unresolved lanes. The final acceptance remains
    # separate.
    def full_residual(increment: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        # Keep fresh rate storage and evaluate the yield before q_fn.
        # Newton uses its scratch rate buffer, including for the hardening
        # tangent.
        plastic_strain = ep + increment
        log_rate = (
            jc_ln_rate(total_increment(increment), dt, reference_rate)
            if reference_rate is not None
            else None
        )
        strength = jc_sigma_vec(
            plastic_strain, log_rate, theta_star, A=A, B=B, n=n, C=C, m=m, cap=cap
        )
        return q_fn(increment) - strength

    final_residual = full_residual(g)
    needs_bisection = ~np.isfinite(final_residual) | (
        np.abs(final_residual) / stress_scale > newton_tolerance
    )
    if np.any(needs_bisection):
        indices = np.where(needs_bisection)[0]
        lower = np.zeros(indices.size)
        upper = selected_points(gmax, indices)
        if subset_q_fn is None:
            # Preserve the opaque callable API. Scratch is private and
            # reused; the callable still sees all lanes, as it did before
            # compaction.
            full_trial = g.copy()

            def selected_residual(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
                full_trial[indices] = values
                return full_residual(full_trial)[indices]
        else:

            def select(value: _Parameter) -> _Parameter:
                return selected_points(value, indices) if np.ndim(value) else value

            selected_strain = selected_points(ep, indices)
            selected_offset = None if g_offset is None else select(g_offset)
            selected_dt = select(dt)
            selected_theta = None if theta_star is None else selected_points(theta_star, indices)
            selected_parameters = dict(
                A=select(A), B=select(B), n=select(n), C=select(C), m=select(m), cap=select(cap)
            )
            selected_reference_rate = None if reference_rate is None else select(reference_rate)

            def selected_residual(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
                total = values if selected_offset is None else values + selected_offset
                log_rate = (
                    jc_ln_rate(total, selected_dt, selected_reference_rate)
                    if selected_reference_rate is not None
                    else None
                )
                return subset_q_fn(values, indices) - jc_sigma_vec(
                    selected_strain + values, log_rate, selected_theta, **selected_parameters
                )

        lower_residual = selected_residual(lower)
        upper_residual = selected_residual(upper)
        valid_bracket = (
            np.isfinite(lower_residual)
            & (lower_residual > 0.0)
            & np.isfinite(upper_residual)
            & (upper_residual <= 0.0)
        )
        active = valid_bracket.copy()
        selected_scale = stress_scale[indices]
        for _ in range(2000):
            midpoint = 0.5 * (lower + upper)
            active &= (midpoint != lower) & (midpoint != upper)
            if not np.any(active):
                break
            midpoint_residual = selected_residual(midpoint)
            valid_bracket &= ~active | np.isfinite(midpoint_residual)
            # Scale by the current upper endpoint, not the initial bracket:
            # even a tiny positive root needs relative strain resolution.
            relative_width = np.ones_like(upper)
            np.divide(upper - lower, upper, out=relative_width, where=active)
            converged = (
                active
                & valid_bracket
                & (np.abs(midpoint_residual) / selected_scale <= newton_tolerance)
                & (relative_width <= newton_tolerance)
            )
            above_yield = active & (midpoint_residual > 0.0)
            lower = np.where(converged | above_yield, midpoint, lower)
            upper = np.where(converged | (active & ~above_yield), midpoint, upper)
            active &= valid_bracket & ~converged
        g[indices] = np.where(valid_bracket, 0.5 * (lower + upper), g[indices])
        checked_residual = full_residual(g)
        failed_count = int(
            np.count_nonzero(
                ~np.isfinite(checked_residual)
                | (np.abs(checked_residual) / stress_scale > final_tolerance)
            )
        )
        if failed_count > 0:
            raise RuntimeError(
                f"J2 consistency solve failed on {failed_count} lane(s) after bisection. "
                "The final residual is nonfinite or exceeds tolerance. "
                f"max |f|/sref={float(np.max(np.abs(checked_residual) / stress_scale)):.3e}"
            )
    return g
