"""Johnson-Cook flow stress, its hardening slope and material-card limits.

The array law is
    sigma_y = (A + B*min(eps_p, cap)**n)
              * (1 + C*ln(max(eps_dot/eps_dot0, 1))) * (1 - theta_star**m).
Array kernels take per-point parameters for meshes containing multiple
material cards.

The stress and work kernels accept `theta_star_arr`; None selects the
athermal factor one. The frozen hardening slope has no temperature
argument; its caller applies the thermal multiplier. The per-lane `m == 0`
branch keeps a card declared athermal by construction athermal in a
mixed-body thermal run. Evaluating the literal factor 1-theta_star**0 would
instead give zero strength at every temperature, including the reference
temperature.

Cards: Lesuer (2000) FAA DOT/FAA/AR-00/25 for AL2024-T3; Borvik et al.
(1999) Int. J. Impact Eng. 22(9-10) for Weldox 460E.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class JcGpParams:
    """Johnson-Cook card values broadcast to every Gauss point.

    One value per GP rather than per body, because the two bodies carry
    different cards and a single mesh holds both: `np.where(mat_idx_gp
    == 0, plate_value, bullet_value)` at setup, then plain array arithmetic
    in the constitutive update with no per-point branching.

    STRENGTH IS NOT DAMAGE. A, B, n, C, m, epsdot0 and the two eqp limits
    exist on both hypo and hyper paths. D1..D5 exist only when
    limits.enable_damage is set and are None otherwise -- the same split
    the material cards make, and the reason they are one type rather than
    two is that the update reads both from the same place when damage is
    armed.
    """

    A: npt.NDArray[np.float64]  # yield strength [Pa]
    B: npt.NDArray[np.float64]  # hardening modulus [Pa]
    n: npt.NDArray[np.float64]  # hardening exponent
    C: npt.NDArray[np.float64]  # strain-rate sensitivity
    m: npt.NDArray[np.float64]  # thermal exponent; zero declares an athermal strength law
    epsdot0: npt.NDArray[np.float64]  # reference strain rate [1/s]
    eqp_cap: npt.NDArray[np.float64]  # hardening saturation cap
    eqp_calib: npt.NDArray[np.float64]  # calibration-validity limit; reported, not enforced
    D1: npt.NDArray[np.float64] | None = None  # the five damage parameters, None unless
    D2: npt.NDArray[np.float64] | None = None  # limits.enable_damage
    D3: npt.NDArray[np.float64] | None = None
    D4: npt.NDArray[np.float64] | None = None
    D5: npt.NDArray[np.float64] | None = None


# -------------------------------------------------------------------------
# Hardening saturation vs calibration validity
# -------------------------------------------------------------------------
# Two DIFFERENT limits on equivalent plastic strain, easily conflated:

# saturation cap        a NUMERICAL bound. eps_p is clamped to it inside
#                       the power law. Only an explicit finite card value
#                       saturates it; undeclared or null card values can
#                       leave the law unbounded.
# calibration validity  an EVIDENTIAL bound: the largest strain the card's
#                       fit was actually calibrated against. Beyond it the
#                       model still computes, but the answer is
#                       extrapolation.

# A finite saturation cap is admissible AS a calibration boundary only when
# the card documents that connection. If neither is declared the range is
# UNKNOWN, and infinity is used as a numerical sentinel;
# run_status.model_validity then reports the provenance ('undeclared' or
# 'card-unknown') and assesses no plastic-strain crossing for that card.


def eqp_cap_of(card: Mapping[str, Any], default_cap: float) -> tuple[float, str]:
    """Hardening saturation cap for one card, with its provenance.

    Returns (value, source) where source is 'card', 'card-unbounded' (the
    card explicitly declares null, i.e. no saturation) or 'global-default'.
    """
    if "eqp_hardening_cap" not in card:
        return float(default_cap), "global-default"
    c = card["eqp_hardening_cap"]
    if c is None:
        return float("inf"), "card-unbounded"
    v = float(c)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"eqp_hardening_cap must be finite and > 0, got {c!r}")
    return v, "card"


def eqp_calib_of(card: Mapping[str, Any], cap: float, cap_source: str) -> tuple[float, str]:
    """Return one card's declared calibration limit and provenance class.

    Returns (value, source) where source is 'card', 'card-unknown' (the
    card declares "unknown" -- its source states no fitted range; infinity
    as a no-crossing sentinel; model_validity reports the provenance),
    'saturation-cap' (inherited from a card-declared finite saturation cap)
    or 'undeclared' (infinity as a sentinel; model_validity reports the
    missing evidence). A declared eqp_calibration_max, number or "unknown",
    names its source (eqp_calibration_source): provenance is a flag, never
    a clip.
    """
    c = card.get("eqp_calibration_max")
    if c is not None:
        src = card.get("eqp_calibration_source")
        if not (isinstance(src, str) and src.strip()):
            raise ValueError("eqp_calibration_max is declared without its eqp_calibration_source")
    if c == "unknown":
        return float("inf"), "card-unknown"
    if c is not None:
        v = float(c)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"eqp_calibration_max must be finite and > 0, got {c!r}")
        return v, "card"
    if cap_source == "card" and math.isfinite(cap):
        v = float(cap)
        if v <= 0.0:
            raise ValueError(f"eqp_hardening_cap must be > 0 when finite, got {cap!r}")
        return v, "saturation-cap"
    return float("inf"), "undeclared"


def temperature_lanes(theta: npt.ArrayLike | None, count: int) -> npt.NDArray[np.float64] | None:
    """Validate frozen homologous temperatures without clipping defects."""
    if theta is None:
        return None
    value = np.asarray(theta, dtype=float)
    if value.shape != (count,):
        raise ValueError(f"theta_star must have shape ({count},)")
    if not np.all(np.isfinite(value) & (value >= 0.0) & (value <= 1.0)):
        raise ValueError("theta_star must be finite in [0, 1]")
    return value


# Vectorized Johnson-Cook helpers (NumPy, per-GP material parameters)
def _positive_power_product(x: float, exponent: float, *factors: float) -> float:
    """Exceptional positive product prod(factors)*x**exponent.

    The caller admits finite positive arguments. Keep coefficient mantissas
    and binary exponents separate until the complete product is rounded;
    neither an overflowing raw power nor a subnormal intermediate is
    needed. log2(x), rather than separate logarithms of its
    mantissa/exponent, avoids cancellation near x=1. Ordinary lanes never
    call this reconstruction.
    """
    mantissa, shift = 0.5, 1
    for factor in factors:
        value, power = math.frexp(float(factor))
        mantissa *= value
        mantissa, renormalize = math.frexp(mantissa)
        shift += power + renormalize
    power = exponent * math.log2(x)  # type: ignore[assignment]
    total = power + shift
    if total > 1025.0:
        return math.inf
    if total < -1076.0:
        return 0.0
    integral = math.floor(power)
    try:
        return math.ldexp(mantissa * math.exp2(power - integral), shift + integral)
    except OverflowError:
        return math.inf


def _jc_hardening(
    ep_arr: npt.NDArray[np.float64],
    *,
    A: float | npt.NDArray[np.float64],
    B: float | npt.NDArray[np.float64],
    n: float | npt.NDArray[np.float64],
    cap: float | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return strength A+B*min(max(ep,0),cap)**n, with range recovery."""
    # Saturate hardening at the per-material hardening cap.
    # The declared power law has sigma_y(0)=A for n>0. A positive strain
    # floor changes the material's initial yield, particularly for small n.
    ep_eff = np.minimum(np.maximum(ep_arr, 0.0), cap)
    ep_eff, B, n = np.broadcast_arrays(ep_eff, B, n)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        power = np.ones_like(ep_eff)
        # A finite zero-hardening lane needs no power; invalid history
        # still propagates its original NaN/Inf arithmetic as evidence.
        np.power(
            ep_eff,
            n,
            out=power,
            where=(B != 0.0) | ~np.isfinite(ep_eff) | ~np.isfinite(n) | (n <= 0.0),
        )
        hardening: npt.NDArray[np.float64] = B * power
        tiny = np.finfo(float).tiny
        exceptional = (
            np.isfinite(ep_eff)
            & (ep_eff > 0.0)
            & np.isfinite(B)
            & (B > 0.0)
            & np.isfinite(n)
            & (n > 0.0)
            & ((power < tiny) | ~np.isfinite(power) | (hardening < tiny) | ~np.isfinite(hardening))
        )
    if np.any(exceptional):
        hardening = np.asarray(hardening).copy()
        hardening[exceptional] = [
            _positive_power_product(float(x), float(p), float(b))
            for x, p, b in zip(ep_eff[exceptional], n[exceptional], B[exceptional])
        ]
    return A + hardening


def _jc_thermal_factor(
    theta_star_arr: npt.NDArray[np.float64] | None, m: float | npt.NDArray[np.float64]
) -> float | npt.NDArray[np.float64]:
    """Return the frozen thermal complement with ordinary power arithmetic.

    For power>=1/2 its rounding error is amplified by power/(1-power)>=1
    in the complement, up to a false zero. Reconstruct that cancellation
    regime; absent temperature and m=0 remain athermal.
    """
    if theta_star_arr is None:
        return 1.0
    tc, exponent = np.broadcast_arrays(np.clip(theta_star_arr, 0.0, 1.0), m)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        power = np.power(tc, exponent)
        factor = np.where(exponent == 0.0, 1.0, 1.0 - power)
    cancelled = (power >= 0.5) & np.isfinite(exponent) & (exponent > 0.0) & (tc > 0.0) & (tc < 1.0)
    if np.any(cancelled):
        factor = np.asarray(factor).copy()
        with np.errstate(under="ignore"):
            factor[cancelled] = -np.expm1(exponent[cancelled] * np.log(tc[cancelled]))
    return factor


def jc_sigma_vec(
    ep_arr: npt.NDArray[np.float64],
    ln_eps_arr: npt.NDArray[np.float64] | None = None,
    theta_star_arr: npt.NDArray[np.float64] | None = None,
    *,
    A: float | npt.NDArray[np.float64],
    B: float | npt.NDArray[np.float64],
    n: float | npt.NDArray[np.float64],
    C: float | npt.NDArray[np.float64],
    m: float | npt.NDArray[np.float64],
    cap: float | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Evaluate JC yield stress using per-GP arrays."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        static_strength = _jc_hardening(ep_arr, A=A, B=B, n=n, cap=cap)
    if ln_eps_arr is None:
        rate_factor: float | npt.NDArray[np.float64] = 1.0
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            rate_factor = 1.0 + C * ln_eps_arr
        # Johnson-Cook reference-rate clamp:
        # R = 1 below the reference rate — never a softening/zero-strength
        # branch.
        rate_factor = np.maximum(rate_factor, 1.0)
    thermal_factor = _jc_thermal_factor(theta_star_arr, m)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = static_strength * rate_factor * thermal_factor
        tiny = np.finfo(float).tiny
        lost_thermal = _jc_thermal_underflow(theta_star_arr, m, thermal_factor)
        exceptional = (
            ~np.isfinite(result)
            | ~np.isfinite(static_strength)
            | ~np.isfinite(rate_factor)
            | (
                (static_strength < tiny)
                & ((np.asarray(A) > 0.0) | ((np.asarray(B) > 0.0) & (np.asarray(ep_arr) > 0.0)))
            )
            | ((np.abs(result) < tiny) & (static_strength > 0.0))
            | lost_thermal
        )
    if np.any(exceptional):
        arrays = np.broadcast_arrays(
            ep_arr,
            A,
            B,
            n,
            C,
            cap,
            0.0 if ln_eps_arr is None else ln_eps_arr,
            0.0 if theta_star_arr is None else theta_star_arr,
            m,
            thermal_factor,
        )
        has_temperature = theta_star_arr is not None
        valid = _jc_compound_valid(*arrays, has_theta=has_temperature)
        exceptional &= valid
        if np.any(exceptional):
            result = np.asarray(result).copy()
            result[exceptional] = [
                _jc_strength_scaled(*row, has_theta=has_temperature)
                for row in zip(*(a[exceptional] for a in arrays))
            ]
    return result


def _work_product(*factors: float) -> tuple[float, int]:
    """Return a positive mantissa/exponent product, not yet rounded."""
    value, exponent = 0.5, 1
    for factor in factors:
        if factor == 0.0:
            return 0.0, 0
        mantissa, power = math.frexp(float(factor))
        value *= mantissa
        exponent += power
        value, power = math.frexp(value)
        exponent += power
    return value, exponent


def _work_add(a: tuple[float, int], b: tuple[float, int]) -> tuple[float, int]:
    if a[0] == 0.0:
        return b
    if b[0] == 0.0:
        return a
    if not math.isfinite(a[0]) or not math.isfinite(b[0]):
        return math.inf, 0
    if a[1] < b[1]:
        a, b = b, a
    # A term below this relative range cannot affect an ordinary binary64
    # sum. This is a floating range guard, not a material strain floor.
    difference = b[1] - a[1]
    small = (
        0.0
        if difference < np.finfo(float).minexp - np.finfo(float).nmant - 1
        else math.ldexp(b[0], difference)
    )
    value, power = math.frexp(a[0] + small)
    return value, a[1] + power


def _jc_thermal_underflow(
    theta: npt.NDArray[np.float64] | None,
    m: float | npt.NDArray[np.float64],
    thermal: float | npt.NDArray[np.float64],
) -> np.bool_ | npt.NDArray[np.bool_]:
    if theta is None:
        return np.bool_(False)
    theta, m, thermal = np.broadcast_arrays(theta, m, thermal)
    return (  # type: ignore[no-any-return]
        np.isfinite(theta)
        & (theta > 0.0)
        & (theta < 1.0)
        & np.isfinite(m)
        & (m > 0.0)
        & (thermal < np.finfo(float).tiny)
    )


def _jc_compound_valid(
    ep: float | npt.NDArray[np.float64],
    A: float | npt.NDArray[np.float64],
    B: float | npt.NDArray[np.float64],
    n: float | npt.NDArray[np.float64],
    C: float | npt.NDArray[np.float64],
    cap: float | npt.NDArray[np.float64],
    ln_rate: float | npt.NDArray[np.float64],
    theta: float | npt.NDArray[np.float64],
    m: float | npt.NDArray[np.float64],
    thermal: float | npt.NDArray[np.float64],
    *,
    has_theta: bool,
) -> np.bool_ | npt.NDArray[np.bool_]:
    valid: np.bool_ | npt.NDArray[np.bool_] = (
        np.isfinite(ep)
        & (ep >= 0.0)
        & np.isfinite(A)
        & (A >= 0.0)
        & np.isfinite(B)
        & (B >= 0.0)
        & np.isfinite(n)
        & (n > 0.0)
        & np.isfinite(C)
        & (C >= 0.0)
        & (cap > 0.0)
        & ~np.isnan(cap)
        & np.isfinite(ln_rate)
        & np.isfinite(thermal)
        & (thermal >= 0.0)
        & (thermal <= 1.0)
    )
    if has_theta:
        valid &= np.isfinite(theta) & (theta >= 0.0) & (theta <= 1.0) & np.isfinite(m) & (m >= 0.0)
    return valid


def _jc_thermal_scale(
    thermal: float, theta: float, m: float, *, has_theta: bool
) -> tuple[float, int]:
    # If 0<T<tiny (including rounded zero), z=m*|log(theta)| is tiny.
    # (1-exp(-z))/z=1+O(z); the correction is far below binary64 epsilon.
    if has_theta and 0.0 < theta < 1.0 and m > 0.0 and thermal < np.finfo(float).tiny:
        return _work_product(m, -math.log(theta))
    return _work_product(thermal)


def _jc_common_scale(
    C: float, ln_rate: float, thermal_scale: tuple[float, int]
) -> tuple[float, int]:
    rate = (
        _work_add(_work_product(C, ln_rate), _work_product(1.0))
        if C > 0.0 and ln_rate > 0.0
        else _work_product(1.0)
    )
    common = _work_product(rate[0], thermal_scale[0])
    return common[0], common[1] + rate[1] + thermal_scale[1]


def _jc_strength_scaled(
    ep: float,
    A: float,
    B: float,
    n: float,
    C: float,
    cap: float,
    ln_rate: float,
    theta: float,
    m: float,
    thermal: float,
    *,
    has_theta: bool,
) -> float:
    common_scale = _jc_common_scale(
        C, ln_rate, _jc_thermal_scale(thermal, theta, m, has_theta=has_theta)
    )
    if common_scale[0] == 0.0:
        return 0.0
    total = _work_product(A, common_scale[0])
    total = total[0], total[1] + common_scale[1]
    capped_strain = min(ep, cap)
    if B > 0.0 and capped_strain > 0.0:
        hardening_scale = _work_product(B, common_scale[0])
        hardening_scale = hardening_scale[0], hardening_scale[1] + common_scale[1]
        try:
            power = math.pow(capped_strain, n)
        except OverflowError:
            power = math.inf
        if math.isfinite(power) and power >= np.finfo(float).tiny:
            hardening = _work_product(hardening_scale[0], power)
            hardening = hardening[0], hardening[1] + hardening_scale[1]
        else:
            hardening = _work_log_product(n * math.log(capped_strain), hardening_scale)
        total = _work_add(total, hardening)
    try:
        return math.ldexp(*total)
    except OverflowError:
        return math.inf


def _work_log_integral(ep: float, length: float, n: float) -> float:
    if not length:
        return -math.inf
    p = n + 1.0
    if not ep:
        return p * math.log(length) - math.log(p)
    # NumPy scalars would raise on the extreme ratios handled below.
    ep, length = float(ep), float(length)
    ratio = length / ep
    delta = (
        math.log1p(ratio)
        if math.isfinite(ratio)
        else math.log(length) - math.log(ep) + math.log1p(ep / length)
    )
    z = p * delta
    if z <= 0.5:
        quotient = math.expm1(z) / z if z else 1.0
        correction = delta / ratio if ratio else 1.0
        return math.log(length) + n * math.log(ep) + math.log(quotient) + math.log(correction)
    end_log = math.log(max(ep, length)) + math.log1p(min(ep, length) / max(ep, length))
    return p * end_log + math.log(-math.expm1(-z)) - math.log(p)


def _work_log_product(log_value: float, prefactor: tuple[float, int]) -> tuple[float, int]:
    if prefactor[0] == 0.0:
        return prefactor
    combined = log_value + math.log(prefactor[0])
    # Only reject range AFTER the complete coefficient/rate/thermal
    # factors.
    log2 = math.log(2.0)
    full = combined + prefactor[1] * log2
    if full > math.log(np.finfo(float).max) + log2:
        return math.inf, 0
    if full < (np.finfo(float).minexp - 2 * np.finfo(float).nmant - 4) * log2:
        return 0.0, 0
    exponent = math.floor(combined / log2)
    mantissa, power = math.frexp(math.exp(combined - exponent * log2))
    return mantissa, prefactor[1] + exponent + power


def _work_scaled(
    ep: float,
    dep: float,
    A: float,
    B: float,
    n: float,
    C: float,
    cap: float,
    ln_rate: float,
    thermal: float,
    thermal_scale: tuple[float, int] | None = None,
) -> float:
    if not dep:
        return 0.0
    common_scale = _jc_common_scale(
        C, ln_rate, _work_product(thermal) if thermal_scale is None else thermal_scale
    )
    if common_scale[0] == 0.0:
        return 0.0
    total = _work_product(A, dep, common_scale[0])
    total = total[0], total[1] + common_scale[1]
    if B > 0.0:
        hardening_scale = _work_product(B, common_scale[0])
        hardening_scale = hardening_scale[0], hardening_scale[1] + common_scale[1]
        growing_length = min(dep, max(cap - ep, 0.0))
        saturated_length = dep - growing_length
        if growing_length:
            total = _work_add(
                total, _work_log_product(_work_log_integral(ep, growing_length, n), hardening_scale)
            )
        if saturated_length:
            total = _work_add(
                total,
                _work_log_product(math.log(saturated_length) + n * math.log(cap), hardening_scale),
            )
    if not math.isfinite(total[0]):
        return total[0]
    try:
        return math.ldexp(*total)
    except OverflowError:
        return math.inf


def jc_plastic_work_vec(
    ep_old_arr: npt.NDArray[np.float64],
    dep_arr: npt.NDArray[np.float64],
    ln_eps_arr: npt.NDArray[np.float64] | None = None,
    theta_star_arr: npt.NDArray[np.float64] | None = None,
    *,
    A: float | npt.NDArray[np.float64],
    B: float | npt.NDArray[np.float64],
    n: float | npt.NDArray[np.float64],
    C: float | npt.NDArray[np.float64],
    m: float | npt.NDArray[np.float64],
    cap: float | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Analytic Johnson-Cook plastic work per current volume [J/m^3].

    The rate and temperature factors are held constant over the increment,
    matching the return-map convention. The hardening integral is analytic
    and is split at the material's hardening cap, so elastic-to-plastic
    onset and cap crossings do not use an endpoint rectangle or an
    approximate midpoint rule. This is effective, undamaged work: the
    caller applies the volume ratio, accepted degradation, activity and
    reference quadrature weights when booking mechanical work.
    """
    old_strain = np.maximum(np.asarray(ep_old_arr, dtype=float), 0.0)
    increment = np.maximum(np.asarray(dep_arr, dtype=float), 0.0)
    # The integral utility also supports integrable powers -1<n<=0;
    # production J2Material/configuration require n>0 and B>=0.
    if np.any(np.asarray(n) <= -1.0) or np.any(np.asarray(cap) <= 0.0):
        raise ValueError("JC work integral requires n > -1 and cap > 0")

    # Split the increment at saturation; adding it to old_strain can round
    # back to old_strain and lose a nonzero interval.
    growing_length = np.minimum(increment, np.maximum(cap - old_strain, 0.0))
    integral_power = n + 1.0
    # Integral = length * x**n * expm1(p*log1p(r))/(p*r), p=n+1,
    # r=length/x. No subtraction of nearly equal powers; the quotient's
    # limit at r=0 is one. Mask empty intervals before powers, including
    # uncapped lanes.
    positive_base = np.where((growing_length > 0.0) & (old_strain > 0.0), old_strain, 1.0)
    # Powers and strain ratios can leave binary64 range before the
    # coefficient, rate and temperature factors bring the work back into
    # range. Let the scaled calculation below handle those points even
    # when the caller uses strict NumPy error handling.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        relative_length = growing_length / positive_base
        denominator = integral_power * relative_length
        log_power_ratio = integral_power * np.log1p(relative_length)
        quotient = np.expm1(log_power_ratio) / np.where(denominator > 0.0, denominator, 1.0)
        quotient = np.where(denominator > 0.0, quotient, 1.0)
        growing_integral = growing_length * np.power(positive_base, n) * quotient
        # Widely separated powers give well-conditioned subtraction
        # (condition number < coth(0.25)) and avoid amplifying roundoff
        # in the logarithm through a large exponential.
        growing_integral = np.where(
            log_power_ratio > 0.5,
            (
                np.power(positive_base + growing_length, integral_power)
                - np.power(positive_base, integral_power)
            )
            / integral_power,
            growing_integral,
        )
        # At zero strain, integrate length**(n+1)/(n+1) directly.
        origin_base = np.where(growing_length > 0.0, growing_length, 1.0)
        growing_integral = np.where(
            old_strain == 0.0,
            growing_length * np.power(origin_base, n) / integral_power,
            growing_integral,
        )
        saturated_length = increment - growing_length
        # Use a finite base on empty intervals so an infinite cap
        # contributes zero work without evaluating 0 * inf**n.
        saturated_integral = np.where(
            saturated_length > 0.0,
            saturated_length * np.power(np.where(saturated_length > 0.0, cap, 1.0), n),
            0.0,
        )
        hardening_integral = growing_integral + saturated_integral

        if ln_eps_arr is None:
            rate_factor: float | npt.NDArray[np.float64] = 1.0
        else:
            rate_factor = np.maximum(1.0 + C * ln_eps_arr, 1.0)
        thermal_factor = _jc_thermal_factor(theta_star_arr, m)
        lost_thermal = _jc_thermal_underflow(theta_star_arr, m, thermal_factor)
        yield_work = A * increment
        hardening_work = B * hardening_integral
        result = (yield_work + hardening_work) * rate_factor * thermal_factor
        empty = (
            (increment == 0.0)
            | ((np.asarray(thermal_factor) == 0.0) & ~lost_thermal)
            | ((np.asarray(A) == 0.0) & (np.asarray(B) == 0.0))
        )
        result = np.where(empty, 0.0, result)
        tiny = np.finfo(float).tiny
        exceptional = ~empty & (
            (~np.isfinite(result))
            | (np.abs(result) < tiny)
            | lost_thermal
            | ((np.asarray(A) > 0.0) & ((yield_work < tiny) | ~np.isfinite(yield_work)))
            | (
                (np.asarray(B) > 0.0)
                & (
                    ((hardening_integral < tiny) | ~np.isfinite(hardening_integral))
                    | (hardening_work < tiny)
                    | ~np.isfinite(hardening_work)
                )
            )
        )
    # A range reconstruction is valid only for an actual strain interval.
    # Retain NaN evidence from invalid history/increments instead of
    # letting scalar logarithms raise for the entire otherwise independent
    # batch.
    exceptional &= ~np.isnan(old_strain) & ~np.isnan(increment)
    if np.any(exceptional):
        arrays = np.broadcast_arrays(
            old_strain,
            increment,
            A,
            B,
            n,
            C,
            cap,
            0.0 if ln_eps_arr is None else ln_eps_arr,
            thermal_factor,
            0.0 if theta_star_arr is None else theta_star_arr,
            m,
        )
        result = np.asarray(result).copy()
        has_temperature = theta_star_arr is not None

        def recovered(row: tuple[float, ...]) -> float:
            (
                strain,
                increment,
                A,
                B,
                n,
                C,
                cap,
                log_rate,
                thermal_factor,
                temperature,
                thermal_exponent,
            ) = row
            valid = _jc_compound_valid(
                strain,
                A,
                B,
                n,
                C,
                cap,
                log_rate,
                temperature,
                thermal_exponent,
                thermal_factor,
                has_theta=has_temperature,
            )
            thermal_scale = (
                _jc_thermal_scale(
                    thermal_factor, temperature, thermal_exponent, has_theta=has_temperature
                )
                if valid
                else None
            )
            return _work_scaled(
                strain, increment, A, B, n, C, cap, log_rate, thermal_factor, thermal_scale
            )

        result[exceptional] = [recovered(row) for row in zip(*(a[exceptional] for a in arrays))]
    return result


def jc_dsigma_vec(
    ep_arr: npt.NDArray[np.float64],
    *,
    B: float | npt.NDArray[np.float64],
    n: float | npt.NDArray[np.float64],
    cap: float | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Right derivative of the declared hardening law (n>0, B>=0).

    The virgin slope is infinite for B>0 and 0<n<1, B for n=1, and zero
    for n>1 or B=0. The solver handles that singular slope with a positive
    inverse-hardening seed, never by changing the constitutive law.
    """
    ep_arr = np.asarray(ep_arr)
    ep_eff = np.maximum(ep_arr, 0.0)
    x = np.minimum(ep_eff, cap)
    safe_x = np.where(x != 0.0, x, 1.0)
    safe_x, B, n, cap = np.broadcast_arrays(safe_x, B, n, cap)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        power = np.power(safe_x, n)
        quotient = power / safe_x
        coefficient = B * n
        dsig = coefficient * quotient
        tiny = np.finfo(float).tiny
        exceptional = (
            np.isfinite(x)
            & (x > 0.0)
            & (ep_eff < cap)
            & np.isfinite(B)
            & (B > 0.0)
            & np.isfinite(n)
            & (n > 0.0)
            & (
                (power < tiny)
                | ~np.isfinite(power)
                | (quotient < tiny)
                | ~np.isfinite(quotient)
                | (coefficient < tiny)
                | ~np.isfinite(coefficient)
                | (dsig < tiny)
                | ~np.isfinite(dsig)
            )
        )
    if np.any(exceptional):
        dsig = np.asarray(dsig).copy()
        arrays = np.broadcast_arrays(x, n, B)
        dsig[exceptional] = [
            _positive_power_product(float(v), float(p) - 1.0, float(b), float(p))
            for v, p, b in zip(*(a[exceptional] for a in arrays))
        ]
    virgin = np.where(
        np.asarray(B) == 0.0,
        0.0,
        np.where(np.asarray(n) < 1.0, np.inf, np.where(np.asarray(n) == 1.0, B, 0.0)),
    )
    dsig = np.where(x == 0.0, virgin, dsig)
    out = np.where(ep_eff >= cap, 0.0, dsig)
    return np.where((ep_arr < 0.0) | (np.asarray(B) == 0.0), 0.0, out)
