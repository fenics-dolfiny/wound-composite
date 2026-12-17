"""One damage domain for both constitutive paths: initiation to failure.

NumPy implementation independent of either constitutive path.

This module contains the material-point update and element-level helpers.
The modeling scope is summarized in docs/imppy/theory.md. The update
proceeds as:

    the caller's corrector  ->  the initiation index omega
    ->  the split of the increment that crosses one
    ->  the fracture-energy evolution of D  ->  the dissipation products
    ->  failure, element failure.

TWO STATE VARIABLES, TWO CONCEPTS, and nothing else is committed. omega is
the Johnson-Cook initiation index, omega_{n+1} = min(1, omega_n + dep
/ eps_f), with eps_f evaluated at the increment's effective triaxiality,
rate and temperature. While omega is below one no stiffness is degraded. D
is the stiffness degradation, alive only after omega = 1, evolving under
the fracture-energy law

    D_{n+1} = 1 - (1 - D_n) exp(-dA),   dA = (h_e / G_f) * w_post,

w_post the effective plastic work of the POST-initiation part of the
increment per REFERENCE volume. A failed point is D = 1 and nothing more:
failure is derived from D (failed_points), never stored beside it.

WHAT G_f IS. Along continuous softening the exponential law gives
    h_e (1 - D) dw_post^0 = G_f dD.
Here dw_post^0 = J sigma_y d eps_p uses the effective Cauchy yield stress;
the J factor converts its work to reference volume. Integrating gives G_f
times the damage increment per reference crack area, or G_f for D from zero
to one. The finite-step mechanical account instead freezes the old damage,
as described in docs/imppy/theory.md. The elastic energy the degradation
releases, Y dD (the recoverable energy the point stops storing), is a
SEPARATE energy transfer quantity: it is never part of G_f and never a
second booking of it. The undamaged effective work is the driver of the
law and not an energy channel.

EFFECTIVE STRESS. The caller's return map runs on the undamaged material
and its Gauss-point fields hold the effective stress. This module only ever
multiplies by (1 - D); no division by (1 - D) exists anywhere, so D -> 1 is
finite.

MEASURE. Work and release densities use REFERENCE volume; p and q are
effective Cauchy stresses. The Johnson-Cook work integral is per current
volume, so the caller passes J and the conversion happens once where the
post-initiation work is formed.

THE THERMAL ARGUMENT. theta* is the homologous temperature of the lane, in
[0, 1], and it enters in TWO places, both of which must be the value the
CALLER'S CORRECTOR actually ran with: the failure strain's [1 + D5 theta*]
factor, and the thermal factor of the post-initiation work integral.
Passing a different theta* than the corrector used would price the
increment with a strength the material never had. None means an athermal
run, and then every thermal factor is exactly one -- the athermal path is
not a special case, it is theta* absent.

WHAT IS REJECTED AND WHAT IS FLAGGED. Static data and call contracts are
REJECTED with a ValueError: a non-finite or non-positive dt, a parameter
array of the wrong shape or with a non-finite, non-positive reference rate,
G_f or h_e, a malformed index set (not integer, out of range, repeated), an
input of the wrong shape, theta* outside [0, 1], a malformed block
partition, a negative or non-finite weight. Per-lane TRIAL evidence is
FLAGGED in `bad` with the first evidence in `reason`, and the lane's state
is not advanced: a committed state that violates an invariant or
contradicts itself, a non-finite or negative plastic increment, a
non-positive yield on a flowing lane, a non-finite pressure or an
inadmissible J, a non-positive or non-finite failure strain, a non-finite
post-initiation work. Nothing is floored to a plausible value. The caller
decides what an invalid ACTIVE lane means (an abort, as it does for the
multiplicative kernel's `bad`).

RECORDS, not services: BlockPartition (validated once at setup), Strength,
DamageParams (the card resolved to the lanes), DamageState (omega, D),
DamageResult (the trial state and the products of one increment). Inputs
are never mutated; the caller commits the trial state at the accepted step,
and only then.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.constitutive.element_means import weighted_block_mean
from imppy.constitutive.johnson_cook import jc_plastic_work_vec

if TYPE_CHECKING:
    from imppy.constitutive.johnson_cook import JcGpParams

D_COMPLETE = 0.99  # Scalar damage completion threshold used to stage deletion.
ETA_CLIP = 50.0  # bound on the triaxiality inside the exponential only
EXP_CLIP = 700.0  # bound on the exponent of exp
CONVENTIONS = ("johnson-cook-1985", "abaqus")
# The rate factor of the failure strain, the law the card's D4 was
# identified under, DECLARED by the card: a parameter cannot be separated
# from the law it was fitted with.
# johnson-cook-1985-clamped  1 + D4 ln(max(rate/epsdot0, 1)): the published
#                            logarithm CLAMPED at the reference rate -- no
#                            rate effect below it. A project convention,
#                            the same the strength law uses (its m1 clamp),
#                            NOT the published form: the raw logarithm
#                            changes the failure strain without bound as
#                            the rate falls, outside every calibration's
#                            range.
# johnson-cook-1985-raw      1 + D4 ln(rate/epsdot0), the published form
#                            untruncated; a lane it drives to a
#                            non-positive failure strain fails closed.
# borvik-2001-power          (1 + rate/epsdot0)^D4, Borvik's modified form,
#                            one at zero rate, no clamp needed.
RATE_LAWS = ("johnson-cook-1985-clamped", "johnson-cook-1985-raw", "borvik-2001-power")
RATE_LOG, RATE_RAW, RATE_POWER = 0, 1, 2


@dataclass(frozen=True, slots=True)
class BlockPartition:
    """Validated contiguous cell-to-point layout.

    Element e owns the point block [offsets[e], offsets[e+1]),
    counts[e] = offsets[e+1] - offsets[e] > 0, offsets[0] = 0,
    offsets[-1] = n_gp. block_partition checks and freezes the layout;
    block-based helpers reuse this record.
    """

    offsets: np.ndarray
    counts: np.ndarray
    n_el: int
    n_gp: int


@dataclass(frozen=True, slots=True)
class Strength:
    """Johnson-Cook strength constants the effective-work integral needs.

    The driver's JcGpParams carries the same attribute names and is passed
    as it is; this record exists for callers that have no driver.
    """

    A: npt.ArrayLike
    B: npt.ArrayLike
    n: npt.ArrayLike
    C: npt.ArrayLike
    m: npt.ArrayLike
    eqp_cap: npt.ArrayLike


@dataclass(frozen=True, slots=True)
class DamageParams:
    """Damage card resolved to the lanes: arrays of one length, or scalars.

    D1..D5 in the internal convention (normalize_d3), `epsdot0` the DAMAGE
    card's reference rate [1/s] (the strength law has its own), `g_f` the
    fracture energy [J/m^2], `h_e` the characteristic length [m] of the
    lane's element, `strength` the Johnson-Cook constants of the
    effective-work integral. With `deletion`, a trial reaching D_COMPLETE
    = 0.99 jumps to D = 1; without it D is capped at D_COMPLETE. This
    threshold acts on D, not on the run's accumulated plastic-work account.
    """

    D1: float | npt.NDArray[np.float64]
    D2: float | npt.NDArray[np.float64]
    D3: float | npt.NDArray[np.float64]
    D4: float | npt.NDArray[np.float64]
    D5: float | npt.NDArray[np.float64]
    epsdot0: float | npt.NDArray[np.float64]
    rate_law: int | np.integer | npt.NDArray[np.integer]  # scalar or per-point law code
    g_f: float | npt.NDArray[np.float64]
    h_e: float | npt.NDArray[np.float64]
    strength: Strength | JcGpParams
    deletion: bool


@dataclass(frozen=True, slots=True)
class ResolvedDamage:
    """Material parameters validated once as read-only (n,) point arrays.

    n and deletion are scalar metadata. resolve_params constructs this
    record so the point kernel need not revalidate static data on each
    step; it also accepts unresolved DamageParams for direct callers.
    """

    n: int
    D1: np.ndarray
    D2: np.ndarray
    D3: np.ndarray
    D4: np.ndarray
    D5: np.ndarray
    epsdot0: np.ndarray
    rate_law: np.ndarray
    g_f: np.ndarray
    h_e: np.ndarray
    A: np.ndarray
    B: np.ndarray
    n_hard: np.ndarray
    C: np.ndarray
    m: np.ndarray
    eqp_cap: np.ndarray
    deletion: bool


@dataclass(frozen=True, slots=True)
class DamageState:
    """The committed damage state: omega (initiation) and D (degradation).

    Failure is D = 1 (failed_points); the exponential accumulator is
    A = -ln(1 - D) wherever D < 1.
    """

    omega: np.ndarray
    D: np.ndarray


@dataclass(frozen=True, slots=True)
class DamageResult:
    """One increment's trial state and products, on every lane.

    The arrays are new; the inputs are not touched. `dD` is the whole
    increment of D, the terminal jump to one included; `truncated` is the
    fracture energy a lane failing this step did not dissipate, G_f
    (1 - D*) / h_e per REFERENCE volume, where D* is the trial value the
    jump started from.
    """

    omega: np.ndarray
    D: np.ndarray
    dD: np.ndarray
    truncated: np.ndarray
    bad: np.ndarray
    reason: str


def rate_law_code(name: str) -> int:
    """Return the kernel's code of a card's declared rate law."""
    if name not in RATE_LAWS:
        raise ValueError(f"jc_damage.rate_law must be one of {RATE_LAWS}, got {name!r}")
    return RATE_LAWS.index(name)


def normalize_d3(d3: float, convention: str) -> float:
    """Return the internal D3 from a card's value and DECLARED convention.

    Abaqus writes [d1 + d2 exp(-d3 eta)] with the opposite sign of the
    parameter; the convention is read from the declaration, never from the
    sign of the number.
    """
    if convention == "johnson-cook-1985":
        return float(d3)
    if convention == "abaqus":
        return -float(d3)
    raise ValueError(f"jc_damage.convention must be one of {CONVENTIONS}, got {convention!r}")


# -------------------------------------------------------------------------
# The Gauss-point block partition: validated ONCE at setup, carried as a
# record
# -------------------------------------------------------------------------


def block_partition(offsets: npt.ArrayLike, counts: npt.ArrayLike, n_gp: int) -> BlockPartition:
    """Validate a block partition once and freeze it."""
    off = np.asarray(offsets)
    cnt = np.asarray(counts)
    if not (np.issubdtype(off.dtype, np.integer) and np.issubdtype(cnt.dtype, np.integer)):
        raise ValueError("block partition: offsets and counts must be integer arrays")
    if off.ndim != 1 or cnt.ndim != 1 or off.size != cnt.size + 1 or cnt.size < 1:
        raise ValueError(
            f"block partition: offsets must have one entry more than counts, "
            f"got shapes {off.shape} and {cnt.shape}"
        )
    if isinstance(n_gp, (bool, np.bool_)) or not isinstance(n_gp, (int, np.integer)):
        raise ValueError(f"block partition: n_gp must be an integer, got {n_gp!r}")
    n_gp = int(n_gp)
    if not 0 <= n_gp <= np.iinfo(np.int64).max:
        raise ValueError("block partition: n_gp must fit a nonnegative int64")
    if off[0] != 0 or off[-1] != n_gp:
        raise ValueError(
            f"block partition: offsets must run from 0 to n_gp = {n_gp}, "
            f"got {int(off[0])}..{int(off[-1])}"
        )
    if np.any(cnt <= 0):
        raise ValueError(
            f"block partition: element {int(np.argmax(cnt <= 0))} has count "
            f"{int(cnt[np.argmax(cnt <= 0)])}"
        )
    # Check order before subtraction. An unsigned difference can wrap
    # to a positive count even when the interval runs backwards.
    if np.any(off[1:] <= off[:-1]):
        raise ValueError("block partition: offsets must be strictly increasing")
    mismatch = np.diff(off) != cnt
    if np.any(mismatch):
        e = int(np.argmax(mismatch))
        raise ValueError(
            f"block partition: element {e} has offsets {int(off[e])}..{int(off[e + 1])} "
            f"but count {int(cnt[e])}"
        )
    off = off.astype(np.int64, copy=True)
    cnt = cnt.astype(np.int64, copy=True)
    off.flags.writeable = False
    cnt.flags.writeable = False
    return BlockPartition(offsets=off, counts=cnt, n_el=int(cnt.size), n_gp=n_gp)


def _check_weights(
    weights: npt.ArrayLike, blocks: BlockPartition, what: str
) -> npt.NDArray[np.float64]:
    w = np.asarray(weights, dtype=float)
    if w.shape != (blocks.n_gp,):
        raise ValueError(f"{what}: weights must have shape ({blocks.n_gp},), got {w.shape}")
    if not (np.all(np.isfinite(w)) and np.all(w >= 0.0)):
        i = int(np.argmax(~(np.isfinite(w) & (w >= 0.0))))
        raise ValueError(f"{what}: point {i} has a negative or non-finite weight {w[i]!r}")
    return w


def block_mean(
    values: npt.ArrayLike, weights: npt.NDArray[np.float64], blocks: BlockPartition
) -> npt.NDArray[np.float64]:
    """sum_q w_q v_q / sum_q w_q over each block, repeated to its points.

    A neutral numpy reduction (np.add.reduceat, which adds the block's
    first entry LAST); the driver may route the same sum through its
    selected constitutive backend, whose order is its own contract.
    """
    v = np.asarray(values, dtype=float)
    w = _check_weights(weights, blocks, "block mean")
    if v.shape != (blocks.n_gp,):
        raise ValueError(f"block mean: values must have shape ({blocks.n_gp},), got {v.shape}")
    return weighted_block_mean(v, w, blocks.offsets, blocks.counts)


# -------------------------------------------------------------------------
# The records of the material-point kernel
# -------------------------------------------------------------------------


def _lane_array(
    v: npt.ArrayLike,
    n: int,
    what: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
    allow_inf: bool = False,
) -> npt.NDArray[np.float64]:
    a = np.asarray(v, dtype=float)
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,):
        raise ValueError(
            f"damage parameters: {what} must be a scalar or an array of shape ({n},), got {a.shape}"
        )
    ok = np.isfinite(a) | (allow_inf & np.isposinf(a))
    if positive:
        ok &= a > 0.0
    if nonnegative:
        ok &= a >= 0.0
    if not np.all(ok):
        i = int(np.argmax(~ok))
        how = "non-positive or " if positive else ("negative or " if nonnegative else "")
        raise ValueError(f"damage parameters: {what} is {how}non-finite on lane {i}: {a[i]!r}")
    return a


def resolve_params(params: DamageParams | ResolvedDamage, n: int) -> ResolvedDamage:
    """Validate DamageParams for n lanes and freeze the expanded arrays."""
    if isinstance(params, ResolvedDamage):
        if params.n != int(n):
            raise ValueError(f"damage parameters: resolved for {params.n} lanes, {n} requested")
        return params
    (D1, D2, D3, D4, D5, eps0, law, g_f, h_e), (sA, sB, sn, sC, sm, scap) = validate_params(
        params, n
    )

    def freeze(values: np.ndarray) -> np.ndarray:
        frozen = np.array(values, order="C", copy=True)
        frozen.flags.writeable = False
        return frozen

    return ResolvedDamage(
        n=int(n),
        D1=freeze(D1),
        D2=freeze(D2),
        D3=freeze(D3),
        D4=freeze(D4),
        D5=freeze(D5),
        epsdot0=freeze(eps0),
        rate_law=freeze(law),
        g_f=freeze(g_f),
        h_e=freeze(h_e),
        A=freeze(sA),
        B=freeze(sB),
        n_hard=freeze(sn),
        C=freeze(sC),
        m=freeze(sm),
        eqp_cap=freeze(scap),
        deletion=bool(params.deletion),
    )


def validate_params(
    params: DamageParams, n: int
) -> tuple[tuple[npt.NDArray[Any], ...], tuple[npt.NDArray[np.float64], ...]]:
    """Check every DamageParams field and its strength record for n lanes.

    This module does not rely on another configuration layer for any of it.
    Returns the arrays expanded to (n,), as a tuple in field order, for the
    kernel's use.
    """
    if not isinstance(params.deletion, (bool, np.bool_)):
        raise ValueError(f"damage parameters: deletion must be a bool, got {params.deletion!r}")
    out = [_lane_array(getattr(params, k), n, k) for k in ("D1", "D2", "D3", "D4", "D5")]
    out.append(_lane_array(params.epsdot0, n, "epsdot0", positive=True))
    rl = params.rate_law
    if isinstance(rl, (bool, np.bool_)) or isinstance(rl, float):
        raise ValueError(f"damage parameters: rate_law must be an integer code, got {rl!r}")
    rl = np.asarray(rl)
    if rl.ndim == 0:
        if not np.issubdtype(rl.dtype, np.integer):
            raise ValueError(f"damage parameters: rate_law must be an integer code, got {rl!r}")
        rl = np.full(n, int(rl))
    if (
        rl.shape != (n,)
        or not np.issubdtype(rl.dtype, np.integer)
        or rl.dtype == np.bool_
        or not np.all(np.isin(rl, (RATE_LOG, RATE_RAW, RATE_POWER)))
    ):
        raise ValueError(
            "damage parameters: rate_law must be one of the codes "
            f"{(RATE_LOG, RATE_RAW, RATE_POWER)} "
            "on every lane, as an integer array"
        )
    out.append(rl.astype(np.int64))
    out.append(_lane_array(params.g_f, n, "g_f", positive=True))
    out.append(_lane_array(params.h_e, n, "h_e", positive=True))
    s = params.strength
    st = [
        _lane_array(s.A, n, "strength.A", nonnegative=True),
        _lane_array(s.B, n, "strength.B", nonnegative=True),
        _lane_array(s.n, n, "strength.n", positive=True),
        _lane_array(s.C, n, "strength.C", nonnegative=True),
        _lane_array(s.m, n, "strength.m", nonnegative=True),
        _lane_array(s.eqp_cap, n, "strength.eqp_cap", positive=True, allow_inf=True),
    ]
    return tuple(out), tuple(st)


def failed_points(D: npt.ArrayLike) -> np.bool_ | npt.NDArray[np.bool_]:
    """Return the failed points: D = 1, and nothing else."""
    return np.asarray(D, dtype=float) >= 1.0


def _state_arrays(state: DamageState, what: str) -> tuple[npt.NDArray[np.float64], ...]:
    """Read matching state arrays; retain the caller's error context."""
    omega = np.asarray(state.omega, dtype=float)
    D = np.asarray(state.D, dtype=float)
    if omega.shape != D.shape or D.ndim != 1:
        raise ValueError(
            f"{what}: omega and D must be 1-D arrays of one shape, got {omega.shape} and {D.shape}"
        )
    return omega, D


def _state_defect_names(deletion: bool) -> tuple[str, ...]:
    """Return ordered diagnostic names for NumPy masks and native bits."""
    return (
        "non-finite",
        "omega outside [0, 1]",
        "D outside [0, 1]",
        "damage before initiation (D > 0 with omega < 1)",
        "D in [D_COMPLETE, 1) is unreachable with deletion"
        if deletion
        else "D above D_COMPLETE is unreachable without deletion",
    )


def _state_defect_reason(
    mask: npt.NDArray[np.bool_],
    what: str,
    omega: npt.NDArray[np.float64],
    D: npt.NDArray[np.float64],
) -> str:
    """Format one state defect without deciding which points fail."""
    i = int(np.argmax(mask))
    return (
        f"damage: {int(mask.sum())} lane(s) with a committed state {what}, "
        f"first lane {i}, omega={omega[i]!r}, D={D[i]!r}"
    )


def state_defects(state: DamageState, *, deletion: bool) -> tuple[npt.NDArray[np.bool_], str]:
    """Find lanes whose committed state is invalid or contradicts itself.

    Returns (mask, reason) with the first evidence.
    """
    omega, D = _state_arrays(state, "damage state")
    finite = np.isfinite(omega) & np.isfinite(D)
    checks = [
        ~finite,
        finite & ((omega < 0.0) | (omega > 1.0)),
        finite & ((D < 0.0) | (D > 1.0)),
        finite & (D > 0.0) & (omega < 1.0),
        finite & ((D >= D_COMPLETE) & (D < 1.0) if deletion else (D > D_COMPLETE)),
    ]
    bad = np.zeros(D.shape, dtype=bool)
    reasons = []
    for mask, what in zip(checks, _state_defect_names(deletion)):
        if np.any(mask):
            bad |= mask
            reasons.append(_state_defect_reason(mask, what, omega, D))
    return bad, "; ".join(reasons)


# -------------------------------------------------------------------------
# The kernel
# -------------------------------------------------------------------------


def rate_factor(
    rate_ratio: npt.ArrayLike, D4: npt.ArrayLike, rate_law: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Return the rate factor of the failure strain for rate / epsdot0.

    D4 == 0 is exactly rate independent for every law; no undefined
    zero-times-logarithm is evaluated.
    """
    r, d4, law = np.broadcast_arrays(
        np.asarray(rate_ratio, dtype=float), np.asarray(D4), np.asarray(rate_law)
    )
    result = np.ones(r.shape, dtype=float)
    power, raw = law == RATE_POWER, law == RATE_RAW
    clamped = ~(power | raw)
    with np.errstate(divide="ignore"):
        for mask, code in ((clamped, RATE_LOG), (raw, RATE_RAW), (power, RATE_POWER)):
            mask &= d4 != 0.0
            if not np.any(mask):
                continue
            if code == RATE_POWER:
                result[mask] = np.power(1.0 + np.maximum(r[mask], 0.0), d4[mask])
            else:
                result[mask] = 1.0 + d4[mask] * np.log(
                    np.maximum(r[mask], 1.0 if code == RATE_LOG else 0.0)
                )
    return result


def _increment_rate_factor(
    dep: npt.NDArray[np.float64],
    dt: float,
    reference: npt.NDArray[np.float64],
    D4: npt.NDArray[np.float64],
    law: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Apply the declared rate law; dep/(dt*reference) need not fit.

    Ordinary normal products/ratios retain their original arithmetic. Only
    positive exceptional ratios use a signed binary logarithm; unlike the
    strength law, the raw damage law must retain rates below its reference.
    """
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        product = dt * reference
        ratio = dep / product
        result = rate_factor(ratio, D4, law)
    tiny = np.finfo(float).tiny
    exceptional = (
        (dep > 0.0)
        & (D4 != 0.0)
        & (~np.isfinite(product) | (product < tiny) | ~np.isfinite(ratio) | (ratio < tiny))
    )
    if np.any(exceptional):
        mg, eg = np.frexp(dep[exceptional])
        md, ed = np.frexp(dt)
        mr, er = np.frexp(reference[exceptional])
        log = np.log(mg / (md * mr)) + (eg - ed - er) * np.log(2.0)
        d4, branch = D4[exceptional], law[exceptional]
        value = np.empty_like(log)
        power = branch == RATE_POWER
        # log(1+exp(log)) is finite even when the ratio itself overflows.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            value[power] = np.exp(
                d4[power] * (np.maximum(log[power], 0.0) + np.log1p(np.exp(-np.abs(log[power]))))
            )
            raw = branch[~power] == RATE_RAW
            value[~power] = 1.0 + d4[~power] * np.where(
                raw, log[~power], np.maximum(log[~power], 0.0)
            )
        result[exceptional] = value
    return result


def _failure_strain_from_factor(
    eta: npt.ArrayLike,
    factor: npt.NDArray[np.float64],
    D1: float | npt.NDArray[np.float64],
    D2: float | npt.NDArray[np.float64],
    D3: npt.ArrayLike,
    D5: float | npt.NDArray[np.float64],
    theta_star: float | npt.NDArray[np.float64],
) -> np.float64 | npt.NDArray[np.float64]:
    eta_c = np.clip(np.asarray(eta, dtype=float), -ETA_CLIP, ETA_CLIP)
    ex = np.minimum(np.asarray(D3, dtype=float) * eta_c, EXP_CLIP)
    strain: np.float64 | npt.NDArray[np.float64] = (
        (D1 + D2 * np.exp(ex)) * factor * (1.0 + D5 * theta_star)
    )
    return strain


def jc_failure_strain(
    eta: npt.ArrayLike,
    rate_ratio: npt.ArrayLike,
    *,
    D1: float | npt.NDArray[np.float64],
    D2: float | npt.NDArray[np.float64],
    D3: npt.ArrayLike,
    D4: npt.ArrayLike,
    D5: float | npt.NDArray[np.float64],
    rate_law: npt.ArrayLike = RATE_LOG,
    theta_star: float | npt.NDArray[np.float64] = 0.0,
) -> np.float64 | npt.NDArray[np.float64]:
    """Return eps_f = [D1+D2 exp(D3 eta)] * rate_factor * [1+D5 theta*].

    `eta` is sigma_m / sigma_eq of the effective stress, tension positive;
    `rate_ratio` is the plastic rate over the damage reference rate (>= 0),
    entering through the card's declared rate law; theta* is zero while the
    run is athermal. Validity -- finite and positive -- is the caller's
    test; this returns the value of the formula.
    """
    return _failure_strain_from_factor(
        eta, rate_factor(rate_ratio, D4, rate_law), D1, D2, D3, D5, theta_star
    )


def initiation_split(
    omega: npt.ArrayLike, dep: npt.ArrayLike, eps_f: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    """(omega_new, dep_pre, dep_post): the exact split of an increment.

    A lane that crosses omega = 1 completes initiation with dep_pre = (1
    - omega_n) eps_f and hands the remainder to the evolution; a lane
    already initiated hands everything; a lane that does not reach one
    hands nothing. omega_new is capped at one. Only the post part drives D.
    """
    omega = np.asarray(omega, dtype=float)
    dep = np.asarray(dep, dtype=float)
    trial = omega + dep / eps_f
    after = omega >= 1.0
    crosses = (~after) & (trial >= 1.0)
    dep_pre = np.where(after, 0.0, np.where(crosses, (1.0 - omega) * eps_f, dep))
    dep_post = np.where(after, dep, np.where(crosses, np.maximum(dep - dep_pre, 0.0), 0.0))
    omega_new = np.where(after | crosses, 1.0, trial)
    return omega_new, dep_pre, dep_post


def evolve(
    D: npt.ArrayLike, dA: npt.ArrayLike, *, deletion: bool
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return (D_new, dD, unspent): exponential law and completion policy.

    With deletion a lane whose trial D* reaches D_COMPLETE fails: D = 1,
    and `unspent` = 1 - D* is the fraction of its G_f it did not dissipate
    (at most 1 - D_COMPLETE); dD then contains the continuous part D* - D
    and the jump 1 - D*. Without deletion D is capped at D_COMPLETE. A
    failed lane (D = 1) does not move.
    """
    D = np.asarray(D, dtype=float)
    dA = np.asarray(dA, dtype=float)
    failed = D >= 1.0
    trial = D - (1.0 - D) * np.expm1(-dA)
    if deletion:
        fail_now = (trial >= D_COMPLETE) & ~failed
        D_new = np.where(fail_now, 1.0, trial)
        unspent = np.where(fail_now, 1.0 - trial, 0.0)
    else:
        D_new = np.minimum(trial, D_COMPLETE)
        unspent = np.zeros(D.shape)
    D_new = np.where(failed, D, D_new)
    unspent = np.where(failed, 0.0, unspent)
    return D_new, D_new - D, unspent


def _first(mask: npt.NDArray[np.bool_], what: str, **detail: npt.NDArray[np.float64]) -> str:
    i = int(np.argmax(mask))
    return f"damage: {int(mask.sum())} lane(s) {what}, first lane {i}" + "".join(
        f", {k}={v[i]!r}" for k, v in detail.items()
    )


def _scatter(
    v: npt.NDArray[np.float64], idx: npt.NDArray[np.int64], n: int
) -> npt.NDArray[np.float64]:
    out = np.full(n, np.nan)
    out[idx] = v
    return out


def _record_selected_defect(
    bad: npt.NDArray[np.bool_],
    reasons: list[Any],
    idx: npt.NDArray[np.int64],
    selected_bad: npt.NDArray[np.bool_],
    what: str,
    **detail: npt.NDArray[np.float64],
) -> None:
    """Merge a selected defect into private full-state diagnostics.

    ``idx`` maps selected points to full-state points; detail arrays follow
    that selected order. The caller owns the mutable ``bad`` and
    ``reasons``.
    """
    full = np.zeros(bad.size, dtype=bool)
    full[idx[selected_bad]] = True
    bad |= full
    reasons.append(
        _first(
            full,
            what,
            **{
                name: _scatter(np.asarray(values), idx, bad.size) for name, values in detail.items()
            },
        )
    )


def _check_idx(idx: npt.ArrayLike, n: int) -> npt.NDArray[np.int64]:
    idx = np.asarray(idx)
    if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError(
            f"damage_step: idx must be a 1-D integer array, got {idx.dtype} of shape {idx.shape}"
        )
    if idx.size and (idx.min() < 0 or idx.max() >= n):
        raise ValueError(f"damage_step: idx out of range for {n} lanes")
    if np.unique(idx).size != idx.size:
        raise ValueError("damage_step: idx repeats a lane")
    return idx.astype(np.int64)


def _check_input(v: npt.ArrayLike, m: int, what: str) -> npt.NDArray[np.float64]:
    a = np.asarray(v, dtype=float)
    if a.shape != (m,):
        raise ValueError(f"damage_step: {what} must have the shape of idx, ({m},), got {a.shape}")
    return a


def _check_temperature(theta_star: npt.ArrayLike | None, m: int) -> npt.NDArray[np.float64] | None:
    """Normalize the flowing-point temperature before either kernel."""
    if theta_star is None:
        return None
    th = np.asarray(theta_star, dtype=float)
    th = np.full(m, float(th)) if th.ndim == 0 else _check_input(th, m, "theta_star")
    if not np.all(np.isfinite(th) & (th >= 0.0) & (th <= 1.0)):
        i = int(np.argmax(~(np.isfinite(th) & (th >= 0.0) & (th <= 1.0))))
        raise ValueError(
            "damage_step: theta_star must be finite in [0, 1] on every lane, "
            f"got {th[i]!r} on lane {i}"
        )
    return th


def _prepare_damage_step(
    params: ResolvedDamage,
    state: DamageState,
    idx: npt.NDArray[np.int64],
    dt: float,
    selected: tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64] | None,
    ],
    theta_star: npt.NDArray[np.float64] | None,
) -> tuple[
    ResolvedDamage,
    tuple[npt.NDArray[np.float64], ...],
    npt.NDArray[np.int64],
    tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64] | None,
    ],
    npt.NDArray[np.float64] | None,
]:
    """Normalize both implementations' inputs in shared refusal order.

    Return the resolved material, borrowed state arrays, selected indices,
    selected-point inputs and optional temperature. Per-point defects
    remain the responsibility of each independent evolution law.
    """
    omega, D = _state_arrays(state, "damage_step")
    material = resolve_params(params, D.size)
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError(f"damage_step: dt must be finite and positive, got {dt!r}")
    idx = _check_idx(idx, D.size)
    n_selected = idx.size
    dep, ep_old, q, p, J, strength_rate = selected
    dep = _check_input(dep, n_selected, "dep")
    ep_old = _check_input(ep_old, n_selected, "ep_old")
    q = _check_input(q, n_selected, "q")
    p = _check_input(p, n_selected, "p")
    J = _check_input(J, n_selected, "J")
    strength_rate = (
        None
        if strength_rate is None
        else _check_input(strength_rate, n_selected, "ln_rate_strength")
    )
    temperature = _check_temperature(theta_star, n_selected)
    return material, (omega, D), idx, (dep, ep_old, q, p, J, strength_rate), temperature


def damage_step(
    params: ResolvedDamage,
    state: DamageState,
    *,
    idx: npt.NDArray[np.int64],
    dep: npt.NDArray[np.float64],
    dt: float,
    ep_old: npt.NDArray[np.float64],
    q: npt.NDArray[np.float64],
    p: npt.NDArray[np.float64],
    J: npt.NDArray[np.float64],
    ln_rate_strength: npt.NDArray[np.float64] | None,
    theta_star: npt.NDArray[np.float64] | None = None,
) -> DamageResult:
    """One increment on the selected points `idx` of a full damage state.

    dep, ep_old, q, p, J and ln_rate_strength follow `idx`: the equivalent
    plastic increment (>= 0) and the strain before it, the effective Cauchy
    von Mises reached by the return (the yield), the effective pressure
    (tension positive), det F, and the strength law's rate argument of the
    step (or None). `dt` is the step. `theta_star`, a scalar, a value per
    selected point or None, is the corrector's homologous temperature in
    [0, 1]; it scales the failure strain through [1 + D5 theta*] and the
    post-initiation work through the flow law's thermal factor. Returns a
    DamageResult over the full state; the trial state of a `bad` point is
    its old state. Only valid points with a positive plastic increment
    evolve. Input masks follow `idx`; `bad` and all result arrays use
    full-state point indices.
    """
    material, (omega, D), idx, selected, temperature = _prepare_damage_step(
        params, state, idx, dt, (dep, ep_old, q, p, J, ln_rate_strength), theta_star
    )
    dep, ep_old, q, p, J, strength_rate = selected
    n_points = D.size
    n_selected = idx.size

    bad, reason = state_defects(state, deletion=material.deletion)
    # A valid fully failed point cannot evolve its fracture law again. It
    # may still carry compressive support until its whole element is
    # removed.
    already_failed = (D[idx] == 1.0) & ~bad[idx]
    reasons = [reason] if reason else []
    # Validate selected inputs before forming or advancing their damage
    # law.
    invalid_input = (
        (~np.isfinite(dep))
        | (dep < 0.0)
        | (~np.isfinite(ep_old))
        | (ep_old < 0.0)
        | (~np.isfinite(q))
        | (~np.isfinite(p))
        | (~np.isfinite(J))
        | (J <= 0.0)
    )
    flowing = dep > 0.0
    invalid_input |= flowing & (q <= 0.0)
    if strength_rate is not None:
        invalid_input |= ~np.isfinite(strength_rate)
    if np.any(invalid_input):
        _record_selected_defect(
            bad,
            reasons,
            idx,
            invalid_input,
            "with a non-finite or inadmissible increment input",
            dep=dep,
            q=q,
            J=J,
        )
    # Keep failure-strain assessment separate from the update mask so an
    # earlier state defect does not hide this stage's diagnostic evidence.
    input_valid = ~invalid_input
    needs_failure_strain = ~already_failed
    eta = np.full(n_selected, np.nan)
    failure_strain = np.full(n_selected, np.nan)
    if np.any(needs_failure_strain):
        failure_points = idx[needs_failure_strain]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            valid_flow = input_valid[needs_failure_strain] & flowing[needs_failure_strain]
            factor = _increment_rate_factor(
                np.where(valid_flow, dep[needs_failure_strain], 0.0),
                dt,
                material.epsdot0[failure_points],
                material.D4[failure_points],
                material.rate_law[failure_points],
            )
            selected_yield = q[needs_failure_strain]
            eta[needs_failure_strain] = np.where(
                valid_flow,
                p[needs_failure_strain] / np.where(selected_yield > 0.0, selected_yield, 1.0),
                0.0,
            )
            failure_strain[needs_failure_strain] = _failure_strain_from_factor(
                eta[needs_failure_strain],
                factor,
                material.D1[failure_points],
                material.D2[failure_points],
                material.D3[failure_points],
                material.D5[failure_points],
                0.0 if temperature is None else temperature[needs_failure_strain],
            )
    invalid_failure_strain = (
        flowing
        & input_valid
        & needs_failure_strain
        & (~np.isfinite(failure_strain) | (failure_strain <= 0.0))
    )
    if np.any(invalid_failure_strain):
        _record_selected_defect(
            bad,
            reasons,
            idx,
            invalid_failure_strain,
            "with a non-positive or non-finite failure strain",
            eps_f=failure_strain,
            eta=eta,
        )

    # Compact valid flowing points, then scatter accepted trial values
    # back.
    omega_new = omega.copy()
    D_new = D.copy()
    dD = np.zeros(n_points)
    truncated = np.zeros(n_points)
    update_mask = flowing & ~bad[idx] & ~already_failed
    if np.any(update_mask):
        update_points = idx[update_mask]
        initiated_omega, pre_increment, post_increment = initiation_split(
            omega[update_points], dep[update_mask], failure_strain[update_mask]
        )
        # the SAME thermal factor the corrector priced the increment with
        current_work = jc_plastic_work_vec(
            ep_old[update_mask] + pre_increment,
            post_increment,
            None if strength_rate is None else strength_rate[update_mask],
            None if temperature is None else temperature[update_mask],
            A=material.A[update_points],
            B=material.B[update_points],
            n=material.n_hard[update_points],
            C=material.C[update_points],
            m=material.m[update_points],
            cap=material.eqp_cap[update_points],
        )
        reference_work, damage_exponent = _fracture_exponent(
            material.h_e[update_points], material.g_f[update_points], J[update_mask], current_work
        )
        invalid_work = (
            ~np.isfinite(reference_work) | (reference_work < 0.0) | ~np.isfinite(damage_exponent)
        )
        if np.any(invalid_work):
            _record_selected_defect(
                bad,
                reasons,
                update_points,
                invalid_work,
                "with a non-finite or negative post-initiation work",
                w_post=reference_work,
                dA=damage_exponent,
            )
            keep = ~invalid_work
            update_points, initiated_omega, damage_exponent = (
                update_points[keep],
                initiated_omega[keep],
                damage_exponent[keep],
            )
        next_damage, damage_increment, unspent_fraction = evolve(
            D[update_points], damage_exponent, deletion=material.deletion
        )
        omega_new[update_points] = initiated_omega
        D_new[update_points] = next_damage
        dD[update_points] = damage_increment
        truncated[update_points] = (
            unspent_fraction * material.g_f[update_points] / material.h_e[update_points]
        )
    return DamageResult(
        omega=omega_new, D=D_new, dD=dD, truncated=truncated, bad=bad, reason="; ".join(reasons)
    )


# -------------------------------------------------------------------------
# Element level, over a validated BlockPartition
# -------------------------------------------------------------------------


def characteristic_length(
    weights: npt.NDArray[np.float64], blocks: BlockPartition
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return (h_el, h_gp): h_e = V_{0,e}^(1/3) from REFERENCE weights.

    Weights finite and non-negative, volumes positive, or an error: a
    length is not floored. A geometric-mean length, for hexahedra, wedges
    and tetrahedra alike; aspect-ratio and localization-orientation
    sensitive, as documented. Not the CFL minimum edge.
    """
    w = _check_weights(weights, blocks, "characteristic length")
    with np.errstate(over="ignore"):
        V = np.add.reduceat(w, blocks.offsets[:-1])
    invalid = ~np.isfinite(V) | (V <= 0.0)
    if np.any(invalid):
        i = int(np.argmax(invalid))
        raise ValueError(f"characteristic length: element {i} has reference volume {V[i]!r}")
    h = np.cbrt(V)
    return h, np.repeat(h, blocks.counts)


def _check_degradation(values: npt.NDArray[np.float64], blocks: BlockPartition, what: str) -> None:
    """Check damage or stiffness factors without changing storage."""
    if values.shape != (blocks.n_gp,) or not (
        np.all(np.isfinite(values)) and np.all((values >= 0.0) & (values <= 1.0))
    ):
        raise ValueError(f"{what} must be finite in [0, 1] on every point")


def _check_failed_points(failed: npt.ArrayLike, blocks: BlockPartition) -> npt.NDArray[np.bool_]:
    """Validate the point-failure mask before backend-specific counting."""
    f = np.asarray(failed)
    if f.shape != (blocks.n_gp,) or f.dtype != np.bool_:
        raise ValueError(f"element failure: failed must be a bool array of shape ({blocks.n_gp},)")
    return f


def _check_energy_density(
    v: npt.ArrayLike, blocks: BlockPartition, name: str
) -> npt.NDArray[np.float64]:
    """Read one reference-volume density without forcing contiguity."""
    v = np.asarray(v, dtype=float)
    if v.shape != (blocks.n_gp,) or not (np.all(np.isfinite(v)) and np.all(v >= 0.0)):
        raise ValueError(f"damaged energy: {name} must be finite and non-negative on every point")
    return v


def element_degradation(
    d: npt.ArrayLike, weights: npt.NDArray[np.float64], blocks: BlockPartition
) -> npt.NDArray[np.float64]:
    """Return d_bar_e = sum_q w_q d_q / sum_q w_q, repeated to the points.

    The factor of the tensile pressure. d must lie in [0, 1].
    """
    d = np.asarray(d, dtype=float)
    _check_degradation(d, blocks, "element degradation: d")
    return block_mean(d, weights, blocks)


def element_failure_thresholds(
    policy: npt.ArrayLike, counts: npt.ArrayLike, *, eligible: npt.ArrayLike | None = None
) -> npt.NDArray[np.int64]:
    """Resolve an 'all'/integer policy or validate a per-element array.

    Ineligible elements retain the all-points threshold. An integer larger
    than an eligible element's actual integration-point count is refused,
    not clipped and not interpreted as a fraction. The returned int64 array
    is read-only.
    """
    counts = np.asarray(counts)
    if (
        counts.ndim != 1
        or counts.dtype.kind not in "iu"
        or np.any(counts <= 0)
        or np.any(counts > np.iinfo(np.int64).max)
    ):
        raise ValueError("element failure: positive integer element counts required")
    if isinstance(policy, str) and policy == "all":
        required = np.array(counts, dtype=np.int64, copy=True)
    elif isinstance(policy, (int, np.integer)) and not isinstance(policy, (bool, np.bool_)):
        if not 1 <= policy <= np.iinfo(np.int64).max:
            raise ValueError("element failure: a positive integer threshold is required")
        required = np.full(counts.shape, int(policy), dtype=np.int64)
    elif (
        isinstance(policy, np.ndarray)
        and policy.dtype.kind in "iu"
        and policy.shape == counts.shape
    ):
        if np.any(policy < 1) or np.any(policy > counts):
            raise ValueError("element failure: threshold must lie within each actual GP count")
        required = np.array(policy, dtype=np.int64, copy=True)
    else:
        raise ValueError(
            'element failure: threshold must be "all", a positive integer or resolved integer array'
        )
    if eligible is not None:
        mask = np.asarray(eligible)
        if mask.shape != counts.shape or mask.dtype != np.bool_:
            raise ValueError("element failure: eligible must be a per-element bool mask")
        required[~mask] = counts[~mask]
    if np.any(required > counts):
        e = int(np.flatnonzero(required > counts)[0])
        raise ValueError(
            f"element failure: required {required[e]} failed points exceeds actual GP "
            f"count {counts[e]} at eligible element {e}"
        )
    required.setflags(write=False)
    return required


def element_failure(
    failed: npt.ArrayLike,
    blocks: BlockPartition,
    *,
    min_failed_points: str | int | np.integer | npt.NDArray[np.integer] = "all",
) -> npt.NDArray[np.bool_]:
    """Element removal predicate; default all points, opt-in minimum count.

    This counts material-point failures, never projected vertex damage. A
    cell removed with surviving lanes is priced with its full remaining
    energy by the transaction; the other lanes are not falsely marked as
    failed.
    """
    f = _check_failed_points(failed, blocks)
    nf = np.add.reduceat(f.astype(np.int64), blocks.offsets[:-1])
    required = element_failure_thresholds(min_failed_points, blocks.counts)
    return nf >= required


def damaged_energy(
    a: npt.NDArray[np.float64],
    b_plus: npt.NDArray[np.float64],
    b_minus: npt.NDArray[np.float64],
    D: npt.ArrayLike,
    weights: npt.NDArray[np.float64],
    blocks: BlockPartition,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return the damaged recoverable energy and energy-release density.

        a_q      the locally degraded part (hyper: W_dev,q;
                 hypo: J_q s:s/(4 mu))
        b_plus   the tensile volumetric part, degraded by the element mean
                 (hyper: U+(J_bar), uniform in the element;
                 hypo: J_q (p+)^2/(2K))
        b_minus  the compressive volumetric part, never degraded

        Psi_e = sum_q w_q [d_q a_q + d_bar_e b+_q + b-_q],  d_q = 1 - D_q,
        d_bar_e = sum_q w_q d_q / V_e,
        Y_r = -(1/w_r) dPsi_e/dD_r = a_r + (sum_q w_q b+_q) / V_e,

    the volumetric release carrying the element MEAN of b+. Returns (psi_q,
    Y_q): the per-point energies in joules (their sum is Psi) and the
    release density per reference volume. Every density must be finite and
    non-negative.
    """
    w = _check_weights(weights, blocks, "damaged energy")
    D = np.asarray(D, dtype=float)
    parts = []
    for name, v in (("a", a), ("b_plus", b_plus), ("b_minus", b_minus)):
        v = _check_energy_density(v, blocks, name)
        parts.append(v)
    a, bp, bm = parts
    _check_degradation(D, blocks, "damaged energy: D")
    d = 1.0 - D
    d_bar = block_mean(d, w, blocks)
    b_bar = block_mean(bp, w, blocks)
    psi = w * (d * a + d_bar * bp + bm)
    return psi, a + b_bar


def damaged_pressure(
    p: npt.ArrayLike, D: npt.ArrayLike, weights: npt.NDArray[np.float64], blocks: BlockPartition
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return (p_damaged, d_bar): p_damaged = d_bar_e p+ + p- per point."""
    p = np.asarray(p, dtype=float)
    D = np.asarray(D, dtype=float)
    if p.shape != (blocks.n_gp,) or not np.all(np.isfinite(p)):
        raise ValueError(f"damaged pressure: p must be a finite array of shape ({blocks.n_gp},)")
    _check_degradation(D, blocks, "damaged pressure: D")
    d_bar = block_mean(1.0 - D, weights, blocks)
    p_plus = np.maximum(p, 0.0)
    return d_bar * p_plus + (p - p_plus), d_bar


def _fracture_exponent(
    h: npt.NDArray[np.float64],
    g_f: npt.NDArray[np.float64],
    J: npt.NDArray[np.float64],
    work: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return reference work and h*J*work/G_f, rescuing only range loss.

    The ordinary quotient and products retain their original association. A
    truly unrepresentable reference work remains invalid to the lane owner.
    """
    tiny = np.finfo(float).tiny
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        reference = J * work
        ratio = h / g_f
        exponent = ratio * reference
    exponent[work == 0.0] = 0.0
    positive = (work > 0.0) & np.isfinite(work)
    recover = positive & (
        (~np.isfinite(ratio))
        | (ratio < tiny)
        | (~np.isfinite(reference))
        | (reference < tiny)
        | (~np.isfinite(exponent))
        | (exponent < tiny)
    )
    if np.any(recover):
        mh, eh = np.frexp(h[recover])
        mg, eg = np.frexp(g_f[recover])
        mj, ej = np.frexp(J[recover])
        mw, ew = np.frexp(work[recover])
        with np.errstate(over="ignore", under="ignore"):
            exponent[recover] = np.ldexp(((mh * mj) * mw) / mg, eh + ej + ew - eg)
    return reference, exponent


def _check_dissipation_inputs(
    weights: npt.ArrayLike, Y: npt.ArrayLike, dD: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], ...]:
    """Read matching arrays and check each factor in its original order."""
    w = np.asarray(weights, dtype=float)
    Y = np.asarray(Y, dtype=float)
    dD = np.asarray(dD, dtype=float)
    if not (w.shape == Y.shape == dD.shape):
        raise ValueError("damage dissipation: weights, Y and dD must share one shape")
    if not (np.all(np.isfinite(w)) and np.all(w >= 0.0)):
        raise ValueError("damage dissipation: negative or non-finite weight")
    if not (np.all(np.isfinite(Y)) and np.all(Y >= 0.0)):
        raise ValueError("damage dissipation: non-finite or negative energy release density")
    if not (np.all(np.isfinite(dD)) and np.all(dD >= 0.0)):
        raise ValueError("damage dissipation: non-finite or negative damage increment")
    return w, Y, dD


def damage_dissip(
    weights: npt.NDArray[np.float64], Y: npt.NDArray[np.float64], dD: npt.NDArray[np.float64]
) -> tuple[float, npt.NDArray[np.float64]]:
    """Return released energy sum_q w_q Y_q dD_q and its per-lane terms.

    Weights finite and non-negative, Y >= 0 finite and dD >= 0 are checked,
    not repaired: a negative product would be a healing entry in a
    dissipation channel.
    """
    w, Y, dD = _check_dissipation_inputs(weights, Y, dD)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        partial = w * Y
        per = partial * dD
    zero = (w == 0.0) | (Y == 0.0) | (dD == 0.0)
    zero_bad = zero & ~np.isfinite(per)
    if np.any(zero_bad):
        per = np.array(per, copy=True)
        per[zero_bad] = 0.0
    positive = (w > 0.0) & (Y > 0.0) & (dD > 0.0)
    tiny = np.finfo(float).tiny
    recover = positive & (
        (~np.isfinite(partial)) | (partial < tiny) | (~np.isfinite(per)) | (per < tiny)
    )
    if np.any(recover):
        per = np.array(per, copy=True)
        mw, ew = np.frexp(w[recover])
        my, ey = np.frexp(Y[recover])
        md, ed = np.frexp(dD[recover])
        with np.errstate(over="ignore", under="ignore"):
            per[recover] = np.ldexp((mw * my) * md, ew + ey + ed)
    return float(per.sum()), per
