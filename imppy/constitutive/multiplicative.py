"""Multiplicative finite-strain J2 plasticity at Gauss points (hyper).

F = Fe Fp. The history is Cp^-1 = Fp^-1 Fp^-T and equivalent plastic
strain. With be = F Cp^-1 F^T and bbar = J^(-2/3) be, the recoverable
energy is psi = U(J_vol) + mu/2 (tr(bbar) - 3). Pressure uses the
element-mean J_vol; the deviatoric Cauchy stress and yield check use the
point's own signed J.

Associative flow is integrated by exponential updates along trial-normal
rays. The shared consistency solver enforces the endpoint Johnson-Cook
yield with hardening and rate on the total increment. Trial-normal
direction lag is an approximation, reported as dir_lag. A bounded sequence
of rays handles a first ray that cannot reach yield; exhausted or invalid
lanes are flagged, not silently committed.

Below j_comp_min the pressure is constant and U continues linearly,
retaining dU/dJ = p. This floor is counted. The pointwise deviatoric
conversion has no such floor; invalid signed J is rejected.

This kernel returns effective undamaged stress and split energy densities.
ConstitutiveRuntime applies the shared damage domain afterwards: local
degradation for deviatoric response, element-mean degradation for tensile
pressure. Accepted-step transactions own history commits and deletion.

NumPy reference, local arrays only. See docs/imppy/theory.md for the
constitutive formulation and energy accounting, and
docs/imppy/configuration_reference.md for model settings and applicability
limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from imppy.constitutive.element_means import weighted_block_mean
from imppy.constitutive.johnson_cook import jc_sigma_vec
from imppy.constitutive.plastic_return import jc_ln_rate, solve_j2_consistency

if TYPE_CHECKING:
    from imppy.constitutive.johnson_cook import JcGpParams

_STRETCH_FLOOR = 1e-12  # trial principal stretch^2 below this is collapse
_RAYS_MAX = 4  # rays per step before a lane is declared rootless
_DET_TOL = 1e-6  # |det Cp^-1 - 1| above this is a corrupt metric
_SYM_TOL = 1e-8  # relative asymmetry of Cp^-1 above this is corrupt


@dataclass(frozen=True, slots=True)
class MultiplicativeStep:
    """Uncommitted multiplicative J2 result; the caller owns acceptance.

    Stress is effective Cauchy stress [Pa], with p positive in tension;
    stored energies are per reference volume [J/m^3]. cpinv is the inverse
    plastic right Cauchy-Green tensor, Cp^-1. Default arrays are
    independent; the optional private workspace may share stress/diagnostic
    buffers, as documented by J2Material. bad excludes invalid point
    results. pfloor instead records the permitted volumetric continuation.
    Neither a valid local return nor its statistics accept the enclosing
    solver step. The volume split uses x=J_vol/J_th_bar with expansion, and
    x=J_vol otherwise.
    """

    s_dev: np.ndarray  # (6, n) Cauchy deviatoric stress, undamaged: 11 22 33 12 23 13
    p: np.ndarray  # (n,) tension-positive mean Cauchy stress from the volumetric law
    seq_trial: np.ndarray  # (n,) trial Cauchy von Mises
    eqp: np.ndarray  # (n,) equivalent plastic strain after the step
    cpinv: np.ndarray  # (n, 3, 3) proposed inverse plastic metric Cp^-1
    w_ref: np.ndarray  # (n,) stored energy per REFERENCE volume, w_dev + u_plus + u_minus
    w_dev: np.ndarray  # (n,) its deviatoric part mu/2 (tr bbar - 3), the local damage's factor
    u_plus: np.ndarray  # (n,) volumetric energy U(x) where x > 1 (tension), else 0
    u_minus: np.ndarray  # (n,) volumetric energy U(x) where x <= 1 (compression), else 0
    mask_pl: np.ndarray  # (n,) bool: admissible plastic returns, awaiting caller acceptance
    idx_pl: np.ndarray  # (m,) their indices
    dep_pl: np.ndarray  # (m,) equivalent plastic strain increment, >= 0
    q_pl: np.ndarray  # (m,) Cauchy von Mises after the return (the yield reached)
    ln_rate_pl: (
        npt.NDArray[np.float64] | None
    )  # (m,) Johnson-Cook rate argument of the step, or None
    release_pl: (
        np.ndarray | None
    )  # (m,) trial-minus-return energy density [J/m^3 reference], or None
    bad: np.ndarray  # (n,) bool: invalid trial points; retain their incoming plastic history
    dir_lag: float  # largest absolute component of N_end - N_first over valid flowing points
    n_substep: int  # valid flowing points needing multiple plastic rays, not time substeps
    pfloor: np.ndarray  # (n,) bool: evaluated volume ratio below j_comp_min, excluding bad points
    e_log: (
        npt.NDArray[np.float64] | None
    )  # (6, n) elastic deviatoric log strain in spatial components, or None
    dep6_pl: (
        npt.NDArray[np.float64] | None
    )  # (6, m) sum_k h_k N_k mapped from trial principal to spatial axes, or None


def element_mean(
    values: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Return weighted element means, repeated to each point of its block.

    Compute sum_q w_q v_q / sum_q w_q over [offsets[e], offsets[e+1]). With
    reference-volume weights and v = det F, this is the cell's quadrature
    volume ratio. Block lengths may differ between element types.
    """
    return weighted_block_mean(values, weights, offsets, counts)


def volumetric_law(
    kappa: npt.ArrayLike, Jv: npt.ArrayLike, j_c: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Return p and U = K/2 (ln J)^2, continued linearly below j_c.

    Returns (p, U, below), `below` the lanes on the continuation.
    """
    kappa, Jv = np.broadcast_arrays(np.asarray(kappa, dtype=float), np.asarray(Jv, dtype=float))
    Jc = np.maximum(Jv, j_c)
    lnJ = np.log(Jc)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        numerator = kappa * lnJ
        p = numerator / Jc
        base = 0.5 * kappa * lnJ * lnJ
    valid = np.isfinite(kappa) & np.isfinite(lnJ) & np.isfinite(Jc) & (Jc > 0.0)
    recover = valid & (
        ~np.isfinite(numerator)
        | ~np.isfinite(p)
        | ((np.abs(numerator) < np.finfo(float).tiny) & (kappa != 0.0) & (lnJ != 0.0))
    )
    if np.any(recover):
        p = np.asarray(p).copy()
        p[recover] = _range_product(1.0, kappa[recover], lnJ[recover], denominator=Jc[recover])
    base = _energy_product(np.asarray(base), kappa, lnJ * lnJ, 0.5)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        U = base + p * np.minimum(Jv - j_c, 0.0)
    return p, U, Jv < j_c


def element_mean_J(
    J: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    j_min: float,
) -> npt.NDArray[np.float64]:
    """Return the element-mean volume ratio, NaN on every invalid element.

    Signed J, raw: nothing is replaced before the mean.
    """
    J = np.asarray(J, dtype=float)
    ok = np.isfinite(J) & (J > j_min)
    Jbar = element_mean(np.where(ok, J, 0.0), weights, offsets, counts)
    if not len(J):
        return Jbar
    # element_mean already admitted the complete offsets/counts partition.
    # Validity is an unweighted predicate: averaging an invalid-point flag
    # can erase it through zero weight or underflow of a small positive
    # one.
    starts = np.asarray(offsets)[:-1].astype(np.intp, copy=False)
    any_bad = np.logical_or.reduceat(~ok, starts)
    lengths = np.asarray(counts).astype(np.intp, copy=False)
    return np.where(np.repeat(any_bad, lengths), np.nan, Jbar)


def determinant3(A: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return closed-form det of (n,3,3), cheaper than np.linalg.det."""
    return (
        A[:, 0, 0] * (A[:, 1, 1] * A[:, 2, 2] - A[:, 1, 2] * A[:, 2, 1])
        - A[:, 0, 1] * (A[:, 1, 0] * A[:, 2, 2] - A[:, 1, 2] * A[:, 2, 0])
        + A[:, 0, 2] * (A[:, 1, 0] * A[:, 2, 1] - A[:, 1, 1] * A[:, 2, 0])
    )


def principal_stress(
    e: npt.NDArray[np.float64], mu: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return (stretch_squared, mean_stretch_squared, s_tau, q_tau).

    e has shape (m, 3) and zero-mean principal log strains; s_tau has the
    same shape, while the mean and equivalent Kirchhoff stress q_tau have
    shape (m,). Cauchy stresses require a separate division by the point J.
    """
    lam2 = np.exp(2.0 * e)
    ibar = lam2.mean(axis=1, keepdims=True)
    s = mu[:, None] * (lam2 - ibar)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        square = 1.5 * np.sum(s * s, axis=1)
        q = np.sqrt(square)
    largest = np.max(np.abs(s), axis=1)
    exceptional = (
        np.all(np.isfinite(s), axis=1)
        & (largest > 0.0)
        & ((square < np.finfo(float).tiny) | ~np.isfinite(square))
    )
    if np.any(exceptional):
        normalized = s[exceptional] / largest[exceptional, None]
        with np.errstate(over="ignore", under="ignore"):
            q[exceptional] = largest[exceptional] * np.sqrt(
                1.5 * np.sum(normalized * normalized, axis=1)
            )
    return lam2, ibar[:, 0], s, q


def _sum3_compensated(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Sum three finite small components, retaining a cancelled trace."""
    first = a[:, 0] + a[:, 1]
    back = first - a[:, 0]
    error = (a[:, 0] - (first - back)) + (a[:, 1] - back)
    total = first + a[:, 2]
    back = total - first
    error += (first - (total - back)) + (a[:, 2] - back)
    return total + error


def _isochoric_log_strain(e: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Remove only floating trace drift from a mean-free principal state.

    Subtracting a floating mean does not guarantee an exactly traceless
    represented triple. Near a rigid rotation its signed O(eps*|e|) trace
    can dominate the positive O(|e|^2) elastic energy. Remove this
    spherical residual, then reconstruct the opposite-sign extreme from the
    other two components, then the middle component from the extremes. The
    second subtraction is exact by Sterbenz's lemma: the extreme magnitudes
    differ by at most a factor two. Thus the represented state, rather than
    its energy, satisfies the isochoric constraint.
    """
    result = e.copy()
    trace = _sum3_compensated(e)
    take = np.flatnonzero(np.isfinite(trace) & (trace != 0.0))
    if not len(take):
        return result
    state = result[take]
    state -= (trace[take] / 3.0)[:, None]
    row = np.arange(len(state))
    lo, hi = np.argmin(state, axis=1), np.argmax(state, axis=1)
    constant = lo == hi
    state[constant] = 0.0
    row = row[~constant]
    lo, hi = lo[~constant], hi[~constant]
    mid = 3 - lo - hi
    positive_middle = state[row, mid] >= 0.0
    opposite = np.where(positive_middle, lo, hi)
    same = np.where(positive_middle, hi, lo)
    state[row, opposite] = -(state[row, same] + state[row, mid])
    state[row, mid] = -(state[row, lo] + state[row, hi])
    result[take] = state
    return result


def _exp_remainder(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """exp(x)-1-x, without cancelling its second-order term near zero.

    Through x^8, the omitted term relative to x^2/2 is below 6e-27
    for |x| < 1e-3. Larger arguments keep the ordinary exponential.
    """
    result = np.empty_like(x)
    small = np.abs(x) < 1e-3
    y = x[small]
    result[small] = (
        y
        * y
        * (
            0.5
            + y
            * (
                1.0 / 6.0
                + y
                * (
                    1.0 / 24.0
                    + y * (1.0 / 120.0 + y * (1.0 / 720.0 + y * (1.0 / 5040.0 + y / 40320.0)))
                )
            )
        )
    )
    y = x[~small]
    result[~small] = (np.exp(y) - 1.0) - y
    return result


def _elastic_energy(
    e: npt.NDArray[np.float64], mu: npt.NDArray[np.float64], ibar: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the same reference potential, stably evaluated near identity.

    Keep the actual floating trace: sum(exp(2e)-1) = 2 sum(e)
    + sum(exp(2e)-1-2e). Assuming sum(e)==0 would change the potential
    of the returned state. Ordinary strains retain their original grouping.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = 1.5 * mu * (ibar - 1.0)
    result = _energy_product(result, mu, ibar - 1.0, 1.5)
    small = np.max(np.abs(e), axis=1) < 1e-4
    if np.any(small):
        state = e[small]
        remainder = _exp_remainder(2.0 * state)
        density = 2.0 * _sum3_compensated(state) + (
            (remainder[:, 0] + remainder[:, 1]) + remainder[:, 2]
        )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ordinary = (0.5 * mu[small]) * density
        result[small] = _energy_product(ordinary, mu[small], density, 0.5)
    return result


def _range_product(
    coefficient: float, *factors: npt.NDArray[np.float64], denominator: float = 1.0
) -> npt.NDArray[np.float64]:
    """Return a product/ratio rounded only after exponent scaling."""
    value = np.full_like(factors[0], coefficient, dtype=float)
    exponent = np.zeros(np.shape(value), dtype=np.int32)
    for factor in factors:
        mantissa, power = np.frexp(factor)
        value *= mantissa
        exponent += power
    mantissa, power = np.frexp(denominator)
    value /= mantissa
    exponent -= power
    value, power = np.frexp(value)
    with np.errstate(over="ignore", under="ignore"):
        product: npt.NDArray[np.float64] = np.ldexp(value, exponent + power)
    return product


def _energy_product(
    result: npt.NDArray[np.float64],
    modulus: npt.NDArray[np.float64],
    strain_factor: npt.NDArray[np.float64],
    coefficient: float,
) -> npt.NDArray[np.float64]:
    """Keep ordinary arithmetic; recover only intermediate range loss."""
    recover = (
        np.isfinite(modulus)
        & np.isfinite(strain_factor)
        & (
            ~np.isfinite(result)
            | ((np.abs(result) < np.finfo(float).tiny) & (modulus != 0.0) & (strain_factor != 0.0))
        )
    )
    if np.any(recover):
        result = result.copy()
        result[recover] = _range_product(coefficient, modulus[recover], strain_factor[recover])
    return result


def _elastic_release(
    old: npt.NDArray[np.float64],
    new: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    ibar_old: npt.NDArray[np.float64],
    ibar_new: npt.NDArray[np.float64],
    lam2_new: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return the potential's trial-minus-return without cancellation.

    For x=2*new, delta=2*(old-new), each exponential difference is
    delta + delta*expm1(x) + exp(x)*(exp(delta)-1-delta).
    Retain the actual trace difference separately. No positivity repair is
    made: this is a potential difference, not an assumed passivity proof.
    """
    difference = ibar_old - ibar_new
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = 1.5 * mu * difference
    result = _energy_product(result, mu, difference, 1.5)
    small = (np.max(np.abs(old), axis=1) < 1e-4) | (np.max(np.abs(new), axis=1) < 1e-4)
    cancelled = np.abs(difference) <= np.sqrt(np.finfo(float).eps) * np.maximum(
        np.abs(ibar_old), np.abs(ibar_new)
    )
    take = small | cancelled
    if np.any(take):
        before, after = old[take], new[take]
        x, delta = 2.0 * after, 2.0 * (before - after)
        # The expm1 identity below also keeps Python/native arithmetic
        # aligned.
        expm1 = np.where(np.abs(x) < 1e-3, x + _exp_remainder(x), lam2_new[take] - 1.0)
        cross = delta * expm1 + lam2_new[take] * _exp_remainder(delta)
        trace = 2.0 * (_sum3_compensated(before) - _sum3_compensated(after))
        density = trace + _sum3_compensated(cross)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ordinary = (0.5 * mu[take]) * density
        result[take] = _energy_product(ordinary, mu[take], density, 0.5)
    return result


def _flow_normal(s: npt.NDArray[np.float64], q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the flow normal by original arithmetic; zero stays zero."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        numerator = 1.5 * s
        normal: npt.NDArray[np.float64] = numerator / np.where(q == 0.0, 1.0, q)[:, None]
    positive = np.isfinite(q) & (q > 0.0) & np.all(np.isfinite(s), axis=1)
    exceptional = positive & np.any(
        ~np.isfinite(numerator) | ((s != 0.0) & (np.abs(numerator) < np.finfo(float).tiny)), axis=1
    )
    if np.any(exceptional):
        normal[exceptional] = (s[exceptional] / q[exceptional, None]) * 1.5
    normal[(q == 0.0) & np.any(s != 0.0, axis=1)] = np.nan
    return normal


def ray_equivalent_stress(
    hv: npt.NDArray[np.float64],
    e: npt.NDArray[np.float64],
    N: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    J: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return Cauchy von Mises stress after removing hv along N from e."""
    _, _, _, qt = principal_stress(e - hv[:, None] * N, mu)
    return qt / J


def ray_stress_derivative(
    hv: npt.NDArray[np.float64],
    e: npt.NDArray[np.float64],
    N: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    J: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Differentiate the Cauchy equivalent stress along the plastic ray.

    e - hv*N is the ray's log-strain state. First differentiate Kirchhoff
    principal stresses: ds_tau/dh = mu*(dl2 - mean(dl2)), dl2
    = -2*N*lambda2. Contract with s_tau to differentiate its equivalent
    stress, then divide by the fixed point J. The returned array has shape
    (m,), not (m, 3).
    """
    lam2, _, s, qt = principal_stress(e - hv[:, None] * N, mu)
    dl2 = -2.0 * N * lam2
    ds = mu[:, None] * (dl2 - dl2.mean(axis=1, keepdims=True))
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        products = s * ds
        prefactor = 1.5 / np.where(qt == 0.0, 1.0, qt)
        result: npt.NDArray[np.float64] = prefactor * np.sum(products, axis=1) / J
    valid = (
        np.isfinite(qt)
        & (qt > 0.0)
        & np.isfinite(J)
        & (J > 0.0)
        & np.all(np.isfinite(s) & np.isfinite(ds), axis=1)
    )
    lost = np.any(
        ~np.isfinite(products)
        | ((s != 0.0) & (ds != 0.0) & (np.abs(products) < np.finfo(float).tiny)),
        axis=1,
    )
    exceptional = valid & (lost | ~np.isfinite(prefactor) | ~np.isfinite(result))
    if np.any(exceptional):
        rows = np.flatnonzero(exceptional)
        largest = np.max(np.abs(ds[rows]), axis=1)
        nonzero = largest > 0.0
        result[rows[~nonzero]] = 0.0
        rows = rows[nonzero]
        largest = largest[nonzero]
        direction = s[rows] / qt[rows, None]
        dot = np.sum(direction * (ds[rows] / largest[:, None]), axis=1)
        md, ed = np.frexp(largest)
        mj, ej = np.frexp(J[rows])
        with np.errstate(over="ignore", under="ignore"):
            result[rows] = np.ldexp((1.5 * dot) * (md / mj), ed - ej)
    result[(qt == 0.0) & np.any(s != 0.0, axis=1)] = np.nan
    return result


def _ray_interval_signs(
    e: npt.NDArray[np.float64],
    N: npt.NDArray[np.float64],
    lo: npt.NDArray[np.float64],
    up: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.bool_], ...]:
    """Sufficient negative-slope / positive-curvature bounds on q squared.

    With b_i=exp(2(e_i-h*N_i)), q^2*J^2/mu^2=sum b_i^2-sum_{i<j} b_i*b_j.
    Each exponential term reaches its interval extrema at an endpoint. A
    common positive scaling of b avoids overflow; a roundoff reserve makes
    cancellation unresolved, never a proof. No zero-trace assumption is
    required here.
    """
    a = 2.0 * (e - lo[:, None] * N)
    b = 2.0 * (e - up[:, None] * N)
    shift = np.maximum(a.max(axis=1), b.max(axis=1))
    a = np.exp(a - shift[:, None])
    b = np.exp(b - shift[:, None])
    lower, upper = np.minimum(a * a, b * b), np.maximum(a * a, b * b)
    coefficient = -4.0 * N
    slope_upper = np.sum(
        np.where(coefficient > 0.0, coefficient * upper, coefficient * lower), axis=1
    )
    slope_scale = np.sum(np.abs(coefficient) * upper, axis=1)
    curvature_lower = np.sum(16.0 * (N * N) * lower, axis=1)
    curvature_scale = np.sum(16.0 * (N * N) * upper, axis=1)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        pair_lower = np.minimum(a[:, i] * a[:, j], b[:, i] * b[:, j])
        pair_upper = np.maximum(a[:, i] * a[:, j], b[:, i] * b[:, j])
        coefficient = 2.0 * (N[:, i] + N[:, j])
        curvature = coefficient * coefficient
        slope_upper += np.where(
            coefficient > 0.0, coefficient * pair_upper, coefficient * pair_lower
        )
        slope_scale += np.abs(coefficient) * pair_upper
        curvature_lower -= curvature * pair_upper
        curvature_scale += curvature * pair_upper
    # Include rounding in e-h*N and exp's argument, as well as the term
    # sum.
    argument_scale = np.max(
        np.abs(e) + np.maximum(np.abs(lo), np.abs(up))[:, None] * np.abs(N), axis=1
    )
    reserve = (128.0 * np.finfo(float).eps) * (1.0 + 2.0 * argument_scale)
    return slope_upper < -reserve * slope_scale, curvature_lower > reserve * curvature_scale


def _first_ray_bracket(
    e: npt.NDArray[np.float64],
    N: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    J: npt.NDArray[np.float64],
    far: float,
) -> tuple[float, ...] | None:
    """Visit intervals in increasing h, refusing unresolved bounded work.

    Skip only intervals proved decreasing. Positive curvature of q squared
    makes a negative-to-positive derivative bracket unique in that
    interval. Earlier intervals have already been excluded, so a later
    minimum cannot hide an unexamined earlier one. Resolution/budget
    exhaustion fails closed.
    """
    stack = [(0.0, far, 0)]
    for _ in range(4096):
        if not stack:
            break
        lo, up, depth = stack.pop()
        negative, convex = _ray_interval_signs(e, N, np.array([lo]), np.array([up]))
        if negative[0]:
            continue
        if convex[0]:
            right = ray_stress_derivative(np.array([up]), e, N, mu, J)[0]
            if not np.isfinite(right):
                return None
            if right < 0.0:
                continue
            left = ray_stress_derivative(np.array([lo]), e, N, mu, J)[0]
            if np.isfinite(left) and left <= 0.0:
                return (lo, lo) if left == 0.0 else (lo, up)
            return None
        middle = 0.5 * (lo + up)
        if depth == 48 or not lo < middle < up:
            break
        stack.append((middle, up, depth + 1))
        stack.append((lo, middle, depth + 1))
    return None


def ray_minimiser(
    e: npt.NDArray[np.float64],
    N: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    J: npt.NDArray[np.float64],
    g_ray: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Return the first stationary minimum, to its bracket's resolution.

    A positive-curvature bound on q squared gives the common case one
    unique bracket. Otherwise bounded left-to-right interval refinement
    excludes every earlier interval before accepting a bracket. No fixed
    sampling grid implies unimodality. Unresolved, nonfinite or
    nondecreasing rays return (0, False). Only admitted lanes enter growth
    and bisection. The bracket is refined by 45 bisections; no
    principal-stress sampling grid is used.
    """
    count = g_ray.shape[0]
    valid = (
        np.all(np.isfinite(e), axis=1)
        & np.all(np.isfinite(N), axis=1)
        & np.isfinite(mu)
        & (mu > 0.0)
        & np.isfinite(J)
        & (J > 0.0)
        & np.isfinite(g_ray)
        & (g_ray > 0.0)
    )
    lo, up, result = np.zeros(count), np.zeros(count), np.zeros(count)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        lanes = np.flatnonzero(valid)
        slope = ray_stress_derivative(lo[lanes], e[lanes], N[lanes], mu[lanes], J[lanes])
        valid[lanes] &= np.isfinite(slope) & (slope < 0.0)
        lanes = np.flatnonzero(valid)
        up[lanes] = 2.0 * g_ray[lanes]
        far_slope = np.full(count, np.nan)
        far_slope[lanes] = ray_stress_derivative(up[lanes], e[lanes], N[lanes], mu[lanes], J[lanes])
        for _ in range(2):
            growing = np.flatnonzero(valid & np.isfinite(far_slope) & (far_slope <= 0.0))
            if not growing.size:
                break
            up[growing] *= 2.0
            far_slope[growing] = ray_stress_derivative(
                up[growing], e[growing], N[growing], mu[growing], J[growing]
            )
        valid &= np.isfinite(up) & np.isfinite(far_slope)
        lanes = np.flatnonzero(valid)
        if lanes.size:
            _, convex = _ray_interval_signs(e[lanes], N[lanes], lo[lanes], up[lanes])
            valid[lanes[convex]] &= far_slope[lanes[convex]] >= 0.0
            for lane in lanes[~convex]:
                rows = slice(lane, lane + 1)
                bracket = _first_ray_bracket(e[rows], N[rows], mu[rows], J[rows], up[lane])
                if bracket is None:
                    valid[lane] = False
                else:
                    lo[lane], up[lane] = bracket
        for _ in range(45):
            lanes = np.flatnonzero(valid & (lo < up))
            if not lanes.size:
                break
            middle = 0.5 * (lo[lanes] + up[lanes])
            slope = ray_stress_derivative(middle, e[lanes], N[lanes], mu[lanes], J[lanes])
            valid[lanes] &= np.isfinite(slope)
            negative = slope < 0.0
            lo[lanes] = np.where(negative, middle, lo[lanes])
            up[lanes] = np.where(negative, up[lanes], middle)
    result[valid] = 0.5 * (lo[valid] + up[valid])
    return result, valid


def _sym6(T: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.stack([T[:, 0, 0], T[:, 1, 1], T[:, 2, 2], T[:, 0, 1], T[:, 1, 2], T[:, 0, 2]])


def _spectral_tensor(
    Q: npt.NDArray[np.float64], diagonal: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Form Q diag(diagonal) Q^T, retaining the original contraction order.

    A selected eigenbasis is gathered once by the caller and read twice
    here. The operation writes neither input; no contiguous conversion is
    imposed.
    """
    tensor: npt.NDArray[np.float64] = np.einsum("gij,gj,gkj->gik", Q, diagonal, Q)
    return tensor


def _reconstruct_plastic_metric(
    Fs: npt.NDArray[np.float64],
    cpinv: npt.NDArray[np.float64],
    Q: npt.NDArray[np.float64],
    lam2_new: npt.NDArray[np.float64],
    J_kin: npt.NDArray[np.float64],
    fi: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Pull back the returned elastic metric on selected flowing points.

    Cp^-1 = J^(2/3) F^-1 bbar F^-T. Symmetrize, then normalize a finite
    positive determinant to one. An unresolved determinant retains the old
    metric; the caller records the failed points before publishing the
    result.
    """
    bbar_new = _spectral_tensor(Q[fi], lam2_new[fi])
    Finv = np.linalg.inv(Fs[fi])
    cp_new = (
        np.einsum("gij,gjk,glk->gil", Finv, bbar_new, Finv)
        * (J_kin[fi] ** (2.0 / 3.0))[:, None, None]
    )
    cp_new = 0.5 * (cp_new + cp_new.transpose(0, 2, 1))
    d = determinant3(cp_new)
    ok = np.isfinite(d) & (d > 0.0)
    scale = np.where(ok, d, 1.0) ** (-1.0 / 3.0)
    cp_new = np.where(ok[:, None, None], cp_new * scale[:, None, None], cpinv[fi])
    return cp_new, ok


def _continued_ray_return(
    e_trial: npt.NDArray[np.float64],
    eqp: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    J: npt.NDArray[np.float64],
    jc: JcGpParams,
    idx: npt.NDArray[np.int64],
    *,
    dt: float,
    use_rate: bool,
    theta_star: npt.NDArray[np.float64] | None,
    want_tensors: bool,
    bad: npt.NDArray[np.bool_],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
]:
    """Solve selected plastic points, retaining the bounded ray contract.

    Inputs and the material card use full-state indices. Advanced indexing
    gives the solve private point arrays; only the caller's trial `bad`
    mask is updated in place. Return selected strain, equivalent plastic
    strain, increment, rate argument and the tensor/direction/ray-count
    diagnostics.
    """
    m_ = idx.size
    g = np.zeros(m_)
    ln_rate_pl = None
    e_k = e_trial[idx]
    mu_p = mu[idx]
    J_p = J[idx]
    ep_p = eqp[idx]
    A_p = jc.A[idx]
    B_p = jc.B[idx]
    n_p = jc.n[idx]
    cap_p = jc.eqp_cap[idx]
    C_p = jc.C[idx] if use_rate else None
    e0_p = jc.epsdot0[idx] if use_rate else None
    m_p = jc.m[idx]
    th_p = None if theta_star is None else np.asarray(theta_star)[idx]

    def _sig_y(G: npt.NDArray[np.float64], L: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
        """Return the yield at the TOTAL increment G on the lanes L."""
        return jc_sigma_vec(
            ep_p[L] + G,
            jc_ln_rate(G, dt, e0_p[L]) if e0_p is not None else None,
            None if th_p is None else th_p[L],
            A=A_p[L],
            B=B_p[L],
            n=n_p[L],
            C=0.0 if C_p is None else C_p[L],
            m=m_p[L],
            cap=cap_p[L],
        )

    g_prev = np.zeros(m_)  # increment committed by earlier rays
    dep_dir = np.zeros((m_, 3)) if want_tensors else None
    N_first = np.zeros((m_, 3))
    rays = np.zeros(m_, int)  # rays taken before the one that crossed
    live = np.ones(m_, bool)  # lanes still to be solved
    for ray in range(_RAYS_MAX):
        L = np.where(live)[0]
        if L.size == 0:
            break
        eL, muL, JL, gpL = e_k[L], mu_p[L], J_p[L], g_prev[L]
        _, _, sL, qL = principal_stress(eL, muL)
        NL = _flow_normal(sL, qL)
        if ray == 0:
            N_first[L] = NL
        g_ray = np.sqrt(2.0 / 3.0) * np.sqrt(np.sum(eL * eL, axis=1))
        h_min, ok_min = ray_minimiser(eL, NL, muL, JL, g_ray)
        # THE RAY'S CONTRACT, fail closed: a bracketed minimiser, a
        # non-negative yield residual at the ray's start (f(0) > 0 on the
        # first ray by the plastic mask, >= 0 on later rays because a lane
        # only ever moves to a point on or outside the surface), and a
        # finite residual at the minimiser. A lane failing any of them is
        # not solved and not committed.
        q0r = ray_equivalent_stress(np.zeros(L.size), eL, NL, muL, JL)
        y_r = _sig_y(gpL, L)
        f0 = q0r - y_r
        f_min = ray_equivalent_stress(h_min, eL, NL, muL, JL) - _sig_y(gpL + h_min, L)
        good = ok_min & np.isfinite(f0) & (f0 >= 0.0) & np.isfinite(f_min)
        if np.any(~good):
            bad[idx[L[~good]]] = True
            live[L[~good]] = False
        # The first crossing precedes the minimum whenever f_min<0,
        # even if that negative residual is small. Solve its bracket;
        # accepting the minimum would advance past the first root.
        # A nonnegative minimum can finish only at the shared solver's
        # residual TARGET, not its looser fail-closed contract. Otherwise
        # this ray missed and the bounded next ray must continue flow.
        scale_r = np.maximum(q0r, y_r)
        hit = good & (f_min < 0.0)
        # A zero-stress/zero-yield endpoint has an exactly zero residual;
        # it needs no dimensional scale. Every positive scale is actual.
        with np.errstate(divide="ignore", invalid="ignore"):
            conv = good & ~hit & ((f_min == 0.0) | (f_min / scale_r <= 1e-10))
        miss = good & ~hit & ~conv
        at_minimum = conv | miss
        if np.any(at_minimum):
            Lm = L[at_minimum]
            minimum_increment = h_min[at_minimum, None] * NL[at_minimum]
            e_k[Lm] = _isochoric_log_strain(eL[at_minimum] - minimum_increment)
            if dep_dir is not None:
                dep_dir[Lm] += minimum_increment
        if np.any(conv):
            Lc = L[conv]
            g[Lc] = gpL[conv] + h_min[conv]
            live[Lc] = False
        if np.any(miss):
            Lm = L[miss]
            g_prev[Lm] = gpL[miss] + h_min[miss]
            rays[Lm] += 1
        if np.any(hit):
            Lh = L[hit]
            eH, NH, muH, JH, gpH = eL[hit], NL[hit], muL[hit], JL[hit], gpL[hit]

            def q_fn(
                hv: npt.NDArray[np.float64],
                eH: npt.NDArray[np.float64] = eH,
                NH: npt.NDArray[np.float64] = NH,
                muH: npt.NDArray[np.float64] = muH,
                JH: npt.NDArray[np.float64] = JH,
            ) -> npt.NDArray[np.float64]:
                return ray_equivalent_stress(hv, eH, NH, muH, JH)

            def dq_fn(
                hv: npt.NDArray[np.float64],
                eH: npt.NDArray[np.float64] = eH,
                NH: npt.NDArray[np.float64] = NH,
                muH: npt.NDArray[np.float64] = muH,
                JH: npt.NDArray[np.float64] = JH,
            ) -> npt.NDArray[np.float64]:
                return ray_stress_derivative(hv, eH, NH, muH, JH)

            def subset_q_fn(
                hv: npt.NDArray[np.float64], indices: npt.NDArray[np.int64]
            ) -> npt.NDArray[np.float64]:
                return ray_equivalent_stress(
                    hv, eH[indices], NH[indices], muH[indices], JH[indices]
                )

            h0 = np.zeros(Lh.size)
            # These start values already passed this ray's contract above.
            h = solve_j2_consistency(
                q_fn=q_fn,
                dq_fn=dq_fn,
                q0=q0r[hit],
                k0=-dq_fn(h0),
                gmax=h_min[hit],
                subset_q_fn=subset_q_fn,
                ep=ep_p[Lh] + gpH,
                y0=y_r[hit],
                dt=dt,
                A=A_p[Lh],
                B=B_p[Lh],
                n=n_p[Lh],
                C=0.0 if C_p is None else C_p[Lh],
                m=m_p[Lh],
                cap=cap_p[Lh],
                epsdot0=None if e0_p is None else e0_p[Lh],
                use_rate=use_rate,
                g_offset=gpH,
                theta_star=(None if th_p is None else th_p[Lh]),
            )
            # FAIL CLOSED on the bracket: the solver's contract is h in [0,
            # h_min]; a lane outside it is not repaired, it is not
            # committed
            viol = ~np.isfinite(h) | (h < 0.0) | (h > h_min[hit] * (1.0 + 1e-12))
            if np.any(viol):
                bad[idx[Lh[viol]]] = True
                h = np.where(viol, 0.0, h)
            e_k[Lh] = _isochoric_log_strain(eH - h[:, None] * NH)
            if dep_dir is not None:
                dep_dir[Lh] += h[:, None] * NH
            g[Lh] = gpH + h
            live[Lh] = False
    # lanes with no root within _RAYS_MAX rays are not committed
    if np.any(live):
        bad[idx[live]] = True
    if e0_p is not None:
        ln_rate_pl = jc_ln_rate(g, dt, e0_p)

    return e_k, ep_p + g, g, ln_rate_pl, dep_dir, N_first, rays


def multiplicative_update(
    *,
    F: npt.ArrayLike,
    cpinv: npt.ArrayLike,
    eqp: npt.ArrayLike,
    dt: float,
    mu: npt.ArrayLike,
    kappa: npt.ArrayLike,
    jc: JcGpParams,
    use_rate: bool,
    allow: npt.ArrayLike,
    j_comp_min: float,
    j_min: float,
    want_tensors: bool = False,
    J_vol: npt.ArrayLike | None = None,
    theta_star: npt.NDArray[np.float64] | None = None,
    J_th_bar: npt.NDArray[np.float64] | None = None,
    want_release: bool = True,
) -> MultiplicativeStep:
    """Propose one constitutive increment per point; inputs stay unchanged.

    F        (n,3,3) deformation gradient at the Gauss points, u_{n+1}
    cpinv    (n,3,3) inverse plastic right Cauchy-Green tensor Cp^-1 (not
             modified)
    eqp      (n,)    equivalent plastic strain entering the step
    mu, kappa (n,)   shear and bulk moduli per lane, positive
    jc       the per-lane Johnson-Cook card (JcGpParams)
    use_rate whether the rate term is live (the driver's any(C) and
             any(epsdot0))
    allow    (n,) bool: points where flow is permitted; excludes rigid
             projectiles and the Taylor anvil
    J_vol    (n,) the element-mean volume ratio for the pressure and the
             volumetric energy; None evaluates them point by point
             (locking)
    J_th_bar (n,) reference-weighted mean thermal volume factor, or None;
             pressure then uses J_vol/J_th_bar and its conjugate 1/J_th_bar
             factor, while the isochoric response is unchanged
    want_release whether to compute the optional return-map release
             diagnostic; False returns release_pl=None without changing the
             material state
    """
    F = np.asarray(F, dtype=float)
    cpinv = np.asarray(cpinv, dtype=float)
    eqp = np.asarray(eqp, dtype=float)
    mu = np.asarray(mu, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    allow = np.asarray(allow, dtype=bool)
    n = F.shape[0]
    from .johnson_cook import temperature_lanes

    theta_star = temperature_lanes(theta_star, n)
    if (
        F.shape != (n, 3, 3)
        or cpinv.shape != (n, 3, 3)
        or eqp.shape != (n,)
        or mu.shape != (n,)
        or kappa.shape != (n,)
        or allow.shape != (n,)
    ):
        raise ValueError(
            "multiplicative_update: inconsistent lane shapes "
            f"F{F.shape} cpinv{cpinv.shape} eqp{eqp.shape} mu{mu.shape} "
            f"kappa{kappa.shape} allow{allow.shape}"
        )
    if not (
        np.all(np.isfinite(mu))
        and np.all(mu > 0.0)
        and np.all(np.isfinite(kappa))
        and np.all(kappa > 0.0)
    ):
        raise ValueError("multiplicative_update: moduli must be finite and positive")
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError(f"multiplicative_update: dt must be finite and positive, got {dt!r}")
    eye = np.eye(3)

    # ---- the input contract on the committed state ----------------------
    finite_F = np.all(np.isfinite(F), axis=(1, 2))
    finite_cp = np.all(np.isfinite(cpinv), axis=(1, 2))
    cps = np.where(finite_cp[:, None, None], cpinv, eye)
    asym = np.max(np.abs(cps - cps.transpose(0, 2, 1)), axis=(1, 2))
    scale_cp = np.maximum(np.max(np.abs(cps), axis=(1, 2)), 1e-300)
    det_cp = determinant3(cps)
    bad = (
        ~finite_F
        | ~finite_cp
        | (asym > _SYM_TOL * scale_cp)
        | ~np.isfinite(det_cp)
        | (np.abs(det_cp - 1.0) > _DET_TOL)
        | ~np.isfinite(eqp)
        | (eqp < 0.0)
    )
    if J_vol is not None:
        Jv = np.asarray(J_vol, dtype=float)
        if Jv.shape != (n,):
            raise ValueError(f"multiplicative_update: J_vol shape {Jv.shape} for {n} lanes")
        bad |= ~np.isfinite(Jv) | (Jv <= 0.0)

    # ---- kinematics -----------------------------------------------------
    Fs = np.where(finite_F[:, None, None], F, eye)
    J = determinant3(Fs)
    # SIGNED: an inverted or collapsed point is rejected, not tolerated
    bad |= ~np.isfinite(J) | (J <= j_min)
    # the point's own volume ratio: the metric, the deviatoric stress and
    # its Cauchy conversion, the yield check -- exact, guarded only against
    # zero
    J_kin = np.maximum(np.where(np.isfinite(J), J, 1.0), j_min)
    # the element-mean one: the pressure and the volumetric energy
    if J_vol is None:
        J_reg = J_kin
    else:
        J_reg = np.where(np.isfinite(Jv) & (Jv > 0.0), Jv, 1.0)
    # ---- LEVEL 2: the thermal volumetric split --------------------------
    # F = F_e F_th F_p with F_th = J_th^(1/3) I. F_th is SPHERICAL, so the
    # isochoric part is untouched and W_dev needs no change -- only the
    # volumetric branch moves, to the ELASTIC ratio J_e = J / J_th.

    # TWO INEQUIVALENT MEANS are available and the choice matters:
    # (a) Jbar_e = sum_q w_q (J_q / J_th,q) / V_e
    #     -- the pointwise ratio, averaged
    # (b) Jbar_e = Jbar / Jbar_th
    #     -- the two means, divided
    # (b) is used, because the pressure of a mean-dilatation formulation
    # must stay ELEMENT-UNIFORM: with (b), dJbar_e/dF_q
    # = (1/Jbar_th)(w_q/V_e)Cof(F_q), so the conjugate pressure is
    # U'(Jbar_e)/Jbar_th -- one number per element.
    # (a) would make the conjugate pressure carry a pointwise 1/J_th,q and
    # the volumetric response would stop being element-uniform,
    # reintroducing what mean dilatation exists to remove.

    # Use the supplied temperature state, not a lagged dT proxy. The live
    # split return uses committed T_n; the transaction's entropy corrector
    # then refreshes pressure/energy at T_(n+1) without another plastic
    # return. The hypoelastic thermal path uses
    # thermoelastic.hypo_thermal_volume; this branch belongs to the
    # multiplicative elastic volume law.
    J_th_b = None
    if J_th_bar is not None:
        J_th_b = np.asarray(J_th_bar, dtype=float)
        if J_th_b.shape != (n,):
            raise ValueError(f"multiplicative_update: J_th_bar shape {J_th_b.shape} for {n} lanes")
        bad |= ~np.isfinite(J_th_b) | (J_th_b <= 0.0)
        # a NaN mechanical mean already condemns the element; the division
        # propagates it, so no separate poisoning is needed here.
        J_reg = J_reg / np.where(np.isfinite(J_th_b) & (J_th_b > 0.0), J_th_b, 1.0)
    b_tr = np.einsum("gij,gjk,glk->gil", Fs, cps, Fs)
    b_tr = 0.5 * (b_tr + b_tr.transpose(0, 2, 1))
    # any positive scale: the zero-mean projection below makes the split
    # exact
    bbar = b_tr * (J_kin ** (-2.0 / 3.0))[:, None, None]
    finite_b = np.all(np.isfinite(bbar), axis=(1, 2))
    bad |= ~finite_b
    bbar = np.where(finite_b[:, None, None], bbar, eye)
    w, Q = np.linalg.eigh(bbar)
    bad |= ~np.all(np.isfinite(w), axis=1) | (w[:, 0] <= _STRETCH_FLOOR)
    w = np.maximum(np.where(np.isfinite(w), w, 1.0), _STRETCH_FLOOR)
    e_tr = 0.5 * np.log(w)
    e_tr = e_tr - e_tr.mean(axis=1, keepdims=True)
    e_tr = _isochoric_log_strain(e_tr)
    _, ibar_tr, _, q_tau_tr = principal_stress(e_tr, mu)
    seq_trial = q_tau_tr / J_kin

    # ---- elastic / plastic partition ------------------------------------
    eqp_c = np.where(np.isfinite(eqp), np.maximum(eqp, 0.0), 0.0)
    # theta_star: the STEP-FROZEN homologous temperature per point, or None
    # when the adiabatic stage is off. With None the law's term3 is 1
    # whatever m is, so the athermal path is bit-for-bit untouched.
    y0 = jc_sigma_vec(
        eqp_c, None, theta_star, A=jc.A, B=jc.B, n=jc.n, C=jc.C, m=jc.m, cap=jc.eqp_cap
    )
    mask_pl = (seq_trial > y0 * (1.0 + 1e-10)) & np.isfinite(seq_trial) & allow & ~bad
    idx = np.where(mask_pl)[0]
    m_ = idx.size

    e_new = e_tr.copy()
    eqp_new = eqp_c.copy()
    dir_lag = 0.0
    n_substep = 0
    if m_:
        (returned_strain, returned_eqp, g, ln_rate_pl, dep_dir, N_first, rays) = (
            _continued_ray_return(
                e_tr,
                eqp_c,
                mu,
                J_kin,
                jc,
                idx,
                dt=dt,
                use_rate=use_rate,
                theta_star=theta_star,
                want_tensors=want_tensors,
                bad=bad,
            )
        )
        e_new[idx] = returned_strain
        eqp_new[idx] = returned_eqp

    # ---- commit ---------------------------------------------------------
    lam2_new, ibar_new, s_new, q_tau_new = principal_stress(e_new, mu)
    Sc = _spectral_tensor(Q, s_new / J_kin[:, None])
    s_dev = _sym6(Sc)
    p, U_vol, below = volumetric_law(kappa, J_reg, j_comp_min)
    if J_th_b is not None:
        # THE CONJUGACY FACTOR. Psi is U(Jbar_e) per unit reference volume
        # and dJbar_e/dF_q carries 1/Jbar_th, so the stress conjugate to it
        # is U'(Jbar_e)/Jbar_th. Without this the force is not the
        # derivative of the energy reported in the energy transfers, by
        # about 3.alpha.dT (~2% at dT = 250 K).
        p = p / np.where(np.isfinite(J_th_b) & (J_th_b > 0.0), J_th_b, 1.0)
    w_dev = _elastic_energy(e_new, mu, ibar_new)
    w_ref = U_vol + w_dev
    # Compression-preserving damage split: U+ is U where the mean J is
    # tensile; only this volumetric share is degraded by damage.
    u_plus = np.where(J_reg > 1.0, U_vol, 0.0)
    u_minus = U_vol - u_plus
    bad |= (
        ~np.all(np.isfinite(s_dev), axis=0)
        | ~np.isfinite(p)
        | ~np.isfinite(seq_trial)
        | ~np.isfinite(eqp_new)
        | ~np.isfinite(w_ref)
        | ~np.isfinite(w_dev)
        | ~np.isfinite(u_plus)
        | ~np.isfinite(u_minus)
    )
    # the metric moves only on the lanes that flowed
    cp_out = cpinv.copy()
    flowed = np.zeros(n, bool)
    if m_:
        flowed[idx] = g > 0.0
        flowed &= ~bad
    fi = np.where(flowed)[0]
    if fi.size:
        cp_new, ok = _reconstruct_plastic_metric(Fs, cpinv, Q, lam2_new, J_kin, fi)
        bad[fi[~ok]] = True
        cp_out[fi] = cp_new
    bad |= ~np.all(np.isfinite(cp_out), axis=(1, 2))
    # Invalid trial points retain incoming metric/eqp and return zero
    # stress.
    if np.any(bad):
        s_dev[:, bad] = 0.0
        p[bad] = 0.0
        seq_trial[bad] = 0.0
        eqp_new[bad] = eqp[bad]
        w_ref[bad] = 0.0
        w_dev[bad] = 0.0
        u_plus[bad] = 0.0
        u_minus[bad] = 0.0
        cp_out[bad] = cpinv[bad]
    # Plastic-result indices, counts and lag include only valid trial
    # points.
    if m_:
        keep = ~bad[idx]
        idx_r = idx[keep]
        dep_r = g[keep]
        q_r = (q_tau_new[idx] / J_kin[idx])[keep]
        rel_r = (
            _elastic_release(
                e_tr[idx], e_new[idx], mu[idx], ibar_tr[idx], ibar_new[idx], lam2_new[idx]
            )[keep]
            if want_release
            else None
        )
        ln_r = ln_rate_pl[keep] if ln_rate_pl is not None else None
        dep6 = _sym6(_spectral_tensor(Q[idx_r], dep_dir[keep])) if dep_dir is not None else None
        mask_r = np.zeros(n, bool)
        mask_r[idx_r] = True
        n_substep = int(np.count_nonzero(keep & (rays > 0)))
        N_end = _flow_normal(s_new[idx], q_tau_new[idx])
        dir_lag = float(np.max(np.abs(N_end - N_first)[keep])) if np.any(keep) else 0.0
    else:
        idx_r = np.zeros(0, int)
        dep_r = np.zeros(0)
        q_r = np.zeros(0)
        rel_r = np.zeros(0) if want_release else None
        ln_r = None
        dep6 = None
        mask_r = np.zeros(n, bool)
    e_log = _sym6(_spectral_tensor(Q, e_new)) if want_tensors else None
    return MultiplicativeStep(
        s_dev=s_dev,
        p=p,
        seq_trial=seq_trial,
        eqp=eqp_new,
        cpinv=cp_out,
        w_ref=w_ref,
        w_dev=w_dev,
        u_plus=u_plus,
        u_minus=u_minus,
        mask_pl=mask_r,
        idx_pl=idx_r,
        dep_pl=dep_r,
        q_pl=q_r,
        ln_rate_pl=ln_r,
        release_pl=rel_r,
        bad=bad,
        dir_lag=dir_lag,
        n_substep=n_substep,
        pfloor=(below & ~bad),
        e_log=e_log,
        dep6_pl=dep6,
    )


def neo_hookean_stress(
    F: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    kappa: npt.NDArray[np.float64],
    j_comp_min: float,
    j_min: float = 1e-6,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Evaluate the kernel's elastic law in closed form, lane by lane.

    ADMISSIBLE INPUT ONLY: a lane with det F at or below j_min -- an
    inverted or collapsed point -- raises; the kernel flags such a lane,
    this reference has no lane to flag it in and must not return a
    plausible stress for it. The deviatoric conversion uses the point's own
    J; only the volumetric potential has its declared compression
    continuation.
    """
    J = determinant3(np.asarray(F, dtype=float))
    if not (np.all(np.isfinite(J)) and np.all(J > j_min)):
        raise ValueError("neo_hookean_stress: det F must be finite and above j_min on every lane")
    Jk = J
    b = np.einsum("gij,gkj->gik", F, F)
    bbar = b * (Jk ** (-2.0 / 3.0))[:, None, None]
    tr = np.trace(bbar, axis1=1, axis2=2)
    dev = bbar - (tr / 3.0)[:, None, None] * np.eye(3)
    s = dev * (mu / Jk)[:, None, None]
    p, _, _ = volumetric_law(kappa, Jk, j_comp_min)
    return _sym6(s), p
