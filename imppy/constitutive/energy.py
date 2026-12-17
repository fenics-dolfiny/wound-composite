"""Recoverable material energy and booked energy channels.

Hypo energy is a quadratic stress-based approximation, integrated in
current volume; hyper energy uses the returned stored-energy density per
reference volume. ConstitutiveRuntime and accepted-step deletion pricing
share these kernels with different activity/selection weights.

EnergyTransfers owns produced balance channels. Reporting reads them
without mutating physical state or double-booking attributed shares.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(slots=True)
class EnergyTransfers:
    """Booked energy channels and associated pressure/kink evidence.

    Mutable per-run state, written during accepted updates. plastic is the
    constitutive work sum, published as plast_work. The balance-derived
    internal_work_remainder is a different quantity; matching it is not an
    independent validation of the return map.

    Removed internal and kinetic energy are separate removal channels, not
    dissipation. plastic_plate/plastic_bullet share plastic; the three
    removed-internal shares belong to removed_internal. hourglass and
    strain_rate_viscosity share artif. Adding these shares to their totals
    again would double-count them. Distortion-control, kinematic-contact
    and corner-force work have their own balance channels.

    Pressure events count affected points; steps count distinct engaged
    steps. The constitutive runtime agrees evidence globally before
    terminal reporting.
    """

    plastic: float = 0.0  # plastic work with previously accepted damage degradation [J]
    plastic_plate: float = 0.0  # the plate points' share of plastic [J]
    plastic_bullet: float = 0.0  # the bullet points' share of plastic [J]
    damage: float = 0.0  # recoverable energy released by damage, sum w Y dD [J]
    removed_internal: float = (
        0.0  # recoverable energy that left with deleted elements, with their last-interval work [J]
    )
    # removed_internal by the criterion that removed the cell [J]: shares
    # of it, never added to it again. damage = the failed-point count;
    # collapse = the staged GP collapse; geometric = the staged whole-cell
    # J erosion INCLUDING the eroded bullet folds (the deletion counts
    # report the folds apart, this share does not); Each is globally summed
    # at booking; the three add up to removed_internal to rounding
    # (removed_internal keeps its own arithmetic).
    removed_damage: float = 0.0
    removed_collapse: float = 0.0
    removed_geometric: float = 0.0
    removed_kinetic: float = 0.0  # kinetic energy that left with their mass [J]
    # Contact spring storage released by material deletion [J], accounted
    # separately from artificial work. Includes released master pairs,
    # transferred tangential springs and held carriers whose owner was
    # removed.
    removed_contact: float = 0.0
    damage_truncated: float = (
        0.0  # fracture energy failed points did not dissipate [J]: a counter, not a balance term
    )
    thermal_exchange: float = (
        0.0  # Level 2: change of caloric/coupling energy minus heat already in dissipation
    )
    dc: float = 0.0  # signed distortion-control work
    fric: float = 0.0  # contact friction
    visc: float = 0.0  # bulk viscosity
    damp: float = 0.0  # contact damping
    artif: float = 0.0  # artificial/hourglass
    # shares of artif reported apart [J], never added to it again:
    # hourglass = the one-point element's hourglass work ('viscous'; the
    # trapezoid of the hourglass force under 'physical' and of the wedges'
    # viscous force under 'material'). strain_rate_viscosity is the
    # optional regularization.enable_strain_rate_viscosity stress
    # (full/higher integration).
    hourglass: float = 0.0
    strain_rate_viscosity: float = 0.0
    kc: float = 0.0  # kinematic-contact arrest (signed, exact)
    # Signed force-level corner-control work, booked by the deferred
    # trapezoidal rule and folded into numerical_work
    # wherever the dc and kc work channels are accumulated.
    corner_force: float = 0.0  # force-level distortion control

    # Gross injection evidence, not extra energy transfers. Powers have
    # already been globally integrated; these counters must not be summed
    # again in MPI.
    bulk_injection: float = 0.0
    strain_rate_viscosity_injection: float = 0.0
    hourglass_injection: float = 0.0
    numerical_nonfinite: int = 0

    pclamp_events: int = 0  # pressure regularization (hypo clamp, hyper floor): GP events
    pclamp_steps: int = 0  # pressure regularization: steps engaged
    kink_total: float = 0.0  # elastic/plastic kink, debug.kink_diagnostic only
    kink_warned: bool = False  # one-shot latch on the kink warning print


# History-row groups of EnergyTransfers: group -> key -> field. Each field
# appears once. The first five entries contain disjoint balance
# contributions. shares, energy_injection, counts and diagnostics are
# attribution or monitoring; they are not added to those totals a second
# time.
PUBLISHED_GROUPS = {
    "dissipation": {"plastic": "plastic", "damage": "damage", "friction": "fric"},
    "viscous_dissip": {"bulk_viscosity": "visc", "contact_damping": "damp"},
    "artificial_work": {
        "algorithmic": "artif",
        "distortion_control": "dc",
        "kinematic_contact": "kc",
        "corner_force": "corner_force",
    },
    "removed_energy": {
        "internal": "removed_internal",
        "kinetic": "removed_kinetic",
        "contact": "removed_contact",
    },
    "thermal_exchange": "thermal_exchange",
    "shares": {
        "plastic": {"plate": "plastic_plate", "bullet": "plastic_bullet"},
        "removed_internal": {
            "damage": "removed_damage",
            "collapse": "removed_collapse",
            "geometric": "removed_geometric",
        },
        "algorithmic": {"hourglass": "hourglass", "strain_rate_viscosity": "strain_rate_viscosity"},
    },
    "energy_injection": {
        "bulk_viscosity": "bulk_injection",
        "strain_rate_viscosity": "strain_rate_viscosity_injection",
        "hourglass": "hourglass_injection",
    },
    "counts": {
        "nonfinite_increments": "numerical_nonfinite",
        "pressure_regularization_points": "pclamp_events",
        "pressure_regularization_steps": "pclamp_steps",
    },
    "diagnostics": {
        "damage_truncated": "damage_truncated",
        "kink": "kink_total",
        "kink_warned": "kink_warned",
    },
}


def published(transfers: EnergyTransfers) -> dict:
    """Return one record's history-row groups; values are booked fields."""

    def build(spec: str | dict[str, Any]) -> Any:
        return (
            getattr(transfers, spec)
            if isinstance(spec, str)
            else {key: build(sub) for key, sub in spec.items()}
        )

    return build(PUBLISHED_GROUPS)  # type: ignore[no-any-return]


def current_volume_weights(
    gp_J: npt.ArrayLike | None, included: npt.ArrayLike
) -> float | npt.NDArray[np.float64]:
    """Reject inadmissible included points before forming energy weights.

    Removed/staged points may retain a finite inverted forensic geometry;
    their zero weight carries no material energy. None denotes the
    reference state before the first metric evaluation.
    """
    if gp_J is None:
        return 1.0
    J = np.asarray(gp_J)
    mask = np.asarray(included) != 0
    if J.shape != mask.shape or J.dtype.kind not in "fiu":
        raise ValueError("hypo energy: Jacobian must be a real array matching the point layout")
    if np.any(mask & (~np.isfinite(J) | (J <= 0.0))):
        raise ValueError("hypo energy: included Jacobian must be finite and positive")
    return np.where(mask, J, 0.0)


def _scaled_square_energy(
    stress: npt.NDArray[np.float64],
    modulus: npt.NDArray[np.float64],
    coefficient: float,
    *factors: float | npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.intc]]:
    """Exceptional positive products, scaled BEFORE square and division."""
    value, exponent = np.frexp(stress)
    denominator, power = np.frexp(modulus)
    value = coefficient * value * value / denominator
    exponent = 2 * exponent - power
    for factor in factors:
        mantissa, power = np.frexp(factor)
        value *= mantissa
        exponent += power
    value, power = np.frexp(value)
    return value, exponent + power


def _sum_scaled_energy(
    terms: Sequence[tuple[npt.NDArray[np.float64], npt.NDArray[np.intc]]],
) -> npt.NDArray[np.float64]:
    """Sum nonnegative mantissa/exponent terms before final rounding."""
    sentinel = np.iinfo(np.int32).min
    largest: npt.NDArray[np.intc] = np.max(
        np.stack([np.where(value != 0.0, exponent, sentinel) for value, exponent in terms]), axis=0
    )
    largest = np.where(largest == sentinel, 0, largest)
    total = np.zeros_like(terms[0][0])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for value, exponent in terms:
            total += np.ldexp(value, exponent - largest)
        return np.ldexp(total, largest)


def hypo_energy_densities(
    p: npt.NDArray[np.float64],
    stress: Sequence[npt.NDArray[np.float64]],
    kappa: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    gp_J: npt.NDArray[np.float64] | None,
    included: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Undamaged reference densities a,b+,b- for the damage derivative.

    Keep the release producer's ordinary association. Unlike integrated
    energy, these densities contain no quadrature/activity/degradation
    factor. Excluded lanes carry exactly zero and are masked before any
    arithmetic.
    """
    included = np.asarray(included, dtype=bool)
    p, kappa, mu = (np.asarray(a) for a in (p, kappa, mu))
    stress = tuple(np.asarray(a) for a in stress)
    if (
        included.ndim != 1
        or len(stress) != 6
        or any(a.shape != included.shape or np.iscomplexobj(a) for a in (p, kappa, mu, *stress))
    ):
        raise ValueError("hypo release requires six matching real point stress channels")
    if np.any(
        included & (~np.isfinite(kappa) | (kappa <= 0.0) | ~np.isfinite(mu) | (mu <= 0.0))
    ) or any(np.any(included & ~np.isfinite(a)) for a in (p, *stress)):
        raise ValueError("hypo release requires finite included stresses and positive moduli")
    J = current_volume_weights(gp_J, included)
    if not np.all(included):
        p = np.where(included, p, 0.0)
        stress = tuple(np.where(included, a, 0.0) for a in stress)
        kappa, mu = np.where(included, kappa, 1.0), np.where(included, mu, 1.0)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        squares = [a * a for a in stress]
        ss = squares[0] + squares[1] + squares[2] + 2.0 * (squares[3] + squares[4] + squares[5])
        dev_numerator = J * ss
        a = dev_numerator / (4.0 * mu)
        p_plus, p_minus = np.maximum(p, 0.0), np.minimum(p, 0.0)
        plus_square, minus_square = p_plus * p_plus, p_minus * p_minus
        plus_numerator = J * 0.5 * plus_square
        minus_numerator = J * 0.5 * minus_square
        b_plus = plus_numerator / kappa
        b_minus = minus_numerator / kappa
        denominator = 4.0 * mu
    tiny = np.finfo(float).tiny
    recover = included & (
        ~np.isfinite(a) | ~np.isfinite(b_plus) | ~np.isfinite(b_minus) | ~np.isfinite(denominator)
    )
    for value, numerator in (
        (ss, dev_numerator),
        (plus_square, plus_numerator),
        (minus_square, minus_numerator),
    ):
        recover |= (
            included & (value != 0.0) & ((np.abs(numerator) < tiny) | ~np.isfinite(numerator))
        )
    for value, square in zip((*stress, p_plus, p_minus), (*squares, plus_square, minus_square)):
        recover |= included & (value != 0.0) & ((square < tiny) | ~np.isfinite(square))
    for density in (a, b_plus, b_minus):
        recover |= included & (density != 0.0) & (np.abs(density) < tiny)
    if np.any(recover):
        take_J = np.asarray(J)[recover] if np.ndim(J) else J
        a[recover] = _sum_scaled_energy(
            [
                _scaled_square_energy(value[recover], mu[recover], 0.25 if i < 3 else 0.5, take_J)
                for i, value in enumerate(stress)
            ]
        )
        b_plus[recover] = _sum_scaled_energy(
            [_scaled_square_energy(p_plus[recover], kappa[recover], 0.5, take_J)]
        )
        b_minus[recover] = _sum_scaled_energy(
            [_scaled_square_energy(p_minus[recover], kappa[recover], 0.5, take_J)]
        )
    for density in (a, b_plus, b_minus):
        density[~included] = 0.0
    return a, b_plus, b_minus


def _degradation_pair(
    d: npt.NDArray[np.float64] | None,
    dbar: npt.NDArray[np.float64] | None,
    shape: tuple[int, ...],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Check point and mean degradation before conversion.

    Each kernel checks the numerical range on included points only.
    """
    if d is None and dbar is None:
        return None
    if d is None or dbar is None:
        raise ValueError("energy requires both d and dbar or neither")
    point, mean = np.asarray(d), np.asarray(dbar)
    if (
        point.shape != shape
        or mean.shape != shape
        or np.iscomplexobj(point)
        or np.iscomplexobj(mean)
    ):
        raise ValueError("energy requires real d and dbar arrays matching the point layout")
    return point, mean


def strain_energy_points(
    weight_gp: npt.NDArray[np.float64],
    p_arr: npt.NDArray[np.float64],
    s_arrs: Sequence[npt.NDArray[np.float64]],
    *,
    kappa_gp: npt.NDArray[np.float64],
    mu_gp: npt.NDArray[np.float64],
    mgp_diag: npt.NDArray[np.float64],
    gp_J: npt.NDArray[np.float64] | None,
    d: npt.NDArray[np.float64] | None = None,
    dbar: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Per-point strain energy [J] weighted by `weight_gp`.

        W_vol = p^2 / (2 K)        W_dev = s:s / (4 mu)

    integrated with reference quadrature volumes times the current J.
    `weight_gp` is a dimensionless activity/selection factor, not a mass.
    With damage (`d` = 1 - D per point and `dbar` its element mean, both
    given), the damaged energy is d W_dev + dbar W_vol+ + W_vol-, with
    W_vol+ the part with p > 0 (tension positive), W_vol- the rest; without
    them the expression is the undamaged one, unchanged bit for bit. `gp_J`
    is det(F) per GP from the kinematics, or None before the first
    evaluation. These densities are per current volume, so the reference
    volumes in `mgp_diag` must be multiplied by J. Omitting J misweights
    the energy wherever the volume changes.

    Hypoelasticity has NO unique path-independent stored potential, so this
    is an APPROXIMATE state function, not one exactly conjugate to the
    finite-step stress power. work_split_residual reports this combined
    accounting residual. Its closed-level maximum now has an independent
    relative-energy budget; see docs/imppy/output.md and
    docs/imppy/theory.md for the energy-accounting scope. This is not a
    test of constitutive non-conjugacy alone.

    The caller reduces these contributions and rejects non-finite totals
    with strain_energy_from_points, providing its own diagnostic context.
    """
    if len(s_arrs) != 6:
        raise ValueError("hypo energy: six stress channels required")
    arrays = tuple(np.asarray(v) for v in (weight_gp, p_arr, *s_arrs, kappa_gp, mu_gp, mgp_diag))
    shape = arrays[0].shape
    if len(shape) != 1 or any(a.shape != shape or np.iscomplexobj(a) for a in arrays):
        raise ValueError("hypo energy: matching real point arrays required")
    weight_gp, p_arr, *rest = tuple(np.asarray(a, dtype=float) for a in arrays)
    s_arrs = rest[:6]
    kappa_gp, mu_gp, mgp_diag = rest[6:]
    included = weight_gp != 0.0
    if (
        np.any(~np.isfinite(weight_gp) | (weight_gp < 0.0))
        or np.any(~np.isfinite(mgp_diag) | (mgp_diag < 0.0))
        or np.any(
            included
            & (~np.isfinite(kappa_gp) | (kappa_gp <= 0.0) | ~np.isfinite(mu_gp) | (mu_gp <= 0.0))
        )
        or any(np.any(included & ~np.isfinite(a)) for a in (p_arr, *s_arrs))
    ):
        raise ValueError(
            "hypo energy: included stresses/moduli must be finite with positive moduli"
        )
    _Jw = current_volume_weights(gp_J, weight_gp)
    degradation = _degradation_pair(d, dbar, shape)
    if degradation is not None:
        point, mean = degradation
        if np.any(
            included
            & (
                ~np.isfinite(point)
                | (point < 0.0)
                | (point > 1.0)
                | ~np.isfinite(mean)
                | (mean < 0.0)
                | (mean > 1.0)
            )
        ):
            raise ValueError("hypo energy: included degradation must lie in [0,1]")
    if not np.all(included):
        p_arr = np.where(included, p_arr, 0.0)
        s_arrs = [np.where(included, a, 0.0) for a in s_arrs]
        kappa_gp, mu_gp = np.where(included, kappa_gp, 1.0), np.where(included, mu_gp, 1.0)
        if degradation is not None:
            point, mean = np.where(included, point, 0.0), np.where(included, mean, 0.0)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        squares = [a * a for a in (p_arr, *s_arrs)]
        W_vol_gp = 0.5 * squares[0] / kappa_gp
        s_norm_sq = (
            squares[1] + squares[2] + squares[3] + 2.0 * (squares[4] + squares[5] + squares[6])
        )
        W_dev_gp = s_norm_sq / (4.0 * mu_gp)
        if degradation is None:
            density = W_vol_gp + W_dev_gp
        else:
            W_vol_plus = np.where(p_arr > 0.0, W_vol_gp, 0.0)
            density = point * W_dev_gp + mean * W_vol_plus + (W_vol_gp - W_vol_plus)
        W_total_gp = weight_gp * density
        partial = W_total_gp * mgp_diag
        result: npt.NDArray[np.float64] = partial * _Jw
    tiny = np.finfo(float).tiny
    loaded = p_arr != 0.0
    for value in s_arrs:
        loaded |= value != 0.0
    exceptional = included & (
        ~np.isfinite(result)
        | ((result == 0.0) & loaded)
        | ((density > 0.0) & (density < tiny))
        | ((np.abs(W_total_gp) > 0.0) & (np.abs(W_total_gp) < tiny))
        | ((np.abs(partial) > 0.0) & (np.abs(partial) < tiny))
    )
    for value, square in zip((p_arr, *s_arrs), squares):
        exceptional |= included & (value != 0.0) & ((square < tiny) | ~np.isfinite(square))
    with np.errstate(over="ignore"):
        exceptional |= included & ~np.isfinite(4.0 * mu_gp)
    if np.any(exceptional):

        def take(a: float | npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]:
            return np.asarray(a)[exceptional] if np.ndim(a) else a

        common = (weight_gp[exceptional], mgp_diag[exceptional], take(_Jw))
        bulk_damage = (
            1.0
            if degradation is None
            else np.where(p_arr[exceptional] > 0.0, mean[exceptional], 1.0)
        )
        dev_damage = 1.0 if degradation is None else point[exceptional]
        terms = [
            _scaled_square_energy(
                p_arr[exceptional], kappa_gp[exceptional], 0.5, *common, bulk_damage
            )
        ]
        terms.extend(
            _scaled_square_energy(
                a[exceptional], mu_gp[exceptional], 0.25 if i < 3 else 0.5, *common, dev_damage
            )
            for i, a in enumerate(s_arrs)
        )
        result[exceptional] = _sum_scaled_energy(terms)
    result[~included] = 0.0
    return result


def strain_energy_from_points(pts: npt.ArrayLike, err: str) -> float:
    """Sum per-point energies in NumPy order; reject non-finite totals.

    The selected constitutive backend forms the point contributions.
    """
    val = float(np.sum(pts))
    if not np.isfinite(val):
        raise FloatingPointError(err)
    return val


def _scaled_linear_energy(
    density: npt.NDArray[np.float64], *factors: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.intc]]:
    """Return a signed weighted density with no intermediate rounding."""
    value, exponent = np.frexp(density)
    for factor in factors:
        mantissa, power = np.frexp(factor)
        value *= mantissa
        exponent += power
    value, power = np.frexp(value)
    return value, exponent + power


def _sum_scaled_linear_energy(
    terms: Sequence[tuple[npt.NDArray[np.float64], npt.NDArray[np.intc]]],
) -> npt.NDArray[np.float64]:
    """Add signed scaled terms in order, renormalizing each sum."""
    value, exponent = terms[0]
    sentinel = np.iinfo(np.int32).min
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for other, power in terms[1:]:
            common = np.maximum(
                np.where(value != 0.0, exponent, sentinel), np.where(other != 0.0, power, sentinel)
            )
            common = np.where(common == sentinel, 0, common)
            value = np.ldexp(value, exponent - common) + np.ldexp(other, power - common)
            value, shift = np.frexp(value)
            exponent = common + shift
        return np.ldexp(value, exponent)


def hyper_energy_points(
    weight_gp: npt.NDArray[np.float64],
    mgp_diag: npt.NDArray[np.float64],
    *,
    w_ref: npt.NDArray[np.float64],
    w_dev: npt.NDArray[np.float64],
    u_plus: npt.NDArray[np.float64],
    u_minus: npt.NDArray[np.float64],
    d: npt.NDArray[np.float64] | None = None,
    dbar: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Integrate hyper stored energy [J] per point in reference volume.

    The reference quadrature weights need no additional J. With d = 1-D and
    element-mean dbar, density = d W_dev + dbar U_plus + U_minus; without
    damage, use w_ref. ConstitutiveRuntime shares this kernel for totals
    and removal. Excluded history is ignored before arithmetic. Included
    consumed fields must be finite; finite signed rounding residues are not
    clipped. Ordinary multiplication order is retained, with exponent
    scaling only after actual intermediate range loss. The caller rejects a
    genuinely nonfinite total.
    """
    degradation = _degradation_pair(d, dbar, np.shape(weight_gp))
    supplied = (
        (weight_gp, mgp_diag, w_ref)
        if degradation is None
        else (weight_gp, mgp_diag, w_dev, u_plus, u_minus, *degradation)
    )
    arrays = tuple(np.asarray(a) for a in supplied)
    shape = arrays[0].shape
    if len(shape) != 1 or any(a.shape != shape or np.iscomplexobj(a) for a in arrays):
        raise ValueError("hyper energy: matching real point arrays required")
    arrays = tuple(np.asarray(a, dtype=float) for a in arrays)
    weight_gp, mgp_diag = arrays[:2]
    if np.any(~np.isfinite(weight_gp) | (weight_gp < 0.0)) or np.any(
        ~np.isfinite(mgp_diag) | (mgp_diag < 0.0)
    ):
        raise ValueError("hyper energy: weights must be finite and nonnegative")
    included = weight_gp != 0.0
    if any(np.any(included & ~np.isfinite(a)) for a in arrays[2:]):
        raise ValueError("hyper energy: included consumed fields must be finite")
    if degradation is not None and (
        np.any(included & ((arrays[-2] < 0.0) | (arrays[-2] > 1.0)))
        or np.any(included & ((arrays[-1] < 0.0) | (arrays[-1] > 1.0)))
    ):
        raise ValueError("hyper energy: included degradation must lie in [0,1]")
    values = (
        tuple(np.where(included, a, 0.0) for a in arrays[2:])
        if not np.all(included)
        else arrays[2:]
    )
    tiny = np.finfo(float).tiny
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if degradation is None:
            (dens,) = values
            recover = np.zeros(shape, dtype=bool)
        else:
            w_dev, u_plus, u_minus, point, mean = values
            dev, plus = point * w_dev, mean * u_plus
            dens = dev + plus + u_minus
            recover = ((point != 0.0) & (w_dev != 0.0) & (np.abs(dev) < tiny)) | (
                (mean != 0.0) & (u_plus != 0.0) & (np.abs(plus) < tiny)
            )
        partial = weight_gp * dens
        result: npt.NDArray[np.float64] = partial * mgp_diag
    recover |= included & (
        ~np.isfinite(dens)
        | ~np.isfinite(partial)
        | ~np.isfinite(result)
        | ((dens != 0.0) & (np.abs(partial) < tiny))
        | ((partial != 0.0) & (mgp_diag != 0.0) & (np.abs(result) < tiny))
    )
    if np.any(recover):
        common = weight_gp[recover], mgp_diag[recover]
        if degradation is None:
            terms = [_scaled_linear_energy(dens[recover], *common)]
        else:
            terms = [
                _scaled_linear_energy(w_dev[recover], *common, point[recover]),
                _scaled_linear_energy(u_plus[recover], *common, mean[recover]),
                _scaled_linear_energy(u_minus[recover], *common),
            ]
        result[recover] = _sum_scaled_linear_energy(terms)
    result[~included] = 0.0
    return result
