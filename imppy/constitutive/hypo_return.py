"""Hypoelastic material-point kernels: B-bar pressure, J2 radial return.

hypo_volumetric projects tr(D) dt with current-volume weights, applies the
compressive pressure floor and counts pressure clamps. hypo_return uses the
shared Johnson-Cook consistency solver and returns stress, plastic strain,
work density and first-invalid-lane evidence without mutating its inputs.

ConstitutiveRuntime owns FEM kinematics, state writes, global evidence and
energy booking. The shared damage domain follows the effective-stress
corrector. Python and native kernels implement the same material-point
equations and report their own validity evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from imppy.constitutive.johnson_cook import jc_plastic_work_vec, jc_sigma_vec, temperature_lanes
from imppy.constitutive.plastic_return import jc_ln_rate, solve_j2_consistency

if TYPE_CHECKING:
    from imppy.constitutive.johnson_cook import JcGpParams

    HypoReturnEvent = tuple[str, int, int, float | str]


@dataclass(frozen=True, slots=True)
class HypoVolumetric:
    """B-bar volumetric update, with tension-positive mean Cauchy stress.

    The projected volumetric strain increment is dimensionless.
    bulk_modulus and mean_stress_increment are in Pa. The latter is the
    pre-clamp product K*delta_e_v; p contains the updated stress after the
    compressive clamp. Each array has one entry per integration point.
    """

    volumetric_strain_increment: np.ndarray
    bulk_modulus: np.ndarray
    mean_stress_increment: np.ndarray
    p: np.ndarray
    n_clamp: int  # number of points where the clamp engaged


@dataclass(frozen=True, slots=True)
class HypoReturn:
    """Uncommitted J2 return; caller owns acceptance and history writes.

    Stresses are effective Cauchy stresses [Pa], before damage degradation.
    eqp and dep are dimensionless equivalent plastic strain and its
    increment. The six stress components use (11,22,33,12,23,13), with
    tensorial shear. seq retains the trial equivalent stress; s_new is the
    returned deviator. work_density is undegraded plastic work per current
    volume [J/m^3]. Sanitised arrays may accompany failure evidence in
    events; the caller must check it before accepting a trial.
    Radial-return event indices refer to the plastic subset; sanitisation
    event indices refer to the full batch.
    """

    seq: np.ndarray  # (n,) the trial equivalent stress, floored at zero (the stored field)
    eqp: np.ndarray  # (n,) the equivalent plastic strain after the step, sanitised
    scale: (
        np.ndarray
    )  # (n,) returned equivalent stress / seq_trial, 1 off the plastic set, sanitised
    dep: np.ndarray  # (n,) proposed equivalent plastic strain increment, 0 off the plastic set
    work_density: (
        np.ndarray
    )  # (n,) JC plastic work per current volume; runtime applies J and reference weights
    s_new: (
        np.ndarray
    )  # (6, n) the returned deviatoric stress, scale * s_trial, deviatoric to roundoff
    mask_pl: np.ndarray  # (n,) bool, the plastic set
    scale_pl: np.ndarray  # (m,) the scaling on the plastic set (the kink diagnostic's argument)
    yield_pl: np.ndarray  # (m,) the static yield on the plastic set
    max_dep: float  # the largest increment of the step
    events: tuple[HypoReturnEvent, ...]  # kind, check-specific index, count, detail


def check_bbar_conservation(
    before: npt.NDArray[np.float64],
    projected: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.int64],
) -> None:
    """Reject loss of a cell's weighted integral, allowing only roundoff.

    A signed integral can vanish through cancellation. Scale the residual
    by absolute terms instead, independently per element. The gamma bound
    covers the products, both reductions, division and residual
    subtraction; eight operations per lane plus sixteen overhead operations
    is conservative for both the NumPy and native reduction schedules.
    Called only at startup.
    """
    if not len(before):
        return
    starts = np.asarray(offsets[:-1], dtype=int)
    counts = np.diff(offsets)
    residual = np.add.reduceat((projected - before) * weights, starts)
    scale = np.add.reduceat(np.abs(before * weights) + np.abs(projected * weights), starts)
    neps = (8.0 * counts + 16.0) * np.finfo(float).eps
    bound = (neps / (1.0 - neps)) * scale + (8 * counts + 16) * np.nextafter(0.0, 1.0)
    if (
        not np.all(np.isfinite(residual))
        or not np.all(np.isfinite(scale))
        or np.any(np.abs(residual) > bound)
    ):
        raise RuntimeError("B-bar projection does not preserve element volume integral of trD")


def hypo_volumetric(
    trD_dt: npt.ArrayLike,
    w_bbar: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    kappa: npt.NDArray[np.float64],
    p: npt.ArrayLike,
    *,
    p_bound: npt.NDArray[np.float64],
    thermal_dvol: npt.ArrayLike | None = None,
) -> HypoVolumetric:
    """Project a volumetric increment and update the mean Cauchy stress.

    `trD_dt` is a dimensionless increment per point; the caller has already
    zeroed nonfinite entries and recorded their evidence. This routine
    forms its B-bar element mean using `w_bbar`, the current point volumes
    (reference weights times the floored J). `p` is the incoming mean
    stress [Pa], positive in tension. The caller supplies the compressive
    bound `p_bound = kappa * ln(j_comp_min) / j_comp_min` [Pa].

    `thermal_dvol` optionally supplies the pointwise thermal strain
    increment 3 alpha dT. Subtract it before projection so mechanical and
    thermal strain enter pressure through the same element mean. At fixed
    mechanical strain, heating lowers p towards compression. This
    increment-based reference input is separate from the production thermal
    hydrostat, which uses committed volume and temperature state.
    """
    trD_dt = np.asarray(trD_dt, dtype=float)
    if thermal_dvol is not None:
        trD_dt = trD_dt - np.asarray(thermal_dvol, dtype=float)
    from .element_means import positive_block_mean

    volumetric_strain_increment = positive_block_mean(trD_dt, w_bbar, offsets, counts)
    bulk_modulus = kappa.copy()
    mean_stress_increment = bulk_modulus * volumetric_strain_increment
    p_new = np.asarray(p, dtype=float) + mean_stress_increment
    n_clamp = int(np.count_nonzero(p_new < p_bound))
    p_new = np.maximum(p_new, p_bound)
    return HypoVolumetric(
        volumetric_strain_increment=volumetric_strain_increment,
        bulk_modulus=bulk_modulus,
        mean_stress_increment=mean_stress_increment,
        p=p_new,
        n_clamp=n_clamp,
    )


def hypo_return(
    s_trial: npt.NDArray[np.float64],
    seq: npt.NDArray[np.float64],
    eqp: npt.NDArray[np.float64],
    mu: npt.NDArray[np.float64],
    allow: npt.NDArray[np.bool_],
    active: npt.NDArray[np.bool_],
    *,
    dt: float,
    use_rate: bool,
    jc: JcGpParams,
    theta_star: npt.NDArray[np.float64] | None = None,
) -> HypoReturn:
    """Run the J2 radial return with the Johnson-Cook law on every point.

    s_trial (6, n) the SANITISED trial deviatoric stress (not modified),
    seq (n,) the projected trial equivalent stress, eqp (n,) the plastic
    strain before the step, mu (n,), allow (n,) the points admitted to flow
    (active and neither rigid nor the Taylor anvil), active (n,) the points
    whose non-finite state is evidence, jc the per-point card (A, B, n, C,
    m, epsdot0, eqp_cap). The return map runs on the undamaged material:
    the effective stress is what it returns, and the damage domain degrades
    it afterwards.
    """
    n = seq.shape[0]
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("hypo_return: dt must be finite and positive")
    mu = np.asarray(mu, dtype=float)
    if mu.shape != (n,) or not np.all(np.isfinite(mu) & (mu > 0.0)):
        raise ValueError("hypo_return: mu must be matching finite positive point values")
    theta_star = temperature_lanes(theta_star, n)
    v_seq = np.maximum(np.asarray(seq, dtype=float), 0.0)
    eqp_input = np.asarray(eqp, dtype=float)
    invalid_history = ~np.isfinite(eqp_input) | (eqp_input < 0.0)
    v_eqp = np.maximum(eqp_input, 0.0)
    v_scale = np.ones(n, dtype=float)
    events: list[HypoReturnEvent] = []

    # ----- elastic/plastic partition ----- theta_star is the STEP-FROZEN
    # homologous temperature per point, or None when the adiabatic stage is
    # off -- and with None the law's term3 is 1 whatever m is, so the
    # athermal path is untouched.
    yield_el = jc_sigma_vec(
        v_eqp, None, theta_star, A=jc.A, B=jc.B, n=jc.n, C=jc.C, m=jc.m, cap=jc.eqp_cap
    )
    invalid_yield = ~np.isfinite(yield_el) | (yield_el < 0.0)
    # Preserve existing invalid-history evidence priority when both fail.
    v_scale[invalid_yield & ~invalid_history] = np.nan
    mask_pl = (v_seq > yield_el * (1.0 + 1e-10)) & np.isfinite(v_seq) & np.isfinite(v_eqp)
    mask_pl &= allow & ~invalid_yield
    max_dep = 0.0
    dep_full = np.zeros(n)
    _work_density_full = np.zeros(n)
    scale_pl = np.zeros(0)
    y_pl = np.zeros(0)

    if np.any(mask_pl):
        # Admission already proves a positive finite trial stress. A fixed
        # stress floor would change the material equation under a unit
        # change.
        seq_pl = v_seq[mask_pl]
        ep_pl = v_eqp[mask_pl]
        y_pl = yield_el[mask_pl]
        denom_pl = 3.0 * mu[mask_pl]
        A_pl = jc.A[mask_pl]
        B_pl = jc.B[mask_pl]
        n_pl = jc.n[mask_pl]
        C_pl = jc.C[mask_pl] if use_rate else 0.0
        # The thermal exponent is the card's now; term3 stays 1 wherever
        # theta_star is None, so this is inert until the stage is armed.
        m_pl = jc.m[mask_pl]
        th_pl = None if theta_star is None else np.asarray(theta_star)[mask_pl]
        cap_pl = jc.eqp_cap[mask_pl]
        epsdot0_pl = jc.epsdot0[mask_pl] if use_rate else None

        gmax = seq_pl / denom_pl
        dep_pl = solve_j2_consistency(
            q_fn=lambda gv: seq_pl - denom_pl * gv,
            subset_q_fn=lambda gv, indices: seq_pl[indices] - denom_pl[indices] * gv,
            dq_fn=lambda gv: -denom_pl,
            q0=seq_pl,
            k0=denom_pl,
            gmax=gmax,
            ep=ep_pl,
            y0=y_pl,
            dt=dt,
            A=A_pl,
            B=B_pl,
            n=n_pl,
            C=C_pl,
            m=m_pl,
            cap=cap_pl,
            epsdot0=epsdot0_pl,
            use_rate=use_rate,
            theta_star=th_pl,
        )

        ep_new = ep_pl + dep_pl
        if not np.all(np.isfinite(ep_new)):
            _nf = np.where(~np.isfinite(ep_new))[0]
            events.append(
                ("radial_return_nonfinite", int(_nf[0]), int(_nf.size), float(seq_pl[_nf[0]]))
            )
            # Keep the nonfinite value for the existing evidence-first
            # sanitizer below; do not hide an overflowing committed
            # history.

        # Publish the increment solved by consistency. Reconstructing it
        # from a rounded yield/scale loses tiny roots and amplifies the
        # final residual by the hardening slope. Stress, history, rate and
        # work now all refer to this same increment.
        sig_new = np.maximum(seq_pl - denom_pl * dep_pl, 0.0)
        scale_pl = np.clip(sig_new / seq_pl, 0.0, 1.0)
        v_scale[mask_pl] = scale_pl
        v_eqp[mask_pl] = np.maximum(ep_new, 0.0)
        dep_full[mask_pl] = dep_pl
        max_dep = float(dep_pl.max())

        if epsdot0_pl is not None:
            _ln_pd_work = jc_ln_rate(dep_pl, dt, epsdot0_pl)
        else:
            _ln_pd_work = None
        _work_density = jc_plastic_work_vec(
            ep_pl, dep_pl, _ln_pd_work, th_pl, A=A_pl, B=B_pl, n=n_pl, C=C_pl, m=m_pl, cap=cap_pl
        )
        _work_density_full[mask_pl] = _work_density
        # (the energy sum, its weights and its non-finite evidence stay in
        # the driver)

    # ----- sanitise the state (the sanitizing block: evidence first, then
    # the clip) -----
    for _nm, _arr in (("v_scale", v_scale), ("v_eqp", v_eqp)):
        _badm = active & ~np.isfinite(_arr)
        if _nm == "v_eqp":
            _badm |= active & invalid_history
        if np.any(_badm):
            events.append(("sanitize_nonfinite", int(np.where(_badm)[0][0]), int(_badm.sum()), _nm))
            break
    np.nan_to_num(v_scale, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
    np.clip(v_scale, 0.0, 1.0, out=v_scale)
    # A hardening cap belongs to the material law, not accumulated history.
    # Retain the bounded forensic fallback only for reported invalid lanes.
    np.nan_to_num(v_eqp, copy=False, nan=0.0, posinf=1e3, neginf=0.0)
    np.maximum(v_eqp, 0.0, out=v_eqp)

    # ----- the returned deviatoric stress: s_new = scale * s_trial,
    # deviatoric -----
    s_new = np.asarray(s_trial, dtype=float) * v_scale
    tr_s = (s_new[0] + s_new[1] + s_new[2]) / 3.0
    s_new[0] -= tr_s
    s_new[1] -= tr_s
    s_new[2] -= tr_s

    return HypoReturn(
        seq=v_seq,
        eqp=v_eqp,
        scale=v_scale,
        dep=dep_full,
        work_density=_work_density_full,
        s_new=s_new,
        mask_pl=mask_pl,
        scale_pl=scale_pl,
        yield_pl=y_pl,
        max_dep=max_dep,
        events=tuple(events),
    )
