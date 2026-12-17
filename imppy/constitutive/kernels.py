"""Select the constitutive Python reference or source-stamped C++ bundle.

execution.use_cpp controls serial dispatch; MPI requires the native
backend. Law lanes and reductions are checked against their mathematical
definitions. Native 3x3 decompositions can differ from NumPy LAPACK. The
loader checks the exposed eigensolver and algebraic operators by
residual/error envelopes; it does not certify complete constitutive
trajectories or every SVD entry.

The bundle also supplies rank-local kinematics, damage and removal kernels.
Communication and global acceptance remain with their runtime owners. A
stale or missing requested extension fails closed; Python references stay
available for differential witnesses.
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import os
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from imppy.constitutive import damage as _dmg
from imppy.constitutive import energy as _en
from imppy.constitutive.hypo_return import HypoReturn, HypoVolumetric, hypo_return, hypo_volumetric
from imppy.constitutive.johnson_cook import jc_dsigma_vec, jc_plastic_work_vec, jc_sigma_vec
from imppy.constitutive.multiplicative import (
    MultiplicativeStep,
    determinant3,
    element_mean,
    element_mean_J,
    multiplicative_update,
    principal_stress,
    ray_equivalent_stress,
    ray_minimiser,
    ray_stress_derivative,
)
from imppy.constitutive.multiplicative import volumetric_law as _mult_volumetric_law
from imppy.constitutive.plastic_return import jc_ln_rate, solve_j2_consistency
from imppy.constitutive.thermoelastic import hypo_thermal_volume, native_thermal_advance
from imppy.fem import active_cells as _ac
from imppy.fem import gauss_points as _gp
from imppy.fem import kinematics as gk

if TYPE_CHECKING:
    from decimal import Decimal
    from fractions import Fraction

    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.constitutive.damage import BlockPartition, DamageResult, DamageState, ResolvedDamage
    from imppy.constitutive.hypo_return import HypoReturnEvent
    from imppy.constitutive.johnson_cook import JcGpParams

_FloatArray = npt.NDArray[np.float64]
_SVD = tuple[_FloatArray, _FloatArray, _FloatArray]
_Polar = tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray, _FloatArray]

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CPP_MODULE = "imppy.constitutive.cpp._constitutive_cpp"
# The stamp covers the C++ sources, the build definition, the float helpers
# it shares with contact, and the listed Python references. It excludes the
# fused-step coordinator references in constitutive/runtime.py,
# fem/transactions.py and reporting/validity.py.
_CPP_SOURCES = tuple(
    os.path.join(_HERE, p)
    for p in (
        "imppy/cpp/_native_layout.py",
        "imppy/cpp/native_output.cmake",
        "imppy/constitutive/cpp/__init__.py",
        "imppy/constitutive/cpp/jc.hpp",
        "imppy/constitutive/cpp/sym3.hpp",
        "imppy/constitutive/cpp/eigh_batch.hpp",
        "imppy/constitutive/cpp/svd_batch.hpp",
        "imppy/constitutive/cpp/mult.hpp",
        "imppy/constitutive/cpp/j2solve.hpp",
        "imppy/constitutive/cpp/hypo.hpp",
        "imppy/constitutive/cpp/kinematics.hpp",
        "imppy/constitutive/cpp/damage.hpp",
        "imppy/constitutive/cpp/erosion.hpp",
        "imppy/constitutive/cpp/bindings.cpp",
        "imppy/constitutive/cpp/element_operators.hpp",
        "imppy/constitutive/cpp/hypo_step.hpp",  # the fused hypo step and the verdict scans
        # the chunked step, its region and lending binding
        "imppy/constitutive/cpp/hypo_step_team.hpp",
        "imppy/constitutive/cpp/thermoelastic.hpp",
        "imppy/constitutive/thermoelastic.py",
        "imppy/constitutive/cpp/CMakeLists.txt",
        "imppy/cpp/numerics_cpp/pyfloat.hpp",
        "imppy/cpp/numerics_cpp/array_math.hpp",
        "imppy/cpp/numerics_cpp/positive_mean.hpp",
        "imppy/cpp/numerics_cpp/stress_norm.hpp",
        "imppy/constitutive/johnson_cook.py",
        "imppy/constitutive/plastic_return.py",
        "imppy/constitutive/hypo_return.py",
        "imppy/constitutive/multiplicative.py",
        "imppy/fem/kinematics.py",
        "imppy/constitutive/element_means.py",
        "imppy/constitutive/increment.py",
        "imppy/constitutive/damage.py",  # the damage domain's reference, mirrored by damage.hpp
        "imppy/fem/active_cells.py",
        "imppy/fem/gauss_points.py",
        "imppy/constitutive/energy.py",  # the erosion path's references, mirrored by erosion.hpp
        "imppy/constitutive/cpp/table_force.hpp",
        "imppy/constitutive/kernels.py",
    )
)  # holds four of the numpy references the C++ mirrors


class _HypoStepLayout:
    """Diagnostic tuple layout emitted by ``HypoStepOutput::result``.

    Counts precede up to five sampled point indices; their floating values
    occupy parallel groups. These class constants name the tuple positions
    without wrapping or copying the native results on each material step.
    """

    sample_limit = 5
    header = slice(0, 5)  # J2 failures, trace count/first, clamps, increment count
    incr_idx = header.stop
    p_count = incr_idx + sample_limit
    p_idx = p_count + 1
    trial_stress = slice(p_idx + sample_limit, p_idx + sample_limit + 6)
    return_and_damage = slice(trial_stress.stop, trial_stress.stop + 13)

    incr_K = 0
    incr_trd = incr_K + sample_limit
    p_before = incr_trd + sample_limit
    p_trd = p_before + sample_limit
    p_K = p_trd + sample_limit
    radial_seq = p_K + sample_limit


@dataclass(frozen=True, slots=True)
class ConstitutiveKernels:
    """The plasticity implementation of a run.

    Built once, never mutated.
    """

    name: str  # 'python' | 'cpp'
    source_sha256: str  # the C++ sources the extension was built from ('' for python)
    threads: int  # OpenMP threads over the lanes (1 for python)
    # --- the Johnson-Cook law lanes --------------------------------------
    jc_sigma: Callable[..., _FloatArray]  # (ep, ln_eps|None, A, B, n, C, cap) -> sigma_y
    jc_dsigma: Callable  # (ep, B, n, cap) -> d sigma_y / d ep
    jc_plastic_work: Callable  # (ep_old, dep, ln_eps|None, A, B, n, C, cap) -> work density
    jc_ln_rate: Callable  # (g, dt, epsdot0) -> ln(max(g / (dt epsdot0), 1))
    # --- the element entries and the determinants ------------------------
    element_mean: (
        Callable  # (values, weights, offsets, counts) -> the weighted element mean at every point
    )
    # (J, weights, offsets, counts, j_min) -> the element-mean J, NaN on an
    # invalid element
    element_mean_J: Callable[..., npt.NDArray[np.float64]]
    # (trD_dt, w_bbar, offsets, counts, kappa, p, p_bound,
    # thermal_dvol|None) -> HypoVolumetric
    hypo_volumetric: Callable
    # (A (n,3,3)) -> the closed-form determinant of
    # imppy/constitutive/multiplicative.py
    det3_closed: Callable
    det3_lu: Callable  # (A (n,3,3)) -> np.linalg.det (the mirrored LU)
    # --- the consistency solve and the hypo return -----------------------
    # (q0, k0, gmax, ep, y0, dt, A, B, n, C, cap, epsdot0, use_rate,
    # g_offset|None) -> g, the linear model
    solve_j2_linear: Callable[..., _FloatArray]
    hypo_return: Callable[..., HypoReturn]
    # multiplicative.multiplicative_update signature -> MultiplicativeStep;
    # native eigensolver, no trajectory certification
    multiplicative_update: Callable[..., MultiplicativeStep]
    # --- the multiplicative path's lane helpers --------------------------
    mult_principal_stress: Callable  # (e (m,3), mu) -> (lam2, ibar, s, q)
    mult_q_of: Callable  # (h, e, N, mu, J) -> q(h) / J
    mult_dq_of: Callable  # (h, e, N, mu, J) -> dq/dh
    mult_ray_minimiser: Callable  # (e, N, mu, J, g_ray) -> (h_min, valid)
    mult_volumetric: Callable  # (kappa, Jv, j_c) -> (p, U, below)
    thermoelastic_advance: Callable  # mean-dilatation entropy corrector; private local arrays
    hypo_thermal_volume: Callable  # (kappa, Jbar, Hbar, floor) -> pressure, reference potential
    mult_trial_metric: Callable[..., _FloatArray]  # (F, Cp^-1, J_kin) -> bbar (n,3,3)
    mult_assemble_stress: Callable[..., _FloatArray]  # (Q, s, J) -> Q diag(s / J) Q^T
    # --- 3x3 decompositions ----------------------------------------------
    # Loader checks and numerical qualification have distinct scopes.
    eigh3: Callable  # (A (n,3,3) symmetric) -> (w ascending (n,3), V columns (n,3,3))
    svd3: Callable[..., _SVD]  # (F (n,3,3)) -> (U, S descending, Vt)
    polar3: Callable[..., _Polar]  # (F (n,3,3)) -> (proper R, S descending, J = det F, U raw, Vt)
    # --- the Gauss-point kinematics --------------------------------------
    # (a (3 nv,) component-major, nv, elverts (n_el, maxn), gp2el (n_gp,),
    # gradN (n_gp, maxn, 3)) -> grad (n_gp, 3, 3)
    gp_gradients: Callable
    gp_deformation: Callable  # nodal displacement -> F, inverse; same gradient arithmetic
    gp_rates: Callable  # nodal velocity -> optional L, trace, Ddev; no unused full D
    gp_prepared: Callable  # joint nodal kinematics for constitutive and next-step force
    trial_stress: Callable  # six effective components -> trial/seq; zero only deleted lanes
    deformation: (
        Callable  # (grad_u, j_inv_min) -> (F, J, Finv): the sign-preserving regularised inverse
    )
    spatial_rates: Callable  # (grad_v, Finv) -> (L, D, trD, D_dev)
    rotation_increment: Callable  # (r_new, r_old, out=None) -> dR, no history commit
    trial_gn: Callable  # (dR, S_old, D_dev, mu, dt) -> the Green-Naghdi trial, symmetrised
    trial_jaumann: Callable  # (L, S_old, D_dev, mu, dt) -> the Jaumann trial, symmetrised
    deviatoric: Callable  # (S) -> S - (tr S / 3) I
    von_mises: Callable  # (S) -> sqrt(1.5 S:S)
    # --- the damage domain -----------------------------------------------
    # imppy/constitutive/damage.damage_step's signature -> DamageResult
    # (the reasons formatted from the lanes' bits)
    damage_step: Callable
    element_degradation: Callable[..., _FloatArray]  # element mean of d at every point
    element_failure: Callable[..., npt.NDArray[np.bool_]]  # per-element count predicate
    # (a, b_plus, b_minus, D, weights, blocks) -> (psi_q, Y_q)
    damaged_energy: Callable[..., tuple[npt.NDArray[np.float64], ...]]
    damage_dissip: Callable  # (weights, Y, dD) -> (sum, per lane)
    # --- the erosion and deletion path -----------------------------------
    # (act, v, j) -> (the minimum element-average det F over the existing
    # positive-volume elements, their count)
    element_J_min_parts: Callable
    elements_with_points: (
        Callable  # (point_mask, gp2el, n_el) -> the elements owning a flagged point
    )
    collapsed_points: (
        Callable  # (sigma3, J, j_abort=, sigma_abort=) -> the collapsed points, fail closed
    )
    collapse_evidence: (
        Callable  # (sigma3, J, exist|None) -> (sigma_min|None, J_min|None) over the existing points
    )
    existing_field_stats: Callable  # (exist, s6, eqp) -> (vm_max, eqp_max) over the existing points
    beyond_validity_fraction: (
        Callable  # (exist, J, j_min) -> the fraction of existing points below the validity floor
    )
    # imppy/constitutive/energy.strain_energy_points's signature -> the
    # per-point hypo energies
    strain_energy_points: Callable[..., npt.NDArray[np.float64]]
    # imppy/constitutive/energy.hyper_energy_points's signature -> the
    # per-point hyper energies
    hyper_energy_points: Callable[..., npt.NDArray[np.float64]]
    # --- the fused hypo step and the verdict scans -----------------------
    # None (the Python bundle) keeps the caller's NumPy path, which stays
    # the reference of both (ConstitutiveRuntime._hypo_step,
    # CellTransactions.check_finite_fields, ValidityHistory.eqp_crossing)
    hypo_step: Callable | None = (
        # one rank's admitted hypo constitutive step (hypo_step.hpp)
        # -> status, evidence, arrays
        None
    )
    first_nonfinite: Callable | None = (
        None  # (arrays) -> (first array holding a non-finite value, its lane) or (-1, -1)
    )
    eqp_crossing: Callable | None = (
        None  # (eqp, calib, cell activity|None, point mask|None, offsets) -> first lane or -1
    )
    # Optional native padded-cell assembly. None keeps the existing
    # FEM/NumPy route.
    table_piola_scatter: Callable | None = None
    table_internal_force: Callable | None = None
    material_increment: Callable | None = (
        None  # dimensionless cell volume/deviatoric increments and objective transport
    )
    multiplicative_workspace: Callable | None = (
        None  # private trial scratch factory; None keeps independently allocated trials
    )


def _multiplicative_workspace(
    n: int, *, want_tensors: bool = False, want_release: bool = True
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64] | None,
]:
    """Allocate transient native outputs, not plastic metric/energies."""
    return (
        np.empty((12, n)),
        np.empty((3, n), dtype=bool),
        np.empty(n) if want_release else None,
        np.empty((12, n)) if want_tensors else None,
    )


def cpp_source_sha256() -> str:
    """Return the ONE definition of the extension's stamp."""
    h = hashlib.sha256()
    for path in _CPP_SOURCES:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def python_kernels() -> ConstitutiveKernels:
    def _sigma(
        ep: npt.NDArray[np.float64],
        ln_eps: npt.NDArray[np.float64] | None,
        A: npt.NDArray[np.float64],
        B: npt.NDArray[np.float64],
        n: npt.NDArray[np.float64],
        C: npt.NDArray[np.float64],
        cap: npt.NDArray[np.float64],
        m: npt.NDArray[np.float64] | None = None,
        theta: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        from .johnson_cook import temperature_lanes

        theta = temperature_lanes(theta, len(ep))
        return jc_sigma_vec(
            ep, ln_eps, theta, A=A, B=B, n=n, C=C, m=0.0 if m is None else m, cap=cap
        )

    def _work(
        ep_old: npt.NDArray[np.float64],
        dep: npt.NDArray[np.float64],
        ln_eps: npt.NDArray[np.float64] | None,
        A: npt.NDArray[np.float64],
        B: npt.NDArray[np.float64],
        n: npt.NDArray[np.float64],
        C: npt.NDArray[np.float64],
        cap: npt.NDArray[np.float64],
        m: npt.NDArray[np.float64] | None = None,
        theta: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        from .johnson_cook import temperature_lanes

        theta = temperature_lanes(theta, len(ep_old))
        return jc_plastic_work_vec(
            ep_old, dep, ln_eps, theta, A=A, B=B, n=n, C=C, m=0.0 if m is None else m, cap=cap
        )

    def volumetric_law(
        trD_dt: npt.NDArray[np.float64],
        w_bbar: npt.NDArray[np.float64],
        offsets: npt.NDArray[np.int64],
        counts: npt.NDArray[np.int64],
        kappa: npt.NDArray[np.float64],
        p: npt.NDArray[np.float64],
        p_bound: npt.NDArray[np.float64],
        thermal_dvol: npt.ArrayLike | None = None,
    ) -> HypoVolumetric:
        return hypo_volumetric(
            trD_dt, w_bbar, offsets, counts, kappa, p, p_bound=p_bound, thermal_dvol=thermal_dvol
        )

    return ConstitutiveKernels(
        name="python",
        source_sha256="",
        threads=1,
        jc_sigma=_sigma,
        jc_dsigma=lambda ep, B, n, cap: jc_dsigma_vec(ep, B=B, n=n, cap=cap),
        jc_plastic_work=_work,
        jc_ln_rate=lambda g, dt, e0: jc_ln_rate(g, dt, e0),
        element_mean=element_mean,
        element_mean_J=element_mean_J,
        hypo_volumetric=volumetric_law,
        det3_closed=determinant3,
        det3_lu=np.linalg.det,
        solve_j2_linear=solve_j2_linear_numpy,
        hypo_return=hypo_return,
        multiplicative_update=multiplicative_update,
        mult_principal_stress=principal_stress,
        mult_q_of=ray_equivalent_stress,
        mult_dq_of=ray_stress_derivative,
        mult_ray_minimiser=ray_minimiser,
        mult_volumetric=_mult_volumetric_law,
        mult_trial_metric=trial_metric_numpy,
        mult_assemble_stress=assemble_stress_numpy,
        thermoelastic_advance=lambda law, *args: law.advance(*args),
        hypo_thermal_volume=hypo_thermal_volume,
        gp_gradients=gk.gp_gradients,
        deformation=gk.deformation,
        spatial_rates=gk.spatial_rates,
        gp_deformation=gk.gp_deformation,
        gp_rates=gk.gp_rates,
        trial_stress=gk.trial_stress,
        gp_prepared=gk.gp_prepared,
        rotation_increment=gk.rotation_increment,
        trial_gn=gk.trial_gn,
        trial_jaumann=gk.trial_jaumann,
        deviatoric=gk.deviatoric,
        von_mises=gk.von_mises,
        eigh3=lambda A, sweeps=8: np.linalg.eigh(A),
        svd3=lambda F, sweeps=10: np.linalg.svd(F),
        polar3=polar3_numpy,
        damage_step=_dmg.damage_step,
        element_degradation=_dmg.element_degradation,
        element_failure=_dmg.element_failure,
        damaged_energy=_dmg.damaged_energy,
        damage_dissip=_dmg.damage_dissip,
        element_J_min_parts=_ac.element_J_min_parts,
        elements_with_points=_ac.elements_with_points,
        collapsed_points=_gp.collapsed_points,
        collapse_evidence=_gp.collapse_evidence,
        existing_field_stats=_gp.existing_field_stats,
        beyond_validity_fraction=_gp.beyond_validity_fraction,
        strain_energy_points=_en.strain_energy_points,
        hyper_energy_points=_en.hyper_energy_points,
    )


def _linear_offset(value: npt.ArrayLike | None, shape: tuple[int, ...]) -> _FloatArray | None:
    """Use one earlier strain increment per point, or a shared value."""
    if value is None:
        return None
    offset = np.asarray(value)
    if np.iscomplexobj(offset) or (offset.shape != shape and offset.shape not in ((), (1,))):
        raise ValueError("g_offset must be real and scalar or match the point layout")
    offset = np.asarray(offset, dtype=float)
    return offset if offset.shape == shape else np.broadcast_to(offset, shape)


def solve_j2_linear_numpy(
    q0: npt.NDArray[np.float64],
    k0: npt.NDArray[np.float64],
    gmax: npt.NDArray[np.float64],
    ep: npt.NDArray[np.float64],
    y0: npt.NDArray[np.float64],
    dt: float,
    A: npt.NDArray[np.float64],
    B: npt.NDArray[np.float64],
    n: npt.NDArray[np.float64],
    C: npt.NDArray[np.float64],
    cap: npt.NDArray[np.float64],
    epsdot0: npt.NDArray[np.float64],
    use_rate: bool,
    g_offset: npt.ArrayLike | None = None,
) -> npt.NDArray[np.float64]:
    """Call solve_j2_consistency with the linear model q(g) = q0 - k0 g."""
    q0 = np.asarray(q0, dtype=float)
    k0 = np.asarray(k0, dtype=float)
    return solve_j2_consistency(
        q_fn=lambda gv: q0 - k0 * gv,
        dq_fn=lambda gv: -k0,
        q0=q0,
        k0=k0,
        gmax=gmax,
        ep=ep,
        y0=y0,
        dt=dt,
        A=A,
        B=B,
        n=n,
        C=(C if use_rate else 0.0),
        m=0.0,
        cap=cap,
        epsdot0=(epsdot0 if use_rate else None),
        use_rate=use_rate,
        g_offset=_linear_offset(g_offset, q0.shape),
    )


def trial_metric_numpy(
    F: npt.NDArray[np.float64], C: npt.NDArray[np.float64], J_kin: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return b = F Cp^-1 F^T, symmetrised, times J_kin^(-2/3)."""
    b_tr: _FloatArray = np.einsum("gij,gjk,glk->gil", F, C, F)
    b_tr = 0.5 * (b_tr + b_tr.transpose(0, 2, 1))
    return b_tr * (np.asarray(J_kin, dtype=float) ** (-2.0 / 3.0))[:, None, None]


def assemble_stress_numpy(
    Q: npt.NDArray[np.float64], s: npt.NDArray[np.float64], J: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Assemble the Cauchy stress exactly as multiplicative_update does."""
    stress: _FloatArray = np.einsum(
        "gij,gj,gkj->gik", Q, np.asarray(s, dtype=float) / np.asarray(J, dtype=float)[:, None], Q
    )
    return stress


def polar3_numpy(
    F: npt.ArrayLike, sweeps: int = 10, v_start: npt.NDArray[np.float64] | None = None
) -> _Polar:
    """Return the reference polar factor of polar_decomp_svd, verbatim.

    Raises np.linalg.LinAlgError on a non-finite F BEFORE LAPACK sees it
    (nonfinite deformation gradients are refused before factorization).
    v_start (the previous Vt, a start for the C++ Jacobi sweeps) is
    accepted and ignored: LAPACK takes no start.
    """
    F = np.asarray(F, dtype=float)
    # Reduce matrix axes directly: an empty MPI master has shape (0, 3, 3),
    # for which reshape(0, -1) cannot infer the second dimension.
    n_nonfinite = (
        int(np.count_nonzero(~np.all(np.isfinite(F), axis=(1, 2))))
        if F.ndim == 3
        else int(not np.all(np.isfinite(F)))
    )
    if n_nonfinite:
        raise np.linalg.LinAlgError(f"polar3: non-finite F on {int(n_nonfinite)} lane(s)")
    U, S, Vt = np.linalg.svd(F)
    U_raw = U.copy()
    R_arr = U @ Vt
    # the handedness sign: the closed form where |det R| >= 1/2 (a
    # converged R has |det R| = 1 and there the two agree), numpy's LU on
    # the rest (unconverged or degenerate lanes): the sign decision on each
    # lane
    dR = determinant3(R_arr)
    neg = dR < 0.0
    small = ~(np.abs(dR) >= 0.5)
    if np.any(small):
        neg[small] = np.linalg.det(R_arr[small]) < 0.0
    if np.any(neg):
        U[neg, :, -1] *= -1.0
        R_arr[neg] = U[neg] @ Vt[neg]
    J_all = determinant3(F)  # J = det F in the kinematics' closed form (mirrored in C++)
    return R_arr, S, J_all, U_raw, Vt


def _mathematical_self_test(ext: ModuleType) -> None:
    """Run setup-only coupons against equations, not other runtimes' bits.

    Rational products retain cancellation scale. Decimal references
    evaluate the JC/log laws independently; the envelopes count ordinary
    primitives and allow two-ulp elementary functions, including their
    input condition. Broad constitutive/decomposition qualification belongs
    to external tests.
    """
    import math
    from decimal import Decimal, localcontext
    from fractions import Fraction as Q

    unit = Q(1, 2**53)
    eta = Q(1, 2**1074)

    def gamma(operations: int) -> Fraction:
        nu = operations * unit
        return nu / (1 - nu)

    def array(
        value: npt.ArrayLike, shape: tuple[int, ...], name: str, *, finite: bool = True
    ) -> npt.NDArray[np.float64]:
        out = np.asarray(value)
        if out.dtype != np.float64 or out.shape != shape or (finite and not np.isfinite(out).all()):
            raise RuntimeError(name + " returned invalid shape/dtype/finite values")
        return out

    def polynomial(
        value: float, terms: list[tuple[Fraction | float, ...]], operations: int, name: str
    ) -> None:
        exact = Q(0)
        scale = Q(0)
        for factors in terms:
            product = Q(1)
            for factor in factors:
                product *= factor if isinstance(factor, Q) else Q(float(factor))
            exact += product
            scale += abs(product)
        if (
            not math.isfinite(float(value))
            or abs(Q(float(value)) - exact) > gamma(operations) * scale + (operations + 1) * eta
        ):
            raise RuntimeError(name + " violates its represented-input product bound")

    def decimal_value(value: float, reference: Decimal, operations: int, name: str) -> None:
        exact = Q(reference)
        # precision=90 reference error is negligible compared with
        # binary64; retain it explicitly rather than assuming an exact
        # decimal power.
        allowance = (
            gamma(operations) * abs(exact)
            + Q(1, 10**80) * max(abs(exact), Q(1))
            + (operations + 1) * eta
        )
        if not math.isfinite(float(value)) or abs(Q(float(value)) - exact) > allowance:
            raise RuntimeError(name + " violates its equation/rounding bound")

    def d(value: float) -> Decimal:
        return Decimal.from_float(float(value))

    with localcontext() as context:
        context.prec = 90
        ep = np.array([-0.25, 0.0, 0.0625, 0.25, 1.0, 4.0, 9.0, 2.0])
        ln = np.array([0.0, 1.0, 2.0, 4.0, 0.0, 8.0, 12.0, 0.5])
        A = np.array([3e8, 4e8, 7e8, 1.2e9, 3e8, 6e8, 9e8, 5e8])
        B = np.array([1e8, 2e8, 3e8, 4e8, 5e8, 6e8, 7e8, 2e8])
        power = np.array([0.5, 1.0, 2.0, 0.25, 0.3, 0.7, 0.5, 0.25])
        C = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.01, 0.02])
        cap = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 5.0, 1.0])
        values = array(ext.jc_sigma(ep, ln, A, B, power, C, cap), ep.shape, "jc_sigma")
        for i, value in enumerate(values):
            strain = min(max(d(ep[i]), Decimal(0)), d(cap[i]))
            exponent = d(power[i])
            hardening = strain**exponent if strain else Decimal(0)
            reference = (d(A[i]) + d(B[i]) * hardening) * (1 + d(C[i]) * d(ln[i]))
            condition = abs(exponent * strain.ln()) if strain else Decimal(0)
            decimal_value(value, reference, 32 + int(8 * condition), "jc_sigma")

    rng = np.random.default_rng(12345)
    tensors = rng.normal(size=(4, 3, 3))
    tensors = 0.5 * (tensors + tensors.transpose(0, 2, 1))
    tensors = np.concatenate((tensors, np.zeros((1, 3, 3)), np.eye(3)[None]))
    w, V = ext.eigh3(tensors)
    w = array(w, (len(tensors), 3), "eigh3 values")
    V = array(V, tensors.shape, "eigh3 vectors")
    source = tensors.astype(np.longdouble)
    vectors = V.astype(np.longdouble)
    residual = source @ vectors - vectors * w.astype(np.longdouble)[:, None, :]
    orth = vectors.transpose(0, 2, 1) @ vectors - np.eye(3, dtype=np.longdouble)
    # Three Jacobi pairs/sweep, <=256 primitives per sweep and finishing.
    envelope = float(gamma(256 * 9)) + 128 * np.finfo(np.longdouble).eps
    for a, r, o in zip(source, residual, orth):
        norm = np.sqrt(np.sum(a * a))
        if np.sqrt(np.sum(r * r)) > envelope * norm or np.sqrt(np.sum(o * o)) > envelope:
            raise RuntimeError("eigh3 violates decomposition/orthogonality bounds")

    ra, rb = rng.normal(size=(2, 4, 3, 3))
    ra[0] *= 0.0
    ra[1] *= 1e-200
    rb[1] *= 1e-200
    rotation = array(ext.rotation_increment(ra, rb), ra.shape, "rotation_increment")
    for lane in range(len(ra)):
        for i in range(3):
            for j in range(3):
                polynomial(
                    rotation[lane, i, j],
                    [(ra[lane, i, k], rb[lane, j, k]) for k in range(3)],
                    8,
                    "rotation_increment",
                )
    F, basis = rng.normal(size=(2, 4, 3, 3))
    cp = basis @ basis.transpose(0, 2, 1) + np.eye(3)
    principal = rng.normal(size=(4, 3))
    J = np.array([0.25, 0.5, 1.0, 4.0])
    metric = array(ext.mult_trial_metric(F, cp, J), F.shape, "mult_trial_metric")
    stress = array(ext.mult_assemble_stress(basis, principal, J), F.shape, "mult_assemble_stress")
    with localcontext() as context:
        context.prec = 90
        for lane in range(len(F)):
            factor = d(J[lane]) ** (-Decimal(2) / Decimal(3))
            for i in range(3):
                for j in range(3):
                    products = []
                    for p in range(3):
                        for q in range(3):
                            # Symmetrisation is a mathematical operation,
                            # not a prescribed tensor contraction
                            # association.
                            products.append(
                                Q(float(F[lane, i, p]))
                                * Q(float(cp[lane, p, q]))
                                * Q(float(F[lane, j, q]))
                                / 2
                            )
                            products.append(
                                Q(float(F[lane, j, p]))
                                * Q(float(cp[lane, p, q]))
                                * Q(float(F[lane, i, q]))
                                / 2
                            )
                    exact = sum(products, Q(0))
                    scale = sum(map(abs, products), Q(0))
                    reference = (Decimal(exact.numerator) / Decimal(exact.denominator)) * factor
                    # 27 triple products, reduction, symmetrisation and a
                    # condition-aware power; FMA/reduction trees fit as
                    # well.
                    allowance = gamma(128) * scale * Q(factor) + gamma(16) * (
                        1 + Q(abs(d(J[lane]).ln()))
                    ) * abs(Q(reference))
                    if abs(Q(float(metric[lane, i, j])) - Q(reference)) > allowance + 256 * eta:
                        raise RuntimeError("mult_trial_metric violates its tensor equation bound")
                    polynomial(
                        stress[lane, i, j],
                        [
                            (
                                Q(float(basis[lane, i, k])),
                                Q(float(principal[lane, k])) / Q(float(J[lane])),
                                Q(float(basis[lane, j, k])),
                            )
                            for k in range(3)
                        ],
                        24,
                        "mult_assemble_stress",
                    )

    counts = np.array([1, 3, 4, 6, 8], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(counts)]
    for raw in (
        np.resize(np.array([1e16, 1.0, -1e16, 2.0, -0.0, 3.0]), int(counts.sum())),
        np.linspace(-2.0, 3.0, int(counts.sum())),
    ):
        weights = np.linspace(0.5, 2.0, len(raw))
        means = array(ext.element_mean(raw, weights, offsets, counts), raw.shape, "element_mean")
        for begin, end in itertools.pairwise(offsets):
            numerator = sum(
                (Q(float(v)) * Q(float(m)) for v, m in zip(raw[begin:end], weights[begin:end])),
                Q(0),
            )
            denominator = sum((Q(float(m)) for m in weights[begin:end]), Q(0))
            scale = (
                sum(
                    (
                        abs(Q(float(v)) * Q(float(m)))
                        for v, m in zip(raw[begin:end], weights[begin:end])
                    ),
                    Q(0),
                )
                / denominator
            )
            exact = numerator / denominator
            allowance = gamma(4 * int(end - begin) + 8) * (scale + abs(exact))
            for value in means[begin:end]:
                if abs(Q(float(value)) - exact) > allowance + 32 * eta:
                    raise RuntimeError("element_mean violates its weighted-mean bound")

    increments = np.array(
        [
            0.0,
            -0.0,
            -1.0,
            1.0,
            2.0,
            1e-300,
            1e300,
            5e-324,
            np.finfo(float).max,
            np.inf,
            -np.inf,
            np.nan,
        ]
    )
    references = np.array(
        [1.0, 2.0, 1e-300, 1e300, 5e-324, np.finfo(float).max, 1.0, 2.0, 1e-300, 1.0, 1.0, 1.0]
    )
    for dt in (1e-9, 1e-300, 5e-324):
        logs = array(
            ext.jc_ln_rate(increments, dt, references), increments.shape, "jc_ln_rate", finite=False
        )
        with localcontext() as context:
            context.prec = 90
            for value, g, e0 in zip(logs, increments, references):
                if math.isinf(float(g)) and g > 0.0:
                    if not math.isinf(float(value)) or value < 0.0:
                        raise RuntimeError("jc_ln_rate lost positive infinity")
                    continue
                if not g > 0.0:
                    if value != 0.0:
                        raise RuntimeError("jc_ln_rate violates its clamped nonpositive domain")
                    continue
                lg, lt, le = d(g).ln(), d(dt).ln(), d(e0).ln()
                reference = max(lg - lt - le, Decimal(0))
                log_scale = 1 + abs(lg) + abs(lt) + abs(le)
                allowance = gamma(32) * Q(log_scale) + Q(1, 10**80)
                if (
                    not math.isfinite(float(value))
                    or value < 0.0
                    or abs(Q(float(value)) - Q(reference)) > allowance
                ):
                    raise RuntimeError("jc_ln_rate violates its independent logarithmic identity")


def _native_damage_result(
    result: tuple[npt.NDArray[Any], ...],
    omega: npt.NDArray[np.float64],
    D: npt.NDArray[np.float64],
    idx: npt.NDArray[np.int64],
    *,
    deletion: bool,
    dep: npt.NDArray[np.float64],
    q: npt.NDArray[np.float64],
    J: npt.NDArray[np.float64],
) -> DamageResult:
    """Decode native defect bits and scatter selected trials to new arrays.

    State defects precede increment, failure-strain and work defects,
    matching the reference's diagnostic order. Unselected state is retained
    unchanged.
    """
    (
        state_codes,
        selected_omega,
        selected_D,
        selected_dD,
        selected_truncated,
        increment_codes,
        failure_strain,
        triaxiality,
        reference_work,
        exponent,
    ) = result
    state_codes = np.asarray(state_codes)
    increment_codes = np.asarray(increment_codes)
    n = D.size
    reasons = []
    for bit, what in enumerate(_dmg._state_defect_names(deletion)):
        mask = (state_codes >> bit) & 1 != 0
        if np.any(mask):
            reasons.append(_dmg._state_defect_reason(mask, what, omega, D))
    bad = state_codes != 0
    for bit, what, detail in (
        (32, "with a non-finite or inadmissible increment input", dict(dep=dep, q=q, J=J)),
        (
            64,
            "with a non-positive or non-finite failure strain",
            dict(eps_f=failure_strain, eta=triaxiality),
        ),
        (
            128,
            "with a non-finite or negative post-initiation work",
            dict(w_post=reference_work, dA=exponent),
        ),
    ):
        selected_bad = (increment_codes & bit) != 0
        if np.any(selected_bad):
            _dmg._record_selected_defect(bad, reasons, idx, selected_bad, what, **detail)
    omega_new = omega.copy()
    D_new = D.copy()
    dD = np.zeros(n)
    truncated = np.zeros(n)
    omega_new[idx] = selected_omega
    D_new[idx] = selected_D
    dD[idx] = selected_dD
    truncated[idx] = selected_truncated
    return _dmg.DamageResult(
        omega=omega_new, D=D_new, dD=dD, truncated=truncated, bad=bad, reason="; ".join(reasons)
    )


def cpp_kernels(threads: int = 1) -> ConstitutiveKernels:
    """Rank-local C++ kernels, with source-stamp and reference self-checks.

    Batch sizes may differ across mesh partitions; no kernel call
    communicates.
    """
    from imppy.cpp._native_layout import verify_native_bundle

    verify_native_bundle(_CPP_MODULE, cpp_source_sha256())
    try:
        ext = importlib.import_module(_CPP_MODULE)
    except ImportError as e:
        raise RuntimeError(
            "execution.use_cpp is true but the extension "
            "imppy/constitutive/cpp/_constitutive_cpp*.so is not built: run make native,"
            f" or set the flag false (IMPY_USE_CPP=0). ({e})"
        ) from e
    want, have = cpp_source_sha256(), ext.SOURCE_SHA256
    if want != have:
        raise RuntimeError(
            "the constitutive C++ extension was built from other sources (built "
            f"{have[:12]}, on disk {want[:12]}; the stamp covers the C++ sources, the "
            "build definition and the Python reference modules): rebuild with make "
            "native. REFUSING rather than running a stale build."
        )
    _mathematical_self_test(ext)
    ext.set_threads(int(threads))

    def as_float(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return np.asarray(values, dtype=float)

    def as_contiguous_float(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return np.ascontiguousarray(values, dtype=float)

    def volumetric_law(
        trD_dt: npt.ArrayLike,
        w_bbar: npt.ArrayLike,
        offsets: npt.NDArray[np.int64],
        counts: npt.NDArray[np.int64],
        kappa: npt.ArrayLike,
        p: npt.ArrayLike,
        p_bound: npt.ArrayLike,
        thermal_dvol: npt.ArrayLike | None = None,
    ) -> HypoVolumetric:
        t, K, mean_stress_increment, pn, n_clamp = ext.hypo_volumetric(
            np.asarray(trD_dt, dtype=float),
            np.asarray(w_bbar, dtype=float),
            offsets,
            counts,
            np.asarray(kappa, dtype=float),
            np.asarray(p, dtype=float),
            np.asarray(p_bound, dtype=float),
            None if thermal_dvol is None else np.asarray(thermal_dvol, dtype=float),
        )
        return HypoVolumetric(
            volumetric_strain_increment=t,
            bulk_modulus=K,
            mean_stress_increment=mean_stress_increment,
            p=pn,
            n_clamp=int(n_clamp),
        )

    def _solve_linear(
        q0: npt.NDArray[np.float64],
        k0: npt.NDArray[np.float64],
        gmax: npt.NDArray[np.float64],
        ep: npt.NDArray[np.float64],
        y0: npt.NDArray[np.float64],
        dt: float,
        A: npt.NDArray[np.float64],
        B: npt.NDArray[np.float64],
        n: npt.NDArray[np.float64],
        C: npt.NDArray[np.float64],
        cap: npt.NDArray[np.float64],
        epsdot0: npt.NDArray[np.float64],
        use_rate: bool,
        g_offset: npt.ArrayLike | None = None,
    ) -> npt.NDArray[np.float64]:
        q0, k0, gmax, ep, y0 = (
            as_float(q0),
            as_float(k0),
            as_float(gmax),
            as_float(ep),
            as_float(y0),
        )
        dt = float(dt)
        A, B, n = as_float(A), as_float(B), as_float(n)
        rate_coefficient = as_float(C) if use_rate else np.zeros_like(q0)
        cap = as_float(cap)
        # Both disabled rate columns are read-only native inputs.
        reference_rate = as_float(epsdot0) if use_rate else rate_coefficient
        increment: _FloatArray = ext.solve_j2_linear(
            q0,
            k0,
            gmax,
            ep,
            y0,
            dt,
            A,
            B,
            n,
            rate_coefficient,
            cap,
            reference_rate,
            bool(use_rate),
            _linear_offset(g_offset, q0.shape),
        )
        return increment

    def _hypo_return(
        s_trial: npt.NDArray[np.float64],
        seq: npt.NDArray[np.float64],
        eqp: npt.NDArray[np.float64],
        mu: npt.NDArray[np.float64],
        allow: npt.ArrayLike,
        active: npt.ArrayLike,
        *,
        dt: float,
        use_rate: bool,
        jc: JcGpParams,
        theta_star: npt.NDArray[np.float64] | None = None,
    ) -> HypoReturn:
        (seq_o, eqp_o, scale_o, scale_pre, dep_o, work_o, s_new, mask_o, yield_o, max_dep, ev) = (
            ext.hypo_return(
                as_float(s_trial),
                as_float(seq),
                as_float(eqp),
                as_float(mu),
                np.asarray(allow, dtype=bool),
                np.asarray(active, dtype=bool),
                float(dt),
                bool(use_rate),
                as_float(jc.A),
                as_float(jc.B),
                as_float(jc.n),
                as_float(jc.C),
                as_float(jc.eqp_cap),
                as_float(jc.epsdot0),
                as_float(jc.m),
                None if theta_star is None else as_float(theta_star),
            )
        )
        mask = np.asarray(mask_o, dtype=bool)
        events: list[HypoReturnEvent] = []
        ev = np.asarray(ev)
        sub = np.where(mask)[0]
        nf = ev[sub, 0] == 1
        if np.any(nf):
            j = int(np.argmax(nf))
            events.append(
                ("radial_return_nonfinite", j, int(nf.sum()), float(max(seq_o[sub[j]], 1e-12)))
            )
        for bit, name in ((1, "v_scale"), (2, "v_eqp")):
            flagged = (ev[:, 1] & bit) != 0
            if np.any(flagged):
                events.append(
                    ("sanitize_nonfinite", int(np.argmax(flagged)), int(flagged.sum()), name)
                )
                break
        return HypoReturn(
            seq=seq_o,
            eqp=eqp_o,
            scale=scale_o,
            dep=dep_o,
            work_density=work_o,
            s_new=s_new,
            mask_pl=mask,
            scale_pl=np.asarray(scale_pre)[mask],
            yield_pl=np.asarray(yield_o)[mask],
            max_dep=float(max_dep),
            events=tuple(events),
        )

    def _mult_update(
        *,
        F: npt.NDArray[np.float64],
        cpinv: npt.NDArray[np.float64],
        eqp: npt.NDArray[np.float64],
        dt: float,
        mu: npt.NDArray[Any],
        kappa: npt.NDArray[np.float64],
        jc: JcGpParams,
        use_rate: bool,
        allow: npt.NDArray[np.bool_],
        j_comp_min: float,
        j_min: float,
        want_tensors: bool = False,
        J_vol: npt.NDArray[np.float64] | None = None,
        _eig: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None,
        _finv: npt.NDArray[np.float64] | None = None,
        theta_star: npt.NDArray[np.float64] | None = None,
        J_th_bar: npt.NDArray[np.float64] | None = None,
        want_release: bool = True,
        _workspace: tuple[npt.NDArray[Any] | None, ...] | None = None,
    ) -> MultiplicativeStep:
        (
            s_dev,
            p,
            seq,
            eqp_o,
            cp,
            w_ref,
            w_dev,
            u_plus,
            u_minus,
            mask,
            bad,
            pfl,
            dep,
            q,
            ln,
            rel,
            rays,
            lag,
            dep6,
            elog,
            _,
        ) = ext.multiplicative_update(
            F,
            cpinv,
            eqp,
            float(dt),
            mu,
            kappa,
            jc.A,
            jc.B,
            jc.n,
            jc.C,
            jc.eqp_cap,
            jc.epsdot0,
            bool(use_rate),
            allow,
            float(j_comp_min),
            float(j_min),
            bool(want_tensors),
            J_vol,
            None if _eig is None else _eig[0],
            None if _eig is None else _eig[1],
            _finv,
            jc.m,
            theta_star,
            J_th_bar,
            bool(want_release),
            _workspace,
        )
        mask = np.asarray(mask, dtype=bool)
        idx = np.where(mask)[0]
        dir_lag = (
            float(lag)
            if _workspace is not None
            else (float(np.max(np.asarray(lag)[idx])) if idx.size else 0.0)
        )
        n_substep = (
            int(rays)
            if _workspace is not None
            else int(np.count_nonzero(mask & (np.asarray(rays) > 0)))
        )
        return MultiplicativeStep(
            s_dev=s_dev,
            p=p,
            seq_trial=seq,
            eqp=eqp_o,
            cpinv=cp,
            w_ref=w_ref,
            w_dev=w_dev,
            u_plus=u_plus,
            u_minus=u_minus,
            mask_pl=mask,
            idx_pl=idx,
            dep_pl=np.asarray(dep)[idx],
            q_pl=np.asarray(q)[idx],
            ln_rate_pl=(np.asarray(ln)[idx] if use_rate else None),
            release_pl=(np.asarray(rel)[idx] if want_release else None),
            bad=np.asarray(bad, dtype=bool),
            dir_lag=dir_lag,
            n_substep=n_substep,
            pfloor=np.asarray(pfl, dtype=bool),
            e_log=(np.asarray(elog) if want_tensors else None),
            dep6_pl=(np.asarray(dep6)[:, idx] if want_tensors else None),
        )

    def _svd3(F: npt.NDArray[np.float64], sweeps: int = 10) -> _SVD:
        try:
            factors: _SVD = ext.svd3(np.asarray(F, dtype=float), int(sweeps))
            return factors
        except ValueError as error:
            if str(error).startswith("svd3: "):
                raise np.linalg.LinAlgError(str(error)) from None
            raise

    def _polar3(
        F: npt.ArrayLike, sweeps: int = 10, v_start: npt.NDArray[np.float64] | None = None
    ) -> _Polar:
        # the reference's failure class (np.linalg.svd raises LinAlgError
        # on a non-finite F, and imppy/fem/gauss_points.polar_decomp_svd
        # recovers per point on exactly that class): the extension refuses
        # this rank's batch with a ValueError, mapped here. MPI agreement
        # belongs to the calling owner, not to the rank-local extension.
        try:
            F = np.asarray(F, dtype=float)
            factors: _Polar = ext.polar3(F, int(sweeps), v_start)
            return factors
        except ValueError as e:
            if str(e).startswith("polar3: "):
                raise np.linalg.LinAlgError(str(e)) from None
            raise

    # --- the damage domain -----------------------------------------------
    # The reference's validation and messages, the extension's lanes.
    def _damage_step(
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
        ln_rate_strength: npt.NDArray[np.float64],
        theta_star: npt.NDArray[np.float64] | None = None,
    ) -> DamageResult:
        material, (omega, D), idx, selected, temperature = _dmg._prepare_damage_step(
            params, state, idx, dt, (dep, ep_old, q, p, J, ln_rate_strength), theta_star
        )
        dep, ep_old, q, p, J, strength_rate = selected
        result = ext.damage_step(
            as_contiguous_float(omega),
            as_contiguous_float(D),
            np.ascontiguousarray(idx, dtype=np.int64),
            as_contiguous_float(dep),
            as_contiguous_float(ep_old),
            as_contiguous_float(q),
            as_contiguous_float(p),
            as_contiguous_float(J),
            None if strength_rate is None else as_contiguous_float(strength_rate),
            float(dt),
            bool(material.deletion),
            as_contiguous_float(material.D1),
            as_contiguous_float(material.D2),
            as_contiguous_float(material.D3),
            as_contiguous_float(material.D4),
            as_contiguous_float(material.D5),
            as_contiguous_float(material.epsdot0),
            np.ascontiguousarray(material.rate_law, dtype=np.int64),
            as_contiguous_float(material.g_f),
            as_contiguous_float(material.h_e),
            as_contiguous_float(material.A),
            as_contiguous_float(material.B),
            as_contiguous_float(material.n_hard),
            as_contiguous_float(material.C),
            as_contiguous_float(material.eqp_cap),
            as_contiguous_float(material.m),
            None if temperature is None else as_contiguous_float(temperature),
        )
        return _native_damage_result(
            result, omega, D, idx, deletion=material.deletion, dep=dep, q=q, J=J
        )

    def _block_mean(
        values: npt.ArrayLike, weights: npt.NDArray[np.float64], blocks: BlockPartition, what: str
    ) -> npt.NDArray[np.float64]:
        w = _dmg._check_weights(weights, blocks, what)
        mean: _FloatArray
        mean, first_zero = ext.damage_block_mean(
            np.ascontiguousarray(values, dtype=float),
            np.ascontiguousarray(w),
            blocks.offsets,
            blocks.counts,
        )
        if first_zero >= 0:
            raise ValueError(f"block mean: element {int(first_zero)} has zero total weight")
        return mean

    def _element_degradation(
        d: npt.ArrayLike, weights: npt.NDArray[np.float64], blocks: BlockPartition
    ) -> npt.NDArray[np.float64]:
        d = np.asarray(d, dtype=float)
        _dmg._check_degradation(d, blocks, "element degradation: d")
        return _block_mean(d, weights, blocks, "block mean")

    def _element_failure(
        failed: npt.NDArray[np.bool_],
        blocks: BlockPartition,
        *,
        min_failed_points: str | int | np.integer | npt.NDArray[np.integer] = "all",
    ) -> npt.NDArray[np.bool_]:
        fl = _dmg._check_failed_points(failed, blocks)
        required = _dmg.element_failure_thresholds(min_failed_points, blocks.counts)
        return np.asarray(
            ext.damage_element_failure(
                np.ascontiguousarray(fl), blocks.offsets, blocks.counts, required
            ),
            dtype=bool,
        )

    def _damaged_energy(
        a: npt.NDArray[np.float64],
        b_plus: npt.NDArray[np.float64],
        b_minus: npt.NDArray[np.float64],
        D: npt.ArrayLike,
        weights: npt.NDArray[np.float64],
        blocks: BlockPartition,
    ) -> tuple[npt.NDArray[np.float64], ...]:
        w = _dmg._check_weights(weights, blocks, "damaged energy")
        D = np.asarray(D, dtype=float)
        parts = []
        for name, v in (("a", a), ("b_plus", b_plus), ("b_minus", b_minus)):
            v = _dmg._check_energy_density(v, blocks, name)
            parts.append(np.ascontiguousarray(v))
        _dmg._check_degradation(D, blocks, "damaged energy: D")
        psi, Y, first_zero = ext.damage_damaged_energy(
            parts[0],
            parts[1],
            parts[2],
            np.ascontiguousarray(D),
            np.ascontiguousarray(w),
            blocks.offsets,
            blocks.counts,
        )
        if first_zero >= 0:
            raise ValueError(f"block mean: element {int(first_zero)} has zero total weight")
        return psi, Y

    def _damage_dissipation(
        weights: npt.NDArray[np.float64], Y: npt.ArrayLike, dD: npt.ArrayLike
    ) -> tuple[float, npt.NDArray[np.float64]]:
        w, Y, dD = _dmg._check_dissipation_inputs(weights, Y, dD)
        per = ext.damage_dissip(
            np.ascontiguousarray(w), np.ascontiguousarray(Y), np.ascontiguousarray(dD)
        )
        return float(np.asarray(per).sum()), per  # the sum: the reference's own numpy reduction

    # --- the erosion and deletion path -----------------------------------
    # The reference's contracts, the extension's lanes and reductions.
    def _element_J_min_parts(
        arr_act: npt.NDArray[np.float64],
        v_arr: npt.NDArray[np.float64],
        j_arr: npt.NDArray[np.float64],
    ) -> tuple[float, int]:
        a = as_contiguous_float(arr_act)
        m, n = ext.element_J_min_parts(a, as_contiguous_float(v_arr), as_contiguous_float(j_arr))
        # A zero count can mean empty (+inf) or invalid activity (-inf).
        return float(m), int(n)

    def _elements_with_points(
        point_mask: npt.ArrayLike, gp2el: npt.NDArray[np.int64], n_el: int
    ) -> npt.NDArray[np.bool_]:
        pm = np.ascontiguousarray(np.asarray(point_mask, dtype=bool))
        # The binding owns integer admission. Casting first would silently
        # truncate floating indices that the Python reference refuses.
        return np.asarray(ext.elements_with_points(pm, gp2el, int(n_el)), dtype=bool)

    def _collapsed_points(
        sigma3: npt.NDArray[np.float64],
        J: npt.NDArray[np.float64],
        *,
        j_abort: float,
        sigma_abort: float,
    ) -> npt.NDArray[np.bool_]:
        s = as_contiguous_float(sigma3)
        return np.asarray(
            ext.collapsed_points(s, as_contiguous_float(J), float(j_abort), float(sigma_abort)),
            dtype=bool,
        )

    def _collapse_evidence(
        sigma3: npt.NDArray[np.float64],
        J: npt.NDArray[np.float64],
        exist: npt.ArrayLike | None = None,
    ) -> tuple[float | None, ...]:
        s = as_contiguous_float(sigma3)
        smin, jmin, n = ext.collapse_evidence(
            s,
            as_contiguous_float(J),
            None if exist is None else np.ascontiguousarray(np.asarray(exist, dtype=bool)),
        )
        return (None, None) if n == 0 else (float(smin), float(jmin))

    def _existing_field_stats(
        exist: npt.ArrayLike, s6: tuple[npt.NDArray[np.float64], ...], eqp: npt.NDArray[np.float64]
    ) -> tuple[float, ...]:
        ex = np.ascontiguousarray(np.asarray(exist, dtype=bool))
        vm, em, _n = ext.existing_field_stats(
            ex, *[as_contiguous_float(c) for c in s6], as_contiguous_float(eqp)
        )
        return float(vm), float(em)

    def _beyond_validity_fraction(
        exist: npt.ArrayLike, J: npt.NDArray[np.float64], j_min: float
    ) -> float:
        ex = np.ascontiguousarray(np.asarray(exist, dtype=bool))
        nb, ne = ext.beyond_validity_parts(ex, as_contiguous_float(J), float(j_min))
        return 0.0 if ne == 0 else float(nb) / ne

    def _energy_factors(
        d: _FloatArray | None, dbar: _FloatArray | None, shape: tuple[int, ...]
    ) -> tuple[_FloatArray | None, _FloatArray | None]:
        pair = _en._degradation_pair(d, dbar, shape)
        if pair is None:
            return None, None
        point, mean = pair
        return as_contiguous_float(point), as_contiguous_float(mean)

    def _strain_energy_points(
        weight_gp: npt.NDArray[Any],
        p_arr: npt.NDArray[np.float64],
        s_arrs: tuple[npt.NDArray[np.float64], ...],
        *,
        kappa_gp: npt.NDArray[np.float64],
        mu_gp: npt.NDArray[np.float64],
        mgp_diag: npt.NDArray[np.float64],
        gp_J: npt.NDArray[np.float64] | None,
        d: npt.NDArray[np.float64] | None = None,
        dbar: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        w = as_contiguous_float(weight_gp)
        energy: _FloatArray = ext.strain_energy_points(
            w,
            as_contiguous_float(p_arr),
            *[as_contiguous_float(c) for c in s_arrs],
            as_contiguous_float(kappa_gp),
            as_contiguous_float(mu_gp),
            as_contiguous_float(mgp_diag),
            None if gp_J is None else as_contiguous_float(gp_J),
            *_energy_factors(d, dbar, w.shape),
        )
        return energy

    def _hyper_energy_points(
        weight_gp: npt.NDArray[Any],
        mgp_diag: npt.NDArray[np.float64],
        *,
        w_ref: npt.NDArray[np.float64],
        w_dev: npt.NDArray[np.float64],
        u_plus: npt.NDArray[np.float64],
        u_minus: npt.NDArray[np.float64],
        d: npt.NDArray[np.float64] | None = None,
        dbar: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        w = as_contiguous_float(weight_gp)
        energy: _FloatArray = ext.hyper_energy_points(
            w,
            as_contiguous_float(mgp_diag),
            as_contiguous_float(w_ref),
            as_contiguous_float(w_dev),
            as_contiguous_float(u_plus),
            as_contiguous_float(u_minus),
            *_energy_factors(d, dbar, w.shape),
        )
        return energy

    return ConstitutiveKernels(
        name="cpp",
        source_sha256=have,
        threads=int(threads),
        jc_sigma=ext.jc_sigma,
        jc_dsigma=ext.jc_dsigma,
        jc_plastic_work=ext.jc_plastic_work,
        jc_ln_rate=ext.jc_ln_rate,
        element_mean=lambda v, w, o, c: ext.element_mean(
            np.asarray(v, dtype=float), np.asarray(w, dtype=float), o, c
        ),
        element_mean_J=lambda J, w, o, c, jm: ext.element_mean_J(
            np.asarray(J, dtype=float), np.asarray(w, dtype=float), o, c, float(jm)
        ),
        hypo_volumetric=volumetric_law,
        det3_closed=ext.det3_closed,
        det3_lu=ext.det3_lu,
        solve_j2_linear=_solve_linear,
        hypo_return=_hypo_return,
        multiplicative_update=_mult_update,
        multiplicative_workspace=_multiplicative_workspace,
        mult_principal_stress=ext.mult_principal_stress,
        mult_q_of=ext.mult_q_of,
        mult_dq_of=ext.mult_dq_of,
        mult_ray_minimiser=ext.mult_ray_minimiser,
        mult_volumetric=ext.mult_volumetric,
        thermoelastic_advance=lambda law, *args: native_thermal_advance(ext, law, *args),
        hypo_thermal_volume=ext.hypo_thermal_volume,
        mult_trial_metric=ext.mult_trial_metric,
        mult_assemble_stress=ext.mult_assemble_stress,
        gp_gradients=ext.gp_gradients,
        deformation=ext.deformation,
        spatial_rates=ext.spatial_rates,
        gp_deformation=ext.gp_deformation,
        gp_rates=ext.gp_rates,
        trial_stress=ext.trial_stress,
        gp_prepared=ext.gp_prepared,
        rotation_increment=ext.rotation_increment,
        trial_gn=ext.trial_gn,
        trial_jaumann=ext.trial_jaumann,
        deviatoric=ext.deviatoric,
        von_mises=ext.von_mises,
        eigh3=ext.eigh3,
        svd3=_svd3,
        polar3=_polar3,
        damage_step=_damage_step,
        element_degradation=_element_degradation,
        element_failure=_element_failure,
        damaged_energy=_damaged_energy,
        damage_dissip=_damage_dissipation,
        element_J_min_parts=_element_J_min_parts,
        elements_with_points=_elements_with_points,
        collapsed_points=_collapsed_points,
        collapse_evidence=_collapse_evidence,
        existing_field_stats=_existing_field_stats,
        beyond_validity_fraction=_beyond_validity_fraction,
        strain_energy_points=_strain_energy_points,
        hyper_energy_points=_hyper_energy_points,
        hypo_step=ext.hypo_step,
        first_nonfinite=ext.first_nonfinite,
        eqp_crossing=ext.eqp_crossing,
        material_increment=ext.material_increment,
        table_piola_scatter=ext.table_piola_scatter,
        table_internal_force=ext.table_internal_force,
    )


def select_constitutive_kernels(
    cfg: Config, *, comm: Intracomm | None = None
) -> ConstitutiveKernels:
    """Select locally, or agree startup on an explicit communicator."""
    from imppy.mpi.distributed import select_rank_local_kernels

    return select_rank_local_kernels(
        cfg,
        lambda: (
            cpp_kernels(threads=int(cfg.output.threads))
            if cfg.kernels.use_cpp
            else python_kernels()
        ),
        "constitutive",
        comm=comm,
    )
