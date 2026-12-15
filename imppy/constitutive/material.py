"""Reusable, rank-local J2 material trials over the selected kernel bundle.

No mesh, field evaluator, MPI, history publication or energy-transfer
record is owned here. A trial reads old state and returns private
arrays/evidence. The caller chooses acceptance and copies/replaces history
explicitly. Evaluating the same trial twice must not advance plastic strain
twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from imppy.constitutive.hypo_return import HypoReturn
    from imppy.constitutive.johnson_cook import JcGpParams
    from imppy.constitutive.kernels import ConstitutiveKernels
    from imppy.constitutive.multiplicative import MultiplicativeStep


@dataclass(frozen=True, slots=True)
class J2Material:
    """Johnson-Cook J2 on material-point batches with optional temperature.

    mu/kappa and stresses are Pa, dt seconds, F/Cp^-1/EQP dimensionless.
    Six-component stresses use (11,22,33,12,23,13), tensorial shear.
    Parameter arrays are borrowed, never copied or modified. Their lifetime
    and synchronization belong to the caller. Rebuild on point-layout
    changes. Empty local batches are valid. Backend selection remains with
    Config and select_constitutive_kernels; this object never overrides
    that selection.
    """

    kernels: ConstitutiveKernels
    mu: npt.NDArray[np.float64]
    kappa: npt.NDArray[np.float64]
    strength: JcGpParams
    j_comp_min: float
    j_min: float

    def __post_init__(self) -> None:
        shape = np.shape(self.mu)
        if len(shape) != 1 or np.shape(self.kappa) != shape:
            raise ValueError("material moduli must be matching one-dimensional point arrays")
        for name, values in (("mu", self.mu), ("kappa", self.kappa)):
            if not np.all(np.isfinite(values) & (np.asarray(values) > 0.0)):
                raise ValueError(f"material {name} must be finite and positive")
        for name in ("A", "B", "n", "C", "m", "epsdot0"):
            values = np.asarray(getattr(self.strength, name))
            if values.shape != shape:
                raise ValueError(f"material strength.{name} must match the point layout")
            positive = name in ("n", "epsdot0")
            if not np.all(np.isfinite(values) & ((values > 0.0) if positive else (values >= 0.0))):
                bound = "positive" if positive else "nonnegative"
                raise ValueError(f"material strength.{name} must be finite and {bound}")
        cap = np.asarray(self.strength.eqp_cap)
        if cap.shape != shape:
            raise ValueError("material strength.eqp_cap must match the point layout")
        if not np.all((cap > 0.0) & (np.isfinite(cap) | np.isposinf(cap))):
            raise ValueError(
                "material strength.eqp_cap must be positive; +inf means unbounded hardening"
            )
        if not (
            np.isfinite(self.j_min)
            and np.isfinite(self.j_comp_min)
            and 0 < self.j_min < self.j_comp_min
        ):
            raise ValueError("material requires finite 0 < j_min < j_comp_min")

    def _check_trial(
        self, dt: float, **points: npt.NDArray[np.float64] | npt.NDArray[np.bool_]
    ) -> None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("material trial requires finite dt > 0")
        for name, value in points.items():
            if np.shape(value) != np.shape(self.mu):
                raise ValueError(f"material {name} must match the point layout")

    def yield_stress(
        self,
        eqp: npt.NDArray[np.float64],
        ln_rate: npt.ArrayLike | None = None,
        *,
        theta_star: npt.ArrayLike | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return the yield stress read-only; ln_rate is regularized."""
        if np.shape(eqp) != np.shape(self.mu) or (
            ln_rate is not None and np.shape(ln_rate) != np.shape(self.mu)
        ):
            raise ValueError("yield inputs must match the point layout")
        jc = self.strength
        from .johnson_cook import temperature_lanes

        theta_star = temperature_lanes(theta_star, len(self.mu))
        return self.kernels.jc_sigma(
            eqp, ln_rate, jc.A, jc.B, jc.n, jc.C, jc.eqp_cap, m=jc.m, theta=theta_star
        )

    def hypo_trial(
        self,
        stress: npt.NDArray[np.float64],
        equivalent: npt.NDArray[np.float64],
        eqp: npt.NDArray[np.float64],
        allow: npt.NDArray[np.bool_],
        active: npt.NDArray[np.bool_],
        *,
        dt: float,
        use_rate: bool,
        theta_star: npt.NDArray[np.float64] | None = None,
    ) -> HypoReturn:
        """Correct a sanitized objective trial stress without publishing.

        Kinematics/objective prediction and element B-bar pressure are
        explicit caller inputs/operations, not hidden independent-point
        assumptions. stress has shape (6, n); the other point inputs have
        shape (n,). allow selects points permitted to flow; active selects
        points whose invalid state must be reported. work_density is
        undegraded plastic work per current volume [J/m^3]. events retains
        invalid-point evidence; sanitised fallback values do not make those
        points acceptable.
        """
        self._check_trial(dt, equivalent=equivalent, eqp=eqp, allow=allow, active=active)
        if np.shape(stress) != (6, len(self.mu)):
            raise ValueError("hypo trial stress must have shape (6, points)")
        return self.kernels.hypo_return(
            stress,
            equivalent,
            eqp,
            self.mu,
            allow,
            active,
            dt=dt,
            use_rate=use_rate,
            jc=self.strength,
            theta_star=theta_star,
        )

    def multiplicative_trial(
        self,
        F: npt.NDArray[np.float64],
        cpinv: npt.NDArray[np.float64],
        eqp: npt.NDArray[np.float64],
        allow: npt.NDArray[np.bool_],
        *,
        dt: float,
        use_rate: bool,
        volumetric_j: npt.NDArray[np.float64],
        store_tensors: bool = False,
        theta_star: npt.NDArray[np.float64] | None = None,
        J_th_bar: npt.ArrayLike | None = None,
        want_release: bool = True,
        _workspace: tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.bool_],
            npt.NDArray[np.float64] | None,
            npt.NDArray[np.float64] | None,
        ]
        | None = None,
    ) -> MultiplicativeStep:
        """Finite-strain trial on F and old Cp^-1; inputs remain untouched.

        volumetric_j is REQUIRED: the element-mean J for our
        mean-dilatation formulation. Other discretizations may supply an
        explicitly chosen pointwise J. Computing that projection is not a
        material-point law. cpinv is the symmetric positive-definite
        inverse plastic metric, with unit determinant. allow controls
        plastic flow, not whether a point's geometry and incoming history
        require validation. Split stored energies are per reference volume
        [J/m^3]. bad marks an invalid point; pfloor records use of the
        permitted volume-potential continuation and does not by itself mark
        a failed return. No algorithmic tangent is claimed by exposing this
        update through a coefficient graph. want_release=False omits only
        the optional return-map release diagnostic (release_pl is None);
        stress, history and stored energies are unchanged. The private
        native _workspace borrows trial stress/evidence buffers until its
        next use; never share it across overlapping calls. Default trials
        stay independently allocated. Metric and energy outputs always own
        separate storage, including when a workspace is supplied.
        """
        self._check_trial(dt, eqp=eqp, allow=allow, volumetric_j=volumetric_j)
        if np.shape(F) != (len(self.mu), 3, 3) or np.shape(cpinv) != np.shape(F):
            raise ValueError("multiplicative F and Cp^-1 must have shape (points, 3, 3)")
        return self.kernels.multiplicative_update(
            F=F,
            cpinv=cpinv,
            eqp=eqp,
            dt=dt,
            mu=self.mu,
            kappa=self.kappa,
            jc=self.strength,
            use_rate=use_rate,
            allow=allow,
            j_comp_min=self.j_comp_min,
            j_min=self.j_min,
            want_tensors=store_tensors,
            J_vol=volumetric_j,
            theta_star=theta_star,
            J_th_bar=J_th_bar,
            want_release=want_release,
            **({"_workspace": _workspace} if _workspace is not None else {}),
        )
