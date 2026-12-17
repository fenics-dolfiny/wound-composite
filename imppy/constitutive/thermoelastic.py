"""Element-local thermodynamics of the model-specific mean-dilatation law.

Reference-volume free energy is sum(w*caloric(T)) plus the cell volume
times g(Jbar/Hbar, Dbar) for hyper, or Hbar*g(Jbar/Hbar, Dbar) for hypo,
Hbar=mean_w((1+alpha*(T-Troom))**3). alpha is a constant SECANT linear
expansion coefficient. Cp is the stress-free heat capacity. The deviatoric
energy is temperature independent and belongs to the mechanical return map.

This module derives entropy, its Hessian and the frozen-entropy bulk
tangent from that same energy. B-bar makes temperature lanes within a cell
coupled; its diagonal-minus-rank-one entropy Jacobian is solved without
dense matrices. There is no conduction, inter-element temperature transfer
or MPI here.
"""

from dataclasses import dataclass, fields
from types import ModuleType

import numpy as np
import numpy.typing as npt

from .element_means import block_indices
from .multiplicative import _range_product, volumetric_law


def hypo_thermal_volume(
    kappa: npt.NDArray[np.float64],
    jacobian: npt.NDArray[np.float64],
    expansion: npt.NDArray[np.float64],
    floor: float,
) -> tuple[npt.NDArray[np.float64], ...]:
    """Constant-K hydrostat with x=J/H: p=K log(x).

    Psi=K H (x log(x)-x+1) is energy per reference volume [J/m^3];
    J is the cell volume ratio and H its mean thermal volume factor.

    States outside the declared pressure domain refuse; no unloading or
    thermal continuation is inferred beyond that domain. ``floor`` defines
    that pressure limit K*log(floor)/floor, NOT x=floor. A short series
    avoids cancellation in the potential near free expansion.
    """
    k, J, H = (np.asarray(a, dtype=float) for a in (kappa, jacobian, expansion))
    if (
        k.ndim != 1
        or J.shape != k.shape
        or H.shape != k.shape
        or any(np.any(~np.isfinite(a)) or np.any(a <= 0.0) for a in (k, J, H))
        or not np.isfinite(floor)
        or not 0.0 < floor < 1.0
    ):
        raise ValueError("invalid hypo thermal volume inputs")
    x = J / H
    ln = np.log(x)
    if np.any(ln <= np.log(floor) / floor):
        raise ValueError("HYPO_THERMAL_PRESSURE_FLOOR: rate-clamp continuation is unsupported")
    z = x - 1.0
    u = np.where(
        np.abs(z) < 1.0e-3,
        z
        * z
        * (
            0.5
            + z
            * (
                -1.0 / 6.0
                + z
                * (1.0 / 12.0 + z * (-1.0 / 20.0 + z * (1.0 / 30.0 + z * (-1.0 / 42.0 + z / 56.0))))
            )
        ),
        x * ln - z,
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        p, partial = k * ln, k * H
        energy = partial * u
    recover = np.isfinite(u) & (
        ~np.isfinite(partial)
        | ~np.isfinite(energy)
        | ((partial != 0.0) & (np.abs(partial) < np.finfo(float).tiny))
        | ((u != 0.0) & (energy == 0.0))
    )
    if np.any(recover):
        energy[recover] = _range_product(1.0, k[recover], H[recover], u[recover])
    if not np.isfinite(p).all() or not np.isfinite(energy).all():
        raise FloatingPointError("nonfinite hypo thermal volume")
    return p, energy


@dataclass(frozen=True, slots=True)
class ThermoelasticResponse:
    """Volumetric thermodynamic response on a cell-coupled point layout.

    expansion is Hbar. pressure and energy are the effective mean Cauchy
    stress and reversible volume potential, before tensile degradation.
    positive/negative are its tensile/compressive parts. entropy and
    thermal_energy include caloric contributions. The entropy Jacobian uses
    diagonal, rank and hprime as written below; cross couples temperature
    and volume. bulk_isothermal is the fixed-T derivative of degraded mean
    stress with respect to the mean volume ratio; bulk_adiabatic is its
    nonnegative isentropic correction [Pa], not a separate modulus. The
    runtime uses abs(bulk_isothermal)+bulk_adiabatic as its tangent bound.
    expansion is dimensionless; pressure, bulk_isothermal and
    bulk_adiabatic are in Pa. energy, positive, negative and thermal_energy
    are in J/m^3 of reference volume, and entropy is in J/(m^3 K). This
    response contains no deviatoric material contribution.
    """

    expansion: npt.NDArray[np.float64]
    pressure: npt.NDArray[np.float64]
    energy: npt.NDArray[np.float64]
    positive: npt.NDArray[np.float64]
    negative: npt.NDArray[np.float64]
    entropy: npt.NDArray[np.float64]
    thermal_energy: npt.NDArray[np.float64]
    # S_T = diag(diagonal) - rank * hprime (fractions*hprime)^T.
    diagonal: npt.NDArray[np.float64]
    rank: npt.NDArray[np.float64]
    hprime: npt.NDArray[np.float64]
    cross: npt.NDArray[np.float64]
    bulk_isothermal: npt.NDArray[np.float64]
    bulk_adiabatic: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MeanThermoelastic:
    """Frozen point properties and reference-weighted cell thermodynamics.

    build copies and freezes the material/layout arrays. evaluate and
    advance return proposed responses without owning temperature history or
    accepting a mechanical step. Each cell has one bulk modulus;
    temperatures within its contiguous point block remain coupled through
    the mean expansion.
    """

    room: npt.NDArray[np.float64]
    capacity: npt.NDArray[np.float64]
    alpha: npt.NDArray[np.float64]
    kappa: npt.NDArray[np.float64]
    weights: npt.NDArray[np.float64]
    offsets: npt.NDArray[np.intp]
    counts: npt.NDArray[np.intp]
    fractions: npt.NDArray[np.float64]
    floor: float
    model: str

    @classmethod
    def build(
        cls,
        room: npt.NDArray[np.float64],
        capacity: npt.NDArray[np.float64],
        alpha: npt.NDArray[np.float64],
        kappa: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
        offsets: npt.ArrayLike,
        counts: npt.NDArray[np.int64],
        floor: float,
        *,
        model: str = "hyper",
    ) -> "MeanThermoelastic":
        arrays = [
            np.array(x, dtype=float, copy=True) for x in (room, capacity, alpha, kappa, weights)
        ]
        n = arrays[0].size
        if any(x.shape != (n,) or not np.isfinite(x).all() for x in arrays):
            raise ValueError("thermoelastic material requires finite matching point arrays")
        r, c, a, k, w = arrays
        if np.any(r <= 0) or np.any(c <= 0) or np.any(a < 0) or np.any(k <= 0) or np.any(w <= 0):
            raise ValueError(
                "thermoelastic Troom, capacity, modulus and weights must be positive; "
                "alpha nonnegative"
            )
        start, count = block_indices(n, offsets, counts)
        if not np.isfinite(floor) or not 0 < floor < 1:
            raise ValueError("thermoelastic compression floor must be in (0, 1)")
        if model not in ("hyper", "hypo"):
            raise ValueError("thermoelastic model must be hyper or hypo")
        # One mechanical material per cell is the existing mesh contract.
        if n and np.any(k != np.repeat(k[start], count)):
            raise ValueError("mean-dilatation cells require a single bulk modulus")
        with np.errstate(over="ignore"):
            volumes = np.add.reduceat(w, start)
        if not np.all(np.isfinite(volumes)):
            raise ValueError("invalid thermoelastic cell volume")
        fractions = w / np.repeat(volumes, count)
        off = np.array(offsets, dtype=np.intp, copy=True)
        count = count.copy()
        for x in (*arrays, off, count, fractions):
            x.setflags(write=False)
        return cls(r, c, a, k, w, off, count, fractions, float(floor), model)

    def points(self, value: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
        result = np.asarray(value, dtype=float)
        if result.shape != self.room.shape or not np.isfinite(result).all():
            raise ValueError(f"{name} must be a finite thermoelastic point array")
        return result

    def cell_mean(self, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if not len(self.room):
            return np.empty(0)
        return np.repeat(np.add.reduceat(self.fractions * values, self.offsets[:-1]), self.counts)

    def _thermal_stretch(self, T: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Secant stretch from an already checked temperature array."""
        stretch = 1.0 + self.alpha * (T - self.room)
        if np.any(T <= 0) or np.any(stretch <= 0):
            raise ValueError("thermoelastic temperature and thermal stretch must be positive")
        return stretch

    def expansion(self, temperature: npt.ArrayLike) -> npt.NDArray[np.float64]:
        T = self.points(temperature, "temperature")
        return self.cell_mean(self._thermal_stretch(T) ** 3)

    def solve_entropy_jacobian(
        self,
        values: "ThermoelasticResponse",
        rhs: npt.NDArray[np.float64],
        extra: float | npt.NDArray[np.float64] = 0.0,
    ) -> npt.NDArray[np.float64]:
        """Solve the entropy Jacobian with rounded capacity sign tests.

        The matrix is symmetric after reference-weight scaling. Positive
        diagonal blocks use Sherman-Morrison. A negative rank may repair
        one nonpositive diagonal; eliminate the positive block and test its
        scalar Schur complement. These rounded sign tests are not exact
        positivity certificates. No dense matrices or capacity clipping.
        """
        rhs = self.points(rhs, "entropy right-hand side")
        extra = np.asarray(extra, dtype=float)
        if extra.shape not in ((), self.room.shape) or not np.isfinite(extra).all():
            raise ValueError("THERMAL_CAPACITY_INVALID: nonfinite entropy correction")
        diagonal = values.diagonal + extra
        if not np.isfinite(diagonal).all():
            raise ValueError("THERMAL_CAPACITY_INVALID: nonfinite entropy diagonal")
        nonpositive_diagonal = diagonal <= 0.0
        repair_cells = None
        if np.any(nonpositive_diagonal):
            repair_cells = np.repeat(
                np.add.reduceat(nonpositive_diagonal, self.offsets[:-1]) != 0, self.counts
            )
        # Solve the positive-diagonal cells in one batch. Temporary unit
        # diagonals/denominators let the repair cells pass through this
        # step; their entries are replaced by the Schur solve below, never
        # clipped.
        safe_diagonal = (
            np.where(nonpositive_diagonal, 1.0, diagonal) if repair_cells is not None else diagonal
        )
        scaled_slope = values.hprime / safe_diagonal
        rank_denominator = 1.0 - values.rank * self.cell_mean(values.hprime * scaled_slope)
        invalid_capacity = (rank_denominator <= 0.0) | ~np.isfinite(rank_denominator)
        if np.any(invalid_capacity if repair_cells is None else ~repair_cells & invalid_capacity):
            raise ValueError("THERMAL_CAPACITY_INVALID: nonpositive coupled heat capacity")
        diagonal_solution = rhs / safe_diagonal
        safe_denominator = (
            np.where(repair_cells, 1.0, rank_denominator)
            if repair_cells is not None
            else rank_denominator
        )
        result = diagonal_solution + scaled_slope * (
            values.rank * self.cell_mean(values.hprime * diagonal_solution) / safe_denominator
        )
        if repair_cells is not None:
            for left, right in zip(self.offsets[:-1], self.offsets[1:]):
                nonpositive_indices = np.flatnonzero(nonpositive_diagonal[left:right])
                if not len(nonpositive_indices):
                    continue
                rank = values.rank[left]
                if len(nonpositive_indices) != 1 or not rank < 0.0:
                    raise ValueError("THERMAL_CAPACITY_INVALID: nonpositive coupled heat capacity")
                pivot = left + nonpositive_indices[0]
                positive_indices = np.arange(left, right)[~nonpositive_diagonal[left:right]]
                expansion_slope, fractions = values.hprime, self.fractions
                positive_slope = expansion_slope[positive_indices]
                positive_diagonal = diagonal[positive_indices]
                positive_rhs = rhs[positive_indices]
                positive_fractions = fractions[positive_indices]
                slope_moment = np.sum(
                    positive_fractions * (positive_slope * (positive_slope / positive_diagonal))
                )
                rhs_moment = np.sum(
                    positive_fractions * (positive_slope * (positive_rhs / positive_diagonal))
                )
                rank_addition = -rank
                positive_denominator = 1.0 + rank_addition * slope_moment
                schur_complement = (
                    diagonal[pivot]
                    + rank_addition
                    * fractions[pivot]
                    * expansion_slope[pivot]
                    * expansion_slope[pivot]
                    / positive_denominator
                )
                if (
                    not np.isfinite(positive_denominator)
                    or positive_denominator <= 0.0
                    or not np.isfinite(schur_complement)
                    or schur_complement <= 0.0
                ):
                    raise ValueError("THERMAL_CAPACITY_INVALID: nonpositive coupled heat capacity")
                result[pivot] = (
                    rhs[pivot]
                    - rank_addition * expansion_slope[pivot] * rhs_moment / positive_denominator
                ) / schur_complement
                result[positive_indices] = (
                    positive_rhs
                    - rank_addition
                    * positive_slope
                    * (rhs_moment + fractions[pivot] * expansion_slope[pivot] * result[pivot])
                    / positive_denominator
                ) / positive_diagonal
        if not np.isfinite(result).all():
            raise ValueError("THERMAL_CAPACITY_INVALID: nonfinite entropy solution")
        return result

    def evaluate(
        self,
        temperature: npt.NDArray[np.float64],
        jacobian: npt.NDArray[np.float64],
        degradation: npt.NDArray[np.float64],
    ) -> "ThermoelasticResponse":
        T = self.points(temperature, "temperature")
        J = self.points(jacobian, "Jacobian")
        d = self.points(degradation, "degradation")
        if np.any(J <= 0) or np.any((d < 0) | (d > 1)):
            raise ValueError("thermoelastic J must be positive and degradation in [0, 1]")
        stretch = self._thermal_stretch(T)
        H = self.cell_mean(stretch**3)
        hp = 3.0 * self.alpha * stretch**2
        hpp = 6.0 * self.alpha**2 * stretch
        mean_J = self.cell_mean(J)
        x = mean_J / H
        factor = np.where(x > 1.0, self.cell_mean(d), 1.0)
        if self.model == "hypo":
            pressure, energy = hypo_thermal_volume(self.kappa, mean_J, H, self.floor)
            # Psi_H=K(1-x), Psi_HH=K*x/H, -Psi_JH=K/H.
            A = factor * self.kappa * (x - 1.0)
            B = factor * self.kappa * x / H
            cross = factor * self.kappa / H
            bulk = factor * self.kappa / (x * H)
        else:
            pressure, energy, below = volumetric_law(self.kappa, x, self.floor)
            u2 = np.where(
                below,
                0.0,
                self.kappa
                * (1.0 - np.log(np.maximum(x, self.floor)))
                / np.maximum(x, self.floor) ** 2,
            )
            A = factor * x * pressure / H
            B = factor * (2.0 * x * pressure + x * x * u2) / (H * H)
            cross = factor * (pressure + x * u2) / (H * H)
            bulk = factor * u2 / (H * H)
            pressure = pressure / H
        positive = np.where(x > 1.0, energy, 0.0)
        # b = (1/w_q) dPsi/dT_q = -A*hprime_q.
        derivative = -A * hp
        result = ThermoelasticResponse(
            H,
            pressure,
            energy,
            positive,
            energy - positive,
            self.capacity * np.log(T / self.room) - derivative,
            self.capacity * (T - self.room) - T * derivative,
            self.capacity / T + A * hpp,
            B,
            hp,
            cross,
            bulk,
            np.zeros_like(T),
        )
        response = self.solve_entropy_jacobian(result, hp)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            products = hp * response
            moment = self.cell_mean(products)
            square = cross * cross
            coupling = square * moment
        if np.any((hp != 0.0) & (response != 0.0) & ((products == 0.0) | ~np.isfinite(products))):
            raise FloatingPointError("THERMAL_RANGE_UNSUPPORTED: lost entropy inverse product")
        recover = (
            np.isfinite(cross)
            & np.isfinite(moment)
            & (
                ~np.isfinite(square)
                | ~np.isfinite(coupling)
                | ((cross != 0.0) & (np.abs(square) < np.finfo(float).tiny))
                | ((cross != 0.0) & (moment != 0.0) & (np.abs(coupling) < np.finfo(float).tiny))
            )
        )
        if np.any(recover):
            coupling[recover] = _range_product(1.0, cross[recover], cross[recover], moment[recover])
        result.bulk_adiabatic[:] = coupling
        if any(not np.isfinite(getattr(result, column.name)).all() for column in fields(result)):
            raise FloatingPointError("nonfinite thermoelastic response")
        return result

    def free_energy(
        self,
        temperature: npt.NDArray[np.float64],
        jacobian: npt.NDArray[np.float64],
        degradation: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Return the reference-volume Helmholtz free energy [J/m^3]."""
        v = self.evaluate(temperature, jacobian, degradation)
        T = np.asarray(temperature)
        energy: npt.NDArray[np.float64] = (
            self.cell_mean(degradation) * v.positive
            + v.negative
            + self.capacity * ((T - self.room) - T * np.log(T / self.room))
        )
        return energy

    def advance(
        self,
        old_temperature: npt.NDArray[np.float64],
        old_jacobian: npt.NDArray[np.float64],
        old_degradation: npt.NDArray[np.float64],
        jacobian: npt.NDArray[np.float64],
        degradation: npt.NDArray[np.float64],
        heat: npt.NDArray[np.float64],
    ) -> "tuple[npt.NDArray[np.float64], ThermoelasticResponse]":
        """Take an implicit entropy step at a log-mean source temperature.

        s_new-s_old = heat/L(T_old,T_new). Isentropic elastic updates
        preserve entropy; alpha=0 recovers C*dT=heat. The mechanical/JC
        update supplies frozen-temperature sources: the coupled integrator
        is first order, not an unconditionally stable or energy-exact
        finite mechanical step. Inputs are private; no failure can
        partially publish state. The Python reference uses one backtracking
        fraction and convergence budget for the local batch. The native
        solver uses independent cell-wise control; the common converged
        equations and tolerance are unchanged, but the two implementations
        can refuse different difficult trial batches.
        """
        previous_values = self.evaluate(old_temperature, old_jacobian, old_degradation)
        heat = self.points(heat, "heat")
        if np.any(heat < 0):
            raise ValueError("irreversible heat must be nonnegative")
        start_temperature = np.asarray(old_temperature)
        temperature = start_temperature + heat / self.capacity
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            scale = self.capacity + np.abs(previous_values.entropy) + heat / start_temperature
        if not np.isfinite(scale).all() or np.any(scale <= 0.0):
            raise RuntimeError("THERMAL_SOLVE_FAILED: nonfinite entropy scale")
        heating = heat != 0.0
        has_heat = bool(np.any(heating))
        if has_heat:
            heated_start = start_temperature[heating]
            active_heat = heat[heating]

        def residual_at(
            temperature: npt.NDArray[np.float64], values: "ThermoelasticResponse"
        ) -> tuple[npt.NDArray[np.float64], ...]:
            entropy_source = np.zeros_like(heat)
            source_tangent = np.zeros_like(heat)
            if has_heat:
                inverse_mean, mean_derivative = inverse_log_mean(heated_start, temperature[heating])
                entropy_source[heating] = active_heat * inverse_mean
                source_tangent[heating] = -active_heat * mean_derivative
            residual = values.entropy - previous_values.entropy - entropy_source
            normalized = residual / scale
            if not (
                np.isfinite(entropy_source).all()
                and np.isfinite(source_tangent).all()
                and np.isfinite(residual).all()
                and np.isfinite(normalized).all()
            ):
                raise FloatingPointError("THERMAL_SOLVE_FAILED: nonfinite entropy residual")
            return residual, source_tangent, normalized

        values = self.evaluate(temperature, jacobian, degradation)
        residual, source_tangent, normalized = residual_at(temperature, values)
        # An accepted trial already has this response and residual. Carry
        # them only within this solve; inputs stay fixed throughout Newton.
        for _ in range(32):
            if np.all(np.abs(residual) <= 64 * np.finfo(float).eps * scale):
                return temperature, values
            step = self.solve_entropy_jacobian(values, residual, source_tangent)
            if not np.isfinite(step).all():
                raise FloatingPointError("THERMAL_SOLVE_FAILED: nonfinite entropy step")
            # Local thermodynamic admissibility and descent, no temperature
            # clipping. Backtracking handles a source crossing the tension
            # split.
            residual_norm = np.max(np.abs(normalized), initial=0.0)
            for backtrack in range(24):
                trial = temperature - step * (0.5**backtrack)
                try:
                    trial_values = self.evaluate(trial, jacobian, degradation)
                    trial_residual, trial_tangent, normalized_trial = residual_at(
                        trial, trial_values
                    )
                    if np.max(np.abs(normalized_trial), initial=0.0) < residual_norm:
                        temperature, values = trial, trial_values
                        residual, source_tangent, normalized = (
                            trial_residual,
                            trial_tangent,
                            normalized_trial,
                        )
                        break
                except (ValueError, FloatingPointError):
                    continue
            else:
                raise RuntimeError("THERMAL_SOLVE_FAILED: no admissible entropy descent")
        raise RuntimeError("THERMAL_SOLVE_FAILED: iteration budget exhausted")


def inverse_log_mean(
    old: npt.NDArray[np.float64], new: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Return 1/L and its derivative, continuous at equal temperatures."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        z = (new - old) / old
        small = np.abs(z) < 1.0e-4
        # Alternating log1p(z)/z series and its analytic derivative.
        a = 1.0 + z * (-0.5 + z * (1.0 / 3.0 + z * (-0.25 + z * 0.2)))
        b = -0.5 + z * (2.0 / 3.0 + z * (-0.75 + z * 0.8))
        # Use log1p near equilibrium. Outside a factor of two, subtraction
        # of the temperatures is well conditioned. Avoid squaring a large
        # ratio or forming the reciprocal of a subnormal temperature.
        separated = (z < -0.5) | (z > 1.0)
        middle = ~(small | separated)
        t = z[middle]
        a[middle] = np.log1p(t) / t
        b[middle] = (t / (1.0 + t) - np.log1p(t)) / (t * t)
        inv, deriv = a / old, (b / old) / old
        if np.any(separated):
            x, y = old[separated], new[separated]
            ratio = y / x
            ordinary = (ratio >= np.finfo(float).tiny) & np.isfinite(ratio)
            log_ratio = np.where(ordinary, np.log(ratio), np.log(y) - np.log(x))
            delta = y - x
            scaled = log_ratio * (y / delta)
            inv[separated] = log_ratio / delta
            deriv[separated] = ((1.0 - scaled) / delta) / y
    return inv, deriv


def native_thermal_advance(
    extension: ModuleType, law: "MeanThermoelastic", *args: npt.NDArray[np.float64]
) -> "tuple[npt.NDArray[np.float64], ThermoelasticResponse]":
    """Run the complete local correction natively; outputs are views."""
    result = extension.thermoelastic_advance(
        law.room,
        law.capacity,
        law.alpha,
        law.kappa,
        law.weights,
        law.offsets,
        *args,
        law.floor,
        law.model == "hypo",
    )
    return result[:, 0], ThermoelasticResponse(*(result[:, i] for i in range(1, 14)))
