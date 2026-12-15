"""Rank-local adiabatic temperature and its transactional heat account.

All sources are energy per reference volume [J/m^3]; capacity is rho_0*c
[J/(m^3 K)]. Activity scales extensive energy, never intensive temperature.
Level 1 uses sensible heat only. Opt-in Level 2 adds the model-specific
caloric and coupling energy derived by MeanThermoelastic;
thermal_energy_density stores that combined thermal energy, which can be
signed under reversible cooling. The owner performs no MPI: callers agree
failures and reduce evidence.
"""

from dataclasses import dataclass, fields, replace
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .damage import D_COMPLETE

if TYPE_CHECKING:
    from collections.abc import Callable

    from imppy.config import ThermalConfig
    from imppy.constitutive.damage import DamageResult, ResolvedDamage
    from imppy.constitutive.thermoelastic import MeanThermoelastic, ThermoelasticResponse

    _Points = npt.NDArray[np.float64]
    _ThermalAdvance = Callable[
        [MeanThermoelastic, _Points, _Points, _Points, _Points, _Points, _Points],
        tuple[_Points, ThermoelasticResponse],
    ]
    _ThermalSnapshot = tuple[
        _Points,
        _Points,
        _Points,
        float,
        float,
        int,
        float,
        float,
        ThermoelasticResponse | None,
        _Points | None,
        _Points | None,
    ]


@dataclass(frozen=True, slots=True)
class ThermalProposal:
    """Private temperature/damage proposal awaiting accepted-step commit.

    temperature is in kelvin; thermal_energy_density and heat_density are
    per reference volume [J/m^3]. The former is the proposed stored thermal
    energy; the latter contains this step's plastic/damage heat sources.
    With expansion, volumetric_response holds the thermodynamic response,
    not a scalar volume. unspent records fracture work skipped by a melt
    jump; exchange is signed reversible thermal/coupling energy, both local
    [J]. melted and floor_events count points. Preparing this record
    publishes neither temperature nor cumulative accounts.
    """

    temperature: npt.NDArray[np.float64]
    thermal_energy_density: npt.NDArray[np.float64]
    heat_density: npt.NDArray[np.float64]
    damage: "DamageResult | None"
    melted: int
    unspent: float
    volumetric_response: "ThermoelasticResponse | None" = None
    jacobian: npt.NDArray[np.float64] | None = None
    degradation: npt.NDArray[np.float64] | None = None
    exchange: float = 0.0
    floor_events: int = 0


@dataclass(slots=True)
class AdiabaticState:
    """Accepted thermal fields, pending heat and local energy accounts.

    pending and thermal_energy_density have units J/m^3 of reference
    volume. With expansion, the stored thermal energy includes caloric and
    coupling terms and can be signed; without expansion it is C*(T-Troom).
    weights are reference point volumes [m^3], and capacity is rho_0*c
    [J/(m^3 K)]. input_heat, removed_heat, melt_unspent and exchange are
    extensive [J]. The temperature buffer is borrowed; commit/restore
    preserve its identity.
    """

    temperature: npt.NDArray[np.float64]
    room: npt.NDArray[np.float64]
    melt: npt.NDArray[np.float64]
    capacity: npt.NDArray[np.float64]
    weights: npt.NDArray[np.float64]
    beta: float
    damage_fraction: float
    theta_max: float
    melt_policy: str
    pending: npt.NDArray[np.float64]
    thermal_energy_density: npt.NDArray[np.float64]
    input_heat: float = 0.0
    removed_heat: float = 0.0
    melted: int = 0
    melt_unspent: float = 0.0
    coupling: "MeanThermoelastic | None" = None
    advance: "_ThermalAdvance | None" = None
    jacobian: npt.NDArray[np.float64] | None = None
    degradation: npt.NDArray[np.float64] | None = None
    volumetric_response: "ThermoelasticResponse | None" = None
    exchange: float = 0.0
    uncoupled: npt.NDArray[np.bool_] | None = None

    def enable_expansion(self, law: "MeanThermoelastic", advance: "_ThermalAdvance") -> None:
        """One-time setup.

        The coupled owner uses the same borrowed T buffer.
        """
        if self.coupling is not None or self.input_heat != 0.0:
            raise ValueError("thermal expansion must be configured before stepping")
        if not callable(advance):
            raise TypeError("thermal expansion requires an advance function")
        jacobian = np.ones_like(self.temperature)
        degradation = np.ones_like(self.temperature)
        response = law.evaluate(self.temperature, jacobian, degradation)
        zero = (
            np.repeat(np.maximum.reduceat(law.alpha, law.offsets[:-1]), law.counts) == 0.0
            if len(law.alpha)
            else np.zeros(0, bool)
        )
        uncoupled = zero if np.any(zero) else None
        self.coupling, self.advance = law, advance
        self.jacobian, self.degradation = jacobian, degradation
        self.volumetric_response = response
        self.uncoupled = uncoupled

    def _expansion_fields(self) -> "tuple[_Points, _Points, ThermoelasticResponse]":
        if self.jacobian is None or self.degradation is None or self.volumetric_response is None:
            raise RuntimeError("incomplete accepted thermal expansion state")
        return self.jacobian, self.degradation, self.volumetric_response

    def _candidate(
        self,
        heat_density: npt.NDArray[np.float64],
        jacobian: npt.NDArray[np.float64] | None,
        degradation: npt.NDArray[np.float64] | None,
        *,
        temperature_name: str,
    ) -> "tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], ThermoelasticResponse | None]":
        """Propose temperature, thermal energy density and volume response.

        The coupled corrector checks its first temperature guess at the
        trial geometry before it can backtrack. A capacity failure there
        describes the guess. The caller handles refusal before committing
        thermal state. ``temperature_name`` identifies the trial or
        melt-feedback failure.
        """
        if self.coupling is None:
            thermal_energy_density = self.thermal_energy_density + heat_density
            temperature = self.room + thermal_energy_density / self.capacity
            volumetric_response = None
        else:
            old_jacobian, old_degradation, _ = self._expansion_fields()
            if self.advance is None or jacobian is None or degradation is None:
                raise RuntimeError("incomplete thermal expansion trial")
            temperature, volumetric_response = self.advance(
                self.coupling,
                self.temperature,
                old_jacobian,
                old_degradation,
                jacobian,
                degradation,
                heat_density,
            )
            if self.uncoupled is not None:
                # Alpha=0 cells retain accumulated heat below a temperature
                # ULP; reconstructing C*(T-Troom) would invent coupling
                # exchange.
                uncoupled = self.uncoupled
                thermal_energy_density = volumetric_response.thermal_energy.copy()
                thermal_energy_density[uncoupled] = (
                    self.thermal_energy_density[uncoupled] + heat_density[uncoupled]
                )
                temperature = temperature.copy()
                temperature[uncoupled] = (
                    self.room[uncoupled]
                    + thermal_energy_density[uncoupled] / self.capacity[uncoupled]
                )
                entropy = volumetric_response.entropy.copy()
                entropy[uncoupled] = self.capacity[uncoupled] * np.log(
                    temperature[uncoupled] / self.room[uncoupled]
                )
                diagonal = volumetric_response.diagonal.copy()
                diagonal[uncoupled] = self.capacity[uncoupled] / temperature[uncoupled]
                volumetric_response = replace(
                    volumetric_response,
                    thermal_energy=thermal_energy_density,
                    entropy=entropy,
                    diagonal=diagonal,
                )
            thermal_energy_density = volumetric_response.thermal_energy
        if not np.all(np.isfinite(temperature)) or np.any(temperature <= 0):
            raise FloatingPointError(f"nonfinite or nonpositive {temperature_name} temperature")
        return temperature, thermal_energy_density, volumetric_response

    @classmethod
    def build(
        cls,
        temperature: npt.ArrayLike,
        room: npt.NDArray[np.float64],
        melt: npt.NDArray[np.float64],
        capacity: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
        config: "ThermalConfig",
    ) -> "AdiabaticState":
        """Borrow the initial temperature buffer and copy point properties.

        The writable float64 temperature array starts at each point's
        reference temperature in kelvin. Capacity is per reference volume,
        and weights are reference quadrature volumes.
        """
        temperature = np.asarray(temperature)
        arrays = [np.array(a, dtype=float, copy=True) for a in (room, melt, capacity, weights)]
        if (
            temperature.ndim != 1
            or temperature.dtype != np.float64
            or not temperature.flags.writeable
        ):
            raise ValueError("temperature must be a writable float64 point array")
        if any(a.shape != temperature.shape or not np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("thermal material arrays must be finite and match the point layout")
        room, melt, capacity, weights = arrays
        if (
            np.any(room <= 0)
            or np.any(melt <= room)
            or np.any(capacity <= 0)
            or np.any(weights < 0)
        ):
            raise ValueError(
                "thermal state requires 0 < Troom < Tmelt, capacity > 0 and weights >= 0"
            )
        for name in ("beta", "damage_heat_fraction"):
            value = getattr(config, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"thermal.{name} must be finite in [0, 1]")
        if not np.isfinite(config.theta_max) or not 0 < config.theta_max < 1:
            raise ValueError("thermal.theta_max must be finite in (0, 1)")
        if config.melt_policy not in ("abort", "damage"):
            raise ValueError("thermal.melt_policy must be abort or damage")
        # Admit the authoritative temperature, not a heat product that can
        # underflow and erase a nonzero initial temperature difference.
        if np.any(temperature != room):
            raise ValueError("adiabatic initialization requires the material reference temperature")
        state = cls(
            temperature=temperature,
            room=room,
            melt=melt,
            capacity=capacity,
            weights=weights,
            beta=config.beta,
            damage_fraction=config.damage_heat_fraction,
            theta_max=config.theta_max,
            melt_policy=config.melt_policy,
            pending=np.zeros_like(temperature),
            thermal_energy_density=capacity * (temperature - room),
        )
        state.theta()
        return state

    def _points(self, value: npt.ArrayLike | None, name: str) -> npt.NDArray[np.float64]:
        if value is None:
            raise ValueError(f"{name} must be a finite thermal point array")
        value = np.asarray(value, dtype=float)
        if value.shape != self.temperature.shape or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be a finite thermal point array")
        return value

    def _activity(self, activity: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        value = self._points(activity, "activity")
        if np.any((value < 0) | (value > 1)):
            raise ValueError("thermal activity must be in [0, 1]")
        return value

    def _checked_temperature(self) -> npt.NDArray[np.float64]:
        T = self._points(self.temperature, "temperature")
        if np.any(T <= 0):
            raise ValueError("absolute temperature must be positive")
        return T

    def theta(self) -> npt.NDArray[np.float64]:
        T = self._checked_temperature()
        theta: npt.NDArray[np.float64] = np.clip(
            (T - self.room) / (self.melt - self.room), 0.0, self.theta_max
        )
        return theta

    def stage_plastic(self, reference_work_density: npt.NDArray[np.float64]) -> None:
        """Stage a fraction of the plastic work density as heat.

        The density is in joules per reference volume, with the previously
        accepted damage factor already applied. The caller supplies point
        work before cell activity and quadrature weighting, which enter the
        extensive account at commit. Damage-release heat is added by
        prepare.
        """
        reference_work_density = self._points(reference_work_density, "plastic heat density")
        if np.any(reference_work_density < 0):
            raise ValueError("plastic heat density must be nonnegative")
        updated = self.pending + self.beta * reference_work_density
        if not np.all(np.isfinite(updated)):
            raise FloatingPointError("nonfinite staged thermal energy")
        self.pending[:] = updated

    def prepare(
        self,
        activity: npt.NDArray[np.float64],
        *,
        damage: "DamageResult | None" = None,
        damage_eligible_points: npt.NDArray[np.bool_] | None = None,
        params: "ResolvedDamage | None" = None,
        release: npt.NDArray[np.float64] | None = None,
        jacobian: npt.NDArray[np.float64] | None = None,
        degradation: npt.NDArray[np.float64] | None = None,
    ) -> "ThermalProposal":
        """Prepare private heat, melt damage and coupling accounts.

        Melt-as-damage is an explicit surrogate, not a liquid or
        latent-heat model. Ineligible material always fails closed on
        reaching Tmelt. This method does not publish temperature or
        cumulative accounts. damage_eligible_points is a Boolean
        material-point mask, not a list of indices. release is the
        reference-volume damage-release density [J/m^3]; activity scales
        the integrated energy, not temperature.
        """
        activity = self._activity(activity)
        self._checked_temperature()
        # Form private heat sources; validate release only at its first
        # use.
        heat_density = self.pending.copy()
        release_density = None
        if damage is not None and np.any(damage.dD != 0):
            release_density = self._points(release, "damage release density")
            if np.any(release_density < 0) or np.any(damage.dD < 0):
                raise ValueError("damage heat requires nonnegative release and increment")
            heat_density += self.damage_fraction * release_density * damage.dD
        live = activity > 0
        heat_density[~live] = 0.0
        if self.coupling is not None:
            old_jacobian, old_degradation, old_response = self._expansion_fields()
            jacobian = np.where(live, self._points(jacobian, "Jacobian"), old_jacobian)
            degradation = np.where(live, self._points(degradation, "degradation"), old_degradation)
        candidate, thermal_energy_density, volumetric_response = self._candidate(
            heat_density, jacobian, degradation, temperature_name="trial absolute"
        )
        hot = live & (candidate >= self.melt)
        n_melted = 0
        unspent = 0.0
        # A melt-induced damage jump can heat other points through B-bar.
        # Repeat the private solve until no additional point can fail.
        while np.any(hot):
            if self.melt_policy == "abort":
                raise RuntimeError(
                    "THERMAL_MELT_UNSUPPORTED: temperature reached Tmelt under abort policy"
                )
            if (
                damage_eligible_points is None
                or damage is None
                or params is None
                or damage_eligible_points.dtype != np.bool_
                or damage_eligible_points.shape != hot.shape
                or np.any(hot & ~damage_eligible_points)
            ):
                raise RuntimeError(
                    "THERMAL_MELT_UNSUPPORTED: melt-as-damage requires an eligible damage lane"
                )
            target = 1.0 if params.deletion else D_COMPLETE
            hit = hot & (damage.D < target)
            if not np.any(hit):
                break
            # Release is unchanged by the private temperature/damage
            # solves. Keep validation lazy so eligibility and initial-solve
            # failures retain priority over release data that has not yet
            # been used.
            if release_density is None:
                release_density = self._points(release, "melt release density")
                if np.any(release_density < 0):
                    raise ValueError("negative melt release density")
            D = damage.D.copy()
            omega = damage.omega.copy()
            dD = damage.dD.copy()
            jump = target - D[hit]
            D[hit] = target
            omega[hit] = 1.0
            dD[hit] += jump
            heat_density[hit] += self.damage_fraction * release_density[hit] * jump
            if self.coupling is not None:
                degradation = np.where(live, 1.0 - D, old_degradation)
            candidate, thermal_energy_density, volumetric_response = self._candidate(
                heat_density, jacobian, degradation, temperature_name="melted"
            )
            damage = replace(damage, D=D, omega=omega, dD=dD)
            n_melted += int(np.count_nonzero(hit))
            unspent += float(
                np.sum(self.weights[hit] * activity[hit] * params.g_f[hit] * jump / params.h_e[hit])
            )
            # Each continuing pass permanently consumes at least one point.
            hot = live & (candidate >= self.melt)

        exchange = 0.0
        floor_events = 0
        if self.coupling is not None:
            if volumetric_response is None or jacobian is None:
                raise RuntimeError("missing thermal expansion response")
            # Freeze excluded cells at accepted state for removal
            # accounting, including after a melt-feedback solve. Publish
            # nothing here.
            if np.any(~live):
                candidate = np.where(live, candidate, self.temperature)
                thermal_energy_density = np.where(
                    live, thermal_energy_density, self.thermal_energy_density
                )
                volumetric_response = replace(
                    volumetric_response,
                    **{
                        f.name: np.where(
                            live,
                            getattr(volumetric_response, f.name),
                            getattr(old_response, f.name),
                        )
                        for f in fields(volumetric_response)
                    },
                )
            exchange_density = thermal_energy_density - self.thermal_energy_density - heat_density
            if self.uncoupled is not None:
                exchange_density[self.uncoupled] = 0.0
            exchange = float(np.sum(self.weights * activity * exchange_density))
            # Hypo refuses states outside its pressure domain; a ratio
            # below this floor alone must not invent hypo clamp evidence.
            if self.coupling.model == "hyper":
                mean_jacobian = self.coupling.cell_mean(jacobian)
                accepted_ratio = mean_jacobian / old_response.expansion
                trial_ratio = mean_jacobian / volumetric_response.expansion
                floor_events = int(
                    np.count_nonzero(
                        live
                        & (
                            (accepted_ratio < self.coupling.floor)
                            | (trial_ratio < self.coupling.floor)
                        )
                    )
                )
        return ThermalProposal(
            temperature=candidate,
            thermal_energy_density=thermal_energy_density,
            heat_density=heat_density,
            damage=damage,
            melted=n_melted,
            unspent=unspent,
            volumetric_response=volumetric_response,
            jacobian=jacobian,
            degradation=degradation,
            exchange=exchange,
            floor_events=floor_events,
        )

    def _check_layout(self, values: object, name: str, *, writable: bool = False) -> None:
        if (
            not isinstance(values, np.ndarray)
            or values.shape != self.room.shape
            or values.dtype != np.float64
        ):
            raise ValueError(f"{name} must match the float64 thermal point layout")
        if writable and not values.flags.writeable:
            raise ValueError(f"{name} must be writable")

    def _publish_fields(
        self,
        temperature: "_Points",
        density: "_Points",
        response: "ThermoelasticResponse | None",
        jacobian: "_Points | None",
        degradation: "_Points | None",
    ) -> None:
        """Check the point layouts and writable buffers before writing."""
        self._check_layout(temperature, "temperature")
        self._check_layout(density, "thermal energy density")
        self._check_layout(self.temperature, "temperature buffer", writable=True)
        self._check_layout(self.thermal_energy_density, "thermal energy buffer", writable=True)
        self._check_layout(self.pending, "pending heat buffer", writable=True)
        if self.coupling is not None:
            old_jacobian, old_degradation, old_response = self._expansion_fields()
            if jacobian is None or degradation is None or response is None:
                raise ValueError("missing thermal expansion fields")
            self._check_layout(jacobian, "Jacobian")
            self._check_layout(degradation, "degradation")
            self._check_layout(old_jacobian, "Jacobian buffer", writable=True)
            self._check_layout(old_degradation, "degradation buffer", writable=True)
            for field in fields(old_response):
                self._check_layout(getattr(response, field.name), field.name)
            old_jacobian[:] = jacobian
            old_degradation[:] = degradation
            self.volumetric_response = response
        elif response is not None:
            raise ValueError("unexpected thermal expansion fields")
        self.temperature[:] = temperature
        self.thermal_energy_density[:] = density

    def commit(self, proposal: "ThermalProposal", activity: npt.NDArray[np.float64]) -> None:
        """Publish one prepared proposal and clear the pending heat source.

        Use the same activity for the lanes that contribute to the prepared
        heat and exchange accounts.
        """
        activity = self._activity(activity)
        self._check_layout(proposal.heat_density, "heat density")
        step_heat = float(np.sum(self.weights * activity * proposal.heat_density))
        input_heat = self.input_heat + step_heat
        melt_unspent = self.melt_unspent + proposal.unspent
        exchange = self.exchange + proposal.exchange if self.coupling is not None else self.exchange
        # These independent extensive accounts need separate range checks.
        # Signed exchange can conceal overflow in their combined sum; that
        # unrelated sum can also overflow while every published balance
        # fits.
        if not (isfinite(input_heat) and isfinite(melt_unspent) and isfinite(exchange)):
            raise FloatingPointError("nonfinite thermal account")
        melted = self.melted + proposal.melted
        self._publish_fields(
            proposal.temperature,
            proposal.thermal_energy_density,
            proposal.volumetric_response,
            proposal.jacobian,
            proposal.degradation,
        )
        self.pending.fill(0.0)
        self.input_heat = input_heat
        self.melted = melted
        self.melt_unspent = melt_unspent
        self.exchange = exchange

    def remove_activity(
        self, before: npt.NDArray[np.float64], after: npt.NDArray[np.float64]
    ) -> None:
        """Book removed activity's thermal-energy change exactly once."""
        before = self._activity(before)
        after = self._activity(after)
        if np.any(after > before):
            raise ValueError("thermal removal cannot increase activity")
        removed = float(np.sum(self.weights * (before - after) * self.thermal_energy_density))
        if not np.isfinite(removed + self.removed_heat):
            raise FloatingPointError("nonfinite removed thermal energy")
        self.removed_heat += removed

    def account(self, activity: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return local thermal accounts in reporting order.

        The entries are input heat, stored thermal energy, removed thermal
        energy, unspent fracture work from melt jumps and the melted-point
        count. Level 2 adds coupling exchange. Extensive values are in
        joules; the fracture-work diagnostic is neither stored heat nor
        latent heat.
        """
        activity = self._activity(activity)
        stored = float(np.sum(self.weights * activity * self.thermal_energy_density))
        result = [self.input_heat, stored, self.removed_heat, self.melt_unspent, float(self.melted)]
        if self.coupling is not None:
            result.append(self.exchange)
        return np.array(result)

    def snapshot(self) -> "_ThermalSnapshot":
        """Copy mutable buffers; retain the response and tuple order."""
        return (
            self.temperature.copy(),
            self.pending.copy(),
            self.thermal_energy_density.copy(),
            self.input_heat,
            self.removed_heat,
            self.melted,
            self.melt_unspent,
            self.exchange,
            self.volumetric_response,
            None if self.jacobian is None else self.jacobian.copy(),
            None if self.degradation is None else self.degradation.copy(),
        )

    def restore(self, snapshot: "_ThermalSnapshot") -> None:
        """Restore a snapshot without replacing borrowed buffers."""
        (
            temperature,
            pending,
            thermal_energy_density,
            input_heat,
            removed_heat,
            melted,
            melt_unspent,
            exchange,
            response,
            jacobian,
            degradation,
        ) = snapshot
        self._check_layout(pending, "pending heat")
        self._publish_fields(temperature, thermal_energy_density, response, jacobian, degradation)
        self.pending[:] = pending
        self.input_heat = input_heat
        self.removed_heat = removed_heat
        self.melted = melted
        self.melt_unspent = melt_unspent
        self.exchange = exchange
