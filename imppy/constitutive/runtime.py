"""Per-run constitutive orchestration and energy readers.

The model laws and Python/C++ mirrors remain in their existing modules.
This owner connects live FEM histories, kinematics, trial records and
energy; it does not commit deletion or select the time grid. update() and
energy_total() are collective with a communicator, including on ranks
without Gauss points.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, SupportsFloat, overload

import numpy as np
import numpy.typing as npt

from imppy.constitutive.damage import (
    DamageParams,
    DamageResult,
    DamageState,
    block_partition,
    characteristic_length,
    element_failure_thresholds,
    rate_law_code,
    resolve_params,
)
from imppy.constitutive.energy import (
    EnergyTransfers,
    hypo_energy_densities,
    strain_energy_from_points,
)
from imppy.constitutive.hypo_return import check_bbar_conservation
from imppy.constitutive.johnson_cook import JcGpParams, jc_plastic_work_vec
from imppy.constitutive.kernels import _HypoStepLayout
from imppy.constitutive.material import J2Material
from imppy.constitutive.plastic_return import jc_ln_rate
from imppy.constitutive.thermal import AdiabaticState
from imppy.fem.fields import as_array
from imppy.fem.gauss_points import GpLayout, GpState, GpWeights
from imppy.fem.runtime import KinematicFields
from imppy.mpi import distributed as ds

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm

    from imppy.config import Config
    from imppy.constitutive.damage import BlockPartition, ResolvedDamage
    from imppy.constitutive.hypo_return import HypoReturn
    from imppy.constitutive.kernels import ConstitutiveKernels
    from imppy.constitutive.multiplicative import MultiplicativeStep
    from imppy.constitutive.thermal import ThermalProposal
    from imppy.constitutive.thermoelastic import ThermoelasticResponse
    from imppy.fem.cells import CellActivity
    from imppy.fem.fields import ArrayField, ArrayVector, NodalField
    from imppy.fem.operators import Geometry
    from imppy.fem.runtime import PreparedKinematics
    from imppy.mpi.execution import CompletionLendingWindow
    from imppy.mpi.parallel import PhysicalVector

    _PointWeights = npt.NDArray[np.bool_] | npt.NDArray[np.float64]
    _CellEnergies = tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]
    _VerdictLanes = Callable[[], Sequence[bool]]


@dataclass(frozen=True, slots=True)
class DamageSetup:
    """Point eligibility, frozen card parameters, element failure counts.

    Only complete fracture cards on damage-enabled, deformable bodies enter
    ``lanes``. The rigid projectile and Taylor anvil are excluded. Disabled
    damage has no point data; an empty MPI partition keeps its empty mask
    and failure counts but has no parameter or block records.
    """

    lanes: npt.NDArray[np.bool_] | None
    params: ResolvedDamage | None
    blocks: BlockPartition | None
    failure_counts: npt.NDArray[np.int64] | str = "all"

    @classmethod
    def build(cls, cfg: Config, gp: GpLayout, jc: JcGpParams, weights: GpWeights) -> DamageSetup:
        mat_idx_gp, n_gp_total = gp.mat_idx, gp.n_gp
        if not cfg.limits.enable_damage:
            return cls(None, None, None, "all")

        plate, bullet = cfg.properties.plate, cfg.properties.bullet
        plate_damage = (plate.fracture == "complete") and not cfg.scenario.taylor
        bullet_damage = (
            cfg.limits.enable_bullet_damage
            and bullet.fracture == "complete"
            and not cfg.scenario.rigid_bullet
        )
        is_plate = mat_idx_gp == 0
        lanes = np.where(is_plate, plate_damage, bullet_damage)

        def by_body(vp: float, vb: float) -> npt.NDArray[np.float64]:
            # Missing values on excluded bodies are inert validated
            # placeholders.
            vp = 1.0 if not np.isfinite(vp) else float(vp)
            vb = 1.0 if not np.isfinite(vb) else float(vb)
            return np.where(is_plate, vp, vb).astype(np.float64)

        fracture_energy = by_body(plate.g_f, bullet.g_f)
        reference_rate = by_body(plate.jc_damage_epsdot0, bullet.jc_damage_epsdot0)
        rate_law = np.where(
            is_plate,
            rate_law_code(plate.jc_damage_rate_law) if plate.jc_damage_rate_law else 0,
            rate_law_code(bullet.jc_damage_rate_law) if bullet.jc_damage_rate_law else 0,
        ).astype(np.int64)
        # Check body eligibility, not local occupancy: the MPI master has
        # no points.
        if not (plate_damage or bullet_damage):
            raise RuntimeError(
                "limits.enable_damage=true but no body carries a complete fracture model "
                "on a deformable role: nothing could ever damage (imppy/config.py should "
                "have refused this)"
            )

        eligible = lanes[np.asarray(gp.offsets[:-1], dtype=int)]
        failure_counts = element_failure_thresholds(
            cfg.limits.element_deletion_min_failed_points, gp.counts, eligible=eligible
        )
        if not n_gp_total > 0:
            print("[damage] domain armed; this rank holds no Gauss points")
            return cls(lanes, None, None, failure_counts)

        blocks = block_partition(gp.offsets, gp.counts, n_gp_total)
        cell_length, point_length = characteristic_length(weights.reference_weights, blocks)
        # Validate and freeze static point arrays once, before any material
        # trial.
        params = resolve_params(
            DamageParams(
                D1=jc.D1,  # type: ignore[arg-type]
                D2=jc.D2,  # type: ignore[arg-type]
                D3=jc.D3,  # type: ignore[arg-type]
                D4=jc.D4,  # type: ignore[arg-type]
                D5=jc.D5,  # type: ignore[arg-type]
                epsdot0=reference_rate,
                rate_law=rate_law,
                g_f=fracture_energy,
                h_e=point_length,
                strength=jc,
                deletion=bool(cfg.limits.enable_element_deletion),
            ),
            n_gp_total,
        )
        deletion_rule = (
            "every point failed"
            if cfg.limits.element_deletion_min_failed_points == "all"
            else f"at least {cfg.limits.element_deletion_min_failed_points} points failed"
        )
        deletion_message = (
            f"on (a point fails at 99% of G_f, an element leaves when {deletion_rule})"
            if cfg.limits.enable_element_deletion
            else "off (D capped at 0.99)"
        )
        print(
            f"[damage] domain armed on {int(np.count_nonzero(lanes))} of {n_gp_total} "
            "Gauss points; "
            f"h_e = V_0^(1/3) in [{cell_length.min():.3e}, {cell_length.max():.3e}] m; deletion "
            f"{deletion_message}"
        )
        return cls(lanes, params, blocks, failure_counts)


@dataclass(slots=True)
class ConstitutiveMemory:
    """Material history and reusable scratch owned by one runtime.

    cpinv holds the inverse plastic right Cauchy-Green tensor, Cp^-1.
    w_ref/w_dev/u_plus/u_minus are stored energies per reference volume
    [J/m^3]: total, deviatoric, tensile volume and compressive volume
    parts. Their one-slot holders also support rollback. cache is
    disposable scratch; previous_F is the accepted endpoint for the next
    material increment.
    """

    cpinv: list
    w_ref: list
    w_dev: list
    u_plus: list
    u_minus: list
    stats: dict[str, float] = field(
        default_factory=lambda: {
            "dir_lag_max": 0.0,
            "n_substep": 0,
            "n_bad": 0,
            "n_flow": 0,
            "n_pfloor": 0,
        }
    )
    cache: dict | None = None
    debug_calls: int = 0
    ep_rotation: npt.NDArray[np.float64] | None = None
    # Immutable accepted raw endpoint. Rebound only after successful
    # acceptance; trial/deletion failures cannot advance the material's
    # reference endpoint.
    previous_F: npt.NDArray[np.float64] | None = None

    @classmethod
    def build(cls, cfg: Config, n_gp: int) -> ConstitutiveMemory:
        hyper = cfg.model.constitutive_model == "hyper"

        def energy_slot() -> list[npt.NDArray[np.float64] | None]:
            return [np.zeros(n_gp) if hyper or cfg.thermal.dilatation else None]

        return cls(
            cpinv=[np.broadcast_to(np.eye(3), (n_gp, 3, 3)).copy() if hyper else None],
            w_ref=energy_slot(),
            w_dev=energy_slot(),
            u_plus=energy_slot(),
            u_minus=energy_slot(),
        )


@dataclass(frozen=True, slots=True)
class ConstitutiveTrial:
    """Pending material results; the accepted-step transaction publishes.

    book holds uncommitted energies [J] and optional per-point plastic
    work. excluded selects points staged for removal, whose stored fields
    must be restored after the trial. damage holds a proposed damage
    update; neither its presence nor a completed material return accepts
    the enclosing step.
    """

    excluded: list[npt.NDArray[np.bool_] | None] = field(default_factory=lambda: [None])
    nonfinite: list[str | None] = field(default_factory=lambda: [None])
    book: dict = field(
        default_factory=lambda: {
            "plastic": 0.0,
            "plastic_plate": 0.0,
            "plastic_bullet": 0.0,
            "material_hg_work_corr": 0.0,
        }
    )
    damage: list[DamageResult | None] = field(default_factory=lambda: [None])
    damage_stats: dict[str, int] = field(
        default_factory=lambda: {
            "n_initiated": 0,
            "n_failed": 0,
            "n_complete": 0,
            "n_deleted": 0,
            "n_bad": 0,
        }
    )


@dataclass(frozen=True, slots=True)
class ConstitutiveWork:
    """Rank-local trial work and diagnostics before completion and commit.

    plastic, kink, hourglass_work_correction and point_plastic_work are
    energies [J]. plastic_work_by_body contains (target, projectile) shares
    of plastic; point_plastic_work contains that same total resolved by
    point. These shares are not extra energy terms. plastic_work_density is
    the undegraded Johnson-Cook work per current volume [J/m^3], retained
    for error reporting. has_plastic_flow reports local flow; all ranks
    still join completion. A work error matters if any rank flows; agree
    before raising.
    """

    has_plastic_flow: bool = False
    plastic: float = 0.0
    kink: float = 0.0
    plastic_work_density: npt.NDArray[np.float64] | None = None
    error: str = ""
    kink_warning: str = ""
    # the plate points' and the bullet points' share of `plastic`, the same
    # integrand masked by gp.mat_idx (0 = plate); reduced as two more SUM
    # lanes, booked with it. (output.plastic_cells) point_plastic_work
    # keeps that integrand per local point (this rank's, unreduced) for the
    # per-cell plastic-work map; None where no point integrand is formed.
    plastic_work_by_body: tuple[float, float] = (0.0, 0.0)
    # the hexahedra's published-minus-point work of the step, -1/2 (R_pub,n
    # + R_pub,n+1) · eta: one more SUM lane, booked into its named channel
    # (ConstitutiveRuntime.material_hg_work_corr), never into the balance
    # residual
    hourglass_work_correction: float = 0.0
    point_plastic_work: npt.NDArray[np.float64] | None = None


def _integrate_plastic_work(
    reference_volume_weights: npt.NDArray[np.float64],
    volume_ratio: float | npt.NDArray[np.float64],
    activity: npt.NDArray[np.float64],
    damage_factor: float | npt.NDArray[np.float64],
    plastic_work_density: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], float]:
    """Integrate current-volume plastic-work density to point energies [J].

    Multiply reference volumes [m^3], the current/reference volume ratio,
    activity, committed damage factor (1-D), and work density [J/m^3], in
    that order. Return the point energies and their rank-local sum. Thermal
    staging and later body reductions remain with their callers.
    """
    points = (
        reference_volume_weights * volume_ratio * activity * damage_factor * plastic_work_density
    )
    return points, float(np.sum(points))


# Minimum previous-step flowing-point count for requesting a lending team.
# Both constants are bound once by ConstitutiveRuntime.bind_lending_window.
LENDING_MIN_FLOWING_POINTS = 1024
# Target point count per element range; a range never splits a cell.
LENDING_TARGET_RANGE_POINTS = 64


@dataclass(frozen=True, slots=True)
class ConstitutiveRuntime:
    """Own material-point histories, accepted work and constitutive trials.

    Kinematics and card arrays share one point layout. update writes trial
    stress/plastic fields, stages work and damage, and agrees failures
    across the configured communicator. The enclosing transaction accepts
    or restores that state and commits damage/thermal history. sum/agreed
    are collective on that communicator; all ranks must call them in the
    same phase order. Damage degradation is applied separately when
    stresses become nodal force.
    """

    cfg: Config
    gp: GpLayout
    weights: GpWeights
    history: GpState
    jc: JcGpParams
    cells: CellActivity
    kernels: ConstitutiveKernels
    energy_transfers: EnergyTransfers
    memory: ConstitutiveMemory
    kinematics: KinematicFields
    trial: ConstitutiveTrial
    damage: DamageSetup
    geometry: Geometry
    displacement: ArrayField | NodalField
    velocity: ArrayField | NodalField
    degradation: ArrayField | None
    n_vertices: int
    plastic_points: list[int]
    comm: Intracomm | None = None
    # the hourglass runtime of hourglass_control = 'material' (its
    # hexahedra's 8-point material), or None
    hg_material: list = field(default_factory=lambda: [None])
    # the committed, reduced total of the named channel
    # material_hg_work_corr [J] (DeferredWork.residual)
    material_hg_work_corr: list[float] = field(default_factory=lambda: [0.0])
    # (output.plastic_cells) the committed plastic work per LOCAL point
    # [J], the plast_work integrand (material hourglass's hexahedra
    # published-minus-point work excluded), accumulated at each accepted
    # step; None until the first flow
    point_work: list[npt.NDArray[np.float64] | None] = field(default_factory=lambda: [None])
    law: J2Material = field(init=False)
    thermal: AdiabaticState | None = field(init=False, default=None)
    # Fixed reference material/layout data, not evolving point history. A
    # new material card or point layout requires a new runtime, as it does
    # for law.
    rate_enabled: bool = field(init=False)
    strain_compliance: npt.NDArray[np.float64] | None = field(init=False, default=None)
    pressure_floor: npt.NDArray[np.float64] | None = field(init=False, default=None)
    # the constitutive lending window's native entry, bound ONCE at setup
    # (bind_lending_window), else None
    lending_window: CompletionLendingWindow | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "law",
            J2Material(
                self.kernels,
                self.gp.mu,
                self.gp.kappa,
                self.jc,
                self.cfg.limits.j_comp_min,
                self.cfg.limits.j_min,
            ),
        )
        object.__setattr__(
            self, "rate_enabled", bool(np.any(self.jc.C != 0.0) and np.any(self.jc.epsdot0 > 0.0))
        )
        if self.cfg.model.constitutive_model == "hypo":
            if self.cfg.debug.store_strain_tensors:
                object.__setattr__(self, "strain_compliance", 0.5 / self.gp.mu)
            if not self.cfg.thermal.dilatation:
                object.__setattr__(
                    self,
                    "pressure_floor",
                    self.gp.kappa
                    * math.log(self.cfg.limits.j_comp_min)
                    / self.cfg.limits.j_comp_min,
                )
        if self.cfg.thermal.enable:
            plate, bullet = self.cfg.properties.plate, self.cfg.properties.bullet
            temperature = as_array(self.history.T.vec)  # type: ignore[union-attr]
            is_plate = self.gp.mat_idx == 0

            def points(name: str) -> npt.NDArray[np.float64]:
                return np.where(is_plate, getattr(plate, name), getattr(bullet, name))

            room = points("t_room")
            melt = points("t_melt")
            capacity = points("rho") * points("c_heat")
            thermal = AdiabaticState.build(
                temperature,
                room,
                melt,
                capacity,
                self.weights.reference_weights,
                self.cfg.thermal,
            )
            object.__setattr__(self, "thermal", thermal)
            if self.cfg.thermal.dilatation:
                from .thermoelastic import MeanThermoelastic

                law = MeanThermoelastic.build(
                    room,
                    capacity,
                    points("alpha_th"),
                    self.gp.kappa,
                    self.weights.reference_weights,
                    self.gp.offsets,
                    self.gp.counts,
                    self.cfg.limits.j_comp_min,
                    model=self.cfg.model.constitutive_model,
                )
                thermal.enable_expansion(law, self.kernels.thermoelastic_advance)

    def theta_star(self) -> npt.NDArray[np.float64] | None:
        return None if self.thermal is None else self.thermal.theta()

    def thermal_bulk_bound(self) -> npt.NDArray[np.float64] | None:
        """Bound the magnitude of the accepted frozen-entropy bulk tangent.

        The isothermal curvature can be signed. The entropy-coupling
        correction is nonnegative on the admitted positive-capacity branch.
        Their absolute bound supplies the volumetric part of the stiffness
        estimate.
        """
        if not self.cfg.thermal.dilatation:
            return None
        response: ThermoelasticResponse = self.thermal.volumetric_response  # type: ignore[union-attr, assignment]
        return np.abs(response.bulk_isothermal) + response.bulk_adiabatic

    def prepare_temperature(
        self,
        activity: npt.NDArray[np.float64],
        *,
        damage: DamageResult | None,
        release: npt.NDArray[np.float64] | None,
    ) -> ThermalProposal:
        thermal = self.thermal
        thermal_kwargs = {}
        if self.cfg.thermal.dilatation:
            jacobian = self.kinematics.J[0]
            if jacobian is None:
                jacobian = self.kernels.det3_closed(self.deformation())  # polar3's J formula
            stiffness = (
                1.0 - damage.D
                if damage is not None
                else 1.0 - as_array(self.history.damage.vec)
                if self.cfg.limits.enable_damage
                else np.ones(self.gp.n_gp)
            )
            thermal_activity = activity.copy()
            if self.trial.excluded[0] is not None:
                thermal_activity[self.trial.excluded[0]] = 0.0
            if self.cfg.scenario.rigid_bullet:
                thermal_activity[self.gp.mat_idx == 1] = 0.0
            # Rejected forensic geometry in whole staged/dead cells must
            # not enter a thermo solve. Their accepted energy is removed on
            # commit.
            jacobian = np.where(thermal_activity > 0.0, jacobian, thermal.jacobian)  # type: ignore[union-attr, arg-type]
            thermal_kwargs = dict(jacobian=jacobian, degradation=stiffness)
            activity = thermal_activity
        return thermal.prepare(  # type: ignore[union-attr]
            activity,
            damage=damage,
            damage_eligible_points=self.damage.lanes,
            params=self.damage.params,
            release=release,
            **thermal_kwargs,
        )

    def publish_temperature(
        self, proposal: ThermalProposal, activity: npt.NDArray[np.float64]
    ) -> None:
        """Commit the thermal proposal; refresh pressure and volume energy.

        The split uses the previously accepted temperature for plastic flow
        and the new temperature for the published volumetric state.
        """
        self.thermal.commit(proposal, activity)  # type: ignore[union-attr]
        if not self.cfg.thermal.dilatation:
            return
        live = activity > 0.0
        if self.trial.excluded[0] is not None:
            live &= ~self.trial.excluded[0]
        if self.cfg.scenario.rigid_bullet:
            live &= self.gp.mat_idx != 1
        response: ThermoelasticResponse = proposal.volumetric_response  # type: ignore[assignment]
        as_array(self.history.p.vec)[:] = np.where(live, response.pressure, 0.0)
        self.memory.u_plus[0] = np.where(live, response.positive, 0.0)
        self.memory.u_minus[0] = np.where(live, response.negative, 0.0)
        self.memory.w_ref[0] = self.memory.w_dev[0] + self.memory.u_plus[0] + self.memory.u_minus[0]

    def sum(self, value: SupportsFloat) -> float:
        """Return the global scalar sum, or the scalar itself in serial."""
        return ds.reduce_sum(self.comm, float(value)) if self.comm is not None else float(value)

    def agreed(self, flag: bool) -> bool:
        """Report collectively whether any rank set a true failure flag."""
        return (
            bool(ds.reduce_max(self.comm, float(bool(flag))))
            if self.comm is not None
            else bool(flag)
        )

    def prepare_kinematics(
        self, velocity: ArrayVector | PhysicalVector, *, defer_metric_copy: bool = False
    ) -> PreparedKinematics:
        """Prepare with the explicit current half-step velocity, not v_old.

        The caller retains v_old for rollback until the collapse verdict.
        Raw force geometry stays immutable; metric/deletion sanitation gets
        a copy. The immediate update_metrics caller defers that copy to
        deformation; until then no mutable metric F is published.
        """
        with ds.collective_phase(self.comm, "shared kinematic preparation"):
            record = self.kinematics.preparation.prepare(
                self.kernels,
                as_array(self.displacement.vec),
                as_array(velocity),
                self.n_vertices,
                self.geometry,
                self.gp.offsets,
                self.cfg.limits.j_inv_min,
                keep_L=False,
                keep_force_diagonal=self.cfg.regularization.enable_bulk_visc,
            )
            self.kinematics.F[0] = None if defer_metric_copy else record.F.copy()
            self.kinematics.inverse[0] = record.inverse
        return record

    def accept_kinematics(
        self, velocity: ArrayVector | PhysicalVector, *, commit_material: bool = False
    ) -> None:
        """Accept a force cache; advance material reference only on commit.

        A topology transaction also accepts temporary force endpoints.
        Those calls must not consume the constitutive increment or defeat
        rollback.
        """
        with ds.collective_phase(self.comm, "shared kinematic acceptance"):
            self.kinematics.preparation.accept(as_array(self.displacement.vec), as_array(velocity))
            if commit_material and self.cfg.model.constitutive_model == "hypo":
                self.memory.previous_F = self.kinematics.preparation.record.F  # type: ignore[union-attr]

    def refresh_orphan_kinematics(self, velocity: ArrayVector | PhysicalVector) -> None:
        """Refresh cached kinematics for stopped orphans, not the trial."""
        with ds.collective_phase(self.comm, "orphan kinematic refresh"):
            preparation = self.kinematics.preparation
            if preparation.record is not None and not preparation.record.matches(
                as_array(self.displacement.vec), as_array(velocity)
            ):
                was_accepted = preparation.accepted
                preparation.prepare(
                    self.kernels,
                    as_array(self.displacement.vec),
                    as_array(velocity),
                    self.n_vertices,
                    self.geometry,
                    self.gp.offsets,
                    self.cfg.limits.j_inv_min,
                    keep_L=False,
                    keep_force_diagonal=self.cfg.regularization.enable_bulk_visc,
                )
                # Refreshing an accepted state preserves its acceptance; a
                # constitutive trial still needs its later explicit commit.
                if was_accepted:
                    preparation.accept(as_array(self.displacement.vec), as_array(velocity))

    def deformation(self) -> npt.NDArray[np.float64]:
        """Return F at every Gauss point from the nodal displacement.

        F = I + sum_a u_a (x) gradN_a(x_q) over the element's vertices,
        from the reference gradient tables built by imppy/fem/operators.py
        and consumed by the kernels in imppy/fem/kinematics.py. The same
        evaluation supplies a regularized inverse retained in the kinematic
        state and its checkpoints. F feeds polar decomposition and the
        hyper update. The hypo material increment uses F and the last
        accepted F through imppy/constitutive/increment.py; force and
        damping rates have their own prepared kinematics.
        """
        record = self.kinematics.preparation.record
        if record is not None and record.matches(
            as_array(self.displacement.vec), geometry=self.geometry
        ):
            F_gp, Finv_gp = record.F.copy(), record.inverse
        else:
            F_gp, Finv_gp = self.kernels.gp_deformation(
                as_array(self.displacement.vec),
                self.n_vertices,
                self.geometry.elverts,
                self.geometry.gp2el,
                self.geometry.gradN,
                self.cfg.limits.j_inv_min,
            )
        self.kinematics.F[0] = F_gp
        self.kinematics.inverse[0] = Finv_gp
        return F_gp

    def _gn_kink_mismatch(
        self,
        s_old: npt.NDArray[np.float64],
        s_trial: npt.NDArray[np.float64],
        mask_pl: npt.NDArray[np.bool_],
        scale_pl: npt.NDArray[np.float64],
        jacobian_weights: float | npt.NDArray[np.float64],
        active_weights: npt.NDArray[np.float64],
        damage_weights: float | npt.NDArray[np.float64],
        *,
        dR: npt.NDArray[np.float64] | None,
        n_gp: int,
        mgp_diag: npt.NDArray[np.float64],
        mu_gp: npt.NDArray[np.float64],
    ) -> tuple[float, str]:
        """Local optional GN split mismatch; completion owns its agreement.

        `dR` is the Green-Naghdi rotation increment, the (n_gp, 3, 3) array
        parked by StabilityRuntime.update_metrics (None before the first
        step: the identity). Both stress arrays have six Voigt rows over
        those n_gp points.
        """
        try:
            from imppy.fem.kinematics import sym_from_components

            dRm = np.broadcast_to(np.eye(3), (n_gp, 3, 3)) if dR is None else dR
            Sn = sym_from_components(*s_old)
            Srot = np.einsum("gij,gjk,glk->gil", dRm, Sn, dRm)
            dot_ns = (
                Srot[:, 0, 0] * s_trial[0]
                + Srot[:, 1, 1] * s_trial[1]
                + Srot[:, 2, 2] * s_trial[2]
                + 2.0
                * (
                    Srot[:, 0, 1] * s_trial[3]
                    + Srot[:, 1, 2] * s_trial[4]
                    + Srot[:, 0, 2] * s_trial[5]
                )
            )
            tr2 = (
                s_trial[0] ** 2
                + s_trial[1] ** 2
                + s_trial[2] ** 2
                + 2.0 * (s_trial[3] ** 2 + s_trial[4] ** 2 + s_trial[5] ** 2)
            )
            residual = np.zeros(n_gp)
            residual[mask_pl] = (
                (1.0 - scale_pl) / (4.0 * mu_gp[mask_pl]) * (tr2[mask_pl] - dot_ns[mask_pl])
            )
            return float(
                np.sum(mgp_diag * jacobian_weights * active_weights * damage_weights * residual)
            ), ""
        except Exception as exc:
            return 0.0, f"{type(exc).__name__}: {exc}"

    def _mean_dilatation_J(self, F_gp: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the element-mean volume ratio v/V at every Gauss point.

        The mean dilatation of the multiplicative path: the pressure and
        the volumetric energy are evaluated on the element's mean J, the
        deviatoric part on the point's own F
        (imppy/constitutive/multiplicative.py, MEAN DILATATION). It is the
        counterpart of the hypo path's B-bar on tr D, and it is needed for
        the same reason: fully integrated trilinear hexes lock in the
        isochoric plastic flow when the volumetric response is evaluated
        point by point unless the volumetric mode is treated separately.
        Reference weights:
        J-bar = int J dV / int dV, which is v/V exactly.
        """
        # Raw signed det F: an element with any non-finite, inverted or
        # collapsed point gets NaN on every one of its points
        # (element_mean_J), so no fabricated value enters the mean and the
        # kernel flags the whole element.
        return self.kernels.element_mean_J(
            self.kernels.det3_closed(F_gp),
            self.weights.reference_weights,
            self.gp.offsets,
            self.gp.counts,
            self.cfg.limits.j_min,
        )

    def _record_multiplicative_diagnostics(
        self, res: MultiplicativeStep, _dead_trial: npt.NDArray[np.bool_]
    ) -> None:
        """Record failures, return-map statistics and pressure floors."""
        # An ACTIVE lane the update could not commit is the first evidence
        # of constitutive failure: recorded for the controlled abort, never
        # erased.
        returned_bad = res.bad
        retained = ~_dead_trial
        bad_active = returned_bad & retained
        if self.cfg.scenario.rigid_bullet:
            deformable = self.gp.mat_idx != 1
            bad_active &= deformable
            retained &= deformable
        if np.any(bad_active) and self.trial.nonfinite[0] is None:
            first_bad = int(np.where(bad_active)[0][0])
            self.trial.nonfinite[0] = (
                f"multiplicative update: {int(bad_active.sum())} active GPs not committed "
                f"(non-finite F or metric, corrupt metric or plastic strain, non-positive mean J, "
                f"collapsed stretch, no root within the ray budget, or an increment outside its "
                f"bracket); first GP {first_bad}, material {int(self.gp.mat_idx[first_bad])}"
            )
        self.memory.stats["dir_lag_max"] = max(self.memory.stats["dir_lag_max"], float(res.dir_lag))
        self.memory.stats["n_substep"] += int(res.n_substep)
        self.memory.stats["n_bad"] += int(np.count_nonzero(bad_active))
        self.memory.stats["n_flow"] += int(res.idx_pl.size)
        # Retained deformable points enter the pressure-clamp assessment
        # under HYPER_PRESSURE_FLOOR_ENGAGED; deleted/staged and rigid
        # points do not.
        floor_count = int(np.count_nonzero(res.pfloor & retained))
        if self.cfg.thermal.dilatation:
            # Both pre/post thermal floors are counted once at the accepted
            # thermal transaction, after its globally agreed temperature
            # solve.
            floor_count = 0
        self.memory.stats["n_pfloor"] += floor_count
        if floor_count:
            self.energy_transfers.pclamp_events += floor_count
            self.energy_transfers.pclamp_steps += 1

    def _publish_multiplicative_history(
        self, res: MultiplicativeStep, _dead_trial: npt.NDArray[np.bool_]
    ) -> None:
        """Write returned metric, energies, stress in original order."""
        hist = self.history
        self.memory.cpinv[0] = res.cpinv
        stress, pressure, trial_equivalent, w_ref = res.s_dev, res.p, res.seq_trial, res.w_ref
        has_excluded = np.any(_dead_trial)
        if has_excluded:
            # Deleted/staged points carry no stress or energy in this
            # trial.
            stress = stress.copy()
            stress[:, _dead_trial] = 0.0
            pressure = np.where(_dead_trial, 0.0, pressure)
            trial_equivalent = np.where(_dead_trial, 0.0, trial_equivalent)
            w_ref = np.where(_dead_trial, 0.0, w_ref)
        self.memory.w_ref[0] = w_ref
        w_dev, u_plus, u_minus = res.w_dev, res.u_plus, res.u_minus
        if has_excluded:
            w_dev = np.where(_dead_trial, 0.0, w_dev)
            u_plus = np.where(_dead_trial, 0.0, u_plus)
            u_minus = np.where(_dead_trial, 0.0, u_minus)
        self.memory.w_dev[0], self.memory.u_plus[0], self.memory.u_minus[0] = w_dev, u_plus, u_minus
        for component, fem_field in zip(
            stress, (hist.s11, hist.s22, hist.s33, hist.s12, hist.s23, hist.s13)
        ):
            as_array(fem_field.vec)[:] = component
        as_array(hist.p.vec)[:] = pressure
        as_array(hist.seq.vec)[:] = trial_equivalent
        as_array(hist.eqp.vec)[:] = res.eqp

    def _multiplicative_work(
        self,
        res: MultiplicativeStep,
        ep_before: npt.NDArray[np.float64],
        theta: npt.NDArray[np.float64] | None,
        use_rate: bool,
        _ca_gp: npt.NDArray[np.float64],
    ) -> ConstitutiveWork:
        """Form local plastic work and its thermal and kink diagnostics."""
        jc, gpw, gp, hist = self.jc, self.weights, self.gp, self.history
        work = ConstitutiveWork(has_plastic_flow=bool(res.idx_pl.size))
        if self.comm is None and not work.has_plastic_flow:
            return work
        idx = res.idx_pl
        dep_pl = res.dep_pl
        ln_pd = res.ln_rate_pl if use_rate else None
        try:
            work_density = np.zeros(gp.n_gp)
            work_density[idx] = jc_plastic_work_vec(
                ep_before[idx],
                dep_pl,
                ln_pd,
                A=jc.A[idx],
                B=jc.B[idx],
                n=jc.n[idx],
                C=(jc.C[idx] if use_rate else 0.0),
                m=jc.m[idx],
                theta_star_arr=None if theta is None else theta[idx],
                cap=jc.eqp_cap[idx],
            )
            jacobian = self.kinematics.J[0]
            volume_factor = (
                np.maximum(jacobian, self.cfg.limits.j_min) if jacobian is not None else 1.0
            )
            # Effective-stress work is degraded by the committed damage
            # used in the corrector, not by this step's damage trial.
            committed_stiffness = (
                (1.0 - as_array(hist.damage.vec)) if self.cfg.limits.enable_damage else 1.0
            )
            point_work, plastic_energy = _integrate_plastic_work(
                gpw.reference_weights, volume_factor, _ca_gp, committed_stiffness, work_density
            )
            if self.thermal is not None:
                self.thermal.stage_plastic(volume_factor * committed_stiffness * work_density)
            kink = 0.0
            # Released elastic energy per reference volume minus plastic
            # work per current volume times J: a diagnostic, never
            # mechanical work.
            if self.cfg.debug.kink_diagnostic:
                reference_release = np.zeros(gp.n_gp)
                reference_release[idx] = res.release_pl
                kink = float(
                    np.sum(
                        gpw.reference_weights
                        * _ca_gp
                        * committed_stiffness
                        * (reference_release - volume_factor * work_density)
                    )
                )
            is_plate = gp.mat_idx == 0
            body_work = (float(np.sum(point_work[is_plate])), float(np.sum(point_work[~is_plate])))
            work = ConstitutiveWork(
                has_plastic_flow=work.has_plastic_flow,
                plastic=plastic_energy,
                kink=kink,
                plastic_work_density=work_density,
                plastic_work_by_body=body_work,
                point_plastic_work=point_work,
            )
        except Exception as accounting_error:
            if self.comm is None:
                raise RuntimeError(
                    "multiplicative plastic-energy accounting failed"
                ) from accounting_error
            work = ConstitutiveWork(
                has_plastic_flow=work.has_plastic_flow,
                error="multiplicative plastic-energy accounting failed: "
                f"{type(accounting_error).__name__}: {accounting_error}",
            )
        return work

    def _update_multiplicative(self, dt: float) -> tuple[float, ConstitutiveWork]:
        """Update multiplicative trial histories; return (max_dep, work).

        The material law uses the projected deformation and element-mean
        volume. Diagnostics precede history writes; staged state is
        restored before damage, and optional tensor/rigid handling retains
        its order.
        """
        gp, hist = self.gp, self.history
        dt_eff = float(dt)
        if not np.isfinite(dt_eff) or dt_eff <= 0.0:
            raise ValueError(f"constitutive update requires finite dt > 0, got {dt!r}")
        F_gp = self.kinematics.F[0]
        if F_gp is None:
            # the setup call, before any step's kinematics: evaluate F now
            F_gp = self.deformation()
        use_rate = self.rate_enabled
        _ca_gp = gp.active_weights(self.cfg, self.cells)
        # Deleted elements (activity 0) carry no evolving mechanical state.
        # Existing elements keep evolving; activity weights force, mass and
        # energy.
        _dead_gp = _ca_gp <= 0.0
        # the lanes STAGED for collapse deletion sit out the step like dead
        # lanes -- no flow, no evidence, zero outputs -- while their state
        # (cpinv, eqp) stays untouched until the deletion is committed
        _prov = self.trial.excluded[0]
        _dead_trial = _dead_gp if _prov is None else (_dead_gp | _prov)
        allow = ~_dead_trial
        excluded_snapshot = (
            self._snapshot_excluded_points()
        )  # (TRANSACTION) the staged lanes' state, put back at the end
        if self.cfg.scenario.rigid_bullet:
            allow &= gp.mat_idx != 1
        # Taylor validation uses a genuinely elastic anvil, as on the hypo
        # path.
        if self.cfg.scenario.taylor:
            allow &= gp.mat_idx != 0
        ep_before = as_array(hist.eqp.vec).copy()
        theta = self.theta_star()
        workspace = None
        factory = getattr(self.kernels, "multiplicative_workspace", None)
        if factory is not None:
            # Snapshots exclude this transient cache and clear it on
            # rollback.
            if self.memory.cache is None:
                self.memory.cache = {}
            key = (
                "multiplicative",
                gp.n_gp,
                bool(self.cfg.debug.store_strain_tensors),
                bool(self.cfg.debug.kink_diagnostic),
            )
            if key not in self.memory.cache:
                self.memory.cache[key] = factory(gp.n_gp, want_tensors=key[2], want_release=key[3])
            workspace = self.memory.cache[key]
        res = self.law.multiplicative_trial(
            F=F_gp,
            cpinv=self.memory.cpinv[0],
            eqp=ep_before,
            dt=dt_eff,
            use_rate=use_rate,
            allow=allow,
            store_tensors=bool(self.cfg.debug.store_strain_tensors),
            volumetric_j=self._mean_dilatation_J(F_gp),
            theta_star=theta,
            J_th_bar=(
                self.thermal.volumetric_response.expansion if self.cfg.thermal.dilatation else None  # type: ignore[union-attr]
            ),
            want_release=bool(self.cfg.debug.kink_diagnostic),
            **({"_workspace": workspace} if workspace is not None else {}),
        )
        self._record_multiplicative_diagnostics(res, _dead_trial)
        self._publish_multiplicative_history(res, _dead_trial)
        self._restore_excluded_points(excluded_snapshot)
        max_dep = float(res.dep_pl.max()) if res.dep_pl.size else 0.0
        # The damage domain after the corrector, at fixed D_n, on the
        # flowing lanes: a TRIAL state, committed at the accepted step
        # (CellTransactions.commit_constitutive_step). q is the Cauchy von
        # Mises the return reached (the yield), p the mean-dilatation
        # pressure, J the point's own det F.
        if self.damage.params is not None:
            self._damage_trial(
                idx=res.idx_pl,
                dep=res.dep_pl,
                ep_old=ep_before[res.idx_pl],
                q=res.q_pl,
                p=res.p[res.idx_pl],
                ln_rate=(res.ln_rate_pl if use_rate else None),
                dt=dt_eff,
                theta_star=None if theta is None else theta[res.idx_pl],
            )

        self.plastic_points[0] += int(res.idx_pl.size)  # plastic points per rank
        work = self._multiplicative_work(res, ep_before, theta, use_rate, _ca_gp)
        if self.cfg.debug.store_strain_tensors:
            for _a, _gf in zip(res.e_log, hist.e):  # type: ignore[arg-type]
                as_array(_gf.vec)[:] = _a
            increment = np.zeros((6, gp.n_gp))
            increment[:, res.idx_pl] = res.dep6_pl
            self._advance_plastic_tensor(increment, ~_dead_trial)
            self._restore_excluded_points(excluded_snapshot)

        # A rigid body carries no continuum stress or strain state -- the
        # same postcondition the hypo path enforces after its commit, here
        # after this one: fields, stored energy and the plastic metric of
        # the bullet's points are the reference state, so no elastic stress
        # of a projected rigid motion survives into the force.
        if self.cfg.scenario.rigid_bullet:
            _bm_rig = self._reset_rigid_fields()
            self.memory.w_ref[0][_bm_rig] = 0.0
            self.memory.w_dev[0][_bm_rig] = 0.0
            self.memory.u_plus[0][_bm_rig] = 0.0
            self.memory.u_minus[0][_bm_rig] = 0.0
            self.memory.cpinv[0][_bm_rig] = np.eye(3)
        return max_dep, work

    def update(self, dt: float) -> float:
        """Write provisional state; agree work, clamp and failure evidence.

        Each call updates the FEM trial histories over a physical interval;
        unlike J2Material trials, this method writes its owned buffers. A
        retry must restore them through the enclosing transaction. Initial
        state setup does not call update. Sum disjoint GP events, then
        count the step once if ANY worker clamped. Agreement is outside
        both local kernel branches, so the empty master participates too.
        Keep evidence from forensic trials, as in serial; deletion
        snapshots are taken afterwards and therefore restore the same
        agreed counters.
        """
        return ConstitutiveRuntime._update(self, dt, None)[0]

    def update_with_verdict(
        self, dt: float, verdict_lanes: _VerdictLanes
    ) -> tuple[float, npt.NDArray[np.float64]]:
        """Advance the material; combine transaction flags with trial work.

        After the local return, `verdict_lanes()` supplies four flags in
        order: nonfinite trial state, constraint failure, EQP crossing,
        nonfinite field. Their counts share the work/event SUM; a positive
        count means at least one rank flagged that condition. Return (local
        max_dep, agreed counts). The caller reduces the largest plastic
        increment where it is consumed.

        Under MPI, a raising callback or malformed flag list joins
        completion before the agreed failure is raised. Serial errors
        propagate directly.
        """
        return ConstitutiveRuntime._update(self, dt, verdict_lanes)

    def bind_lending_window(self, contact_extension: ModuleType) -> int:
        """Bind borrower services and completion lending once, at setup.

        Requires a completion communicator and an existing contact lending
        window. The constitutive extension borrows the contact services
        table; this runtime retains the native completion callable. Each
        update calls it immediately before the SUM, entering MPI_Ibarrier
        and lending while waiting. A rank using a local fallback still
        lends to eligible peers.

        Return zero for an ineligible model, otherwise the services
        address. Native setup errors propagate; a second binding is
        rejected.
        """
        if self.comm is None:
            raise RuntimeError(
                "the constitutive lending window needs the completion communicator (MPI)"
            )
        if self.lending_window is not None:
            raise RuntimeError("the constitutive lending window is bound once, at setup")
        # Only configuration/bundle exclusions are uniform across this run.
        # A rank with no local fused work must still lend to eligible
        # peers.
        if not self._hypo_step_model_enabled():
            return 0
        from imppy.mpi.execution import CompletionLendingWindow

        address = int(contact_extension.constitutive_lending_services())
        if address and getattr(self.kernels, "hypo_step", None) is not None:
            import importlib

            from imppy.constitutive.kernels import _CPP_MODULE

            importlib.import_module(_CPP_MODULE).set_hypo_step_lending(
                address, LENDING_MIN_FLOWING_POINTS, LENDING_TARGET_RANGE_POINTS
            )
        object.__setattr__(
            self,
            "lending_window",
            CompletionLendingWindow.bind(contact_extension.constitutive_lend_window, self.comm),
        )
        return address

    @overload
    def _update(self, dt: float, verdict_lanes: None) -> tuple[float, None]: ...

    @overload
    def _update(
        self, dt: float, verdict_lanes: _VerdictLanes
    ) -> tuple[float, npt.NDArray[np.float64]]: ...

    def _update(
        self, dt: float, verdict_lanes: _VerdictLanes | None
    ) -> tuple[float, npt.NDArray[np.float64] | None]:
        events, steps = self.energy_transfers.pclamp_events, self.energy_transfers.pclamp_steps
        error = ""
        try:
            max_dep, work = self._update_plasticity_local(dt)
        except Exception as exc:
            if self.comm is None:
                raise
            max_dep, work = 0.0, ConstitutiveWork()
            error = f"rank {self.comm.rank}: {type(exc).__name__}: {exc}"
        lanes = []
        if verdict_lanes is not None:
            try:
                lanes = [float(bool(flag)) for flag in verdict_lanes()]
            except Exception as exc:
                if self.comm is None:
                    raise
                error = (
                    error or f"rank {self.comm.rank}: verdict evidence: {type(exc).__name__}: {exc}"
                )
            if len(lanes) != 4:  # a raising or malformed evidence list is a failed completion
                if self.comm is None:
                    raise ValueError(f"verdict evidence has {len(lanes)} flags, expected 4")
                error = (
                    error
                    or f"rank {self.comm.rank}: verdict evidence has {len(lanes)} flags, expected 4"
                )
                lanes = [0.0] * 4
        window = self.lending_window
        if window is not None:
            # the constitutive lending window: on every path that reaches
            # the completion SUM, immediately before it, one MPI_Ibarrier
            # on the SUM's communicator during which this rank lends its
            # core to the hypo-step teams of the ranks that asked; the SUM
            # below is unchanged
            window()
        values = [
            work.plastic,
            self.energy_transfers.pclamp_events - events,
            work.has_plastic_flow,
            work.kink,
            bool(error),
            bool(work.error),
            work.plastic_work_by_body[0],
            work.plastic_work_by_body[1],
            work.hourglass_work_correction,
        ]
        fixed_count = len(values)
        values.extend(lanes)
        totals = ds.reduce_sum(self.comm, np.asarray(values, dtype=float))
        (
            plastic,
            n_clamp,
            flow,
            kink,
            failed,
            work_failed,
            plastic_plate,
            plastic_bullet,
            hourglass_work_correction,
        ) = totals[:fixed_count]
        counts = totals[fixed_count:] if verdict_lanes is not None else None
        n_clamp = int(n_clamp)
        self.energy_transfers.pclamp_events = events + n_clamp
        self.energy_transfers.pclamp_steps = steps + int(n_clamp > 0)
        if failed or (flow and work_failed):
            # All peers reached completion, including failed/empty ranks.
            # Strings travel only on failure; no extra healthy-path
            # agreement.
            errors = self.comm.allgather(error or work.error)  # type: ignore[union-attr]
            ds.COMMUNICATION.mpi["allgather"] += 1
            raise RuntimeError("constitutive completion: " + "; ".join(e for e in errors if e))
        if not np.isfinite(hourglass_work_correction):
            # the reduced total is the same on every rank: an agreed first
            # evidence, never a booked NaN
            if self.trial.nonfinite[0] is None:
                self.trial.nonfinite[0] = (
                    "material hourglass published-minus-point work booking: "
                    f"{float(hourglass_work_correction)!r}"
                )
        elif hourglass_work_correction != 0.0:
            self.trial.book["material_hg_work_corr"] += float(
                hourglass_work_correction
            )  # committed with the step (transactions)
        if flow:
            if np.isfinite(plastic) and plastic > 0.0:
                self.trial.book["plastic"] += float(plastic)
                self.trial.book["plastic_plate"] += float(plastic_plate)
                self.trial.book["plastic_bullet"] += float(plastic_bullet)
                if self.cfg.output.plastic_cells and work.point_plastic_work is not None:
                    # (output.plastic_cells) the same integrand per local
                    # point, booked with the step: REBOUND, never mutated
                    # in place, so the transaction's snapshot (a shallow
                    # dict copy) restores it on rollback
                    _prev = self.trial.book.get("plastic_points")
                    self.trial.book["plastic_points"] = (
                        work.point_plastic_work.copy()
                        if _prev is None
                        else _prev + work.point_plastic_work
                    )
            elif not np.isfinite(plastic) and self.trial.nonfinite[0] is None:
                plastic_work_density = (
                    work.plastic_work_density
                    if work.plastic_work_density is not None
                    else np.empty(0)
                )
                bad = np.flatnonzero(~np.isfinite(plastic_work_density))
                self.trial.nonfinite[0] = (
                    f"plastic-work booking: dE_pl={float(plastic)!r}, "
                    f"{bad.size} non-finite work densities, first GP "
                    f"{int(bad[0]) if bad.size else -1}, mat "
                    f"{int(self.gp.mat_idx[bad[0]]) if bad.size else -1}"
                )
            if np.isfinite(kink):
                self.energy_transfers.kink_total += float(kink)
            if work.kink_warning and not self.energy_transfers.kink_warned:
                print(f"(KINK) diagnostic failed: {work.kink_warning}")
                self.energy_transfers.kink_warned = True
        return max_dep, counts

    def _prepare_hypo_workspace(
        self,
    ) -> tuple[dict[str, Any], npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None]:
        """Reuse scratch and retain old stress for kink diagnostics."""
        hist = self.history
        if self.memory.cache is None:
            nGP = int(as_array(hist.p.vec).size)
            cache = {}
            cache["s_old"] = (
                np.empty((6, nGP), dtype=float)
                if self.cfg.debug.kink_diagnostic and self.cfg.model.stress_rate == "gn"
                else None
            )
            cache["dep_tensor"] = (
                np.empty((6, nGP), dtype=float) if self.cfg.debug.store_strain_tensors else None
            )
            self.memory.cache = cache
        else:
            cache = self.memory.cache
        s_old = cache["s_old"]
        dep_tensor = cache.get("dep_tensor")
        if s_old is not None:
            # Copy each component immediately after its read, including on
            # failure.
            for component, name in enumerate(("s11", "s22", "s33", "s12", "s23", "s13")):
                s_old[component, :] = as_array(getattr(hist, name).vec)
        return cache, s_old, dep_tensor

    def _sanitize_hypo_trial(
        self,
        trial_stress: npt.NDArray[np.float64],
        stored_stress: tuple[npt.NDArray[np.float64], ...],
        seq: npt.NDArray[np.float64],
        dead: npt.NDArray[np.bool_],
        staged: npt.NDArray[np.bool_] | None,
    ) -> npt.NDArray[np.float64]:
        """Clear excluded/invalid trials while retaining the first refusal.

        Stress and equivalent-stress arrays are live views acquired by the
        predictor. Deleted points lose stored stress; staged points keep it
        for restoration. Diagnostics retain component, equivalent, mean
        order.
        """
        hist = self.history
        dead_trial = dead if staged is None else (dead | staged)
        has_excluded = np.any(dead_trial)
        if has_excluded:
            for component in trial_stress:
                component[dead_trial] = 0.0
        pressure = None
        has_deleted = has_excluded if staged is None else np.any(dead)
        if has_deleted:
            seq[dead] = 0.0
            pressure = as_array(hist.p.vec)
            pressure[dead] = 0.0
            for component in stored_stress:
                component[dead] = 0.0
        active = None  # Form the diagnostic mask only when a non-finite field needs it.
        any_bad_trial = False
        for k, component in enumerate(trial_stress):
            bad = ~np.isfinite(component)
            if np.any(bad):
                any_bad_trial = True
                if active is None:
                    active = ~dead_trial
                bad_active = bad & active
                if np.any(bad_active) and self.trial.nonfinite[0] is None:
                    first = int(np.where(bad_active)[0][0])
                    self.trial.nonfinite[0] = (
                        f"non-finite trial stress component {k} on active GP {first}"
                    )
                component[bad] = 0.0
        bad = ~np.isfinite(seq)
        if np.any(bad):
            if active is None:
                active = ~dead_trial
            bad_active = bad & active
            if np.any(bad_active) and self.trial.nonfinite[0] is None:
                first = int(np.where(bad_active)[0][0])
                self.trial.nonfinite[0] = f"non-finite equivalent trial stress on active GP {first}"
            seq[bad] = 0.0
        if pressure is None:
            pressure = as_array(hist.p.vec)
        bad = ~np.isfinite(pressure)
        if np.any(bad):
            if active is None:
                active = ~dead_trial
            bad_active = bad & active
            if np.any(bad_active) and self.trial.nonfinite[0] is None:
                first = int(np.where(bad_active)[0][0])
                self.trial.nonfinite[0] = f"non-finite mean stress on active GP {first}"
            pressure[bad] = 0.0
        if any_bad_trial and self.memory.debug_calls <= 5:
            print(
                f"  Cleared nonfinite trial stress at call {self.memory.debug_calls} "
                f"(invalid active lanes recorded as material refusal evidence)"
            )
        return pressure

    def _hypo_work(
        self,
        _R: HypoReturn,
        mask_pl: npt.NDArray[np.bool_],
        s_old: npt.NDArray[np.float64] | None,
        s_trial: npt.NDArray[np.float64],
        v_seq: npt.NDArray[np.float64],
        activity: npt.NDArray[np.float64],
    ) -> ConstitutiveWork:
        """Integrate work with committed damage; stage heat/diagnostics."""
        gpw, gp, hist = self.weights, self.gp, self.history
        work = ConstitutiveWork(has_plastic_flow=bool(np.any(mask_pl)))
        if self.comm is None and not work.has_plastic_flow:
            return work
        # IMPY_PD_PROBE distinguishes localized plastic flow from
        # widespread small increments by reporting their size and trial
        # overshoot.
        if self.cfg.debug.pd_probe and work.has_plastic_flow:
            dep_pl = _R.dep[mask_pl]
            yield_stress = _R.yield_pl
            overshoot = v_seq[mask_pl] - yield_stress
            positive_increment = dep_pl > 0.0
            if np.any(positive_increment):
                increments = dep_pl[positive_increment]
                message = (
                    f"  PDPROBE step={self.memory.debug_calls}: "
                    f"nGP_plastic={int(positive_increment.sum())}, "
                    f"dep median={np.median(increments):.3e} max={increments.max():.3e}, "
                )
                overshoot_ratio = np.median(
                    overshoot[positive_increment]
                    / np.maximum(yield_stress[positive_increment], 1.0)
                )
                message += f"overshoot/yield median={overshoot_ratio:.3e}, "
                bodies = gp.mat_idx[mask_pl][positive_increment]
                print(
                    f"{message}mat split "
                    f"plate/bull={int((bodies == 0).sum())}/{int((bodies == 1).sum())}"
                )

        try:
            # Current-volume density: integrate reference weights, floored
            # J, activity and committed (1-D), retaining that
            # multiplication order.
            work_density = _R.work_density
            committed_stiffness = (
                (1.0 - as_array(hist.damage.vec)) if self.cfg.limits.enable_damage else 1.0
            )
            jacobian = self.kinematics.J[0]
            volume_factor = (
                np.maximum(jacobian, self.cfg.limits.j_min) if jacobian is not None else 1.0
            )
            point_work, plastic_energy = _integrate_plastic_work(
                gpw.reference_weights, volume_factor, activity, committed_stiffness, work_density
            )
            if self.thermal is not None:
                self.thermal.stage_plastic(volume_factor * committed_stiffness * work_density)
            # Elastic/plastic-kink algorithmic mismatch diagnostic: flowing
            # GP r_miss = (1-scale)/(4mu)*(|s_tr|^2 - s_n_rot:s_tr)*V,
            # s_n_rot = dR s_old dR^T. Never booked as mechanical work.
            kink, warning = 0.0, ""
            if self.cfg.debug.kink_diagnostic and self.cfg.model.stress_rate == "gn":
                kink, warning = self._gn_kink_mismatch(
                    s_old,  # type: ignore[arg-type]
                    s_trial,
                    mask_pl,
                    _R.scale_pl,
                    volume_factor,
                    activity,
                    committed_stiffness,
                    dR=self.kinematics.rotation[0],
                    n_gp=gp.n_gp,
                    mgp_diag=gpw.reference_weights,
                    mu_gp=gp.mu,
                )
            is_plate = gp.mat_idx == 0
            body_work = (float(np.sum(point_work[is_plate])), float(np.sum(point_work[~is_plate])))
            work = ConstitutiveWork(
                has_plastic_flow=work.has_plastic_flow,
                plastic=plastic_energy,
                kink=kink,
                plastic_work_density=work_density,
                kink_warning=warning,
                plastic_work_by_body=body_work,
                point_plastic_work=point_work,
            )
        except Exception as accounting_error:
            if self.comm is None:
                raise RuntimeError("V2 plastic-energy accounting failed") from accounting_error
            work = ConstitutiveWork(
                has_plastic_flow=work.has_plastic_flow,
                error="V2 plastic-energy accounting failed: "
                f"{type(accounting_error).__name__}: {accounting_error}",
            )
        return work

    def _merge_hourglass_work(
        self,
        work: ConstitutiveWork,
        max_dep: float,
        result: tuple[
            tuple[float, ...],
            int,
            float,
            float,
            _CellEnergies | None,
        ],
    ) -> tuple[float, ConstitutiveWork]:
        """Merge material-hourglass work and sparse (indices, energies).

        Rebind the point-work array so an earlier substep or rollback
        snapshot keeps its own values. The correction work can exist
        without plastic flow.
        """
        (
            (hourglass_plate_work, hourglass_bullet_work),
            hourglass_flow_count,
            hourglass_max_increment,
            hourglass_work_correction,
            hourglass_point_work,
        ) = result
        self.plastic_points[0] += hourglass_flow_count
        max_dep = max(max_dep, hourglass_max_increment)
        # Hourglass correction work alone does not imply plastic flow.
        hourglass_has_plastic_flow = bool(
            hourglass_flow_count or hourglass_plate_work or hourglass_bullet_work
        )
        if hourglass_has_plastic_flow or hourglass_work_correction:
            merged_points = work.point_plastic_work
            if hourglass_has_plastic_flow and hourglass_point_work is not None:
                # The centroid lane carries its cell's eight-point
                # integral, not eight separate output points. Rebind the
                # trial receipt: an earlier substep/rollback owner must not
                # be mutated.
                merged_points = (
                    np.zeros(self.gp.n_gp) if merged_points is None else merged_points.copy()
                )
                merged_points[hourglass_point_work[0]] += hourglass_point_work[1]
            work = replace(
                work,
                has_plastic_flow=work.has_plastic_flow or hourglass_has_plastic_flow,
                plastic=work.plastic + hourglass_plate_work + hourglass_bullet_work,
                plastic_work_by_body=(
                    work.plastic_work_by_body[0] + hourglass_plate_work,
                    work.plastic_work_by_body[1] + hourglass_bullet_work,
                ),
                hourglass_work_correction=work.hourglass_work_correction
                + hourglass_work_correction,
                point_plastic_work=merged_points,
            )

        return max_dep, work

    def _update_plasticity_local(self, dt: float) -> tuple[float, ConstitutiveWork]:
        """Run J2 radial return with Johnson-Cook damage at Gauss points.

        Cached temporaries and rank-local NumPy/OpenMP updates, with
        safeguarded Newton and dual stopping criteria. On
        constitutive_model = hyper this dispatches to
        _update_multiplicative.

        Returns the local largest equivalent-plastic-strain increment and
        work packet. This method contains no MPI calls. Material cards,
        weights, layout and histories belong to this runtime, along with
        parked kinematics, trial bookkeeping and scratch. No state is read
        from the driver or stored on a shared function object.
        """
        # The multiplicative path has its own step: numpy on the projected
        # F, the same bookkeeping after it (_update_multiplicative, above).
        if self.cfg.model.constitutive_model == "hyper":
            return self._update_multiplicative(dt)

        # ----- constants & effective step (hypo deviatoric model only)
        # -----
        jc, gpw, gp, hist = self.jc, self.weights, self.gp, self.history
        dt_eff = float(dt)
        excluded_snapshot = (
            self._snapshot_excluded_points()
        )  # (TRANSACTION) the staged lanes' state, put back at the end
        if not np.isfinite(dt_eff) or dt_eff <= 0.0:
            raise ValueError(f"constitutive update requires finite dt > 0, got {dt!r}")
        # Debug call counter
        self.memory.debug_calls += 1
        # Per-GP elastic constants for radial return
        inv2mu = self.strain_compliance
        use_rate = self.rate_enabled

        cache, s_old, dep_tensor = self._prepare_hypo_workspace()

        # Local NumPy/OpenMP kernels own their execution; no FEM assembly
        # here. Material strain comes from endpoint geometry. A chord
        # velocity evaluated with F_new^-1 is not an objective finite
        # strain. Keep raw instantaneous velocity rates with their force
        # owner.
        from imppy.constitutive.increment import objective_increment

        if self.kinematics.F[0] is None:
            self.deformation()
        _ca_gp = gp.active_weights(self.cfg, self.cells)
        _active_gp = _ca_gp > 0.0
        _staged_gp = self.trial.excluded[0]
        _rate_gp = _active_gp if _staged_gp is None else (_active_gp & ~_staged_gp)
        if self.cfg.scenario.rigid_bullet:
            _rate_gp = _rate_gp & (gp.mat_idx != 1)
        # The Taylor anvil remains elastic: only its plastic-flow mask
        # below excludes it. Its deformation must still create stress.
        if self._hypo_step_admitted():
            cell_increment, deviator, rotation = self.kernels.material_increment(  # type: ignore[misc]
                self.kinematics.F[0],
                self.memory.previous_F,
                gpw.reference_weights,
                gp.offsets,
                gp.counts,
                _rate_gp,
                self.cfg.model.stress_rate,
                self.kinematics.rotation[0],
            )
            cache.pop("s_trial", None)
            return self._hypo_step(
                dt_eff,
                None,
                deviator,
                use_rate,
                excluded_snapshot,
                rotation,
                cell_increment=cell_increment,
            )
        increment = objective_increment(
            self.kernels,
            self.kinematics.F[0],
            self.memory.previous_F,
            dt_eff,
            gpw.reference_weights,
            gp.offsets,
            gp.counts,
            _rate_gp,
            rate=self.cfg.model.stress_rate,
            total_rotation=self.kinematics.rotation[0],
            volumetric=not self.cfg.thermal.dilatation,
        )
        trD_k, Ddev_k = increment.trace, increment.deviator
        material_rotation = increment.rotation
        # Reference orchestration remains for Python kernels, startup
        # checks and modeling paths not covered by the fused step. Native
        # fusion uses the same objective law with dimensionless increments
        # above.
        s_trial = cache.get("s_trial")
        if s_trial is None:
            # Recreate before the fallback publishes volumetric history.
            s_trial = cache["s_trial"] = np.empty((6, int(as_array(hist.p.vec).size)), dtype=float)
        # Activity cannot change during this local trial. Share its
        # existence mask; activity weights scale work separately.
        trD_dt = (trD_k * _rate_gp) * dt_eff
        # Record invalid active-lane increments as refusal evidence,
        # then clear invalid workspace entries before further arithmetic.
        _bad_trD = ~np.isfinite(trD_dt)
        if np.any(_bad_trD):
            _bad_active = _bad_trD & _rate_gp
            if np.any(_bad_active) and self.trial.nonfinite[0] is None:
                _i0 = int(np.where(_bad_active)[0][0])
                self.trial.nonfinite[0] = (
                    f"non-finite tr(D)*dt on {int(_bad_active.sum())} active GPs; "
                    f"first GP {_i0}, material {int(gp.mat_idx[_i0])}"
                )
            trD_dt[_bad_trD] = 0.0
        if self.cfg.thermal.dilatation:
            self._update_hypo_thermal_volume(_ca_gp)
        else:
            self._update_hypo_rate_volume(trD_dt)

        # objective_increment selects GN or Jaumann transport from the
        # endpoint deformation gradients. The trial_stress call applies
        # that supplied rotation through its 'gn' transport branch,
        # adds the objective deviatoric increment and evaluates von Mises.
        # Deleted/staged lanes are masked below; existing lanes retain
        # effective stress independently of their activity weight.
        stored_stress = self._stress_arrays()
        _, equivalent = self.kernels.trial_stress(
            stored_stress,
            Ddev_k,
            gp.mu,
            dt_eff,
            _ca_gp,
            rate="gn",
            rotation=material_rotation,
            L=None,
            out=s_trial,
        )
        v_seq = as_array(hist.seq.vec)
        v_seq[:] = equivalent
        v_mean = self._sanitize_hypo_trial(s_trial, stored_stress, v_seq, _ca_gp <= 0.0, _staged_gp)

        # The corrector returns trial histories; damage is evaluated below.
        v_eqp = as_array(hist.eqp.vec)
        # Only damage consumes the old EQP here. Hyper retains its separate
        # copy because its plastic-work integral also needs that old state.
        eqp_before = v_eqp.copy() if self.damage.params is not None else None
        _allow = np.ones(gp.n_gp, dtype=bool)
        if _staged_gp is not None:
            _allow &= ~_staged_gp  # staged lanes do not flow
        if self.cfg.scenario.rigid_bullet:
            _allow &= gp.mat_idx != 1
        # Taylor validation uses a genuinely elastic anvil. Raising JC_A
        # alone only postpones yielding and does not make the plate
        # elastic.
        if self.cfg.scenario.taylor:
            _allow &= gp.mat_idx != 0
        # hourglass_control = 'material': the promotion check of the
        # hexahedra BEFORE the centroid's return; promoted centroids' trial
        # deviator, seq and allow are zeroed in place (they never flow)
        hg_material = self.hg_material[0]
        hourglass_trial = (
            hg_material.before_return(self, s_trial=s_trial, seq=v_seq, allow=_allow, dt=dt_eff)
            if hg_material is not None
            else None
        )
        theta = self.theta_star()
        _R = self.law.hypo_trial(
            s_trial,
            v_seq,
            v_eqp,
            _allow,
            _active_gp,
            dt=dt_eff,
            use_rate=use_rate,
            theta_star=theta,
        )
        mask_pl = _R.mask_pl
        max_dep = _R.max_dep
        v_seq[:] = _R.seq
        v_eqp[:] = _R.eqp
        self._record_return_events(_R.events, mask_pl=mask_pl)

        self.plastic_points[0] += int(
            np.count_nonzero(mask_pl)
        )  # plastic points per rank, gathered at the end
        # The damage domain after the corrector, at fixed D_n, on the
        # flowing lanes: a TRIAL state, committed at the accepted step
        # (CellTransactions.commit_constitutive_step). q = scale
        # * seq_trial is the yield the return reached, p the B-bar pressure
        # after the volumetric step, J the point's own det F. Every rank
        # runs it on its own points (no collective inside).
        if eqp_before is not None:
            _idx_fl = np.where(mask_pl)[0]
            self._damage_trial(
                idx=_idx_fl,
                dep=_R.dep[_idx_fl],
                ep_old=eqp_before[_idx_fl],
                q=_R.scale[_idx_fl] * v_seq[_idx_fl],
                p=v_mean[_idx_fl],
                ln_rate=(
                    jc_ln_rate(_R.dep[_idx_fl], dt_eff, jc.epsdot0[_idx_fl]) if use_rate else None
                ),
                dt=dt_eff,
                theta_star=None if theta is None else theta[_idx_fl],
            )

        work = self._hypo_work(_R, mask_pl, s_old, s_trial, v_seq, _ca_gp)

        # Material-hourglass points contribute plastic work, counts and
        # their separate internal-work channel after the centroid's return.
        if hourglass_trial is not None:
            hourglass_result = hg_material.after_return(
                self, hourglass_trial, Ddev=Ddev_k, mask_pl=mask_pl, dt=dt_eff, use_rate=use_rate
            )
            max_dep, work = self._merge_hourglass_work(work, max_dep, hourglass_result)

        # Stored plastic increment: delta_eps_p
        # = 1.5*dep*s_trial/seq_trial. Use the solved dep, which may remain
        # positive when scale rounds to one; normalizing the trial
        # direction needs positive stress, no floor.
        if self.cfg.debug.store_strain_tensors:
            dep_tensor[:] = 0.0  # type: ignore[index]
            if np.any(mask_pl):
                flowing_points = mask_pl & (v_seq > 0.0)
                plastic_factor = 1.5 * _R.dep[flowing_points] / v_seq[flowing_points]
                dep_tensor[:, flowing_points] = plastic_factor[None, :] * s_trial[:, flowing_points]  # type: ignore[index]

        # Force evaluation applies pointwise (1-D) to the deviator, the
        # element-mean degradation to tensile pressure, and none to
        # compression. These point fields therefore store effective,
        # undegraded stress.
        returned_stress = _R.s_new
        for stored, returned in zip(stored_stress, returned_stress):
            stored[:] = returned
        self._restore_excluded_points(excluded_snapshot)

        # Deviatoric elastic history: e=s/(2*mu), W=s:s/(4*mu) >= 0.
        if self.cfg.debug.store_strain_tensors:
            for stress_component, strain_field in zip(returned_stress, hist.e):  # type: ignore[arg-type]
                as_array(strain_field.vec)[:] = stress_component * inv2mu

            # Transport the accumulated plastic-flow diagnostic only on
            # existing, unstaged points (see _advance_plastic_tensor).
            tensor_active = _active_gp.copy()
            if _staged_gp is not None:
                tensor_active &= ~_staged_gp
            self._advance_plastic_tensor(dep_tensor, tensor_active)  # type: ignore[arg-type]
            self._restore_excluded_points(excluded_snapshot)

        # A rigid body carries no continuum stress or strain state. This
        # reset is deliberately after every constitutive commit so no later
        # write can undo it. Rigid GPs are also excluded from mask_pl
        # above, so they book no plastic work.
        if self.cfg.scenario.rigid_bullet:
            self._reset_rigid_fields()

        if self.cfg.thermal.dilatation:
            self._update_hypo_thermal_energy(_ca_gp)
        return max_dep, work

    def _hypo_step_model_enabled(self) -> bool:
        """Check whether this run's model can use the fused hypo step."""
        cfg, debug = self.cfg, self.cfg.debug
        return (
            getattr(self.kernels, "hypo_step", None) is not None
            and cfg.model.constitutive_model == "hypo"
            and not (cfg.thermal.enable or cfg.thermal.dilatation)
            and not (debug.pd_probe or debug.store_strain_tensors or debug.kink_diagnostic)
            and not (cfg.scenario.rigid_bullet or cfg.scenario.taylor)
        )

    def _hypo_step_admitted(self) -> bool:
        """Check if the fused step can finish _update_plasticity_local.

        Otherwise the NumPy path below the branch runs.
        """
        J = self.kinematics.J[0]
        return (
            self._hypo_step_model_enabled()
            and self.memory.debug_calls > 2
            and getattr(self.kernels, "material_increment", None) is not None
            and self.thermal is None
            and self.hg_material[0] is None
            and self.pressure_floor is not None
            and (J is None or len(J) == self.gp.n_gp)
        )

    def _hypo_step(
        self,
        dt_eff: float,
        trD_k: npt.NDArray[np.float64] | None,
        Ddev_k: npt.NDArray[np.float64],
        use_rate: bool,
        excluded_snapshot: tuple[npt.NDArray[np.int64], list[npt.NDArray[np.float64]]] | None,
        material_rotation: npt.NDArray[np.float64],
        *,
        cell_increment: npt.NDArray[np.float64] | None = None,
    ) -> tuple[float, ConstitutiveWork]:
        """Run _update_plasticity_local's admitted path as one native call.

        Then the statements of the NumPy path, in its order, on the
        evidence the call returns: the first-evidence messages (tr(D) dt;
        trial components 0-5, equivalent stress, mean stress; radial
        return; sanitise; damage domain), the two pressure diagnostics, the
        clamp counts, the two data-dependent raises with their type and
        text, the plastic points, the damage trial, and the staged lanes'
        restore. Small or parallel batches use native compensated body
        sums; large serial batches retain NumPy reductions. Per-point
        density and weighted work remain available to transactions and
        output.
        """
        jc, gpw, gp, hist = self.jc, self.weights, self.gp, self.history
        cfg = self.cfg
        n = gp.n_gp
        # Match the native local-team threshold. Above it, serial Neumaier
        # accumulation has no measured advantage over NumPy's vectorized
        # sums. A bound lending window can supply a team even with one
        # local thread.
        reduce_work = n < 1024 or self.kernels.threads > 1 or self.lending_window is not None
        # the step reads the temperature state once, as the NumPy path
        # does; admission requires it absent
        if self.theta_star() is not None:
            raise RuntimeError(
                "fused hypo step admitted with a temperature state (theta_star must be None)"
            )
        scratch = self.memory.cache.get("hypo_step")  # type: ignore[union-attr]
        if scratch is None or scratch[0].shape != (19, n):
            scratch = (
                np.empty((19, n)),
                np.empty((3, n), dtype=bool),
                np.empty(3 * n, dtype=np.int64),
            )
            self.memory.cache["hypo_step"] = scratch  # type: ignore[index]
        mutable = cfg.active_cells_mutable
        params = self.damage.params
        damage = None
        if params is not None:
            damage = (
                self.damage.lanes,
                as_array(hist.damage_init.vec),
                as_array(hist.damage.vec),
                params.D1,
                params.D2,
                params.D3,
                params.D4,
                params.D5,
                params.epsdot0,
                params.rate_law,
                params.g_f,
                params.h_e,
                params.A,
                params.B,
                params.n_hard,
                params.C,
                params.m,
                params.eqp_cap,
                bool(params.deletion),
            )
        (
            status,
            message,
            counts,
            values,
            max_dep,
            work_density,
            pdi,
            body_work,
            projectile_work,
            damage_out,
            damage_in,
        ) = self.kernels.hypo_step(  # type: ignore[misc]
            # The shared corotator consumes the already selected GN/Jaumann
            # transport. Its low-level 'gn' code does not select the model.
            dt_eff,
            trD_k,
            Ddev_k,
            None,
            material_rotation,
            "gn",
            gp.offsets,
            gp.counts,
            self.cells.array if mutable else None,
            None if mutable else gp.all_active_weight,
            gpw.reference_weights,
            self.kinematics.J[0],
            float(cfg.limits.j_min),
            gp.kappa,
            gp.mu,
            self.pressure_floor,
            as_array(hist.p.vec),
            as_array(hist.seq.vec),
            as_array(hist.eqp.vec),
            *(
                as_array(g.vec)
                for g in (hist.s11, hist.s22, hist.s33, hist.s12, hist.s23, hist.s13)
            ),
            self.trial.excluded[0],
            jc.A,
            jc.B,
            jc.n,
            jc.C,
            jc.eqp_cap,
            jc.epsdot0,
            jc.m,
            bool(use_rate),
            gp.mat_idx,
            damage,
            as_array(hist.damage.vec) if cfg.limits.enable_damage else None,
            *scratch,
            cell_increment=cell_increment,
            work_totals=reduce_work,
        )
        layout = _HypoStepLayout
        _, trd_count, trd_first, n_clamp, incr_count = counts[layout.header]
        incr_idx = counts[layout.incr_idx : layout.incr_idx + min(incr_count, layout.sample_limit)]
        p_count = counts[layout.p_count]
        p_idx = counts[layout.p_idx : layout.p_idx + min(p_count, layout.sample_limit)]
        s_first = counts[layout.trial_stress]
        (
            seq_first,
            mean_first,
            any_bad_trial,
            n_flow,
            radial_count,
            radial_j,
            radial_lane,
            scale_count,
            scale_first,
            eqp_count,
            eqp_first,
            _m,
            damage_bits,
        ) = counts[layout.return_and_damage]
        if trd_count and self.trial.nonfinite[0] is None:
            _i0 = trd_first
            self.trial.nonfinite[0] = (
                f"non-finite tr(D)*dt on {trd_count} active GPs; "
                f"first GP {_i0}, material {int(gp.mat_idx[_i0])}"
            )
        if status in (1, 2):
            raise (ValueError if status == 1 else OverflowError)(message)
        if incr_count:
            _bad_incr = np.asarray(incr_idx, dtype=np.int64)
            print(
                f"  PLASTICITY NaN in K_eff*trD_dt at call {self.memory.debug_calls}: "
                f"count={incr_count}, material={gp.mat_idx[_bad_incr]}"
            )
            print(
                "    K_eff bad: "
                f"{np.asarray(values[layout.incr_K : layout.incr_K + len(incr_idx)], dtype=float)}"
            )
            trd_values = np.asarray(
                values[layout.incr_trd : layout.incr_trd + len(incr_idx)], dtype=float
            )
            print(f"    trD_dt bad: {trd_values}")
        if n_clamp:
            self.energy_transfers.pclamp_events += n_clamp
            self.energy_transfers.pclamp_steps += 1
        if p_count:
            _bad_p = np.asarray(p_idx, dtype=np.int64)
            k = len(p_idx)
            print(
                f"  PLASTICITY hist.p NaN after vol update at call {self.memory.debug_calls}: "
                f"count={p_count}, material={gp.mat_idx[_bad_p]}"
            )
            print(
                "    p_before: "
                f"{np.asarray(values[layout.p_before : layout.p_before + k], dtype=float)}"
            )
            print(f"    trD_dt: {np.asarray(values[layout.p_trd : layout.p_trd + k], dtype=float)}")
            print(f"    K_eff: {np.asarray(values[layout.p_K : layout.p_K + k], dtype=float)}")
        for k in range(6):
            if s_first[k] >= 0 and self.trial.nonfinite[0] is None:
                self.trial.nonfinite[0] = (
                    f"non-finite trial stress component {k} on active GP {s_first[k]}"
                )
        if seq_first >= 0 and self.trial.nonfinite[0] is None:
            self.trial.nonfinite[0] = f"non-finite equivalent trial stress on active GP {seq_first}"
        if mean_first >= 0 and self.trial.nonfinite[0] is None:
            self.trial.nonfinite[0] = f"non-finite mean stress on active GP {mean_first}"
        if any_bad_trial and self.memory.debug_calls <= 5:
            print(
                f"  Cleared nonfinite trial stress at call {self.memory.debug_calls} "
                f"(invalid active lanes recorded as material refusal evidence)"
            )
        if status == 3:
            raise RuntimeError(message)
        events: list[tuple[str, int, int, float | str]] = []
        if radial_count:
            events.append(
                (
                    "radial_return_nonfinite",
                    radial_j,
                    radial_count,
                    float(max(values[layout.radial_seq], 1e-12)),
                )
            )
        if scale_count:
            events.append(("sanitize_nonfinite", scale_first, scale_count, "v_scale"))
        elif eqp_count:
            events.append(("sanitize_nonfinite", eqp_first, eqp_count, "v_eqp"))
        self._record_return_events(events, radial_lane=radial_lane)
        self.plastic_points[0] += n_flow  # plastic points per rank, gathered at the end
        if params is not None:
            if damage_bits:
                # some lane carries evidence: the NumPy path's own damage
                # trial on the step's flowing damage lanes
                d_idx, d_dep, d_ep, d_q, d_p, _d_J, d_ln = damage_in
                self._damage_trial(
                    idx=d_idx,
                    dep=d_dep,
                    ep_old=d_ep,
                    q=d_q,
                    p=d_p,
                    ln_rate=(d_ln if use_rate else None),
                    dt=dt_eff,
                    theta_star=None,
                )
            else:
                omega, D, dD, truncated, bad = damage_out
                self.trial.damage[0] = DamageResult(
                    omega=omega, D=D, dD=dD, truncated=truncated, bad=bad, reason=""
                )
        work = ConstitutiveWork(has_plastic_flow=bool(n_flow))
        if self.comm is not None or work.has_plastic_flow:
            dE_pl, plate_work, bullet_work = (
                body_work
                if reduce_work
                else tuple(float(np.sum(v)) for v in (pdi, body_work, projectile_work))
            )
            work = ConstitutiveWork(
                work.has_plastic_flow,
                dE_pl,
                0.0,
                work_density,
                kink_warning="",
                plastic_work_by_body=(plate_work, bullet_work),
                point_plastic_work=pdi,
            )
        self._restore_excluded_points(excluded_snapshot)
        return max_dep, work

    def _hypo_thermal_geometry(
        self, activity: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
        """Return live trial geometry, accepted on excluded whole cells."""
        live = np.asarray(activity) > 0.0
        if self.trial.excluded[0] is not None:
            live &= ~self.trial.excluded[0]
        if self.cfg.scenario.rigid_bullet:
            live &= self.gp.mat_idx != 1
        J = self.kinematics.J[0]
        if J is None:
            J = self.kernels.det3_closed(self.deformation())  # polar3's J formula
        J = np.where(live, J, self.thermal.jacobian)  # type: ignore[union-attr, arg-type]
        if np.any(~np.isfinite(J)) or np.any(J <= 0.0):
            raise ValueError("hypo thermal volume requires positive finite live Jacobians")
        return live, J

    def _update_hypo_thermal_volume(self, activity: npt.NDArray[np.float64]) -> None:
        """State hydrostat at T_n, before the unchanged deviator/JC trial.

        p=K log(Jbar/Hbar) is tension-positive Cauchy mean stress. The
        accepted thermal expansion Hbar is reused, not lagged strain added
        to pressure. The entropy commit refreshes p and U at T_(n+1). All
        mean/pressure arithmetic uses the selected Python/native bundle;
        the unsupported rate-clamp domain fails before publishing pressure.
        """
        live, J = self._hypo_thermal_geometry(activity)
        gp = self.gp
        H = self.thermal.volumetric_response.expansion  # type: ignore[union-attr]
        mean = self.kernels.element_mean(J, self.weights.reference_weights, gp.offsets, gp.counts)
        x = mean / H
        p, energy = self.kernels.hypo_thermal_volume(gp.kappa, mean, H, self.cfg.limits.j_comp_min)
        as_array(self.history.p.vec)[:] = np.where(live, p, as_array(self.history.p.vec))
        positive = np.where(x > 1.0, energy, 0.0)
        self.memory.u_plus[0] = np.where(live, positive, self.memory.u_plus[0])
        self.memory.u_minus[0] = np.where(live, energy - positive, self.memory.u_minus[0])

    def _update_hypo_thermal_energy(self, activity: npt.ArrayLike) -> None:
        """Update stored energy: approximate hypo shear plus exact U.

        Reuse the stress-energy kernel with zero pressure and unit
        reference weights to obtain J*s:s/(4*mu). This is a diagnostic, not
        an exact shear potential. Staged lanes keep the accepted diagnostic
        as well as stress; removed and rigid lanes carry no energy.
        """
        live, J = self._hypo_thermal_geometry(activity)
        gp, hist = self.gp, self.history
        dev = self.kernels.strain_energy_points(
            live,
            np.zeros(gp.n_gp),
            tuple(
                as_array(getattr(hist, name).vec)
                for name in ("s11", "s22", "s33", "s12", "s23", "s13")
            ),
            kappa_gp=gp.kappa,
            mu_gp=gp.mu,
            mgp_diag=np.ones(gp.n_gp),
            gp_J=J,
        )
        if self.trial.excluded[0] is not None:
            dev = np.where(self.trial.excluded[0], self.memory.w_dev[0], dev)
        self.memory.w_dev[0] = dev
        dead = np.asarray(activity) <= 0.0
        if self.cfg.scenario.rigid_bullet:
            dead |= gp.mat_idx == 1
        for values in (self.memory.u_plus, self.memory.u_minus):
            values[0] = np.where(dead, 0.0, values[0])
        self.memory.w_ref[0] = dev + self.memory.u_plus[0] + self.memory.u_minus[0]

    def _record_return_events(
        self,
        events: Sequence[tuple[str, int, int, float | str]],
        *,
        mask_pl: npt.NDArray[np.bool_] | None = None,
        radial_lane: int | None = None,
    ) -> None:
        """Keep the first return failure from either hypo implementation.

        The reference identifies a radial failure within its flowing
        subset; the fused kernel supplies the corresponding point index
        directly.
        """
        for event in events:
            if self.trial.nonfinite[0] is not None:
                break
            if event[0] == "radial_return_nonfinite":
                mat_code = int(
                    self.gp.mat_idx[mask_pl][event[1]]
                    if mask_pl is not None
                    else self.gp.mat_idx[radial_lane]
                )
                self.trial.nonfinite[0] = (
                    f"radial return: {event[2]} non-finite ep_new, "
                    f"first GP subset-idx {event[1]}, mat "
                    f"{mat_code},"
                    " "
                    f"seq_trial {event[3]:.3e}"
                )
            elif event[0] == "sanitize_nonfinite":
                self.trial.nonfinite[0] = (
                    f"constitutive sanitize: {event[2]} non-finite "
                    f"{event[3]} on ACTIVE GPs, first GP {event[1]}, "
                    f"mat {int(self.gp.mat_idx[event[1]])}"
                )

    def _update_hypo_rate_volume(self, trD_dt: npt.NDArray[np.float64]) -> None:
        """Update hypoelastic mean stress for athermal and Level-1 paths.

        The input is the cell-uniform log(V_new/V_old) increment. The
        existing B-bar return preserves that value and its pressure
        clamp/history. The mean does not replace the accepted old pressure
        with a state reset.
        """
        gpw, gp, hist = self.weights, self.gp, self.history
        jacobian = self.kinematics.J[0]
        if jacobian is not None and len(jacobian) == trD_dt.shape[0]:
            # Keep current-volume weights positive using the admissibility
            # floor, which configuration places below the GP abort limit.
            # This guard is not a material compression clamp.
            volume_weights = gpw.reference_weights * np.maximum(jacobian, self.cfg.limits.j_min)
        else:
            volume_weights = gpw.reference_weights
        initial_increment = trD_dt.copy() if self.memory.debug_calls <= 2 else None
        # Constant-K B-bar pressure increment with the counted compressive
        # floor.
        pressure_floor = self.pressure_floor
        response = self.kernels.hypo_volumetric(
            trD_dt,
            volume_weights,
            gp.offsets,
            gp.counts,
            gp.kappa,
            as_array(hist.p.vec),
            pressure_floor,
        )
        trD_dt[:] = response.volumetric_strain_increment
        bulk_modulus = response.bulk_modulus
        # (consistency check, first calls only) The projection must
        # preserve the volume integral of trD element-wise: ∫(trD̄ - trD)
        # dv = 0.
        if initial_increment is not None:
            check_bbar_conservation(initial_increment, trD_dt, volume_weights, gp.offsets)
        pressure_increment = response.mean_stress_increment
        finite = np.isfinite(pressure_increment)
        if not np.all(finite):
            bad_increment = np.where(~finite)[0]
            print(
                f"  PLASTICITY NaN in K_eff*trD_dt at call {self.memory.debug_calls}: "
                f"count={len(bad_increment)}, material={gp.mat_idx[bad_increment[:5]]}"
            )
            print(f"    K_eff bad: {bulk_modulus[bad_increment[:5]]}")
            print(f"    trD_dt bad: {trD_dt[bad_increment[:5]]}")
        # Use the old pressure view for staged clamp attribution before
        # publication; retain only the first five bad-pressure diagnostic
        # rows.
        old_pressure = as_array(hist.p.vec)
        clamp_count = response.n_clamp
        staged = self.trial.excluded[0]
        if staged is not None:
            # Contiguous arithmetic avoids three Boolean gathers; the old
            # pressure is still live here, so no history copy is needed.
            clamp_count -= int(
                np.count_nonzero(((old_pressure + pressure_increment) < pressure_floor) & staged)
            )
        bad_pressure = None
        proposed_pressure = response.p
        finite = np.isfinite(proposed_pressure)
        if not np.all(finite):
            bad_pressure = np.where(~finite)[0]
            pressure_before_bad = old_pressure[bad_pressure[:5]]
        as_array(hist.p.vec)[:] = proposed_pressure
        # The floor K*log(Jc)/Jc bounds accumulated compression; Jc is
        # limits.j_comp_min, distinct from the model-validity reporting
        # floor. It changes pressure and approximate stored energy. After
        # publication, count non-staged engagements for
        # HYPO_PRESSURE_CLAMP_ENGAGED.
        if clamp_count:
            self.energy_transfers.pclamp_events += clamp_count
            self.energy_transfers.pclamp_steps += 1
        if bad_pressure is not None:
            print(
                f"  PLASTICITY hist.p NaN after vol update at call {self.memory.debug_calls}: "
                f"count={len(bad_pressure)}, material={gp.mat_idx[bad_pressure[:5]]}"
            )
            print(f"    p_before: {pressure_before_bad}")
            print(f"    trD_dt: {trD_dt[bad_pressure[:5]]}")
            print(f"    K_eff: {bulk_modulus[bad_pressure[:5]]}")

    def _advance_plastic_tensor(
        self, increment: npt.NDArray[np.float64], active: npt.NDArray[np.bool_]
    ) -> None:
        """Advance the Green-Naghdi-corotated plastic-flow diagnostic.

        E_(n+1)=Q E_n Q^T + delta_eps_p, Q=R(F_(n+1)) R(F_n)^T. This is NOT
        log(Fp), nor the tensor norm definition of accumulated EQP. Its
        frame is constitutive history, not a disposable kinematic cache.
        Deleted/staged lanes retain both tensor and frame; no force reads
        it.
        """
        if not np.any(active):
            return
        from imppy.fem.kinematics import sym_from_components

        n = self.gp.n_gp
        F = self.kinematics.F[0]
        if F is None:
            F = self.deformation()
        rotation = self.kernels.polar3(np.where(active[:, None, None], F, np.eye(3)))[0]
        previous = self.memory.ep_rotation
        if previous is None:
            previous = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        delta = self.kernels.rotation_increment(rotation, previous)
        old = sym_from_components(*(as_array(g.vec) for g in self.history.ep))  # type: ignore[union-attr]
        transported = self.kernels.trial_gn(delta, old, np.zeros_like(old), np.zeros(n), 0.0)
        for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))):
            as_array(self.history.ep[k].vec)[active] = (  # type: ignore[index]
                transported[active, i, j] + increment[k, active]
            )
        updated = previous.copy()
        updated[active] = rotation[active]
        self.memory.ep_rotation = updated

    def _reset_rigid_fields(self) -> npt.NDArray[np.bool_]:
        """Clear rigid-projectile continuum histories after an update.

        Both models use the same field/write order. The multiplicative
        caller then resets its reference energies and plastic metric using
        this mask. Temperature is not part of this reset.
        """
        mask: npt.NDArray[np.bool_] = self.gp.mat_idx == 1
        hist = self.history
        fields = [
            hist.p,
            hist.seq,
            hist.eqp,
            hist.damage,
            hist.damage_init,
            hist.s11,
            hist.s22,
            hist.s33,
            hist.s12,
            hist.s23,
            hist.s13,
        ]
        if self.cfg.debug.store_strain_tensors:
            fields.extend(hist.e + hist.ep)  # type: ignore[operator]
        for fem_field in fields:
            as_array(fem_field.vec)[mask] = 0.0
        return mask

    def _snapshot_excluded_points(
        self,
    ) -> tuple[npt.NDArray[np.int64], list[npt.NDArray[np.float64]]] | None:
        """Copy the fields of points staged for removal before the return.

        Save point indices and independent copies of stresses, equivalent
        plastic strain and optional strain diagnostics. The trial may write
        these fields before masking; _restore_excluded_points restores them
        so the staged cells retain their preceding material values.
        """
        excluded_mask = self.trial.excluded[0]
        if excluded_mask is None:
            return None
        point_indices = np.where(excluded_mask)[0]
        if point_indices.size == 0:
            return None
        fields = self._excluded_point_fields()
        # Integer indexing already gives each saved field its own storage.
        return point_indices, [as_array(g.vec)[point_indices] for g in fields]

    def _excluded_point_fields(self) -> tuple[ArrayField, ...]:
        """Return the stored stresses, eqp and optional strain fields.

        Include trial equivalent stress as well as mean/deviatoric stress.
        Other trial state, such as temperature, has its own lifecycle.
        """
        hist = self.history
        fields = [
            hist.s11,
            hist.s22,
            hist.s33,
            hist.s12,
            hist.s23,
            hist.s13,
            hist.p,
            hist.seq,
            hist.eqp,
        ]
        if hist.e is not None:
            fields.extend(hist.e)
        if hist.ep is not None:
            fields.extend(hist.ep)
        return tuple(fields)

    def _restore_excluded_points(
        self, snapshot: tuple[npt.NDArray[np.int64], list[npt.NDArray[np.float64]]] | None
    ) -> None:
        """Restore only saved point rows, keeping shared field objects."""
        if snapshot is None:
            return
        point_indices, saved_values = snapshot
        for fem_field, values in zip(self._excluded_point_fields(), saved_values):
            as_array(fem_field.vec)[point_indices] = values

    def _hypo_energy_points(
        self,
        point_weights: _PointWeights,
        pressure: npt.NDArray[np.float64],
        stress: tuple[npt.NDArray[np.float64], ...],
        stiffness: npt.NDArray[np.float64] | None,
        mean_stiffness: npt.NDArray[np.float64] | None,
    ) -> npt.NDArray[np.float64]:
        """Stress-based point energies [J], integrated over current volume.

        Callers read the live fields and damage factors before this packing
        step; the selected kernel owns their validation and energy
        arithmetic.
        """
        return self.kernels.strain_energy_points(
            point_weights,
            pressure,
            stress,
            kappa_gp=self.gp.kappa,
            mu_gp=self.gp.mu,
            mgp_diag=self.weights.reference_weights,
            gp_J=self.kinematics.J[0],
            d=stiffness,
            dbar=mean_stiffness,
        )

    def _reference_energy_points(
        self,
        point_weights: _PointWeights,
        stiffness: npt.NDArray[np.float64] | None,
        mean_stiffness: npt.NDArray[np.float64] | None,
    ) -> npt.NDArray[np.float64]:
        """Point energies [J] from stored reference-volume densities.

        Used by hyper and thermally dilating hypo. The latter's cached
        deviatoric density already includes J, so neither needs another J
        factor here. Damage scales the deviatoric and tensile volume terms.
        """
        return self.kernels.hyper_energy_points(
            point_weights,
            self.weights.reference_weights,
            w_ref=self.memory.w_ref[0],
            w_dev=self.memory.w_dev[0],
            u_plus=self.memory.u_plus[0],
            u_minus=self.memory.u_minus[0],
            d=stiffness,
            dbar=mean_stiffness,
        )

    def _energy_degradation(self) -> tuple[npt.NDArray[np.float64] | None, ...]:
        """Return stiffness factors, or (None, None) when damage is off."""
        if not self.cfg.limits.enable_damage:
            return None, None
        return 1.0 - as_array(self.history.damage.vec), as_array(self.degradation.vec)  # type: ignore[union-attr]

    def _stress_arrays(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Borrow the six stress channels in existing Voigt/read order."""
        return (
            as_array(self.history.s11.vec),
            as_array(self.history.s22.vec),
            as_array(self.history.s33.vec),
            as_array(self.history.s12.vec),
            as_array(self.history.s23.vec),
            as_array(self.history.s13.vec),
        )

    def energy_for_elements(
        self, elem_mask: npt.ArrayLike, elem_weight: npt.NDArray[np.float64] | None = None
    ) -> float:
        """Return the local strain-energy contribution in joules.

        ``elem_mask`` supplies one Boolean selector or weight per element.
        When supplied, ``elem_weight`` replaces that array with numerical
        weights for this sum. The deletion path selects the removed cells.
        """
        stress_based = (
            self.cfg.model.constitutive_model == "hypo" and not self.cfg.thermal.dilatation
        )
        cell_weights = elem_mask if elem_weight is None else elem_weight
        if stress_based:
            pressure = as_array(self.history.p.vec)
            stress = self._stress_arrays()
        point_weights = np.repeat(np.asarray(cell_weights, dtype=float), self.gp.counts)
        stiffness, mean_stiffness = self._energy_degradation()
        if stress_based:
            hourglass_energy = 0.0
            if self.hg_material[0] is not None:
                pressure, hourglass_energy = self._hg_point_energy(
                    pressure,
                    elem_weight if elem_weight is not None else np.asarray(elem_mask, dtype=float),
                )
            points = self._hypo_energy_points(
                point_weights, pressure, stress, stiffness, mean_stiffness
            )
        else:
            points = self._reference_energy_points(point_weights, stiffness, mean_stiffness)
        energy = strain_energy_from_points(points, "non-finite element strain-energy integral")
        return energy + hourglass_energy if stress_based else energy

    def energy_total(
        self, committed_points: tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]] | None = None
    ) -> float:
        """Integrate the strain-energy diagnostic over active material [J].

        The hypoelastic path integrates its quadratic stress diagnostic
        over current volume. The hyperelastic and coupled thermoelastic
        paths integrate reference densities. With thermoelastic coupling,
        the volumetric terms are g(Jbar/Hbar) for hyper and
        Hbar*g(Jbar/Hbar) for hypo. Hypoelastic shear energy remains a
        diagnostic approximation. See docs/imppy/theory.md for work and
        energy interpretation.

        Supply ``committed_points`` only when ``energy_per_element`` formed
        its (existence mask, point energies) pair from the same state and
        all stress, weights, Jacobians and degradation inputs still agree.
        Reuse also requires activity equal to the mask and no attached
        material-hourglass point histories. MPI reduces the total across
        the mesh.
        """
        local_error = None
        try:
            stress_based = (
                self.cfg.model.constitutive_model == "hypo" and not self.cfg.thermal.dilatation
            )
            if stress_based:
                pressure = as_array(self.history.p.vec)
                stress = self._stress_arrays()
            activity = self.gp.active_weights(self.cfg, self.cells)
            stiffness, mean_stiffness = self._energy_degradation()
            if stress_based:
                hourglass_energy = 0.0
                if self.hg_material[0] is not None:
                    pressure, hourglass_energy = self._hg_point_energy(
                        pressure, activity[np.asarray(self.gp.offsets[:-1]).astype(int)]
                    )
                # Read live fields first. Reuse excludes material-hourglass
                # histories and requires the same state and activity
                # weights.
                if (
                    committed_points is not None
                    and self.hg_material[0] is None
                    and np.array_equal(activity, committed_points[0])
                ):
                    points = committed_points[1]
                else:
                    points = self._hypo_energy_points(
                        activity, pressure, stress, stiffness, mean_stiffness
                    )
            else:
                points = self._reference_energy_points(activity, stiffness, mean_stiffness)
            local_energy = strain_energy_from_points(points, "non-finite total strain energy")
            if stress_based:
                local_energy += hourglass_energy
        except Exception as exc:
            if self.comm is None:
                raise
            # Reach the existing SUM even when one local energy producer
            # fails. A NaN contribution makes the agreed total invalid on
            # every rank.
            local_error = exc
            local_energy = float("nan")
        total = self.sum(local_energy)
        if not np.isfinite(total):
            raise FloatingPointError("non-finite global strain energy") from local_error
        return total

    def energy_per_element(
        self,
        committed_points: list[tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]] | None]
        | None = None,
    ) -> npt.NDArray[np.float64]:
        """Return recoverable energy [J] per cell, zero on removed cells.

        Removal accounting retains this snapshot from the accepted state
        and adds the cell's last-interval work separately. Staged history
        must be priced with its accepted geometry, not with a new trial
        Jacobian.

        ``committed_points`` is an optional one-slot list. Hypo without
        thermal dilatation or material-hourglass histories stores its
        (existence mask, point energies) pair there after finite checks,
        for same-state reuse by ``energy_total``. Other paths leave the
        slot alone.
        """
        hourglass_cells = reusable_points = None
        stress_based = (
            self.cfg.model.constitutive_model == "hypo" and not self.cfg.thermal.dilatation
        )
        stiffness, mean_stiffness = self._energy_degradation()
        if stress_based:
            pressure = as_array(self.history.p.vec)
            if self.hg_material[0] is not None:
                pressure, hourglass_cells = self._hg_point_energy(
                    pressure, (self.cells.array > 0.0).astype(float), per_cell=True
                )
            existing_points = np.repeat(self.cells.array > 0.0, self.gp.counts)
            points = self._hypo_energy_points(
                existing_points, pressure, self._stress_arrays(), stiffness, mean_stiffness
            )
            if self.hg_material[0] is None:
                reusable_points = (existing_points, points)
        else:
            points = self._reference_energy_points(
                np.repeat(self.cells.array > 0.0, self.gp.counts), stiffness, mean_stiffness
            )
        if not np.all(np.isfinite(points)):
            raise FloatingPointError("non-finite per-element strain energy snapshot")
        with np.errstate(over="ignore", invalid="ignore"):
            element_energy = np.add.reduceat(points, self.gp.offsets[:-1].astype(int))
            if hourglass_cells is not None:
                cells, energies = hourglass_cells
                element_energy[cells] += energies
        if not np.all(np.isfinite(element_energy)):
            raise FloatingPointError("non-finite accumulated per-element strain energy snapshot")
        if committed_points is not None and reusable_points is not None:
            committed_points[0] = reusable_points
        return element_energy

    @overload
    def _hg_point_energy(
        self,
        p_arr: npt.NDArray[np.float64],
        cell_weight: npt.NDArray[np.float64],
        per_cell: Literal[False] = False,
    ) -> tuple[npt.NDArray[np.float64], float]: ...

    @overload
    def _hg_point_energy(
        self,
        p_arr: npt.NDArray[np.float64],
        cell_weight: npt.NDArray[np.float64],
        per_cell: Literal[True],
    ) -> tuple[npt.NDArray[np.float64], _CellEnergies]: ...

    def _hg_point_energy(
        self,
        p_arr: npt.NDArray[np.float64],
        cell_weight: npt.NDArray[np.float64],
        per_cell: bool = False,
    ) -> tuple[npt.NDArray[np.float64], float | _CellEnergies]:
        """Replace promoted pressures; return material-hourglass energy.

        Promoted hexahedra use their committed eight-point stored energy
        with nominal bulk moduli instead of the centroid's pressure term;
        their centroid deviator is already zero. Dormant cells add the
        physical hourglass amplitude energy. ``cell_weight`` is per
        element; the returned pressure mask is per point (one centroid per
        element in this path). ``per_cell`` selects (cell indices,
        energies) instead of a local sum [J].
        """
        hg_material = self.hg_material[0]
        group = hg_material.material_group() if hg_material is not None else None
        if group is None:
            return p_arr, ((np.zeros(0, dtype=int), np.zeros(0)) if per_cell else 0.0)
        promoted, energies = hg_material.material_stored(self, cell_weight)
        # a non-finite energy is NOT raised here, on one rank: it
        # propagates into the caller's reduced sum (or its per-element
        # snapshot check, inside an agreed phase), so every rank sees it
        # together
        p_arr = np.where(promoted, 0.0, p_arr)
        if per_cell:
            return p_arr, (group["cells"], energies)
        return p_arr, float(energies.sum())  # local: the caller's existing reduction sums the ranks

    def _damage_trial(
        self,
        *,
        idx: npt.NDArray[np.integer[Any]],
        dep: npt.NDArray[np.float64],
        ep_old: npt.NDArray[np.float64],
        q: npt.NDArray[np.float64],
        p: npt.NDArray[np.float64],
        ln_rate: npt.NDArray[np.float64] | None,
        dt: float,
        theta_star: npt.NDArray[np.float64] | None = None,
    ) -> None:
        """Run the damage trial on flowing damage lanes; commit nothing.

        An invalid ACTIVE lane is the first evidence of constitutive
        failure and goes the way of every other (a controlled abort).
        """
        if self.damage.params is None:
            return
        gp = self.gp
        idx = np.asarray(idx, dtype=np.int64)
        sel = self.damage.lanes[idx]  # type: ignore[index]
        idx = idx[sel]
        J_all = self.kinematics.J[0] if self.kinematics.J[0] is not None else np.ones(gp.n_gp)
        state = DamageState(
            omega=as_array(self.history.damage_init.vec), D=as_array(self.history.damage.vec)
        )
        res = self.kernels.damage_step(
            self.damage.params,
            state,
            idx=idx,
            dep=np.asarray(dep)[sel],
            dt=dt,
            ep_old=np.asarray(ep_old)[sel],
            q=np.asarray(q)[sel],
            p=np.asarray(p)[sel],
            J=J_all[idx],
            ln_rate_strength=(None if ln_rate is None else np.asarray(ln_rate)[sel]),
            theta_star=None if theta_star is None else np.asarray(theta_star)[sel],
        )
        self.trial.damage[0] = res
        _bad_active = res.bad & gp.active_mask(self.cfg, self.cells) & self.damage.lanes
        if self.cfg.scenario.rigid_bullet:
            _bad_active &= gp.mat_idx != 1
        if np.any(_bad_active):
            self.trial.damage_stats["n_bad"] += int(_bad_active.sum())
            if self.trial.nonfinite[0] is None:
                self.trial.nonfinite[0] = (
                    f"damage domain: {int(_bad_active.sum())} invalid active lane(s) -- "
                    f"{res.reason}"
                )

    def energy_release_density(self) -> npt.NDArray[np.float64]:
        """Return Y_q = a_q + mean_e(b+) of the damaged stored energy."""
        if self.cfg.model.constitutive_model == "hypo" and not self.cfg.thermal.dilatation:
            included = self.gp.active_mask(self.cfg, self.cells)
            if self.trial.excluded[0] is not None:
                included = included & ~self.trial.excluded[0]
            a, b_plus, b_minus = hypo_energy_densities(
                as_array(self.history.p.vec),
                self._stress_arrays(),
                self.gp.kappa,
                self.gp.mu,
                self.kinematics.J[0],
                included,
            )
        else:
            a = np.maximum(
                self.memory.w_dev[0], 0.0
            )  # >= 0 by AM-GM on the unimodular metric; roundoff clipped
            b_plus = np.maximum(self.memory.u_plus[0], 0.0)
            b_minus = np.maximum(self.memory.u_minus[0], 0.0)
        _, Y = self.kernels.damaged_energy(
            a,
            b_plus,
            b_minus,
            as_array(self.history.damage.vec),
            self.weights.reference_weights,
            self.damage.blocks,
        )
        return Y


def build_jc_points(cfg: Config, gp: GpLayout) -> JcGpParams:
    """Expand body cards into independent float64 arrays for both models.

    Strength and validity fields are always present. Damage coefficients
    are absent when damage is off. Only the card's ``jc_`` prefix is
    removed when naming fields in the point record, which retains the
    arrays without copies.
    """
    is_plate = gp.mat_idx == 0
    plate, bullet = cfg.properties.plate, cfg.properties.bullet
    fields: tuple[str, ...] = (
        "eqp_cap",
        "eqp_calib",
        "jc_A",
        "jc_B",
        "jc_n",
        "jc_C",
        "jc_m",
        "jc_epsdot0",
    )
    if cfg.limits.enable_damage:
        fields += ("jc_D1", "jc_D2", "jc_D3", "jc_D4", "jc_D5")
    values = {
        name.removeprefix("jc_"): np.where(
            is_plate, getattr(plate, name), getattr(bullet, name)
        ).astype(np.float64)
        for name in fields
    }
    return JcGpParams(**values)
