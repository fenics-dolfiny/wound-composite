"""Monitor schemas for initial, periodic and flushed terminal rows.

Values are observations supplied by the caller at their existing time
levels. No FEM computation, collective, acceptance decision or
energy-transfer mutation occurs while formatting a row. Keyword-only
construction refuses missing columns.
"""

import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, TextIO

from imppy.reporting.console import Console

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from imppy.constitutive.energy import EnergyTransfers
    from imppy.regncontrol.stability import TimestepSelection
    from imppy.reporting.runtime import ContactAreaObservation, KineticObservation

# Source reference for monitor time levels; this mapping is not an output
# field. n labels the increment beginning at t_n and ending at t_(n+1).
OBSERVATION_TIME_LEVELS = {
    "initial": "startup fields and initialized contact diagnostics at t_0",
    "periodic": {
        "row_time": "t_(n+1)",
        "displacement_stress_strain": "t_(n+1)",
        "velocity_kinetic_energy": "v_(n+1/2)",
        "contact": "last evaluation at (u_n, v_(n-1/2)); not an endpoint re-evaluation",
        "deferred_internal_work": "complete through the preceding interval; final interval pending",
    },
    "terminal": {
        "emitted": "only for a committed state",
        "contact": "refreshed at final displacement when it moved; no kick or impulse added",
        "deferred_internal_work": "final pending interval flushed before the row",
    },
    "vtk": {
        "row_time": "t_(n+1)",
        "u_sigma6_mises_eqp_damage_cell_active": "accepted endpoint fields",
        "penetration_contact_active_contact_reaction": "last force-evaluation fields at t_n",
        "terminal": "CLI writes or replaces an accepted endpoint frame after finish; contact "
        "arrays retain the last visualization-enabled force evaluation; API callers "
        "schedule observations explicitly",
        "mises": "projection of Mises of activity-weighted damaged stress",
        "temperature": "reference-volume lumped H1 projection of accepted GP absolute "
        "temperature [K]; not activity scaled; deleted-cell history retained",
        "theta": "same projection of accepted GP clip((T-Troom)/(Tmelt-Troom),0,theta_max); not "
        "theta computed from projected temperature",
    },
    "thermal_monitor": "full-monitor thermal-enabled rows append existing-GP temperature extrema "
    "[K], clipped JC theta maximum, heat accounts [J] and point counts; extrema exclude "
    "deleted points; zero extrema when active_thermal_point_count=0. Level-2 "
    "stored_thermal_energy includes signed reversible coupling energy, not sensible heat "
    "alone. "
    "thermal_input_energy+reversible_thermal_exchange="
    "stored_thermal_energy+removed_thermal_energy+thermal_energy_residual. "
    "These accounts are not added again to accounted_energy.",
    "max_eff_von_mises_stress": "maximum effective undamaged stress Mises at existing Gauss points",
    "projectile_means": "projectile_mean_vel_z, projectile_mean_vel_x, projectile_mean_disp_z "
    "and projectile_mean_disp_x use fixed startup lumped-mass weights, not "
    "surviving-mass weights after erosion",
    "energy_totals": "accounted_energy and total_from_internal_work share the internal-work "
    "identity; their agreement is not an independent closure check; periodic "
    "accounted_energy has one deferred strain/viscous interval offset",
    "work_balance_residual": "run_status energy records the closed-level maximum relative to "
    "positive initial kinetic energy, with its step and time; work closes at t_n before "
    "the next material update. Periodic work_split_residual instead mixes preceding "
    "completed work with current material accounts. The closed-level assessment uses "
    "time.energy_closure_tol and includes the lag work of the explicit bulk-viscous "
    "force and constitutive non-conjugacy",
    "console_contact_ratio": "dt divided by the fixed startup contact reference; current caps "
    "and limiter are in TIMESTEP records",
    "energy_channels": (
        "energy_channels.txt (full output only), on the monitor rows (initial, periodic, "
        "terminal): damage_dissip = dissipation.damage; "
        "removed_internal_energy_damage / removed_internal_energy_collapse / "
        "removed_internal_energy_geometric = shares.removed_internal by the removing "
        "criterion "
        "(geometric includes the eroded bullet folds); hg_work_share = "
        "shares.algorithmic.hourglass; "
        "strain_rate_viscosity_work_share = shares.algorithmic.strain_rate_viscosity; "
        "energy-transfer values as booked at the row "
        "(left-endpoint shares at t_(n+1), trapezoid shares like internal_work one "
        "deferred interval behind on "
        "periodic rows); orphan_kinetic_energy = kinetic energy of owned dofs with zero "
        "physical mass at v_(n+1/2), the "
        "kinetic_energy measure; surviving_material_kinetic_energy = 1/2 sum m_physical "
        "v^2 over owned dofs at v_(n+1/2); "
        "projectile_loaded_face_area_any/all and plate_loaded_face_area_any/all = "
        "current areas at u_(n+1) of the reference exterior faces with a live "
        "owner and ANY / ALL vertices carrying contact force from the last evaluation at u_n (one "
        "increment between the areas and the force mask; at the terminal row both at u_N "
        "when the endpoint "
        "contact was re-evaluated); removed_mass_damage / removed_mass_collapse / "
        "removed_mass_geometric = the physical mass removed by "
        "the same criteria, act * NodalMass.cell_mass of the deleted cells, as the "
        "transaction booked them "
        "(global, at the transaction); removed_contact_energy = removed_energy.contact: "
        "declared contact-storage "
        "loss caused by actual material deletion, booked once outside artificial_work. "
        "Qualified same-coordinate "
        "nodal transactions include joint normal/tangential spring loss of retained "
        "pairs and closures; "
        "ordinary evaluation removal-account availability depends on the selected "
        "contact transaction"
    ),
    "contact_diag_monitor": (
        "debug.contact_diagnostics appends, after any thermal / material-hourglass / "
        "passive group: "
        "contact_work_quadrature_indicator = cumulative sum over pair-steps of 1/2 |dF . "
        "du| [J], the contact work "
        "endpoint quadrature indicator; pair_release_beyond_offset_count = cumulative pairs "
        "released at the sweep while still penetrating beyond their offset, raw_pen - g0 > 0 along "
        "the last normal; pair_release_within_offset_count = cumulative pairs "
        "released at the sweep behind the face but within their passive offset, raw_pen "
        "- g0 <= 0 < "
        "raw_pen (no "
        "force, but the re-birth takes a new offset: the passive law's memory leak); "
        "separation_closure_count = "
        "cumulative energetic separations (the contact accounting's sep_events_cum); "
        "surface_update_closure_count = "
        "cumulative pairs closed by surface rebuilds (contact_surface pairs_closed); the contact "
        "counters as booked at the row (global); orphan_node_count = the current count "
        "of owned nodes with "
        "zero physical mass at the row (the orphan_kinetic_energy mask's nodes, "
        "MassPolicy.audit's orphan_nodes; "
        "one more entry of the row's SUM)"
    ),
}

MONITOR_SCHEMA = (
    ("observation_inc", ""),
    ("time", ".6e"),
    ("accepted_dt", ".6e"),
    ("proposed_dt", ".6e"),
    ("kinetic_energy", ".6e"),
    ("internal_work", ".6e"),
    ("accounted_energy", ".6e"),
    ("strain_energy", ".6e"),
    ("plast_work", ".6e"),
    ("friction_dissip", ".6e"),
    ("viscous_dissip", ".6e"),
    ("numerical_work", ".6e"),
    (
        "algorithmic_contact_area",
        ".6e",
    ),  # sum of engaged reference tributary areas, not interface union
    ("active_pair_count", ".1f"),
    ("max_penetration", ".6e"),
    ("max_nominal_traction", ".6e"),
    ("max_eff_von_mises_stress", ".6e"),
    ("max_eqv_plast_strain", ".6e"),
    ("mean_probe_eqv_plast_strain", ".6e"),
    ("projectile_mean_disp_z", ".6e"),
    ("plate_probe_disp_z", ".6e"),
    ("projectile_mean_vel_z", ".6e"),
    ("stored_contact_energy", ".6e"),
    ("total_from_internal_work", ".6e"),
    ("internal_work_remainder", ".6e"),
    ("projectile_contact_impulse_z", ".6e"),
    ("released_contact_energy", ".6e"),
    ("contact_damping_work", ".6e"),
    ("projectile_mean_vel_x", ".6e"),
    ("projectile_mean_disp_x", ".6e"),
    ("plate_max_disp_z", ".6e"),
    ("work_split_residual", ".6e"),
    ("accounted_energy_with_contact_storage", ".6e"),
    ("contact_onset_penetration_sum", ".6e"),
    ("positive_penetration_onset_count", ""),
    ("traction_cap_count", ""),
    ("penetration_warning_count", ""),
    ("contact_pair_dt", ".6e"),
    ("distortion_control_work", ".6e"),
    ("active_distortion_control_count", ""),
    ("corner_force_work", ".6e"),
    ("active_corner_pair_count", ""),
    ("coupled_constr_dt_viol_count", ""),
    ("coupled_constr_dt_cap_count", ""),
    ("corner_force_outside_face_count", ""),
    ("run_max_corner_bary_l1_norm", ".6e"),
    ("released_tang_contact_energy", ".6e"),
    ("rigid_projection_energy_loss", ".6e"),
    ("contact_discrete_work_corr", ".6e"),
)
FULL_MONITOR_HEADER = ",".join(name for name, _ in MONITOR_SCHEMA) + "\n"

# Select columns without changing their definitions or printed precision.
STANDARD_MONITOR_COLUMNS = (
    "observation_inc",
    "time",
    "kinetic_energy",
    "internal_work",
    "strain_energy",
    "plast_work",
    "friction_dissip",
    "viscous_dissip",
    "numerical_work",
    "max_penetration",
    "max_eff_von_mises_stress",
    "max_eqv_plast_strain",
    "projectile_mean_vel_z",
)
_MONITOR_FORMATS = dict(MONITOR_SCHEMA)
STANDARD_MONITOR_SCHEMA = tuple((name, _MONITOR_FORMATS[name]) for name in STANDARD_MONITOR_COLUMNS)
STANDARD_MONITOR_HEADER = ",".join(name for name, _ in STANDARD_MONITOR_SCHEMA) + "\n"
MONITOR_HEADER = STANDARD_MONITOR_HEADER


@dataclass(frozen=True, slots=True, kw_only=True)
class ThermalObservation:
    """Reduced accepted-state measurements, never projected extrema."""

    min_temp: float
    max_temp: float
    max_homologous_temp: float
    thermal_input_energy: float
    stored_thermal_energy: float
    removed_thermal_energy: float
    reversible_thermal_exchange: float
    thermal_energy_residual: float
    unspent_melt_fracture_work: float
    melted_point_count: int
    active_thermal_point_count: int

    @classmethod
    def from_reduced(
        cls, sums: "npt.NDArray[np.float64]", maxima: "npt.NDArray[np.float64]"
    ) -> "ThermalObservation":
        heat, stored, removed, unspent, melted, exchange, count = sums
        return cls(
            min_temp=float(-maxima[0]) if count else 0.0,
            max_temp=float(maxima[1]) if count else 0.0,
            max_homologous_temp=float(maxima[2]) if count else 0.0,
            thermal_input_energy=float(heat),
            stored_thermal_energy=float(stored),
            removed_thermal_energy=float(removed),
            reversible_thermal_exchange=float(exchange),
            thermal_energy_residual=float(heat + exchange - stored - removed),
            unspent_melt_fracture_work=float(unspent),
            melted_point_count=int(melted),
            active_thermal_point_count=int(count),
        )


THERMAL_MONITOR_SCHEMA = tuple(
    (name, "" if name in ("melted_point_count", "active_thermal_point_count") else ".6e")
    for name in ThermalObservation.__dataclass_fields__
)
MATERIAL_HOURGLASS_MONITOR_SCHEMA = (
    ("material_hg_work_corr", ".6e"),
)  # material-hourglass runs only
PASSIVE_MONITOR_SCHEMA = (
    ("max_initial_overlap_offset", ".6e"),  # fixed-offset nodal contact
    ("slave_tributary_area", ".6e"),
)  # engaged reference boundary-tributary proxy
# debug.contact_diagnostics runs only: the contact-work quadrature
# indicator [J], the sweep releases still penetrating (beyond / within the
# passive offset), the energetic separations, the rebuild closures
# (cumulative counts) and the current orphan-node count
# (OBSERVATION_TIME_LEVELS['contact_diag_monitor'])
CONTACT_DIAG_MONITOR_SCHEMA = (
    ("contact_work_quadrature_indicator", ".6e"),
    ("pair_release_beyond_offset_count", ""),
    ("pair_release_within_offset_count", ""),
    ("separation_closure_count", ""),
    ("surface_update_closure_count", ""),
    ("orphan_node_count", ""),
)

# Additional energy, mass and loaded-face observations at monitor row
# times. Energy-transfer shares are in joules; removed masses are in
# kilograms. Kinetic terms use staggered velocities and distinguish
# numerical from surviving physical mass. CArea* uses current geometry and
# ANY/ALL loaded-vertex masks on the reference exterior inventory; absent
# measurements are NaN. repr preserves the binary64 values supplied by the
# observation owner.
ENERGY_CHANNELS = (
    "observation_inc",
    "time",
    "damage_dissip",
    "removed_internal_energy_damage",
    "removed_internal_energy_collapse",
    "removed_internal_energy_geometric",
    "hg_work_share",
    "strain_rate_viscosity_work_share",
    "orphan_kinetic_energy",
    "surviving_material_kinetic_energy",
    "projectile_loaded_face_area_any",
    "projectile_loaded_face_area_all",
    "plate_loaded_face_area_any",
    "plate_loaded_face_area_all",
    "removed_mass_damage",
    "removed_mass_collapse",
    "removed_mass_geometric",
    "removed_contact_energy",
)


def monitor_schema(
    mode: str = "standard",
    *,
    thermal: bool = False,
    material_hourglass: bool = False,
    passive: bool = False,
    contact_diagnostics: bool = False,
) -> tuple[tuple[str, ...], ...]:
    """One column selection for both monitor headers and formatted rows."""
    if mode == "standard":
        return STANDARD_MONITOR_SCHEMA
    if mode != "full":
        raise ValueError('monitor mode must be "standard" or "full"')
    return (
        MONITOR_SCHEMA
        + (THERMAL_MONITOR_SCHEMA if thermal else ())
        + (MATERIAL_HOURGLASS_MONITOR_SCHEMA if material_hourglass else ())
        + (PASSIVE_MONITOR_SCHEMA if passive else ())
        + (CONTACT_DIAG_MONITOR_SCHEMA if contact_diagnostics else ())
    )


def open_channels(output_dir: str, rank: int) -> TextIO:
    """Open rank-zero energy_channels.txt or a null sink, with header."""
    stream = open(f"{output_dir}/energy_channels.txt", "w") if rank == 0 else open(os.devnull, "w")
    stream.write(",".join(ENERGY_CHANNELS) + "\n")
    return stream


def channels_row(
    *,
    inc: int,
    time: float,
    energy_transfers: "EnergyTransfers",
    kinetic: "KineticObservation",
    areas: "ContactAreaObservation",
    erosion: Mapping[str, float],
) -> str:
    """Format energy, kinetic, area and removed-mass observations."""
    values = (
        energy_transfers.damage,
        energy_transfers.removed_damage,
        energy_transfers.removed_collapse,
        energy_transfers.removed_geometric,
        energy_transfers.hourglass,
        energy_transfers.strain_rate_viscosity,
        kinetic.orphan,
        kinetic.physical,
        areas.bullet_any,
        areas.bullet_all,
        areas.plate_any,
        areas.plate_all,
        erosion["removed_mass_damage"],
        erosion["removed_mass_collapse"],
        erosion["removed_mass_geometric"],
        energy_transfers.removed_contact,
    )
    return ",".join([str(int(inc)), repr(float(time)), *(repr(float(v)) for v in values)]) + "\n"


@dataclass(frozen=True, slots=True, kw_only=True)
class MonitorRow:
    observation_inc: int
    time: float
    accepted_dt: float
    proposed_dt: float
    kinetic_energy: float
    internal_work: float
    accounted_energy: float
    strain_energy: float
    plast_work: float
    friction_dissip: float
    viscous_dissip: float
    numerical_work: float
    algorithmic_contact_area: float
    active_pair_count: float
    max_penetration: float
    max_nominal_traction: float
    max_eff_von_mises_stress: float
    max_eqv_plast_strain: float
    mean_probe_eqv_plast_strain: float
    projectile_mean_disp_z: float
    plate_probe_disp_z: float
    projectile_mean_vel_z: float
    stored_contact_energy: float
    total_from_internal_work: float
    internal_work_remainder: float
    projectile_contact_impulse_z: float
    released_contact_energy: float
    contact_damping_work: float
    projectile_mean_vel_x: float
    projectile_mean_disp_x: float
    plate_max_disp_z: float
    work_split_residual: float
    accounted_energy_with_contact_storage: float
    contact_onset_penetration_sum: float
    positive_penetration_onset_count: int
    traction_cap_count: int
    penetration_warning_count: int
    contact_pair_dt: float
    distortion_control_work: float
    active_distortion_control_count: int
    corner_force_work: float
    active_corner_pair_count: int
    coupled_constr_dt_viol_count: int
    coupled_constr_dt_cap_count: int
    corner_force_outside_face_count: int
    run_max_corner_bary_l1_norm: float
    released_tang_contact_energy: float
    rigid_projection_energy_loss: float
    contact_discrete_work_corr: float
    thermal: ThermalObservation | None = None
    material_hg_work_corr: float | None = None  # signed published-minus-point work [J]
    passive: tuple | None = (
        # (PASSIVE) (the largest offset g0 among the row's admitted pairs
        # [m], the node measure
        None
    )
    # of the engaged pairs [m^2]), passive rows only
    contact_diagnostics: tuple | None = (
        # CONTACT_DIAG_MONITOR_SCHEMA's values in its order,
        # debug.contact_diagnostics rows only
        None
    )

    def format(self, *, mode: str = "standard") -> str:
        # Preserve integer columns and their full precision, plus the
        # selected floating formats. A homogeneous float row can lose large
        # integer IDs.
        values = [format(getattr(self, name), spec) for name, spec in monitor_schema(mode)]
        if mode == "standard":
            return ",".join(values) + "\n"
        if self.thermal is not None:
            values.extend(
                format(getattr(self.thermal, name), spec) for name, spec in THERMAL_MONITOR_SCHEMA
            )
        if self.material_hg_work_corr is not None:
            values.extend(
                format(self.material_hg_work_corr, spec)
                for _, spec in MATERIAL_HOURGLASS_MONITOR_SCHEMA
            )
        if self.passive is not None:
            values.extend(
                format(value, spec)
                for value, (_, spec) in zip(self.passive, PASSIVE_MONITOR_SCHEMA, strict=True)
            )
        if self.contact_diagnostics is not None:
            values.extend(
                format(value, spec)
                for value, (_, spec) in zip(
                    self.contact_diagnostics, CONTACT_DIAG_MONITOR_SCHEMA, strict=True
                )
            )
        return ",".join(values) + "\n"


def open_monitor(
    output_dir: str,
    rank: int,
    *,
    thermal: bool = False,
    material_hourglass: bool = False,
    passive: bool = False,
    contact_diagnostics: bool = False,
    nodal: bool = False,
    console: Console | None = None,
) -> TextIO:
    """Open the monitor with its column schema and console explanations."""
    console = Console() if console is None else console
    stream = open(f"{output_dir}/impact_monitor.txt", "w") if rank == 0 else open(os.devnull, "w")
    schema = monitor_schema(
        console.mode,
        thermal=thermal,
        material_hourglass=material_hourglass,
        passive=passive,
        contact_diagnostics=contact_diagnostics,
    )
    stream.write(",".join(name for name, _ in schema) + "\n")
    if nodal:
        console.write(
            "monitor header v11: algorithmic_contact_area is the reference slave "
            "boundary-tributary proxy; "
            "max_nominal_traction is nominal force/proxy area. These columns are not "
            "physical interface area or pressure. "
            "Normal storage is E=1/2 K_n p_eff^2 with K_n frozen per episode.",
            detail=True,
        )
    else:
        console.write(
            "monitor header v11: contact_discrete_work_corr = weightRemark + onsetWeight "
            "- areaRemark; "
            "traction_cap_count/penetration_warning_count describe the selected role. "
            "algorithmic_contact_area sums projected "
            "pair measures, frozen at birth and face changes under passive modes.",
            detail=True,
        )
    console.write(
        "monitor semantics: max_eff_von_mises_stress = effective undamaged GP Mises; VTK "
        "mises = projected Mises of activity-weighted damaged stress. "
        "accounted_energy and total_from_internal_work share the work identity, not an "
        "independent closure test. "
        "dt/contact_startup_ref uses the fixed initial reference; TIMESTEP records hold "
        "current caps.",
        detail=True,
    )
    if thermal:
        console.write(
            f"monitor thermal extension: {len(schema)} cols; temperatures [K], heat accounts [J], "
            "raw existing-GP extrema; thermal energy is not an extra accounted_energy "
            "contribution.",
            detail=True,
        )
    if material_hourglass:
        console.write(
            f"material hourglass monitor columns: {len(schema)} cols; "
            "material_hg_work_corr = the published-minus-point work of the "
            "8-point hexahedra [J], subtracted inside work_split_residual and carried by "
            "accounted_energy as its own term; max_eff_von_mises_stress / "
            "max_eqv_plast_strain / mean_probe_eqv_plast_strain include the promoted "
            "cells' 8 points.",
            detail=True,
        )
    if passive and nodal:
        console.write(
            f"monitor passive-contact extension: {len(schema)} cols; "
            "max_initial_overlap_offset is the pair offset g0 [m]; "
            "slave_tributary_area and algorithmic_contact_area are reference "
            "boundary-tributary proxies [m^2].",
            detail=True,
        )
    elif passive:
        console.write(
            f"monitor passive-contact extension: {len(schema)} cols; "
            "max_initial_overlap_offset = the largest pair offset g0 among the "
            "row's admitted pairs [m] (the residual interpenetration the passive law "
            "accepts; its stop line); "
            "slave_tributary_area = the engaged pairs' node measures [m^2]; "
            "algorithmic_contact_area is projected.",
            detail=True,
        )
    if contact_diagnostics:
        console.write(
            f"monitor contact_diagnostics extension: {len(schema)} cols; "
            "contact_work_quadrature_indicator = cumulative 1/2 |dF . du| over "
            "pair-steps "
            "[J] (an endpoint-rule indicator, not a nonlinear path-error bound), "
            "pair_release_beyond_offset_count / pair_release_within_offset_count = "
            "cumulative sweep releases "
            "still penetrating beyond / within their passive offset, "
            "separation_closure_count = cumulative energetic separations, "
            "surface_update_closure_count = cumulative rebuild closures, "
            "orphan_node_count = owned nodes with zero physical mass now.",
            detail=True,
        )
    return stream


def timestep_comment(
    selection: "TimestepSelection",
    *,
    step: int,
    time: float,
    accepted_dt: float | None = None,
    end_time_clipped: bool | None = None,
    events: dict[str, Any] | None = None,
) -> str:
    """Archive agreed scalar timestep channels at monitor cadence.

    The driver supplies whether the accepted interval was clipped at the
    end time. A missing flag means the source did not record the cause.
    Nonfinite cap sentinels use strings for strict JSON.
    """
    # TimestepSelection carries Boolean policy selectors and real channels.
    # Native/NumPy paths may supply numpy.float64/bool_; annotations alone
    # do not coerce them. Normalize only the detached output, never the
    # offered timestep or controller measurements.
    row: dict[str, float | bool | str | None] = {
        key: bool(value) if key in ("composite", "pair_ceiling", "step_growth") else float(value)
        for key, value in asdict(selection).items()
    }
    accepted = None if accepted_dt is None else float(accepted_dt)
    row.update(
        step=int(step),
        time=float(time),
        accepted_dt=accepted,
        limiter=selection.limiter,
        end_time_clipped=None if end_time_clipped is None else bool(end_time_clipped),
        reduced_after_selection=accepted is not None and accepted < float(selection.selected),
    )
    # Optional direct-caller events can add counters produced after
    # selection, such as a transition secant or separation. The shipped
    # driver does not supply this argument; its TIMESTEP rows contain
    # selection fields.
    if events:
        row.update({key: int(value) for key, value in events.items()})
    row = {
        key: str(value) if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in row.items()
    }
    return "# TIMESTEP " + json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
