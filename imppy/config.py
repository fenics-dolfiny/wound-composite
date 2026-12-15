"""Resolve mechanical, geometric and execution settings before meshing.

ConfigInput.load reads the public input pair and environment overrides
without importing a numerical runtime. build_config resolves a copy into
typed records, material properties and a mesh request. GP denotes a
quadrature (Gauss) point. Two things live elsewhere:

    post-mesh derived   kn, cn, h_contact, sigma_cap and the contact
                        topology need the mesh; they are initialisation
                        output, and imppy/contact/setup.py owns them.
    per-step state      controller memory and constitutive/contact
                        histories belong to their runtime owners, not
                        configuration.

The resolved bundle is complete at construction. Mesh-dependent values are
absent rather than placeholders: reading a derived value before setup must
not silently bind an incorrect scalar into a later numerical expression.
"""

from __future__ import annotations

import json
import math
import os
import sys
import typing
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from types import UnionType
from typing import Any

from imppy.config_layout import (
    decode_input,
    environment_overrides,
    input_errors,
    validate_environment,
    validate_public,
)


def uses_assembled_contact_step(cfg: Config) -> bool:
    """Check for a null factor (the default): nodal assembled-row steps.

    A positive authored factor retains its additional pair and BV-wave
    caps.
    """
    return getattr(cfg.time, "contact_cfl", 1.0) is None


def contact_ceiling_factor(cfg: Config) -> float:
    """Resolve the optional startup factor for every contact backend."""
    raw = getattr(cfg.time, "contact_cfl", 1.0)
    if raw is not None:
        return float(raw)
    return float(cfg.time.cfl_safety)


# -------------------------------------------------------------------------
# Constitutive model selection
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Which constitutive model and objective stress rate are in force.

    Select objective hypoelastic J2 return or multiplicative
    elastoplasticity (F = Fe Fp). The hypoelastic stress rates are
    Green--Naghdi (gn) and Jaumann. Thermal dilatation evaluates its
    constant-K hydrostat from a volume potential; the selected deviatoric
    stress update is unchanged.
    """

    irs_order: (
        int  # quadrature policy: 0=one-point, 1=standard, 2=over-integration; fem/quadrature.py
    )
    var_order: int  # first-order displacement on each supported cell type
    constitutive_model: str  # 'hypo' | 'hyper'; thermal dilatation uses a state hydrostat
    stress_rate: str  # public selections: 'gn' | 'jaumann'


# -------------------------------------------------------------------------
# Failure limits, abort thresholds, model-validity envelope
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LimitsConfig:
    """Kinematic floors, per-GP abort thresholds and the validity envelope.

    enable_damage / enable_element_deletion default to false and are the
    user's to switch on. Damage is the one domain of
    imppy/constitutive/damage.py on both constitutive paths (see
    docs/imppy/theory.md and the damage module): the Johnson-Cook
    initiation index, then a fracture-energy evolution with the element's
    characteristic length, a fracture energy per card -- a cited
    calibration or a derived proxy, whose status the card records. A
    damage-enabled body whose card has an initiation set but no fracture
    energy record is refused before any mesh exists. A card declaring no
    fracture model stays elastoplastic, reported as FRACTURE_MODEL_NONE_*
    in model_scope. The rigid projectile, Taylor anvil and bullet with
    enable_bullet_damage=false (public model.damage.bullet=false) are
    exempt. enable_bullet_damage defaults to true, is subordinate to
    enable_damage, and does not change the bullet's strength or plasticity
    model.
    """

    enable_damage: bool
    enable_bullet_damage: bool
    enable_element_deletion: bool
    element_deletion_min_failed_points: str | int  # 'all' or a positive per-element count
    j_min: float  # constitutive volume-weight and local admissibility floor
    j_comp_min: float  # volumetric pressure continuation/clamp threshold
    j_inv_min: float  # abs(det(F)) floor in the regularized kinematic inverse
    eqp_hardening_cap: (
        float  # null only: no global JC saturation; a card declares its own (reason in its notes)
    )
    # (annotated float so the raw-type check runs; nullability from
    # config_defaults.json)
    j_gp_abort: float  # per-GP controlled-abort thresholds
    cell_jacobian_min: float  # whole-cell pointwise current/reference Jacobian margin
    cell_jacobian_max_depth: int  # subdivision cap, unresolved remains fail-closed
    sigma_gp_abort: float
    validity_j_min: float  # stricter model-validity limits
    validity_sigma_min: float
    abort_on_nan: bool
    j_abort_min: float
    mass_floor_factor: float  # validated compatibility setting; no runtime mass padding
    orphan_node_policy: str  # retain last-positive inertia/coasting, or freeze fully orphaned nodes


# -------------------------------------------------------------------------
# Time integration and the stability envelope
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TimeConfig:
    """CFL envelope, step growth and the end time.

    cfl_safety scales the coupled budget (2*CFL)^2. Exceeding the
    configured stability_cfl_max assessment ceiling adds a status-changing
    reason; that ceiling has no independent numerical derivation.
    stability_contact_cfl_max is a contact-resolution reporting threshold.
    Neither assessment changes timestep selection.
    """

    stability_cfl_max: float
    stability_contact_cfl_max: float  # contact-resolution flag, not an operator stability limit
    cfl_safety: float  # (0,1): reserves a positive constraint budget
    contact_cfl: float | None  # null: current assembled nodal contact bound
    t_end: float
    dt_growth: float
    dt_min_factor: float
    use_plastic_adaptive_dt: bool
    plastic_tol: float
    plastic_reduce_min: float
    energy_closure_tol: float
    dt_composite: bool
    step_regrowth: bool = True  # bounded whole returns; fixed-operator norm policy only
    # Composite step budget [J]. With null, compute
    # 0.8 * max(0.02 * initial_kinetic_energy, 0.5) after meshing.
    dt_acc_budget: float | None = None


# -------------------------------------------------------------------------
# Contact: penalty law, friction, search
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ContactConfig:
    """Numerical nodal-contact choices; volume geometry sets stiffness."""

    pen_target_fraction: float  # reporting quality threshold p/h_contact; does not set stiffness
    friction_penalty_factor: float  # kt = factor * kn
    damping_ratio: float  # contact normal damping ratio
    grace_transits: float  # engagement grace window, in wave transits
    dip_factor_fwd: float
    rev_topk: int  # centroid seeds, completed by conservative bounds; <=0 exhaustive
    role: str  # auto | bullet_slave | plate_slave
    expose_interior: bool  # Faces exposed by deletion enter the rebuilt contact boundary.
    # False is refused: contact must act on the current exterior,
    # including newly exposed crater faces.
    forward_slave_zone: str  # 'all' selects every projectile surface node.
    # 'tip' is refused: shared rim nodes retain flank
    # support and cannot define a disjoint partition.
    quad_degeneracy_eps: float  # routes near-degenerate quads to the exact helper
    face_hysteresis: float  # relative margin a rival face must beat to
    # displace the tracked one
    friction_use_spring_only: bool
    taumax: bool  # Bowden-Tabor shear cap on friction
    cap_mode: str  # fixed 'off'; the nodal law has no empirical pressure cap
    bipenalty: bool  # fixed false; true is refused
    bipenalty_scale: float  # inert when the mandatory bipenalty=false is respected
    mass_penalty_time: float  # fixed zero; nonzero values are refused
    kin_contact: bool  # kinematic-arrest contact channel
    surf_all: bool  # select the full target exterior, otherwise its z=0 faces
    overlap_offset: (
        bool  # required: static overclosure births unloaded; g0 stays fixed while loaded
    )
    kn_mode: str  # only 'nodal': positive volume-based Kn [N/m], fixed for the loaded episode
    kn_beta: float  # Dimensionless multiplier of the problem-dependent numerical stiffness scale.
    # A value alone does not guarantee enforcement accuracy or impact
    # convergence.


# -------------------------------------------------------------------------
# Distortion control (DC velocity-level, CORNER_FORCE force-level) and
# erosion
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class DistortionConfig:
    """Distortion correction, corner-to-face force penalties, cell removal.

    dc_mode selects velocity-impulse projection, an integration-point
    stretch force barrier, or off. corner_force supplements the impulse
    correction.
    """

    dc_mode: str  # 'impulse' | 'force' | 'off'
    enable_dc: bool  # singular-stretch GP force barrier
    enable_dc_impulse: bool  # impulse mode (default)
    dc_corner: bool
    dc_cell: bool  # opt-in adaptive whole-cell impulse constraints
    dc_fast_rows: bool  # reuse unchanged per-apply factors and fuse rank reductions
    dc_colour_deferred_completion: bool  # agree nonfinal colour failures at the next prepare
    dc_scan_prefilter: bool  # conservatively omit provably row-free corner SVDs
    dc_coarse_persistent_worker: bool  # optional bounded native proposer process reuse
    dc_r: float  # impulse stretch floor / force asymptote; also the corner-force activation ratio
    dc_r_act: float  # constraint-screening / force-activation stretch
    dc_d_floor: float
    corner_force: bool  # optional corner-to-face force penalty
    corner_force_beta: (
        float  # default 1/0.96^2-1: chosen added-stiffness ratio for a 4% step reduction
    )
    delete_collapsed_elements: bool  # material-point-collapse deletion policy
    enable_geometric_erosion: (
        bool  # explicit whole-cell threshold deletion on selected material classes
    )
    geometric_erosion_j_min: float  # pointwise current/reference local volume threshold
    erode_folded_bullet_cells: (
        bool  # remove exactly proved projectile folds; null selects the projectile-fold rule:
    )
    # read Config.bullet_fold_erosion; an authored value must equal its
    # resolved value
    dc_bodies: str = "both"  # target/projectile classes: both | plate | bullet
    geometric_erosion_bodies: str = "plate"  # plate | bullet | both
    collapse_deletion_bodies: str = "both"  # independent GP-collapse deletion selection


# -------------------------------------------------------------------------
# Numerical regularization: viscosity and hourglass
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RegularizationConfig:
    """Bulk viscosity, strain-rate viscosity, one-point hourglass control.

    ForceAssembler applies a 1e30 [1/s] overflow cap to bulk-viscosity
    rates. DampingTables uses the same rate when forming the timestep
    bounds.

    """

    enable_bulk_visc: bool
    bv_b1: float  # linear coefficient
    bv_b2: float  # quadratic coefficient
    enable_strain_rate_viscosity: bool  # Mesh-scaled viscosity; distinct from hourglass control.
    strain_rate_c1: float
    strain_rate_c2: float
    hourglass_control: str  # off | viscous | physical | material: one-point hourglass control


# -------------------------------------------------------------------------
# Scenario geometry and the impact condition
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Impact velocity, friction, projectile inertia and Taylor-anvil mode.

    Body shape, placement and discretization belong to GeometryConfig.
    """

    rigid_bullet: bool
    bullet_mass_override: float  # 0 = use the discrete lumped mesh mass
    bullet_density_scale: (
        float  # multiplies the bullet card's rho at loading (1.0 = the card as written)
    )
    v_bullet: float
    mu_fric: float
    taylor: bool  # quasi-rigid elastic anvil cross-check mode


# -------------------------------------------------------------------------
# Geometry: shape, placement, orientation and discretization
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BulletZone:
    """One projectile's placement, orientation, target-refinement factors.

    x, y and z are lengths in metres; angles are degrees. The default
    target refinement uses r_factor and h_factor times the projectile
    radius for its zone radius and element size; explicit target zones
    override that refinement. Shape, speed, material and damage settings
    are shared across projectiles. For tilted projectiles z follows the
    highest-vertex standoff convention.
    """

    x: float
    y: float
    z: float
    r_factor: float = 2.5
    h_factor: float = 0.2
    tilt_deg: float = 0.0
    azimuth_deg: float = 0.0

    @property
    def axis_dir(self) -> tuple[float, float, float]:
        """Return the rear-to-tip axis: tilt from +z, azimuth from +x."""
        tilt, azimuth = math.radians(self.tilt_deg), math.radians(self.azimuth_deg)
        if tilt == 0.0:
            return (0.0, 0.0, 1.0)
        if azimuth == 0.0:
            return (math.sin(tilt), 0.0, math.cos(tilt))
        return (
            math.sin(tilt) * math.cos(azimuth),
            math.sin(tilt) * math.sin(azimuth),
            math.cos(tilt),
        )


@dataclass(frozen=True, slots=True)
class GeometryConfig:
    """Body shape, instance placement and discretization requests.

    Requests only -- what the mesh delivers is MeshRequest and, after
    meshing, h_min/h_contact. See docs/imppy/configuration_reference.md,
    `geometry`.
    """

    target: str  # 'plate' | 'assembly'; same impact frame

    # --- placement on the plate ------------------------------------------
    impact_x0: float  # [m] single-tip fallback when bullets_zones=null
    impact_y0: float  # (0, 0) is the plate centre
    bullet_tip_z: float  # [m] initial tip position; < 0, below the plate
    tilt_deg: float  # [deg] default instance tilt; azimuth defaults to zero

    # --- plate shape -----------------------------------------------------
    plate_lx: float
    plate_ly: float
    plate_t: float

    # --- projectile shape ------------------------------------------------
    bullet_geom: str  # 'legacy' | 'b32core'; carries its own defaults
    bullet_r: float
    nose_len: float
    tip_r: float
    l_bullet: float
    nose_type: str  # 'hemi' | 'cone'
    flat_nose: bool  # forced true in taylor mode
    tip_truncation: float

    # --- plate discretisation --------------------------------------------
    h_divisor: float  # nominal D/h report only; zones control the mesh
    nz_plate: int  # element layers through the plate thickness
    bullets_zones: tuple  # BulletZone instances; raw null = one default tip
    refinement_zones: tuple  # optional target-only (x, y, r_factor, h_factor)
    # override; null = zones around every bullet
    h_outer_plate_factor: float  # far-field element size, in plate thicknesses
    ring_radius_factor: float  # transition ring radius, in zone radii
    ring_h_factor: float  # transition ring element size, in zone sizes
    optimize_2d: bool  # run 2D optimisation on the plate surface

    # --- projectile ------------------------------------------------------
    ntheta_bullet: int  # circumferential divisions
    nr_bullet: int  # radial divisions of the cross-section
    nz_cyl_bullet: int  # axial divisions of the cylindrical body
    nz_hemi_bullet: int  # axial divisions of the nose
    core_fraction: float  # structured core size, as a fraction of radius

    # --- measurement region ----------------------------------------------
    # Not a body and not a mesh control: where the two diagnostic probes
    # sample the plate. plate_probe_disp_z interpolates its reference CG1
    # field at (probe_x0,probe_y0,0), using a vertex value only when one
    # coincides; a point outside the target is refused. peeq_mid averages
    # over the cylinder of radius probe_r and depth probe_z about the same
    # point. Geometric all the same.

    # The centre is in ABSOLUTE plate coordinates, like bullets_zones: it
    # does NOT follow impact_x0/impact_y0. Measuring away from the impact
    # is a legitimate choice, so an offset is reported at startup rather
    # than refused.
    probe_x0: float  # [m] probe centre, in plate coordinates
    probe_y0: float  # (0, 0) is the plate centre
    probe_r: float  # [m] radius
    probe_z: float  # [m] depth into the plate from the impact
    # face at z=0; in (0, plate_t]


# -------------------------------------------------------------------------
# Bonded plate/post/plate target; plate dimensions stay in GeometryConfig.
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AssemblyConfig:
    bushing_profile: str  # two_flange | four_flange
    plate_seating: str  # centered | inner_flange | end_faces; four_flange only
    flange_radius: float
    shaft_radius: float
    flange_thickness: float
    shaft_length: float
    flange_pair_gap: float  # clear gap within each four-flange end pair
    centers: tuple  # absolute (x, y) post centres, metres
    nz_flange: int
    nz_shaft: int
    nz_pair_clearance: int  # layers in each end-pair shaft gap or exposed plate clearance
    n_shaft: int  # elements across shaft diameter
    n_flange: int  # 2*(flange radius-shaft radius)/target size

    def height(self, plate_thickness: float) -> float:
        """Return the full height, including plates outside the bushing."""
        if self.bushing_profile == "four_flange":
            bushing_height = (
                4 * self.flange_thickness + 2 * self.flange_pair_gap + self.shaft_length
            )
            return bushing_height + (
                2 * plate_thickness if self.plate_seating == "end_faces" else 0.0
            )
        return 2 * plate_thickness + 2 * self.flange_thickness + self.shaft_length


# -------------------------------------------------------------------------
# Material card selection
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MaterialsConfig:
    """WHICH cards to load from materials.json -- never the card data.

    The catalogue is the single source of material truth. Taylor mode
    selects the TAYLOR_PLATE card rather than mutating the chosen plate's
    E/nu/rho and JC_A in place. Material properties retain the selected
    card's provenance.
    """

    plate_card: str
    bullet_card: str
    catalogue_path: str = ""  # resolved at build time; archived with the run


# -------------------------------------------------------------------------
# DERIVED: elastic constants and wave speeds
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BodyProperties:
    """One body's card values and derived constitutive properties."""

    card: str  # catalogue key
    data: dict  # the raw card: jc_strength, jc_damage, thermal, source
    E: float
    nu: float
    rho: float
    lam: float  # Lame first parameter
    mu: float  # shear modulus
    kappa: float  # bulk modulus
    c_p: float  # dilatational wave speed
    c_s: float  # shear wave speed
    c_wave: float  # max(c_p, c_s)

    t_room: float  # reference temperature [K]
    t_melt: float  # melt temperature [K]
    c_heat: float  # specific heat [J/(kg K)]; required when thermal is enabled
    alpha_th: float  # secant linear expansion [1/K]; required for thermal dilatation

    # Johnson-Cook strength; thermal softening is opt-in through
    # ThermalConfig.
    jc_A: float
    jc_B: float
    jc_n: float
    jc_C: float
    jc_m: float
    jc_epsdot0: float  # [1/s] reference strain rate

    # Johnson-Cook damage INITIATION (the card's jc_damage): D1..D5 with D3
    # in the internal convention (the original Johnson-Cook form, using
    # normalize_d3 in imppy/constitutive/damage.py and the card's declared
    # convention), the damage reference rate, the source and the
    # calibration domain. A card with no fracture model says so in
    # `no_fracture_model`; omission is not a declaration. That card's D-set
    # is a placeholder (D1 = 1e9, an astronomically large failure strain)
    # so that the per-GP arrays exist on every point; the damage domain
    # never reads it, because damage initiation is inactive for that body.
    # jc_damage_null records the null, so the caller can report it without
    # re-reading the card. TRUTHINESS, deliberately: a missing key, an
    # explicit null AND an empty dict all count as absent, matching
    # `card.get("jc_damage") or None`.
    jc_damage_null: bool
    jc_D1: float
    jc_D2: float
    jc_D3: float
    jc_D4: float
    jc_D5: float
    jc_damage_convention: str  # 'johnson-cook-1985' | 'abaqus' | '' when null
    jc_damage_rate_law: str  # an imppy.constitutive.damage.RATE_LAWS name, '' when null
    jc_damage_epsdot0: float  # [1/s] the damage card's reference rate; nan when null
    jc_damage_source: str
    jc_damage_domain: str
    # Damage EVOLUTION (the card's damage_evolution): the fracture-energy
    # law and G_f [J/m^2] with its source. `fracture` is the resolution of
    # the two records: 'complete' (an initiation set and an evolution
    # record, its G_f a cited calibration or a derived proxy),
    # 'declared-none' (no_fracture_model), 'incomplete' (an initiation set
    # without an evolution record). Damage accepts the first, runs the
    # second elastoplastic (FRACTURE_MODEL_NONE_*) and refuses the third
    # before any mesh exists (except exempt bodies).
    damage_law: str  # 'exponential-energy' | ''
    g_f: float  # [J/m^2]; nan when absent
    g_f_source: str
    g_f_status: str  # 'cited-calibration' | 'derived-proxy' | '' when absent: the card's
    # declaration, echoed in run_setup.json's config entry;
    # run_status does not assess it
    fracture: str  # 'complete' | 'declared-none' | 'incomplete'
    no_fracture_model: str  # the card's declaration, '' when it has a model

    # Hardening-validity cap and calibration limit, with their provenance.
    # Separate on purpose: a finite saturation cap is an admissible
    # calibration boundary only when the card documents that connection.
    # The _src strings reach run_status.json, so they are values, not
    # commentary.
    eqp_cap: float
    eqp_cap_src: str  # 'card' | 'card-unbounded' | 'global-default'
    eqp_calib: float
    eqp_calib_src: (
        str  # 'card' | 'card-unknown' (declared unknown) | 'saturation-cap' | 'undeclared'
    )


@dataclass(frozen=True, slots=True)
class MaterialProperties:
    """DERIVED from the selected cards.

    Computed here, never stored in a table.

    lam/mu/kappa/c_p/c_s are exact consequences of (E, nu, rho). Writing
    them into a configuration file would let a table carry an elastic
    modulus that disagrees with the card it claims to come from -- the same
    hazard as storing enable_dc beside dc_mode.
    """

    plate: BodyProperties
    bullet: BodyProperties
    c_wave: float  # max across bodies; the CFL wave speed


# -------------------------------------------------------------------------
# DERIVED: analytic projectile volume and mass
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ProjectileGeometry:
    """Analytic per-projectile volume and mass for setup estimates.

    Mesh integration determines the assembled mass; a configured
    rigid-projectile mass override rescales it. Approximating curved
    boundaries can make the discrete mass differ from this analytic
    reference.
    """

    v_nose: float  # [m^3] nose volume; 0 for a flat nose
    v_cylinder: float  # [m^3] cylindrical body
    v_total: float  # [m^3]
    mass_analytic: float  # [kg] rho_bullet * v_total
    count: int = 1

    @property
    def total_mass_analytic(self) -> float:
        """Return the population mass; mass_analytic stays per instance."""
        return self.count * self.mass_analytic


# -------------------------------------------------------------------------
# DERIVED: the mesh request
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MeshRequest:
    """Resolved mesher inputs and nominal size/time estimates.

    refinement_zones and h_outer_plate drive target meshing. The
    D/h_divisor h_impact_target/h_far_target and their time estimates are
    report-only. Actual h_min/h_contact and stable timesteps are computed
    after meshing.
    """

    projectile_diameter: float
    h_impact_target: float  # projectile_diameter / h_divisor
    h_far_target: float  # 5x the impact target
    target_dt_impact: float  # cfl_safety * h_impact / c_wave
    target_dt_far: float
    tilt_rad: float  # first instance; single-projectile adapters
    bullet_axis_dir: tuple  # first instance; all axes live on BulletZone

    # Resolved plate refinement zones: ((x, y, radius, h), ...) in metres,
    # ready to hand to the mesh factory. Derived from
    # geometry.bullets_zones or the explicit geometry.refinement_zones
    # target-only override: the centre passes through as authored (an
    # ABSOLUTE plate coordinate, not an offset), and the two factors are
    # scaled by the projectile RADIUS.
    refinement_zones: tuple

    # Far-field plate element size. Authored as a multiple of the plate
    # THICKNESS, not of the projectile: away from the impact the mesh only
    # has to carry the flexural wave through the plate, and thickness is
    # what sets that scale.
    h_outer_plate: float

    # Nose truncation actually requested. A flat nose has no apex to
    # truncate and a cone is meshed to its point, so both force 0.0
    # regardless of what geometry.tip_truncation says. Deriving it here
    # means the mesh call takes a value rather than restating the rule at
    # the call site.
    tip_truncation: float


# Mesh-derived contact values belong to ContactSetup/ContactTopology.
# The bulk-viscosity cap caveat is documented with RegularizationConfig.


@dataclass(frozen=True, slots=True)
class SolversConfig:
    """Convergence tolerances and iteration limits for impulse constraints.

    Projected Gauss-Seidel solves distortion and rigid-body contact
    constraints. Their absolute tolerances retain the separate units of
    singular stretch and normal gap. Iteration limits bound work;
    convergence is checked separately.

    pgs_dbl_eps records binary64 roundoff for forward-error estimates, and
    pgs_fe_factor scales those bounds. Recording the arithmetic constants
    keeps the error estimates interpretable from the archived
    configuration.
    """

    pgs_rtol: float  # relative KKT tolerance, dimensionless
    pgs_dc_relaxation: float  # SOR accelerator, (0,2); bounded cold PGS fallback
    pgs_dc_max_sweeps: int  # bounded iteration budget, not a convergence tolerance
    pgs_kin_max_sweeps: int  # rigid-contact bounded iteration budget
    pgs_dc_stretch_atol: float  # DC: absolute singular-stretch increment
    pgs_dc_jacobian_atol: float  # DC: absolute determinant-ratio increment
    dc_cell_max_passes: int  # bounded adaptive constraint-set expansions
    pgs_kin_gap_rel: float  # dimensionless fraction of the rigid-contact handover depth
    pgs_fe_factor: float  # forward-error safety factor, >= 1
    pgs_i_cond_rel: float  # scale-relative inertia conditioning bound
    pgs_dbl_eps: float  # binary64 machine epsilon for the error bound


# -------------------------------------------------------------------------
# Output and monitoring
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class OutputConfig:
    """Observation cadence, visualization, optional numerical reports."""

    archive_sources: (
        bool  # optional driver/imppy copy; effective configuration and cards are always saved
    )
    vtk: bool  # write one temporal impact.vtkhdf through the HDF5 output adapter
    vtk_async: bool  # rank 0 writes sampled frames on its I/O thread; explicit final drain
    vtkhdf_gzip: int  # VTKHDF deflate level per field and step, 0..9 (0 = uncompressed)
    mon_every: int  # accepted-step interval between observations
    threads: int  # OpenMP budget for native kernels; the driver keeps BLAS at one thread
    # Append optional extended contact diagnostics columns to the full-mode
    # impact_monitor.txt (contact_work_quadrature_indicator,
    # pair_release_beyond_offset_count, pair_release_within_offset_count,
    # separation_closure_count, surface_update_closure_count,
    # orphan_node_count; reporting/monitor.py CONTACT_DIAG_MONITOR_SCHEMA).
    # Reporting only; enabling the contact diagnostics does not change
    # contact arithmetic.
    contact_diagnostics: bool
    # write the committed plastic work per cell -- the plast_work integrand
    # summed over each cell's points, with the cell's activity, material
    # and reference vertices -- once at the end, one file per rank
    # (plastic_cells_rank<r>.npz). Reporting only: no arithmetic changes.
    plastic_cells: bool
    # Rank 0 writes timestep_terms.jsonl after accepted increments:
    # consumed selection inputs/caps and the selected interval, plus
    # accepted-step annotations. Interpret with the matching configuration
    # and cap routines; end-time clipping and fresh coupled bounds can
    # shorten the accepted dt. Reporting only: no arithmetic changes.
    timestep_channels: bool
    # 0 = off; N >= 1: every rank keeps a preallocated arena of N events
    # (sub-phase marks, per collective phase work and wait, causes, contact
    # statistics deltas) and one row for the commit outside events, written
    # to event_timers_rank<RRR>.npz after the loop; later events are
    # counted as dropped. Reporting only: no arithmetic changes, no
    # communication.
    event_timers: int
    # (step, node) pairs: the consumed evaluations of steps s - 1 and s are
    # dumped (capture_*.npz beside the contact record) with the inputs a
    # replay needs and the contact diagnostics; the node's forward queries
    # keep their record rows. Serial, with debug.contact_diagnostics (the
    # record). Reporting only: no arithmetic changes.
    capture: tuple = ()
    console: str = (
        "standard"  # console detail and full-output auxiliary files: "standard" or "full"
    )


# -------------------------------------------------------------------------
# Native kernels and assembly selection
# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class KernelsConfig:
    """One toggle for contact, constitutive and regncontrol native modules.

    Serial runs retain the Python reference when false. MPI selects native
    kernels for an inherited choice and refuses an explicit false request;
    communication and FEM ownership do not change. The resolved flag is
    what every bundle selector and the run setup record read. Missing
    extensions fail validation; stale builds and failed self-tests refuse
    at bundle selection. There is no fallback to Python. Environment:
    IMPY_USE_CPP=1.
    """

    use_cpp: bool  # the C++ path (fail-closed)
    force_integrator: (
        str  # admission metadata only; actual assembly follows use_cpp and array layout
    )
    mass_assembly: str  # auto | matrix | direct; direct requires kernels.use_cpp


# -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ThermalConfig:
    """Adiabatic JC; expansion via a state hydrostat; no conduction."""

    enable: bool
    dilatation: bool
    beta: float
    damage_heat_fraction: float
    theta_max: float
    melt_policy: str


@dataclass(frozen=True, slots=True)
class ParallelConfig:
    """Native distributed mesh/contact execution under MPI.

    FEM fields always remain rank-local. Contact can use distributed search
    and histories. The mesh setup rank is empty. Distributed execution
    requires worker ranks. MPI fixes threads_per_rank and output.threads to
    one, warning on override, for the rank-local native bundles. Serial
    retains output.threads. Serial threads_per_rank metadata mirrors
    output.threads after resolution. MPI requires native kernels and
    refuses an explicitly authored Python request; an omitted backend
    resolves to native.
    """

    use_mpi: bool
    threads_per_rank: int
    mpi_contact_mode: str  # distributed: the only contact execution mode (FEM stays distributed)
    contact_query_batch: int  # maximum slave points in one peer-search message
    contact_peer_window: int  # maximum peer packets per search phase and direction
    contact_balance_interval: (
        int  # observed-work check cadence; 1 checks each call, 0 keeps fixed owners
    )
    contact_reply_threads: (
        int  # OpenMP threads per rank for the native nodal owner reply; 1 = serial
    )
    contact_core_lending: (
        str  # off | lend: waiting ranks lend their CPUs to the owner-reply team (lend-only)
    )
    contact_lend_bytes: int  # authored threshold: lend when at least this many request bytes arrive
    # off | lend: ranks waiting at the constitutive completion lend cores
    # to hypo_step's team
    constitutive_core_lending: str
    omp_wait_policy: str  # auto (MPI passive, serial inherit) | active | passive | inherit
    partition: str  # dolfinx | gp (mesh-only reference quadrature counts)
    partition_edges: str  # unit | shared_vertices, for the gp partition
    # [m] plate elements within it of an impact zone's centre weigh
    # partition_focus_weight (0 = off)
    partition_focus_radius: float
    partition_focus_weight: (
        float  # cost factor of the focus zone's plate elements in the gp partition (>= 1)
    )
    partition_bullet_weight: (
        float  # cost factor of the bullet's elements in the gp partition (>= 1)
    )
    # [m] only the bullet's front (behind the tip along
    # mesh.bullet_axis_dir) takes partition_bullet_weight (0 = the whole
    # bullet)
    partition_bullet_front: float
    partition_classes: str  # empty or comma-separated donor classes balanced beside GP counts

    @staticmethod
    def effective_threads(use_mpi: bool, requested: int) -> int:
        """Return one base thread per MPI rank, else the serial request."""
        return 1 if use_mpi else requested


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """CPython cyclic-collector schedule during accepted increments.

    none retains automatic collection. freeze collects and freezes after
    setup and unfreezes at loop exit. freeze_periodic also unfreezes,
    collects generation 2 and refreezes at multiples of gc_refreeze_steps,
    independently of output cadence. That interval must come from the
    measured garbage rate and per-rank memory budget; it is required only
    for freeze_periodic.

    Collection leaves the numerical formulas and fields unchanged. Each
    rank applies its local collector actions on the same accepted-step
    schedule; the driver agrees failures at the scheduled boundaries.
    """

    gc_policy: str  # none | freeze | freeze_periodic
    gc_refreeze_steps: int | None  # Required only for freeze_periodic.
    # Derived at build, never authored (a table carrying them is rejected
    # as unknown keys): where each value came from, 'default' | 'config
    # file' | 'environment'. run_setup.json records them, so every
    # reference run states its collector schedule and where it was
    # selected.
    gc_policy_source: str = "default"
    gc_refreeze_steps_source: str = "default"


# Null in these public controls means inherit the selected preset. Other
# nullable values retain their own model-specific meanings.
_INHERITED_CONTROLS = frozenset(
    {
        *(
            ("geometry", name)
            for name in (
                "bullet_r",
                "nose_len",
                "tip_r",
                "l_bullet",
                "nose_type",
                "impact_x0",
                "impact_y0",
            )
        ),
        *(
            ("assembly", name)
            for name in (
                "plate_seating",
                "flange_radius",
                "shaft_radius",
                "flange_thickness",
                "shaft_length",
                "nz_flange",
                "nz_shaft",
                "n_flange",
                "nz_pair_clearance",
            )
        ),
        ("materials", "plate_card"),
        ("materials", "bullet_card"),
        ("kernels", "use_cpp"),
    }
)


def _inherit_controls(raw: dict[str, dict[str, object]], explicit: set[tuple[str, str]]) -> None:
    """Release only named preset overrides before raw-type validation."""
    defaults = _defaults_table(_DEFAULTS_PATH)
    for section, name in _INHERITED_CONTROLS:
        if raw[section][name] is None:
            raw[section][name] = deepcopy(defaults[section][name])
            explicit.discard((section, name))


@dataclass(frozen=True, slots=True)
class ConfigInput:
    """Single pre-native input snapshot; no material, NumPy or FEM imports.

    Execution can configure process-wide native runtimes before loading
    them. build_config copies this snapshot before deriving the frozen
    Config, so startup and the simulation cannot accidentally read
    different user files. Standard and advanced files are each read once,
    share the schema, and must not define the same parameter. Environment
    overrides replace their raw values here; build_config subsequently
    applies forced mode values. Frozen membership sets record authored
    inputs. The raw dictionary remains mutable and must be treated as
    read-only by callers.
    """

    raw: dict
    explicit: frozenset[tuple[str, str]]
    environment: frozenset[tuple[str, str]] = frozenset()  # Subset of explicit.
    files: tuple[str, ...] = ()  # selected input paths, snapshotted before native startup

    @classmethod
    @input_errors
    def load(
        cls, user_json: Path | str | None = None, *, advanced_json: Path | str | None = None
    ) -> ConfigInput:
        if "IMPY_KN_SCALE" in os.environ:
            raise ValueError(
                "IMPY_KN_SCALE is unsupported; set contact.kn_beta for volume-based nodal contact"
            )
        if "IMPY_DISTRIBUTED" in os.environ:
            raise ValueError(
                "IMPY_DISTRIBUTED is not supported: IMPY_USE_MPI=1 partitions the mesh and contact"
            )
        if "IMPY_MPI_MIN_ITEMS" in os.environ:
            raise ValueError(
                "IMPY_MPI_MIN_ITEMS is not supported: kernel batches are always rank-local"
            )
        if "IMPY_PARTITION_WORK_FILE" in os.environ:
            raise ValueError(
                "IMPY_PARTITION_WORK_FILE is not supported: use IMPY_PARTITION=gp for "
                "mesh-only weights"
            )
        raw = deepcopy(_defaults_table(_DEFAULTS_PATH))
        files = tuple(
            os.path.abspath(os.fspath(path))
            for path in (user_json, advanced_json)
            if path is not None
        )
        if len(files) != len(set(files)):
            raise ValueError("standard and advanced configuration paths must differ")
        origins: dict[tuple[str, str], str]
        over: dict[str, dict[str, Any]]
        over, origins = {}, {}
        for path in files:
            for section, values in decode_input(load_json_table(path)).items():
                target = over.setdefault(section, {})
                for key, value in values.items():
                    identity = (section, key)
                    if identity in origins:
                        raise ValueError(
                            f"duplicate configuration parameter {section}.{key} in "
                            f"{origins[identity]!r} and {path!r}"
                        )
                    target[key] = value
                    origins[identity] = path
        raw = _merge(raw, over)
        explicit = set(origins)
        environment = set()
        validate_environment(os.environ, _ENV)
        for (sec, field), (var, parse) in _ENV.items():
            if var in os.environ:
                raw[sec][field] = parse(os.environ[var])
                explicit.add((sec, field))
                environment.add((sec, field))
        _inherit_controls(raw, explicit)
        _check_raw_types(raw)
        if "OMP_WAIT_POLICY" in os.environ and raw["parallel"]["omp_wait_policy"] not in (
            "active",
            "passive",
        ):
            raise ValueError(
                f"OMP_WAIT_POLICY must be ACTIVE or PASSIVE; got {os.environ['OMP_WAIT_POLICY']!r}"
            )
        _check_enum("parallel", "omp_wait_policy", raw["parallel"]["omp_wait_policy"])
        return cls(raw, frozenset(explicit), frozenset(environment), files)

    @property
    def parallel(self) -> ParallelConfig:
        return ParallelConfig(**self.raw["parallel"])


@dataclass(frozen=True, slots=True)
class DebugConfig:
    """Optional traces, forensics, tensor outputs, separate from cadence.

    Diagnostic observations do not feed the stress or force. Per-GP stored
    strain tensors and kink analysis add allocations/work when enabled.
    """

    fric_debug: bool  # optional per-step tangential-work observations
    debug_norms: bool  # inert in the shipped driver; retained only for direct diagnostic callers
    kink_diagnostic: bool  # elastic/plastic kink; analysis only
    store_strain_tensors: bool  # per-GP strain tensors; analysis only
    dc_debug: bool  # forensic DC lines into the monitor file
    pd_probe: bool  # per-step plastic-dissipation probe
    opposite_overlap: bool  # the unselected contact direction searches force-free
    # and reports the overlaps it saw (isolated record)
    residue_dump_step: int  # dump the per-pair contact residues of ONE step to
    # residue_dump_step<N>.txt in the cwd; -1 = never
    contact_event_trace: bool  # accepted energy-transfer boundaries in monitor comments; no VTK


# -------------------------------------------------------------------------
# Configuration section types, in raw-input validation order
# -------------------------------------------------------------------------
# Keep this order: a multiply-invalid input reports its first type error
# here.
_SECTION_CLASS = {
    "model": ModelConfig,
    "limits": LimitsConfig,
    "time": TimeConfig,
    "contact": ContactConfig,
    "distortion": DistortionConfig,
    "regularization": RegularizationConfig,
    "scenario": ScenarioConfig,
    "geometry": GeometryConfig,
    "assembly": AssemblyConfig,
    "materials": MaterialsConfig,
    "output": OutputConfig,
    "debug": DebugConfig,
    "solvers": SolversConfig,
    "kernels": KernelsConfig,
    "parallel": ParallelConfig,
    "thermal": ThermalConfig,
    "runtime": RuntimeConfig,
}


@dataclass(frozen=True, slots=True)
class Provenance:
    """Paths resolved from this file and archived, not user inputs.

    The package directory holds `materials.json`, the licence and notice
    files and the command-line driver `driver.py` (`python -m imppy`). The
    driver prepares meshes through `imppy/geometry/generate.py` and
    `imppy/geometry/mesh.py`.
    """

    script_path: str = ""  # the command-line driver, archived with the package
    src_dir: str = ""  # package root for output.archive_sources


@dataclass(frozen=True, slots=True)
class Config:
    """Resolved pre-mesh settings, material properties and mesh request.

    Frozen records prevent field assignment; nested dictionaries and arrays
    are not transitively frozen. Treat the completed configuration as
    read-only. Runtime histories and mesh-dependent operators belong to the
    solver.
    """

    model: ModelConfig
    limits: LimitsConfig
    time: TimeConfig
    contact: ContactConfig
    distortion: DistortionConfig
    regularization: RegularizationConfig
    scenario: ScenarioConfig
    geometry: GeometryConfig
    assembly: AssemblyConfig
    materials: MaterialsConfig
    properties: MaterialProperties
    projectile: ProjectileGeometry
    mesh: MeshRequest
    output: OutputConfig
    debug: DebugConfig
    solvers: SolversConfig
    kernels: KernelsConfig
    parallel: ParallelConfig
    thermal: ThermalConfig
    runtime: RuntimeConfig
    provenance: Provenance

    @property
    def contact_ceiling_factor(self) -> float:
        """Return the resolved startup factor; authored selector intact."""
        return contact_ceiling_factor(self)

    @property
    def assembled_contact_step(self) -> bool:
        """Use assembled nodal rows without the lagged pair/wave caps."""
        return uses_assembled_contact_step(self)

    @property
    def effective_force_integrator(self) -> str:
        """Resolve the force selector used by configuration admission."""
        mode = self.kernels.force_integrator
        if mode != "auto":
            return mode
        if not self.kernels.use_cpp:
            return "symbolic"
        return "native_table" if self.model.var_order == 1 else "native_point"

    @property
    def projectile_fold_rule_applicable(self) -> bool:
        """Check if plate-only geometric erosion permits the fold rule.

        Requires a deformable, non-Taylor projectile and geometric erosion
        selected for the plate only, with DC off or selected for both
        bodies. The separate bullet_fold_erosion property decides actual
        removal; otherwise the numerical fold declaration can retain such
        material.
        """
        return bool(
            self.distortion.enable_geometric_erosion
            and getattr(self.distortion, "geometric_erosion_bodies", "plate") == "plate"
            and (
                self.distortion.dc_mode == "off"
                or getattr(self.distortion, "dc_bodies", "both") == "both"
            )
            and not (self.scenario.rigid_bullet or self.scenario.taylor)
        )

    @property
    def bullet_fold_erosion(self) -> bool:
        """Return the resolved erode_folded_bullet_cells (null: automatic).

        Every consumer reads this, never the authored field (a null would
        read as off).
        """
        raw = self.distortion.erode_folded_bullet_cells
        return self.projectile_fold_rule_applicable if raw is None else bool(raw)

    @property
    def bullet_fold_erosion_authored(self) -> bool | None:
        """Return the authored erode_folded_bullet_cells, for echo only."""
        return self.distortion.erode_folded_bullet_cells

    @property
    def bullet_fold_erosion_source(self) -> str:
        """Return 'auto' for a null authored value, else 'explicit'."""
        return "auto" if self.distortion.erode_folded_bullet_cells is None else "explicit"

    @property
    def target_materials(self) -> tuple[str, ...]:
        """Return mesh regions sharing the target card and bonded body."""
        return ("plate", "flange", "shaft") if self.geometry.target == "assembly" else ("plate",)

    @property
    def body_by_material(self) -> dict[str, int]:
        """Map target regions to 0, bullet to 1; others are not bullet."""
        return {**dict.fromkeys(self.target_materials, 0), "bullet": 1}

    @property
    def impact_boundary(self) -> str:
        return "bottom_outer" if self.geometry.target == "assembly" else "bottom"

    @property
    def clamped_boundaries(self) -> str:
        if self.geometry.target == "assembly":
            return "lateral"
        # Taylor mode also fixes the anvil's struck face: a bar on a rigid
        # wall.
        return "left|right|front|back" + ("|bottom" if self.scenario.taylor else "")

    @property
    def active_cells_mutable(self) -> bool:
        """Check whether deletion or geometric erosion can change activity.

        Derived capability, not an authorable flag. False permits constant
        activity fields/weights and skips nodal projection and contact
        exclusion. True requires live masks and their existing in-place
        runtime owners.
        """
        return (
            self.limits.enable_element_deletion
            or self.distortion.delete_collapsed_elements
            or self.distortion.enable_geometric_erosion
        )


def resolved_config_dict(cfg: Config) -> dict[str, object]:
    """Return effective parameters as strict-JSON-compatible values.

    Nonfinite derived limits are explicit strings for archival/inspection;
    the solver's floating-point values are never modified.
    """

    def encode_dict(values: dict[str, object]) -> dict[str, object]:
        return {key: encode(item) for key, item in values.items()}

    def encode(value: object) -> object:
        if isinstance(value, float) and not math.isfinite(value):
            if math.isnan(value):
                return "NaN"
            return "Infinity" if value > 0.0 else "-Infinity"
        if isinstance(value, dict):
            return encode_dict(value)
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return value

    return encode_dict(asdict(cfg))


# -------------------------------------------------------------------------
# JSON layers: config_public.json defines authorable names and placement;
# config_layout.py validates and translates the authored templates.
# config_defaults.json supplies internal defaults, including fixed choices.

# Defaults contain non-derived Config fields; build_config computes fields
# such as enable_dc and flat_nose. demo/imppy/config.template.json and
# config.advanced.template.json are the annotated user-facing templates.
# They share a category order, omit empty categories, and contain disjoint
# parameter sets.

# Precedence, lowest to highest:
# imppy/config_defaults.json < union(standard JSON, advanced JSON)
# < IMPY_* env. Duplicate parameters across the pair are errors, not an
# override mechanism.

# Environment overrides precede forced mode choices, including Taylor
# friction and MPI base thread count. The make check targets check
# installation and feature activation.

_DEFAULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_defaults.json")


# Established public-release GP partition classes: raw startup counts, not
# physical weights.
PARTITION_CLASSES = ("projectile", "contact_faces", "impact_zone")


def partition_class_names(value: str) -> tuple:
    """Validate partition-class names; empty balances GP counts only."""
    names = tuple(name.strip() for name in str(value).split(",") if name.strip())
    if any(name not in PARTITION_CLASSES for name in names) or len(set(names)) != len(names):
        raise ValueError(
            "parallel.partition_classes must name distinct classes among " + repr(PARTITION_CLASSES)
        )
    return names


def _finite(
    where: str,
    name: str,
    value: float,
    *,
    positive: bool = False,
    nonnegative: bool = False,
    upper: float | None = None,
) -> None:
    field = f"{where}.{name}"
    body, _, group = where.partition(".")
    if where.startswith("card "):
        field = f"{where}: {name}"
    elif body in ("plate", "bullet"):
        field = f"{body} material card: {group + '.' if group else ''}{name}"
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if positive and not value > 0.0:
        raise ValueError(f"{field} must be > 0, got {value!r}")
    if nonnegative and value < 0.0:
        raise ValueError(f"{field} must be >= 0, got {value!r}")
    if upper is not None and value > upper:
        raise ValueError(f"{field} must be <= {upper}, got {value!r}")


def _card_fields(value: dict[str, float | str], allowed: set[str], where: str) -> None:
    """Reject card typos that would silently erase constitutive fields."""
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected a mapping")
    unknown = [
        key
        for key in value
        if not isinstance(key, str) or (not key.startswith("_") and key not in allowed)
    ]
    if unknown:
        raise ValueError(f"{where}: unknown field(s) {unknown!r}")


def _card_number(where: str, name: str, value: float, *, finite: bool = True) -> float:
    """Convert a card scalar, not treating booleans as physical constants.

    Numeric strings retain their existing interpretation. Conversion errors
    name the card field, including integers outside the floating-point
    range. Optional heat capacity is checked for finiteness when thermal is
    enabled.
    """
    if isinstance(value, bool):
        raise ValueError(f"{where}: {name} must be numeric, got {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{where}: {name} must be numeric and representable, got {value!r}"
        ) from exc
    if finite:
        _finite(where, name, result)
    return result


def _wave_speed(modulus: float, density: float, where: str, name: str) -> float:
    """Return sqrt(modulus/density) without losing its range."""
    _finite(where, f"{name} modulus", modulus, positive=True)
    ratio = modulus / density
    if math.isfinite(ratio) and ratio >= sys.float_info.min:
        return math.sqrt(ratio)
    # Dividing first can overflow, underflow or round a subnormal quotient
    # coarsely even when its square root is representable. Scale the
    # original factors instead; the argument of sqrt remains between one
    # half and four.
    numerator, ne = math.frexp(modulus)
    denominator, de = math.frexp(density)
    exponent, odd = divmod(ne - de, 2)
    root = math.sqrt(math.ldexp(numerator / denominator, odd))
    try:
        speed = math.ldexp(root, exponent)
    except OverflowError:
        speed = math.inf
    _finite(where, name, speed, positive=True)
    return speed


def _card_strength(strength_card: dict, where: str) -> dict:
    """Validate the strength law and return its BodyProperties fields."""
    _card_fields(
        strength_card,
        {"A", "B", "n", "C", "m", "epsdot0", "rate_law", "rate_law_source"},
        where + ".jc_strength",
    )
    if strength_card.get("rate_law") != "johnson-cook-1983-clamped":
        raise ValueError(
            f"{where}: jc_strength.rate_law must explicitly be johnson-cook-1983-clamped; "
            "other strength rate laws are unsupported, never inferred from jc_damage"
        )
    if "rate_law_source" in strength_card and not (
        isinstance(strength_card["rate_law_source"], str)
        and strength_card["rate_law_source"].strip()
    ):
        raise ValueError(f"{where}: jc_strength.rate_law_source must be a non-empty citation")
    strength = {}
    for parameter_name, bound_kind in (
        ("A", "nonnegative"),
        ("B", "nonnegative"),
        ("n", "positive"),
        ("C", "nonnegative"),
        ("m", "nonnegative"),
        ("epsdot0", "positive"),
    ):
        if parameter_name not in strength_card:
            raise ValueError(f"{where}: jc_strength missing {parameter_name!r}")
        strength[parameter_name] = _card_number(
            where, f"jc_strength.{parameter_name}", strength_card[parameter_name]
        )
        _finite(
            where, f"jc_strength.{parameter_name}", strength[parameter_name], **{bound_kind: True}
        )
    return dict(
        jc_A=strength["A"],
        jc_B=strength["B"],
        jc_n=strength["n"],
        jc_C=strength["C"],
        jc_m=strength["m"],
        jc_epsdot0=strength["epsdot0"],
    )


def _card_thermal(thermal_card: dict, where: str) -> dict:
    """Validate thermal data; keep optional Cp/alpha for later checks."""
    _card_fields(
        thermal_card,
        {"Tmelt", "Troom", "Cp", "alpha", "alpha_source", "alpha_status"},
        where + ".thermal",
    )
    alpha = (
        float("nan")
        if thermal_card.get("alpha") is None
        else _card_number(where, "thermal.alpha", thermal_card["alpha"])
    )
    if thermal_card.get("alpha") is not None:
        _finite(where, "thermal.alpha", alpha, nonnegative=True)
        if (
            not isinstance(thermal_card.get("alpha_source"), str)
            or not thermal_card["alpha_source"].strip()
        ):
            raise ValueError(f"{where}: thermal.alpha requires a non-empty alpha_source")
        if thermal_card.get("alpha_status") not in ("declared-proxy", "cited-calibration"):
            raise ValueError(
                f"{where}: thermal.alpha_status must be declared-proxy or cited-calibration"
            )
    melting_temperature, reference_temperature = (
        _card_number(where, f"thermal.{k}", thermal_card.get(k, float("nan")))
        for k in ("Tmelt", "Troom")
    )
    if not (
        math.isfinite(melting_temperature)
        and math.isfinite(reference_temperature)
        and melting_temperature > reference_temperature
    ):
        raise ValueError(
            f"{where}: thermal requires finite Tmelt > Troom, "
            f"got Tmelt={melting_temperature!r} Troom={reference_temperature!r}"
        )
    c_heat = (
        float("nan")
        if thermal_card.get("Cp") is None
        else _card_number(where, "thermal.Cp", thermal_card["Cp"], finite=False)
    )
    return dict(
        t_room=reference_temperature, t_melt=melting_temperature, c_heat=c_heat, alpha_th=alpha
    )


def _card_fracture(card: dict, where: str) -> dict:
    """Resolve initiation, evolution, explicit no-fracture declarations."""
    from imppy.constitutive.damage import CONVENTIONS, RATE_LAWS, normalize_d3

    damage_card = card.get("jc_damage") or None
    no_fracture_declaration = card.get("no_fracture_model")
    evolution_card = card.get("damage_evolution") or None
    if damage_card is not None:
        _card_fields(
            damage_card,
            {"D1", "D2", "D3", "D4", "D5", "epsdot0", "convention", "rate_law", "source", "domain"},
            where + ".jc_damage",
        )
    if evolution_card is not None:
        _card_fields(
            evolution_card,
            {"law", "G_f", "source", "status", "applicability"},
            where + ".damage_evolution",
        )
        if "applicability" in evolution_card and not (
            isinstance(evolution_card["applicability"], str)
            and evolution_card["applicability"].strip()
        ):
            raise ValueError(f"{where}: damage_evolution.applicability must be non-empty prose")
    if no_fracture_declaration is not None and not (
        isinstance(no_fracture_declaration, str) and no_fracture_declaration.strip()
    ):
        raise ValueError(
            f"{where}: no_fracture_model must be a non-empty declaration, got "
            f"{no_fracture_declaration!r}"
        )
    convention, rate_law, damage_reference_strain_rate, damage_source, damage_domain = (
        "",
        "",
        float("nan"),
        "",
        "",
    )
    evolution_law, g_f, fracture_energy_source, fracture_energy_status = "", float("nan"), "", ""
    if damage_card is None:
        if no_fracture_declaration is None:
            raise ValueError(
                f"{where}: a card without jc_damage must declare no_fracture_model "
                "explicitly; omission is not a declaration"
            )
        if evolution_card is not None:
            raise ValueError(f"{where}: damage_evolution without jc_damage")
        # Inert constants for bodies without a damage-initiation model.
        damage_constants = {"D1": 1.0e9, "D2": 0.0, "D3": 0.0, "D4": 0.0, "D5": 0.0}
        fracture = "declared-none"
    else:
        if no_fracture_declaration is not None:
            raise ValueError(f"{where}: jc_damage and no_fracture_model contradict each other")
        for k in (
            "D1",
            "D2",
            "D3",
            "D4",
            "D5",
            "epsdot0",
            "convention",
            "rate_law",
            "source",
            "domain",
        ):
            if k not in damage_card:
                raise ValueError(f"{where}: jc_damage missing {k!r}")
        damage_constants = {
            k: _card_number(where, f"jc_damage.{k}", damage_card[k])
            for k in ("D1", "D2", "D3", "D4", "D5")
        }
        damage_reference_strain_rate = _card_number(
            where, "jc_damage.epsdot0", damage_card["epsdot0"]
        )
        _finite(where, "jc_damage.epsdot0", damage_reference_strain_rate, positive=True)
        convention = damage_card["convention"]
        if convention not in CONVENTIONS:
            raise ValueError(
                f"{where}: jc_damage.convention must be one of {CONVENTIONS}, "
                f"got {convention!r}; it is never inferred from the sign of D3"
            )
        rate_law = damage_card["rate_law"]
        if rate_law not in RATE_LAWS:
            raise ValueError(
                f"{where}: jc_damage.rate_law must be one of {RATE_LAWS}, got {rate_law!r}: "
                "D4 is never separated from the law it was identified with"
            )
        for k in ("source", "domain"):
            if not (isinstance(damage_card[k], str) and damage_card[k].strip()):
                raise ValueError(f"{where}: jc_damage.{k} must be a non-empty string")
        damage_constants["D3"] = normalize_d3(damage_constants["D3"], convention)
        damage_source, damage_domain = damage_card["source"], damage_card["domain"]
        if evolution_card is None:
            fracture = "incomplete"
        else:
            for k in ("law", "G_f", "source", "status"):
                if k not in evolution_card:
                    raise ValueError(f"{where}: damage_evolution missing {k!r}")
            fracture_energy_status = evolution_card["status"]
            if fracture_energy_status not in ("cited-calibration", "derived-proxy"):
                raise ValueError(
                    f"{where}: damage_evolution.status must be 'cited-calibration' or "
                    "'derived-proxy', "
                    f"got {fracture_energy_status!r}"
                )
            evolution_law = evolution_card["law"]
            if evolution_law != "exponential-energy":
                raise ValueError(
                    f"{where}: damage_evolution.law must be 'exponential-energy', got "
                    f"{evolution_law!r}"
                )
            g_f = _card_number(where, "damage_evolution.G_f", evolution_card["G_f"])
            _finite(where, "damage_evolution.G_f", g_f, positive=True)
            fracture_energy_source = evolution_card["source"]
            if not (isinstance(fracture_energy_source, str) and fracture_energy_source.strip()):
                raise ValueError(f"{where}: damage_evolution.source must be a non-empty citation")
            fracture = "complete"
    return dict(
        jc_damage_null=not bool(card.get("jc_damage")),
        jc_D1=float(damage_constants["D1"]),
        jc_D2=float(damage_constants["D2"]),
        jc_D3=float(damage_constants["D3"]),
        jc_D4=float(damage_constants["D4"]),
        jc_D5=float(damage_constants["D5"]),
        jc_damage_convention=convention,
        jc_damage_rate_law=rate_law,
        jc_damage_epsdot0=damage_reference_strain_rate,
        jc_damage_source=damage_source,
        jc_damage_domain=damage_domain,
        damage_law=evolution_law,
        g_f=g_f,
        g_f_source=fracture_energy_source,
        g_f_status=fracture_energy_status,
        fracture=fracture,
        no_fracture_model=(no_fracture_declaration or ""),
    )


def _body_properties(
    card_name: str, card: dict, *, eqp_hardening_cap: float | None, rho_scale: float = 1.0
) -> BodyProperties:
    """Validate a material card and derive its solver properties.

    Density scaling is applied once, before elastic wave speeds, so mass,
    timestep, damping and analytic projectile quantities use the same
    density. A scale of one leaves the card density unchanged.
    """
    from imppy.constitutive.johnson_cook import eqp_calib_of, eqp_cap_of

    where = f"card {card_name!r}"
    _card_fields(
        card,
        {
            "source",
            "notes",
            "E",
            "nu",
            "rho",
            "jc_strength",
            "jc_damage",
            "damage_evolution",
            "no_fracture_model",
            "thermal",
            "eqp_hardening_cap",
            "eqp_calibration_max",
            "eqp_calibration_source",
        },
        where,
    )
    for k in ("E", "nu", "rho", "jc_strength", "thermal"):
        if k not in card:
            raise ValueError(f"{where}: missing required field {k!r}")
    if not isinstance(card.get("source"), str) or not card["source"].strip():
        raise ValueError(f"{where}: source must be a non-empty material citation")
    E, nu, rho = (_card_number(where, k, card[k]) for k in ("E", "nu", "rho"))
    _finite(where, "E", E, positive=True)
    _finite(where, "rho", rho, positive=True)
    if rho_scale != 1.0:
        _finite(where, "rho_scale", float(rho_scale), positive=True)
        rho = rho * float(rho_scale)
        _finite(where, "scaled rho", rho, positive=True)
    if not math.isfinite(nu) or not -1.0 < nu < 0.5:
        raise ValueError(f"{where}: nu must lie in (-1, 0.5), got {nu!r}")

    strength = _card_strength(card["jc_strength"], where)
    thermal = _card_thermal(card["thermal"], where)
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    longitudinal = lam + 2.0 * mu
    if nu < 0.0 and not math.isfinite(longitudinal):
        # Add lam first so overflowing 2*mu cannot hide a representable
        # sum.
        longitudinal = (lam + mu) + mu
    c_p = _wave_speed(longitudinal, rho, where, "c_p")
    c_s = _wave_speed(mu, rho, where, "c_s")
    # Avoid cancellation for auxetic cards; retain nonnegative-nu
    # arithmetic.
    kappa = E / (3.0 * (1.0 - 2.0 * nu)) if nu < 0.0 else lam + (2.0 / 3.0) * mu
    _finite(where, "kappa", kappa, positive=True)
    fracture = _card_fracture(card, where)
    # A null default leaves hardening uncapped; both kernel implementations
    # use min(ep, cap).
    for key in ("eqp_hardening_cap", "eqp_calibration_max"):
        value = card.get(key)
        if value is not None and not (key == "eqp_calibration_max" and value == "unknown"):
            _card_number(where, key, value)
    cap, cap_src = eqp_cap_of(card, math.inf if eqp_hardening_cap is None else eqp_hardening_cap)
    calib, calib_src = eqp_calib_of(card, cap, cap_src)

    return BodyProperties(
        card=card_name,
        data=card,
        E=E,
        nu=nu,
        rho=rho,
        lam=lam,
        mu=mu,
        kappa=kappa,
        c_p=c_p,
        c_s=c_s,
        c_wave=max(c_p, c_s),
        **thermal,
        **strength,
        **fracture,
        eqp_cap=cap,
        eqp_cap_src=cap_src,
        eqp_calib=calib,
        eqp_calib_src=calib_src,
    )


def _projectile_geometry(geometry: GeometryConfig, rho_bullet: float) -> ProjectileGeometry:
    """Analytic per-instance volume/mass of the authored nose and cylinder.

    The cap height is the mesher's exact hemispherical truncation. Preserve
    ordinary subtraction, using the remaining-height polynomial near the
    equator where subtracting almost equal cap/hemisphere volumes loses
    digits.
    """
    v_cyl = math.pi * geometry.bullet_r**2 * geometry.l_bullet
    if geometry.flat_nose:
        v_nose = 0.0
        mass = rho_bullet * v_cyl
    elif geometry.nose_type == "cone":
        R, rt, Ln = geometry.bullet_r, geometry.tip_r, geometry.nose_len
        v_nose = (math.pi / 3.0) * Ln * (R**2 + R * rt + rt**2)
        mass = rho_bullet * (v_nose + v_cyl)
    else:
        # Truncated hemisphere: subtract the spherical cap of height
        # tip_truncation.
        hcap = geometry.tip_truncation
        if not 0.0 <= hcap < geometry.bullet_r:
            raise ValueError(
                "geometry.tip_truncation must satisfy 0 <= tip_truncation < bullet_r for "
                "a hemispherical nose"
            )
        if hcap > 0.5 * geometry.bullet_r:
            height = geometry.bullet_r - hcap
            v_nose = math.pi * height * (geometry.bullet_r**2 - height**2 / 3.0)
        else:
            v_hemi = (2.0 / 3.0) * math.pi * geometry.bullet_r**3
            v_nose = v_hemi
            if hcap > 0.0:
                v_nose -= math.pi * hcap * hcap * (geometry.bullet_r - hcap / 3.0)
        mass = rho_bullet * (v_nose + v_cyl)
    return ProjectileGeometry(
        v_nose=v_nose,
        v_cylinder=v_cyl,
        v_total=v_nose + v_cyl,
        mass_analytic=mass,
        count=len(geometry.bullets_zones),
    )


def strip_jsonc(text: str) -> str:
    """Replace JSONC comments with whitespace, respecting string literals.

    A naive regex corrupts any string containing '//' -- a path, a URL, a
    reference. Retaining comment widths and newlines also keeps JSON tokens
    separate and preserves the original locations in syntax diagnostics.
    """
    out, i, n = [], 0, len(text)
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] not in "\r\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            if end < 0:
                raise json.JSONDecodeError("Unterminated block comment", text, i)
            end += 2
            out.extend(char if char in "\r\n" else " " for char in text[i:end])
            i = end
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _unique_json_object(pairs: list[tuple[str, Any]], *, path: str) -> dict:
    """Reject repeated names before decoding can discard a declaration."""
    table = {}
    for key, value in pairs:
        if key in table:
            raise ValueError(f"{path} has duplicate JSON object key {key!r}")
        table[key] = value
    return table


def load_json_table(path: str) -> dict:
    """Read JSON/JSONC sections, naming the file on load errors."""
    try:
        with open(path) as f:
            text = f.read()
    except OSError as exc:
        raise ValueError(
            f"cannot read the configuration file {path!r}: {exc.strerror}. "
            "Pass standard and advanced JSON tables with --config and --advanced-config; "
            "see demo/imppy/config.template.json and config.advanced.template.json."
        ) from None
    try:
        table = json.loads(
            strip_jsonc(text), object_pairs_hook=lambda pairs: _unique_json_object(pairs, path=path)
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path} is not valid JSON: {exc.msg} at line "
            f"{exc.lineno}, column {exc.colno}. Comments are "
            "allowed (// and /* */); trailing commas are not."
        ) from None
    if not isinstance(table, dict):
        raise ValueError(
            f"{path} must hold a JSON OBJECT of sections, got "
            f"{type(table).__name__}. See demo/imppy/config.template.json."
        )
    return table


def _merge(base: dict, over: dict) -> dict:
    """Merge resolved internal sections; reject unknown sections and keys.

    Public names and comment keys are handled by decode_input before this
    boundary; retain defensive checks for malformed internal input.
    """
    out = {s: dict(v) for s, v in base.items()}
    for sec, vals in over.items():
        if sec.startswith("_"):
            continue
        if sec not in out:
            raise KeyError(f"unknown configuration section {sec!r}; expected one of {sorted(out)}")
        if not isinstance(vals, dict):
            raise TypeError(f"section {sec!r} must be an object")
        for k, v in vals.items():
            if k.startswith("_"):
                continue
            if k not in out[sec]:
                raise KeyError(f"unknown parameter {sec}.{k!r}; expected one of {sorted(out[sec])}")
            out[sec][k] = v
    return out


_RAW_SECTIONS = tuple(_SECTION_CLASS)


# These shipped tables/type definitions are stable within one process. Each
# input gets a deep copy; user files and environment are still read per
# load.
@lru_cache(maxsize=1)
def _defaults_table(path: str) -> dict[str, dict[str, object]]:
    return load_json_table(path)


@lru_cache(maxsize=1)
def _raw_schema(path: str) -> dict[str, tuple[dict[Any, Any], frozenset[Any]]]:
    table = _defaults_table(path)
    return {
        sec: (
            typing.get_type_hints(_SECTION_CLASS[sec]),
            frozenset(k for k, v in table.get(sec, {}).items() if v is None)
            | (frozenset({"contact_cfl"}) if sec == "time" else frozenset()),
        )
        for sec in _RAW_SECTIONS
    }


_ENUM_CHOICES = {
    ("thermal", "melt_policy"): ("abort", "damage"),
    ("parallel", "contact_core_lending"): ("off", "lend"),
    ("parallel", "constitutive_core_lending"): ("off", "lend"),
    ("parallel", "omp_wait_policy"): ("auto", "active", "passive", "inherit"),
    ("parallel", "partition"): ("dolfinx", "gp"),
    ("parallel", "partition_edges"): ("unit", "shared_vertices"),
    ("kernels", "force_integrator"): (
        "auto",
        "symbolic",
        "native_vector",
        "native_point",
        "native_table",
    ),
    ("regularization", "hourglass_control"): ("off", "viscous", "physical", "material"),
    ("kernels", "mass_assembly"): ("auto", "matrix", "direct"),
    ("limits", "orphan_node_policy"): ("retain", "freeze"),
    ("model", "stress_rate"): ("gn", "jaumann"),
    ("contact", "cap_mode"): ("off",),
    ("contact", "role"): ("auto", "bullet_slave", "plate_slave", "both"),
    ("contact", "forward_slave_zone"): (
        "all",
        "tip",
    ),  # only 'all' is supported; 'tip' refuses in _validate
    ("contact", "kn_mode"): ("nodal",),
    ("geometry", "target"): ("plate", "assembly"),
    ("distortion", "dc_bodies"): ("both", "plate", "bullet"),
    ("distortion", "geometric_erosion_bodies"): ("plate", "bullet", "both"),
    ("distortion", "collapse_deletion_bodies"): ("both", "plate", "bullet"),
    ("geometry", "nose_type"): ("cone", "hemi"),
    ("runtime", "gc_policy"): (
        "none",
        "freeze",
        "freeze_periodic",
    ),  # imppy/regncontrol/gc_policy.py POLICIES
}


def _check_enum(section: str, name: str, value: object) -> None:
    choices = _ENUM_CHOICES[section, name]
    if value not in choices:
        raise ValueError(f"{section}.{name}={value!r} is invalid; choose one of {choices}")


def _check_raw_types(raw: dict) -> None:
    """Validate merged raw types before any derivation can consume them.

    Nullability comes from config_defaults.json and the explicit optional
    contact ceiling, whose shipped default is null. Booleans are not
    accepted as numeric values; finite scalars are required.
    """
    schema = _raw_schema(_DEFAULTS_PATH)
    for sec in _RAW_SECTIONS:
        hints, nullable = schema[sec]
        for k, v in raw.get(sec, {}).items():
            if k.startswith("_"):
                continue
            want = hints.get(k)
            # Optional scalar annotations retain the scalar's strict input
            # rules. In particular, bool is not a numeric error budget.
            arms = typing.get_args(want)
            if typing.get_origin(want) in (typing.Union, UnionType) and type(None) in arms:
                scalar = tuple(arm for arm in arms if arm is not type(None))
                if len(scalar) == 1 and scalar[0] in (int, float, str, bool, tuple):
                    want = scalar[0]
            if want not in (int, float, str, bool, tuple):
                continue
            if v is None:
                if k in nullable:
                    continue
                raise ValueError(f"{sec}.{k} must be {want.__name__}, got null")
            if want in (int, float) and isinstance(v, bool):
                raise ValueError(f"{sec}.{k} must be {want.__name__}, got the boolean {v!r}")
            if want is int:
                ok = isinstance(v, int) and not isinstance(v, bool)
            elif want is float:
                ok = isinstance(v, (int, float)) and not isinstance(v, bool)
            elif want is tuple:
                ok = isinstance(v, (tuple, list))
            else:
                ok = isinstance(v, want)
            if not ok:
                raise ValueError(f"{sec}.{k} must be {want.__name__}, got {type(v).__name__} {v!r}")
            if want in (int, float):
                try:
                    finite = math.isfinite(v)
                except OverflowError:
                    finite = False
                if not finite:
                    raise ValueError(f"{sec}.{k} must be finite, got {v!r}")


def passive_contact(contact: ContactConfig) -> bool:
    """Check whether this section selects the passive nodal episode law."""
    return bool(
        contact is not None
        and getattr(contact, "kn_mode", None) == "nodal"
        and getattr(contact, "overlap_offset", False)
    )


def _capture_pairs(value: list[Any]) -> tuple[tuple[int, int], ...]:
    """Normalize output.capture to unique integer (step, node) pairs.

    Accept None or a list/tuple, with step >= 1 and node >= 0 for each
    pair. The public input name is debug.capture; None yields an empty
    tuple here.
    """
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):  # 0 / False / {} are not an empty list
        raise ValueError(
            "output.capture must be a list of [step, node] pairs, got "
            f"{type(value).__name__} {value!r}"
        )
    pairs = []
    for pair in value:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in pair)
        ):
            raise ValueError(
                f"output.capture entries must be [step, node] integer pairs, got {pair!r}"
            )
        step, node = int(pair[0]), int(pair[1])
        if step < 1 or node < 0:
            raise ValueError(f"output.capture needs step >= 1 and node >= 0, got {pair!r}")
        pairs.append((step, node))
    if len(set(pairs)) != len(pairs):
        raise ValueError("output.capture lists a (step, node) pair twice")
    return tuple(pairs)


def _validate(cfg: Config, *, fem_backend: str = "dolfiny") -> None:
    """Check resolved domains and compatibility in first-error order.

    Called by build_config after derivation; direct Config construction
    does not call it automatically. Each stage raises on its first invalid
    value. Keep the stage order so a multiply-invalid input retains its
    first error.
    """
    if fem_backend != "dolfiny":
        raise ValueError("this installation requires the FEniCSx backend")
    if cfg.contact.kn_mode != "nodal":
        raise ValueError(
            "the public simulation requires volume-based nodal contact; "
            "see docs/imppy/configuration_index.md"
        )
    if not cfg.contact.expose_interior:
        # Contact must include newly exposed faces of the current boundary.
        raise ValueError(
            "contact.expose_interior=false is refused: impenetrability must hold on the "
            "current boundary, "
            "including newly exposed crater faces"
        )
    if not cfg.contact.overlap_offset or cfg.contact.taumax:
        # Serial and native MPI share the admitted single-pass law. The
        # proxy tributary measure still cannot define a physical traction
        # cap.
        raise ValueError(
            "nodal contact needs contact.overlap_offset=true and "
            "contact.taumax=false (a traction cap needs a contact area, "
            "which the nodal penalty does not define)"
        )
    for section, name in _ENUM_CHOICES:
        _check_enum(section, name, getattr(getattr(cfg, section), name))
    runtime = cfg.runtime
    if runtime.gc_policy == "freeze_periodic":
        if runtime.gc_refreeze_steps is None or runtime.gc_refreeze_steps < 1:
            raise ValueError(
                "runtime.gc_policy='freeze_periodic' needs runtime.gc_refreeze_steps >= "
                "1: the steps between "
                "lockstep re-freezes, derived from the measured frozen-garbage rate "
                "against a memory budget "
                "per rank; it has no default"
            )
    elif runtime.gc_refreeze_steps is not None:
        raise ValueError(
            f"runtime.gc_refreeze_steps applies only to runtime.gc_policy='freeze_periodic', not "
            f"{runtime.gc_policy!r}"
        )
    thermal = cfg.thermal
    if thermal.dilatation:
        if not thermal.enable:
            raise ValueError("thermal.dilatation=true requires thermal.enable=true")
        for name, body in (("plate", cfg.properties.plate), ("bullet", cfg.properties.bullet)):
            _finite(name, "thermal.alpha", body.alpha_th, nonnegative=True)
    for name in ("beta", "damage_heat_fraction"):
        _finite("thermal", name, getattr(thermal, name), nonnegative=True, upper=1.0)
    _finite("thermal", "theta_max", thermal.theta_max, positive=True, upper=1.0)
    if thermal.theta_max == 1.0:
        raise ValueError("thermal.theta_max must be strictly below 1")
    if thermal.enable:
        for name, body in (("plate", cfg.properties.plate), ("bullet", cfg.properties.bullet)):
            _finite(name, "thermal.Troom", body.t_room, positive=True)
            _finite(name, "thermal.Cp", body.c_heat, positive=True)
        if thermal.melt_policy == "damage" and not cfg.limits.enable_damage:
            raise ValueError("thermal.melt_policy=damage requires limits.enable_damage=true")

    _validate_partitioning(cfg)
    _validate_execution(cfg)
    _validate_distortion_and_integration(cfg)
    _validate_damage_and_material_limits(cfg)
    _validate_constraint_solver(cfg)
    _validate_geometry_and_scenario(cfg)
    _validate_output_and_scalar_bounds(cfg)


def _validate_partitioning(cfg: Config) -> None:
    """Check partition weights, focus regions and graph-cost classes."""
    if cfg.parallel.partition == "gp" and not cfg.parallel.use_mpi:
        raise ValueError("parallel.partition=gp requires parallel.use_mpi=true")
    if cfg.parallel.partition == "dolfinx" and cfg.parallel.partition_edges != "unit":
        raise ValueError("parallel.partition_edges requires parallel.partition=gp")
    _finite(
        "parallel", "partition_focus_radius", cfg.parallel.partition_focus_radius, nonnegative=True
    )
    _finite(
        "parallel", "partition_focus_weight", cfg.parallel.partition_focus_weight, positive=True
    )
    _finite(
        "parallel", "partition_bullet_weight", cfg.parallel.partition_bullet_weight, positive=True
    )
    _finite(
        "parallel", "partition_bullet_front", cfg.parallel.partition_bullet_front, nonnegative=True
    )
    if cfg.parallel.partition_bullet_front > 0.0 and cfg.parallel.partition_bullet_weight <= 1.0:
        raise ValueError(
            "parallel.partition_bullet_front needs parallel.partition_bullet_weight > 1"
        )
    if cfg.parallel.partition_focus_weight < 1.0 or cfg.parallel.partition_bullet_weight < 1.0:
        raise ValueError(
            "parallel.partition_focus_weight and partition_bullet_weight are cost factors >= 1"
        )
    if (
        cfg.parallel.partition_focus_weight > 1.0 or cfg.parallel.partition_bullet_weight > 1.0
    ) and cfg.parallel.partition != "gp":
        raise ValueError(
            "parallel.partition_focus_weight / partition_bullet_weight act on the gp "
            "partition: set parallel.partition=gp"
        )
    if cfg.parallel.partition_focus_weight > 1.0 and cfg.parallel.partition_focus_radius <= 0.0:
        raise ValueError(
            "parallel.partition_focus_weight needs parallel.partition_focus_radius > 0"
        )
    classes = partition_class_names(cfg.parallel.partition_classes)
    if classes and cfg.parallel.partition != "gp":
        raise ValueError("parallel.partition_classes requires parallel.partition=gp")
    if classes and (
        cfg.parallel.partition_focus_weight > 1.0 or cfg.parallel.partition_bullet_weight > 1.0
    ):
        raise ValueError(
            "parallel.partition_classes replaces cost factors: set focus and bullet weights to one"
        )


def _validate_execution(cfg: Config) -> None:
    """Check contact ownership, native availability, threads, lending."""
    if str(cfg.contact.forward_slave_zone).strip().lower() == "tip":
        # Direct Config construction can bypass input parsing; validate the
        # resolved value defensively. Authored files reject this internal
        # key.
        raise ValueError(
            "contact.forward_slave_zone='tip' is unsupported: tip-rim nodes retain flank "
            "shares while "
            "the reverse pass pairs plate nodes onto tip faces, so the tip patch is counted twice. "
            "Use forward_slave_zone='all'."
        )
    if cfg.output.capture and cfg.parallel.use_mpi:
        # (capture) the dumps read the serial runtime's whole state and
        # topology
        raise ValueError(
            "output.capture is serial-only (parallel.use_mpi=false): the capture dumps the serial "
            "runtime's whole contact state and topology"
        )
    if cfg.output.capture and not cfg.output.contact_diagnostics:
        raise ValueError(
            "debug.capture requires debug.contact_diagnostics=true: the dumps sit beside "
            "the contact record and are "
            "named by its consumption ordinal"
        )
    if cfg.contact.role == "both":
        raise ValueError(
            "nodal contact requires one owning direction per run; "
            "contact.role='both' is unsupported: use bullet_slave or plate_slave"
        )
    if cfg.parallel.use_mpi and cfg.scenario.rigid_bullet:
        raise ValueError("scenario.rigid_bullet is serial-only; set parallel.use_mpi=false")
    if cfg.parallel.use_mpi and not cfg.kernels.use_cpp:
        raise ValueError(
            "parallel.use_mpi requires kernels.use_cpp=true; "
            "use build_config() to resolve the MPI backend policy"
        )
    if cfg.parallel.use_mpi and (cfg.parallel.threads_per_rank != 1 or cfg.output.threads != 1):
        raise ValueError(
            "parallel.use_mpi requires parallel.threads_per_rank=1 and output.threads=1; "
            "use build_config() to resolve the MPI thread policy"
        )
    if (
        cfg.kernels.force_integrator in ("native_vector", "native_point", "native_table")
        and not cfg.kernels.use_cpp
    ):
        raise ValueError(
            f"kernels.force_integrator={cfg.kernels.force_integrator} requires kernels.use_cpp=true"
        )
    if cfg.kernels.force_integrator == "native_table" and cfg.model.var_order != 1:
        raise ValueError("native_table requires model.var_order=1")
    if cfg.model.var_order != 1:
        raise ValueError(
            "model.var_order must be 1: the simulation driver requires vertex-only "
            "mass, kinematics and contact layouts; higher-order standalone operators "
            "do not provide a higher-order simulation pipeline"
        )
    if cfg.kernels.mass_assembly == "direct" and not cfg.kernels.use_cpp:
        raise ValueError("kernels.mass_assembly=direct requires kernels.use_cpp=true")
    if not 0 <= cfg.output.vtkhdf_gzip <= 9:
        raise ValueError(f"output.vtkhdf_gzip must be 0..9, got {cfg.output.vtkhdf_gzip}")
    if cfg.output.event_timers < 0:
        raise ValueError(
            f"output.event_timers is an event capacity (0 = off), got {cfg.output.event_timers}"
        )
    if cfg.kernels.use_cpp:
        # Presence of a built extension, by module spec: the kernel modules
        # are not imported here (configuration stays below every physics
        # domain).
        import importlib.util

        python_advice = (
            "To use Python, disable MPI (parallel.use_mpi=false / IMPY_USE_MPI=0) "
            "and set kernels.use_cpp=false (IMPY_USE_CPP=0)."
            if cfg.parallel.use_mpi
            else "For serial Python, set kernels.use_cpp=false (IMPY_USE_CPP=0)."
        )
        if importlib.util.find_spec("imppy.contact.cpp._contact_cpp") is None:
            raise ValueError(
                "kernels.use_cpp is true but the extension "
                "imppy/contact/cpp/_contact_cpp*.so is not built. Build it with "
                "make native. " + python_advice + " "
                "This REFUSES rather than falling back, because the "
                "flag promises which implementation ran."
            )
        if importlib.util.find_spec("imppy.constitutive.cpp._constitutive_cpp") is None:
            raise ValueError(
                "kernels.use_cpp is true but the extension "
                "imppy/constitutive/cpp/_constitutive_cpp*.so is not built. Build it with "
                "make native. " + python_advice + " "
                "one toggle selects all kernel families."
            )
        if importlib.util.find_spec("imppy.regncontrol.cpp._regncontrol_cpp") is None:
            raise ValueError(
                "kernels.use_cpp requires imppy/regncontrol/cpp: build with "
                "make native. " + python_advice
            )
    if cfg.parallel.contact_query_batch < 1:
        raise ValueError("parallel.contact_query_batch must be >= 1")
    if cfg.parallel.mpi_contact_mode != "distributed":
        raise ValueError("parallel.mpi_contact_mode must be 'distributed'")
    if cfg.parallel.contact_peer_window < 1:
        raise ValueError("parallel.contact_peer_window must be >= 1")
    if (
        type(cfg.parallel.contact_balance_interval) is not int
        or cfg.parallel.contact_balance_interval < 0
    ):
        raise ValueError("parallel.contact_balance_interval must be a non-negative integer")
    if (
        type(cfg.parallel.contact_reply_threads) is not int
        or cfg.parallel.contact_reply_threads < 1
    ):
        raise ValueError("parallel.contact_reply_threads must be a positive integer")
    if type(cfg.parallel.contact_lend_bytes) is not int or cfg.parallel.contact_lend_bytes < 0:
        raise ValueError("parallel.contact_lend_bytes must be a non-negative integer")
    if cfg.parallel.contact_core_lending == "lend":
        # the fixed team is contact_reply_threads; the lending byte
        # threshold is an authored input, never a silent default
        team_capacity = 256
        if not 2 <= cfg.parallel.contact_reply_threads <= team_capacity:
            raise ValueError(
                'parallel.contact_core_lending = "lend" needs parallel.contact_reply_threads '
                f"between 2 and {team_capacity}"
            )
        if cfg.parallel.contact_lend_bytes < 1:
            raise ValueError(
                'parallel.contact_core_lending = "lend" needs parallel.contact_lend_bytes >= 1 '
                "(minimum received request bytes for lending; compare matched loop "
                "timings; see docs/imppy/configuration_reference.md, parallel)"
            )
    if cfg.parallel.constitutive_core_lending == "lend":
        # the constitutive window lives in the contact lending window (its
        # second line array) and its team is the contact team (one libgomp
        # pool: set_threads in {1, T}); MPI only (the window is the
        # completion SUM's)
        if cfg.parallel.contact_core_lending != "lend":
            raise ValueError(
                'parallel.constitutive_core_lending = "lend" needs '
                'parallel.contact_core_lending = "lend" '
                "(the constitutive window shares the contact lending window and its team)"
            )
        if not cfg.parallel.use_mpi:
            raise ValueError(
                'parallel.constitutive_core_lending = "lend" needs parallel.use_mpi (it '
                "lends at the "
                "constitutive completion SUM)"
            )
    if cfg.parallel.use_mpi:
        if cfg.debug.residue_dump_step >= 0:
            raise ValueError(
                "parallel.use_mpi with debug.residue_dump_step >= 0: run the per-pair dump serially"
            )
        if cfg.debug.opposite_overlap:
            raise ValueError(
                "partitioned contact does not yet carry debug.opposite_overlap; run this "
                "diagnostic serially"
            )
        try:
            __import__("mpi4py")  # availability/import check, without loading MPI
        except ImportError as e:
            raise ValueError(f"parallel.use_mpi is true but mpi4py cannot be imported ({e})") from e


def _validate_distortion_and_integration(cfg: Config) -> None:
    """Check removal, timestep factors and integration compatibility."""
    model, limits, time = cfg.model, cfg.limits, cfg.time
    contact, distortion, regularization = cfg.contact, cfg.distortion, cfg.regularization
    scenario, geometry = cfg.scenario, cfg.geometry
    # These domains apply even with the consuming feature disabled: a later
    # toggle must not expose a negative search radius or singular budget.
    _finite("limits", "j_abort_min", limits.j_abort_min, positive=True, upper=1.0)
    _finite("distortion", "corner_force_beta", distortion.corner_force_beta, positive=True)
    if not math.isfinite(4.0 * distortion.corner_force_beta):
        raise ValueError("distortion.corner_force_beta requires a finite 4*beta design target")
    _finite("contact", "dip_factor_fwd", contact.dip_factor_fwd, nonnegative=True)
    _finite("contact", "grace_transits", contact.grace_transits, nonnegative=True)
    _finite("geometry", "probe_r", geometry.probe_r, positive=True)
    failure_count = limits.element_deletion_min_failed_points
    if not (
        (type(failure_count) is str and failure_count == "all")
        or (type(failure_count) is int and 1 <= failure_count <= 2**63 - 1)
    ):
        raise ValueError(
            'limits.element_deletion_min_failed_points must be "all" or a positive integer'
        )

    # These controls reach mass inversion, timestep multiplication and
    # tangent stiffness assembly. Invalid signs must fail even while a
    # channel is off.
    _finite("time", "dt_growth", time.dt_growth, positive=True)
    if time.dt_growth != 1.0:
        raise ValueError(
            f"time.dt_growth must be 1 for nonincreasing central-difference increments; "
            f"step regrowth can excite an otherwise stable oscillator, got {time.dt_growth!r}"
        )
    _finite("limits", "mass_floor_factor", limits.mass_floor_factor, positive=True, upper=1.0)
    _finite("limits", "cell_jacobian_min", limits.cell_jacobian_min, positive=True, upper=1.0)
    if (
        type(limits.cell_jacobian_max_depth) is not int
        or not 0 <= limits.cell_jacobian_max_depth <= 8
    ):
        raise ValueError("limits.cell_jacobian_max_depth must be an integer in [0, 8]")
    _finite(
        "distortion", "geometric_erosion_j_min", distortion.geometric_erosion_j_min, positive=True
    )
    if distortion.geometric_erosion_j_min >= 1.0 or (
        distortion.enable_geometric_erosion
        and distortion.geometric_erosion_j_min <= limits.cell_jacobian_min
    ):
        raise ValueError(
            "require geometric_erosion_j_min < 1 and, when enabled, above cell_jacobian_min"
        )
    if (
        distortion.enable_geometric_erosion
        and distortion.geometric_erosion_bodies in ("plate", "both")
        and (
            not limits.enable_damage
            or scenario.taylor
            or cfg.properties.plate.fracture != "complete"
        )
    ):
        raise ValueError(
            "geometric erosion requires a deformable damage-enabled plate with a "
            "complete fracture card"
        )
    if (
        distortion.enable_geometric_erosion
        and distortion.geometric_erosion_bodies in ("bullet", "both")
        and (scenario.rigid_bullet or scenario.taylor)
    ):
        raise ValueError("projectile geometric erosion requires a deformable non-Taylor bullet")
    if not (
        distortion.erode_folded_bullet_cells is None
        or isinstance(distortion.erode_folded_bullet_cells, bool)
    ):
        raise ValueError("distortion.erode_folded_bullet_cells must be null (auto) or bool")
    if distortion.erode_folded_bullet_cells and not distortion.enable_geometric_erosion:
        raise ValueError(
            "distortion.erode_folded_bullet_cells stages bullet folds with the geometric "
            "erosion: it requires distortion.enable_geometric_erosion"
        )
    if distortion.erode_folded_bullet_cells and distortion.geometric_erosion_bodies in (
        "bullet",
        "both",
    ):
        raise ValueError(
            "selected projectile geometric erosion replaces the automatic projectile-fold rule; "
            "set erode_folded_bullet_cells to false or null"
        )
    if (
        distortion.erode_folded_bullet_cells
        and distortion.dc_mode != "off"
        and distortion.dc_bodies != "both"
    ):
        raise ValueError(
            "active body-specific distortion control requires strict retained-cell validity; "
            "erode_folded_bullet_cells must be false or null"
        )
    if distortion.erode_folded_bullet_cells and (scenario.rigid_bullet or scenario.taylor):
        raise ValueError(
            "distortion.erode_folded_bullet_cells needs a deformable bullet "
            "(neither scenario.rigid_bullet nor scenario.taylor)"
        )
    _finite("distortion", "dc_r", distortion.dc_r, nonnegative=True)
    _finite("distortion", "dc_r_act", distortion.dc_r_act, positive=True, upper=1.0)
    _finite("distortion", "dc_d_floor", distortion.dc_d_floor, positive=True)
    if not (
        distortion.dc_r < distortion.dc_r_act
        and distortion.dc_d_floor < distortion.dc_r_act - distortion.dc_r
    ):
        raise ValueError("require 0 <= dc_r < dc_r_act <= 1 and 0 < dc_d_floor < dc_r_act - dc_r")
    if distortion.corner_force and distortion.enable_dc_impulse and distortion.dc_r == 0.0:
        raise ValueError(
            "distortion.dc_r must be positive with impulse CORNER_FORCE: it is the "
            "corner activation ratio"
        )
    _finite("time", "dt_min_factor", time.dt_min_factor, positive=True, upper=1.0)
    _finite("time", "plastic_reduce_min", time.plastic_reduce_min, positive=True, upper=1.0)
    _finite("time", "plastic_tol", time.plastic_tol, positive=True)
    _finite("contact", "bipenalty_scale", contact.bipenalty_scale, positive=True)
    if limits.eqp_hardening_cap is not None:
        # Hardening saturation belongs to the selected material card; a
        # global cap would also truncate cards that declare no saturation.
        raise ValueError(
            f"limits.eqp_hardening_cap must be null, got {limits.eqp_hardening_cap!r}: "
            "hardening saturation is "
            "a property of a card's calibration, declared on the card (materials.json "
            "eqp_hardening_cap), "
            "never globally"
        )
    for name in ("stability_cfl_max", "stability_contact_cfl_max"):
        _finite("time", name, getattr(time, name), positive=True, upper=1.0)
    _finite("contact", "mass_penalty_time", contact.mass_penalty_time, nonnegative=True)
    if contact.mass_penalty_time != 0.0 or contact.bipenalty:
        raise ValueError(
            "nodal contact requires bipenalty=false and mass_penalty_time=0; contact "
            "does not add inertia"
        )
    _finite("contact", "kn_beta", contact.kn_beta, positive=True)
    for name in ("bv_b1", "bv_b2", "strain_rate_c1", "strain_rate_c2"):
        _finite("regularization", name, getattr(regularization, name), nonnegative=True)

    if model.irs_order not in (0, 1, 2):
        raise ValueError(
            f"irs_order={model.irs_order!r} must be 0, 1 or 2 "
            "(0 = one-point element; 1 = standard integration; 2 = higher-order (27/18/1 points))"
        )
    # The one-point element is an OPTION beside standard integration (the
    # default stays 1). It integrates each cell at one point with the
    # Flanagan-Belytschko uniform gradient and the exact reference volume.
    # Force assembly consumes that prepared geometry; force_integrator is
    # admission metadata, not an assembly dispatcher. Hourglass control
    # belongs to the one-point formulation alone.
    if regularization.hourglass_control != "off" and model.irs_order != 0:
        raise ValueError(
            "regularization.hourglass_control resists the one-point element's hourglass modes: "
            "it requires model.irs_order = 0"
        )
    if regularization.enable_bulk_visc and regularization.enable_strain_rate_viscosity:
        # Both separate models have bounds; the combined geometric bound
        # is not assembled by the current dispatcher.
        raise ValueError(
            "regularization.enable_bulk_visc cannot be combined with "
            "enable_strain_rate_viscosity: the combined damping geometric "
            "stiffness is not bounded"
        )
    if model.irs_order == 0 and (
        cfg.distortion.enable_dc or regularization.enable_strain_rate_viscosity
    ):
        raise ValueError(
            "model.irs_order = 0 (one-point element) cannot be combined with the force-barrier "
            'distortion control (distortion.dc_mode="force") or strain-rate viscosity '
            "(enable_strain_rate_viscosity): their "
            "forms evaluate the centroid gradient, not the element's uniform gradient"
        )
    if model.irs_order == 0 and cfg.effective_force_integrator != "native_table":
        raise ValueError("model.irs_order=0 requires native kernels: set execution.use_cpp=true")
    if regularization.hourglass_control == "material":
        # the hexahedra's material at their 8 Gauss points
        # (imppy/regncontrol/hourglass_material.py): what it does not model
        # is refused, not approximated
        _refused = []
        if cfg.thermal.enable:
            _refused.append("thermal.enable (the points would need their own temperature)")
        if model.constitutive_model != "hypo":
            _refused.append(
                f"model.constitutive_model={model.constitutive_model!r} (the hypo path only)"
            )
        if model.stress_rate != "gn":
            _refused.append(
                f"model.stress_rate={model.stress_rate!r} (the corotational frame is the GN polar)"
            )
        _mfp = cfg.limits.element_deletion_min_failed_points
        if not isinstance(_mfp, str) and int(_mfp) != 1:
            # 'all' = 8 of 8 points, 1 = any 1 of 8 (the 8-point full
            # integration's meaning); 2..7 cannot be expressed yet: the
            # bundle's one-point damage setup holds one point per cell and
            # refuses integers above 1
            _refused.append(
                f"limits.element_deletion_min_failed_points={_mfp!r} ('all' or 1 of the 8 points)"
            )
        if _refused:
            raise ValueError(
                "regularization.hourglass_control='material' refuses: " + "; ".join(_refused)
            )


def _validate_damage_and_material_limits(cfg: Config) -> None:
    """Check fracture-card eligibility and material-limit ordering."""
    limits, thermal, scenario = cfg.limits, cfg.thermal, cfg.scenario
    # Damage deletion requires damage. Collapse/geometric removal are
    # separate policies; every mutable-activity policy still enables the
    # shared bookkeeping.
    if limits.enable_element_deletion and not limits.enable_damage:
        raise ValueError(
            "limits.enable_element_deletion=true requires limits.enable_damage"
            "=true: deletion is driven by the constitutive damage variable, so "
            "with damage off no element is ever deleted -- while the flag still "
            "turns on the full active-cells machinery (per-GP activity weights, "
            "the H1 nodal mirror and the contact exclusion pass) to maintain a "
            "mask nothing can write. Enable damage, or set deletion to false. "
            "For mesh-distortion removal instead, see "
            "distortion.delete_collapsed_elements or distortion.enable_geometric_erosion"
        )
    # Damage requires a resolved fracture-energy model for each non-exempt
    # body.
    if limits.enable_damage:
        properties = cfg.properties
        bodies = (
            ("plate", properties.plate, cfg.scenario.taylor),
            (
                "bullet",
                properties.bullet,
                cfg.scenario.rigid_bullet or not limits.enable_bullet_damage,
            ),
        )
        for body, props, exempt in bodies:
            if exempt or props.fracture != "incomplete":
                continue
            raise ValueError(
                f"limits.enable_damage=true: the {body} card {props.card!r} carries a Johnson-Cook "
                "initiation set but no fracture energy record (damage_evolution is null: "
                "neither a cited "
                "calibration nor a derived proxy), and the "
                "damage domain needs both. Supply a cited damage_evolution on the card, select a "
                "card that declares no_fracture_model for this body, or switch damage off "
                "(limits.enable_bullet_damage=false disables only bullet damage). No value "
                "is invented and no mesh is built."
            )
        if not any(not exempt and props.fracture == "complete" for _, props, exempt in bodies):
            raise ValueError(
                "limits.enable_damage=true requires at least one damage-enabled "
                "deformable body with a complete fracture model"
            )
        if thermal.enable and thermal.melt_policy == "damage":
            for body, props, exempt in bodies:
                # Rigid projectiles produce no heat and sit out the coupled
                # thermal solve. Taylor anvils sit out plasticity, but a
                # positive thermal expansion coefficient can still heat
                # them.
                thermal_exempt = (
                    scenario.rigid_bullet
                    if body == "bullet"
                    else scenario.taylor and (not thermal.dilatation or props.alpha_th == 0.0)
                )
                if not thermal_exempt and (exempt or props.fracture != "complete"):
                    raise ValueError(
                        "thermal.melt_policy=damage requires an eligible damage lane on "
                        f"the {body} "
                        f"(card {props.card!r}); select a complete fracture model and "
                        "enable this body's "
                        "damage, or use thermal.melt_policy=abort. Element deletion is "
                        "not required."
                    )

    # validity envelope ordering
    if not 0.0 < limits.j_gp_abort < limits.validity_j_min <= 1.0:
        raise ValueError(
            "require 0 < j_gp_abort < validity_j_min <= 1, got "
            f"{limits.j_gp_abort!r} and {limits.validity_j_min!r}"
        )
    # THE FLOORS AND THE ABORT, in one intended order. j_min guards
    # divisions by det F and is the kernel's admissibility bound; j_inv_min
    # floors the kinematics' F^-1; both may only engage BELOW the per-point
    # abort threshold, so a collapsing point aborts the run before a floor
    # changes its arithmetic. j_comp_min, the pressure floor, sits ABOVE
    # the abort -- a counted regularization of deep compression, not a
    # collapse -- and below the validity limit, so it cannot engage inside
    # a run still labelled valid.
    for _nm, _v in (
        ("j_min", limits.j_min),
        ("j_inv_min", limits.j_inv_min),
        ("j_comp_min", limits.j_comp_min),
    ):
        if not (isinstance(_v, float) and math.isfinite(_v) and _v > 0.0):
            raise ValueError(f"limits.{_nm}={_v!r} must be a finite positive float")
    if not (
        limits.j_min
        <= limits.j_inv_min
        <= limits.j_gp_abort
        < limits.j_comp_min
        <= limits.validity_j_min
    ):
        raise ValueError(
            "require j_min <= j_inv_min <= j_gp_abort < j_comp_min <= validity_j_min, got "
            f"{limits.j_min!r}, {limits.j_inv_min!r}, {limits.j_gp_abort!r}, "
            f"{limits.j_comp_min!r}, "
            f"{limits.validity_j_min!r}"
        )
    if not 0.0 < limits.sigma_gp_abort < limits.validity_sigma_min <= 1.0:
        raise ValueError(
            "require 0 < sigma_gp_abort < validity_sigma_min <= 1, "
            f"got {limits.sigma_gp_abort!r} and {limits.validity_sigma_min!r}"
        )


def _validate_constraint_solver(cfg: Config) -> None:
    """Check sweep bounds, tolerances and impulse-control activation."""
    contact, distortion = cfg.contact, cfg.distortion
    solvers = cfg.solvers
    if (
        isinstance(solvers.pgs_dc_relaxation, bool)
        or not isinstance(solvers.pgs_dc_relaxation, (int, float))
        or not math.isfinite(solvers.pgs_dc_relaxation)
        or not 0.0 < solvers.pgs_dc_relaxation < 2.0
    ):
        raise ValueError("solvers.pgs_dc_relaxation must be finite and strictly between 0 and 2")
    if type(solvers.dc_cell_max_passes) is not int or not 1 <= solvers.dc_cell_max_passes <= 100:
        raise ValueError("solvers.dc_cell_max_passes must be an integer in [1, 100]")
    for name in ("pgs_dc_max_sweeps", "pgs_kin_max_sweeps"):
        value = getattr(solvers, name)
        if type(value) is not int or not 1 <= value <= 10000:
            raise ValueError(f"solvers.{name} must be an integer in [1, 10000]")
    for name in (
        "dc_cell",
        "dc_fast_rows",
        "dc_colour_deferred_completion",
        "dc_scan_prefilter",
        "dc_coarse_persistent_worker",
    ):
        if type(getattr(distortion, name)) is not bool:
            raise ValueError(f"distortion.{name} must be bool")
    for _n, _v in (
        ("pgs_rtol", solvers.pgs_rtol),
        ("pgs_dc_stretch_atol", solvers.pgs_dc_stretch_atol),
        ("pgs_dc_jacobian_atol", solvers.pgs_dc_jacobian_atol),
        ("pgs_kin_gap_rel", solvers.pgs_kin_gap_rel),
        ("pgs_i_cond_rel", solvers.pgs_i_cond_rel),
    ):
        if not (math.isfinite(_v) and _v > 0.0):
            raise ValueError(
                f"solvers.{_n} ({_v!r}) must be finite and > 0: it is a "
                "convergence bound the PGS sweep tests against, and a "
                "non-positive one accepts every row on the first pass"
            )
    if not (math.isfinite(solvers.pgs_dbl_eps) and solvers.pgs_dbl_eps > 0.0):
        raise ValueError(
            f"solvers.pgs_dbl_eps ({solvers.pgs_dbl_eps!r}) must be finite and > 0: "
            "it is the UNIT ROUND-OFF the forward-error estimate is built on, "
            "not a convergence bound. Zero claims the arithmetic is exact and "
            "removes the error floor entirely; the IEEE-754 double value, and "
            "this parameter's default, is 2.220446049250313e-16"
        )
    if not (math.isfinite(solvers.pgs_fe_factor) and solvers.pgs_fe_factor >= 1.0):
        raise ValueError(
            f"solvers.pgs_fe_factor ({solvers.pgs_fe_factor!r}) must be finite and "
            ">= 1: it multiplies the machine-epsilon forward-error estimate, so "
            "below 1 it claims the arithmetic is more accurate than it is"
        )

    if not 0.0 <= contact.face_hysteresis < 1.0:
        raise ValueError(
            f"contact.face_hysteresis ({contact.face_hysteresis!r}) must be in [0, 1): "
            "it is a RELATIVE margin, used as (1 - face_hysteresis) both as a "
            "multiplier and as a divisor, so 1.0 divides by zero and a negative "
            "value would let a rival face win by being FURTHER away. 0.0 "
            "disables the hysteresis and the nearest face wins outright"
        )

    if distortion.corner_force and distortion.dc_mode != "impulse":
        raise ValueError(
            f"corner_force=true requires dc_mode='impulse' (got {distortion.dc_mode!r})"
        )
    if distortion.dc_cell and distortion.dc_mode != "impulse":
        raise ValueError(
            f"dc_cell=true requires dc_mode='impulse' (got {distortion.dc_mode!r}); "
            "the whole-cell impulse channel would otherwise be inactive"
        )


def _validate_geometry_and_scenario(cfg: Config) -> None:
    """Check assembly fit, projectile separation, probes, Taylor mode."""
    contact, scenario, geometry = cfg.contact, cfg.scenario, cfg.geometry
    assembly = cfg.assembly
    if assembly.bushing_profile not in ("two_flange", "four_flange"):
        raise ValueError("assembly.bushing_profile must be 'two_flange' or 'four_flange'")
    if assembly.plate_seating not in ("centered", "inner_flange", "end_faces"):
        raise ValueError("assembly.plate_seating must be 'centered', 'inner_flange' or 'end_faces'")
    for name in (
        "flange_radius",
        "shaft_radius",
        "flange_thickness",
        "shaft_length",
        "flange_pair_gap",
    ):
        _finite("assembly", name, getattr(assembly, name), positive=True)
    if assembly.shaft_radius >= assembly.flange_radius:
        raise ValueError("assembly.shaft_radius must be smaller than flange_radius")
    for name in ("nz_flange", "nz_shaft", "nz_pair_clearance", "n_shaft", "n_flange"):
        value = getattr(assembly, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"assembly.{name} must be an integer >= 1")
    if not assembly.centers:
        raise ValueError("assembly.centers needs at least one bonded post")
    if geometry.target == "assembly":
        if (
            assembly.bushing_profile == "four_flange"
            and assembly.plate_seating != "end_faces"
            and geometry.plate_t > assembly.flange_pair_gap
        ):
            raise ValueError(
                "four_flange assembly requires geometry.plate_t <= assembly.flange_pair_gap"
            )
        if scenario.taylor:
            raise ValueError("geometry.target='assembly' is not the Taylor anvil")
        if not contact.surf_all:
            raise ValueError(
                "assembly contact requires contact.surf_all=true to include gap-facing surfaces"
            )
        # Physical posts must fit and remain separate. Refinement requests
        # are size constraints, so their overlap or clipping does not
        # change bodies.
        if geometry.ring_radius_factor <= 1.0:
            raise ValueError("assembly requires geometry.ring_radius_factor > 1")
        circles = [(x, y, assembly.flange_radius) for x, y in assembly.centers]
        for i, (x, y, radius) in enumerate(circles):
            if abs(x) + radius >= geometry.plate_lx / 2 or abs(y) + radius >= geometry.plate_ly / 2:
                raise ValueError("assembly flanges must fit strictly inside the plates")
            for xx, yy, rr in circles[:i]:
                if math.hypot(x - xx, y - yy) <= radius + rr:
                    raise ValueError("assembly physical flanges must not overlap")
    if geometry.bullet_tip_z >= 0.0 or not math.isfinite(geometry.bullet_tip_z):
        raise ValueError(
            "bullet_tip_z must be finite and < 0 (below the plate "
            f"bottom at z=0), got {geometry.bullet_tip_z!r}"
        )
    if len(geometry.bullets_zones) > 1 and (scenario.rigid_bullet or scenario.taylor):
        raise ValueError(
            "multiple bullets require deformable ballistic mode; rigid/KIN and Taylor "
            "diagnostics are single-projectile contracts"
        )
    length = geometry.l_bullet + (
        0.0
        if geometry.flat_nose
        else geometry.nose_len
        if geometry.nose_type == "cone"
        else geometry.bullet_r
    )
    for i, bullet in enumerate(geometry.bullets_zones):
        if (
            abs(bullet.x) + geometry.bullet_r >= geometry.plate_lx / 2
            or abs(bullet.y) + geometry.bullet_r >= geometry.plate_ly / 2
        ):
            raise ValueError(
                f"bullet {i} impact point does not fit inside the plate with its radius"
            )
        for other in geometry.bullets_zones[:i]:
            # Equal orientations share the exact same standoff correction.
            # Nonparallel instances need the generated geometry's oriented
            # bounds, checked by the mesher before mesh distribution.
            axis = bullet.axis_dir
            if axis != other.axis_dir:
                continue
            delta = (bullet.x - other.x, bullet.y - other.y, bullet.z - other.z)
            axial = sum(a * b for a, b in zip(delta, axis))
            transverse2 = sum((a - axial * b) ** 2 for a, b in zip(delta, axis))
            if transverse2 <= (2 * geometry.bullet_r) ** 2 and abs(axial) <= length:
                raise ValueError(
                    "initial bullet bounding cylinders overlap; separate the instances "
                    "(bullet-bullet contact is not modeled)"
                )
    if (
        abs(geometry.probe_x0) + geometry.probe_r >= 0.5 * geometry.plate_lx
        or abs(geometry.probe_y0) + geometry.probe_r >= 0.5 * geometry.plate_ly
    ):
        raise ValueError(
            f"probe cylinder centred at ({geometry.probe_x0!r}, {geometry.probe_y0!r}) with "
            f"radius {geometry.probe_r!r} does not fit inside the {geometry.plate_lx!r} x "
            f"{geometry.plate_ly!r} plate. probe_x0/probe_y0 are ABSOLUTE plate "
            f"coordinates and do not track geometry.impact_x0/impact_y0"
        )
    if not 0.0 < geometry.probe_z <= geometry.plate_t:
        raise ValueError(
            f"probe_z ({geometry.probe_z!r}) must be > 0 and no deeper than the plate "
            f"({geometry.plate_t!r}); a probe deeper than the plate averages over the "
            "same elements as a probe exactly one plate thick, so the extra "
            "depth would silently do nothing"
        )
    if geometry.nose_type == "hemi" and not geometry.tip_truncation < geometry.bullet_r:
        raise ValueError(
            "hemispherical nose requires tip_truncation "
            f"({geometry.tip_truncation!r}) < bullet_r ({geometry.bullet_r!r})"
        )
    if geometry.nose_type == "cone" and not (
        0.0 < geometry.tip_r < geometry.bullet_r and geometry.nose_len > 0.0
    ):
        raise ValueError(
            "conical nose requires 0 < tip_r < bullet_r and "
            f"nose_len > 0, got tip_r={geometry.tip_r!r}, "
            f"bullet_r={geometry.bullet_r!r}, nose_len={geometry.nose_len!r}"
        )
    if scenario.bullet_mass_override and (
        not math.isfinite(scenario.bullet_mass_override) or scenario.bullet_mass_override <= 0.0
    ):
        raise ValueError(
            "bullet_mass_override must be finite and > 0 when set "
            f"(0 = use the discrete mesh mass), got "
            f"{scenario.bullet_mass_override!r}"
        )
    if scenario.bullet_mass_override and not scenario.rigid_bullet:
        raise ValueError(
            "bullet_mass_override is a rigid-body point-mass idealization and "
            "requires rigid_bullet=true"
        )
    if scenario.taylor and cfg.materials.plate_card != "TAYLOR_PLATE":
        raise ValueError(
            "benchmark.case=taylor requires materials.plate_card='TAYLOR_PLATE': the "
            "cross-check measures the projectile against a QUASI-RIGID anvil "
            f"that never yields, and {cfg.materials.plate_card!r} does. Taylor "
            "selects TAYLOR_PLATE on its own; any other materials.plate card is refused "
            "because this mode requires an elastic anvil."
        )
    if scenario.taylor and scenario.rigid_bullet:
        raise ValueError(
            "benchmark.case=taylor and scenario.rigid_bullet.enable are incompatible: "
            "the Taylor cross-check "
            "measures the DEFORMATION of the projectile, which a rigid "
            "projection suppresses"
        )
    if not math.isfinite(scenario.v_bullet) or scenario.v_bullet <= 0.0:
        raise ValueError(f"v_bullet must be finite and > 0, got {scenario.v_bullet!r}")


def _validate_output_and_scalar_bounds(cfg: Config) -> None:
    """Check output cadence and remaining time, mesh and contact domains.

    These scalar checks follow geometry compatibility to retain refusal
    order.
    """
    time, contact, scenario, output, geometry = (
        cfg.time,
        cfg.contact,
        cfg.scenario,
        cfg.output,
        cfg.geometry,
    )
    if output.console not in ("standard", "full"):
        raise ValueError(f'output.console must be "standard" or "full", got {output.console!r}')
    if output.mon_every <= 0:
        raise ValueError(f"mon_every must be >= 1, got {output.mon_every!r}")
    if output.threads < 1:
        raise ValueError(f"threads must be >= 1, got {output.threads!r}")
    if cfg.debug.residue_dump_step < -1:
        raise ValueError(
            "debug.residue_dump_step is a step index or -1 for never, got "
            f"{cfg.debug.residue_dump_step!r}"
        )

    _finite("time", "t_end", time.t_end, positive=True)
    if time.dt_acc_budget is not None and (
        not math.isfinite(time.dt_acc_budget) or time.dt_acc_budget <= 0.0
    ):
        raise ValueError(
            "time.dt_acc_budget must be a finite positive energy "
            f"[J], or null to derive it from the initial kinetic "
            f"energy; got {time.dt_acc_budget!r}"
        )
    _finite("time", "cfl_safety", time.cfl_safety, positive=True, upper=1.0)
    if time.cfl_safety == 1.0:
        raise ValueError(
            "time.cfl_safety must be < 1: the combined material/contact "
            "policy requires a strict margin below the leapfrog limit"
        )
    if time.contact_cfl is not None:
        _finite("time", "contact_cfl", time.contact_cfl, positive=True, upper=1.0)
    _finite("time", "energy_closure_tol", time.energy_closure_tol, positive=True, upper=1.0)
    _finite("contact", "quad_degeneracy_eps", contact.quad_degeneracy_eps, positive=True)
    _finite("geometry", "h_divisor", cfg.geometry.h_divisor, positive=True)
    _finite("geometry", "h_outer_plate_factor", geometry.h_outer_plate_factor, positive=True)
    _finite("geometry", "ring_radius_factor", geometry.ring_radius_factor, positive=True)
    _finite("geometry", "ring_h_factor", geometry.ring_h_factor, positive=True)
    _finite("geometry", "core_fraction", geometry.core_fraction, positive=True)
    if not 0.0 < geometry.core_fraction < 1.0:
        raise ValueError(
            "geometry.core_fraction is a FRACTION of the projectile "
            f"radius and must lie in (0, 1); got {geometry.core_fraction!r}"
        )
    for _n, _v in (
        ("nz_plate", geometry.nz_plate),
        ("ntheta_bullet", geometry.ntheta_bullet),
        ("nr_bullet", geometry.nr_bullet),
        ("nz_cyl_bullet", geometry.nz_cyl_bullet),
        ("nz_hemi_bullet", geometry.nz_hemi_bullet),
    ):
        if not isinstance(_v, int) or isinstance(_v, bool) or _v < 1:
            raise ValueError(
                f"geometry.{_n} is an element count and must be an integer >= 1; got {_v!r}"
            )
    # The nose is built from nz_hemi_bullet - 1 z-levels, so 1 leaves it
    # empty. Check this before the driver writes its run archive and calls
    # the configured Gmsh generator in imppy/geometry/generate.py.
    if geometry.nz_hemi_bullet < 2:
        raise ValueError(
            "geometry.nz_hemi_bullet must be >= 2: the nose is "
            f"built from nz_hemi_bullet - 1 levels; got "
            f"{geometry.nz_hemi_bullet!r}, which leaves it empty"
        )
    # The structured cross-section requires at least 6 sectors. A coarser
    # revolution closes topologically but is not a usable mesh.
    if geometry.ntheta_bullet < 6:
        raise ValueError(
            "geometry.ntheta_bullet must be >= 6 for a usable "
            f"revolution mesh, got {geometry.ntheta_bullet!r}"
        )
    _finite("geometry", "plate_t", geometry.plate_t, positive=True)
    _finite("geometry", "plate_lx", geometry.plate_lx, positive=True)
    _finite("geometry", "plate_ly", geometry.plate_ly, positive=True)
    _finite("geometry", "bullet_r", geometry.bullet_r, positive=True)
    _finite("geometry", "l_bullet", geometry.l_bullet, positive=True)
    _finite("geometry", "tip_truncation", geometry.tip_truncation, nonnegative=True)
    _finite("scenario", "mu_fric", scenario.mu_fric, nonnegative=True)
    _finite("scenario", "bullet_density_scale", scenario.bullet_density_scale, positive=True)
    _finite("geometry", "tilt_deg", geometry.tilt_deg)
    _finite("contact", "damping_ratio", contact.damping_ratio, nonnegative=True, upper=1.0)
    _finite(
        "contact",
        "friction_penalty_factor",
        contact.friction_penalty_factor,
        positive=True,
        upper=1.0,
    )
    if (
        getattr(contact, "formulation", "nodal") == "nodal"
        and scenario.mu_fric > 0.0
        and contact.damping_ratio > 0.0
        and not contact.friction_use_spring_only
    ):
        raise ValueError(
            "positive nodal friction with contact damping requires "
            "contact.friction_use_spring_only=true: the onset-position "
            "stiffness bound does not cover a damper-inclusive Coulomb limit"
        )
    if not 0.0 < contact.pen_target_fraction < 1.0:
        raise ValueError(
            f"contact pen_target_fraction must lie in (0,1), got {contact.pen_target_fraction!r}"
        )
    # Finite input factors can still overflow or underflow during
    # derivation. Keep these checks after authored domains so their first
    # errors stay stable.
    for name, source in (
        ("projectile_diameter", "geometry.bullet_r"),
        ("h_impact_target", "geometry.bullet_r and geometry.h_divisor"),
        ("h_far_target", "geometry.bullet_r and geometry.h_divisor"),
        ("target_dt_impact", "geometry.h_divisor, time.cfl_safety and material wave speed"),
        ("target_dt_far", "geometry.h_divisor, time.cfl_safety and material wave speed"),
        ("h_outer_plate", "geometry.h_outer_plate_factor and geometry.plate_t"),
    ):
        value = getattr(cfg.mesh, name)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{source} must produce a finite positive {name}, got {value!r}")
    for i, (_, _, radius, size) in enumerate(cfg.mesh.refinement_zones):
        if not (math.isfinite(radius) and radius > 0.0 and math.isfinite(size) and size > 0.0):
            raise ValueError(
                f"geometry.refinement_zones[{i}] factors and geometry.bullet_r "
                "must produce a finite positive radius and element size"
            )


# (section, field) -> (environment variable, parser); applied by
# ConfigInput.load.
def _boolean_env(value: str) -> bool:
    """Parse a Boolean environment override, accepting only 0 and 1."""
    if value not in ("0", "1"):
        raise ValueError(f"boolean environment switch requires 0 or 1, got {value!r}")
    return value == "1"


# Every boolean switch in _ENV uses the strict parser above. Only 0 and 1
# are admitted; a spelling error must not silently disable a requested
# path.


_ENV = environment_overrides(
    dict(
        bool=_boolean_env, int=int, float=float, str=str, lower=lambda value: value.strip().lower()
    )
)


def _warn_mpi_override(message: str) -> None:
    """Report on the launcher's root without importing/initialising MPI.

    Configuration tools need no communicator. Open MPI and PMI/PMIx publish
    global rank IDs before Python starts; unknown launchers may print on
    each rank rather than silently hiding the override. This affects
    reporting only: every rank independently applies the same configuration
    policy.
    """
    for name in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK"):
        try:
            rank = int(os.environ[name])
        except (KeyError, ValueError):
            continue
        if rank < 0:
            continue
        if rank != 0:
            return
        break
    print(message, file=sys.stderr, flush=True)


def _is_finite_number(value: float) -> bool:
    """Check for a finite real scalar (representable int, not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _resolve_bullets(
    geometry_settings: dict[str, Any], explicit: set[tuple[str, ...]]
) -> tuple[tuple[float, ...], ...]:
    """Freeze instance placement separately from target-only zoning."""
    # Authored arrays become immutable records after validation.
    bullets: list[BulletZone] | tuple[BulletZone, ...]
    resolved: list[tuple[float, ...]] | tuple[tuple[float, ...], ...]
    authored = geometry_settings["bullets_zones"]
    if authored is None:
        bullets = (
            BulletZone(
                geometry_settings["impact_x0"],
                geometry_settings["impact_y0"],
                geometry_settings["bullet_tip_z"],
                tilt_deg=geometry_settings["tilt_deg"],
            ),
        )
    else:
        if any(("geometry", name) in explicit for name in ("impact_x0", "impact_y0")):
            raise ValueError("geometry.bullets_zones replaces impact_x0/impact_y0; do not set both")
        if not authored:
            raise ValueError("geometry.bullets_zones requires at least one projectile")
        bullets = []
        for i, values in enumerate(authored):
            where = f"geometry.bullets_zones[{i}]"
            if not isinstance(values, dict) or not {"x", "y"} <= values.keys():
                raise ValueError(f"{where} must be an object containing x and y")
            unknown = values.keys() - {
                "x",
                "y",
                "z",
                "r_factor",
                "h_factor",
                "tilt_deg",
                "azimuth_deg",
            }
            if unknown:
                raise ValueError(
                    f"{where}: unknown keys {sorted(unknown)}; shape/material/speed "
                    "settings are shared"
                )
            for name, value in values.items():
                if not _is_finite_number(value):
                    raise ValueError(f"{where}.{name} must be finite numeric")
            bullets.append(
                BulletZone(
                    **dict(
                        {
                            "z": geometry_settings["bullet_tip_z"],
                            "tilt_deg": geometry_settings["tilt_deg"],
                        },
                        **values,
                    )
                )
            )
        bullets = tuple(bullets)
    for i, bullet in enumerate(bullets):
        if not bullet.z < 0:
            raise ValueError(
                f"geometry.impact.tip_z (fallback) or geometry.bullets_zones[{i}].z must "
                "be < 0 (initial target clearance)"
            )
        if not 0 < bullet.h_factor < bullet.r_factor:
            raise ValueError(f"geometry.bullets_zones[{i}] requires 0 < h_factor < r_factor")
    geometry_settings["bullets_zones"] = bullets
    zones = geometry_settings["refinement_zones"]
    if zones is None:
        resolved = tuple((b.x, b.y, b.r_factor, b.h_factor) for b in bullets)
    else:
        if not zones:
            raise ValueError("geometry.refinement_zones requires at least one zone when set")
        resolved = []
        for i, zone in enumerate(zones):
            where = f"geometry.refinement_zones[{i}]"
            if not isinstance(zone, dict) or set(zone) != {"x", "y", "r_factor", "h_factor"}:
                raise ValueError(f"{where} must contain exactly x, y, r_factor, h_factor")
            for name, value in zone.items():
                if not _is_finite_number(value):
                    raise ValueError(f"{where}.{name} must be finite numeric")
            if not 0 < zone["h_factor"] < zone["r_factor"]:
                raise ValueError(f"{where} requires 0 < h_factor < r_factor")
            resolved.append(tuple(float(zone[k]) for k in ("x", "y", "r_factor", "h_factor")))
        resolved = tuple(resolved)
        geometry_settings["refinement_zones"] = resolved
    absolute = tuple(
        (x, y, rf * geometry_settings["bullet_r"], hf * geometry_settings["bullet_r"])
        for x, y, rf, hf in resolved
    )
    for i, bullet in enumerate(bullets):
        if not any(
            math.hypot(bullet.x - x, bullet.y - y) <= radius for x, y, radius, _ in absolute
        ):
            raise ValueError(
                f"geometry.refinement_zones: bullet {i} lies outside every refinement zone"
            )
    return absolute


def _resolve_execution_settings(raw: dict, explicit: set) -> None:
    """Apply MPI kernel/thread requirements after authored overrides."""
    if raw["parallel"].get("use_mpi"):
        if int(raw["parallel"].get("threads_per_rank", 1)) < 1:
            raise ValueError(
                "parallel.threads_per_rank must be >= 1, got "
                f"{raw['parallel'].get('threads_per_rank')!r}"
            )
        if raw["parallel"]["threads_per_rank"] != 1 or raw["output"]["threads"] != 1:
            _warn_mpi_override(
                "WARNING: parallel.use_mpi=true forces one computational thread per rank; "
                f"overriding execution.threads={raw['output']['threads']} to 1 for native OpenMP; "
                "BLAS stays at 1. "
                "Serial multithreading remains available with parallel.use_mpi=false."
            )
        raw["parallel"]["threads_per_rank"] = ParallelConfig.effective_threads(
            True, raw["parallel"]["threads_per_rank"]
        )
        raw["output"]["threads"] = ParallelConfig.effective_threads(True, raw["output"]["threads"])
        if not raw["kernels"]["use_cpp"]:
            if ("kernels", "use_cpp") in explicit:
                raise ValueError(
                    "MPI execution requires kernels.use_cpp=true (IMPY_USE_CPP=1); "
                    "an explicit Python kernel request cannot be honored. "
                    "Use parallel.use_mpi=false for serial Python execution."
                )
            # No authored backend request: resolve the MPI capability
            # default.
            raw["kernels"]["use_cpp"] = True

    else:
        raw["parallel"]["threads_per_rank"] = raw["output"]["threads"]


def _resolve_assembly_preset(raw: dict, explicit: set) -> None:
    """Fill four-flange dimensions and seating where not explicitly set."""
    assembly_settings = raw["assembly"]
    if (
        raw["geometry"]["target"] == "assembly"
        and assembly_settings["bushing_profile"] == "four_flange"
    ):
        for name, value in (
            ("plate_seating", "end_faces"),
            ("flange_radius", 0.0125),
            ("shaft_radius", 0.004),
            ("flange_thickness", 0.002),
            ("shaft_length", 0.015),
            ("nz_flange", 4),
            ("nz_shaft", 15),
            ("n_flange", 17),
        ):
            if ("assembly", name) not in explicit:
                assembly_settings[name] = value
        if ("assembly", "nz_pair_clearance") not in explicit:
            assembly_settings["nz_pair_clearance"] = (
                5 if assembly_settings["plate_seating"] == "end_faces" else 1
            )


def _resolve_model_controls(raw: dict) -> None:
    """Check constitutive choice and derive distortion-control switches."""
    model_settings = raw["model"]
    constitutive_model = model_settings["constitutive_model"]
    if constitutive_model not in ("hypo", "hyper"):
        raise ValueError(
            f"constitutive_model={constitutive_model!r} not in {{hypo, hyper}}. hypo is the "
            "hypoelastic-plastic path (objective stress rate + J2 radial "
            "return); hyper is the multiplicative elastoplastic path "
            "(F = Fe.Fp, imppy/constitutive/multiplicative.py). Both carry the Johnson-Cook "
            "flow; there is no purely elastic mode -- see docs/imppy/configuration_reference.md, "
            "`model`."
        )

    distortion_settings = raw["distortion"]
    dc_mode = {"1": "force", "force": "force", "0": "off", "off": "off", "impulse": "impulse"}.get(
        distortion_settings["dc_mode"]
    )
    if dc_mode is None:
        raise ValueError(
            f"dc_mode={distortion_settings['dc_mode']!r} not in {{impulse, force, off, 1, 0}}"
        )
    distortion_settings["dc_mode"] = dc_mode
    derived_distortion = {
        "enable_dc": dc_mode == "force",
        "enable_dc_impulse": dc_mode == "impulse",
    }
    for name, value in derived_distortion.items():
        if name in distortion_settings:
            raise ValueError(f"distortion.{name} is derived; set dc_mode/corner_force instead")
        distortion_settings[name] = value


def _resolve_geometry_and_material_presets(raw: dict, explicit: set) -> None:
    """Normalize assembly centres; resolve projectile/Taylor presets."""
    scenario_settings = raw["scenario"]
    geometry_settings = raw["geometry"]
    centres = []
    for centre in raw["assembly"]["centers"]:
        if (
            not isinstance(centre, (tuple, list))
            or len(centre) != 2
            or any(not _is_finite_number(v) for v in centre)
        ):
            raise ValueError("assembly.centers entries must be finite numeric [x, y] pairs")
        centres.append(tuple(float(v) for v in centre))
    raw["assembly"]["centers"] = tuple(centres)
    projectile_geometry = geometry_settings["bullet_geom"]
    presets: dict[str, dict[str, float | str | None]] = {
        "b32core": {
            "bullet_r": 3.1e-3,
            "nose_len": 8.0e-3,
            "tip_r": 0.6e-3,
            "l_bullet": 28.2e-3 - 8.0e-3,
            "nose_type": "cone",
        },
        "legacy": {
            "bullet_r": 0.005,
            "nose_len": None,
            "tip_r": None,
            "l_bullet": 0.75 * 0.0292,
            "nose_type": "hemi",
        },
    }
    if projectile_geometry not in presets:
        raise ValueError(
            f"unknown bullet_geom={projectile_geometry!r} ({' | '.join(sorted(presets))})"
        )
    for k, v in presets[projectile_geometry].items():
        if ("geometry", k) not in explicit:
            geometry_settings[k] = v
    # flat_nose IS taylor: a flat nose is what the cross-check measures
    # against, and nothing else selects one. It is not a parameter
    # -- absent from the defaults table and the template alike, so setting
    # it is an unknown-key error like any other typo, and injected here as
    # the derived value it is.
    geometry_settings["flat_nose"] = bool(scenario_settings["taylor"])
    if scenario_settings["taylor"]:
        scenario_settings["mu_fric"] = 0.05

    material_settings = raw["materials"]
    if ("materials", "bullet_card") not in explicit:
        material_settings["bullet_card"] = (
            "B32APICORE" if projectile_geometry == "b32core" else "WELDOX460E"
        )
    if scenario_settings["taylor"] and ("materials", "plate_card") not in explicit:
        # Selection, not mutation: TAYLOR_PLATE carries the anvil's
        # E/nu/rho and the raised JC A that keeps it elastic.
        material_settings["plate_card"] = "TAYLOR_PLATE"


def _load_material_catalogue(path: str) -> dict:
    """Read plain JSON, rejecting duplicate names and malformed groups."""
    try:
        with open(path) as f:
            catalogue = json.load(
                f, object_pairs_hook=lambda pairs: _unique_json_object(pairs, path=path)
            )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path} is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}."
        ) from None
    if not isinstance(catalogue, dict):
        raise ValueError(
            f"{path} must hold a JSON object of material groups, got {type(catalogue).__name__}."
        )
    for kind in ("plates", "bullets"):
        cards = catalogue.get(kind, {})
        if not isinstance(cards, dict):
            raise ValueError(
                f"{path}: material group {kind!r} must be a JSON object "
                f"of cards, got {type(cards).__name__}."
            )
    return catalogue


def _derive_material_properties(raw: dict, package: str) -> MaterialProperties:
    """Read the selected cards and derive density-scaled properties."""
    material_settings = raw["materials"]
    scenario_settings = raw["scenario"]
    catalogue_path = os.path.join(package, "materials.json")
    catalogue = _load_material_catalogue(catalogue_path)
    for kind, key in (
        ("plates", material_settings["plate_card"]),
        ("bullets", material_settings["bullet_card"]),
    ):
        if key not in catalogue.get(kind, {}):
            raise ValueError(
                f"unknown {kind[:-1]} card {key!r}; available: {sorted(catalogue.get(kind, {}))}"
            )
    material_settings["catalogue_path"] = catalogue_path
    eqp_cap_default = raw["limits"]["eqp_hardening_cap"]
    plate = _body_properties(
        material_settings["plate_card"],
        catalogue["plates"][material_settings["plate_card"]],
        eqp_hardening_cap=eqp_cap_default,
    )
    bullet = _body_properties(
        material_settings["bullet_card"],
        catalogue["bullets"][material_settings["bullet_card"]],
        eqp_hardening_cap=eqp_cap_default,
        rho_scale=float(scenario_settings["bullet_density_scale"]),
    )
    return MaterialProperties(plate=plate, bullet=bullet, c_wave=max(plate.c_wave, bullet.c_wave))


def _derive_mesh_request(
    raw: dict, explicit: set, properties: MaterialProperties
) -> tuple[ProjectileGeometry, MeshRequest]:
    """Validate mesh inputs, resolve zones and form projectile metadata."""
    geometry_settings = raw["geometry"]
    # Check before division; _validate sees only the finished Config.
    _finite("geometry", "h_divisor", geometry_settings["h_divisor"], positive=True)
    _finite("geometry", "bullet_r", geometry_settings["bullet_r"], positive=True)
    # Guard the cone-volume inputs before _projectile_geometry uses them;
    # _validate repeats the check on the finished Config.
    if geometry_settings["nose_type"] == "cone" and not (
        geometry_settings["tip_r"] is not None
        and geometry_settings["nose_len"] is not None
        and 0.0 < geometry_settings["tip_r"] < geometry_settings["bullet_r"]
        and geometry_settings["nose_len"] > 0.0
    ):
        raise ValueError(
            "geometry: a conical nose requires 0 < tip_r < bullet_r and "
            f"nose_len > 0; got tip_r={geometry_settings['tip_r']!r}, nose_len="
            f"{geometry_settings['nose_len']!r}, bullet_r={geometry_settings['bullet_r']!r}"
        )
    _finite("time", "cfl_safety", raw["time"]["cfl_safety"], positive=True)

    diameter = 2.0 * geometry_settings["bullet_r"]
    h_imp = diameter / geometry_settings["h_divisor"]
    h_far = 5.0 * h_imp
    _finite("geometry", "tilt_deg", geometry_settings["tilt_deg"])
    refinement_zones_abs = _resolve_bullets(geometry_settings, explicit)
    first_bullet = geometry_settings["bullets_zones"][0]
    tilt_rad = math.radians(first_bullet.tilt_deg)
    projectile = _projectile_geometry(GeometryConfig(**geometry_settings), properties.bullet.rho)

    # A flat nose has no apex and a cone is meshed to its point; both make
    # truncation meaningless, so the authored value is overridden to 0.
    tip_trunc = (
        0.0
        if (geometry_settings["flat_nose"] or geometry_settings["nose_type"] == "cone")
        else float(geometry_settings["tip_truncation"])
    )

    mesh_request = MeshRequest(
        projectile_diameter=diameter,
        h_impact_target=h_imp,
        h_far_target=h_far,
        target_dt_impact=raw["time"]["cfl_safety"] * h_imp / properties.c_wave,
        target_dt_far=raw["time"]["cfl_safety"] * h_far / properties.c_wave,
        tilt_rad=tilt_rad,
        bullet_axis_dir=first_bullet.axis_dir,
        refinement_zones=refinement_zones_abs,
        h_outer_plate=geometry_settings["h_outer_plate_factor"] * geometry_settings["plate_t"],
        tip_truncation=tip_trunc,
    )
    return projectile, mesh_request


@input_errors
def build_config(
    user_json: Path | str | None = None,
    *,
    advanced_json: Path | str | None = None,
    inputs: ConfigInput | None = None,
    fem_backend: str = "dolfiny",
) -> Config:
    """Resolve defaults, standard/advanced inputs, then IMPY_* overrides.

    Work on a copy of the input snapshot. Apply execution requirements
    before model presets, derive material and mesh quantities, then
    validate the frozen Config. Geometry and material presets fill only
    unspecified leaves; Taylor fixes friction to 0.05. Under MPI, C++ is
    mandatory and the base OpenMP budget is one per rank; an explicit
    Python request fails.

    Defaults reside in imppy/config_defaults.json. Mesh-dependent state
    belongs to the FEniCSx setup, not this pre-mesh configuration.
    """
    if inputs is not None and (user_json is not None or advanced_json is not None):
        raise ValueError("build_config takes input paths or a pre-native input snapshot, not both")
    inputs = ConfigInput.load(user_json, advanced_json=advanced_json) if inputs is None else inputs
    raw, explicit = deepcopy(inputs.raw), set(inputs.explicit)
    _inherit_controls(raw, explicit)
    _check_raw_types(raw)
    _resolve_execution_settings(raw, explicit)
    _resolve_assembly_preset(raw, explicit)
    _resolve_model_controls(raw)
    _resolve_geometry_and_material_presets(raw, explicit)
    package = os.path.dirname(os.path.abspath(__file__))
    properties = _derive_material_properties(raw, package)
    projectile, mesh_request = _derive_mesh_request(raw, explicit, properties)

    def runtime_source(name: str) -> str:
        key = ("runtime", name)
        if key in inputs.environment:
            return "environment"
        return "config file" if key in explicit else "default"

    cfg = Config(
        model=ModelConfig(**raw["model"]),
        limits=LimitsConfig(**raw["limits"]),
        time=TimeConfig(**raw["time"]),
        contact=ContactConfig(**raw["contact"]),
        distortion=DistortionConfig(**raw["distortion"]),
        regularization=RegularizationConfig(**raw["regularization"]),
        scenario=ScenarioConfig(**raw["scenario"]),
        geometry=GeometryConfig(**raw["geometry"]),
        assembly=AssemblyConfig(**raw["assembly"]),
        materials=MaterialsConfig(**raw["materials"]),
        properties=properties,
        projectile=projectile,
        mesh=mesh_request,
        output=OutputConfig(
            **dict(raw["output"], capture=_capture_pairs(raw["output"].get("capture", ())))
        ),
        debug=DebugConfig(**raw["debug"]),
        solvers=SolversConfig(**raw["solvers"]),
        kernels=KernelsConfig(**raw["kernels"]),
        parallel=ParallelConfig(**raw["parallel"]),
        thermal=ThermalConfig(**raw["thermal"]),
        runtime=RuntimeConfig(
            **raw["runtime"],
            gc_policy_source=runtime_source("gc_policy"),
            gc_refreeze_steps_source=runtime_source("gc_refreeze_steps"),
        ),
        provenance=Provenance(script_path=os.path.join(package, "driver.py"), src_dir=package),
    )
    _validate(cfg, fem_backend=fem_backend)
    validate_public(cfg)
    return cfg
