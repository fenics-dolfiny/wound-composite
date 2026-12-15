# Simulation output

Start with `run_status.json`. **Both completion statuses return exit code 0.**
Read the status and the checks before using the recorded values.

[First run](#reading-a-result) · [Status and exits](#run-status) · [Assessment codes](#assessment-codes) ·
[Stopped runs](#when-a-run-stops) · [Files](#run-files) ·
[Status fields](#status-fields) · [Histories](#histories-and-tables) ·
[Visualization](#visualization)

## Reading a result

<a id="read-a-result"></a>

### Inspect or plot a run

To inspect the [serial example](running.md#run-a-case), run

```sh
python -B -m imppy.tools.inspect_run results/serial
```

1. Read **Status**, **Accepted time [s]** and **Accepted steps** together
   with the [driver exit code](#run-status). Compare the last saved
   observation time with the accepted time. An abort can leave a gap.
2. Check **Energy account**, **Momentum account** and `stability_reasons`.
   Follow each [reason](#investigating-an-assessment-reason) to its measurement or missing
   data. If `passed=null` or `checked=false`, the check cannot establish a pass.
3. Even with `COMPLETED`, review the [reporting flags](#reporting-flags),
   [validity crossings](#model-validity-boundary), [model scope](#model-scope)
   and [coverage limits](#consistency-coverage). These leave the status unchanged.

The inspector exits 0 when it reads the report successfully. For an abort,
open `results/serial/run_status.json` directly to see `error` and
`terminal_failure`, which the inspector omits.

To plot the saved energy, contact and work histories with the container's
Matplotlib, run

```sh
python -B -m imppy.tools.inspect_run results/serial --plot results/serial/history --no-tex
```

`--plot STEM --no-tex` writes `STEM.pdf` and `STEM.png`. Missing values leave gaps.
`--tex` requires an external LaTeX installation.

## Run status

The driver publishes `INITIALIZING` before mesh and solver setup, then
replaces it with the final status. Both writes use atomic replacement.
Ignore any leftover `run_status.json.tmp`.

| Status                        | Driver exit                                                  | Meaning and next check                                                                                                                                                                                                             |
| ----------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `COMPLETED`                   | 0                                                            | Reached the requested end time (`time`). `energy.passed` and `momentum.passed` are true, energy coverage is complete and `stability_reasons` is empty.                                                                             |
| `COMPLETED_CHECKS_NOT_PASSED` | 0                                                            | Reached the end time with failed or incomplete checks. Look up each entry in [`stability_reasons`](#assessment-codes).                                                                                                             |
| `ABORTED_INTERRUPTED`         | [Depends on the stop](#stops-and-signals)                    | Stopped early. For `--wall-limit` or SIGTERM during stepping, review the checks up to the accepted time. For other interruptions, read `error` and `terminal_failure`.                                                             |
| `ABORTED_ERROR`               | 1                                                            | An exception during archiving, mesh generation or reading, setup, integration, periodic output or finalization stopped the run. Find `error` in [Errors and first actions](#errors-and-first-actions).                             |
| `ABORTED_OUTPUT`              | 1                                                            | Output closure, final diagnostics, status publication or console summary failed first. Check the [`*_error` fields](#error-and-cleanup-details).                                                                                   |
| `ABORTED_CLEANUP`             | 1                                                            | Serial mesh, thread-limit, stdout or fallback garbage collector cleanup failed first. Check the [`*_error` fields](#error-and-cleanup-details). Restoring garbage collection during normal finalization can cause `ABORTED_ERROR`. |
| `INITIALIZING`                | Depends on failure or signal, 1 for failed final publication | No final outcome or accepted progress in this marker. If the job ended, check stderr and [missing records](#missing-or-incomplete-status-records).                                                                                 |

An [MPI launcher](running.md#mpi-execution) or scheduler may return a
different code. For exit 1 or 2 without a status file, see
[startup rejections](#missing-or-incomplete-status-records).

### Find a response quantity

| Quantity                  | Where to look                                                                                                                                                                                                                                       |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Projectile velocity [m/s] | `projectile_mean_vel_z` in [`impact_monitor.txt`](#impact_monitortxt). This [population mean](#removed-material-and-projectile-averages) is absent from `history.jsonl`. A late value represents residual velocity only after the response settles. |
| Plate deflection [m]      | In the full monitor, `plate_probe_disp_z` at the fixed probe and `plate_max_disp_z` over target nodes.                                                                                                                                              |
| Removed mass [kg]         | [`removal`](#assessments-and-model-information) in `run_status.json`. Full mode also gives `removed_mass_damage`, `removed_mass_collapse` and `removed_mass_geometric` in [`energy_channels.txt`](#energy_channelstxt-and-plastic_work_by_bodycsv). |
| Fields                    | [Open `impact.vtkhdf`](#viewing-the-vtkhdf-file) in ParaView or PyVista.                                                                                                                                                                            |

## Assessment codes

<a id="terminal-assessment-fields"></a>

`stability_reasons` combines [`numerical_reasons`](#numerical-reasons),
[`timestep_reasons` and `energy.reasons`](#timestep-and-energy-reasons)
with [momentum and retained-cell findings](#reasons-added-to-the-combined-assessment).
Only this list changes the completion label. Removal alone adds no reason.
The [flags](#reporting-flags), [model scope](#model-scope) and
[consistency limits](#consistency-coverage) are separate.

### Investigating an assessment reason

Find the code below. **Measured** identifies a recorded value, **Setting**
a configured value above a reporting limit and **Missing** incomplete or
unavailable data. Use the family to choose a first check. Compare the
measured maximum and its coverage with the
[configured limits](configuration_reference.md#changing-safeguards-deliberately).

| Family     | First checks                                                                                                                                                                                                                                          |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Operator   | Check stiffness, damping, geometry and the [timestep limits](#timestep-selection-record). Test a shorter interval with the same acceptance rules.                                                                                                     |
| Contact    | Check [contact length and depth](#contact-measurements-and-thresholds), node ownership, topology changes and spring support. Separate penalty sensitivity from time resolution.                                                                       |
| Energy     | Compare [work](#energy-assessment), [impulse](#momentum-balance), removal and support reactions over the accepted interval.                                                                                                                           |
| Distortion | Locate the cells and check control work, removed mass, restoration and injection. For a pressure continuation, compare [`model_validity` channel `J`](#channel-meaning-and-coverage) with the [strong-compression limit](theory.md#model-boundaries). |
| Coverage   | Check for missing accepted state, samples or a card strain limit (`eqp_calibration_max`). Raising thresholds cannot supply these data.                                                                                                                |

Invalidating a failed trial can leave `ENERGY_ASSESSMENT_INCOMPLETE`,
`TIMESTEP_SEQUENCE_NOT_RECORDED` and `CONTACT_PAIR_STEP_NOT_CHECKED`.
Look for the original failure in [`error`](#errors-and-first-actions).

### Numerical reasons

Counts and maxima trigger a reason above zero unless a row specifies a
limit. The injection tolerance is 10⁻⁶ of initial kinetic energy. A
nonfinite diagnostic replaces its channel's code with
`NONFINITE_NUMERICAL_DIAGNOSTIC`.

| Code                                                                                                      | Kind     | Family     | Trigger                                                                                                                                                                                                                                                             |
| --------------------------------------------------------------------------------------------------------- | -------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MATERIAL_ELEMENT_BOUND_VIOLATION`, `COUPLED_CONSTRAINT_BOUND_VIOLATION`, `COUPLED_TOTAL_BOUND_VIOLATION` | Measured | Operator   | The element, constraint or combined contribution exceeded its comparison bound.                                                                                                                                                                                     |
| `CONTACT_TRANSITION_SECANT_ABOVE_TANGENT_BOUND`                                                           | Missing  | Coverage   | Capping a force-transition secant left incomplete comparison data.                                                                                                                                                                                                  |
| `CONTACT_GEOMETRY_ZERO_MOTION_FORCE_JUMP`                                                                 | Measured | Operator   | Contact force changed at zero measured configuration motion.                                                                                                                                                                                                        |
| `CONTACT_GEOMETRY_JACOBIAN_FAILURE`                                                                       | Measured | Operator   | Contact geometry derivative evaluation failed.                                                                                                                                                                                                                      |
| `CONTACT_PENETRATION_TARGET_EXCEEDED`                                                                     | Measured | Contact    | Run-wide maximum penetration exceeded 1.0 × `h_contact` (relative comparison tolerance 10⁻⁸).                                                                                                                                                                       |
| `CONTACT_DAMPING_ENERGY_INJECTION`                                                                        | Measured | Energy     | Positive contact-damping work exceeded the injection tolerance.                                                                                                                                                                                                     |
| `CONTACT_INACTIVE_PAIR_STORED_ENERGY`                                                                     | Measured | Contact    | An inactive contact pair retained positive stored spring energy.                                                                                                                                                                                                    |
| `CONTACT_REJECTED_PAIR_ENGAGED`                                                                           | Measured | Contact    | A rejected selection changed physical pair state or still engaged a pair.                                                                                                                                                                                           |
| `CONTACT_HYBRID_BOUND_VIOLATION`                                                                          | Measured | Contact    | Per-face reevaluation contradicted a search bound classified as certain.                                                                                                                                                                                            |
| `CONTACT_DEEP_CANDIDATE_UNRESOLVED`                                                                       | Missing  | Coverage   | Unresolved continuation excluded a deep, unloaded forward candidate. A loaded pair rejects the step.                                                                                                                                                                |
| `NONFINITE_NUMERICAL_DIAGNOSTIC`                                                                          | Measured | Varies     | A nonfinite value in operator, contact geometry, quality, damping, integrity, energy injection, distortion control, corner force, kinematic or rigid projection data. Integrity includes the run maximum of the pair offset (`max_initial_overlap_offset` per row). |
| `BULK_ENERGY_INJECTION`, `STRAIN_RATE_VISCOSITY_ENERGY_INJECTION`, `HOURGLASS_ENERGY_INJECTION`           | Measured | Energy     | The bulk-viscosity, strain-rate-viscosity or hourglass `energy_injection` total exceeded its tolerance.                                                                                                                                                             |
| `NONFINITE_NUMERICAL_DISSIPATION`                                                                         | Measured | Energy     | A numerical dissipation term is nonfinite.                                                                                                                                                                                                                          |
| `DC_IMPULSE_KE_INJECTION`                                                                                 | Measured | Distortion | A non-restoring impulse application gained kinetic energy, or the accumulated gain exceeded the injection tolerance.                                                                                                                                                |
| `DC_IMPULSE_SCREEN_MISS`                                                                                  | Measured | Distortion | The impulse-control activation screen missed a constraint.                                                                                                                                                                                                          |
| `DC_BARRIER_REGULARIZATION_ENGAGED`, `CORNER_FORCE_BARRIER_REGULARIZATION_ENGAGED`                        | Measured | Distortion | The stretch or corner-force barrier reached its numerical continuation floor.                                                                                                                                                                                       |
| `CORNER_FORCE_GEOMETRY_JACOBIAN_FAILURE`                                                                  | Measured | Distortion | A corner-force geometry derivative failed.                                                                                                                                                                                                                          |
| `CORNER_FORCE_CONSTRAINT_BOUND_VIOLATION`                                                                 | Measured | Operator   | The corner-force comparison bound was exceeded.                                                                                                                                                                                                                     |
| `CORNER_FORCE_DEGENERATE_CONTACT_GEOMETRY`                                                                | Measured | Distortion | Degenerate corner geometry was encountered.                                                                                                                                                                                                                         |
| `CORNER_FORCE_NON_INJECTION_MARGIN_EXCEEDED`                                                              | Measured | Distortion | The measured corner-force non-injection margin failed its tolerance.                                                                                                                                                                                                |
| `CORNER_FORCE_NON_INJECTION_MARGIN_NOT_MEASURED`                                                          | Missing  | Coverage   | Active corner force/storage has no usable non-injection margin.                                                                                                                                                                                                     |
| `HYPO_PRESSURE_CLAMP_ENGAGED`                                                                             | Measured | Distortion | The hypoelastic model without thermal expansion used mean-pressure continuation (`counts.pressure_regularization_steps>0`). Material hourglass control also counts eight-point pressures past this bound without holding them.                                      |
| `HYPER_PRESSURE_FLOOR_ENGAGED`                                                                            | Measured | Distortion | The multiplicative model used volume-potential continuation (`counts.pressure_regularization_steps>0`), with or without thermal expansion.                                                                                                                          |
| `KINEMATIC_CONTACT_KE_INJECTION`, `RIGID_PROJECTION_KE_INJECTION`                                         | Measured | Energy     | Rigid-contact arrest or rigid velocity projection gained kinetic energy beyond the injection tolerance.                                                                                                                                                             |
| `RIGID_PROJECTION_DISSIPATION_EXCEEDED`                                                                   | Measured | Energy     | Rigid-projection loss exceeded (`limits.report.energy_closure_tol` + 10⁻¹⁰ round-off allowance) × initial kinetic energy.                                                                                                                                           |

### Timestep and energy reasons

The driver stops on an unsuccessful impulse solve (`DC_IMPULSE_PGS_OVERFLOW`)
or a proposed step below the floor (`TIMESTEP_BELOW_CONFIGURED_FLOOR`).
Both rejections appear in `error` before the driver can report a reason code.

| Code                                                                          | Kind     | Family   | Trigger                                                                                                                                 |
| ----------------------------------------------------------------------------- | -------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `TIME_STEP_STABILITY_LIMIT_EXCEEDED`                                          | Setting  | Operator | `time.cfl_safety` exceeds `limits.report.stability_cfl_max` (relative tolerance 10⁻¹²). This reporting limit leaves the step unchanged. |
| `CONTACT_PAIR_STEP_NOT_CHECKED`, `TIMESTEP_SEQUENCE_NOT_RECORDED`             | Missing  | Coverage | Accepted contact-interval coverage, or step-sequence data, is incomplete.                                                               |
| `ENERGY_BALANCE_NONFINITE`                                                    | Measured | Energy   | An assessed energy term is nonfinite.                                                                                                   |
| `SAMPLED_ENERGY_DRIFT_LIMIT_EXCEEDED`, `WORK_BALANCE_RESIDUAL_LIMIT_EXCEEDED` | Measured | Energy   | Sampled total-energy drift or closed-level work residual exceeded `limits.report.energy_closure_tol`.                                   |
| `ENERGY_ASSESSMENT_INCOMPLETE`                                                | Missing  | Coverage | Energy reference, samples, accepted endpoint or closed-level coverage is incomplete.                                                    |

### Reasons added to the combined assessment

| Code                                    | Kind     | Family     | Trigger                                                                                        |
| --------------------------------------- | -------- | ---------- | ---------------------------------------------------------------------------------------------- |
| `MOMENTUM_BALANCE_EXCEEDED`             | Measured | Energy     | A checked momentum residual exceeded its absolute tolerance or used nonfinite or invalid data. |
| `BULLET_FOLD_NOT_CONFIRMED_RETAINED`    | Measured | Distortion | Attempted exact-fold removal did not confirm a removable fold.                                 |
| `BULLET_CELL_CHECK_NOT_PASSED_RETAINED` | Measured | Distortion | The projectile-fold rule retained undecided or below-margin projectile geometry.               |

### Reporting flags

| Code                                    | Trigger                                                                                                                                                                                                       |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CONTACT_STEP_RESOLUTION_FLAG_EXCEEDED` | The [accepted interval ratio](#accepted-contact-interval) exceeded `limits.report.stability_contact_cfl_max`.                                                                                                 |
| `MODEL_VALIDITY_ENVELOPE_EXCEEDED`      | A [monitored channel](#model-validity-boundary) crossed its limit during the accepted steps.                                                                                                                  |
| `CONTACT_ONSET_DEPTH_EXCEEDED`          | [Onset depth](#contact-measurements-and-thresholds) exceeded `limits.report.pen_target_fraction` × `h_contact` with `contact_quality.checked=true`.                                                           |
| `CONTACT_INVALID_CANDIDATE_REJECTED`    | Nonfinite or malformed geometry excluded an unloaded candidate, leaving that node unevaluated for the step (`contact_quality.candidates_rejected`, only with accepted state). A loaded pair rejects the step. |

### Assessments at completion

<a id="known-continuation-and-assessment-limits"></a>

- **Energy drift or work residual.** Read both maxima and their times in
  [`energy`](#energy-assessment). Compare smaller `--maximum-dt` values
  at the same end time to check sensitivity to step size.
- **Retained cells.** A [`BULLET_*` reason](#projectile-fold-check-counts)
  can indicate retained geometry below `limits.abort.cell_jacobian_min`,
  including folds or inversions. Mass and work balances cannot detect that
  bias. The fold rule substitutes for failure or remeshing. With
  `erosion.geometric.bodies="both"`, geometric erosion removes cells
  confirmed below `erosion.geometric.j_min`. Any remaining cell must pass
  the whole-cell check or the run stops.
- **Removal.** [`removal`](#assessments-and-model-information) counts
  damage, collapse, geometric and confirmed-fold removal. The last three
  can remove material before failure. Changing a rule, tolerance or
  iteration limit changes the numerical model.
- **Contact search.** Some [searches](theory.md#nodal-penalty-contact)
  reject a closest point they cannot guarantee. Ordinary candidate search
  uses its best point without affecting status.

### Model scope

`model_scope` reports the configured laws, approximations and omissions.
Check the energy, removal and control records to see which acted. In these
codes, `PLATE` denotes target material and `CORE` and `BULLET` denote
projectile material.

| Code                                                                        | Selection and meaning                                                                                                                                                                                                         |
| --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CONDUCTION_LATENT_HEAT_DISABLED`                                           | Thermal evolution with expansion (`model.thermal.dilatation=true`), without conduction or latent heat.                                                                                                                        |
| `THERMAL_EXPANSION_CONDUCTION_LATENT_HEAT_DISABLED`                         | Adiabatic heating without expansion, conduction or latent heat.                                                                                                                                                               |
| `FRICTION_VISCOUS_HEAT_NOT_TRANSFERRED`                                     | Thermal evolution excludes heating by friction and numerical viscosity.                                                                                                                                                       |
| `FIRST_ORDER_SPLIT_THERMOMECHANICAL_COUPLING`                               | With thermal expansion, thermal and mechanical updates use a first-order split. All thermal runs lag the temperature in the material return.                                                                                  |
| `HYPOELASTIC_DEVIATOR_ENERGY_APPROXIMATE`                                   | With thermal expansion, hypoelastic deviatoric stored energy is approximate, as are all hypoelastic stored energies.                                                                                                          |
| `MELT_AS_DAMAGE_SURROGATE`                                                  | With `model.thermal.enable=true` and `model.thermal.melt_treatment="damage"`, melting degrades strength through damage, without liquid mechanics or latent heat.                                                              |
| `THERMOMECHANICAL_COUPLING_DISABLED`                                        | `model.thermal.enable=false` disables thermal evolution.                                                                                                                                                                      |
| `FRACTURE_OR_DELETION_DISABLED`                                             | `model.damage.enable` or `erosion.element_deletion.enable` is false (not reported for the Taylor case).                                                                                                                       |
| `FRACTURE_MODEL_NONE_PLATE`, `FRACTURE_MODEL_NONE_CORE`                     | Damage is on but the card declares no fracture law for the body. The plate code excludes the Taylor anvil. The core code excludes rigid projectiles and `model.damage.bullet=false`.                                          |
| `BULLET_DAMAGE_DISABLED_BY_CONFIGURATION`                                   | Damage is enabled and `model.damage.bullet=false` for a deformable projectile.                                                                                                                                                |
| `STRAIN_RATE_VISCOSITY_ACTIVE`                                              | `regularization.strain_rate_viscosity.enable` with positive `c1` or `c2` enables mesh-scaled strain-rate viscosity.                                                                                                           |
| `FORCE_DISTORTION_CONTROL`                                                  | `distortion.dc_mode="force"`.                                                                                                                                                                                                 |
| `PLATE_GEOMETRIC_EROSION_CONFIGURED`, `BULLET_GEOMETRIC_EROSION_CONFIGURED` | `erosion.geometric.enable` for the body named in `erosion.geometric.bodies`.                                                                                                                                                  |
| `WHOLE_CELL_IMPULSE_CORRECTION`                                             | With impulse control, `distortion.dc_cell` applies a whole-cell mass-metric admissibility correction recorded in `distortion_control_work`.                                                                                   |
| `FAILED_POINT_COUNT_DELETION`                                               | With `erosion.element_deletion.enable=true`, a numeric `erosion.element_deletion.min_failed_points` deletes a cell once that many points fail, including any unfailed points. For one point per cell, 1 and `"all"` coincide. |
| `RETAINED_DELETED_INERTIA`                                                  | Element deletion, collapse deletion or geometric removal can leave numerical nodal inertia (`orphan_kinetic_energy`, `orphan_node_count`).                                                                                    |
| `VISCOUS_HOURGLASS_CONTROL`                                                 | `regularization.hourglass_control="viscous"` uses the fixed coefficient 0.1.                                                                                                                                                  |
| `WEDGE_VISCOUS_HOURGLASS_CONTROL`                                           | With `"physical"` or `"material"` hourglass control, wedges use viscous stabilization.                                                                                                                                        |
| `HOURGLASS_SATURATION_DECOUPLED_FROM_MEAN_STRESS`                           | With `"physical"`, hourglass yield saturation is independent of mean material stress.                                                                                                                                         |
| `HOURGLASS_DISSIPATION_NOT_IN_MATERIAL_STATE`                               | With `"physical"`, hourglass plastic work leaves material heat, strain and damage unchanged.                                                                                                                                  |
| `HOURGLASS_SKEW_SENSITIVE`                                                  | With `"physical"` or `"material"`, element skew affects the hourglass response.                                                                                                                                               |
| `MATERIAL_HOURGLASS_AT_GAUSS_POINTS`                                        | `"material"` evaluates the material at eight points per controlled hexahedron.                                                                                                                                                |
| `HOURGLASS_PLANE_STRESS_LEAK_COMBINED_PLASTIC`                              | With `"material"`, the six enhanced modes meet plane-stress conditions only approximately in combined plastic states.                                                                                                         |
| `NUMERICAL_REMOVAL_CONFIGURED`                                              | Collapse deletion, geometric erosion or confirmed-fold removal is configured.                                                                                                                                                 |
| `BULLET_REMOVAL_WITHOUT_FAILURE_MODEL_CONFIGURED`                           | A deformable projectile has collapse deletion, geometric erosion or confirmed-fold removal without an active complete fracture law.                                                                                           |
| `PROJECTILE_FOLD_RULE_INACTIVE`                                             | Outside the Taylor case, a deformable projectile has neither confirmed-fold removal nor geometric erosion. A failed whole-cell check stops the run.                                                                           |

### Consistency coverage

With corner force (`distortion.corner_force.enable`) or composite step
control (`time.dt_composite.enable`), the geometric contact rows are
estimates. `consistency_limitations` reports
`CONTACT_GEOMETRIC_ROWS_NOT_UPPER_BOUNDS`. The operator, energy and contact
checks still run. For limits common to all runs, see [When a run stops](#when-a-run-stops)
and [Model boundaries](theory.md#model-boundaries).

## When a run stops

Open `run_status.json`. Check [`error` and the last accepted step](#accepted-endpoint-and-state),
then any [constraint failure](#constraint-solve-rejection-codes) or
[cleanup error](#error-and-cleanup-details). If the record is missing or
still says `INITIALIZING`, check [stderr and the job exit](#missing-or-incomplete-status-records).
Output files contain observations only. A stopped run must restart from the beginning.

### Errors and first actions

<a id="when-a-run-aborts"></a>

| Error or rejection                                                                 | First check                                                                                                                                                                                                                                                                                               |
| ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CPU or affinity rejection before output                                            | Match [rank slots and bindings](running.md#mpi-execution) and serial `execution.threads` to the allocation.                                                                                                                                                                                               |
| Output, HDF5 or disk error                                                         | Check the destination, capacity and permissions. Treat interrupted writes as incomplete.                                                                                                                                                                                                                  |
| `cell certificate: …` before stepping                                              | Correct the undeformed mesh. A cell failed the whole-cell check.                                                                                                                                                                                                                                          |
| Whole-cell trial refused                                                           | Read the element, `min_sample`, `min_ratio` and outcome of the [trial endpoint check](#conditions-that-stop-a-run). Passing material-point limits alone cannot establish injectivity.                                                                                                                     |
| `material trial violates the original GP collapse limits`                          | Compare the global minima with `J_min` (`limits.abort.j_gp_abort`, separate from the constitutive floor) and `sigma_min_limit` (`limits.abort.sigma_gp_abort`). Earlier [validity crossings](#model-validity-boundary) and saved frames suggest locations. The error gives none.                          |
| Element-average determinant violates the collapse limit                            | Compare the rejected interval against `limits.abort.j_abort_min`.                                                                                                                                                                                                                                         |
| Timestep below configured floor                                                    | `derived timestep is below the configured floor` gives no values. `fresh coupled material/contact/control timestep is unusable` gives `proposed`, `live_cap`, `floor`, `lambda` and `damping_rate`. Compare startup and recorded stiffness and damping. Changing `time.dt_min_factor` changes acceptance. |
| Work residual limit reached                                                        | The closed work-split residual magnitude reached `time.dt_composite.work_residual_limit`. A shorter next step cannot change the recorded residual.                                                                                                                                                        |
| Constitutive trial refused, material transaction refused or nonfinite trial fields | Inspect the material error and accepted steps.                                                                                                                                                                                                                                                            |
| Removal event or initial constitutive commit failure                               | Find the update on the console (`ABORT_TRANSACTION` for initial failures) and read the inner exception.                                                                                                                                                                                                   |
| Post-DC KIN feasibility refused                                                    | Distortion and rigid-contact conditions conflict. Check the constraint residual and detail.                                                                                                                                                                                                               |
| DC/KIN solve code such as `RuntimeError: DC: DC_CELL_NO_PROGRESS`                  | Check the [constraint code](#constraint-solve-rejection-codes) and residual. The numerical correction failed.                                                                                                                                                                                             |
| Melt-treatment abort                                                               | Check the card temperature and [thermal model](#conditions-that-stop-a-run).                                                                                                                                                                                                                              |

Read runtime tags inside `error` with their accompanying detail. Contact
tags include `CONTACT_FEATURE_INVALID`, `CONTACT_CLOSEST_POINT_UNVERIFIED`
and `CONTACT_FRICTION_TRANSPORT_UNRESOLVED`. Thermal tags include
`THERMAL_MELT_UNSUPPORTED`, `THERMAL_RANGE_UNSUPPORTED`,
`THERMAL_SOLVE_FAILED`, `THERMAL_CAPACITY_INVALID` and
`HYPO_THERMAL_PRESSURE_FLOOR`.

### Conditions that stop a run

<a id="main-conditions-that-stop-a-run"></a>

Geometry, material and solver checks apply even after the driver accepts
the configuration. The order matters for cell removal.

**Whole-cell geometry**

1. Whole-cell impulse correction (`distortion.dc_cell=true`) acts first.
   If no admissible endpoint is found within `solvers.dc.max_sweeps` or
   `solvers.dc.cell_max_passes`, the step fails. Check the accepted time
   and `DC` details such as the largest projected residual.
2. The whole-cell check tests the full map. Geometric removal
   (`erosion.geometric`) acts here, as does the automatic
   [projectile-fold rule](configuration_reference.md#projectile-fold-rule)
   with plate-only geometric removal. The rule retains unconfirmed or
   undecided folds and adds a [reason](#assessments-at-completion).
   Without a correction or applicable rule, a failed map stops the run,
   including with DC off or `distortion.dc_cell=false`.
3. Collapse deletion (`erosion.collapse_deletion.enable=true`) acts too
   late to resolve a failed map. If material-point det(F) falls below
   `limits.abort.j_gp_abort` or the smallest singular stretch below
   `limits.abort.sigma_gp_abort`, the step fails unless collapse deletion
   takes the cell. Check local mesh resolution and distortion control
   for that body.

The force barrier (`distortion.dc_mode="force"`) applies no force if all
point stretches stay at or above `distortion.dc_r_act`. A corner can still
fail. With one-point integration (`model.irs_order=0`), a valid single
point likewise leaves the full map unchecked until the whole-cell test.

To assess sensitivity, compare with standard integration. For `viscous`
or `physical` control, compare `shares.algorithmic.hourglass` with
`internal_work` in `history.jsonl`. With `material` control, the share
covers only viscous wedges. HEX8 stabilization enters `internal_work`,
and `material_hg_work_corr` in `impact_monitor.txt` measures returned-force
minus material-point work.

**Contact geometry**

- The nearest gap can be undefined when the nearest edge or vertex lacks
  a feature direction, or a retained excluded face lies closer than the
  loaded pair's face. A farther face alone cannot establish the gap.
  Check the reported feature, local deformation and removal, including
  projectile faces under reverse ownership.
- With `contact.role="plate_slave"`, a target node inside the projectile
  can have an opening gap to a face buried by self-overlap. The query requires a
  guaranteed nearest exposed facet interior. Otherwise the step fails,
  typically with `no exposed original facet contains the nearest point`.
  Positive cell Jacobians permit overlap. The [exposed-boundary check](theory.md#nodal-penalty-contact)
  lacks self-contact, general intersections, new intersection edges and
  exposed-face edge or vertex queries.

**Melting**

At the card's melt temperature, an active point triggers
`THERMAL_MELT_UNSUPPORTED` under the default `model.thermal.melt_treatment="abort"`.
The solid surrogate `melt_treatment="damage"` raises degradation to 1 with
element deletion enabled or 0.99 without it. It adds
`MELT_AS_DAMAGE_SURROGATE` to `model_scope` and requires
`model.damage.enable=true`, damage enabled and a complete fracture model
on each evolving body.

### Constraint-solve rejection codes

Even when `error` says only `RuntimeError: KIN`, inspect
`terminal_failure.constraint_failure`. When available it names the family
(DC for distortion control, KIN for rigid-contact velocity control),
the code with any qualifiers, and the residuals or failing quantity.

| Code                                              | Trigger                                                                                                                                                                                                                                                            |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `DC_INVALID_OPERATOR`, `KIN_INVALID_OPERATOR`     | Distortion or rigid-contact operator or inertia is invalid for the required projection.                                                                                                                                                                            |
| `DC_PGS_NONCONVERGED`, `KIN_PGS_NONCONVERGED`     | The projected Gauss–Seidel distortion or rigid-contact constraint solve did not meet its residual tolerance.                                                                                                                                                       |
| `DC_CELL_NONCONVERGED`                            | Whole-cell correction reached its pass limit.                                                                                                                                                                                                                      |
| `DC_CELL_NO_PROGRESS`                             | The endpoint check failed and no constraint can be added.                                                                                                                                                                                                          |
| `DC_CELL_FAILURE`                                 | Whole-cell check or constraint construction failed. Look for `DC_CELL_UNRESOLVED` (undecided check), `DC_CELL_PINNED` (no movable correction), `DC_CELL_INVALID_VIOLATION_POINT` (invalid constraint geometry) or `DC_CELL_NO_PROGRESS` (no finite stronger rate). |
| `DC_SOLVE_FAILURE`                                | The distortion solve raised an error. Read its detail.                                                                                                                                                                                                             |
| `DC_NONFINITE_VELOCITY`, `KIN_NONFINITE_VELOCITY` | Distortion-corrected or rigid-contact velocity is nonfinite.                                                                                                                                                                                                       |
| `KIN_DC_INCOMPATIBLE`                             | Distortion correction leaves the rigid-contact feasibility condition unsatisfied.                                                                                                                                                                                  |

### Stops and signals

For batch launches, see [Time limits and stops](running.md#time-limits-and-stops).
The timing and recipient of a signal determine what the driver saves.

| Stop                                                                                                 | Driver exit                                                | Record or `error`                                                                                                                                        | Console JSON in `full` mode            |
| ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| `--wall-limit` reached since startup, including setup, checked before each step                      | 124                                                        | Complete (`StopRequested: wall-clock limit reached`)                                                                                                     | Yes                                    |
| SIGTERM during stepping                                                                              | 143                                                        | Complete (`StopRequested: SIGTERM received`)                                                                                                             | Yes                                    |
| SIGTERM to `mpirun`, including a scheduler process-group signal                                      | Launcher-dependent, possibly 1 even with a complete record | Complete if every rank finishes before the launcher kills it. Otherwise as for SIGKILL.                                                                  | Uncertain                              |
| SIGTERM between startup marker and stepping, or Ctrl-C (SIGINT) between marker and final observation | 143 or 130 respectively                                    | Serial keeps the accepted time with `state_available=false` (`TerminationSignal: SIGTERM received` or `KeyboardInterrupt: `). MPI leaves `INITIALIZING`. | Serial only, with traceback for Ctrl-C |
| Earlier SIGTERM or Ctrl-C during imports, configuration or checks                                    | 143 or 130 respectively                                    | No directory, a directory without status or only `INITIALIZING`                                                                                          | No                                     |
| SIGKILL or out-of-memory kill                                                                        | Outside IMPPY                                              | Last published status, usually `INITIALIZING`, or none before first publication                                                                          | No                                     |

**Coordinated stops.** `--wall-limit` and SIGTERM during stepping stop all
ranks at the same step boundary. The record includes the completion fields
except `numerical_execution`, plus `error` and the `accepted_*` endpoint.
As on completion, the final history row and optional VTK frame replace
any periodic observation at that step.

**Other failures.** Without a final observation, files can end before
`accepted_time`. A failed periodic write may leave a history row without
its frame. Event comments can describe a later rejected attempt. Fields
cover accepted states only. For more detail, reduce `output.mon_every`
or record each accepted interval with `debug.timestep_terms=true`.

**Signal timing.** Native calls and meshing can delay handling until Python
regains control. After the terminal observation, finalization ignores
SIGTERM. Ctrl-C leaves the last published status, if any. A `SystemExit`
other than `TerminationSignal` follows Ctrl-C recording rules with its own
exit code, or 2 for an empty or zero code or under MPI.

### Missing or incomplete status records

Check stderr first. Rejections before `INITIALIZING` leave no new status.

| Exit | Possible cause                                                                                                                                                                         | What remains                                                                                                                                                                                    |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2    | Invalid option, configuration, `IMPY_*` name or override, `OMP_WAIT_POLICY`, MPI rank count or `parallel.use_mpi` mismatch, or output inside `imppy/` with source archiving enabled    | No run directory. Option errors print usage. Configuration errors print `configuration rejected: …`, or raise and exit 1 with `--traceback`.                                                    |
| 1    | Failed solver capability, serial affinity or thread (`execution.threads`) check, MPI resource rejection, malformed `IMPY_CONTACT_REPLY_POOL`, existing or uncreatable output directory | Python traceback. Existing directories stay unchanged. A failure just after creation leaves a new directory without status. MPI resource errors begin `parallel.use_mpi resource admission: …`. |

**MPI failures.** Exit 2 with a new run directory can indicate an exception
in a native call containing MPI operations or mesh-communicator cleanup.
Native MPI transport errors use their MPI status. Either can leave only
`INITIALIZING`. Before publication the ranks agree on final preparation
(`status_preparation_error`), stdout restoration (`stdout_cleanup_error`)
and conversion of reduced results (`momentum_error`). If stdout restoration
fails after a startup error, Python adds a note to the first exception.

**Publication.** A failed write leaves the previous published status.
Full console mode may still show `status_publication_error`. If final
console output fails, the ranks agree on `console_error` and the driver
tries to publish the update. Both preserve earlier errors. Atomic replacement
protects only the published status here. Histories and VTK writes can be
incomplete and storage durability is never guaranteed.

**Tracebacks.** Python prints one for ordinary errors and Ctrl-C, and skips
it for coordinated stops and `SystemExit`. MPI ranks and the launcher may
print extra copies.

## Run files

The driver creates a new `--output` directory. Standard mode
(`output.console="standard"`, the default) and full mode run the same
checks. Full mode adds monitor columns, detailed console output and a
final JSON summary. [Python `RunOutput`](python_api.md#write-histories-and-fields)
alone writes observations without the driver's final status or assessments
([API details](configuration_reference.md#python-api-and-execution-flow)).

| File                       | Contents                                                                                          |
| -------------------------- | ------------------------------------------------------------------------------------------------- |
| `run_status.json`          | [Status, accepted endpoint and checks](#status-fields).                                           |
| `run_setup.json`           | [Resolved settings and setup](#run-setup-keys).                                                   |
| `materials.json`           | Copy of the material catalogue supplying the cards.                                               |
| `mesh.msh`                 | Generated reference mesh. For a supplied mesh, see its path in `run_setup.json`.                  |
| `history.jsonl`            | One [JSON object](#json-history-fields) per monitor observation.                                  |
| `impact_monitor.txt`       | [Motion, contact and energy](#impact_monitortxt) in CSV rows interleaved with `#` event comments. |
| `plastic_work_by_body.csv` | [Plastic work by body and total](#energy_channelstxt-and-plastic_work_by_bodycsv).                |

| Additional file                                                          | When written                                                                                                                                     |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`impact.vtkhdf`](#visualization)                                        | `output.vtk.enable=true`                                                                                                                         |
| `imppy/`                                                                 | `output.archive_sources=true` (default). Package sources, data, driver, capture helpers in `imppy/tools/`, licence and notices.                  |
| `effective_config.json`                                                  | `output.console="full"`. Standalone copy of `config` from `run_setup.json`.                                                                      |
| [`energy_channels.txt`](#energy_channelstxt-and-plastic_work_by_bodycsv) | `output.console="full"`. Detailed energy, removed mass and contact area.                                                                         |
| [`bushing_loads.npz`](#bushing-load-file)                                | `--bushing-loads` on an assembly target                                                                                                          |
| [`plastic_cells_rank<R>.npz`](#per-cell-plastic-work)                    | `output.plastic_cells=true`                                                                                                                      |
| [`timestep_terms.jsonl`](#per-step-timestep-trace)                       | `debug.timestep_terms=true`                                                                                                                      |
| [`event_timers_rank<RRR>.npz`](#event-timing)                            | `debug.event_timers>0`                                                                                                                           |
| `contact_record_rank<R>.npz`                                             | `debug.contact_diagnostics=true`. One per rank, with [internal row kinds and widths](../../imppy/contact/record.py) and no public column schema. |

Contact records refresh every 500 consumed contact steps and on successful
closure. An abort may leave an older record. In serial, `contact.role="plate_slave"`
can add up to 48 `selection_snapshot_*_rank<R>.npz` files.
[`debug.capture`](configuration_reference.md#contact-capture-files) adds capture dumps.

Before sharing, check the setup for local paths and the archive for local
edits and added sources. The archive skips native binaries, build records,
hidden files and symlinks. If archiving is off, keep the matching source.

### Run setup keys

`run_setup.json` first accompanies the input archive. After solver setup,
the driver adds `mesh_partition`, `material_regions` and `probes` by atomic
replacement. An interrupted rewrite leaves the initial record in place.
Ignore `run_setup.json.tmp`. The resolved `config` uses
[internal names](configuration_index.md#input-names-and-the-library-api)
and cannot serve as an input template.

| Key                                                                    | Contents                                                                                                                                                                                                                    |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config`, `configuration_files`                                        | Resolved configuration and the input files read.                                                                                                                                                                            |
| `command_line`                                                         | Requested `maximum_dt` [s], `mesh_size` [m] and `wall_limit` [s] (null when omitted), `mesh_source` (`provided` or `generated`) and the resolved `fixed_boundary`. `bushing_loads` is present and true only when requested. |
| `mesh`, `mesh_partition`, `material_regions`                           | Mesh path, partition method, edge option, worker loads and Gmsh volume-tag mapping to region names.                                                                                                                         |
| `impact_boundary`, `clamped_boundaries`                                | Boundary groups of the impact face and of the supports.                                                                                                                                                                     |
| `projectile_fold_rule`                                                 | `raw`, `resolved` and `source` values and `whole_cell_check` with [counts](#projectile-fold-check-counts) initially null.                                                                                                   |
| `field_time_levels`, `projection_semantics`, `probes`, `geometry_note` | Displacement, staggered velocity and contact times, nodal projection rule, `plate_probe_disp_z` and `mean_probe_eqv_plast_strain` definitions and a note on hemisphere meshing.                                             |
| `versions`                                                             | Python, DOLFINx, dolfiny, Basix and Gmsh versions.                                                                                                                                                                          |
| `archived_sources`, `source_archive_enabled`, `source_license`         | Archived files, whether sources were copied and the licence for first-party IMPPY code. Bundled components retain their own notices.                                                                                        |
| `backend`, `failure_handling`                                          | Fixed CLI values `"gmsh-dolfiny"` and `"invalidate"`.                                                                                                                                                                       |

### Bushing load file

Use `--bushing-loads` on an assembly to record the net load and motion of
each bushing in `bushing_loads.npz`. The option is off by default.
The driver groups flange and shaft cells by their reference centroids and
the configured flange radius. `bushing_0`, `bushing_1`, … follow
`geometry.assembly.centers`. Prescribed motion hides support reactions,
so the recorder rejects constrained bushing nodes.

**Check the recording first.** The driver writes the archive during cleanup.
Compare `metadata.status` (`completed`, `interrupted` or `aborted`) with
`run_status.json`, and `recorded_steps` with `accepted_steps` if observation
failed. A stop before step one can leave an empty history. A hard kill or
failed recorder setup can leave no file. For [scripted archives](python_api.md#replay-a-saved-history),
the caller supplies `status` and `accepted_steps`.

**Read the loads.** For a summary and one CSV per bushing, run
`python -B -m imppy.tools.bushing_loads FILE --csv DIR`.
With NumPy, `imppy.loads` can average the forces and moments over a new
time grid.

```python
import numpy as np
from imppy.loads import BushingLoads

loads = BushingLoads.read("results/assembly/bushing_loads.npz")
if loads.metadata.get("status") != "completed" or not len(loads.time):
    raise ValueError("Check the recording status and load history before transfer")
edges = np.linspace(loads.lower[0], loads.upper[-1], 101)
force, moment = loads.resample(edges, points=loads.reference_centre)
```

A grid covering every interval preserves both impulses. Cropping keeps
only the overlap. Without `points`, moments follow the moving centres.
For a fixed receiving vertex, express its position in the source frame.
The reader shifts each angular impulse by the lever arm crossed with the
linear impulse before averaging. A translation assumes parallel axes.

The [file example](../../demo/coupling/core_from_loads.py) pairs centres
with a receiving core layout using `loads.match`.
`imppy.loads.assign_vertex_values` fills continuous vector P1 fields in
DOLFINx. Missing or ambiguous matches leave the field unchanged.
For live use, [record accepted steps](python_api.md#read-loads-at-each-step)
with `imppy.coupling.BushingLoads` or [pass loads to the core](python_api.md#send-loads-to-the-core-live).

**Interpret the impulses.** Each accepted update sums nodal velocity changes
weighted by the bushing cells' numerical mass contributions. The sum is
linear impulse. Its first moment about the current centre of mass gives
angular impulse. Both include numerical corrections and combine interfaces.

**Check removal before transferring a load.** Retained inertia includes
detached material. The resulting history can differ from the load on the
intact bushing. Changing mass alone contributes no impulse here. At zero
numerical mass, the load is zero and the reference centre and identity
rotation are placeholders.

For `N` recorded increments and `B` bushings, vectors have three components
and tensors are 3 × 3. Components use the source model's global axes.

| Array                                                     | Shape                           | Unit         | Meaning                                                                                                            |
| --------------------------------------------------------- | ------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------ |
| `format`, `version`                                       | Scalars                         | —            | The IMPPY reader and CSV exporter require `format="bushing-loads"` and `version=2`.                                |
| `names`                                                   | B                               | —            | Bushing identifiers.                                                                                               |
| `reference_centre`, `reference_mass`, `reference_inertia` | B vectors, scalars, tensors     | m, kg, kg m² | Initial centre of mass, numerical mass and inertia about that centre.                                              |
| `axis`                                                    | B vectors                       | —            | Initial unit axis, +z by default.                                                                                  |
| `time`, `lower`, `upper`                                  | N                               | s            | Update time and the velocity half steps that bound its impulse. The first interval starts at zero for a fresh run. |
| `impulse`, `angular_impulse`                              | N × B vectors                   | N s, N m s   | Linear and angular impulses. Divide by `upper - lower` for mean force and moment.                                  |
| `centre`, `mass`, `inertia`                               | N × B vectors, scalars, tensors | m, kg, kg m² | Centre and lumped inertia at the update, with the tensor taken about the centre.                                   |
| `rotation`, `nonrigid_displacement`                       | N × B tensors, scalars          | —, m         | Best rigid rotation from the reference positions and mass-weighted root mean square distance from that fit.        |
| `velocity`, `angular_velocity`                            | N × B vectors                   | m/s, rad/s   | Centre velocity and least-squares rigid angular velocity after the update.                                         |
| `kinetic_energy`, `nonrigid_kinetic_energy`               | N × B                           | J            | Total after the update and the share beyond rigid motion.                                                          |
| `removed_mass`                                            | N × B                           | kg           | Startup mass of cells removed by the accepted endpoint.                                                            |
| `metadata`                                                | JSON text                       | —            | Frame, units, definitions, case information and recording status.                                                  |

## Status fields

Fields in `run_status.json` depend on how far the run got. A missing key
differs from a recorded `null`.

### Accepted endpoint and state

| Key                                                      | Meaning                                                                                                                        |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `status`                                                 | [Run outcome](#run-status).                                                                                                    |
| `time`, `steps`                                          | Accepted time [s] and step count.                                                                                              |
| `accepted_time`, `accepted_steps`, `accepted_dt`         | Accepted endpoint time [s], step count and interval [s], present with `error`.                                                 |
| `attempted_time`, `attempted_step`, `terminal_failure`   | The failed attempt and its diagnostics, when available. `terminal_failure.operation` is `advance`, `finish` or `interruption`. |
| `state_available`, `state_committed`, `failure_handling` | Whether the state is usable and accepted. The fixed policy `"invalidate"` invalidates the current state on step failure.       |
| `elements`, `vertices`, `visualization`                  | Global cell and vertex counts, and the `impact.vtkhdf` path (null when VTK output is disabled).                                |
| `underintegrated_cells_present`                          | Presence of one-point HEX/WEDGE cells, available with accepted state.                                                          |
| `backend`                                                | `"gmsh-dolfiny"`, as in `run_setup.json`.                                                                                      |

- Without a successful terminal observation, `steps`, `elements`, `vertices`
  and `visualization` are absent. Read `accepted_steps`. Coordinated stops
  keep these fields, as can later output or cleanup failures.
- If the solver was never created, the record also omits `energy`,
  `step_growth`, `accepted_contact_step`, `timestep_reasons`,
  `stability_reasons`, `reporting_flags`, `model_scope`,
  `consistency_limitations` and `numerical_assessment_scope`.

### Assessments and model information

| Key                                                          | What to look up                                                                                                                                                      |
| ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `energy`, `momentum`                                         | Coverage (`checked`) and result (`passed`) for [energy](#energy-assessment) and [momentum](#momentum-balance). A pass can survive a later output or cleanup failure. |
| `numerical_reasons`, `timestep_reasons`, `stability_reasons` | [Codes](#assessment-codes) for measured findings requiring accepted state, timestep findings and the combined assessment.                                            |
| `reporting_flags`, `model_scope`, `consistency_limitations`  | [Advisories](#reporting-flags), [model choices](#model-scope) and [mathematical limits](#consistency-coverage).                                                      |
| `model_validity`                                             | [Deformation and plastic-strain crossings](#model-validity-boundary).                                                                                                |
| `stability_operator`, `step_growth`                          | [Bounds, interval changes and growth](#step-selection-and-growth).                                                                                                   |
| `accepted_contact_step`, `contact_quality`                   | [Interval coverage](#accepted-contact-interval) and [contact depth](#contact-measurements-and-thresholds).                                                           |
| `removal_rules`, `removal`                                   | [Fold checks](#projectile-fold-check-counts) and removal totals below.                                                                                               |
| `timing`, `sampled_quality`                                  | [Phase durations and sampled quality](#timing-and-live-quality).                                                                                                     |
| `numerical_execution`, `numerical_assessment_scope`          | Fixed descriptions of the execution path (only at end time) and scope of numerical checks.                                                                           |

`removal` requires accepted state. Each criterion reports `cells` and
`mass` [kg]. `collapse` and `geometric` also report the projectile share
(`bullet_cells`). `geometric.mass` includes confirmed folds, while
`geometric.cells` and `geometric.bullet_cells` exclude them. Read
the separate `bullet_fold_cells` count in `geometric`. See `removal.damage` for
damage deletion totals, which have no monitor event of their own.

### Error and cleanup details

`error` gives the first failure (`Type: message`) or
[stop reason](#stops-and-signals) for `ABORTED_ERROR` or
`ABORTED_INTERRUPTED`. MPI messages identify the phase and ranks, for
example `RuntimeError: terminal advance: rank 0: …; rank 1: …`.

The first failure during finalization sets the status below unless an
earlier failure took precedence. If finalization failed first, `error`
is absent or retains the stop reason.

| Status            | Failed phase                                                                                                                     |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `ABORTED_CLEANUP` | `gc_cleanup_error`, `cleanup_error`, `blas_cleanup_error`, `stdout_cleanup_error`                                                |
| `ABORTED_OUTPUT`  | `output_error`, `momentum_error`, `status_preparation_error`, `bushing_loads_error`, `status_publication_error`, `console_error` |

Invalidation sets `uncommitted_tail_outputs_suppressed` to
`["plastic_cells", "contact_record"]` whether requested or not.
It suppresses the final `plastic_cells_rank<R>.npz` and
`contact_record_rank<R>.npz`. Only the latter can have an earlier periodic copy.

### Energy assessment

Compare both `energy` maxima against `closure_tolerance`
(`limits.report.energy_closure_tol`). Each is an absolute maximum relative
to initial kinetic energy (`reference_energy`), with step and time in
`*_max_at`.

- `sampled_drift_max` measures drift in `accounted_energy_with_contact_storage`
  at [staggered monitor times](#observation-times-and-meanings). It misses
  peaks between samples.
- `work_balance_residual_max` measures the work-split residual after
  deferred work includes both force endpoints of an interval. This closes
  the work level.

Complete coverage (`checked=true`) requires usable accepted state, positive
finite initial energy, finite data, at least two samples (`sampled_rows`)
and one closed work level per accepted step (`work_balance_closed_levels`).
Both series must reach the accepted endpoint.

| Outcome                                                          | `passed` | `exceeded` |
| ---------------------------------------------------------------- | -------- | ---------- |
| Complete and within tolerance                                    | true     | false      |
| Measured excess or nonfinite data, even with incomplete coverage | false    | true       |
| Incomplete without a measured failure                            | null     | null       |

`ENERGY_ASSESSMENT_INCOMPLETE` marks incomplete coverage. Nonfinite data
also add `ENERGY_BALANCE_NONFINITE`. `unmeasured_reason` reports invalid
reference energy and `work_balance_unmeasured_reason` unavailable work
state. Other gaps may leave both empty. A measured failure can therefore give
`passed=false` alongside `checked=false`.

### Momentum balance

`momentum` checks impulse independently of energy, using numerical lumped
inertia and accepted half-step velocity. In `order`, the two rows are
`whole_mesh` then `all_bullets`. Vectors use x, y, z and kg·m/s (N·s).
The whole-mesh balance is

```text
residual = current + removed - initial - support_impulse - applied_impulse
```

The projectile row also subtracts `bullet_contact_impulse`. A pass requires
finite data and every component within `absolute_tolerance`. This automatic
round-off allowance grows with step count and impulse and momentum magnitudes.

| Key                                  | Meaning                                                                                                                                                                                                        |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `initial`, `current`, `removed`      | Three 2×3 arrays for initial, current and removed numerical momentum. Deleted inertia retained in `current` is absent from `removed`, so physical erosion can remove more material than this account reflects. |
| `support_impulse`, `applied_impulse` | Accumulated support-reaction and independently prescribed impulses, each 2×3.                                                                                                                                  |
| `bullet_contact_impulse`             | Three-component contact impulse on the projectile population. Contact is internal to the whole-mesh balance.                                                                                                   |
| `residual`, `absolute_tolerance`     | Two balance-residual vectors and one absolute componentwise round-off tolerance.                                                                                                                               |
| `scope`, `velocity_time_level`       | `numerical_lumped_inertia` and `accepted_half_step` for an accepted-state assessment.                                                                                                                          |
| `checked`, `passed`, `excluded`      | Whether an accepted-state check was available, its result, and why it was excluded. Without usable state only these three keys are written, with `checked=false` and `passed=null`.                            |

### Accepted contact interval

Under either `time.contact_cfl` mode, `accepted_contact_step` divides
`max(previous_dt, current_dt)` by the fresh contact critical interval.
The [interval](configuration_reference.md#time) uses contact stiffness and
damping on free nodal coordinates, excluding material and distortion control.

| Field                                 | Meaning                                                                                                                                                                                                              |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `required`, `checked`                 | The public nodal model requires complete usable coverage of accepted steps for `checked=true`.                                                                                                                       |
| `maximum`, `limit`, `exceeded`        | Maximum ratio, reporting threshold (`limits.report.stability_contact_cfl_max`, default 0.5) and whether the ratio exceeded it. An excess adds `CONTACT_STEP_RESOLUTION_FLAG_EXCEEDED` without changing the timestep. |
| `no_pairs`                            | With complete coverage but no active pair, `no_pairs=true`, `maximum=null` and `exceeded=false`.                                                                                                                     |
| `coverage`                            | `accepted_steps`, `checked_steps`, `with_pairs_steps` and `no_pair_steps`.                                                                                                                                           |
| `maximum_interval_end`                | Accepted step/time associated with the maximum.                                                                                                                                                                      |
| `first_known_exceedance_interval_end` | First recorded exceedance within the accepted prefix.                                                                                                                                                                |
| `scope`, `state_available`            | The measured scope (`accepted_interval_envelope_over_fresh_contact_critical_step`) and whether the accepted state is available.                                                                                      |

Unavailable measurements are null. After a failed trial, the first known
exceedance in accepted steps can survive even if the maximum and coverage
are unavailable.

### Contact measurements and thresholds

Contact reports the raw geometric penetration $`\delta`$, before the unloaded
overlap offset $`g_0`$ is subtracted. The spring uses $`[\delta-g_0]_+`$, so
a raw overlap can coexist with a zero normal spring force
([spring law](theory.md#normal-spring-and-contact-history)).
Both depth checks use a relative tolerance of $`10^{-8}`$. The limits
affect reporting only. For the time ratio `accepted_contact_step.maximum`,
see [Accepted contact interval](#accepted-contact-interval).

| Field                                   | Measurement                                                                                               | Threshold and result                                                                                                          |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `contact_quality.penetration_ratio_max` | Largest $`\delta/h_{\mathrm{contact}}`$ over the run                                                      | Above `penetration_limit=1`, `CONTACT_PENETRATION_TARGET_EXCEEDED` enters `numerical_reasons` and `stability_reasons`.        |
| `contact_quality.onset_ratio_max`       | Largest positive raw depth at the start of contact outside retention, divided by $`h_{\mathrm{contact}}`$ | Above `onset_limit=limits.report.pen_target_fraction` (default 0.1), `CONTACT_ONSET_DEPTH_EXCEEDED` enters `reporting_flags`. |

Continuing or reopened contact within retention adds no onset sample.
`penetration_warning_count` includes continuing pair evaluations above
`pen_target_fraction` times the contact length.

`contact_quality` retains no pair or time for either maximum.
`candidates_rejected` marks [invalid candidates](#reporting-flags).
Nonfinite samples add `NONFINITE_NUMERICAL_DIAGNOSTIC` to `numerical_reasons`.
Either nonfinite samples or zero accepted steps leave the check incomplete
with null maxima. Without accepted state only `checked`, null maxima and
`excluded` remain.

### Step selection and growth

`stability_operator` is null without accepted state. Its counts
`elem_viol`, `constraint_viol`, `total_viol`, `secant_capped` and
`zero_motion_jump` correspond to the first five [numerical reason codes](#numerical-reasons).
`elem_vmax`, `constraint_vmax` and `total_vmax` give the first three maxima.

- `step_changes` counts all accepted interval changes, including end-time
  clipping. A change alone indicates no violation.
- `secant_capped_step` counts the last step and `secant_capped` the run.
- Event fields such as `contact_pair_first_exceeded_step`,
  `contact_pair_first_exceeded_time` and `contact_pair_first_exceeded_limit`
  stay null until the event. See the [runtime](../../imppy/regncontrol/runtime.py)
  for other keys.

`step_growth` records cumulative `amplification`, its `target`,
`limit_reached` and the first `limit_reached_interval_end`.
It gives no count of grown steps. `initialized` is false with
`time.step_growth` off, before first selection or without accepted state.

### Model-validity boundary

`model_validity` retains first crossings, even after a return within limits.
A crossing in the accepted steps adds [`MODEL_VALIDITY_ENVELOPE_EXCEEDED`](#reporting-flags)
and leaves the equations, controls and thresholds unchanged. The run continues.
Check mean compression and sensitivity to mesh and integration before
interpreting the affected material's response.

| Key                                     | Meaning                                                                                                                                                                                                                                                        |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `status`                                | `OUTSIDE_CONFIGURED_ENVELOPE` after a crossing, `NO_CROSSING_OBSERVED` if checked without one, or `NOT_MEASURED` if unavailable.                                                                                                                               |
| `checked`, `crossed`, `accepted_prefix` | Verdict and covered steps. Excludes failed attempts and leaves unmeasured intervals unresolved.                                                                                                                                                                |
| `live_state_available`                  | Cached crossings remain usable even when the current state is unavailable.                                                                                                                                                                                     |
| `geometry_thresholds`                   | Lower observation limits `limits.report.validity_j_min` and `limits.report.validity_sigma_min`, separate from inversion tests and `limits.abort`.                                                                                                              |
| `material_strain_limits`                | Per-body equivalent-plastic-strain `limit`, `provenance`, `hardening_cap_proxy`, `limit_available` and `checked`. Sources are `card` (`eqp_calibration_max`), `saturation-cap` (finite hardening cap) or `card-unknown`/`undeclared` (no finite limit).        |
| `channels`, `first_crossing`            | First events for `channels.J`, `channels.sigma`, `channels.eqp` (null if absent) and the earliest overall. Each gives channel, time and, where known, threshold, value and location. Zero-based `step` starts the interval and `accepted_step=step+1` ends it. |
| `channel_coverage`                      | [Criteria available](#channel-meaning-and-coverage) for each channel.                                                                                                                                                                                          |
| `sampled_J_beyond_fraction_max`         | Largest sampled fraction of existing Gauss points below the `J` limit, measured every `fraction_sampling_interval` (500) intervals. Neither a continuous maximum nor a volume fraction. Null without accepted state.                                           |

To locate a crossing in the same run's VTKHDF topology, use zero-based
`cell_global` if present. `cell_local` is rank-local and remeshing
invalidates both IDs. Locations can include `rank`, `body`, `location_kind`,
`point_local`, `point_in_cell` and `point_values` at `geometry_time_level`.
An EQP crossing lacks the exact point, value and a single threshold.
Check `material_strain_limits`.

The console prints `[validity]`. Monitor comments include `# VALIDITY`
(geometry first), `# VALIDITY_CH channel=J|sigma|eqp` (first per channel)
and `# VALIDITY_LOCATION` (J or sigma). These can include rejected attempts.
Use the final status for accepted steps.

#### Channel meaning and coverage

| Channel | Meaning                                                                         | Limit of interpretation                                                                                                                                   |
| ------- | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `J`     | Local Gauss-point volume ratio, default lower limit 0.85                        | [Pressure laws](theory.md#model-boundaries) use cell means. A small point value alone cannot identify excessive mean compression. Expansion is unchecked. |
| `sigma` | Smallest principal stretch of the deformation gradient, default lower limit 0.5 | Measures deformation and mesh conditioning. Does not test fracture or maximum stretch.                                                                    |
| `eqp`   | Equivalent plastic strain against each body's finite limit                      | Without a limit, even `checked=true` or `NO_CROSSING_OBSERVED` at top level leaves that body's strain unchecked.                                          |

`channel_coverage.eqp` describes configured material classes, independently
of active cell counts.

| Value                      | Available limits                     |
| -------------------------- | ------------------------------------ |
| `NOT_MEASURED`             | No accepted prefix                   |
| `LIMIT_UNDECLARED`         | No finite limits, EQP unchecked      |
| `PARTIAL_LIMIT_COVERAGE`   | Only some bodies have a finite limit |
| `AVAILABLE_LIMITS_CHECKED` | Every body has a finite limit        |

### Projectile-fold check counts

`removal_rules.projectile_fold_rule` repeats the
[setup rule](configuration_reference.md#projectile-fold-rule).
`whole_cell_check` gives `applicable` and three global counts, null in
`run_setup.json` or without accepted state.

| Count                 | What it counts                                                                                        | Effect when positive                                                                 |
| --------------------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `failed_evaluations`  | Failed whole-cell evaluations, including repeats on the same cell. This gives no deletion count.      | None                                                                                 |
| `folds_not_confirmed` | Attempted removals with no exact fold confirmation                                                    | [`BULLET_FOLD_NOT_CONFIRMED_RETAINED`](#reasons-added-to-the-combined-assessment)    |
| `not_passed_retained` | Retained evaluations with undecided checks or positive results below the required volume-ratio margin | [`BULLET_CELL_CHECK_NOT_PASSED_RETAINED`](#reasons-added-to-the-combined-assessment) |

### Timing and live quality

At startup, periodic and terminal observations, `[progress]` shows the
accepted step and time, percentage, loop wall time and ETA. The estimate
extrapolates current throughput and misses future contact, distortion and
deletion costs. It also shows sampled penetration over contact length
(`p/h`) and, where applicable, a work ratio or material-hourglass reminder.

After successful terminal preparation, `timing` reports rank-zero wall
time. Observation time overlaps these phases and includes reductions and
frame preparation.

| Field                                             | Meaning, seconds unless stated                                                                       |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `initialization_seconds`                          | CLI entry through the initial frame and garbage-collection-mode startup                              |
| `loop_seconds`                                    | Stepping loop including inline output and any failed attempt                                         |
| `finalization_seconds`                            | End of loop through terminal-status preparation, including finish, output drain/close and assessment |
| `total_seconds`                                   | Sum of the three phases, excluding final status write and console output                             |
| `observation_seconds`, `loop_observation_seconds` | Blocking observation time overall and within the loop                                                |
| `mean_loop_ms_per_accepted_increment`             | Loop milliseconds per accepted increment, including any failed attempt. Null for no increments.      |
| `initialization_completed`                        | False if setup failed before loop entry. Initialization time then ends at the failure.               |
| `scope`                                           | Fixed text summarizing these clock definitions                                                       |

`sampled_quality` can miss peaks between observations.

- **Contact.** The maximum sampled `p/h` includes the length, accepted and
  contact sample times and step. The first sample above one prints
  `[quality] CONTACT_PENETRATION_TARGET_EXCEEDED` without stopping.
  The terminal assessment uses separate run-wide measurements.
- **Hourglass.** Viscous and physical control report signed hourglass and
  accumulated internal work, the ratio of their absolute values and its
  sampled maximum (null for zero denominator or nonfinite ratio). Physical
  forces can carry resolved bending as well as stabilization. With material
  control the ratio is inapplicable because the enhancement enters internal
  work. A large share warrants checking mesh, integration and response sensitivity.

#### Event timing

`debug.event_timers=N` records up to N removal transactions per rank and
aggregates ordinary commits. At shutdown it writes
`event_timers_rank<RRR>.npz` (schema 4) without extra barriers.
Overlapping phases cannot be summed to recover loop time. A collective
check follows local work and can include more than CPU idle time.

- JSON `metadata` lists field and label counts and order. The `labels`
  dimension includes the last label `other`. `metadata.kinds` and `metadata.outcomes` decode tags.
- Times use each rank's monotonic clock in ns. Origins may differ between
  nodes. Unreached phase ends stay zero.
- `metadata.events` counts transactions (`events` below), including
  rollbacks and failures, independently of accepted steps and deleted cells.
  `capacity` gives the slot limit and `dropped` counts later events.
- `nonremoval_step_count` and `nonremoval_elapsed_ns` count and time
  transactions without removal. `undecided` counts closures before a
  removal decision, independently of geometric checks.

| Array                      | Shape                  | Meaning                                                                                        |
| -------------------------- | ---------------------- | ---------------------------------------------------------------------------------------------- |
| `event_headers`            | events × header fields | Step, outcome, kind and start timestamp, ordered by `event_header_fields`.                     |
| `phase_end_times_ns`       | events × phase ends    | End timestamps ordered by `phase_end_names`.                                                   |
| `event_counters`           | events × counters      | Integer counts ordered by `counter_names`.                                                     |
| `contact_metrics`          | events × metrics       | Contact-evaluation increments in `contact_metric_names` order, with time in seconds.           |
| `phase_timings`            | events × labels × 3    | Call count, local-work ns and collective-wait ns in `phase_timing_components` order per event. |
| `nonremoval_phase_timings` | labels × 3             | The same phase components, accumulated outside removal events.                                 |
| `hook_calls`               | hooks                  | Instrumentation-call counts in the metadata hook order.                                        |

## Histories and tables

Use [`history.jsonl`](#json-history-fields) for structured data,
[`impact_monitor.txt`](#impact_monitortxt) for CSV rows and events, and
[the energy and plastic work tables](#energy_channelstxt-and-plastic_work_by_bodycsv)
for breakdowns. For every accepted step, see the optional
[timestep trace](#per-step-timestep-trace).

The [glossary](concepts.md#glossary) defines the abbreviations used below. In
output names, `plast` means plastic, `eqv` equivalent, `hg` hourglass, `dt`
time increment and `corr` signed correction. `prev`, `inc`, `min` and `max`
mean previous, increment, minimum and maximum.

### Observation times and meanings

**Join histories by `time`.** JSON `step` counts accepted intervals.
The monitor's `observation_inc` is zero at startup, `step-1` on periodic
rows and `step` on the terminal row. In runs longer than one step, zero
therefore labels both startup and the first periodic observation.

The driver records the prescribed initial fields, then step 1 and every
`output.mon_every` intervals thereafter. Completion and [coordinated stops](#stops-and-signals)
include a final observation. A single row combines several time levels.
Match each value to its sample time and `field_time_levels` in `run_setup.json`.

| Quantity                    | Periodic observation                                         | Terminal observation                              |
| --------------------------- | ------------------------------------------------------------ | ------------------------------------------------- |
| Displacement and stress     | Accepted endpoint                                            | Accepted endpoint                                 |
| Velocity and kinetic energy | Half-step velocity                                           | Accepted half-step velocity without an extra kick |
| Contact                     | Preceding force evaluation                                   | Refreshed at final displacement when needed       |
| Internal work               | Current interval still awaiting its closing force evaluation | Final pending interval closed                     |

### Missing and nonfinite values

JSON `null` and numeric NaN can indicate unavailable values. Keep them
separate from measured zeros. For nonfinite floats, `history.jsonl`,
`timestep_terms.jsonl` and `run_status.json` use the strings `"inf"`,
`"-inf"` or `"nan"`. Resolved configurations use `"Infinity"`,
`"-Infinity"` and `"NaN"` ([definitions](../../imppy/reporting/monitor.py)).

### Removed material and projectile averages

Removed cells retain plastic-strain, damage and thermal histories but
provide no mechanical support. `projectile_mean_vel_z`, `projectile_mean_vel_x`,
`projectile_mean_disp_z` and `projectile_mean_disp_x` retain the startup
lumped-mass weights even after erosion. Averages and impulses cover all
instances. The averages still include removed mass.

### JSON history fields

Each line of `history.jsonl` represents one observation.

| Field                                                                                    | Meaning                                                                                                                                                         | Unit    |
| ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `step`, `time`, `accepted_dt`                                                            | Accepted endpoint count/time and preceding interval                                                                                                             | 1, s, s |
| `kinetic_energy_half_step`, `strain_energy`, `internal_work`                             | Staggered kinetic energy, stored strain-energy diagnostic and accumulated stress work                                                                           | J       |
| `stored_contact_energy`                                                                  | Contact storage at its recorded observation level                                                                                                               | J       |
| `contact_sample_time`                                                                    | Last force evaluation, topology refresh or final refresh. Can precede the accepted time. Null before the first sample.                                          | s       |
| `max_penetration`, `active_pair_count`                                                   | Last contact sample depth and pair count                                                                                                                        | m, 1    |
| `min_point_volume_ratio`, `min_point_stretch`                                            | Minimum material-point det(F) and smallest singular stretch over existing cells. These [samples](theory.md#element-geometry-measures) cannot bound whole cells. | 1       |
| `work_split_residual`                                                                    | Current combined work-split residual ([closed-level check](#energy-assessment))                                                                                 | J       |
| `dissipation`, `viscous_dissip`, `artificial_work`, `removed_energy`, `thermal_exchange` | Cumulative [energy transfers](#energy-transfers) that enter the energy balance                                                                                  | J       |
| `shares`, `energy_injection`, `counts`, `diagnostics`                                    | Parts of those totals, injection measurements, event counts and diagnostics ([energy transfers](#energy-transfers))                                             | per key |
| `contact_diagnostics`                                                                    | With `debug.contact_diagnostics=true`, the six monitor diagnostic values `contact_work_quadrature_indicator` to `orphan_node_count`                             | per key |

### Energy transfers

The first five groups are disjoint. Sum their entries with
`kinetic_energy_half_step`, `strain_energy` and `work_split_residual` to
reconstruct [`accounted_energy`](#energy-reconstruction). With material
hourglass control, also add `material_hg_work_corr`. Both `accounted_energy`
and the correction are full-mode monitor columns omitted from JSON. Leave `shares`,
`energy_injection`, `counts` and `diagnostics` out of the sum.

| Group              | Keys and associated output                                                                                                                                                                                                                                                                                                                                                                                            | Unit       |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `dissipation`      | `plastic` (constitutive `plast_work`), `damage` (recoverable energy released as `damage_dissip`) and `friction` (`friction_dissip`).                                                                                                                                                                                                                                                                                  | J          |
| `viscous_dissip`   | `bulk_viscosity` and `contact_damping` (`contact_damping_work`). The monitor's `viscous_dissip` is their scalar sum.                                                                                                                                                                                                                                                                                                  | J          |
| `artificial_work`  | `algorithmic` (contact, hourglass, strain-rate viscosity and rigid projection), signed `distortion_control` (`distortion_control_work`), `kinematic_contact` (arrest) and `corner_force` (`corner_force_work`). Their sum is `numerical_work`.                                                                                                                                                                        | J          |
| `removed_energy`   | `internal` includes recoverable deleted energy and signed final-interval internal-force work on removed cells. Increments can be negative. `kinetic` follows removed numerical inertia (`retain` keeps deleted inertia, `freeze` removes orphan inertia). `contact` measures storage released by deletion (`removed_contact_energy`).                                                                                 | J          |
| `thermal_exchange` | Signed reversible thermal/coupling exchange (`reversible_thermal_exchange`).                                                                                                                                                                                                                                                                                                                                          | J          |
| `shares`           | `plastic.plate` and `plastic.bullet` map to `plate_plast_work` and `projectile_plast_work`. `removed_internal.damage`, `.collapse` and `.geometric` map to `removed_internal_energy_damage`, `removed_internal_energy_collapse` and `removed_internal_energy_geometric`. `algorithmic.hourglass` and `.strain_rate_viscosity` (`hg_work_share`, `strain_rate_viscosity_work_share`) cover only part of `algorithmic`. | J          |
| `energy_injection` | Sum of negative increment magnitudes per channel (`bulk_viscosity`, `strain_rate_viscosity`, `hourglass`).                                                                                                                                                                                                                                                                                                            | J          |
| `counts`           | `nonfinite_increments` counts nonfinite numerical dissipation increments. `pressure_regularization_points` and `pressure_regularization_steps` count point events and accepted updates using pressure continuation.                                                                                                                                                                                                   | count      |
| `diagnostics`      | `damage_truncated` measures fracture work left undissipated by abrupt failure. `kink` reports elastic/plastic mismatch with `debug.kink_diagnostic=true` or zero otherwise. `kink_warned` indicates a printed one-shot warning.                                                                                                                                                                                       | J, boolean |

`diagnostics.damage_truncated` sums
$`w_q^0 a_q G_{f,q}(1-D_{d,q}^*)/h_{e,q}`$ over the points whose continuous
trial degradation $`D_d^*`$ triggers the jump to one. Here $`w_q^0`$ is the
reference volume, $`a_q`$ the cell activity and $`G_f`$ and $`h_e`$ the
[fracture energy and reference length](theory.md#damage-and-material-removal).
Keep this diagnostic separate from released energy (`damage_dissip`) and
melt-jump work (`unspent_melt_fracture_work`).

### Energy reconstruction

All terms are in joules. Use zero for `material_hg_work_corr` outside
material hourglass control. `removed_energy.*` and `thermal_exchange` name
the grouped history entries.

```text
internal_work_remainder =
    plast_work + damage_dissip + work_split_residual
    + removed_energy.internal + thermal_exchange + material_hg_work_corr

accounted_energy =
    kinetic_energy + strain_energy + internal_work_remainder
    + friction_dissip + viscous_dissip + numerical_work
    + removed_energy.kinetic + removed_contact_energy

total_from_internal_work =
    kinetic_energy + internal_work + numerical_work + friction_dissip
    + contact_damping_work + removed_energy.kinetic + removed_contact_energy
```

`internal_work` already includes bulk-viscous work. Count it once.
Agreement between the sums alone cannot establish conservation.
Check [sampled drift and closed work residual](#energy-assessment).

### Numeric file columns

Read the CSV header for the enabled groups. Cumulative terms can lag one
work interval until [finalization](#observation-times-and-meanings).

#### `impact_monitor.txt`

When parsing the CSV, skip or process lines starting with `#` separately.
The default `output.console="standard"` writes these 13 columns.

```text
observation_inc,time,kinetic_energy,internal_work,strain_energy,plast_work,friction_dissip,viscous_dissip,numerical_work,max_penetration,max_eff_von_mises_stress,max_eqv_plast_strain,projectile_mean_vel_z
```

Full mode adds the remaining columns below. The definitions apply in both modes.

| Column(s)                                                                                            | Meaning                                                                                                                                                                                                                            | Unit     |
| ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| `observation_inc`, `time`                                                                            | [Observation label](#observation-times-and-meanings) and accepted time.                                                                                                                                                            | count, s |
| `accepted_dt`, `proposed_dt`                                                                         | Accepted interval and next proposal after control (`current_dt`, distinct from the uncapped critical interval). At startup the monitor gives the initial proposal while `history.jsonl` gives zero for `accepted_dt`.              | s        |
| `kinetic_energy`, `internal_work`, `strain_energy`                                                   | Kinetic energy at staggered velocity with lumped numerical inertia, accumulated stress work including bulk viscosity, and recoverable strain-energy diagnostic (approximate for the hypoelastic model).                            | J        |
| `plast_work`                                                                                         | [Constitutive plastic work](theory.md#plastic-work-and-stored-energy) with previously accepted damage degradation.                                                                                                                 | J        |
| `internal_work_remainder`                                                                            | Internal work less recorded strain-energy change and bulk-viscous work. Includes damage, removal, thermal and residual terms ([identity](#energy-reconstruction)).                                                                 | J        |
| `work_split_residual`                                                                                | `internal_work_remainder` less plastic, damage, removed-internal, thermal exchange and applicable material-hourglass work. Captures work quadrature, lag of the explicit bulk-viscous force and constitutive energy non-conjugacy. | J        |
| `friction_dissip`, `viscous_dissip`                                                                  | Cumulative friction loss and cumulative bulk viscosity plus normal contact damping. Periodic rows omit the last interval's closing bulk half.                                                                                      | J        |
| `numerical_work`                                                                                     | Signed cumulative artificial or algorithmic work. A positive value alone need not imply dissipation.                                                                                                                               | J        |
| `accounted_energy`, `total_from_internal_work`                                                       | [Reconstructions](#energy-reconstruction) using current strain energy without contact storage, and recorded internal work one interval behind on periodic rows. The sums agree within rounding at startup and final refresh.       | J        |
| `stored_contact_energy`, `accounted_energy_with_contact_storage`                                     | Normal and tangential spring storage and the sum `accounted_energy + stored_contact_energy` used for drift.                                                                                                                        | J        |
| `algorithmic_contact_area`                                                                           | Engaged nodal reference tributary area. The proxy does not measure current interface area.                                                                                                                                         | m²       |
| `active_pair_count`                                                                                  | Number of active contact pairs.                                                                                                                                                                                                    | count    |
| `max_penetration`                                                                                    | Maximum active-pair penetration at the contact evaluation.                                                                                                                                                                         | m        |
| `max_nominal_traction`                                                                               | Maximum normal pair force divided by its reporting-area proxy. It cannot resolve interface pressure.                                                                                                                               | Pa       |
| `max_eff_von_mises_stress`, `max_eqv_plast_strain`                                                   | Maximum effective undamaged Mises stress and equivalent plastic strain over existing positive-activity points. Both can decrease after deletion.                                                                                   | Pa, 1    |
| `mean_probe_eqv_plast_strain`                                                                        | Reference-quadrature average in the fixed plate probe cylinder, including retained histories after removal.                                                                                                                        | 1        |
| `projectile_mean_disp_z`, `projectile_mean_disp_x`, `projectile_mean_vel_z`, `projectile_mean_vel_x` | Projectile-population mean z/x displacement and staggered z/x velocity, with startup mass weights.                                                                                                                                 | m, m/s   |
| `plate_probe_disp_z`, `plate_max_disp_z`                                                             | Nodal z displacement interpolated at the fixed reference probe position, and the largest signed target z displacement over target nodes.                                                                                           | m        |
| `projectile_contact_impulse_z`                                                                       | Aggregate z contact impulse on the projectile population.                                                                                                                                                                          | N·s      |
| `released_contact_energy`                                                                            | Cumulative normal and tangential spring releases, including any deletion releases accounted separately in `removed_contact_energy`. See `released_tang_contact_energy` for the tangential share.                                   | J        |
| `contact_damping_work`                                                                               | Cumulative normal-contact damping work, included in `viscous_dissip`.                                                                                                                                                              | J        |
| `contact_onset_penetration_sum`, `positive_penetration_onset_count`                                  | Sum and count of positive raw [onset depths](#contact-measurements-and-thresholds) outside retention.                                                                                                                              | m, count |
| `traction_cap_count`, `penetration_warning_count`                                                    | Zero for the uncapped nodal law, and the number of pair evaluations with penetration warnings.                                                                                                                                     | count    |
| `contact_pair_dt`                                                                                    | Pair critical interval times `time.contact_cfl` if set. Without active pairs use the placeholder `1e9` times that factor. Startup uses `1e9`. Check [terminal coverage](#accepted-contact-interval).                               | s        |
| `distortion_control_work`, `active_distortion_control_count`                                         | Impulse mode gives signed correction work and constraint rows. Force mode gives signed GP-barrier work and points below `distortion.dc_r_act`.                                                                                     | J, count |
| `corner_force_work`, `active_corner_pair_count`                                                      | Recorded corner-force work and current corner-pair count.                                                                                                                                                                          | J, count |
| `coupled_constr_dt_viol_count`, `coupled_constr_dt_cap_count`                                        | Cumulative coupled contact/corner-force constraint violations and timestep caps. A zero with corner force disabled means no data were collected.                                                                                   | count    |
| `corner_force_outside_face_count`                                                                    | Cumulative active corner-force evaluations whose perpendicular foot is outside the opposing triangle.                                                                                                                              | count    |
| `run_max_corner_bary_l1_norm`                                                                        | Running maximum of the sum of absolute barycentric foot weights of active corner-force pairs (1 inside the opposing face, above 1 outside).                                                                                        | 1        |
| `released_tang_contact_energy`                                                                       | Cumulative tangential contact spring energy released on contact-period closure.                                                                                                                                                    | J        |
| `rigid_projection_energy_loss`, `contact_discrete_work_corr`                                         | Rigid-projectile velocity projection loss and signed contact weight/onset re-marking minus loaded-area re-marking.                                                                                                                 | J        |
| `max_initial_overlap_offset`, `slave_tributary_area`                                                 | Largest initial overlap offset and accepted-slave reference tributary area. The sum equals `algorithmic_contact_area` for matching supports, which can differ for retained orphans. Neither area measures the interface union.     | m, m²    |

Optional full-mode groups require `model.thermal.enable=true` for thermal
quantities, material hourglass control for `material_hg_work_corr` and
`debug.contact_diagnostics=true` for the last six contact diagnostics.

| Column(s)                                                                                                                           | Meaning                                                                                                                                                                                                                                   | Unit  |
| ----------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- |
| `min_temp`, `max_temp`                                                                                                              | Active-point temperature extrema, both zero for `active_thermal_point_count=0`.                                                                                                                                                           | K     |
| `max_homologous_temp`                                                                                                               | Maximum clipped Johnson–Cook homologous temperature over active points.                                                                                                                                                                   | 1     |
| `thermal_input_energy`, `stored_thermal_energy`, `removed_thermal_energy`, `reversible_thermal_exchange`, `thermal_energy_residual` | Input + exchange = stored + removed + residual. Level 2 stored energy includes signed reversible coupling. Adding these terms to `accounted_energy` would double count.                                                                   | J     |
| `unspent_melt_fracture_work`                                                                                                        | Unspent fracture work from an abrupt melt-as-damage jump (below), excluding latent heat.                                                                                                                                                  | J     |
| `melted_point_count`, `active_thermal_point_count`                                                                                  | Cumulative points driven to the melt damage target (zero under `model.thermal.melt_treatment="abort"`, which stops first) and current active thermal points.                                                                              | count |
| `material_hg_work_corr`                                                                                                             | Material-hourglass returned-minus-point work, separate from constitutive plastic work.                                                                                                                                                    | J     |
| `contact_work_quadrature_indicator`                                                                                                 | Sum of $`\tfrac12\lvert\Delta\mathbf F\cdot\Delta\mathbf u\rvert`$ over the normal and tangential contact terms of each pair and interval. It measures endpoint-rule differences without bounding error along the nonlinear contact path. | J     |
| `pair_release_beyond_offset_count`, `pair_release_within_offset_count`, `separation_closure_count`, `surface_update_closure_count`  | Cumulative swept releases beyond the passive offset or behind the face but within it, energetic separation closures and surface-rebuild pair closures.                                                                                    | count |
| `orphan_node_count`                                                                                                                 | Owned nodes with zero physical mass. Numerical inertia can remain.                                                                                                                                                                        | count |

Each contribution to `unspent_melt_fracture_work` is

```math
w\,a\,\frac{G_f}{h_e}\,\Delta D.
```

Here $`w`$ is the reference integration weight, $`a`$ the cell activity,
$`G_f`$ the fracture energy per area, $`h_e`$ the cell's reference length and
$`\Delta D`$ the damage jump. In `contact_work_quadrature_indicator`,
$`\Delta\mathbf F`$ is the force change and $`\Delta\mathbf u`$ the
corresponding displacement increment.

| Event comment                                | Meaning                                                                                                                                                                      |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `# TIMESTEP`                                 | JSON [timestep selection](#timestep-selection-record)                                                                                                                        |
| `# COLLAPSE_DELETION`, `# GEOMETRIC_EROSION` | Removal events                                                                                                                                                               |
| `# CORNER_FORCE`                             | First activation and pair count, or work, stored and removed energy and energy margin                                                                                        |
| `# VALIDITY*`                                | [Envelope crossings](#model-validity-boundary)                                                                                                                               |
| `# CONTACT_TOPOLOGY`                         | Removal under undamped nodal contact with `quadrature_J`, `dt_pair_min` and `joint_motion_removal` (1 for [joint motion and removal](theory.md#damage-and-material-removal)) |
| `# DCIMP`                                    | First impulse-control activation                                                                                                                                             |
| `# PREPASS`                                  | Contact prepass bound                                                                                                                                                        |
| `# DCDBG`, `# CONTACT_EVENT`                 | Enabled by `debug.dc_debug` and `debug.contact_event_trace`, respectively                                                                                                    |

#### `energy_channels.txt` and `plastic_work_by_body.csv`

Both modes write `plastic_work_by_body.csv` with columns
`observation_inc,time,plate_plast_work,projectile_plast_work,plast_work`.
These give the monitor label, time [s] and constitutive plastic work [J]
for target regions, all projectile instances and the total.

`output.console="full"` adds `energy_channels.txt`.

| Energy-channel column(s)                                                                                                         | Meaning                                                                                                                                                                                                                       | Unit     |
| -------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| `observation_inc`, `time`                                                                                                        | As in the monitor.                                                                                                                                                                                                            | count, s |
| `damage_dissip`                                                                                                                  | Recoverable energy released by material damage.                                                                                                                                                                               | J        |
| `removed_internal_energy_damage`, `removed_internal_energy_collapse`, `removed_internal_energy_geometric`                        | Signed cumulative removed energy by criterion including final-interval internal-work adjustments to stored energy. Geometric includes projectile-fold removal.                                                                | J        |
| `hg_work_share`                                                                                                                  | Hourglass share of artificial work.                                                                                                                                                                                           | J        |
| `strain_rate_viscosity_work_share`                                                                                               | Cumulative strain-rate-viscosity dissipation from left-endpoint power, already in `numerical_work`.                                                                                                                           | J        |
| `orphan_kinetic_energy`                                                                                                          | Numerical kinetic energy on owned nodes with zero physical mass.                                                                                                                                                              | J        |
| `surviving_material_kinetic_energy`                                                                                              | Kinetic energy using surviving physical mass, at the same staggered velocity.                                                                                                                                                 | J        |
| `projectile_loaded_face_area_any`, `projectile_loaded_face_area_all`, `plate_loaded_face_area_any`, `plate_loaded_face_area_all` | Current areas of active reference-exterior faces with any/all vertices in the last contact-force mask. Newly exposed interior faces are excluded. Geometry and mask can differ by one increment. Unavailable without contact. | m²       |
| `removed_mass_damage`, `removed_mass_collapse`, `removed_mass_geometric`                                                         | Cumulative physical mass removed by each criterion. Geometric includes confirmed-fold mass.                                                                                                                                   | kg       |
| `removed_contact_energy`                                                                                                         | Contact storage released by material deletion, counted once outside artificial work.                                                                                                                                          | J        |

#### Per-cell plastic work

With `output.plastic_cells=true`, each rank writes a single
[`plastic_cells_rank<R>.npz` snapshot](../../imppy/output.py) at closure if
its accepted state remains usable. Invalidation suppresses the snapshot.
Its n cells follow rank-local order. Plastic work excludes the material-hourglass
force-work correction and covers only part of internal work.

| Key                | Shape     | Meaning / unit                                                                                       |
| ------------------ | --------- | ---------------------------------------------------------------------------------------------------- |
| `work`             | n         | Accumulated committed point plastic work summed per cell [J], zero if no point work was accumulated. |
| `active`           | n         | Cell activity at the snapshot time.                                                                  |
| `body`, `material` | n         | Target/projectile class (0/1) and original Gmsh material-region tag.                                 |
| `vertices`         | n × 8 × 3 | Reference vertex coordinates [m]. Unused vertex slots contain NaN padding.                           |
| `element_ids`      | n         | Global reference-cell identifiers, matching cell indices in this run's VTKHDF topology.              |
| `time`             | scalar    | Accepted simulation time [s].                                                                        |

### Timestep selection record

After each monitor row for an accepted step, `# TIMESTEP` gives the JSON
selection at the **start** of the interval ending on that row. Intervals
and upper limits use seconds. Factors and geometry ratios are dimensionless.
Inactive limits can be `"inf"` ([record](../../imppy/reporting/monitor.py),
[selection fields](../../imppy/regncontrol/stability.py)).

| Keys                                            | Meaning                                                                                                                                                                                                                           |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `step`, `time`                                  | Zero-based interval index and starting simulation time [s].                                                                                                                                                                       |
| `requested`, `previous`                         | Proposal and preceding accepted interval (`previous=0` at startup).                                                                                                                                                               |
| `selected`, `accepted_dt`, `floor`              | Selected interval, actual accepted interval and minimum permitted interval.                                                                                                                                                       |
| `stable`, `limiter`                             | Combined upper limit and limiting channel. `proposal` means the proposal is lower. `wave_viscosity_barrier`/`deformation_wave` name `deformation_wave` × `bulk_factor`. `assembled_inventory`/`numerical_damping` name `damping`. |
| `reference_wave`, `deformation_wave`, `s5_elem` | Startup wave reference, current wave/element and assembled material-element upper limits.                                                                                                                                         |
| `material_barrier`, `constraint`                | Material-plus-force-barrier and constraint-force upper limits.                                                                                                                                                                    |
| `contact_static`, `contact_pairs`               | Static contact upper limit and pair-oscillator interval. `contact_pairs` is descriptive when `pair_ceiling=false`.                                                                                                                |
| `damping`, `old_inventory`                      | Current assembled stiffness/damping upper limit and pre-event-row limit during split contact events.                                                                                                                              |
| `element_J_min`, `point_stretch_min`            | Minimum quadrature-based element mean of det(F) and material-point singular stretch at selection ([geometry measures](theory.md#element-geometry-measures)).                                                                      |
| `bulk_factor`, `barrier_factor`, `mass_factor`  | Mode-dependent bulk-viscosity, force-barrier and mass-transition factors.                                                                                                                                                         |
| `det_scale`                                     | Diagnostic deformation scale only.                                                                                                                                                                                                |
| `composite`, `pair_ceiling`, `step_growth`      | Composite-controller, pair-limit and step-growth mode flags.                                                                                                                                                                      |
| `end_time_clipped`, `reduced_after_selection`   | Whether the interval was clipped to the end time, and whether `accepted_dt < selected`.                                                                                                                                           |

#### Per-step timestep trace

`debug.timestep_terms=true` adds a `timestep_terms.jsonl` record after every
accepted step. `step` and `time` mark the interval start. `selected` precedes
end-time clipping and the fresh coupled-bound check. `accepted_dt` gives
the duration taken. `end_time_clipped` marks acceptance at the remaining
end-time interval.

These raw output names differ from `# TIMESTEP` and configuration keys.
`dt_prev` and `minimum_dt` correspond to `previous` and `floor`.
The trace omits `limiter` and `reduced_after_selection`.

| Keys                                                                  | Meaning / unit                                                                                                                                                  |
| --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `requested`, `dt_prev`, `minimum_dt`, `selected`, `stable`            | Proposal, preceding interval, floor, selected interval and combined upper limit [s].                                                                            |
| `wave_dt`, `DT_wave_cur`, `s5_elem`, `material_barrier_cap`           | Reference-wave, current wave/element, assembled-element and material-plus-barrier limits [s]. `DT_wave_cur` includes the constitutive-accuracy cap when active. |
| `damping_cap`, `constraint_cap`, `event_cap`, `dt_others`             | Stiffness/damping, constraint, old-event-inventory and remaining-channel limits [s].                                                                            |
| `contact_dt`, `dt_pair_min`, `dt_pairs_now`                           | Static contact limit, raw pair diagnostic and pair interval after any active mass/CFL scaling [s]. With `pair_ceiling=false`, the pair interval is descriptive. |
| `lambda_elem`, `barrier_lambda`, `lam_c`, `lam_d`, `event_lambda_old` | Mass-scaled element, force-barrier, combined contact/corner, corner-only and old-event stiffness bounds [s⁻²].                                                  |
| `contact_rate`, `numerical_rate`, `event_rate_old`                    | Contact, numerical and old-event damping-rate bounds [s⁻¹].                                                                                                     |
| `bv_dt_factor`, `det_scale`, `f_mass`, `f_pair`, `budget`             | Dimensionless viscosity/deformation/mass/pair factors and squared stability budget. `det_scale` is diagnostic.                                                  |
| `lambda_parts`                                                        | Optional array of element-bound components and viscosity diagnostics, null when unavailable. Its layout depends on the bound evaluation.                        |
| `prepass`, `nodal_contact`, `fresh_constraints`, `pair_ceiling`       | Contact-prepass, nodal-law, refreshed-constraint and pair-limit mode flags.                                                                                     |
| `step_regrowth`                                                       | True when bounded timestep returns are enabled and absent otherwise.                                                                                            |
| `return_admitted`                                                     | Offered recovery interval [s], zero without an offer, present with `step_regrowth`. The accepted interval can be shorter.                                       |

Inactive old-event bounds can be null. Infinite limits use `"inf"`.
Read the trace with the matching configuration and sources. A hard kill
can lose records buffered until observation, 1,000 entries or closure.

[Selection inputs](../../imppy/regncontrol/runtime.py) ·
[Accepted annotations](../../imppy/solver.py) · [Buffering](../../imppy/output.py)

## Visualization

With `output.vtk.enable=true`, each monitor observation requests a frame
in `impact.vtkhdf`. Wait for the writer to close before opening the file.
After a kill, frames counted by `NSteps` remain readable unless a frame
write was interrupted.

### Viewing the VTKHDF file

In ParaView 5.12 or later, open `results/serial/impact.vtkhdf` with the
VTKHDF reader. Select a time, apply **Warp By Vector** with `displacement`,
then **Threshold** on `cell_active` at 0.5 to hide inactive cells.

The container includes PyVista. This script filters the final frame.

```python
import pyvista as pv
from vtkmodules.vtkIOHDF import vtkHDFReader

reader = vtkHDFReader()
reader.SetFileName("results/serial/impact.vtkhdf")
reader.UpdateInformation()
reader.SetStep(reader.GetNumberOfSteps() - 1)
reader.Update()
mesh = pv.wrap(reader.GetOutputDataObject(0))
warped = mesh.warp_by_vector("displacement")
active = warped.threshold(0.5, scalars="cell_active", preference="cell")
print("Frame time [s]:", reader.GetTimeValue())
```

Use `mesh.copy(deep=True)` to keep a frame before you request another step.

### Field sampling and file layout

| VTKHDF group          | Contents                                                                          |
| --------------------- | --------------------------------------------------------------------------------- |
| Geometry and topology | Reference coordinates, cell types, connectivity and offsets in global mesh order. |
| `PointData`           | Nodal arrays. `u` is an HDF5 alias for `displacement`.                            |
| `CellData`            | Cell arrays appended with each frame.                                             |
| `Steps`               | Strictly increasing frame times and offsets. `NSteps` counts complete frames.     |

For direct HDF5 access, use mesh row counts and the offsets in
`Steps/PointDataOffsets` and `Steps/CellDataOffsets`. Field arrays require
finite float64 values. `output.vtk.gzip` sets compression from 0 (none) to 9.
Thermal and contact arrays require their adapters. Stress, plastic strain,
damage and temperature use committed histories at frame time.

| Array                                         | Location / components | Unit | Meaning and time level                                                                                                                              |
| --------------------------------------------- | --------------------- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `displacement`, `u`                           | Point / 3             | m    | Accepted nodal displacement at the frame time.                                                                                                      |
| `velocity_half`                               | Point / 3             | m/s  | Staggered nodal velocity associated with the accepted state.                                                                                        |
| `sigma6`                                      | Point / 6             | Pa   | Damaged, activity-weighted Cauchy stress projected with reference weights. Tension is positive. Component order is `xx, yy, zz, xy, yz, xz`.        |
| `mises`                                       | Point / 1             | Pa   | Mises stress evaluated at each point before projection.                                                                                             |
| `eqp`, `damage`                               | Point / 1             | 1    | Projected accumulated equivalent plastic strain and damage.                                                                                         |
| `temperature`                                 | Point / 1             | K    | Projected material temperature.                                                                                                                     |
| `theta`                                       | Point / 1             | 1    | Projected clipped homologous temperature `clip((T−Troom)/(Tmelt−Troom), 0, theta_max)`.                                                             |
| `penetration`                                 | Point / 1             | m    | Nonnegative raw slave penetration from the last force evaluation. No new search at frame time, so the final frame can differ from terminal history. |
| `contact_active`                              | Point / 1             | 1    | Role-dependent display mask from that force evaluation.                                                                                             |
| `contact_reaction`                            | Point / 3             | N    | Global normal and friction resultant at slave nodes including approach damping. Excludes master reactions and their distributed forces.             |
| `body`, `cell_active`                         | Cell / 1              | 1    | Mechanical class (target 0, projectile 1) and cell activity (active 1, removed 0).                                                                  |
| `material`, `projectile_instance`             | Cell / 1              | 1    | Original Gmsh three-dimensional material-region physical tag and projectile instance identifier, −1 outside an instance.                            |
| `eqp_reference_mean`, `damage_reference_mean` | Cell / 1              | 1    | Reference-volume cell means of equivalent plastic strain and damage.                                                                                |

`material_regions` in `run_setup.json` maps `material` tags to names such
as `plate`, `flange`, `shaft` and `bullet`. Target regions share the target
material card. The [plastic-cell snapshot](#per-cell-plastic-work) uses
the same `body` and `material` definitions.

`contact_active` marks recorded slave nodes. With `bullet_slave`, it adds
master vertices with interpolation weight above $`10^{-10}`$. With
`plate_slave`, it adds every vertex of the selected master face.
This mask cannot reconstruct the full assembled force distribution or
test the current geometry.

**From material points to nodes.** For display, the projection maps field
$`s`$ to node $`a`$ without adding material state.

```math
 s_a=\frac{\sum_{e,q}w_{eq}^0N_a(X_{eq})s_{eq}}
              {\sum_{e,q}w_{eq}^0N_a(X_{eq})}.
```

Sum over incident cells. MPI combines numerators and denominators before
division. A zero denominator gives zero. The reference measure follows
material sampling, including [material-hourglass fields](#material-hourglass-fields).
It excludes density and activity. Mechanical mass uses a separate rule.

Removed cells remain in the projection. Stress samples include damage
and activity, while plastic strain, damage and thermal histories retain
their values. Nodal contours can smooth extrema. Solver checks use the
unprojected points.

[Reference tables](../../imppy/fem/operators.py) ·
[Field sampler and writer](../../imppy/output.py)

#### Material-hourglass fields

With `regularization.hourglass_control="material"`, nodal projections and
cell history means use eight committed samples per controlled hexahedron.
Each weight is $`V_0/8`$ for reference cell volume $`V_0`$. Before the switch
to eight-point history, sampling combines centroid stress with the elastic
hourglass field. Afterwards it reads point stress, plastic strain and
damage directly. Other cell types and rigid-projectile cells keep their
mechanical quadrature.

These `CellData` arrays preserve unprojected values.

| Field                                                                             | Components | Meaning                                                                                         |
| --------------------------------------------------------------------------------- | ---------- | ----------------------------------------------------------------------------------------------- |
| `material_hourglass_point_count`                                                  | 1          | Eight for a controlled hexahedron, zero otherwise.                                              |
| `material_hourglass_promoted`                                                     | 1          | One after the cell switches to eight-point material history, zero before or outside this model. |
| `material_hourglass_sigma6`                                                       | 48         | Eight consecutive `(xx, yy, zz, xy, yz, xz)` stress rows, in Pa.                                |
| `material_hourglass_mises`, `material_hourglass_eqp`, `material_hourglass_damage` | 8          | Von Mises stress [Pa], equivalent plastic strain and damage at each sample.                     |

The sample order is the Cartesian product of $`(-1/\sqrt3,+1/\sqrt3)`$ in the
cell's $`\xi,\eta,\zeta`$ coordinates, with $`\zeta`$ varying fastest. The
corresponding Basix coordinates are $`(1+\xi,1+\eta,1+\zeta)/2`$. Stress and
Mises include damage degradation and cell activity, so an inactive cell has
zero stress while its plastic-strain and damage histories remain. Cells with
a point count of zero carry zero placeholders in these arrays. Use their
ordinary fields instead.

### Serial and MPI writing

Both modes write a single time series through `h5py`. Under
[MPI](running.md#mpi-execution), rank zero gathers each node and cell once
and writes the frame. With `output.vtk.asynchronous=true`, a background
thread writes a copied frame. The next append or close waits for it and
reports any write error to all ranks.
