# Configuration index

Use this page to look something up: which options work together, and where
each field lives with its base default. The
[configuration reference](configuration_reference.md) explains the meanings,
units and ranges, and how to prepare an input pair.

Three facts about the input apply to everything below:

- **One configuration, two files.** The driver reads the standard and
  advanced files as one configuration. Each field may appear once across the
  pair; its placement in the templates is a reading aid, not a restriction.
- **Omitted and `null` fields.** An omitted field uses its default or the
  selected preset. `null` has a field-specific meaning; it does not always
  disable a feature. See
  [defaults and presets](configuration_reference.md#defaults-presets-and-null)
  and
  [environment precedence](configuration_reference.md#environment-overrides).
- **Where things live.** Geometry sets dimensions and placement; mesh sets
  the discretization. Contact contains friction, model contains the thermal
  and damage switches, and erosion contains removal. Under `limits`, the
  numerical floors, the abort limits and the reporting thresholds have
  separate roles.

To choose a starting configuration and compare its modeling and cost
consequences, read
[Choosing a model path](configuration_reference.md#choosing-a-model-path).
The [glossary](concepts.md#glossary) defines DC, corner force, GP, GC and the
solver abbreviations.

## Compatibility and activation

IMPPY never replaces what you asked for with an alternative formulation.
Unknown keys, duplicate leaves, invalid values and unsupported combinations
are rejected; restrictions that need the actual mesh are checked at mesh
validation. Numeric relations between settings are in the
[cross-parameter checks](configuration_reference.md#cross-parameter-checks).

A disabled feature does not run its constitutive or force law. Its
coefficients are still checked for type and range, so you can prepare them in
advance. Structural dependencies still apply: corner force and whole-cell
correction require impulse mode, and periodic garbage collection requires its
interval.

Every table below reads the same way: a selection, what it requires or
supports, and what is rejected or inactive with it.

### Execution and resources

| Selection                           | Requires / supports                                                                                                                                                                                                                                                                                                                                                                                                                                               | Rejected or inactive                                                                                                                                                                                                                                               |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Serial execution                    | Python or native kernels. `execution.threads` controls the native OpenMP threads; BLAS stays at one thread.                                                                                                                                                                                                                                                                                                                                                       | There is no fallback: an input that needs a missing module is rejected, and a stale build stops the run at solver setup ([run status](output.md#run-status)). An `execution.threads` count above the CPU affinity is rejected at startup, with Python kernels too. |
| MPI execution                       | `parallel.use_mpi=true`, native kernels and at least three ranks, with one computational thread per rank. `execution.use_cpp=null` selects the native kernels automatically.                                                                                                                                                                                                                                                                                      | Fewer than three ranks, an explicit `execution.use_cpp=false`, a rigid projectile, or a multi-rank launch with `parallel.use_mpi=false`.                                                                                                                           |
| Reply teams / core lending          | Ordinary reply teams must fit all node-local ranks' available CPU capacity; an explicit idle-core pool is optional ([`parallel`](configuration_reference.md#parallel)). Lending is also supported with teams of 2–256, the protocol's participant capacity, and the [MPI launch conditions](../installation.md#mpi-execution). Constitutive lending requires contact lending. In serial, contact teams/lending are inactive and constitutive lending is rejected. | CPU oversubscription, conflicting pool/lending setup, or active waiting/invalid affinity with lending at [MPI resource checks](output.md#run-status).                                                                                                              |
| `execution.gc.mode=freeze_periodic` | A positive `refreeze_steps`; the other policies use `null`.                                                                                                                                                                                                                                                                                                                                                                                                       | An interval set under another policy: an inactive periodic cadence is refused, not ignored.                                                                                                                                                                        |

### Material response, integration and viscosity

| Selection                        | Requires / supports                                                                                                                                                            | Rejected or inactive                                                                                                                                                                                                                                          |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model.irs_order=1` / `2`        | Standard / higher quadrature.                                                                                                                                                  | Hourglass control other than `off`, which requires one-point integration.                                                                                                                                                                                     |
| `model.irs_order=0`              | `execution.use_cpp=true`. HEX8 and WEDGE6 cells require a `regularization.hourglass_control` other than `off`; TET4-only meshes have no hourglass modes.                       | Python force kernels, the GP force-barrier DC and strain-rate viscosity. Unstabilized HEX8 and WEDGE6 cells are rejected at mesh validation.                                                                                                                  |
| Hourglass `viscous` / `physical` | One-point integration. Wedges use the viscous law under the physical selection.                                                                                                | Standard or higher integration (`model.irs_order` 1 or 2).                                                                                                                                                                                                    |
| Hourglass `material`             | One-point HEX8 with `hypo`, `gn` and thermal disabled, and a deletion failed-point count of `all` or `1`. It adds eight constitutive points; wedges use viscous stabilization. | The multiplicative (`hyper`) model, Jaumann, thermal coupling and other deletion failed-point counts.                                                                                                                                                         |
| `model.thermal.enable`           | Adiabatic heating, with eligible thermal data on the material cards. `dilatation=true` additionally requires thermal enabled and expansion data.                               | A selected card without a positive `Troom` or `Cp`; `dilatation=true` without thermal enabled, or with either card lacking `thermal.alpha`. The limits of the thermal model are among the [conditions that stop a run](output.md#conditions-that-stop-a-run). |
| Thermal `melt_treatment=damage`  | Damage enabled and a complete damage model on every thermally evolving body; a rigid projectile is exempt. Element deletion is not required.                                   | An evolving body without an enabled complete damage model.                                                                                                                                                                                                    |
| `model.damage.enable`            | At least one enabled deformable body with a complete fracture card. `model.damage.bullet` enables projectile damage.                                                           | An incomplete fracture card on a body whose damage model is enabled.                                                                                                                                                                                          |
| Bulk / strain-rate viscosity     | One law at a time. Strain-rate viscosity requires standard or higher integration; bulk viscosity can coexist with one-point hourglass control.                                 | Both viscosity laws enabled together.                                                                                                                                                                                                                         |

### Removal and distortion control

| Selection                                                               | Requires / supports                                                                                                                                                                                     | Rejected or inactive                                                                                                                           |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `erosion.element_deletion.enable`                                       | Damage enabled, and a failed-point count consistent with the actual constitutive layout.                                                                                                                | Deletion without damage.                                                                                                                       |
| `erosion.collapse_deletion.enable`                                      | Acts on the selected bodies, independently of damage, after the whole-cell check.                                                                                                                       | No companion rejection. The [conditions that stop a run](output.md#conditions-that-stop-a-run) say which stops it cannot prevent.              |
| `erosion.geometric.enable`                                              | Plate removal requires plate damage and a complete fracture card; projectile removal requires a deformable non-Taylor projectile. `bodies=both` requires both conditions.                               | Plate removal without those conditions or under Taylor; projectile removal of a rigid or Taylor projectile.                                    |
| [Projectile-fold rule](configuration_reference.md#projectile-fold-rule) | Applies to plate-only geometric removal with a deformable non-Taylor projectile, and DC either off or selecting both bodies. Keep `erode_folded_bullet_cells=null` for it.                              | Explicitly retaining confirmed folds where the rule applies, or explicitly enabling the rule outside its scope.                                |
| `distortion.dc_mode=impulse`                                            | Optional `impulse.corner`, `dc_cell` and `corner_force.enable`. The body selection is independent; a rigid projectile is excluded.                                                                      | No companion rejection. Its stops are among the [conditions that stop a run](output.md#conditions-that-stop-a-run).                            |
| `distortion.corner_force.enable`                                        | Impulse mode and `distortion.dc_r>0`. It supplements the shared admissibility correction.                                                                                                               | Corner force with `force` or `off`, or with `dc_r=0`.                                                                                          |
| `distortion.dc_mode=force`                                              | GP force barrier, with standard or higher integration. Its activation uses the stretch at integration points, which has a [consequence for the whole-cell check](output.md#conditions-that-stop-a-run). | Corner force and `dc_cell`; one-point integration.                                                                                             |
| `distortion.dc_mode=off`                                                | No DC forces and no projection. Damage, numerical removal and the hard geometry checks keep their own settings.                                                                                         | Corner force and `dc_cell`. The stops of the validity checks are among the [conditions that stop a run](output.md#conditions-that-stop-a-run). |

### Contact, geometry and scenarios

| Selection                         | Requires / supports                                                                                                                                                                                                                                                                                                                                                                               | Rejected or inactive                                                                                                                                                                                    |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `contact.role`                    | One sampling direction: projectile nodes (`bullet_slave` or `auto`) or target nodes (`plate_slave`), in serial and under native MPI ([`contact`](configuration_reference.md#contact)).                                                                                                                                                                                                            | `both`.                                                                                                                                                                                                 |
| Contact friction and damping      | A finite nonnegative `contact.friction.mu`; `contact.damping_ratio` in `[0,1]`; a tangential ratio in `(0,1]`. Positive friction together with damping requires `contact.friction.use_spring_only=true`.                                                                                                                                                                                          | A damper-inclusive Coulomb limit with both friction and normal damping active. Zero friction gives zero tangential force.                                                                               |
| Contact stiffness                 | `contact.kn_beta>0` scales the nodal, element-derived stiffness; [choose the multiplier](configuration_reference.md#choose-the-penalty-multiplier) for the case.                                                                                                                                                                                                                                  | A zero, negative or nonfinite `kn_beta`.                                                                                                                                                                |
| Assemblies / multiple projectiles | Assemblies require `contact.search.surf_all=true`. Multiple projectiles require the deformable ballistic mode and initial bounding cylinders that do not overlap.                                                                                                                                                                                                                                 | Multiple rigid or Taylor projectiles. `two_flange` ignores `geometry.assembly.plate_seating`, `geometry.assembly.flange_pair_gap` and `mesh.assembly.nz_pair_clearance`, but still checks their ranges. |
| `scenario.rigid_bullet`           | Serial, single projectile. Per-body thermal and damage activity follows the bodies that actually evolve.                                                                                                                                                                                                                                                                                          | MPI, Taylor mode, or a nonzero mass override without rigid mode.                                                                                                                                        |
| `benchmark.case=taylor`           | A deformable single projectile, a plate target and the TAYLOR_PLATE anvil; serial, or native MPI with at least three ranks. Taylor clamps the anvil ([`benchmark`](configuration_reference.md#benchmark)). Read the energy reasons (`SAMPLED_ENERGY_DRIFT_LIMIT_EXCEEDED`, `WORK_BALANCE_RESIDUAL_LIMIT_EXCEEDED`) as in the [Taylor cross-check](configuration_reference.md#taylor-cross-check). | A rigid projectile, an assembly target, multiple projectiles and an incompatible target card. Geometric removal keeps its non-Taylor requirements.                                                      |

### Partitioning and output

| Selection                      | Requires / supports                                                                                                                                                              | Rejected or inactive                                                                                                                      |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `parallel.partition.method=gp` | MPI, and cost factors of at least one. A focus weight above one needs a positive radius; a positive front length needs a projectile weight above one.                            | Non-unit edges, or focus or projectile weights above one, with `dolfinx`. Partition classes need `gp` and both cost weights equal to one. |
| Observation controls           | The optional reference fields can be authored directly. Capture needs `debug.contact_diagnostics=true`; the capture, opposite-overlap and residue-dump controls are serial-only. | Capture without contact diagnostics; capture, opposite-overlap or a residue dump with `parallel.use_mpi=true`.                            |
| `output.vtk.enable`            | Available on every admitted modeling path, including material hourglass and removal. Serial Python kernels write it with NumPy/h5py, without native modules.                     | None.                                                                                                                                     |

The whole-cell check, the material-point limits and the numerical solve
tolerances apply under every combination in these tables;
[errors and first actions](output.md#errors-and-first-actions) lists the
stops they cause.

## Input names and the library API

The input files use _public_ names, while the Python API uses the typed
`Config` sections of `imppy/config.py`. Two files connect them:

- `imppy/config_layout.py` translates the public JSON names into the `Config`
  sections, whose attributes the Python API uses. These records prevent field
  assignment, but their dictionaries and arrays remain mutable: treat them as
  read-only.
- The field table in `imppy/config_public.json` maps each public name to its
  internal field. That internal name is the one `run_setup.json` records in
  `config`, an inspection record and not an input template.

The compatibility rules of that map also apply after environment overrides
and when you construct the public solver. Internal settings that are absent
from the map cannot be set through public JSON.

The
[Python API and execution flow](configuration_reference.md#python-api-and-execution-flow)
connects configuration, mesh construction, stepping and output.

## Environment overrides

Recognized `IMPY_*` variables override the input pair. The
[override table](configuration_reference.md#environment-overrides) lists
them, together with the runtime-only variables and those that are rejected
when set. Any other `IMPY_*` name is rejected as unrecognized.

## Input field index

The table gives the base library default of every field, before preset
selection or overrides, and the template that carries it. A **Reference**
field is an accepted input that both templates leave out. You may supply a
field in either file, once.

For units, ranges and resolved values, follow the first component of a name
to the matching section of the
[configuration reference](configuration_reference.md). Template choices can
differ from these base defaults.

| Public field                                          | Base default                                                                    | Location  |
| ----------------------------------------------------- | ------------------------------------------------------------------------------- | --------- |
| `model.irs_order`                                     | `1`                                                                             | standard  |
| `model.constitutive_model`                            | `"hypo"`                                                                        | standard  |
| `model.stress_rate`                                   | `"gn"`                                                                          | standard  |
| `model.thermal.enable`                                | `false`                                                                         | standard  |
| `model.thermal.dilatation`                            | `false`                                                                         | standard  |
| `model.thermal.beta`                                  | `1.0`                                                                           | advanced  |
| `model.thermal.damage_heat_fraction`                  | `0.0`                                                                           | advanced  |
| `model.thermal.theta_max`                             | `0.99`                                                                          | advanced  |
| `model.thermal.melt_treatment`                        | `"abort"`                                                                       | advanced  |
| `model.damage.enable`                                 | `true`                                                                          | standard  |
| `model.damage.bullet`                                 | `false`                                                                         | standard  |
| `erosion.element_deletion.enable`                     | `true`                                                                          | standard  |
| `erosion.element_deletion.min_failed_points`          | `1`                                                                             | standard  |
| `limits.floors.j_min`                                 | `1e-06`                                                                         | advanced  |
| `limits.floors.j_inv_min`                             | `0.01`                                                                          | advanced  |
| `limits.floors.j_comp_min`                            | `0.3`                                                                           | advanced  |
| `limits.abort.j_gp_abort`                             | `0.05`                                                                          | advanced  |
| `limits.abort.sigma_gp_abort`                         | `0.02`                                                                          | advanced  |
| `limits.abort.j_abort_min`                            | `1e-10`                                                                         | advanced  |
| `limits.abort.cell_jacobian_min`                      | `1e-08`                                                                         | advanced  |
| `limits.abort.cell_jacobian_max_depth`                | `6`                                                                             | advanced  |
| `limits.report.validity_j_min`                        | `0.85`                                                                          | advanced  |
| `limits.report.validity_sigma_min`                    | `0.5`                                                                           | advanced  |
| `erosion.orphan_node_treatment`                       | `"retain"`                                                                      | advanced  |
| `time.t_end`                                          | `5e-05`                                                                         | standard  |
| `time.cfl_safety`                                     | `0.9`                                                                           | standard  |
| `time.contact_cfl`                                    | `null`                                                                          | advanced  |
| `time.step_growth`                                    | `true`                                                                          | advanced  |
| `time.dt_min_factor`                                  | `0.01`                                                                          | advanced  |
| `time.plastic_adaptive_dt.enable`                     | `false`                                                                         | advanced  |
| `time.plastic_adaptive_dt.tol`                        | `0.001`                                                                         | advanced  |
| `time.plastic_adaptive_dt.reduce_min`                 | `0.05`                                                                          | advanced  |
| `time.dt_composite.enable`                            | `false`                                                                         | advanced  |
| `time.dt_composite.work_residual_limit`               | `null`                                                                          | advanced  |
| `limits.report.energy_closure_tol`                    | `0.015`                                                                         | advanced  |
| `limits.report.stability_cfl_max`                     | `0.9`                                                                           | reference |
| `limits.report.stability_contact_cfl_max`             | `0.5`                                                                           | reference |
| `scenario.v_bullet`                                   | `500.0`                                                                         | standard  |
| `scenario.rigid_bullet.enable`                        | `false`                                                                         | standard  |
| `scenario.rigid_bullet.mass_override`                 | `0.0`                                                                           | advanced  |
| `materials.bullet_density_scale`                      | `1.0`                                                                           | advanced  |
| `contact.friction.mu`                                 | `0.3`                                                                           | standard  |
| `benchmark.case`                                      | `"none"`                                                                        | standard  |
| `contact.role`                                        | `"bullet_slave"`                                                                | standard  |
| `contact.kn_beta`                                     | `1.0`                                                                           | standard  |
| `contact.damping_ratio`                               | `0.0`                                                                           | standard  |
| `contact.retention_transits`                          | `3.0`                                                                           | advanced  |
| `contact.search.surf_all`                             | `true`                                                                          | advanced  |
| `contact.search.dip_factor_fwd`                       | `2.0`                                                                           | advanced  |
| `contact.search.rev_topk`                             | `8`                                                                             | advanced  |
| `contact.search.quad_degeneracy_eps`                  | `1e-06`                                                                         | advanced  |
| `contact.friction.penalty_factor`                     | `0.5`                                                                           | advanced  |
| `contact.friction.use_spring_only`                    | `true`                                                                          | advanced  |
| `scenario.rigid_bullet.kin_contact`                   | `true`                                                                          | advanced  |
| `limits.report.pen_target_fraction`                   | `0.1`                                                                           | advanced  |
| `distortion.dc_mode`                                  | `"off"`                                                                         | standard  |
| `distortion.dc_bodies`                                | `"both"`                                                                        | standard  |
| `distortion.corner_force.enable`                      | `false`                                                                         | standard  |
| `distortion.dc_r`                                     | `0.1`                                                                           | advanced  |
| `distortion.dc_r_act`                                 | `0.2`                                                                           | advanced  |
| `distortion.dc_d_floor`                               | `0.005`                                                                         | advanced  |
| `distortion.impulse.corner`                           | `true`                                                                          | advanced  |
| `distortion.dc_cell`                                  | `false`                                                                         | advanced  |
| `distortion.impulse.speed.fast_rows`                  | `false`                                                                         | advanced  |
| `distortion.impulse.speed.scan_prefilter`             | `false`                                                                         | advanced  |
| `distortion.impulse.speed.colour_deferred_completion` | `false`                                                                         | advanced  |
| `distortion.impulse.speed.coarse_persistent_worker`   | `false`                                                                         | advanced  |
| `distortion.corner_force.beta`                        | `0.08506944444444464`                                                           | advanced  |
| `erosion.collapse_deletion.enable`                    | `true`                                                                          | standard  |
| `erosion.collapse_deletion.bodies`                    | `"both"`                                                                        | standard  |
| `erosion.geometric.enable`                            | `true`                                                                          | standard  |
| `erosion.geometric.bodies`                            | `"plate"`                                                                       | standard  |
| `erosion.geometric.j_min`                             | `0.05`                                                                          | advanced  |
| `erosion.geometric.erode_folded_bullet_cells`         | `null`                                                                          | standard  |
| `regularization.bulk_visc.enable`                     | `true`                                                                          | standard  |
| `regularization.bulk_visc.b1`                         | `0.06`                                                                          | advanced  |
| `regularization.bulk_visc.b2`                         | `1.2`                                                                           | advanced  |
| `regularization.hourglass_control`                    | `"off"`                                                                         | standard  |
| `regularization.strain_rate_viscosity.enable`         | `false`                                                                         | advanced  |
| `regularization.strain_rate_viscosity.c1`             | `0.3`                                                                           | advanced  |
| `regularization.strain_rate_viscosity.c2`             | `0.8`                                                                           | advanced  |
| `geometry.target`                                     | `"plate"`                                                                       | standard  |
| `geometry.plate.lx`                                   | `0.08`                                                                          | standard  |
| `geometry.plate.ly`                                   | `0.1`                                                                           | standard  |
| `geometry.plate.thickness`                            | `0.004`                                                                         | standard  |
| `geometry.bullet.preset`                              | `"legacy"`                                                                      | standard  |
| `geometry.bullet.radius`                              | `0.005`                                                                         | standard  |
| `geometry.bullet.length`                              | `0.0219`                                                                        | standard  |
| `geometry.bullet.nose_type`                           | `"hemi"`                                                                        | standard  |
| `geometry.bullet.nose_length`                         | `null`                                                                          | standard  |
| `geometry.bullet.tip_radius`                          | `null`                                                                          | standard  |
| `geometry.bullet.tip_truncation`                      | `0.00015`                                                                       | standard  |
| `geometry.impact.x0`                                  | `0.0`                                                                           | standard  |
| `geometry.impact.y0`                                  | `0.0`                                                                           | standard  |
| `geometry.impact.tip_z`                               | `-0.0001`                                                                       | standard  |
| `geometry.impact.tilt_deg`                            | `0.0`                                                                           | standard  |
| `geometry.impact.bullets`                             | `null` — one fallback projectile at x0/y0                                       | standard  |
| `mesh.plate.nz`                                       | `4`                                                                             | standard  |
| `mesh.plate.h_outer_factor`                           | `5.0`                                                                           | standard  |
| `mesh.plate.optimize_2d`                              | `true`                                                                          | advanced  |
| `mesh.bullet.ntheta`                                  | `12`                                                                            | standard  |
| `mesh.bullet.nr`                                      | `3`                                                                             | standard  |
| `mesh.bullet.nz_cyl`                                  | `5`                                                                             | standard  |
| `mesh.bullet.nz_nose`                                 | `8`                                                                             | standard  |
| `mesh.bullet.core_fraction`                           | `0.4`                                                                           | advanced  |
| `mesh.refinement.zones`                               | `null`                                                                          | standard  |
| `mesh.refinement.ring_radius_factor`                  | `1.25`                                                                          | advanced  |
| `mesh.refinement.ring_h_factor`                       | `1.5`                                                                           | advanced  |
| `output.probe.x0`                                     | `0.0`                                                                           | standard  |
| `output.probe.y0`                                     | `0.0`                                                                           | standard  |
| `output.probe.r`                                      | `0.005`                                                                         | standard  |
| `output.probe.z`                                      | `0.001`                                                                         | standard  |
| `geometry.assembly.bushing_profile`                   | `"two_flange"`                                                                  | standard  |
| `geometry.assembly.plate_seating`                     | `"centered"` — four_flange, omitted or null: end_faces; inactive for two_flange | standard  |
| `geometry.assembly.flange_radius`                     | `0.01`                                                                          | standard  |
| `geometry.assembly.shaft_radius`                      | `0.004`                                                                         | standard  |
| `geometry.assembly.flange_thickness`                  | `0.004`                                                                         | standard  |
| `geometry.assembly.shaft_length`                      | `0.015`                                                                         | standard  |
| `geometry.assembly.flange_pair_gap`                   | `0.005`                                                                         | standard  |
| `geometry.assembly.centers`                           | `[[0.035, 0.035], [0.035, -0.035], [-0.035, -0.035], [-0.035, 0.035]]`          | standard  |
| `mesh.assembly.nz_flange`                             | `2`                                                                             | standard  |
| `mesh.assembly.nz_shaft`                              | `3`                                                                             | standard  |
| `mesh.assembly.nz_pair_clearance`                     | `1`                                                                             | standard  |
| `mesh.assembly.n_shaft`                               | `10`                                                                            | standard  |
| `mesh.assembly.n_flange`                              | `10`                                                                            | standard  |
| `materials.plate`                                     | `"AL2024-T3"`                                                                   | standard  |
| `materials.bullet`                                    | `"WELDOX460E"`                                                                  | standard  |
| `output.console`                                      | `"standard"`                                                                    | advanced  |
| `output.archive_sources`                              | `true`                                                                          | standard  |
| `output.mon_every`                                    | `50`                                                                            | standard  |
| `output.vtk.enable`                                   | `true`                                                                          | standard  |
| `output.vtk.asynchronous`                             | `false`                                                                         | advanced  |
| `output.vtk.gzip`                                     | `4`                                                                             | advanced  |
| `output.plastic_cells`                                | `false`                                                                         | advanced  |
| `execution.threads`                                   | `4`                                                                             | standard  |
| `debug.contact_diagnostics`                           | `false`                                                                         | reference |
| `debug.timestep_terms`                                | `false`                                                                         | reference |
| `debug.event_timers`                                  | `0`                                                                             | reference |
| `debug.capture`                                       | `[]`                                                                            | reference |
| `execution.use_cpp`                                   | `false` — omitted or null: serial Python / MPI native                           | standard  |
| `parallel.use_mpi`                                    | `false`                                                                         | standard  |
| `parallel.contact.query_batch`                        | `1024`                                                                          | advanced  |
| `parallel.contact.max_concurrent_messages`            | `8`                                                                             | advanced  |
| `parallel.contact.balance_interval`                   | `1`                                                                             | advanced  |
| `parallel.contact.reply_threads`                      | `1`                                                                             | advanced  |
| `parallel.lending.contact`                            | `"off"`                                                                         | advanced  |
| `parallel.lending.constitutive`                       | `"off"`                                                                         | advanced  |
| `parallel.lending.min_request_bytes`                  | `0`                                                                             | advanced  |
| `execution.omp_wait_policy`                           | `"auto"`                                                                        | advanced  |
| `parallel.partition.method`                           | `"dolfinx"`                                                                     | advanced  |
| `parallel.partition.gp.edges`                         | `"unit"`                                                                        | advanced  |
| `parallel.partition.gp.focus_radius`                  | `0.0`                                                                           | advanced  |
| `parallel.partition.gp.focus_weight`                  | `1.0`                                                                           | advanced  |
| `parallel.partition.gp.bullet_weight`                 | `1.0`                                                                           | advanced  |
| `parallel.partition.gp.bullet_front`                  | `0.0`                                                                           | advanced  |
| `parallel.partition.gp.classes`                       | `""`                                                                            | advanced  |
| `execution.gc.mode`                                   | `"freeze"`                                                                      | advanced  |
| `execution.gc.refreeze_steps`                         | `null`                                                                          | advanced  |
| `solvers.rtol`                                        | `1e-10`                                                                         | advanced  |
| `solvers.fe_factor`                                   | `8.0`                                                                           | advanced  |
| `solvers.dc.max_sweeps`                               | `100`                                                                           | advanced  |
| `solvers.dc.relaxation`                               | `1.0`                                                                           | advanced  |
| `solvers.dc.stretch_atol`                             | `1e-12`                                                                         | advanced  |
| `solvers.dc.jacobian_atol`                            | `1e-12`                                                                         | advanced  |
| `solvers.dc.cell_max_passes`                          | `16`                                                                            | advanced  |
| `solvers.kin.max_sweeps`                              | `100`                                                                           | advanced  |
| `solvers.kin.gap_rel`                                 | `1e-09`                                                                         | advanced  |
| `solvers.kin.i_cond_rel`                              | `1e-12`                                                                         | advanced  |
| `debug.store_strain_tensors`                          | `false`                                                                         | advanced  |
| `debug.fric_debug`                                    | `false`                                                                         | reference |
| `debug.kink_diagnostic`                               | `false`                                                                         | reference |
| `debug.dc_debug`                                      | `false`                                                                         | reference |
| `debug.pd_probe`                                      | `false`                                                                         | reference |
| `debug.opposite_overlap`                              | `false`                                                                         | reference |
| `debug.residue_dump_step`                             | `-1`                                                                            | reference |
| `debug.contact_event_trace`                           | `false`                                                                         | reference |
