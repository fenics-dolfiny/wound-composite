# Configuration index

- [Find a field](#input-field-index) by section, base default and template.
- [Check compatibility](#compatibility-and-activation) before combining options.
- [Prepare and validate the input pair](configuration_reference.md#prepare-an-input)
  or [compare model choices](configuration_reference.md#choosing-a-model-path).
- [Look up an environment variable](configuration_reference.md#environment-overrides)
  or [match a run record to an input name](#input-names-and-the-library-api).

## Input field index

Each field can appear **once** across the
[standard](../../demo/imppy/config.template.json) and
[advanced](../../demo/imppy/config.advanced.template.json) files, in either
file. **Reference** means both templates omit the field. The tables show
library defaults before [presets and overrides](configuration_reference.md#defaults-presets-and-null).
Follow a section name for units, ranges and the meaning of `null`.

[Case](#case-and-geometry) · [Materials](#materials-and-integration) ·
[Contact](#contact-and-removal) · [Time](#time-and-limits) ·
[Distortion](#distortion-and-solvers) · [Execution](#execution-and-mpi) ·
[Output](#output-and-diagnostics)

### Case and geometry

[`scenario`](configuration_reference.md#scenario) · [`benchmark`](configuration_reference.md#benchmark) · [`geometry`](configuration_reference.md#geometry) · [`mesh`](configuration_reference.md#mesh)

| Public field                          | Base default                                                               | Template |
| ------------------------------------- | -------------------------------------------------------------------------- | -------- |
| `scenario.v_bullet`                   | `500.0`                                                                    | standard |
| `scenario.rigid_bullet.enable`        | `false`                                                                    | standard |
| `scenario.rigid_bullet.mass_override` | `0.0`                                                                      | advanced |
| `scenario.rigid_bullet.kin_contact`   | `true`                                                                     | advanced |
| `benchmark.case`                      | `"none"`                                                                   | standard |
| `geometry.target`                     | `"plate"`                                                                  | standard |
| `geometry.plate.lx`                   | `0.08`                                                                     | standard |
| `geometry.plate.ly`                   | `0.1`                                                                      | standard |
| `geometry.plate.thickness`            | `0.004`                                                                    | standard |
| `geometry.bullet.preset`              | `"legacy"`                                                                 | standard |
| `geometry.bullet.radius`              | `0.005`                                                                    | standard |
| `geometry.bullet.length`              | `0.0219`                                                                   | standard |
| `geometry.bullet.nose_type`           | `"hemi"`                                                                   | standard |
| `geometry.bullet.nose_length`         | `null`                                                                     | standard |
| `geometry.bullet.tip_radius`          | `null`                                                                     | standard |
| `geometry.bullet.tip_truncation`      | `0.00015`                                                                  | standard |
| `geometry.impact.x0`                  | `0.0`                                                                      | standard |
| `geometry.impact.y0`                  | `0.0`                                                                      | standard |
| `geometry.impact.tip_z`               | `-0.0001`                                                                  | standard |
| `geometry.impact.tilt_deg`            | `0.0`                                                                      | standard |
| `geometry.impact.bullets`             | `null` (one instance at `x0`, `y0`)                                        | standard |
| `geometry.assembly.bushing_profile`   | `"two_flange"`                                                             | standard |
| `geometry.assembly.plate_seating`     | `"centered"` (ignored by `two_flange`, `four_flange` inherits `end_faces`) | standard |
| `geometry.assembly.flange_radius`     | `0.01`                                                                     | standard |
| `geometry.assembly.shaft_radius`      | `0.004`                                                                    | standard |
| `geometry.assembly.flange_thickness`  | `0.004`                                                                    | standard |
| `geometry.assembly.shaft_length`      | `0.015`                                                                    | standard |
| `geometry.assembly.flange_pair_gap`   | `0.005`                                                                    | standard |
| `geometry.assembly.centers`           | `[[0.035, 0.035], [0.035, -0.035], [-0.035, -0.035], [-0.035, 0.035]]`     | standard |
| `mesh.plate.nz`                       | `4`                                                                        | standard |
| `mesh.plate.h_outer_factor`           | `5.0`                                                                      | standard |
| `mesh.plate.optimize_2d`              | `true`                                                                     | advanced |
| `mesh.bullet.ntheta`                  | `12`                                                                       | standard |
| `mesh.bullet.nr`                      | `3`                                                                        | standard |
| `mesh.bullet.nz_cyl`                  | `5`                                                                        | standard |
| `mesh.bullet.nz_nose`                 | `8`                                                                        | standard |
| `mesh.bullet.core_fraction`           | `0.4`                                                                      | advanced |
| `mesh.refinement.zones`               | `null`                                                                     | standard |
| `mesh.refinement.ring_radius_factor`  | `1.25`                                                                     | advanced |
| `mesh.refinement.ring_h_factor`       | `1.5`                                                                      | advanced |
| `mesh.assembly.nz_flange`             | `2`                                                                        | standard |
| `mesh.assembly.nz_shaft`              | `3`                                                                        | standard |
| `mesh.assembly.nz_pair_clearance`     | `1`                                                                        | standard |
| `mesh.assembly.n_shaft`               | `10`                                                                       | standard |
| `mesh.assembly.n_flange`              | `10`                                                                       | standard |

### Materials and integration

[`model`](configuration_reference.md#model) · [`materials`](configuration_reference.md#materials) · [`regularization`](configuration_reference.md#regularization)

| Public field                                  | Base default   | Template |
| --------------------------------------------- | -------------- | -------- |
| `model.irs_order`                             | `1`            | standard |
| `model.constitutive_model`                    | `"hypo"`       | standard |
| `model.stress_rate`                           | `"gn"`         | standard |
| `model.thermal.enable`                        | `false`        | standard |
| `model.thermal.dilatation`                    | `false`        | standard |
| `model.thermal.beta`                          | `1.0`          | advanced |
| `model.thermal.damage_heat_fraction`          | `0.0`          | advanced |
| `model.thermal.theta_max`                     | `0.99`         | advanced |
| `model.thermal.melt_treatment`                | `"abort"`      | advanced |
| `model.damage.enable`                         | `true`         | standard |
| `model.damage.bullet`                         | `false`        | standard |
| `materials.bullet_density_scale`              | `1.0`          | advanced |
| `materials.plate`                             | `"AL2024-T3"`  | standard |
| `materials.bullet`                            | `"WELDOX460E"` | standard |
| `regularization.bulk_visc.enable`             | `true`         | standard |
| `regularization.bulk_visc.b1`                 | `0.06`         | advanced |
| `regularization.bulk_visc.b2`                 | `1.2`          | advanced |
| `regularization.hourglass_control`            | `"off"`        | standard |
| `regularization.strain_rate_viscosity.enable` | `false`        | advanced |
| `regularization.strain_rate_viscosity.c1`     | `0.3`          | advanced |
| `regularization.strain_rate_viscosity.c2`     | `0.8`          | advanced |

### Contact and removal

[`contact`](configuration_reference.md#contact) · [`erosion`](configuration_reference.md#erosion)

| Public field                                  | Base default     | Template |
| --------------------------------------------- | ---------------- | -------- |
| `contact.friction.mu`                         | `0.3`            | standard |
| `contact.role`                                | `"bullet_slave"` | standard |
| `contact.kn_beta`                             | `1.0`            | standard |
| `contact.damping_ratio`                       | `0.0`            | standard |
| `contact.retention_transits`                  | `3.0`            | advanced |
| `contact.search.surf_all`                     | `true`           | advanced |
| `contact.search.dip_factor_fwd`               | `2.0`            | advanced |
| `contact.search.rev_topk`                     | `8`              | advanced |
| `contact.search.quad_degeneracy_eps`          | `1e-06`          | advanced |
| `contact.friction.penalty_factor`             | `0.5`            | advanced |
| `contact.friction.use_spring_only`            | `true`           | advanced |
| `erosion.element_deletion.enable`             | `true`           | standard |
| `erosion.element_deletion.min_failed_points`  | `1`              | standard |
| `erosion.orphan_node_treatment`               | `"retain"`       | advanced |
| `erosion.collapse_deletion.enable`            | `true`           | standard |
| `erosion.collapse_deletion.bodies`            | `"both"`         | standard |
| `erosion.geometric.enable`                    | `true`           | standard |
| `erosion.geometric.bodies`                    | `"plate"`        | standard |
| `erosion.geometric.j_min`                     | `0.05`           | advanced |
| `erosion.geometric.erode_folded_bullet_cells` | `null`           | standard |

### Time and limits

[`time`](configuration_reference.md#time) · [`limits`](configuration_reference.md#limits)

| Public field                              | Base default | Template  |
| ----------------------------------------- | ------------ | --------- |
| `time.t_end`                              | `5e-05`      | standard  |
| `time.cfl_safety`                         | `0.9`        | standard  |
| `time.contact_cfl`                        | `null`       | advanced  |
| `time.step_growth`                        | `true`       | advanced  |
| `time.dt_min_factor`                      | `0.01`       | advanced  |
| `time.plastic_adaptive_dt.enable`         | `false`      | advanced  |
| `time.plastic_adaptive_dt.tol`            | `0.001`      | advanced  |
| `time.plastic_adaptive_dt.reduce_min`     | `0.05`       | advanced  |
| `time.dt_composite.enable`                | `false`      | advanced  |
| `time.dt_composite.work_residual_limit`   | `null`       | advanced  |
| `limits.floors.j_min`                     | `1e-06`      | advanced  |
| `limits.floors.j_inv_min`                 | `0.01`       | advanced  |
| `limits.floors.j_comp_min`                | `0.3`        | advanced  |
| `limits.abort.j_gp_abort`                 | `0.05`       | advanced  |
| `limits.abort.sigma_gp_abort`             | `0.02`       | advanced  |
| `limits.abort.j_abort_min`                | `1e-10`      | advanced  |
| `limits.abort.cell_jacobian_min`          | `1e-08`      | advanced  |
| `limits.abort.cell_jacobian_max_depth`    | `6`          | advanced  |
| `limits.report.validity_j_min`            | `0.85`       | advanced  |
| `limits.report.validity_sigma_min`        | `0.5`        | advanced  |
| `limits.report.energy_closure_tol`        | `0.015`      | advanced  |
| `limits.report.stability_cfl_max`         | `0.9`        | reference |
| `limits.report.stability_contact_cfl_max` | `0.5`        | reference |
| `limits.report.pen_target_fraction`       | `0.1`        | advanced  |

### Distortion and solvers

[`distortion`](configuration_reference.md#distortion) · [`solvers`](configuration_reference.md#solvers)

| Public field                                          | Base default          | Template |
| ----------------------------------------------------- | --------------------- | -------- |
| `distortion.dc_mode`                                  | `"off"`               | standard |
| `distortion.dc_bodies`                                | `"both"`              | standard |
| `distortion.corner_force.enable`                      | `false`               | standard |
| `distortion.dc_r`                                     | `0.1`                 | advanced |
| `distortion.dc_r_act`                                 | `0.2`                 | advanced |
| `distortion.dc_d_floor`                               | `0.005`               | advanced |
| `distortion.impulse.corner`                           | `true`                | advanced |
| `distortion.dc_cell`                                  | `false`               | advanced |
| `distortion.impulse.speed.fast_rows`                  | `false`               | advanced |
| `distortion.impulse.speed.scan_prefilter`             | `false`               | advanced |
| `distortion.impulse.speed.colour_deferred_completion` | `false`               | advanced |
| `distortion.impulse.speed.coarse_persistent_worker`   | `false`               | advanced |
| `distortion.corner_force.beta`                        | `0.08506944444444464` | advanced |
| `solvers.rtol`                                        | `1e-10`               | advanced |
| `solvers.fe_factor`                                   | `8.0`                 | advanced |
| `solvers.dc.max_sweeps`                               | `100`                 | advanced |
| `solvers.dc.relaxation`                               | `1.0`                 | advanced |
| `solvers.dc.stretch_atol`                             | `1e-12`               | advanced |
| `solvers.dc.jacobian_atol`                            | `1e-12`               | advanced |
| `solvers.dc.cell_max_passes`                          | `16`                  | advanced |
| `solvers.kin.max_sweeps`                              | `100`                 | advanced |
| `solvers.kin.gap_rel`                                 | `1e-09`               | advanced |
| `solvers.kin.i_cond_rel`                              | `1e-12`               | advanced |

### Execution and MPI

[`execution`](configuration_reference.md#execution) · [`parallel`](configuration_reference.md#parallel)

| Public field                               | Base default                                                                      | Template |
| ------------------------------------------ | --------------------------------------------------------------------------------- | -------- |
| `execution.threads`                        | `4`                                                                               | standard |
| `execution.use_cpp`                        | `false` (`null` or omitted selects Python in serial and native kernels under MPI) | standard |
| `execution.omp_wait_policy`                | `"auto"`                                                                          | advanced |
| `execution.gc.mode`                        | `"freeze"`                                                                        | advanced |
| `execution.gc.refreeze_steps`              | `null`                                                                            | advanced |
| `parallel.use_mpi`                         | `false`                                                                           | standard |
| `parallel.contact.query_batch`             | `1024`                                                                            | advanced |
| `parallel.contact.max_concurrent_messages` | `8`                                                                               | advanced |
| `parallel.contact.balance_interval`        | `1`                                                                               | advanced |
| `parallel.contact.reply_threads`           | `1`                                                                               | advanced |
| `parallel.lending.contact`                 | `"off"`                                                                           | advanced |
| `parallel.lending.constitutive`            | `"off"`                                                                           | advanced |
| `parallel.lending.min_request_bytes`       | `0`                                                                               | advanced |
| `parallel.partition.method`                | `"dolfinx"`                                                                       | advanced |
| `parallel.partition.gp.edges`              | `"unit"`                                                                          | advanced |
| `parallel.partition.gp.focus_radius`       | `0.0`                                                                             | advanced |
| `parallel.partition.gp.focus_weight`       | `1.0`                                                                             | advanced |
| `parallel.partition.gp.bullet_weight`      | `1.0`                                                                             | advanced |
| `parallel.partition.gp.bullet_front`       | `0.0`                                                                             | advanced |
| `parallel.partition.gp.classes`            | `""`                                                                              | advanced |

### Output and diagnostics

[`output`](configuration_reference.md#output) · [`debug`](configuration_reference.md#debug)

| Public field                 | Base default | Template  |
| ---------------------------- | ------------ | --------- |
| `output.probe.x0`            | `0.0`        | standard  |
| `output.probe.y0`            | `0.0`        | standard  |
| `output.probe.r`             | `0.005`      | standard  |
| `output.probe.z`             | `0.001`      | standard  |
| `output.console`             | `"standard"` | advanced  |
| `output.archive_sources`     | `true`       | standard  |
| `output.mon_every`           | `50`         | standard  |
| `output.vtk.enable`          | `true`       | standard  |
| `output.vtk.asynchronous`    | `false`      | advanced  |
| `output.vtk.gzip`            | `4`          | advanced  |
| `output.plastic_cells`       | `false`      | advanced  |
| `debug.contact_diagnostics`  | `false`      | reference |
| `debug.timestep_terms`       | `false`      | reference |
| `debug.event_timers`         | `0`          | reference |
| `debug.capture`              | `[]`         | reference |
| `debug.store_strain_tensors` | `false`      | advanced  |
| `debug.fric_debug`           | `false`      | reference |
| `debug.kink_diagnostic`      | `false`      | reference |
| `debug.dc_debug`             | `false`      | reference |
| `debug.pd_probe`             | `false`      | reference |
| `debug.opposite_overlap`     | `false`      | reference |
| `debug.residue_dump_step`    | `-1`         | reference |
| `debug.contact_event_trace`  | `false`      | reference |

## Compatibility and activation

IMPPY checks types and ranges even for disabled features. It rejects
unknown fields, duplicate settings and unsupported combinations. Some checks
need the actual mesh. See also [numeric constraints](configuration_reference.md#cross-parameter-checks),
[conditions that stop a run](output.md#conditions-that-stop-a-run) and the
[glossary](concepts.md#glossary).

[Execution](#execution-and-resources) ·
[Integration](#material-response-integration-and-viscosity) ·
[Removal](#removal-and-distortion-control) ·
[Contact](#contact-geometry-and-scenarios) ·
[Partitioning](#partitioning-and-output)

### Execution and resources

| Selection                                                              | Requirements and limits                                                                                                                                                                                                                       |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Serial](configuration_reference.md#execution)                         | Python or native kernels. `execution.threads` controls native OpenMP and must fit the CPU allocation even with Python kernels. BLAS uses one thread.                                                                                          |
| [MPI](running.md#mpi-execution)                                        | Multiple ranks require `parallel.use_mpi=true`. Use at least three ranks and native kernels (`execution.use_cpp=true`, omitted or `null`). MPI forces one computational thread per rank. Explicit `false` and rigid projectiles are rejected. |
| Native kernels                                                         | Missing modules cause input rejection. A stale build [stops solver setup](output.md#run-status).                                                                                                                                              |
| [Reply teams](configuration_reference.md#reply-teams-and-core-lending) | Ordinary teams on each node must fit their CPU masks concurrently. An idle-core pool is optional. Contact teams and lending are inactive in serial.                                                                                           |
| [Core lending](running.md#core-lending)                                | Contact lending requires 2–256 reply threads and a positive request threshold. Under MPI it also needs Linux, distinct single-CPU bindings, passive waiting and no idle-core pool. Constitutive lending requires MPI and contact lending.     |
| `execution.gc.mode`                                                    | `freeze_periodic` requires a positive integer `refreeze_steps`. Every other mode requires `null`.                                                                                                                                             |

### Material response, integration and viscosity

| Selection                                                      | Requirements and limits                                                                                                                                                                                                |
| -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model.irs_order=1` or `2`                                     | Standard or higher quadrature requires `regularization.hourglass_control="off"`.                                                                                                                                       |
| `model.irs_order=0`                                            | One-point integration requires native kernels. HEX8 and WEDGE6 need hourglass control at mesh validation. TET4 has no hourglass modes. One-point integration excludes both force-barrier DC and strain-rate viscosity. |
| [Hourglass control](configuration_reference.md#regularization) | `viscous`, `physical` and `material` all require one-point integration. Wedges always use the viscous law when stabilized.                                                                                             |
| `hourglass_control="material"`                                 | Adds eight constitutive points on HEX8. Requires `hypo`, `gn`, thermal coupling off and `min_failed_points` of `"all"` or `1`.                                                                                         |
| `model.thermal.enable`                                         | Both cards need positive `Troom` and `Cp`. Thermal expansion also requires heating enabled and `thermal.alpha` on both cards.                                                                                          |
| [Melt as damage](configuration_reference.md#melt-handling)     | With heating on, every thermally evolving body needs damage enabled and a complete fracture card. Element deletion is optional.                                                                                        |
| `model.damage.enable`                                          | At least one damage-enabled deformable body needs a complete fracture card. An incomplete card on any such body fails validation. `model.damage.bullet` selects projectile damage.                                     |
| Viscosity                                                      | Use at most one law. Strain-rate viscosity needs standard or higher integration. Bulk viscosity also works with one-point hourglass control.                                                                           |

### Removal and distortion control

| Selection                                                               | Requirements and limits                                                                                                                                                                                       |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `erosion.element_deletion.enable`                                       | Requires damage and a failed-point count that fits each eligible cell.                                                                                                                                        |
| `erosion.collapse_deletion.enable`                                      | Acts on selected bodies independently of damage, after the whole-cell check. It cannot prevent an earlier stop.                                                                                               |
| `erosion.geometric.enable`                                              | Unavailable in Taylor mode. Plate removal needs plate damage and a complete fracture card. Projectile removal needs a deformable projectile. `bodies="both"` requires both conditions.                        |
| [Projectile-fold rule](configuration_reference.md#projectile-fold-rule) | Applies to plate-only geometric removal with a deformable non-Taylor projectile and DC off or covering both bodies. `erode_folded_bullet_cells=null` follows this rule. An explicit value must agree with it. |
| `distortion.dc_mode="impulse"`                                          | Allows `impulse.corner`, `dc_cell` and `corner_force.enable`. DC selects bodies independently of removal and excludes rigid projectiles.                                                                      |
| `distortion.corner_force.enable`                                        | Requires impulse mode and `distortion.dc_r>0`.                                                                                                                                                                |
| `distortion.dc_mode="force"`                                            | The GP barrier needs standard or higher integration. The whole-cell check can fail before the barrier activates. Disable corner force and `dc_cell`.                                                          |
| `distortion.dc_mode="off"`                                              | Disable corner force and `dc_cell`. Damage, numerical removal and geometry checks remain independent of DC.                                                                                                   |

### Contact, geometry and scenarios

| Selection                                                              | Requirements and limits                                                                                                                                                                                     |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`contact.role`](configuration_reference.md#contact)                   | Choose one sampling direction in serial or MPI. `bullet_slave` and `auto` use projectile nodes. `plate_slave` uses target nodes. `both` is invalid.                                                         |
| Friction and damping                                                   | Use finite `mu>=0`, `damping_ratio` in [0,1] and `penalty_factor` in (0,1]. Positive friction and damping together need `contact.friction.use_spring_only=true`. Zero friction gives zero tangential force. |
| Contact stiffness                                                      | [`contact.kn_beta`](configuration_reference.md#choose-the-penalty-multiplier) must be finite and positive. It multiplies the element-derived nodal stiffness.                                               |
| [Assembly](configuration_reference.md#assembly-dimensions)             | Requires `contact.search.surf_all=true`. `two_flange` validates but ignores `plate_seating`, `flange_pair_gap` and `nz_pair_clearance`.                                                                     |
| [Multiple projectiles](configuration_reference.md#several-projectiles) | Require deformable bodies outside Taylor mode with nonoverlapping initial bounding cylinders. There is no contact between projectiles.                                                                      |
| `scenario.rigid_bullet.enable`                                         | Serial, single projectile, outside Taylor mode. The rigid body has no thermal or damage evolution. Only rigid mode accepts a nonzero mass override.                                                         |
| [Taylor cross-check](configuration_reference.md#taylor-cross-check)    | One deformable projectile, a plate target, a clamped `TAYLOR_PLATE` anvil and geometric removal off. Supports serial and native MPI. Change the template's default damage settings for the anvil.           |

### Partitioning and output

| Selection                                                          | Requirements and limits                                                                                                                                                                             |
| ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`parallel.partition.method`](configuration_reference.md#parallel) | `gp` requires MPI. `dolfinx` requires unit edge weights and unit cost factors.                                                                                                                      |
| GP costs and classes                                               | Both weights must be at least one. A focus weight above one needs a positive radius. A positive front length needs projectile weight above one. Classes require `gp` and both weights equal to one. |
| [Debugging](configuration_reference.md#debug)                      | `debug.capture`, `debug.opposite_overlap` and residue dumps are serial only. Capture also requires `debug.contact_diagnostics=true`.                                                                |
| `output.vtk.enable`                                                | Works with every supported model, including material hourglass and removal. Serial Python kernels use NumPy and h5py.                                                                               |
| `--bushing-loads`                                                  | Requires an assembly with unconstrained bushing nodes and the same option on every rank. See the [bushing load file](output.md#bushing-load-file).                                                  |

## Input names and the library API

The [input map](../../imppy/config_public.json) pairs each public name
with the internal name used by Python's `Config`, `dump_config` and
`run_setup.json`. For example, `model.damage.enable` maps to
`limits.enable_damage`. Only mapped fields are valid JSON inputs.

The [loader](../../imppy/config_layout.py) translates names and checks
compatibility after overrides and at solver setup. Treat the resulting
[Python configuration](configuration_reference.md#build-the-configuration)
as read-only, including nested dictionaries and arrays.

## Environment overrides

The [override table](configuration_reference.md#environment-overrides)
maps variables to public fields. Check [runtime settings](configuration_reference.md#runtime-settings-outside-the-configuration)
and [rejected variables](configuration_reference.md#rejected-variables)
if a launch fails. Unknown `IMPY_*` names cause input rejection.
