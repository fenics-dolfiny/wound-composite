# Simulation output

A run of the command-line driver writes one directory: a status record, time
histories and a field file for visualization. This guide explains what each
file contains and how to read it.

Start with `run_status.json`, which says whether the run completed and
whether its numerical checks passed. Then use the histories for response
curves and `impact.vtkhdf` for fields.

| To find                                    | Go to                                         |
| ------------------------------------------ | --------------------------------------------- |
| What to check first                        | [Reading a result](#reading-a-result)         |
| The files in a run directory               | [Run files](#run-files)                       |
| Statuses, exit codes and the status record | [Run status](#run-status)                     |
| The meaning of a reason or a flag          | [Assessment codes](#assessment-codes)         |
| Why a run stopped, and what to do          | [When a run stops](#when-a-run-stops)         |
| History fields and table columns           | [Histories and tables](#histories-and-tables) |
| Fields in ParaView or PyVista              | [Visualization](#visualization)               |

The [glossary](concepts.md#glossary) defines the abbreviations used below. In
output names, `plast` means plastic, `eqv` equivalent, `hg` hourglass, `dt`
time increment and `corr` signed correction. `prev`, `inc`, `min` and `max`
mean previous, increment, minimum and maximum.

## Reading a result

<a id="read-a-result"></a>

Read a result in two passes: first whether the run finished, then what its
checks and its model say.

**Did the run finish?** Read `status` in `run_status.json` together with the
process exit code. A zero exit code alone does not mean that the numerical
checks passed. The status tells you what to read next:

| Status                                               | Read next                                                                                                                                                        |
| ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `COMPLETED`                                          | `reporting_flags`, `model_validity`, `model_scope` and `consistency_limitations`; the status does not cover them.                                                |
| `COMPLETED_CHECKS_NOT_PASSED`                        | Each reason in the [catalogue](#assessment-codes) and its [first checks](#investigating-an-assessment-reason).                                                   |
| `ABORTED_INTERRUPTED`                                | After `--wall-limit` or SIGTERM during time stepping, as for a completed run, plus `stability_reasons`; otherwise as for `ABORTED_ERROR`.                        |
| `ABORTED_ERROR`, `ABORTED_OUTPUT`, `ABORTED_CLEANUP` | `error` (for `ABORTED_OUTPUT` and `ABORTED_CLEANUP`, the `*_error` keys), then `terminal_failure` and the [errors and first actions](#errors-and-first-actions). |
| `INITIALIZING`                                       | The process or job exit code and the console output.                                                                                                             |

**What do the checks and the model say?** Three groups of records answer
that:

| Record                                   | What it tells you                                                                                                     |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `stability_reasons`                      | The combined failed or incomplete checks, energy and momentum included. A nonempty list changes the completion label. |
| `reporting_flags`, `model_validity`      | Advisory events or thresholds, and crossings of the configured deformation/material envelope.                         |
| `model_scope`, `consistency_limitations` | The selected laws, the omitted physics and the limits of the mathematical coverage.                                   |

The last two rows do not change the completion label. A missing measurement
(`null` or `checked=false`) is not a passing check.

`output.console="standard"` is the default. `output.console="full"` adds
columns, detailed console output and the final status JSON on the console.
Both modes write `run_status.json` and `run_setup.json`. If you drive
`RunOutput` directly from Python, you get the observations but not the
driver's terminal status or assessments; see the
[Python API](configuration_reference.md#python-api-and-execution-flow).

### Find a response quantity

| Result              | Where                                                                                                                                                                                                                                                                                            |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Projectile velocity | `projectile_mean_vel_z` in `impact_monitor.txt`, an average over the projectile population ([observation times](#observation-times-and-meanings)). `history.jsonl` has no projectile-velocity field. Read the late-time value as a residual velocity only after the impact response has settled. |
| Plate deflection    | `plate_probe_disp_z` (at the fixed probe) and `plate_max_disp_z` (over the target nodes) in the full-mode `impact_monitor.txt`.                                                                                                                                                                  |
| Removed mass        | `removal` in `run_status.json`. Full output also provides `removed_mass_damage`, `removed_mass_collapse` and `removed_mass_geometric` in `energy_channels.txt`.                                                                                                                                  |
| Fields              | `impact.vtkhdf` ([visualization](#visualization)).                                                                                                                                                                                                                                               |

### Inspect or plot a run

```sh
python -B -m imppy.tools.inspect_run <run directory>
```

The inspector prints the status, the assessment lists and the last saved
observation. It does not print `error` or `terminal_failure`, and a zero
inspector exit means that it read the report, not that the simulation passed.

`--plot STEM --no-tex` saves PDF/PNG history plots with the container's
Matplotlib; `--tex` requires an external LaTeX. Missing measurements appear
as gaps.

## Run files

The driver writes into the new `--output` directory:

| File                                                                                               | Contents                                                                                                                                                                                                                                                      |
| -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run_setup.json`                                                                                   | The complete resolved configuration and how the run was set up ([keys](#run-setup-keys)). Its `config` entry is an inspection record that uses internal names ([input names](configuration_index.md#input-names-and-the-library-api)), not an input template. |
| `materials.json`                                                                                   | Copy of the material catalogue that supplied the selected cards.                                                                                                                                                                                              |
| `run_status.json`                                                                                  | Terminal status, endpoint and assessments ([keys](#run-status)).                                                                                                                                                                                              |
| `history.jsonl`                                                                                    | Accepted-state observations at the monitor interval, one JSON object per line.                                                                                                                                                                                |
| `impact_monitor.txt`, `plastic_work_by_body.csv`                                                   | Tabulated motion, contact, energy and plastic-work observations.                                                                                                                                                                                              |
| `mesh.msh`                                                                                         | Reference mesh generated by the CLI; a supplied mesh is named in `run_setup.json`.                                                                                                                                                                            |
| `impact.vtkhdf`                                                                                    | Visualization time series when `output.vtk.enable=true`.                                                                                                                                                                                                      |
| `imppy/` (with the driver, the capture helpers in `imppy/tools/` and the licence and notice files) | Package source and data files when `output.archive_sources=true` (the default). Otherwise keep the matching source yourself.                                                                                                                                  |

Before sharing a run, check `run_setup.json` for local paths. The source
archive includes local edits and any additional source files in the package.
It skips native binaries, build records, hidden files and symbolic links.

The monitor interleaves `#`-prefixed [event records](#impact_monitortxt) with
its CSV rows; separate them when parsing. Damage deletion has no event record
of its own: its totals are in `removal.damage` of `run_status.json`.

Some files appear only on request:

- `effective_config.json`, with `output.console="full"`: a standalone copy of
  the `config` entry of `run_setup.json`.
- `energy_channels.txt`, with `output.console="full"`: detailed energy,
  removed-mass and contact-area observations
  ([columns](#energy_channelstxt-and-plastic_work_by_bodycsv)).
- `timestep_terms.jsonl`, with `debug.timestep_terms=true`.
- `plastic_cells_rank<R>.npz`, with `output.plastic_cells=true`
  ([per-cell plastic work](#per-cell-plastic-work)).
- `event_timers_rank<RRR>.npz`, with `debug.event_timers>0`.
- `bushing_loads.npz`, with the driver option `--bushing-loads` on an
  assembly target: the force and moment history of every bushing
  ([bushing load file](#bushing-load-file)).
- `contact_record_rank<R>.npz`, one per rank, with
  `debug.contact_diagnostics=true`
  ([row kinds and widths](../../imppy/contact/record.py); no public column schema).

The contact record has three particulars. It is rewritten every 500 consumed
contact steps and at successful finalization, so after an abort it can
precede the accepted endpoint. In serial, `contact.role="plate_slave"` adds
up to 48 `selection_snapshot_*_rank<R>.npz` files. And
[`debug.capture`](configuration_reference.md#contact-capture-files) requests
add capture dumps.

### Bushing load file

Use `--bushing-loads` on an assembly to record the net load and motion of
each bushing in `bushing_loads.npz`. The option is off by default.
The driver groups flange and shaft cells by their reference centroids and
the configured flange radius. `bushing_0`, `bushing_1`, … follow
`geometry.assembly.centers`. Prescribed motion hides support reactions,
so the recorder rejects constrained bushing nodes.

For each accepted velocity update, the recorder multiplies each node's
velocity change by the numerical mass contributed by the bushing's cells.
The sum gives the linear impulse. Its first moment about the current
centre of mass gives the angular impulse. These resultants include
numerical corrections and cannot isolate a particular interface.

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

**Check removal before transferring a load.** Retained inertia includes
detached material. The resulting history can differ from the load on the
intact bushing. Changing mass alone contributes no impulse here. At zero
numerical mass, the load is zero and the reference centre and identity
rotation are placeholders.

**Prepare the loads.** Use `imppy.loads` to read the archive and average
forces and moments over the receiving time grid. This step requires only
NumPy. For a summary and one CSV per bushing, run
`python -B -m imppy.tools.bushing_loads FILE --csv DIR`.

```python
import numpy as np
from imppy.loads import BushingLoads

loads = BushingLoads.read("results/assembly/bushing_loads.npz")
if loads.metadata["status"] != "completed" or not len(loads.time):
    raise ValueError("Check run_status.json before transferring partial loads")
edges = np.linspace(loads.lower[0], loads.upper[-1], 101)
force, moment = loads.resample(edges, points=loads.reference_centre)
```

A grid covering every interval preserves both impulses. Cropping keeps
only the overlap. Without `points`, moments follow the moving centres.
For a fixed receiving vertex, express its position in the source frame.
The reader shifts each angular impulse by the lever arm crossed with the
linear impulse before averaging. A translation assumes parallel axes.
The [file example](../../demo/coupling/core_from_loads.py) uses a core
layout as the receiver. It pairs centres with `loads.match` and calls
`imppy.loads.assign_vertex_values` to fill continuous vector P1 fields
in DOLFINx. Missing or ambiguous matches leave the field unchanged.

**Record from Python.** Construct `imppy.coupling.BushingLoads(solver)` and
call `record()` once after every accepted `advance`, on all ranks. Call
`write(path)` collectively to save the history. The [live example](../../demo/coupling/live_loads.py)
passes loads directly to a core callback. Both examples transfer loads
one way. The core response does not feed back into the source model.

The driver publishes the file during cleanup. `metadata.status` is
`completed`, `interrupted` or `aborted`. Compare `recorded_steps` with
`accepted_steps` if observation failed. A stop before the first increment
can leave an empty history. A hard kill or a failure before recorder
setup can leave no file. See `run_status.json` for the final verdict.

### Run setup keys

| Key                                                                    | Contents                                                                                                                                                                                                                    |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config`, `configuration_files`                                        | Resolved configuration and the input files read.                                                                                                                                                                            |
| `command_line`                                                         | Requested `maximum_dt` [s], `mesh_size` [m] and `wall_limit` [s] (null when omitted), `mesh_source` (`provided` or `generated`) and the resolved `fixed_boundary`. `bushing_loads` is present and true only when requested. |
| `mesh`, `mesh_partition`, `material_regions`                           | Mesh path; partition method, edge option and worker loads; the map from Gmsh volume tags to region names.                                                                                                                   |
| `impact_boundary`, `clamped_boundaries`                                | Boundary groups of the impact face and of the supports.                                                                                                                                                                     |
| `projectile_fold_rule`                                                 | Input (`raw`), resolved and `source` values of the projectile-fold rule, and `whole_cell_check` with null counts ([filled at the end](#projectile-fold-check-counts)).                                                      |
| `field_time_levels`, `projection_semantics`, `probes`, `geometry_note` | Time levels of displacement, staggered velocity and contact; the nodal projection rule; the `plate_probe_disp_z` and `mean_probe_eqv_plast_strain` probe definitions; and a fixed note on hemisphere meshing.               |
| `versions`                                                             | Python, DOLFINx, dolfiny, Basix and Gmsh versions.                                                                                                                                                                          |
| `archived_sources`, `source_archive_enabled`, `source_license`         | Archived files, whether sources were copied and the licence for first-party IMPPY code. Bundled components retain their own notices.                                                                                        |
| `backend`, `failure_handling`                                          | Fixed CLI values `"gmsh-dolfiny"` and `"invalidate"`.                                                                                                                                                                       |

`run_setup.json` is written twice: first with the input archive, then again
after solver setup. A run stopped before the rewrite lacks `mesh_partition`,
`material_regions` and `probes`. The rewrite is published through
`run_setup.json.tmp` and atomic replacement. A failed rewrite preserves the
initial setup record; an incomplete temporary file is not a published record.

## Run status

`run_status.json` holds one of two records. An `INITIALIZING` marker is
written before mesh and solver setup, and the terminal record replaces it
when the run ends. Both are published by writing `run_status.json.tmp` and
atomically replacing `run_status.json`; the temporary file is not a published
status record.

| Status                        | Meaning                                                                                                                                                                                                                  | Process exit                                                   |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| `COMPLETED`                   | The run reached the requested end time (`time`) with empty `stability_reasons`: `energy.passed` is true with complete coverage, `momentum.passed` is true, and no numerical, timestep or `BULLET_*` reason was recorded. | 0                                                              |
| `COMPLETED_CHECKS_NOT_PASSED` | The run reached the requested end time; `stability_reasons` names each check that failed or lacked data.                                                                                                                 | 0                                                              |
| `ABORTED_ERROR`               | An exception stopped input archiving, mesh generation or reading, solver setup, time integration or finalization, including a periodic output write.                                                                     | 1                                                              |
| `ABORTED_OUTPUT`              | Closing output, collecting terminal diagnostics, writing the status or printing the terminal summary failed, without an earlier failure.                                                                                 | 1                                                              |
| `ABORTED_CLEANUP`             | Post-run serial mesh, thread-limit or stdout cleanup failed, without an earlier failure. A garbage-collection-mode failure in normal finalization is `ABORTED_ERROR`.                                                    | 1                                                              |
| `ABORTED_INTERRUPTED`         | The run stopped before the end time ([stops and signals](#stops-and-signals)).                                                                                                                                           | Stop-dependent                                                 |
| `INITIALIZING`                | No terminal outcome was published. The marker contains no accepted progress.                                                                                                                                             | Failure- or signal-dependent; 1 if terminal publication failed |

The exit codes are the driver's. An MPI launcher or a scheduler can return a
different code, so inspect the status file and stderr as well.

### Status fields

Which fields are present depends on how far initialization and finalization
progressed. An absent key is not the same as a present key whose value is
null.

#### Accepted endpoint and state

| Status key                                               | Meaning                                                                                                                                                    |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `status`                                                 | One of the labels above.                                                                                                                                   |
| `time`, `steps`                                          | Accepted simulation time and step count; see the availability rules below.                                                                                 |
| `accepted_time`, `accepted_steps`, `accepted_dt`         | Accepted endpoint; present with `error`.                                                                                                                   |
| `attempted_time`, `attempted_step`, `terminal_failure`   | The failed attempt and its diagnostics, when available. `terminal_failure.operation` is `advance`, `finish` or `interruption`.                             |
| `state_available`, `state_committed`, `failure_handling` | Whether the current state is usable, and whether it is accepted. `failure_handling` is always `"invalidate"`: a failed step invalidates the current state. |
| `elements`, `vertices`, `visualization`                  | Global cell and vertex counts, and the `impact.vtkhdf` path (null when VTK output is disabled).                                                            |
| `underintegrated_cells_present`                          | Whether the mesh contains one-point HEX/WEDGE cells; needs accepted state.                                                                                 |
| `backend`                                                | `"gmsh-dolfiny"`, as in `run_setup.json`.                                                                                                                  |

Two availability rules apply:

- If the terminal observation fails or is never reached, `steps`, `elements`,
  `vertices` and `visualization` are absent; read `accepted_steps` instead.
  Coordinated stops keep these completion fields, and so can later output or
  cleanup failures.
- If the solver was never created, the record also omits `energy`,
  `step_growth`, `accepted_contact_step`, `timestep_reasons`,
  `stability_reasons`, `reporting_flags`, `model_scope`,
  `consistency_limitations` and `numerical_assessment_scope`.

#### Assessments and model information

| Status key                                                   | Meaning                                                                                                                                                                                                                                                                                                                                                                                                            |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `energy`, `momentum`                                         | Accepted-state assessments with `checked`, `passed` and coverage details ([energy](#energy-assessment), [momentum](#momentum-balance)). `passed` can stay true after an output or cleanup failure.                                                                                                                                                                                                                 |
| `stability_operator`                                         | Accepted-step bound and step-change diagnostics: the counts `elem_viol`, `constraint_viol`, `total_viol`, `secant_capped`, `zero_motion_jump` behind the first five [numerical reasons](#numerical-reasons), and `elem_vmax`, `constraint_vmax`, `total_vmax` behind the first three. Null without accepted state. The other keys are defined in the [step-stability runtime](../../imppy/regncontrol/runtime.py). |
| `accepted_contact_step`, `step_growth`                       | [Contact-resolution coverage](#accepted-contact-interval) and [step-growth state](#step-selection-and-growth).                                                                                                                                                                                                                                                                                                     |
| `timing`, `sampled_quality`                                  | [Elapsed-phase times and sampled live quality](#timing-and-live-quality).                                                                                                                                                                                                                                                                                                                                          |
| `numerical_reasons`, `timestep_reasons`, `stability_reasons` | Measured numerical findings (which need accepted state), timestep findings and their combined assessment ([codes](#assessment-codes)).                                                                                                                                                                                                                                                                             |
| `reporting_flags`, `model_scope`, `consistency_limitations`  | [Flags](#reporting-flags) against reporting thresholds, [facts](#model-scope) about the selected model, and selected profiles whose [contact geometric rows](#consistency-coverage) are only estimates.                                                                                                                                                                                                            |
| `model_validity`                                             | Deformation and plastic-strain envelope crossings ([model-validity boundary](#model-validity-boundary)).                                                                                                                                                                                                                                                                                                           |
| `contact_quality`, `removal_rules`                           | Run maxima of the [contact depth](#contact-measurements-and-thresholds), and the [projectile-fold rule with its `whole_cell_check` counts](#projectile-fold-check-counts).                                                                                                                                                                                                                                         |
| `removal`                                                    | Removal by criterion: `damage` (`cells`, `mass`), `collapse` (`cells`, `bullet_cells`, `mass`) and `geometric` (`cells`, `bullet_cells`, `bullet_fold_cells`, `mass`). Mass is in kg, and `bullet_cells` is the projectile share. The geometric cell counts exclude the confirmed-fold cells, which `geometric.mass` includes. Needs accepted state.                                                               |
| `numerical_execution`, `numerical_assessment_scope`          | Fixed descriptive strings: the execution path, written only when the end time is reached, and the scope of the numerical assessments.                                                                                                                                                                                                                                                                              |

#### Error and cleanup details

| Status key                                                                                                                                                                                                          | Meaning                                                                                                                                                                                                                                                                     |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `error`                                                                                                                                                                                                             | `Type: message` of the first failure that set `ABORTED_ERROR` or `ABORTED_INTERRUPTED`, or the [stop reason](#stops-and-signals). Under MPI it names the phase and the ranks, for example `RuntimeError: terminal advance: rank 0: …; rank 1: …`.                           |
| `gc_cleanup_error`, `output_error`, `momentum_error`, `cleanup_error`, `blas_cleanup_error`, `stdout_cleanup_error`, `status_preparation_error`, `bushing_loads_error`, `status_publication_error`, `console_error` | A failed finalization phase. Without an earlier failure, the first one sets `ABORTED_CLEANUP` or `ABORTED_OUTPUT`; `error` is then absent, or keeps the stop reason after a stop.                                                                                           |
| `uncommitted_tail_outputs_suppressed`                                                                                                                                                                               | On invalidation, `["plastic_cells", "contact_record"]`: the final `plastic_cells_rank<R>.npz` and `contact_record_rank<R>.npz` dumps are withheld, whether requested or not. An earlier periodic contact record can remain; plastic-cell output is written only at closure. |

### Energy assessment

The `energy` assessment compares two maxima with
`limits.report.energy_closure_tol` (`closure_tolerance`), relative to the
positive initial kinetic energy (`reference_energy`):

- `sampled_drift_max` is the drift of the sampled
  `accounted_energy_with_contact_storage`, at the monitor interval and at
  staggered time levels. It misses peaks between monitor rows.
- `work_balance_residual_max` is the maximum of the work-split residual over
  closed work levels. A work level is _closed_ when it includes both force
  endpoints of its interval, after its deferred work is recorded.

Each maximum comes with its step and time (`*_max_at`).

The check has complete coverage only with a usable accepted state, a positive
finite initial energy, at least two samples with the last one at the accepted
endpoint, and one closed work level per accepted step. Both maxima must be
finite.

| Field                                                 | Interpretation                                                                                                                                                                 |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `checked`                                             | True only with complete coverage, finite assessed data included. It does not merely mean that measurements exist.                                                              |
| `passed`                                              | `passed=false` after a measured exceedance or nonfinite assessed data, even when coverage is incomplete. Otherwise true for a complete check and null for incomplete coverage. |
| `exceeded`                                            | True after a measured failure, false for a complete passing check, null otherwise.                                                                                             |
| `sampled_rows`, `work_balance_closed_levels`          | The sample and closed-work counts used to check coverage.                                                                                                                      |
| `unmeasured_reason`, `work_balance_unmeasured_reason` | An invalid reference energy and an unavailable work state, respectively. Neither explains every possible coverage gap.                                                         |

Incomplete coverage adds `ENERGY_ASSESSMENT_INCOMPLETE`; nonfinite assessed
data also add `ENERGY_BALANCE_NONFINITE`. A missing measurement alone does
not establish an exceedance.

### Momentum balance

The `momentum` record checks an impulse balance that is independent of the
energy assessment, for the whole mesh and for the projectile population.

`momentum` uses the numerical lumped inertia and the accepted half-step
velocity. Its two vector rows follow `order`: `whole_mesh`, then
`all_bullets`; each vector has x, y and z components. Momentum and impulse
are in kg·m/s, equivalent to N·s.

| Key                                  | Meaning                                                                                                                                                                                                          |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `initial`, `current`, `removed`      | Initial and current momentum, and momentum removed from numerical inertia; each is a 2×3 array. Retained deleted inertia stays in `current`, so `removed` is not the momentum of all physically eroded material. |
| `support_impulse`, `applied_impulse` | Accumulated support-reaction and independently prescribed impulses, each 2×3.                                                                                                                                    |
| `bullet_contact_impulse`             | Three-component contact impulse on the projectile population. Contact is internal to the whole-mesh balance.                                                                                                     |
| `residual`, `absolute_tolerance`     | Two balance-residual vectors and one absolute componentwise round-off tolerance.                                                                                                                                 |
| `scope`, `velocity_time_level`       | `numerical_lumped_inertia` and `accepted_half_step` for an accepted-state assessment.                                                                                                                            |
| `checked`, `passed`, `excluded`      | Whether an accepted-state check was available, its verdict, and why it was excluded. Without usable state only these three keys are written, with `checked=false` and `passed=null`.                             |

For the whole mesh, the vector balance is:

```text
residual = current + removed - initial - support_impulse - applied_impulse
```

The projectile row also subtracts `bullet_contact_impulse`. A checked balance
passes only when its data are finite and every residual component is within
`absolute_tolerance`. That tolerance is a computed arithmetic allowance that
grows with the step count and with the impulse and momentum magnitudes; it is
not an accuracy threshold that you set.

### Accepted contact interval

`accepted_contact_step` assesses how well the accepted steps resolve contact
in time, under either `time.contact_cfl` mode. Its ratio divides
`max(previous_dt, current_dt)`, not just the step taken, by the fresh
contact-only critical interval. That interval includes the contact stiffness
and damping comparison on the free nodal coordinates; the material and
distortion-control contributions are excluded
([definition](configuration_reference.md#time)).

| Field                                 | Meaning                                                                                                                                                                                                            |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `required`, `checked`                 | Required for the public nodal model; checked when the accepted steps have complete usable coverage.                                                                                                                |
| `maximum`, `limit`, `exceeded`        | Run maximum ratio, reporting threshold (`limits.report.stability_contact_cfl_max`, default 0.5), and threshold verdict. A true verdict adds `CONTACT_STEP_RESOLUTION_FLAG_EXCEEDED` without changing the timestep. |
| `no_pairs`                            | True when coverage is complete and no accepted step had an active pair. The ratio can then be null without a coverage failure.                                                                                     |
| `coverage`                            | `accepted_steps`, `checked_steps`, `with_pairs_steps` and `no_pair_steps`.                                                                                                                                         |
| `maximum_interval_end`                | Accepted step/time associated with the maximum.                                                                                                                                                                    |
| `first_known_exceedance_interval_end` | First recorded exceedance within the accepted prefix.                                                                                                                                                              |
| `scope`, `state_available`            | The measured scope (`accepted_interval_envelope_over_fresh_contact_critical_step`) and whether the accepted state is available.                                                                                    |

Unavailable measurements are null. A complete run without contact pairs has
`maximum=null`, `no_pairs=true` and `exceeded=false`. After a failed terminal
trial, an earlier exceedance can remain on record although the tail maximum
and the coverage are unavailable.

### Contact measurements and thresholds

Contact reports the raw geometric penetration $`\delta`$, before the unloaded
overlap offset $`g_0`$ is subtracted. The spring uses $`[\delta-g_0]_+`$, so
a raw overlap can coexist with a zero normal spring force
([law](theory.md#normal-spring-and-contact-history)). Three ratios answer
three different questions:

| Record / quantity                                                                                                                                 | Threshold and consequence                                                                                                                                                                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `contact_quality.penetration_ratio_max`: largest recorded $`\delta/h_{\mathrm{contact}}`$ during the run                                          | `penetration_limit=1`. Above it, with a relative tolerance of $`10^{-8}`$, `CONTACT_PENETRATION_TARGET_EXCEEDED` enters `numerical_reasons` and the combined `stability_reasons`.                                                  |
| `contact_quality.onset_ratio_max`: largest positive raw depth when a contact period begins outside retention, divided by $`h_{\mathrm{contact}}`$ | `onset_limit=limits.report.pen_target_fraction` (default 0.1), with the same relative tolerance. Above it, `CONTACT_ONSET_DEPTH_EXCEEDED` is a reporting flag. Continuing or reopened contact within retention adds no new sample. |
| `accepted_contact_step.maximum`: accepted-interval envelope divided by the current contact critical interval                                      | `limits.report.stability_contact_cfl_max` (default 0.5). An exceedance adds `CONTACT_STEP_RESOLUTION_FLAG_EXCEEDED`; it is not itself a step-stability failure.                                                                    |

These are assessments, not penetration caps or contact-law parameters. The
monitor's `penetration_warning_count` counts something else: the pair
evaluations above `pen_target_fraction` times the contact length, continuing
contact included. It is not the number of onset events.

`contact_quality` reuses accumulated contact data, so its maxima identify no
attaining pair or time. `candidates_rejected` records that invalid candidates
were rejected ([flags](#reporting-flags)). A nonfinite sample makes the
record unchecked, with null maxima, and adds `NONFINITE_NUMERICAL_DIAGNOSTIC`
to `numerical_reasons`. A run without accepted steps is unchecked too;
without accepted state only `checked`, the null maxima and `excluded` remain.

### Step selection and growth

Two records describe how the step size evolved.

In `stability_operator`, `step_changes` counts every change of the accepted
interval, the end-time clip included; it is not a violation count. The
event-location fields, such as `contact_pair_first_exceeded_step`,
`contact_pair_first_exceeded_time` and `contact_pair_first_exceeded_limit`,
are null until their event. `secant_capped_step` counts the last step only;
`secant_capped` counts the run.

`step_growth` records the cumulative `amplification`, whether its bound is
reached (`limit_reached`), its `target`, and the endpoint where the bound was
first reached. It does not count grown steps. `initialized` is false when
`time.step_growth` is off, before the first step selection, or without
accepted state.

### Model-validity boundary

`model_validity` reports where the accepted run left the envelope you
configured: lower limits on compression and stretch, and each card's
plastic-strain limit. It covers the monitored accepted prefix, and a crossing
adds the [`MODEL_VALIDITY_ENVELOPE_EXCEEDED`](#reporting-flags) flag.

A crossing is information, not a failure. It changes no equation, threshold
or solver control and stops nothing, and the first event stays recorded if
the point later returns inside. After a crossing, check the mean compression
and the sensitivity to mesh and integration before you use responses of the
affected material, such as a residual velocity or a failure geometry.

| Key                                     | Meaning                                                                                                                                                                                                                                                                                                        |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `status`                                | `OUTSIDE_CONFIGURED_ENVELOPE` after a recorded crossing, `NO_CROSSING_OBSERVED` when the prefix was checked without one, or `NOT_MEASURED` when coverage is unavailable.                                                                                                                                       |
| `checked`, `crossed`, `accepted_prefix` | Read them together: a failed trial's uncommitted tail is excluded, and an unmeasured suffix is not a pass.                                                                                                                                                                                                     |
| `live_state_available`                  | Whether the current numerical state is usable. Cached crossings within the accepted prefix can still be checked when this is false.                                                                                                                                                                            |
| `geometry_thresholds`                   | The lower limits `limits.report.validity_j_min` and `limits.report.validity_sigma_min` for the Gauss-point determinant ratio (`J`) and minimum singular stretch (`sigma`): an observation envelope, separate from the rejection thresholds in `limits.abort`, not an inversion test.                           |
| `material_strain_limits`                | Per body: the equivalent-plastic-strain `limit`, its `provenance`, `hardening_cap_proxy`, `limit_available` and `checked`. Provenance is `card` (the card's `eqp_calibration_max`), `saturation-cap` (the card's finite hardening cap) or `card-unknown`/`undeclared` (no finite limit).                       |
| `channels`, `first_crossing`            | The first accepted crossing of each channel (`channels.J`, `channels.sigma`, `channels.eqp`, or null), and the earliest of them, each with channel, time, threshold, observed value and location. Where known, `step` is the zero-based interval-start index and `accepted_step=step+1` the interval endpoint. |
| `channel_coverage`                      | Available criteria per channel ([below](#channel-meaning-and-coverage)).                                                                                                                                                                                                                                       |
| `sampled_J_beyond_fraction_max`         | Largest sampled fraction of existing GPs below the `J` envelope, sampled every `fraction_sampling_interval` (500) intervals; not a continuous maximum or a volume fraction. Null without accepted state.                                                                                                       |

A location gives `rank`, `body`, `location_kind`, the rank-local
`cell_local`, `point_local` and `point_in_cell`, and `point_values` at
`geometry_time_level`, when available. `cell_global`, when present, is the
zero-based reference element identity, which is also the cell index in this
run's VTKHDF topology. The rank-local `cell_local` cannot be looked up there,
and no identity survives remeshing. The EQP crossing keeps no attaining
point, no exact observed value and no single threshold; read
`material_strain_limits`.

The monitor records the events as comments: `# VALIDITY` (geometry as the
first warning), `# VALIDITY_CH channel=J|sigma|eqp` (each channel's first
event) and `# VALIDITY_LOCATION` (with J/sigma events). The console prints
`[validity]`. Monitor events can include a later rejected attempt; the
terminal record keeps the accepted prefix.

#### Channel meaning and coverage

The three channels observe different quantities:

- `J` is the local volume ratio of a material point. The pressure laws use a
  cell mean, so a small point value does not by itself identify excessive
  mean compression
  ([pressure under strong compression](theory.md#model-boundaries)).
- `sigma` is the smallest principal stretch of the deformation gradient. It
  measures strong deformation and mesh conditioning; it is not a fracture
  criterion.
- `eqp` observes the equivalent plastic strain against the finite strain
  limit of the body.

The default thresholds, 0.85 for `J` and 0.5 for `sigma`, are observation
levels, not stability bounds: an early crossing in an impact is not a
numerical failure. These lower limits do not cover volume expansion or the
maximum stretch.

`channel_coverage` gives the criteria that are available for the configured
material classes; it is not an active-cell count. Its EQP coverage is one of:

- `NOT_MEASURED`: no accepted prefix;
- `LIMIT_UNDECLARED`: no finite limits, so EQP is unchecked;
- `PARTIAL_LIMIT_COVERAGE`: only some bodies have a finite limit;
- `AVAILABLE_LIMITS_CHECKED`: every configured body has a finite limit.

For a body without a strain limit, the top-level `checked` and
`NO_CROSSING_OBSERVED` do not cover EQP; read `channel_coverage.eqp`.

### Projectile-fold check counts

`removal_rules.projectile_fold_rule` repeats the
[projectile-fold rule](configuration_reference.md#projectile-fold-rule)
recorded in `run_setup.json`. Its `whole_cell_check` holds `applicable` and
three global counts, which are null in `run_setup.json` and without accepted
state:

- `failed_evaluations`: evaluations in which a projectile cell failed the
  whole-cell check. These are not distinct cells and not deleted cells, and
  the count adds no reason.
- `folds_not_confirmed`: folds that the exact fold test did not confirm when
  removal was attempted.
- `not_passed_retained`: retained-cell evaluations whose whole-cell check
  stayed undecided, or was positive but below the required volume-ratio
  margin.

A nonzero `folds_not_confirmed` or `not_passed_retained` adds its
[`BULLET_*` reason](#reasons-added-to-the-combined-assessment) to
`stability_reasons`.

### Timing and live quality

**Progress lines.** The driver prints `[progress]` at the initial, periodic
and terminal monitor observations: the accepted step and time, the
percentage, the elapsed loop wall time and an ETA. The ETA comes from the
simulated-time throughput, which does not foresee later contact, distortion
or deletion costs. The line also shows the sampled penetration over the
contact length as `p/h` and, with hourglass control, an advisory work ratio
or a material-hourglass reminder.

**Timing.** When terminal preparation succeeds, the CLI records `timing`:

| Field                                             | Meaning, seconds unless stated                                                                                     |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `initialization_seconds`                          | CLI entry through the initial frame and garbage-collection-mode startup                                            |
| `loop_seconds`                                    | Stepping loop including inline output and any failed attempt                                                       |
| `finalization_seconds`                            | End of loop through terminal-status preparation, including finish, output drain/close and assessment               |
| `total_seconds`                                   | Sum of those three phases; excludes the final status write and console output                                      |
| `observation_seconds`, `loop_observation_seconds` | Blocking wall time in all monitor observation calls, which overlaps the three phases, and its part inside the loop |
| `mean_loop_ms_per_accepted_increment`             | Loop milliseconds per accepted increment, null for none; after an abort it includes the failed attempt             |
| `initialization_completed`                        | Whether the loop was entered                                                                                       |
| `scope`                                           | Fixed text summarizing these clock definitions                                                                     |

These are rank-zero wall clocks, not sums of rank CPU time, and the
observation time includes reductions and frame preparation. If setup fails
before stepping, `initialization_seconds` covers setup through that failure
and `initialization_completed` is false.

**Sampled quality.** `sampled_quality` uses the same observation interval and
misses peaks between observations. Its contact record holds the largest
sampled penetration divided by the contact length, with the length, the
accepted time, the contact sample time and the step. The first sample above a
ratio of one prints `[quality] CONTACT_PENETRATION_TARGET_EXCEEDED` without
stopping the run; the terminal assessment uses its own run-long measurements.

With viscous or physical hourglass control, the hourglass record reports the
signed hourglass work, the signed accumulated internal work, the ratio of
their absolute values and its sampled maximum (null for a zero denominator or
a nonfinite ratio). Physical hourglass forces can carry resolved bending as
well as stabilization. Material hourglass control marks the ratio
inapplicable, because the enhancement acts through the material internal
work. The ratio is advisory: a large contribution calls for an analysis of
mesh, integration and response sensitivity.

#### Event timing

The optional `debug.event_timers=N` records up to N removal transactions per
rank and counts later ones as dropped. It adds the aggregate time of ordinary
commits and writes `event_timers_rank<RRR>.npz` at shutdown, without adding
barriers.

Read the times with two cautions. Phase records separate local work from the
collective check that follows, and the duration of that check is not CPU-idle
time. Scopes can overlap, so their times do not partition the loop wall time.

Each NPZ uses schema 4:

- `metadata` contains a JSON string with the field names and the array-label
  order. `metadata.kinds` and `metadata.outcomes` decode the integer event
  tags.
- Timestamps and elapsed phase times use the rank's monotonic clock, in ns.
  Do not assume synchronized timestamp origins across nodes. Phase ends that
  were not reached remain zero.
- `metadata.events` counts the recorded transactions, including their
  rollback or failure outcomes; it does not count accepted steps or deleted
  cells. `capacity` is the slot limit and `dropped` counts later events.
- `nonremoval_step_count` and `nonremoval_elapsed_ns` count and time the
  transaction scopes without removal. `undecided` counts scopes closed before
  the removal decision, not undecided geometric checks.

In the table, `events` is the recorded count and `labels` includes the final
`other` entry. The metadata supplies all field and label counts.

| Array                      | Shape                  | Meaning                                                                                                 |
| -------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------- |
| `event_headers`            | events × header fields | Step, outcome, kind and start timestamp, ordered by `event_header_fields`.                              |
| `phase_end_times_ns`       | events × phase ends    | End timestamps ordered by `phase_end_names`.                                                            |
| `event_counters`           | events × counters      | Integer counts ordered by `counter_names`.                                                              |
| `contact_metrics`          | events × metrics       | Contact-evaluation increments ordered by `contact_metric_names`; time metrics use seconds.              |
| `phase_timings`            | events × labels × 3    | Per-event phases: call count, local-work ns and collective-wait ns, in `phase_timing_components` order. |
| `nonremoval_phase_timings` | labels × 3             | The same phase components, accumulated outside removal events.                                          |
| `hook_calls`               | hooks                  | Instrumentation-call counts in the metadata hook order.                                                 |

## Assessment codes

<a id="terminal-assessment-fields"></a>

Four lists in `run_status.json` carry codes. Only the first one changes the
status:

| List                      | Holds                                                                                                                                                    | Effect on the status                                                  |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `stability_reasons`       | The union of `numerical_reasons`, `timestep_reasons`, `energy.reasons` and the [combined-assessment reasons](#reasons-added-to-the-combined-assessment). | A nonempty list turns `COMPLETED` into `COMPLETED_CHECKS_NOT_PASSED`. |
| `reporting_flags`         | Measured quantities beyond a reporting threshold.                                                                                                        | None.                                                                 |
| `consistency_limitations` | Limits of the mathematical coverage.                                                                                                                     | None.                                                                 |
| `model_scope`             | Facts about the selected model.                                                                                                                          | None.                                                                 |

Removal adds no reason: damage, collapse, geometric and confirmed-fold
removal are counted in `removal`. After terminal invalidation, the
missing-state coverage reasons (`ENERGY_ASSESSMENT_INCOMPLETE`,
`TIMESTEP_SEQUENCE_NOT_RECORDED` and `CONTACT_PAIR_STEP_NOT_CHECKED`)
describe unavailable data.

The catalogue below marks each reason with a kind: **M** (measured data),
**C** (a configuration above a reporting limit) or **U** (incomplete or
unavailable data). Its Family names the row of
[first checks](#investigating-an-assessment-reason) to start from. Three
conventions apply to the triggers:

- Energy-injection codes compare the injected energy with the injection
  tolerance, 10⁻⁶ of the initial kinetic energy.
- Other counts and maxima flag any positive value, unless the row states a
  limit.
- A nonfinite value in a diagnostic channel of `numerical_reasons` adds
  `NONFINITE_NUMERICAL_DIAGNOSTIC` instead of that channel's own code.

A driver run never reports `DC_IMPULSE_PGS_OVERFLOW` (an unsuccessful impulse
solve) or `TIMESTEP_BELOW_CONFIGURED_FLOOR` (a below-floor proposed step).
Their condition stops the run first, and `error` carries the rejection.

### Numerical reasons

| Code                                                                                                      | Kind | Family         | Trigger / interpretation                                                                                                                                                                                                                                                                     |
| --------------------------------------------------------------------------------------------------------- | ---- | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MATERIAL_ELEMENT_BOUND_VIOLATION`, `COUPLED_CONSTRAINT_BOUND_VIOLATION`, `COUPLED_TOTAL_BOUND_VIOLATION` | M    | Operator       | An element contribution, a constraint contribution or the combined material/constraint total violated its permitted comparison bound.                                                                                                                                                        |
| `CONTACT_TRANSITION_SECANT_ABOVE_TANGENT_BOUND`                                                           | U    | Coverage       | A force-transition secant needed capping; its comparison data is incomplete.                                                                                                                                                                                                                 |
| `CONTACT_GEOMETRY_ZERO_MOTION_FORCE_JUMP`                                                                 | M    | Operator       | Contact force changed at zero measured configuration motion.                                                                                                                                                                                                                                 |
| `CONTACT_GEOMETRY_JACOBIAN_FAILURE`                                                                       | M    | Operator       | Contact geometry derivative evaluation failed.                                                                                                                                                                                                                                               |
| `CONTACT_PENETRATION_TARGET_EXCEEDED`                                                                     | M    | Contact        | Run-wide maximum penetration exceeded 1.0 × `h_contact` (relative comparison tolerance 10⁻⁸).                                                                                                                                                                                                |
| `CONTACT_DAMPING_ENERGY_INJECTION`                                                                        | M    | Energy         | Positive contact-damping work exceeded the injection tolerance.                                                                                                                                                                                                                              |
| `CONTACT_INACTIVE_PAIR_STORED_ENERGY`                                                                     | M    | Contact        | An inactive contact pair retained positive stored spring energy.                                                                                                                                                                                                                             |
| `CONTACT_REJECTED_PAIR_ENGAGED`                                                                           | M    | Contact        | A rejected selection changed physical pair state or still engaged a pair.                                                                                                                                                                                                                    |
| `CONTACT_HYBRID_BOUND_VIOLATION`                                                                          | M    | Contact        | Per-face reevaluation contradicted a search bound classified as certain.                                                                                                                                                                                                                     |
| `CONTACT_DEEP_CANDIDATE_UNRESOLVED`                                                                       | U    | Coverage       | An unloaded forward deep candidate with unresolved continuation was rejected; loaded pairs reject the step.                                                                                                                                                                                  |
| `NONFINITE_NUMERICAL_DIAGNOSTIC`                                                                          | M    | That channel's | A value read by this assessment is nonfinite: operator, contact geometry, quality, damping or integrity (including the run maximum of the pair offset, `max_initial_overlap_offset` per row), energy injection, distortion-control, corner-force, kinematic or rigid-projection diagnostics. |
| `BULK_ENERGY_INJECTION`, `STRAIN_RATE_VISCOSITY_ENERGY_INJECTION`, `HOURGLASS_ENERGY_INJECTION`           | M    | Energy         | The bulk-viscosity, strain-rate-viscosity or hourglass `energy_injection` total exceeded its tolerance.                                                                                                                                                                                      |
| `NONFINITE_NUMERICAL_DISSIPATION`                                                                         | M    | Energy         | A numerical dissipation term is nonfinite.                                                                                                                                                                                                                                                   |
| `DC_IMPULSE_KE_INJECTION`                                                                                 | M    | Distortion     | A non-restoring impulse application gained kinetic energy, or the accumulated gain exceeded the injection tolerance.                                                                                                                                                                         |
| `DC_IMPULSE_SCREEN_MISS`                                                                                  | M    | Distortion     | The impulse-control activation screen missed a constraint.                                                                                                                                                                                                                                   |
| `DC_BARRIER_REGULARIZATION_ENGAGED`, `CORNER_FORCE_BARRIER_REGULARIZATION_ENGAGED`                        | M    | Distortion     | The stretch or corner-force barrier reached its numerical continuation floor.                                                                                                                                                                                                                |
| `CORNER_FORCE_GEOMETRY_JACOBIAN_FAILURE`                                                                  | M    | Distortion     | A corner-force geometry derivative failed.                                                                                                                                                                                                                                                   |
| `CORNER_FORCE_CONSTRAINT_BOUND_VIOLATION`                                                                 | M    | Operator       | The corner-force comparison bound was exceeded.                                                                                                                                                                                                                                              |
| `CORNER_FORCE_DEGENERATE_CONTACT_GEOMETRY`                                                                | M    | Distortion     | Degenerate corner geometry was encountered.                                                                                                                                                                                                                                                  |
| `CORNER_FORCE_NON_INJECTION_MARGIN_EXCEEDED`                                                              | M    | Distortion     | The measured corner-force non-injection margin failed its tolerance.                                                                                                                                                                                                                         |
| `CORNER_FORCE_NON_INJECTION_MARGIN_NOT_MEASURED`                                                          | U    | Coverage       | Active corner force/storage has no usable non-injection margin.                                                                                                                                                                                                                              |
| `HYPO_PRESSURE_CLAMP_ENGAGED`                                                                             | M    | Distortion     | Hypoelastic model without thermal expansion: the mean-pressure continuation was used (`counts.pressure_regularization_steps>0`). Under material hourglass control, eight-point pressures past the same bound are also counted, without being held.                                           |
| `HYPER_PRESSURE_FLOOR_ENGAGED`                                                                            | M    | Distortion     | Multiplicative model, with or without thermal expansion: the volume-potential continuation was used (`counts.pressure_regularization_steps>0`).                                                                                                                                              |
| `KINEMATIC_CONTACT_KE_INJECTION`, `RIGID_PROJECTION_KE_INJECTION`                                         | M    | Energy         | Rigid-contact arrest or rigid velocity projection gained kinetic energy beyond the injection tolerance.                                                                                                                                                                                      |
| `RIGID_PROJECTION_DISSIPATION_EXCEEDED`                                                                   | M    | Energy         | Rigid-projection loss exceeded `limits.report.energy_closure_tol` × initial kinetic energy.                                                                                                                                                                                                  |

### Timestep and energy reasons

| Code                                                                          | Kind | Family   | Trigger / interpretation                                                                                                |
| ----------------------------------------------------------------------------- | ---- | -------- | ----------------------------------------------------------------------------------------------------------------------- |
| `TIME_STEP_STABILITY_LIMIT_EXCEEDED`                                          | C    | Operator | Configured `time.cfl_safety` exceeds the reporting limit `limits.report.stability_cfl_max`; this does not cap the step. |
| `CONTACT_PAIR_STEP_NOT_CHECKED`, `TIMESTEP_SEQUENCE_NOT_RECORDED`             | U    | Coverage | Accepted contact-interval coverage, or step-sequence data, is incomplete.                                               |
| `TIMESTEP_BELOW_CONFIGURED_FLOOR`                                             | M    | Operator | The step-selection record identifies a below-floor proposed step.                                                       |
| `ENERGY_BALANCE_NONFINITE`                                                    | M    | Energy   | An assessed energy term is nonfinite.                                                                                   |
| `SAMPLED_ENERGY_DRIFT_LIMIT_EXCEEDED`, `WORK_BALANCE_RESIDUAL_LIMIT_EXCEEDED` | M    | Energy   | Sampled total-energy drift or closed-level work residual exceeded `limits.report.energy_closure_tol`.                   |
| `ENERGY_ASSESSMENT_INCOMPLETE`                                                | U    | Coverage | Energy reference, samples, accepted endpoint or closed-level coverage is incomplete.                                    |

### Reasons added to the combined assessment

| Code                                    | Kind | Family     | Trigger / interpretation                                                                           |
| --------------------------------------- | ---- | ---------- | -------------------------------------------------------------------------------------------------- |
| `MOMENTUM_BALANCE_EXCEEDED`             | M    | Energy     | A checked momentum residual exceeded its absolute tolerance, or its data was nonfinite or invalid. |
| `BULLET_FOLD_NOT_CONFIRMED_RETAINED`    | M    | Distortion | Attempted exact-fold removal did not confirm a removable fold.                                     |
| `BULLET_CELL_CHECK_NOT_PASSED_RETAINED` | M    | Distortion | The projectile-fold rule retained undecided or below-margin projectile geometry.                   |

### Reporting flags

| Code                                    | Trigger                                                                                                                                                                                                                                                                       |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CONTACT_STEP_RESOLUTION_FLAG_EXCEEDED` | Measured accepted-interval/contact-critical-step ratio exceeded `limits.report.stability_contact_cfl_max`.                                                                                                                                                                    |
| `MODEL_VALIDITY_ENVELOPE_EXCEEDED`      | At least one monitored channel crossed its envelope within the accepted prefix.                                                                                                                                                                                               |
| `CONTACT_ONSET_DEPTH_EXCEEDED`          | Raw depth at a new contact period outside retention exceeded `limits.report.pen_target_fraction` × `h_contact` (default 0.1, with a 1e-8 relative comparison tolerance). Added only when `contact_quality` is checked ([measurements](#contact-measurements-and-thresholds)). |
| `CONTACT_INVALID_CANDIDATE_REJECTED`    | An unloaded contact candidate with nonfinite or malformed geometry was dropped before acceptance, leaving that node unevaluated in that step (`contact_quality.candidates_rejected`, present only with accepted state). A loaded pair rejects the step instead.               |

### Model scope

`model_scope` lists the selected laws, the approximations and the omitted
physics. It is derived from the configuration alone; the energy, removal and
control records show what actually acted. In the codes, `PLATE` names the
target material; `CORE` and `BULLET` name the projectile material.

| Code                                                                        | Selection and meaning                                                                                                                                                                                                                                        |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `CONDUCTION_LATENT_HEAT_DISABLED`                                           | Thermal evolution with expansion (`model.thermal.dilatation=true`), without conduction or latent heat.                                                                                                                                                       |
| `THERMAL_EXPANSION_CONDUCTION_LATENT_HEAT_DISABLED`                         | Thermal evolution without expansion: adiabatic heating without conduction or latent heat.                                                                                                                                                                    |
| `FRICTION_VISCOUS_HEAT_NOT_TRANSFERRED`                                     | Thermal evolution: friction and numerical-viscosity work do not heat the material.                                                                                                                                                                           |
| `FIRST_ORDER_SPLIT_THERMOMECHANICAL_COUPLING`                               | Thermal expansion: thermal and mechanical updates use a first-order split. Every thermal run lags the temperature in the material return.                                                                                                                    |
| `HYPOELASTIC_DEVIATOR_ENERGY_APPROXIMATE`                                   | Thermal expansion with the hypoelastic model: the deviatoric stored energy is an approximate diagnostic, as is every hypoelastic stored energy.                                                                                                              |
| `MELT_AS_DAMAGE_SURROGATE`                                                  | `model.thermal.enable=true` with `model.thermal.melt_treatment="damage"`: melting degrades strength through damage, without liquid mechanics or latent heat.                                                                                                 |
| `THERMOMECHANICAL_COUPLING_DISABLED`                                        | `model.thermal.enable=false`: no thermal evolution.                                                                                                                                                                                                          |
| `FRACTURE_OR_DELETION_DISABLED`                                             | `model.damage.enable` or `erosion.element_deletion.enable` is false (not reported for the Taylor case).                                                                                                                                                      |
| `FRACTURE_MODEL_NONE_PLATE`, `FRACTURE_MODEL_NONE_CORE`                     | Damage is enabled and the selected card declares no fracture law for that body. The plate code is not reported in the Taylor case (the anvil); the core code is not reported for a rigid projectile or with `model.damage.bullet=false`.                     |
| `BULLET_DAMAGE_DISABLED_BY_CONFIGURATION`                                   | Damage is enabled and `model.damage.bullet=false` for a deformable projectile.                                                                                                                                                                               |
| `STRAIN_RATE_VISCOSITY_ACTIVE`                                              | `regularization.strain_rate_viscosity.enable` with a positive `c1` or `c2`: mesh-scaled strain-rate viscosity.                                                                                                                                               |
| `FORCE_DISTORTION_CONTROL`                                                  | `distortion.dc_mode="force"`.                                                                                                                                                                                                                                |
| `PLATE_GEOMETRIC_EROSION_CONFIGURED`, `BULLET_GEOMETRIC_EROSION_CONFIGURED` | `erosion.geometric.enable` for the body named in `erosion.geometric.bodies`.                                                                                                                                                                                 |
| `WHOLE_CELL_IMPULSE_CORRECTION`                                             | `distortion.dc_cell` with impulse distortion control: whole-cell mass-metric admissibility correction, recorded in `distortion_control_work`.                                                                                                                |
| `FAILED_POINT_COUNT_DELETION`                                               | `erosion.element_deletion.enable=true` and `erosion.element_deletion.min_failed_points` is a count rather than `"all"`: a cell is deleted once that many points fail, so unfailed points can leave with it. With one point per cell, 1 and `"all"` coincide. |
| `RETAINED_DELETED_INERTIA`                                                  | Element deletion, collapse deletion or geometric removal is enabled: numerical nodal inertia can remain after material deletion (`orphan_kinetic_energy`, `orphan_node_count`).                                                                              |
| `VISCOUS_HOURGLASS_CONTROL`                                                 | `regularization.hourglass_control="viscous"`: viscous stabilization with the fixed code coefficient 0.1.                                                                                                                                                     |
| `WEDGE_VISCOUS_HOURGLASS_CONTROL`                                           | `"physical"` or `"material"` hourglass control: wedges, if present, use viscous stabilization.                                                                                                                                                               |
| `HOURGLASS_SATURATION_DECOUPLED_FROM_MEAN_STRESS`                           | `"physical"`: the hourglass yield saturation is independent of the mean material stress.                                                                                                                                                                     |
| `HOURGLASS_DISSIPATION_NOT_IN_MATERIAL_STATE`                               | `"physical"`: hourglass plastic work does not update material heat, strain or damage.                                                                                                                                                                        |
| `HOURGLASS_SKEW_SENSITIVE`                                                  | `"physical"` or `"material"`: the hourglass response depends on element skew.                                                                                                                                                                                |
| `MATERIAL_HOURGLASS_AT_GAUSS_POINTS`                                        | `"material"`: the enhancement evaluates the material at eight points per controlled hexahedron.                                                                                                                                                              |
| `HOURGLASS_PLANE_STRESS_LEAK_COMBINED_PLASTIC`                              | `"material"`: in combined plastic states the plane-stress conditions of the six enhanced modes hold only approximately.                                                                                                                                      |
| `NUMERICAL_REMOVAL_CONFIGURED`                                              | Collapse deletion, geometric erosion or confirmed-fold removal is configured; `removal` gives what was removed.                                                                                                                                              |
| `BULLET_REMOVAL_WITHOUT_FAILURE_MODEL_CONFIGURED`                           | Collapse deletion on the projectile, projectile geometric erosion or confirmed-fold removal is configured for a deformable projectile without an active complete fracture law.                                                                               |
| `PROJECTILE_FOLD_RULE_INACTIVE`                                             | Deformable projectile, outside the Taylor case, with neither confirmed-fold removal nor projectile geometric erosion: a projectile cell that fails the whole-cell check stops the run.                                                                       |

### Consistency coverage

`consistency_limitations` records `CONTACT_GEOMETRIC_ROWS_NOT_UPPER_BOUNDS`
when corner force (`distortion.corner_force.enable`) or composite step
control (`time.dt_composite.enable`) is selected: the contact geometric rows
are then only estimates. This is a limit of the mathematical coverage, not an
observed failure, and the measured operator, energy and contact checks remain
active.

Limits that hold for every run are not listed in this record; see
[when a run stops](#when-a-run-stops) and the
[model boundaries](theory.md#model-boundaries).

### Investigating an assessment reason

A reason is a measurement to understand, not a label to remove. Start from
the row of the reason's family, and use the
[safeguard table](configuration_reference.md#changing-safeguards-deliberately)
together with the measured maximum and its coverage.

| Reason family                                          | First checks                                                                                                                                                                                                                                                                                          |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Operator**: operator, contact step or timestep floor | Inspect the active stiffness and damping bounds, the geometry and the timestep channels. Refine the interval without weakening acceptance.                                                                                                                                                            |
| **Contact**: penetration or onset                      | Inspect the reported contact length, the node ownership, the topology changes and the spring support. Assess the penalty sensitivity separately from the time resolution.                                                                                                                             |
| **Energy**: energy or momentum                         | Compare the work and impulse terms of the accepted interval, the removal and the support reactions.                                                                                                                                                                                                   |
| **Distortion**: distortion or geometric removal        | Locate the controlling cells, and read the control work, the deleted mass and any explicit restoration or injection. Numerical removal is not material failure. For a pressure continuation, read the `J` channel of `model_validity` and the [strong-compression limit](theory.md#model-boundaries). |
| **Coverage**: **U** codes or no strain limit           | Supply the missing data, such as a complete accepted state or a card strain limit (`eqp_calibration_max`). A larger threshold does not create it.                                                                                                                                                     |

### Assessments at completion

<a id="known-continuation-and-assessment-limits"></a>

These findings concern a run that reaches its end time.

| Condition                                                                                                                                   | Run behavior                                                                                                                                                                                                                                                                                                                                                                                                   | Meaning / next check                                                                                                                                                                                                                                                                                                                                     |
| ------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Sampled energy drift or the closed work-balance residual exceeds `limits.report.energy_closure_tol`, relative to the initial kinetic energy | The run completes as `COMPLETED_CHECKS_NOT_PASSED` with `SAMPLED_ENERGY_DRIFT_LIMIT_EXCEEDED` or `WORK_BALANCE_RESIDUAL_LIMIT_EXCEEDED` in `stability_reasons`.                                                                                                                                                                                                                                                | Read each maximum and its time in `run_status.json` `energy`. Then repeat with smaller `--maximum-dt` values at the same end time to see whether the error follows the step size.                                                                                                                                                                        |
| The [projectile-fold rule](configuration_reference.md#projectile-fold-rule) retains a projectile cell that fails the whole-cell check       | A completed run is marked `COMPLETED_CHECKS_NOT_PASSED`, with `BULLET_FOLD_NOT_CONFIRMED_RETAINED` or `BULLET_CELL_CHECK_NOT_PASSED_RETAINED` in `stability_reasons`. A retained cell, not guaranteed valid, can fall below `limits.abort.cell_jacobian_min`, fold or invert; its `whole_cell_check` counts are cell evaluations, not distinct cells; mass and work closure cannot detect that geometric bias. | The rule substitutes for projectile failure or remeshing. To require a guaranteed determinant bound in every retained projectile cell, include projectiles in geometric erosion (`erosion.geometric.bodies="both"`): cells confirmed below `erosion.geometric.j_min` are removed; a cell neither removed nor passing the whole-cell check stops the run. |
| A contact closest-point projection cannot be guaranteed                                                                                     | Some searches reject it; the ordinary candidate search uses its best point, and the run status is unaffected.                                                                                                                                                                                                                                                                                                  | A completed run does not show that every contact closest point was guaranteed ([contact search](theory.md#nodal-penalty-contact)).                                                                                                                                                                                                                       |

Collapse, geometric and projectile-fold removal of material that has not
failed are numerical rules, separate from the material failure model; the
`removal` record of `run_status.json` counts them. A different removal rule,
tolerance or iteration limit is a different numerical model.

## When a run stops

Admitted settings do not guarantee completion. Hard geometry, material and
solver checks apply on every path, and a check that fails stops the
command-line driver. This section lists those stops, the errors they produce
and the records an interrupted run leaves behind. A run that does reach its
end time still needs its [numerical assessments](#assessment-codes) read, and
the [model boundaries](theory.md#model-boundaries) describe what the
formulations omit.

When a run aborts, read `error` and any `terminal_failure.constraint_failure`
before you change parameters.

### Conditions that stop a run

<a id="main-conditions-that-stop-a-run"></a>

The table gives the main conditions, how the run behaves and what to check
next. Other stops are in [errors and first actions](#errors-and-first-actions).

| Condition                                                                                                                                                                                                                                                                             | Run behavior                                                                                                                                                                                                                                                                                                             | Meaning / next check                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Whole-cell impulse correction (`distortion.dc_cell=true`) finds no admissible endpoint within its solve limits (`solvers.dc.max_sweeps`, `solvers.dc.cell_max_passes`)                                                                                                                | The step is rejected and the CLI stops. `terminal_failure.constraint_failure` records the family `DC`, the [rejection code](#constraint-solve-rejection-codes) and its detail, such as the largest projected residual.                                                                                                   | The numerical correction failed; the material did not. Read the code, the detail and the accepted-prefix clock.                                                                                                                                                                                                                                                                                                                                                                            |
| A cell's full map fails and no whole-cell correction, geometric removal or projectile-fold rule acts on its body: for example DC off or `distortion.dc_cell=false` without geometric removal, or collapse deletion (`erosion.collapse_deletion.enable=true`) as the only removal rule | The whole-cell check stops the run. It runs before material-point collapse selection, so collapse deletion cannot take the cell. Under the [projectile-fold rule](configuration_reference.md#projectile-fold-rule), an unconfirmed or undecided projectile fold is retained and reported in `stability_reasons` instead. | Whole-cell correction (`distortion.dc_cell`) acts before the whole-cell check; geometric removal (`erosion.geometric`) acts at it, and with plate-only geometric removal so does the automatic projectile-fold rule.                                                                                                                                                                                                                                                                       |
| Force barrier (`distortion.dc_mode="force"`) on a cell whose points all keep their smallest singular stretch at or above `distortion.dc_r_act`                                                                                                                                        | The barrier applies no force to that cell. If a corner of its full map fails, the whole-cell check stops the run.                                                                                                                                                                                                        | To act on the full cell map, use impulse mode with `distortion.dc_cell=true`, or a geometric-removal rule that applies to the body.                                                                                                                                                                                                                                                                                                                                                        |
| One-point integration (`model.irs_order=0`)                                                                                                                                                                                                                                           | The whole-cell check tests the full cell map, so a cell that is valid at its single point can still stop the run.                                                                                                                                                                                                        | To continue, use whole-cell correction (`distortion.dc_cell=true`) or geometric removal. For `viscous` or `physical` control, compare `shares.algorithmic.hourglass` with `internal_work` in `history.jsonl`. Under `material` control, HEX8 stabilization belongs to `internal_work`; the share contains only viscous wedges. `material_hg_work_corr` in `impact_monitor.txt` measures returned-force minus material-point work. Compare with standard integration to assess sensitivity. |
| A material point's det(F) falls below `limits.abort.j_gp_abort`, or its smallest singular stretch below `limits.abort.sigma_gp_abort`, and collapse deletion does not take the cell                                                                                                   | The step is rejected and the CLI stops; `error` reads `material trial violates the original GP collapse limits` with the offending values.                                                                                                                                                                               | The mesh no longer resolves the local compression or distortion. The error gives no location; earlier `model_validity` crossings suggest where and when. Then refine the region, keep distortion control on that body, or select collapse deletion (`erosion.collapse_deletion.enable=true`).                                                                                                                                                                                              |
| A nearest contact edge or vertex has no defined feature direction, or a retained excluded face is nearer than a loaded pair's contact face                                                                                                                                            | The search or contact law rejects the step; it cannot establish a valid nearest contact gap. Reverse ownership can meet these conditions on projectile faces.                                                                                                                                                            | Check the reported feature and the local deformation or removal rule. A farther face does not by itself establish a valid contact gap.                                                                                                                                                                                                                                                                                                                                                     |
| With `contact.role="plate_slave"`, a target node inside the projectile has an opening gap to a projectile face buried by self-overlap                                                                                                                                                 | A facet-interior query can use a guaranteed nearest exposed contact face. Otherwise the step stops; the error typically contains `no exposed original facet contains the nearest point`. Nearest points requiring new intersection edges or exposed-face edges/vertices are unsupported.                                 | Positive cell Jacobians do not exclude overlap between cells. Inspect deformation and removal; the [exposed-boundary check](theory.md#nodal-penalty-contact) does not add self-contact or general intersection primitives.                                                                                                                                                                                                                                                                 |
| An active material point reaches the card's melt temperature with `model.thermal.melt_treatment="abort"` (the default)                                                                                                                                                                | The step is rejected with `THERMAL_MELT_UNSUPPORTED` and the CLI stops.                                                                                                                                                                                                                                                  | `melt_treatment="damage"` continues with a solid surrogate: it raises the degradation of melted points to 1 with element deletion enabled, or 0.99 without, and adds `MELT_AS_DAMAGE_SURROGATE` to `model_scope`. It requires `model.damage.enable=true` and a complete fracture model with damage enabled on each evolving body.                                                                                                                                                          |
| A stopped or interrupted run                                                                                                                                                                                                                                                          | Output files are observations, not solver checkpoints; complete-state restart is not implemented.                                                                                                                                                                                                                        | Rerun from the start.                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |

### Errors and first actions

<a id="when-a-run-aborts"></a>

Find the text of `error` in the table.

| Error or rejection                                                                 | First action                                                                                                                                                                                                                                                                                                                 |
| ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Gauss-point determinant or stretch limit                                           | The error gives global minima and limits but no location; its `J_min` is `limits.abort.j_gp_abort` (not the constitutive floor) and `sigma_min_limit` is `limits.abort.sigma_gp_abort`. Earlier `model_validity` crossings or saved frames give candidate locations only.                                                    |
| Timestep below configured floor                                                    | `derived timestep is below the configured floor` gives no values; `fresh coupled material/contact/control timestep is unusable` gives `proposed`, `live_cap`, `floor`, `lambda` and `damping_rate`. Compare with startup and recorded stiffness/damping; weakening the floor (`time.dt_min_factor`) changes step acceptance. |
| Work residual limit reached                                                        | The closed-level work-split residual magnitude reached `time.dt_composite.work_residual_limit`. Shortening the next interval cannot change the residual already recorded.                                                                                                                                                    |
| Element-average determinant violates the collapse limit                            | Compare against `limits.abort.j_abort_min`; the failing interval is rejected before acceptance.                                                                                                                                                                                                                              |
| Constitutive trial refused / material transaction refused / nonfinite trial fields | Inspect the material error and accepted prefix.                                                                                                                                                                                                                                                                              |
| Whole-cell trial refused                                                           | Read the element, `min_sample`, `min_ratio` and outcome detail of the failed trial-endpoint check; passing material-point limits does not establish injectivity.                                                                                                                                                             |
| `cell certificate: …` before stepping                                              | A cell of the undeformed mesh fails the whole-cell check; correct the mesh.                                                                                                                                                                                                                                                  |
| Post-DC KIN feasibility refused                                                    | Distortion and rigid-contact conditions could not be satisfied together; inspect the constraint residual/detail.                                                                                                                                                                                                             |
| Removal event or initial constitutive commit failure                               | The console identifies the update (initial failures use `ABORT_TRANSACTION`); read the inner exception.                                                                                                                                                                                                                      |
| DC/KIN solve code                                                                  | An error such as `RuntimeError: DC: DC_CELL_NO_PROGRESS` is a numerical-correction failure, not material failure; read the [constraint code](#constraint-solve-rejection-codes) and residual/detail.                                                                                                                         |
| Melt-treatment abort                                                               | Check the card temperature and thermal scope; melt-as-damage is a different numerical surrogate.                                                                                                                                                                                                                             |
| CPU/affinity rejection before output exists                                        | Match rank slots, bindings and, in serial, `execution.threads` to the allocation.                                                                                                                                                                                                                                            |
| Output, HDF5 or disk error                                                         | Check destination, capacity and permissions; an interrupted file is not a completed observation.                                                                                                                                                                                                                             |

Runtime tags inside `error` are not completion labels. Examples are the
contact tags `CONTACT_FEATURE_INVALID`, `CONTACT_CLOSEST_POINT_UNVERIFIED`
and `CONTACT_FRICTION_TRANSPORT_UNRESOLVED`, and the thermal tags
`THERMAL_MELT_UNSUPPORTED`, `THERMAL_RANGE_UNSUPPORTED`,
`THERMAL_SOLVE_FAILED`, `THERMAL_CAPACITY_INVALID` and
`HYPO_THERMAL_PRESSURE_FLOOR`. Read the detail that accompanies them.

After an abort, the outputs end as described under
[stops and signals](#stops-and-signals), and event comments can be later than
the last numeric row. A smaller `output.mon_every`, or
`debug.timestep_terms=true`, records more accepted intervals; no field
observation of a rejected step is ever written.

### Constraint-solve rejection codes

When a terminal constraint solve fails and supplies a reason, the reason is
recorded in `terminal_failure.constraint_failure`, even if `error` says only
`RuntimeError: KIN`. The record gives the family, DC (distortion control) or
KIN (rigid-contact velocity control), then the code, sometimes with
qualifying text, then the residuals or the failing quantity.

| Code                                              | Trigger                                                                                                                                                                                                                                                                         |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `DC_INVALID_OPERATOR`, `KIN_INVALID_OPERATOR`     | Distortion or rigid-contact operator or inertia is invalid for the required projection.                                                                                                                                                                                         |
| `DC_PGS_NONCONVERGED`, `KIN_PGS_NONCONVERGED`     | The projected Gauss–Seidel distortion or rigid-contact constraint solve did not meet its residual tolerance.                                                                                                                                                                    |
| `DC_CELL_NONCONVERGED`                            | Whole-cell correction reached its pass limit.                                                                                                                                                                                                                                   |
| `DC_CELL_NO_PROGRESS`                             | The endpoint check has not passed; no constraint can be added.                                                                                                                                                                                                                  |
| `DC_CELL_FAILURE`                                 | The whole-cell check or constraint construction failed. Nested detail can contain DC_CELL_UNRESOLVED (undecided check), DC_CELL_PINNED (no movable correction), DC_CELL_INVALID_VIOLATION_POINT (invalid constraint geometry) or DC_CELL_NO_PROGRESS (no finite stronger rate). |
| `DC_SOLVE_FAILURE`                                | The distortion solve raised an error; read the accompanying detail.                                                                                                                                                                                                             |
| `DC_NONFINITE_VELOCITY`, `KIN_NONFINITE_VELOCITY` | Distortion-corrected or rigid-contact velocity is nonfinite.                                                                                                                                                                                                                    |
| `KIN_DC_INCOMPATIBLE`                             | Distortion correction leaves the rigid-contact feasibility condition unsatisfied.                                                                                                                                                                                               |

### Stops and signals

A run can also be stopped from outside: by its wall limit, by a signal or by
a kill. What it records depends on when the stop arrives.

| Stop                                                                                                                  | Record (`error`)                                                                                                                          | Exit                                                                        | Status JSON on the console (`full` mode)   |
| --------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ------------------------------------------ |
| `--wall-limit` seconds have passed since driver start (setup included), checked before each step                      | Complete (`StopRequested: wall-clock limit reached`)                                                                                      | 124                                                                         | Yes                                        |
| SIGTERM during time stepping                                                                                          | Complete (`StopRequested: SIGTERM received`)                                                                                              | 143                                                                         | Yes                                        |
| That SIGTERM sent to the `mpirun` launcher, as by a scheduler's process-group signal                                  | Complete if every rank finishes before the launcher kills it; otherwise as after SIGKILL                                                  | Launcher-dependent; even a complete interrupted record can accompany exit 1 | Not guaranteed                             |
| SIGTERM between the startup marker and time stepping; Ctrl-C (SIGINT) between the marker and the terminal observation | Serial: accepted clock with `state_available` false (`TerminationSignal: SIGTERM received` or `KeyboardInterrupt: `); MPI: `INITIALIZING` | 143; 130                                                                    | Serial only, with a traceback after Ctrl-C |
| SIGTERM or Ctrl-C earlier (imports, configuration, checks)                                                            | No run directory, a new one without status, or only `INITIALIZING`                                                                        | 143; 130                                                                    | No                                         |
| SIGKILL (as after a SIGTERM that never reached the solver) or an out-of-memory kill                                   | Last published status, usually `INITIALIZING`; none before the first successful publication                                               | Not set by IMPPY                                                            | No                                         |

**Coordinated stops.** `--wall-limit` and SIGTERM during time stepping stop
every rank at the same step boundary. Their record has the keys of a
completed run except `numerical_execution`, plus `error` and the `accepted_*`
endpoint keys. Completion and these coordinated stops write a terminal
history row and VTK frame, which replace a periodic observation of the same
step.

**Where the files end.** If a failure prevents the terminal observation, the
files end at the last periodic observation, which can precede
`accepted_time`. A failed periodic write can leave a history row without its
VTK frame. Event comments can describe a later rejected attempt; field
observations describe accepted states.

**When a signal acts.** A signal acts when Python regains control, so a long
native call or mesh generation can delay it. After the terminal observation,
SIGTERM is ignored during finalization; Ctrl-C leaves the last published
status, or none before its first publication. See
[time limits and stops](../installation.md#time-limits-and-stops) for batch
launches.

**Other exits.** A `SystemExit` other than `TerminationSignal` is recorded
like Ctrl-C, with its own exit code, or with 2 when that code is empty or
zero, or under MPI. Code 2 with a run directory is therefore not an input
rejection.

### Missing or incomplete status records

**Rejections before the startup marker.** Input, resource and
output-directory rejections occur before the marker is written, so they leave
no status record:

| Failure                                                                                                                                                                                           | Output and message                                                                                                                                                                                                                       | Exit |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| Invalid command-line option, configuration, `IMPY_*` name/override or `OMP_WAIT_POLICY`; MPI rank-count or `parallel.use_mpi` mismatch; output path inside `imppy/` with source archiving enabled | No run directory. Configuration errors print `configuration rejected: …`; option errors print usage. With `--traceback`, a configuration error raises instead and exits 1.                                                               | 2    |
| Solver capability, serial affinity/thread (`execution.threads`) or MPI resource check; malformed `IMPY_CONTACT_REPLY_POOL`; existing or uncreatable output directory                              | Python prints a traceback. An existing output directory stays unchanged. A failure after directory creation but before the marker leaves a directory without status. MPI resource errors begin `parallel.use_mpi resource admission: …`. | 1    |

**MPI aborts.** Under MPI, an exception inside a native call that contains
MPI operations, or during mesh-communicator cleanup, aborts the job with
code 2. A native MPI transport error uses its MPI error status. These
failures can leave only `INITIALIZING`, which cannot identify the last
accepted step.

**Publication failures.** If status publication fails, the previous complete
record remains; full console mode can still show `status_publication_error`
in the terminal JSON. A terminal console failure is agreed across the MPI
ranks and recorded as `console_error`, and the driver attempts to publish the
updated status. Neither failure replaces an earlier error. An interrupted or
failed write can leave an incomplete temporary file. Atomic replacement
protects the published status; it does not protect the histories or the VTK
output, and it does not guarantee storage durability.

**Console output.** Python prints a traceback for ordinary errors and for
Ctrl-C, but not for coordinated stops or `SystemExit`. Full console mode also
prints the status JSON when terminal output succeeds. MPI ranks and the
launcher can print further copies.

**Finalization agreements.** Local terminal preparation and stdout
restoration are agreed across the ranks before status publication; their
failures are recorded in `status_preparation_error` and
`stdout_cleanup_error`. If stdout restoration fails while leaving an earlier
startup error, Python retains the first error and adds the restoration
diagnostic as an exception note. The conversion of reduced numerical evidence
is agreed as well: a worker failure there is reported through
`momentum_error` on the terminal record.

## Histories and tables

The histories record the accepted states of a run at the monitor interval,
`output.mon_every`. `history.jsonl` holds them as JSON objects; the monitor
and the other tables hold them as columns.

### Observation times and meanings

Explicit integration staggers its quantities in time, so the channels that
share a row are not simultaneous:

| Quantity                    | Periodic observation                                         | Terminal observation                        |
| --------------------------- | ------------------------------------------------------------ | ------------------------------------------- |
| Displacement and stress     | Accepted endpoint                                            | Accepted endpoint                           |
| Velocity and kinetic energy | Half-step velocity                                           | Accepted half-step velocity; no extra kick  |
| Contact                     | Preceding force evaluation                                   | Refreshed at final displacement when needed |
| Internal work               | Current interval still awaiting its closing force evaluation | Final pending interval closed               |

The startup row uses the prescribed initial fields. To place a value in time,
use `field_time_levels` in `run_setup.json` and each observation's own time.

### Energy reconstruction

The energy columns reconstruct the recorded work. All terms below are in
joules; take `material_hg_work_corr` as zero outside material hourglass
control. `removed_energy.*` and `thermal_exchange` name the grouped history
entries.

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

Bulk-viscous work is already inside `internal_work`; adding it again to the
last sum would double-count it.

Agreement between these reconstructions is not an independent conservation
check. For that, use the sampled energy drift and the closed-level work
residual of the [energy assessment](#energy-assessment).

### Removed material and projectile averages

Removed cells keep their plastic-strain, damage and thermal histories, but
they provide no mechanical support.

`projectile_mean_vel_z`, `projectile_mean_vel_x`, `projectile_mean_disp_z`
and `projectile_mean_disp_x` keep their startup lumped-mass weights after
erosion. They are averages over the projectile population, not over the
surviving projectile mass. Projectile averages and impulses aggregate all
projectile instances.

### Missing and nonfinite values

An unavailable JSON channel can be null, and an unavailable numeric-history
channel NaN; neither is a measured zero. `history.jsonl`,
`timestep_terms.jsonl` and `run_status.json` write nonfinite floats as the
strings `"inf"`, `"-inf"` or `"nan"`; the resolved-configuration records use
`"Infinity"`, `"-Infinity"` and `"NaN"`
([monitor definitions](../../imppy/reporting/monitor.py)).

### JSON history fields

Each `history.jsonl` line observes the accepted state at the monitor
interval. Startup is included, and completion and the coordinated
`--wall-limit` or SIGTERM stops also write a terminal observation. `step`
counts accepted intervals.

The monitor labels its rows differently: its periodic `observation_inc` is
`step-1`, startup uses zero and the terminal row uses `step`. Join the two
streams by time, not by these labels.

| Field                                                                                    | Meaning                                                                                                                                                                             | Unit    |
| ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `step`, `time`, `accepted_dt`                                                            | Accepted endpoint count/time and preceding interval                                                                                                                                 | 1, s, s |
| `kinetic_energy_half_step`, `strain_energy`, `internal_work`                             | Kinetic energy at staggered velocity, stored strain-energy diagnostic (`strain_energy`) and accumulated stress work (`internal_work`)                                               | J       |
| `stored_contact_energy`                                                                  | Contact storage at its recorded observation level                                                                                                                                   | J       |
| `contact_sample_time`                                                                    | Time of the latest contact sample (force evaluation, topology refresh or final refresh), which can precede the accepted endpoint; null before the first sample.                     | s       |
| `max_penetration`, `active_pair_count`                                                   | Last contact sample depth and pair count                                                                                                                                            | m, 1    |
| `min_point_volume_ratio`, `min_point_stretch`                                            | Minimum material-point det(F) and smallest singular stretch over existing cells; sampled measures, not whole-cell bounds ([geometry measures](theory.md#element-geometry-measures)) | 1       |
| `work_split_residual`                                                                    | Current combined work-split residual; see the [closed-level assessment](#run-status)                                                                                                | J       |
| `dissipation`, `viscous_dissip`, `artificial_work`, `removed_energy`, `thermal_exchange` | Cumulative [energy transfers](#energy-transfers) that enter the energy balance                                                                                                      | J       |
| `shares`, `energy_injection`, `counts`, `diagnostics`                                    | Parts of those totals, injection measurements, event counts and diagnostics ([energy transfers](#energy-transfers))                                                                 | per key |
| `contact_diagnostics`                                                                    | With `debug.contact_diagnostics=true`, the six monitor diagnostic values `contact_work_quadrature_indicator` to `orphan_node_count`                                                 | per key |

### Energy transfers

The history groups its cumulative energy terms. The first five groups in the
table are disjoint totals: on every row, their keys plus
`kinetic_energy_half_step`, `strain_energy` and `work_split_residual` sum to
[`accounted_energy`](#energy-reconstruction), less `material_hg_work_corr`
under material hourglass control. That sum is a reconstruction, not a
conservation check.

The remaining groups are not balance terms. `shares` are parts of those
totals, so adding them again double-counts work; `energy_injection`, `counts`
and `diagnostics` are data.

Two names need care. `accounted_energy` and `material_hg_work_corr` are
monitor columns, not JSON history keys; with material hourglass control, the
full monitor supplies the correction that the reconstruction needs. And in
the history `viscous_dissip` is an object, while the monitor column of the
same name is its scalar sum.

| Group              | Keys and associated output                                                                                                                                                                                                                                                                                                                                                                               | Unit       |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `dissipation`      | `plastic`, constitutive plastic work (`plast_work`); `damage`, recoverable energy released by damage (`damage_dissip`); `friction` (`friction_dissip`).                                                                                                                                                                                                                                                  | J          |
| `viscous_dissip`   | `bulk_viscosity` and `contact_damping` (`contact_damping_work`); their sum is `viscous_dissip`.                                                                                                                                                                                                                                                                                                          | J          |
| `artificial_work`  | `algorithmic` (contact, hourglass, strain-rate-viscosity and rigid-projection work) and the signed `distortion_control` (`distortion_control_work`), `kinematic_contact` (arrest) and `corner_force` (`corner_force_work`) work; their sum is `numerical_work`.                                                                                                                                          | J          |
| `removed_energy`   | `internal`, recoverable energy of deleted material, adjusted by the signed last-interval internal-force work that closes the work balance on the removed cells (an increment can be negative); `kinetic`, removed with numerical inertia (`retain` keeps deleted inertia; `freeze` removes orphan inertia); `contact`, contact storage released by deletion (`removed_contact_energy`).                  | J          |
| `thermal_exchange` | Signed reversible thermal/coupling exchange (`reversible_thermal_exchange`).                                                                                                                                                                                                                                                                                                                             | J          |
| `shares`           | `plastic.plate` and `plastic.bullet` (`plate_plast_work`, `projectile_plast_work`); `removed_internal.damage`, `.collapse` and `.geometric` (`removed_internal_energy_damage`, `removed_internal_energy_collapse`, `removed_internal_energy_geometric`); `algorithmic.hourglass` and `.strain_rate_viscosity` (`hg_work_share`, `strain_rate_viscosity_work_share`), which do not exhaust `algorithmic`. | J          |
| `energy_injection` | `bulk_viscosity`, `strain_rate_viscosity` and `hourglass`: the summed magnitude of each channel's negative increments, the energy it injected.                                                                                                                                                                                                                                                           | J          |
| `counts`           | `nonfinite_increments` (nonfinite numerical-dissipation increments); `pressure_regularization_points` and `pressure_regularization_steps` (pressure-continuation point events, and accepted updates using it).                                                                                                                                                                                           | count      |
| `diagnostics`      | `damage_truncated`, fracture work not dissipated by abrupt failure; `kink`, the elastic/plastic mismatch with `debug.kink_diagnostic=true`, otherwise zero; `kink_warned`, whether its one-shot warning was printed.                                                                                                                                                                                     | J; boolean |

`diagnostics.damage_truncated` sums
$`w_q^0 a_q G_{f,q}(1-D_{d,q}^*)/h_{e,q}`$ over the points whose continuous
trial degradation $`D_d^*`$ triggers the jump to one. Here $`w_q^0`$ is the
reference volume and $`a_q`$ the cell activity; $`G_f`$ and $`h_e`$ are the
[fracture energy and reference length](theory.md#damage-and-material-removal).
This diagnostic is distinct from the released stored energy
(`damage_dissip`) and from the melt-jump diagnostic
`unspent_melt_fracture_work`, and it is not added to the balance terms.

### Numeric file columns

The row time levels follow the
[observation times](#observation-times-and-meanings). Cumulative terms can
lag one pending work interval until finalization. For the enabled optional
groups, the table header in the file is authoritative.

#### `impact_monitor.txt`

With `output.console="standard"`, the numeric rows contain exactly these
columns:

```text
observation_inc,time,kinetic_energy,internal_work,strain_energy,plast_work,friction_dissip,viscous_dissip,numerical_work,max_penetration,max_eff_von_mises_stress,max_eqv_plast_strain,projectile_mean_vel_z
```

Full mode keeps the expanded schema below, with its enabled optional groups.
The definitions and the numerical checks are the same in both modes, and
`history.jsonl` and `run_status.json` remain available in standard mode.

| Column(s)                                                                                            | Meaning                                                                                                                                                                                                                                                                                                                                | Unit     |
| ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| `observation_inc`, `time`                                                                            | Observation increment label ([labels](#json-history-fields)); 0 labels the startup row and, in a run of more than one step, the row after step 1; accepted observation time.                                                                                                                                                           | count; s |
| `accepted_dt`, `proposed_dt`                                                                         | Accepted interval (at startup the initial proposal, while `history.jsonl` has `accepted_dt` zero); next-interval proposal after step control (`current_dt`), not the uncapped critical interval.                                                                                                                                       | s        |
| `kinetic_energy`, `internal_work`, `strain_energy`                                                   | Kinetic energy (numerical lumped inertia, staggered velocity); accumulated internal stress work, including bulk-viscous work; current recoverable strain-energy diagnostic, approximate for the hypoelastic model.                                                                                                                     | J        |
| `plast_work`                                                                                         | Constitutive plastic work with previously accepted damage degradation; see [plastic work and stored energy](theory.md#plastic-work-and-stored-energy).                                                                                                                                                                                 | J        |
| `internal_work_remainder`                                                                            | Internal work minus the recorded strain-energy change and bulk-viscous work. It also contains damage, removal, thermal and residual terms ([identity](#observation-times-and-meanings)).                                                                                                                                               | J        |
| `work_split_residual`                                                                                | `internal_work_remainder` minus constitutive plastic, damage, removed-internal, thermal-exchange and applicable material-hourglass work. It exposes work quadrature, including the lag work of the explicit bulk-viscous force, and constitutive energy non-conjugacy.                                                                 | J        |
| `friction_dissip`, `viscous_dissip`                                                                  | Cumulative friction dissipation; cumulative bulk viscosity plus normal contact damping, on periodic rows without the bulk closing half of the last interval.                                                                                                                                                                           | J        |
| `numerical_work`                                                                                     | Signed accumulated artificial/algorithmic work; a positive value is not necessarily dissipative.                                                                                                                                                                                                                                       | J        |
| `accounted_energy`, `total_from_internal_work`                                                       | Work reconstructions ([sums](#observation-times-and-meanings)), not independent conservation checks. `accounted_energy` uses current strain energy and excludes contact storage; `total_from_internal_work` uses recorded internal work, one interval behind on periodic rows. They agree within rounding at startup/terminal refresh. | J        |
| `stored_contact_energy`, `accounted_energy_with_contact_storage`                                     | Stored normal and tangential contact spring energy; `accounted_energy + stored_contact_energy`, whose sampled drift is assessed.                                                                                                                                                                                                       | J        |
| `algorithmic_contact_area`                                                                           | Engaged nodal reference tributary-area proxy, not the current interface area.                                                                                                                                                                                                                                                          | m²       |
| `active_pair_count`                                                                                  | Number of active contact pairs.                                                                                                                                                                                                                                                                                                        | count    |
| `max_penetration`                                                                                    | Maximum active-pair penetration at the contact evaluation.                                                                                                                                                                                                                                                                             | m        |
| `max_nominal_traction`                                                                               | Maximum normal pair force divided by its reporting-area proxy; not a resolved interface pressure.                                                                                                                                                                                                                                      | Pa       |
| `max_eff_von_mises_stress`, `max_eqv_plast_strain`                                                   | Maximum effective undamaged Mises stress and equivalent plastic strain over existing positive-activity material points; can decrease after deletion.                                                                                                                                                                                   | Pa; 1    |
| `mean_probe_eqv_plast_strain`                                                                        | Reference-quadrature average in the fixed plate probe cylinder, including retained histories after removal.                                                                                                                                                                                                                            | 1        |
| `projectile_mean_disp_z`, `projectile_mean_disp_x`, `projectile_mean_vel_z`, `projectile_mean_vel_x` | Projectile-population mean z/x displacement and staggered z/x velocity, with startup mass weights.                                                                                                                                                                                                                                     | m; m/s   |
| `plate_probe_disp_z`, `plate_max_disp_z`                                                             | Nodal z displacement interpolated at the fixed reference probe position, and the largest signed target z displacement over target nodes.                                                                                                                                                                                               | m        |
| `projectile_contact_impulse_z`                                                                       | Aggregate z contact impulse on the projectile population.                                                                                                                                                                                                                                                                              | N·s      |
| `released_contact_energy`                                                                            | Cumulative released normal plus tangential spring storage; `released_tang_contact_energy` holds the tangential share. This display can include deletion-related releases, whose balance contribution is separated through `removed_contact_energy`.                                                                                    | J        |
| `contact_damping_work`                                                                               | Cumulative normal-contact damping work, included in `viscous_dissip`.                                                                                                                                                                                                                                                                  | J        |
| `contact_onset_penetration_sum`, `positive_penetration_onset_count`                                  | Sum of positive raw depths at the start of contact periods outside retention, and their count. Continuing or reopened contact within retention adds no sample.                                                                                                                                                                         | m; count |
| `traction_cap_count`, `penetration_warning_count`                                                    | Always zero (uncapped nodal law); contact-evaluation penetration-warning count.                                                                                                                                                                                                                                                        | count    |
| `contact_pair_dt`                                                                                    | Pair critical-step diagnostic, multiplied by `time.contact_cfl` when one is set; without an active pair, the placeholder `1e9` times that factor; `1e9` on the startup row. Read terminal coverage for a result.                                                                                                                       | s        |
| `distortion_control_work`, `active_distortion_control_count`                                         | Signed distortion-control work and active count: correction work and constraint rows in impulse mode, GP-barrier work and points below `distortion.dc_r_act` in force mode.                                                                                                                                                            | J; count |
| `corner_force_work`, `active_corner_pair_count`                                                      | Recorded corner-force work and current corner-pair count.                                                                                                                                                                                                                                                                              | J; count |
| `coupled_constr_dt_viol_count`, `coupled_constr_dt_cap_count`                                        | Cumulative coupled contact/corner-force constraint violations and timestep caps. Collected only with corner force enabled; zero with that control off does not establish that the coupled checks passed.                                                                                                                               | count    |
| `corner_force_outside_face_count`                                                                    | Cumulative active corner-force evaluations whose perpendicular foot is outside the opposing triangle.                                                                                                                                                                                                                                  | count    |
| `run_max_corner_bary_l1_norm`                                                                        | Running maximum of the sum of absolute barycentric foot weights of active corner-force pairs (1 inside the opposing face; above 1 outside).                                                                                                                                                                                            | 1        |
| `released_tang_contact_energy`                                                                       | Cumulative tangential contact spring energy released on contact-period closure.                                                                                                                                                                                                                                                        | J        |
| `rigid_projection_energy_loss`, `contact_discrete_work_corr`                                         | Recorded rigid-projectile velocity-projection loss; signed contact weight/onset re-marking minus loaded-area re-marking.                                                                                                                                                                                                               | J        |
| `max_initial_overlap_offset`, `slave_tributary_area`                                                 | Largest initial-overlap offset, and the accepted-slave reference tributary-area sum, which equals `algorithmic_contact_area` when their supports match (retained orphans can differ); neither is an interface-union area.                                                                                                              | m; m²    |

The next columns are appended only in full mode, each group on its own
condition. The thermal columns require `model.thermal.enable=true`;
`material_hg_work_corr` requires material hourglass control; the contact
closure/removal diagnostic columns require `debug.contact_diagnostics=true`.

| Column(s)                                                                                                                           | Meaning                                                                                                                                                                                                                                    | Unit  |
| ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----- |
| `min_temp`, `max_temp`                                                                                                              | Existing active-point temperature extrema; both zero when `active_thermal_point_count=0`.                                                                                                                                                  | K     |
| `max_homologous_temp`                                                                                                               | Maximum clipped Johnson–Cook homologous temperature over active points.                                                                                                                                                                    | 1     |
| `thermal_input_energy`, `stored_thermal_energy`, `removed_thermal_energy`, `reversible_thermal_exchange`, `thermal_energy_residual` | Heat input, stored/removed thermal energy, reversible exchange and residual; input + exchange = stored + removed + residual. Level 2 stored energy includes signed reversible coupling. These are not added again to `accounted_energy`.   | J     |
| `unspent_melt_fracture_work`                                                                                                        | Unspent fracture work from an abrupt melt-as-damage jump (below); not latent heat.                                                                                                                                                         | J     |
| `melted_point_count`, `active_thermal_point_count`                                                                                  | Cumulative points driven to the melt damage target (zero under `model.thermal.melt_treatment="abort"`, which stops first) and current active thermal points.                                                                               | count |
| `material_hg_work_corr`                                                                                                             | Material-hourglass returned-minus-point work, separate from constitutive plastic work.                                                                                                                                                     | J     |
| `contact_work_quadrature_indicator`                                                                                                 | Sum of $`\tfrac12\lvert\Delta\mathbf F\cdot\Delta\mathbf u\rvert`$ over the normal and tangential contact terms of each pair and interval. It measures endpoint-rule differences; it is not an error bound for the nonlinear contact path. | J     |
| `pair_release_beyond_offset_count`, `pair_release_within_offset_count`, `separation_closure_count`, `surface_update_closure_count`  | Cumulative swept releases beyond the passive offset, or behind the face but within it; cumulative energetic separation closures and surface-rebuild pair closures.                                                                         | count |
| `orphan_node_count`                                                                                                                 | Current owned nodes with zero physical mass; their numerical inertia can remain.                                                                                                                                                           | count |

Each contribution to `unspent_melt_fracture_work` is

```math
w\,a\,\frac{G_f}{h_e}\,\Delta D.
```

Here $`w`$ is the reference integration weight, $`a`$ the cell activity,
$`G_f`$ the fracture energy per area, $`h_e`$ the cell's reference length and
$`\Delta D`$ the damage jump. In `contact_work_quadrature_indicator`,
$`\Delta\mathbf F`$ is the force change and $`\Delta\mathbf u`$ the
corresponding displacement increment.

The file starts with the CSV header. Between the rows, structured comment
records mark events:

- `# TIMESTEP`: the JSON [timestep selection record](#timestep-selection-record).
- `# COLLAPSE_DELETION` and `# GEOMETRIC_EROSION`: removal events.
- `# CORNER_FORCE`: first activation and pair count, or work, stored/removed
  energy and energy margin.
- `# VALIDITY*`: envelope crossings ([model validity](#model-validity-boundary)).
- `# CONTACT_TOPOLOGY`: a removal under undamped nodal contact, with `quadrature_J`, `dt_pair_min` and `joint_motion_removal` (1 = [joint motion/removal event](theory.md#damage-and-material-removal)).
- `# DCIMP`: first impulse-control activation.
- `# PREPASS`: contact prepass bound.
- `# DCDBG` with `debug.dc_debug`, and `# CONTACT_EVENT` with `debug.contact_event_trace`.

#### `energy_channels.txt` and `plastic_work_by_body.csv`

`energy_channels.txt` is written only with `output.console="full"`. It breaks
energy, mass and area down further than the aggregate monitor columns.

| Energy-channel column(s)                                                                                                         | Meaning                                                                                                                                                                                                                       | Unit     |
| -------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| `observation_inc`, `time`                                                                                                        | As in the monitor.                                                                                                                                                                                                            | count; s |
| `damage_dissip`                                                                                                                  | Recoverable energy released by material damage.                                                                                                                                                                               | J        |
| `removed_internal_energy_damage`, `removed_internal_energy_collapse`, `removed_internal_energy_geometric`                        | Signed cumulative removed-energy accounts by criterion, including last-interval internal-work adjustments. Geometric includes projectile-fold removal. These are not stored strain energy alone.                              | J        |
| `hg_work_share`                                                                                                                  | Hourglass share of artificial work.                                                                                                                                                                                           | J        |
| `strain_rate_viscosity_work_share`                                                                                               | Cumulative strain-rate-viscosity dissipation from left-endpoint power; a share of `numerical_work`, not an extra term.                                                                                                        | J        |
| `orphan_kinetic_energy`                                                                                                          | Numerical kinetic energy on owned nodes with zero physical mass.                                                                                                                                                              | J        |
| `surviving_material_kinetic_energy`                                                                                              | Kinetic energy using surviving physical mass, at the same staggered velocity.                                                                                                                                                 | J        |
| `projectile_loaded_face_area_any`, `projectile_loaded_face_area_all`, `plate_loaded_face_area_any`, `plate_loaded_face_area_all` | Current areas of active reference-exterior faces with any/all vertices in the last contact-force mask. Newly exposed interior faces are excluded; geometry and mask can differ by one increment. Unavailable without contact. | m²       |
| `removed_mass_damage`, `removed_mass_collapse`, `removed_mass_geometric`                                                         | Cumulative physical mass removed by each criterion; geometric includes confirmed-fold mass.                                                                                                                                   | kg       |
| `removed_contact_energy`                                                                                                         | Contact storage released by material deletion, counted once outside artificial work.                                                                                                                                          | J        |

`plastic_work_by_body.csv` is written in both modes. Its columns are
`observation_inc,time,plate_plast_work,projectile_plast_work,plast_work`: the
monitor's increment label, the time [s], and the constitutive plastic work
[J] of the target material regions, of all projectile instances, and in
total.

#### Per-cell plastic work

With `output.plastic_cells=true`, output closure writes
`plastic_cells_rank<R>.npz` for each rank while its accepted state is usable.
The file is a snapshot, not a time series, and invalidation suppresses this
final write. The arrays follow the rank's local cell order; let n be its cell
count:

| Key                | Shape     | Meaning / unit                                                                                       |
| ------------------ | --------- | ---------------------------------------------------------------------------------------------------- |
| `work`             | n         | Accumulated committed point plastic work summed per cell [J]; zero if no point work was accumulated. |
| `active`           | n         | Cell activity at the snapshot time.                                                                  |
| `body`, `material` | n         | Target/projectile class (0/1) and original Gmsh material-region tag.                                 |
| `vertices`         | n × 8 × 3 | Reference vertex coordinates [m]; unused vertex slots contain NaN padding.                           |
| `element_ids`      | n         | Global reference-cell identifiers, matching cell indices in this run's VTKHDF topology.              |
| `time`             | scalar    | Accepted simulation time [s].                                                                        |

This work excludes the separate material-hourglass force-work correction, and
it is not the total internal work. The NaN vertex padding is intentional
([snapshot writer](../../imppy/output.py)).

### Timestep selection record

A `# TIMESTEP` JSON object follows each monitor row after the first accepted
step. It describes the selection made at the start of the accepted interval
that ends at that row, so its zero-based `step` and starting `time` differ
from the endpoint of the numeric monitor row. Intervals and upper limits
below are in seconds; factors and geometry ratios are dimensionless.

| Keys                                            | Meaning                                                                                                                                                                                                                                                                  |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `step`, `time`                                  | Interval index and starting simulation time [s].                                                                                                                                                                                                                         |
| `requested`, `previous`                         | Proposed interval and preceding accepted interval; `previous=0` at startup.                                                                                                                                                                                              |
| `selected`, `accepted_dt`, `floor`              | Selected interval, actual accepted interval and minimum permitted interval.                                                                                                                                                                                              |
| `stable`, `limiter`                             | Combined selection upper limit and the limiting channel's name; `proposal` means the proposed interval is below that limit. `wave_viscosity_barrier`/`deformation_wave` name `deformation_wave`×`bulk_factor`; `assembled_inventory`/`numerical_damping` name `damping`. |
| `reference_wave`, `deformation_wave`, `s5_elem` | Startup wave reference, current wave/element and assembled material-element upper limits.                                                                                                                                                                                |
| `material_barrier`, `constraint`                | Material-plus-force-barrier and constraint-force upper limits.                                                                                                                                                                                                           |
| `contact_static`, `contact_pairs`               | Static contact upper limit; pair-oscillator interval. `contact_pairs` is descriptive when `pair_ceiling=false`.                                                                                                                                                          |
| `damping`, `old_inventory`                      | Current assembled stiffness/damping upper limit; pre-event-row limit during split contact events.                                                                                                                                                                        |
| `element_J_min`, `point_stretch_min`            | Minimum quadrature-based element mean of det(F) and material-point singular stretch at selection ([geometry measures](theory.md#element-geometry-measures)).                                                                                                             |
| `bulk_factor`, `barrier_factor`, `mass_factor`  | Bulk-viscosity, force-barrier and mass-transition factors; their application depends on the selected mode.                                                                                                                                                               |
| `det_scale`                                     | Diagnostic deformation scale; not an applied upper limit.                                                                                                                                                                                                                |
| `composite`, `pair_ceiling`, `step_growth`      | Composite-controller, pair-limit and step-growth mode flags. `step_growth` does not count growth events.                                                                                                                                                                 |
| `end_time_clipped`, `reduced_after_selection`   | Whether the interval was clipped to the end time, and whether `accepted_dt < selected`.                                                                                                                                                                                  |

An inactive upper limit can be `"inf"`: nonfinite placeholders are strings,
for strict JSON. [Record implementation](../../imppy/reporting/monitor.py) ·
[Selection fields](../../imppy/regncontrol/stability.py)

#### Per-step timestep trace

With `debug.timestep_terms=true`, `timestep_terms.jsonl` receives one record
after each accepted step, including the steps between monitor observations.
Its `step` and `time` identify the interval start. `selected` precedes the
end-time clipping and the fresh coupled-bound check; `accepted_dt` is the
duration actually taken. `end_time_clipped` marks acceptance at the remaining
end-time interval.

This file contains raw selection diagnostics, not the `# TIMESTEP` schema.
For example, it uses `dt_prev` and `minimum_dt` rather than `previous` and
`floor`, and it has no `limiter` or `reduced_after_selection` key. These are
output names, not configuration keys.

| Keys                                                                  | Meaning / unit                                                                                                                                                  |
| --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `requested`, `dt_prev`, `minimum_dt`, `selected`, `stable`            | Proposal, preceding interval, floor, selected interval and combined upper limit [s].                                                                            |
| `wave_dt`, `DT_wave_cur`, `s5_elem`, `material_barrier_cap`           | Reference-wave, current wave/element, assembled-element and material-plus-barrier limits [s]. `DT_wave_cur` includes the constitutive-accuracy cap when active. |
| `damping_cap`, `constraint_cap`, `event_cap`, `dt_others`             | Stiffness/damping, constraint, old-event-inventory and remaining-channel limits [s].                                                                            |
| `contact_dt`, `dt_pair_min`, `dt_pairs_now`                           | Static contact limit, raw pair diagnostic and pair interval after any active mass/CFL scaling [s]. With `pair_ceiling=false`, the pair interval is descriptive. |
| `lambda_elem`, `barrier_lambda`, `lam_c`, `lam_d`, `event_lambda_old` | Mass-scaled element, force-barrier, combined contact/corner, corner-only and old-event stiffness bounds [s⁻²].                                                  |
| `contact_rate`, `numerical_rate`, `event_rate_old`                    | Contact, numerical and old-event damping-rate bounds [s⁻¹].                                                                                                     |
| `bv_dt_factor`, `det_scale`, `f_mass`, `f_pair`, `budget`             | Dimensionless viscosity/deformation/mass/pair factors and squared stability budget. `det_scale` is diagnostic.                                                  |
| `lambda_parts`                                                        | Optional array of element-bound components and viscosity diagnostics; null when unavailable. Its layout depends on the bound evaluation.                        |
| `prepass`, `nodal_contact`, `fresh_constraints`, `pair_ceiling`       | Contact-prepass, nodal-law, refreshed-constraint and pair-limit mode flags.                                                                                     |
| `step_regrowth`                                                       | Boolean true when bounded timestep returns are enabled; absent otherwise. It is not a count of grown steps.                                                     |
| `return_admitted`                                                     | Offered recovery interval [s], or zero without an offer; present with `step_regrowth`. The accepted interval can be shorter.                                    |

Old-event bounds can be null when inactive; infinite upper limits use
`"inf"`. Interpret the inputs with the matching resolved configuration and
source: this trace contains no solver checkpoints. Records are buffered until
an observation, 1,000 entries or stream closure, so a hard kill can lose the
buffered tail.
[Selection inputs](../../imppy/regncontrol/runtime.py) ·
[Accepted annotations](../../imppy/solver.py) · [Buffering](../../imppy/output.py)

## Visualization

With `output.vtk.enable=true`, the driver writes one temporal `impact.vtkhdf`
through `h5py`, in serial and MPI runs. Each monitor observation requests a
frame.

### Viewing the VTKHDF file

Open `impact.vtkhdf` in ParaView 5.12 or later with its VTKHDF reader. Select
a time, apply **Warp By Vector** with `displacement`, then **Threshold** on
`cell_active` at 0.5 to hide the inactive cells.

With PyVista and VTK, the script below reads the final frame and applies the
same warp and filter. PyVista is included in the container.

```python
import pyvista as pv
from vtkmodules.vtkIOHDF import vtkHDFReader

reader = vtkHDFReader()
reader.SetFileName("/path/to/results/impact.vtkhdf")
reader.UpdateInformation()
reader.SetStep(reader.GetNumberOfSteps() - 1)
reader.Update()
mesh = pv.wrap(reader.GetOutputDataObject(0))
warped = mesh.warp_by_vector("displacement")
active = warped.threshold(0.5, scalars="cell_active", preference="cell")
print("Frame time [s]:", reader.GetTimeValue())
```

Use `mesh.copy(deep=True)` to keep a frame before you request another step.

Open the file after the writer has closed. After a kill, the frames counted
in `NSteps` stay readable unless a frame write was interrupted.

### Field sampling and file layout

The file has four groups:

| VTKHDF group          | Contents                                                                          |
| --------------------- | --------------------------------------------------------------------------------- |
| Geometry and topology | Reference coordinates, cell types, connectivity and offsets in global mesh order. |
| `PointData`           | Nodal arrays listed below; `u` is an HDF5 alias for `displacement`.               |
| `CellData`            | Cell arrays listed below, appended with each frame.                               |
| `Steps`               | Strictly increasing frame times and offsets; `NSteps` counts complete frames.     |

`material_regions` in `run_setup.json` maps the `material` tag values to
names such as `plate`, `flange`, `shaft` and `bullet`; the target regions
share the target material card. The plastic-cell NPZ output uses the same
`body` and `material` meanings.

| Array                                         | Location / components | Unit | Meaning and time level                                                                                                                                                                     |
| --------------------------------------------- | --------------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `displacement`, `u`                           | Point / 3             | m    | Accepted nodal displacement at the frame time.                                                                                                                                             |
| `velocity_half`                               | Point / 3             | m/s  | Staggered nodal velocity associated with the accepted state.                                                                                                                               |
| `sigma6`                                      | Point / 6             | Pa   | Reference-weighted nodal projection of damaged, activity-weighted Cauchy stress; tension positive.                                                                                         |
| `mises`                                       | Point / 1             | Pa   | Projection of pointwise Mises stress, not Mises of the projected stress tensor.                                                                                                            |
| `eqp`, `damage`                               | Point / 1             | 1    | Projected accumulated equivalent plastic strain and damage history; removed cells retain their histories.                                                                                  |
| `temperature`                                 | Point / 1             | K    | Projected material temperature.                                                                                                                                                            |
| `theta`                                       | Point / 1             | 1    | Projected clipped homologous temperature: `clip((T−Troom)/(Tmelt−Troom), 0, theta_max)`.                                                                                                   |
| `penetration`                                 | Point / 1             | m    | Nonnegative raw slave penetration from the last contact force evaluation, not a fresh search at the frame endpoint; the final frame need not match the terminal history row.               |
| `contact_active`                              | Point / 1             | 1    | Visualization mask from that force evaluation, with the role-dependent marking described below.                                                                                            |
| `contact_reaction`                            | Point / 3             | N    | Normal-plus-friction law resultant at slave nodes in global coordinates, including approach damping. Master reactions and their distributed force stencil are not displayed in this array. |
| `body`, `cell_active`                         | Cell / 1              | 1    | Mechanical class (target 0, projectile 1) and cell activity (active 1, removed 0).                                                                                                         |
| `material`, `projectile_instance`             | Cell / 1              | 1    | Original Gmsh three-dimensional material-region physical tag; projectile instance identifier, −1 outside an instance.                                                                      |
| `eqp_reference_mean`, `damage_reference_mean` | Cell / 1              | 1    | Reference-volume cell means of equivalent plastic strain and damage.                                                                                                                       |

`contact_active` marks the slave nodes in the contact records. With
`bullet_slave`, it also marks the master vertices whose interpolation weight
exceeds $`10^{-10}`$; with `plate_slave`, it marks every vertex of the
selected master face. It is not the complete assembled force stencil, and it
is not a fresh geometry test.

These rules hold for all arrays:

- Thermal and contact arrays are present only when their adapters are
  available.
- Stress, plastic strain, damage and temperature use the committed histories
  at the frame time.
- Field arrays are float64 and must be finite. `output.vtk.gzip` sets the
  compression level from 0 (none) to 9.
- The stress field `sigma6` uses `xx, yy, zz, xy, yz, xz` component order.
- For direct HDF5 reading, use the field offsets recorded in
  `Steps/PointDataOffsets` and `Steps/CellDataOffsets` with the mesh row
  counts.

**From material points to nodes.** Material-point fields are projected onto
the nodes for display. The projection reconstructs point histories for
visualization; it adds no material state. A point field $`s`$ is projected
onto node $`a`$ with the selected reference measure:

```math
 s_a=\frac{\sum_{e,q}w_{eq}^0N_a(X_{eq})s_{eq}}
              {\sum_{e,q}w_{eq}^0N_a(X_{eq})}.
```

The sums include the cells incident on the node. MPI sums the numerators and
the denominators before division; a zero denominator gives zero. This measure
contains no density or cell activity, and it uses the material sampling rule,
including the [material-hourglass replacement](#material-hourglass-fields).
Mechanical mass uses a separate rule.

Keep two consequences in mind when you read a contour. Stress samples already
include damage and activity, while the plastic-strain, damage and thermal
histories keep their values after removal, so removed cells remain in the
projection measure. And a nodal contour can smooth point extrema; the
solver's material-point checks use the unprojected values.
[Reference tables](../../imppy/fem/operators.py) ·
[Field sampler and writer](../../imppy/output.py)

#### Material-hourglass fields

With `regularization.hourglass_control="material"`, controlled hexahedra use
their eight committed material samples, with equal reference weights
$`V_0/8`$, for the nodal projection and the cell history means; $`V_0`$ is
the cell's reference volume. Before a cell switches to eight-point material
history, sampling combines the centroid stress with the elastic hourglass
field. After that switch it reads the point stress, plastic strain and damage
directly. Other cell types, and rigid-projectile cells, keep their selected
mechanical quadrature.

The following `CellData` arrays also preserve the unprojected point values:

| Field                                                                             | Components | Meaning                                                                                         |
| --------------------------------------------------------------------------------- | ---------- | ----------------------------------------------------------------------------------------------- |
| `material_hourglass_point_count`                                                  | 1          | Eight for a controlled hexahedron, zero otherwise.                                              |
| `material_hourglass_promoted`                                                     | 1          | One after the cell switches to eight-point material history, zero before or outside this model. |
| `material_hourglass_sigma6`                                                       | 48         | Eight consecutive `(xx, yy, zz, xy, yz, xz)` stress rows, in Pa.                                |
| `material_hourglass_mises`, `material_hourglass_eqp`, `material_hourglass_damage` | 8          | Von Mises stress [Pa], equivalent plastic strain and damage at each sample.                     |

The sample order is the Cartesian product of $`(-1/\sqrt3,+1/\sqrt3)`$ in the
cell's $`\xi,\eta,\zeta`$ coordinates, with $`\zeta`$ varying fastest; the
corresponding Basix coordinates are $`(1+\xi,1+\eta,1+\zeta)/2`$. Stress and
Mises include damage degradation and cell activity, so an inactive cell has
zero stress while its plastic-strain and damage histories remain. Cells with
a point count of zero carry zero placeholders in these additional arrays; use
their ordinary fields instead.

### Serial and MPI writing

MPI output gathers each node and cell once to rank zero, which writes the
frame. With `output.vtk.asynchronous=true`, one background thread writes a
copied frame; the next append or close waits for it and reports any write
error to every rank.
